# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CUDA DeepSeek-V4.1 DBO: microbatch step state and split-step preparation."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from torch import nn  # noqa: E402
from vllm.config import CUDAGraphMode  # noqa: E402
from vllm.distributed import parallel_state  # noqa: E402
from vllm.forward_context import override_forward_context  # noqa: E402
from vllm.models.deepseek_v41.decoder_replay_layers import (  # noqa: E402
    DecoderReplayLayers,
)
from vllm.models.deepseek_v41.nvidia import model_state as v41_model_state  # noqa: E402
from vllm.models.deepseek_v41.nvidia.flashmla import (  # noqa: E402
    DeepseekV4FlashMLAAttention,
)

from afd_plugin.compat.patches import gpu_deepseek_v41_dbo as patch  # noqa: E402
from afd_plugin.config import DEEPEP_M2N_CONNECTOR  # noqa: E402
from tests.unit.fakes.deepseek_v4 import afd_stage_context  # noqa: E402
from tests.unit.fakes.vllm_config import attention_moe_vllm_config  # noqa: E402

NUM_UBATCHES = 2
REPLAY_WINDOW = 128
MAX_NUM_SEQS = 8
MAX_NUM_BATCHED_TOKENS = 512
# A split decode step of four requests, two per microbatch. Request 3 is a
# prefix-cache hit whose prompt's last token runs as a decode: vLLM replays
# the hit's last window from this position.
CACHED_REPLAY_START = 1000
DECODE_REQUESTS = ((0, 1), (2, 3))
PREFILLING_REQUEST = 3
TOPK = 2


class _NoKernel:
    """Stands in for one of vLLM's replay Triton kernels, which need a GPU."""

    def warmup(self, *args, **kwargs) -> None:
        pass

    def __getitem__(self, grid):
        return lambda *args, **kwargs: None


@pytest.fixture
def model_state(monkeypatch: pytest.MonkeyPatch) -> patch.AFDDeepseekV41ModelState:
    """AFD's V4.1 model state on CPU, under DBO and with bounded replay on.

    vLLM's replay kernels are Triton; the attention metadata builders return
    the replay starts the state hands them.
    """
    for kernel in ("_pad_replayed_slots_kernel", "_gather_replay_batch_kernel"):
        monkeypatch.setattr(v41_model_state, kernel, _NoKernel())
    monkeypatch.setattr(
        v41_model_state.DeepseekV41ModelState,
        "_build_attn_metadata",
        lambda self, *_, model_specific_attn_metadata, **__: {
            "replay_start": model_specific_attn_metadata.replay_start
        },
    )
    monkeypatch.setattr(parallel_state, "_PP", SimpleNamespace(is_first_rank=True))
    config = attention_moe_vllm_config(
        connector=DEEPEP_M2N_CONNECTOR,
        compute_gate_on_attention=True,
        get_inputs_embeds_size=lambda: 16,
        enable_prompt_embeds=False,
        uses_mrope=False,
        max_model_len=4096,
        multimodal_config=None,
    )
    config.parallel_config.enable_dbo = True
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    config.scheduler_config.max_num_seqs = MAX_NUM_SEQS
    config.scheduler_config.max_num_batched_tokens = MAX_NUM_BATCHED_TOKENS
    replay_layers = DecoderReplayLayers(
        REPLAY_WINDOW, lambda *states: states, lambda *_: None, {"swa"}, "swa"
    )
    model = SimpleNamespace(token_lookback_depth=0, decoder_replay_layers=replay_layers)
    state = patch.AFDDeepseekV41ModelState(config, model, None, torch.device("cpu"))
    for request in range(sum(map(len, DECODE_REQUESTS))):
        state.add_request(
            request,
            SimpleNamespace(
                replay_start=CACHED_REPLAY_START
                if request == PREFILLING_REQUEST
                else 0,
                sampling_params=None,
            ),
        )
    return state


def _prepare_microbatch(state, requests, ubatch_idx, query_lens=None):
    """Prepare one microbatch of ``requests`` as vLLM's UBatchRunner does."""
    query_lens = np.array(query_lens or [1] * len(requests), dtype=np.int32)
    query_start_loc_np = np.concatenate(([0], np.cumsum(query_lens))).astype(np.int32)
    num_tokens = int(query_start_loc_np[-1])
    batch = SimpleNamespace(
        num_reqs=len(requests),
        idx_mapping_np=np.array(requests),
        is_prefilling_np=np.array([r == PREFILLING_REQUEST for r in requests]),
        query_start_loc=torch.from_numpy(query_start_loc_np),
        query_start_loc_np=query_start_loc_np,
        positions=torch.arange(num_tokens),
        seq_lens=torch.full((len(requests),), CACHED_REPLAY_START + REPLAY_WINDOW),
    )
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_spec=SimpleNamespace(
                    prefix_replay_tokens=REPLAY_WINDOW, prefix_cacheable=True
                )
            )
        ]
    )
    return state.prepare_attn(
        batch,
        CUDAGraphMode.NONE,
        (),
        torch.zeros((1, num_tokens), dtype=torch.int64),
        [],
        kv_cache_config,
        ubatch_idx=ubatch_idx,
    )


def test_split_step_microbatches_keep_their_replay_starts(model_state):
    """Each microbatch of a split step hands its attention metadata the replay
    starts of its own requests, also after the next microbatch was prepared;
    a prefix-cached request's prompt token carries its replay start.

    Why: vLLM uploads every batch's replay starts into one buffer; the second
    microbatch's upload would rewrite the start the first one's metadata
    points at.
    """
    with model_state.microbatch_preparation():
        first, second = (
            _prepare_microbatch(model_state, requests, ubatch_idx)["replay_start"]
            for ubatch_idx, requests in enumerate(DECODE_REQUESTS)
        )

    assert first.tolist() == [0, 0]
    assert second.tolist() == [0, CACHED_REPLAY_START]


def test_split_step_refuses_a_prefill_bounded_replay_trims(model_state):
    """A microbatch with a prefill longer than the replay window fails loudly.

    Why: such a prefill needs a replay batch, which a microbatch cannot run;
    AFD DBO splits only decode steps, so this is a configuration that split a
    prefill.
    """
    with (
        model_state.microbatch_preparation(),
        pytest.raises(RuntimeError, match="longer than the 128-token replay"),
    ):
        _prepare_microbatch(
            model_state, DECODE_REQUESTS[1], 1, query_lens=[1, REPLAY_WINDOW + 1]
        )


class _Layer(nn.Module):
    def __init__(self, attn: nn.Module) -> None:
        super().__init__()
        self.attn = attn
        self.engram = None


class _TextModel(nn.Module):
    """What ``install_microbatch_state`` reads of vLLM's ``DeepseekV4Model``."""

    def __init__(self, attn: nn.Module) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_Layer(attn)])
        self.start_layer, self.end_layer = 0, 1
        self.engram_batch = None
        self._mtp_hidden_buffer = None
        self.topk_indices_buffer = torch.zeros((4, TOPK), dtype=torch.int32)
        self.candidate_block_buffer = None


def _flashmla_attention(monkeypatch: pytest.MonkeyPatch) -> nn.Module:
    """vLLM's FlashMLA V4.1 attention class, whose forward needs a GPU and
    returns three times its input here."""

    def native_forward(self, positions, hidden_states, llama_4_scaling=None):
        return hidden_states * 3

    # Stub only this class's forward: a wrong class mapping would reach the
    # real native forward and fail.
    monkeypatch.setattr(DeepseekV4FlashMLAAttention, "forward", native_forward)
    attention = object.__new__(DeepseekV4FlashMLAAttention)
    nn.Module.__init__(attention)
    return attention


@pytest.mark.parametrize(
    "tokens,stages,expected", [(0, 2, 0), (2, 2, 3), (0, 1, 3), (None, 2, 3)]
)
def test_padding_only_microbatch_skips_attention(
    monkeypatch: pytest.MonkeyPatch, tokens, stages, expected
):
    """Under DBO, attention returns zeros for a microbatch of padding rows
    only and runs vLLM's attention for every other stage.

    Why: with Attention DP2 a rank with fewer than half its peer's tokens
    runs a second microbatch of padding only, which vLLM's V4.1 indexer and
    compressor have no case for; the decoder layer must still reach the FFN.
    """
    model = _TextModel(_flashmla_attention(monkeypatch))
    patch.install_microbatch_state(model, NUM_UBATCHES)
    hidden = torch.ones((4, 4))

    with override_forward_context(afd_stage_context(tokens=tokens, stages=stages)):
        output = model.layers[0].attn(torch.arange(4), hidden, None)

    assert torch.equal(output, torch.full_like(hidden, expected))


def _hold_view(model: _TextModel) -> None:
    model.layers[0].rows = model.topk_indices_buffer[1:]


def _hold_in_list(model: _TextModel) -> None:
    model.layers[0].buffers_by_layer = [model.topk_indices_buffer]


def _register_buffer(model: _TextModel) -> None:
    model.layers[0].register_buffer("topk", model.topk_indices_buffer)


def _shard_engram_tables(model: _TextModel) -> None:
    model.engram_batch = nn.Module()


def _keep_mtp_hidden_states(model: _TextModel) -> None:
    model._mtp_hidden_buffer = torch.zeros(1)


@pytest.mark.parametrize(
    "setup,message",
    [
        (_hold_view, "a view of a step buffer"),
        (_hold_in_list, "kept in _Layer.buffers_by_layer"),
        (_register_buffer, "kept in _Layer._buffers"),
        (_shard_engram_tables, "DP-sharded tables"),
        (_keep_mtp_hidden_states, "speculative decoding"),
    ],
    ids=["view", "list", "registered-buffer", "dp-sharded-engram", "mtp"],
)
def test_microbatch_state_refuses_state_it_cannot_split(setup, message):
    """Installation fails on a step buffer reachable other than through a
    plain module attribute, on DP-sharded Engram tables and on the MTP
    drafter's hidden states.

    Why: a per-microbatch attribute redirects only plain attribute reads; a
    view, a container or a registered buffer would keep reaching vLLM's one
    copy, and the Engram exchange buffers and the drafter's hidden states are
    shared by design, so both microbatches would silently share them.
    """
    model = _TextModel(nn.Module())
    setup(model)

    with pytest.raises(RuntimeError, match=message):
        patch.install_microbatch_state(model, NUM_UBATCHES)
