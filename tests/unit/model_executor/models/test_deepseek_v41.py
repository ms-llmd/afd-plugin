# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""DeepSeek-V4.1 over DeepEP M2N: role-local construction, weights and scope."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from torch import nn  # noqa: E402
from vllm.config import (  # noqa: E402
    CUDAGraphMode,
    EngramConfig,
    MultiModalConfig,
    set_current_vllm_config,
)
from vllm.distributed import parallel_state  # noqa: E402
from vllm.forward_context import (  # noqa: E402
    BatchDescriptor,
    ForwardContext,
    override_forward_context,
)
from vllm.model_executor.layers import fused_moe  # noqa: E402
from vllm.model_executor.layers.fused_moe.activation import (  # noqa: E402
    MoEActivation,
)
from vllm.models.deepseek_v41.decoder_replay_layers import (  # noqa: E402
    ReplayBatch,
)
from vllm.models.deepseek_v41.nvidia.flashmla import (  # noqa: E402
    DeepseekV4FlashMLAAttention,
)
from vllm.models.deepseek_v41.nvidia.model_state import (  # noqa: E402
    DeepseekV41ModelState,
)
from vllm.models.deepseek_v41.quant_config import DeepseekV4FP8Config  # noqa: E402
from vllm.transformers_utils.configs.deepseek_v41 import (  # noqa: E402
    DeepseekV41Config,
)

from afd_plugin.compat.patches.gpu_deepseek_v41_dbo import (  # noqa: E402
    AFDDeepseekV41ModelState,
)
from afd_plugin.config import DEEPEP_M2N_CONNECTOR  # noqa: E402
from afd_plugin.connectors import AFDForwardContextMetadata  # noqa: E402
from afd_plugin.model_executor.ffn import remote  # noqa: E402
from afd_plugin.model_executor.models import deepseek_v41 as adapter  # noqa: E402
from tests.unit.fakes.connector import ProxyConnector  # noqa: E402
from tests.unit.fakes.platform import use_cpu_moe_factory  # noqa: E402
from tests.unit.fakes.ubatching import (  # noqa: E402
    MicrobatchTurns,
    run_as_microbatch,
    run_microbatch_threads,
)
from tests.unit.fakes.vllm_config import (  # noqa: E402
    attention_moe_vllm_config,
    v41_speculative_config,
)

# deepseek-ai/DeepSeek-V4.1-Flash's layer schedule and experts, at a toy width.
NUM_LAYERS = 40
NUM_EXPERTS = 384
TOP_K = 6
ROUTED_SCALING_FACTOR = 1.5
SWIGLU_LIMIT = 10.0
HIDDEN_SIZE = 16
MOE_INTERMEDIATE_SIZE = 8
VOCAB_SIZE = 64
# The checkpoint's last KV source layer: with SWA bounded replay, an eager
# prefill step runs it and the layers after it on the replay batch.
REPLAY_START_LAYER = 20
# One value per row of a prefill step's batch, and the rows of its replay batch.
STEP_ROWS = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
REPLAY_ROWS = (1, 4, 5)
MAX_MODEL_LEN = 4096
# vLLM's real V4.1 sparse-MLA attention and Engram at a toy width, over six
# layers: layers 1 and 3 are KV and index sources (layer 1 also the candidate
# source), the compressed layers 1 to 4 read the latest source's top-k
# indices, layer 3's indexer reads the candidate blocks, and layer 2 holds an
# Engram table.
STEP_BUFFER_LAYERS = 6
STEP_BUFFER_FIELDS = {
    "num_attention_heads": 64,
    "q_lora_rank": 64,
    "o_lora_rank": 32,
    "head_dim": 512,
    "qk_rope_head_dim": 64,
    "o_groups": 8,
    "compress_ratios": [0, 2, 2, 1, 1, 0],
    "kv_source_layer_ids": [1, 3],
    "index_source_layer_ids": [1, 3],
    "candidate_source_layer_id": 1,
    "candidate_topk_blocks": 2,
    "candidate_block_size": 4,
    "index_n_heads": 4,
    "index_head_dim": 128,
    "max_position_embeddings": MAX_MODEL_LEN,
    "rope_theta": 10000.0,
    "compress_rope_theta": 10000.0,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    "engram_layer_ids": [2],
    # Two n-gram sizes of two hash heads, whose prime buckets (11, 13, 17, 19)
    # fit the table.
    "engram_max_ngram_size": 3,
    "engram_n_heads": 2,
    "engram_head_dim": 8,
    "engram_vocab_size": 8,
    "engram_num_embeddings": [64],
    "engram_compressed_vocab_size": 8,
    "engram_pad_token_id": 0,
}
ENGRAM_LAYER = 2
# The batch budget of the validation scopes below.
SCOPE_BATCHED_TOKENS = 4096
# A decode step of four requests, two per microbatch: the values the layers
# write into the step buffers, and the Engram hash ids of each row.
DECODE_ROWS = torch.tensor([[100], [200], [300], [400]], dtype=torch.int32)
MICROBATCH_ROWS = (slice(0, 2), slice(2, 4))
# The checkpoint's quantization_config: MXFP8 linear layers, MXFP4 experts.
MXFP4_QUANTIZATION = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "weight_block_size": [32, 32],
    "scale_fmt": "ue8m0",
    "expert_dtype": "fp4",
}
LAYER = "layers.3"

# One tensor of each name pattern of deepseek-ai/DeepSeek-V4.1-Flash's decoder
# layers and top-level tensors (revision 314113f8), and of the MTP drafter's
# experts and gate, by the role that loads it.
CHECKPOINT_PATTERNS: dict[str | None, tuple[str, ...]] = {
    "attention": (
        "embed.weight",
        "head.weight",
        "norm.weight",
        *(
            f"{LAYER}.{name}"
            for name in (
                "attn.attn_sink",
                "attn.compressor.norm.weight",
                "attn.compressor.wgate.weight",
                "attn.compressor.wkv.weight",
                "attn.indexer.k_norm.weight",
                "attn.indexer.weights_proj.weight",
                "attn.indexer.wk.weight",
                "attn.indexer.wq_b.scale",
                "attn.indexer.wq_b.weight",
                "attn.kv_norm.weight",
                "attn.q_norm.weight",
                "attn.wkv.scale",
                "attn.wkv.weight",
                "attn.wo_a.scale",
                "attn.wo_a.weight",
                "attn.wo_b.scale",
                "attn.wo_b.weight",
                "attn.wq_a.scale",
                "attn.wq_a.weight",
                "attn.wq_b.scale",
                "attn.wq_b.weight",
                "attn_norm.weight",
                "engram.embed.scale",
                "engram.embed.weight",
                "engram.k_weight",
                "engram.q_weight",
                "engram.wkv.scale",
                "engram.wkv.weight",
                "ffn.gate.bias",
                "ffn.gate.bias_vl",
                "ffn.gate.weight",
                "ffn.shared_experts.w1.scale",
                "ffn.shared_experts.w1.weight",
                "ffn.shared_experts.w2.scale",
                "ffn.shared_experts.w2.weight",
                "ffn.shared_experts.w3.scale",
                "ffn.shared_experts.w3.weight",
                "ffn_norm.weight",
                "hc_attn_base",
                "hc_attn_fn",
                "hc_attn_scale",
                "hc_ffn_base",
                "hc_ffn_fn",
                "hc_ffn_scale",
            )
        ),
    ),
    "ffn": tuple(
        f"{LAYER}.ffn.experts.5.{name}"
        for name in (
            "w1.scale",
            "w1.weight",
            "w2.scale",
            "w2.weight",
            "w3.scale",
            "w3.weight",
        )
    ),
    # The MTP drafter, which vLLM's V4.1 model drops without speculative decoding.
    None: (
        "mtp.0.ffn.experts.0.w1.weight",
        "mtp.0.ffn.gate.weight",
        "mtp.0.ffn.shared_experts.w1.weight",
        "mtp.0.attn.wq_a.weight",
    ),
}


def _config(num_layers: int = NUM_LAYERS, **text_fields) -> DeepseekV41Config:
    return DeepseekV41Config(
        text_config={
            "vocab_size": VOCAB_SIZE,
            "hidden_size": HIDDEN_SIZE,
            "hidden_act": "silu",
            "moe_intermediate_size": MOE_INTERMEDIATE_SIZE,
            "num_hidden_layers": num_layers,
            "n_routed_experts": NUM_EXPERTS,
            "num_experts_per_tok": TOP_K,
            "n_shared_experts": 1,
            "norm_topk_prob": True,
            "scoring_func": "sqrtsoftplus",
            "topk_method": "noaux_tc",
            "routed_scaling_factor": ROUTED_SCALING_FACTOR,
            "swiglu_limit": SWIGLU_LIMIT,
            "hc_mult": 4,
            "hc_eps": 1e-6,
            "hc_sinkhorn_iters": 20,
            "rms_norm_eps": 1e-20,
            "sliding_window": 128,
            "kv_source_layer_ids": [2, 8, 14, 20],
            # Sizes vLLM's model buffer for the sparse attention's top-k indices.
            "index_topk": 4,
            # Off at this width: Engram tables and the candidate buffer are
            # vLLM's own Attention modules, which the adapter leaves alone.
            "engram_layer_ids": [],
            "candidate_source_layer_id": -1,
            **text_fields,
        },
        # A vision tower makes vLLM build the gate's bias_vl, as in the checkpoint.
        vision_config={"num_hidden_layers": 1},
    )


def _m2n_config(role: str, *, num_layers: int = NUM_LAYERS, **text_fields):
    config_text = _config(num_layers, **text_fields)
    multimodal_config = MultiModalConfig(
        language_model_only=True, limit_per_prompt={"image": 0}
    )
    config = attention_moe_vllm_config(
        connector=DEEPEP_M2N_CONNECTOR,
        compute_gate_on_attention=True,
        hf_config=config_text,
        hf_text_config=config_text,
        head_dtype=torch.float32,
        multimodal_config=multimodal_config,
        get_multimodal_config=lambda: multimodal_config,
        max_model_len=MAX_MODEL_LEN,
    )
    config.additional_config["afd"]["role"] = role
    config.cache_config.swa_bounded_replay = False
    config.kernel_config.enable_jit_warmup = False
    # Sizes vLLM's real V4.1 indexer workspace; the stand-ins ignore it.
    config.attention_config.sparse_mla_prefill_workspace_factor = 1
    return config


def _with_dbo(config):
    """``--enable-dbo``, splitting decode steps only."""
    config.parallel_config.enable_dbo = True
    config.parallel_config.dbo_prefill_token_threshold = (
        config.scheduler_config.max_num_batched_tokens + 1
    )
    return config


def _build(model_cls: type[nn.Module], config) -> nn.Module:
    with set_current_vllm_config(config):
        return model_cls(vllm_config=config)


class _Attention(nn.Module):
    """Stands in for vLLM's V4.1 sparse-MLA attention, which needs a GPU."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(1))
        # What vLLM's decoder layer and model read off the attention module.
        self.wo_b = SimpleNamespace(reduce_results=True)
        self.swa_cache_layer = SimpleNamespace(bounded_replay=False)


class _ReplayAttention(_Attention):
    """The stand-in with SWA bounded replay on, as ``--swa-bounded-replay``
    sets vLLM's attention: the model then builds its replay layers."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.swa_cache_layer = SimpleNamespace(bounded_replay=True, prefix="swa")
        self.compress_ratio = 1
        self.compressed_cache_prefix = None
        self.indexer = None


def _step_context(num_tokens: int, **additional_kwargs) -> ForwardContext:
    """A forward context as vLLM creates one for a batch of ``num_tokens``."""
    return ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        additional_kwargs=additional_kwargs,
        dp_metadata=None,
        ubatch_slices=None,
        batch_descriptor=BatchDescriptor(num_tokens=num_tokens),
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )


@pytest.fixture
def cpu_m2n(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build vLLM's DeepSeek-V4.1 modules on CPU as one CUDA DeepEP M2N rank."""
    use_cpu_moe_factory(monkeypatch)
    single_rank = SimpleNamespace(
        world_size=1,
        rank_in_group=0,
        is_first_rank=True,
        is_last_rank=True,
        device_communicator=None,
    )
    for group in ("_TP", "_PP", "_DP", "_PCP", "_EP"):
        monkeypatch.setattr(parallel_state, group, single_rank)
    monkeypatch.setattr(remote, "current_platform", SimpleNamespace(device_type="cuda"))
    monkeypatch.setattr(
        adapter, "current_platform", SimpleNamespace(is_cuda=lambda: True)
    )
    monkeypatch.setattr(adapter.native, "_select_dsv4_attn_cls", lambda _: _Attention)
    # vLLM's model keeps CUDA side streams, and its vision tower, which
    # --language-model-only stubs out, picks a GPU attention backend.
    monkeypatch.setattr(torch.cuda, "Stream", lambda *args, **kwargs: object())
    monkeypatch.setattr(adapter.native_vl, "DeepseekV4ViT", lambda _: nn.Module())
    monkeypatch.setattr(adapter.native_vl, "DeepseekV4Aligner", lambda _: nn.Module())


def test_attention_builds_vllm_v41_with_weightless_remote_experts(cpu_m2n):
    """Attention builds vLLM's DeepSeek-V4.1 model; only the routed experts
    are remote: they hold no parameters and register like native MoE layers.

    Why: the FFN role owns every routed expert, while attention, mHC, the gate
    (with its correction and vision biases) and the shared experts run on
    Attention exactly as in vLLM. vLLM's router scales the top-k weights, so
    scaling the combined output too would apply the routed scale twice.
    """
    config = _m2n_config("attention")

    model = _build(adapter.AFDDeepseekV41ForCausalLM, config)

    layer_prefix = "language_model.model.layers.0."
    names = [name for name, _ in model.named_parameters()]
    assert {
        name.removeprefix(layer_prefix)
        for name in names
        if name.startswith(layer_prefix)
    } == {
        "attn.weight",
        "attn_norm.weight",
        "ffn.gate.weight",
        "ffn.gate.e_score_correction_bias",
        "ffn.gate.bias_vl",
        "ffn.shared_experts.gate_up_proj.weight",
        "ffn.shared_experts.down_proj.weight",
        "ffn_norm.weight",
        "hc_attn_base",
        "hc_attn_fn",
        "hc_attn_scale",
        "hc_ffn_base",
        "hc_ffn_fn",
        "hc_ffn_scale",
    }
    assert not any(".experts." in name for name in names)
    experts = model.language_model.model.layers[0].ffn.experts
    assert experts.router.routed_scaling_factor == ROUTED_SCALING_FACTOR
    assert experts.routed_scaling_factor == 1.0
    assert config.compilation_config.static_all_moe_layers == [
        f"language_model.model.layers.{layer_idx}.ffn.experts"
        for layer_idx in range(NUM_LAYERS)
    ]
    assert model.get_experts_layer_indices() == tuple(range(NUM_LAYERS))
    assert adapter.v4_native.FusedMoEFactory is fused_moe.FusedMoEFactory


@pytest.mark.parametrize("dbo", [False, True], ids=["no-dbo", "dbo"])
def test_replay_layers_send_their_rows_in_the_steps_transaction(
    cpu_m2n, monkeypatch: pytest.MonkeyPatch, dbo
):
    """With SWA bounded replay on, the layers vLLM runs on a prefill step's
    replay batch send only that batch's rows, through the step's connector,
    with or without DBO.

    Why: vLLM runs those layers under the replay batch's own forward context,
    which it creates without AFD metadata; the remote experts read the
    connector from the current context, so without the step's metadata there
    the upper layers of every prefill step could not reach the FFN. Under DBO
    vLLM builds no replay layers; AFD DBO splits only decode steps, so a
    prefill step runs as one batch and keeps them.
    """
    monkeypatch.setattr(
        adapter.native, "_select_dsv4_attn_cls", lambda _: _ReplayAttention
    )
    config = _m2n_config("attention")
    if dbo:
        _with_dbo(config)
    config.cache_config.swa_bounded_replay = True
    model = _build(adapter.AFDDeepseekV41ForCausalLM, config)
    replay_layers = model.decoder_replay_layers
    # The layers themselves need a GPU: one remote FFN stage stands in for
    # them, without its DBO yield (a CUDA op), and the KV write of the first
    # replay layer is skipped.
    monkeypatch.setattr(
        remote, "maybe_apply_dbo_yield", lambda hidden_states, *, role: hidden_states
    )
    remote_stage = remote.RemoteFFNProxy(layer_idx=REPLAY_START_LAYER)
    replay_layers.run_layers = lambda hidden_states, *_: (remote_stage(hidden_states),)
    replay_layers.write_batch_kv = lambda *_: None
    events: list[tuple] = []
    step_metadata = AFDForwardContextMetadata(
        tokens_start_loc=[0],
        requests_start_loc=[0],
        stage_idx=0,
        connector=ProxyConnector(events),
        tokens_lens=[len(STEP_ROWS)],
        num_stages=1,
        transaction_id="afd-0",
        tokens_unpadded_lens=[len(STEP_ROWS)],
    )
    hidden_states = torch.tensor(STEP_ROWS).unsqueeze(1).expand(-1, HIDDEN_SIZE)
    replay_rows = torch.tensor(REPLAY_ROWS)
    replay_layers.replay_batch = ReplayBatch(
        replay_rows, _step_context(len(REPLAY_ROWS))
    )

    with override_forward_context(
        _step_context(len(STEP_ROWS), afd_metadata=step_metadata)
    ):
        (output,) = replay_layers(hidden_states)

    (_, sent, context, _), (_, _, received_stage) = events
    assert torch.equal(sent, hidden_states[replay_rows])
    assert context.metadata.layer_idx == REPLAY_START_LAYER
    assert context.metadata.stage_idx == received_stage == 0
    # ProxyConnector's reply for the replay rows; vLLM leaves the others zero.
    expected = torch.zeros_like(hidden_states)
    expected[replay_rows] = hidden_states[replay_rows] * 0.25
    assert torch.equal(output, expected)


def test_dbo_microbatch_refuses_a_replay_batch(
    cpu_m2n, monkeypatch: pytest.MonkeyPatch
):
    """Under DBO, the replay layers called from a microbatch thread with a
    replay batch set fail loudly instead of replaying it.

    Why: a replay batch is prepared for a step that runs as one batch; inside
    a microbatch it holds another batch's rows, so replaying it would run the
    upper layers on the wrong tokens.
    """
    monkeypatch.setattr(
        adapter.native, "_select_dsv4_attn_cls", lambda _: _ReplayAttention
    )
    config = _with_dbo(_m2n_config("attention"))
    config.cache_config.swa_bounded_replay = True
    replay_layers = _build(
        adapter.AFDDeepseekV41ForCausalLM, config
    ).decoder_replay_layers
    replay_layers.replay_batch = ReplayBatch(
        torch.tensor(REPLAY_ROWS), _step_context(len(REPLAY_ROWS))
    )
    hidden_states = torch.zeros(len(STEP_ROWS), HIDDEN_SIZE)

    with pytest.raises(RuntimeError, match="inside a DBO microbatch"):
        run_as_microbatch(0, partial(replay_layers, hidden_states))


@pytest.mark.parametrize("dbo", [False, True], ids=["no-dbo", "dbo"])
def test_attention_picks_the_model_state_for_its_microbatching(cpu_m2n, dbo):
    """Without DBO, Attention runs vLLM's V4.1 model state; under DBO, AFD's
    subclass, which prepares each microbatch of a split step apart.

    Why: without DBO nothing may change; under DBO vLLM's state would upload
    both microbatches' replay starts into one buffer and prepare a replay
    batch the microbatch threads share.
    """
    config = _m2n_config("attention")
    if dbo:
        _with_dbo(config)

    model = _build(adapter.AFDDeepseekV41ForCausalLM, config)

    expected = AFDDeepseekV41ModelState if dbo else DeepseekV41ModelState
    assert model.get_model_state_cls() is expected


@pytest.fixture
def step_state_model(cpu_m2n, monkeypatch: pytest.MonkeyPatch) -> nn.Module:
    """vLLM's V4.1 text model with its real sparse-MLA attention, indexers and
    an Engram layer, built on CPU as a DBO Attention rank."""
    monkeypatch.setattr(
        adapter.native, "_select_dsv4_attn_cls", lambda _: DeepseekV4FlashMLAAttention
    )
    # The n-gram hash loads the checkpoint's tokenizer; the step below passes
    # hash ids directly.
    monkeypatch.setattr(
        adapter.native, "NgramHashState", lambda *_: SimpleNamespace(lookback_depth=2)
    )
    # The Engram table reads the GPU's SM count.
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=8),
    )
    config = _with_dbo(
        _m2n_config("attention", num_layers=STEP_BUFFER_LAYERS, **STEP_BUFFER_FIELDS)
    )
    config.engram_config = EngramConfig(cpu_offload=False)
    model = _build(adapter.AFDDeepseekV41ForCausalLM, config).language_model.model
    # The table lookup is a GPU kernel: stage each row's hash ids instead.
    monkeypatch.setattr(
        model.layers[ENGRAM_LAYER].engram.embed_tokens,
        "lookup",
        lambda hash_ids, rows: rows.copy_(hash_ids[:, :, None].expand_as(rows)),
    )
    return model


def _decode_step(model: nn.Module, rows, dbo_yield) -> list:
    """One decode step of ``rows`` (one per request) through the holders of
    vLLM's step state, in vLLM's order, and what the layers read.

    As ``DeepseekV4Model.forward`` does, the Engram layer stages its rows
    before layer 0. Then, as each layer's Engram and attention would, the
    Engram layer reads its staged rows; an index source's indexer op writes
    its top-k indices, and the candidate source its candidate blocks; an
    indexer that uses candidates reads them; a compressed layer's attention
    reads the latest top-k indices. The routed experts' DBO yield ends every
    layer.
    """
    num_tokens = rows.shape[0]
    engram = model.layers[ENGRAM_LAYER].engram
    hash_ids = rows.expand(-1, engram.embed_tokens.n_hash_cols)
    engram.prepare_embeddings(hash_ids)
    reads = []
    for layer_idx, layer in enumerate(model.layers):
        if layer.engram is not None:
            reads.append(layer.engram.embed(hash_ids).clone())
        attn = layer.attn
        if attn.indexer is not None:
            indexer_op = attn.indexer.indexer_op
            if indexer_op.candidate_write:
                indexer_op.candidate_blocks[:num_tokens] = rows + layer_idx
            elif indexer_op.candidate_blocks is not None:
                reads.append(indexer_op.candidate_blocks[:num_tokens].clone())
            indexer_op.topk_indices_buffer[:num_tokens] = rows + layer_idx
        if attn.compress_ratio > 0:
            reads.append(attn.topk_indices_buffer[:num_tokens].clone())
        dbo_yield()
    return reads


def _same_reads(reads: list, expected: list) -> bool:
    return len(reads) == len(expected) and all(
        torch.equal(read, value) for read, value in zip(reads, expected, strict=True)
    )


def test_dbo_microbatches_keep_their_own_step_state(step_state_model):
    """Two microbatches of a decode step, handing over at the routed experts'
    yield after every layer, read the same Engram rows, top-k indices and
    candidate blocks as each microbatch run alone, and as the same rows run
    as one batch.

    Why: vLLM's V4.1 stages the Engram rows before layer 0, and its index and
    candidate sources write buffers that later layers read; with one copy,
    the second microbatch's writes replace the first's before its later
    layers read them, and its attention silently reads another request's
    sparse indices.
    """
    model = step_state_model
    whole = _decode_step(model, DECODE_ROWS, lambda: None)
    alone = {
        ubatch_id: run_as_microbatch(
            ubatch_id,
            partial(_decode_step, model, DECODE_ROWS[rows], lambda: None),
        )
        for ubatch_id, rows in enumerate(MICROBATCH_ROWS)
    }
    turns = MicrobatchTurns()

    interleaved = run_microbatch_threads(
        lambda i: _decode_step(
            model, DECODE_ROWS[MICROBATCH_ROWS[i]], turns.yield_from_this_thread
        ),
        turns,
    )

    for ubatch_id, rows in enumerate(MICROBATCH_ROWS):
        assert _same_reads(interleaved[ubatch_id], alone[ubatch_id])
        assert _same_reads(interleaved[ubatch_id], [read[rows] for read in whole])


def test_attention_loads_every_checkpoint_tensor_but_the_experts(cpu_m2n):
    """Attention drops the routed-expert tensors and loads the rest with
    vLLM's loader, which also drops the MTP drafter and the stubbed vision
    tower.

    Why: the remote experts own no parameters, so an expert tensor that
    reached them would fail the load.
    """
    model = _build(adapter.AFDDeepseekV41ForCausalLM, _m2n_config("attention"))
    gate = torch.randn(NUM_EXPERTS, HIDDEN_SIZE)
    weights = [
        (f"{LAYER}.ffn.gate.weight", gate),
        (f"{LAYER}.ffn.gate.bias", torch.randn(NUM_EXPERTS)),
        (f"{LAYER}.ffn.gate.bias_vl", torch.randn(NUM_EXPERTS)),
        (
            f"{LAYER}.ffn.shared_experts.w1.weight",
            torch.randn(MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE),
        ),
        (
            f"{LAYER}.ffn.experts.5.w1.weight",
            torch.randn(MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE),
        ),
        (f"{LAYER}.ffn.experts.5.w1.scale", torch.randn(MOE_INTERMEDIATE_SIZE, 1)),
        (f"{LAYER}.attn_norm.weight", torch.randn(HIDDEN_SIZE)),
        ("mtp.0.ffn.experts.0.w1.weight", torch.randn(1)),
        ("vision.blocks.0.attn.wo.weight", torch.randn(1)),
        ("head.weight", torch.randn(VOCAB_SIZE, HIDDEN_SIZE)),
    ]

    loaded = model.load_weights(weights)

    prefix = "language_model.model.layers.3."
    assert loaded == {
        f"{prefix}ffn.gate.weight",
        f"{prefix}ffn.gate.e_score_correction_bias",
        f"{prefix}ffn.gate.bias_vl",
        f"{prefix}ffn.shared_experts.gate_up_proj.weight",
        f"{prefix}attn_norm.weight",
        "language_model.lm_head.weight",
    }
    assert torch.equal(model.language_model.model.layers[3].ffn.gate.weight, gate)


def test_real_checkpoint_tensors_split_between_the_roles(cpu_m2n):
    """Over the real checkpoint's name patterns, Attention keeps every text
    tensor but the routed experts, the FFN only the routed experts, and
    neither the MTP drafter.

    Why: a tensor both roles load wastes memory, and one neither loads leaves
    a parameter unset.
    """
    model = _build(adapter.AFDDeepseekV41ForCausalLM, _m2n_config("attention"))
    ffn = adapter.AFDDeepseekV41RoutedExperts.experts_spec.is_routed_expert_weight
    roles = {(True, False): "attention", (False, True): "ffn", (False, False): None}

    def attention(name: str) -> bool:
        mapped = model.hf_to_vllm_mapper.map_name(name)
        return mapped is not None and not adapter._is_expert_weight(name)

    owners = {
        name: roles.get((attention(name), ffn(name)), "both")
        for names in CHECKPOINT_PATTERNS.values()
        for name in names
    }

    assert owners == {
        name: owner for owner, names in CHECKPOINT_PATTERNS.items() for name in names
    }


def test_ffn_shell_builds_and_loads_only_the_experts(cpu_m2n):
    """The FFN role builds only vLLM's experts of every layer, at their native
    paths, with the model's clamped SiLU, and loads the per-expert checkpoint
    tensors into them.

    Why: Attention owns everything else, including about 185 GiB of Engram
    tables; the FFN runs the routes it receives with vLLM's experts kernel.
    """
    shell = _build(adapter.AFDDeepseekV41RoutedExperts, _m2n_config("ffn"))
    w1 = torch.randn(MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE)
    w3 = torch.randn(MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE)
    w2 = torch.randn(HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE)

    loaded = shell.load_weights(
        [
            (f"{LAYER}.ffn.experts.5.w1.weight", w1),
            (f"{LAYER}.ffn.experts.5.w3.weight", w3),
            (f"{LAYER}.ffn.experts.5.w2.weight", w2),
            (f"{LAYER}.ffn.gate.weight", torch.randn(1)),
            (f"{LAYER}.ffn.shared_experts.w1.weight", torch.randn(1)),
            ("layers.1.engram.embed.weight", torch.randn(1)),
            ("mtp.0.ffn.experts.0.w1.weight", torch.randn(1)),
            ("embed.weight", torch.randn(1)),
        ]
    )

    expert_paths = (
        "ffn.experts.routed_experts.w13_weight",
        "ffn.experts.routed_experts.w2_weight",
    )
    assert {name for name, _ in shell.named_parameters()} == {
        f"model.layers.{layer_idx}.{path}"
        for layer_idx in range(NUM_LAYERS)
        for path in expert_paths
    }
    assert loaded == {f"model.layers.3.{path}" for path in expert_paths}
    experts = shell.get_routed_experts(3)
    assert torch.equal(experts.w13_weight[5, :MOE_INTERMEDIATE_SIZE], w1)
    assert torch.equal(experts.w13_weight[5, MOE_INTERMEDIATE_SIZE:], w3)
    assert torch.equal(experts.w2_weight[5], w2)
    assert experts.activation == MoEActivation.SILU
    assert experts.moe_config.swiglu_limit == SWIGLU_LIMIT
    assert shell.get_experts_layer_indices() == tuple(range(NUM_LAYERS))


def test_ffn_shell_keeps_the_mxfp4_scale_bytes(cpu_m2n):
    """The FFN loads the checkpoint's E8M0 expert scales as their raw bytes.

    Why: vLLM's MXFP4 expert parameter holds the exponent bytes, and a numeric
    copy of the float8_e8m0fnu values would store other bytes. vLLM's own V4.1
    loader converts them itself; the experts-only shell relies on vLLM's MXFP4
    weight loader.
    """
    config = _m2n_config("ffn", num_layers=2)
    config.quant_config = DeepseekV4FP8Config.from_config(MXFP4_QUANTIZATION)
    shell = _build(adapter.AFDDeepseekV41RoutedExperts, config)
    scales = shell.get_routed_experts(1).w13_weight_scale
    # w1 fills the first half of the fused w13 rows.
    rows = scales.shape[1] // 2
    exponents = torch.randint(100, 140, (rows, scales.shape[2]), dtype=torch.uint8)

    shell.load_weights(
        [("layers.1.ffn.experts.5.w1.scale", exponents.view(torch.float8_e8m0fnu))]
    )

    assert torch.equal(scales[5, :rows], exponents)


def _supported_scope(*, is_attention: bool = True) -> SimpleNamespace:
    """A platform, AFD config and vLLM config that the V4.1 check accepts."""
    return SimpleNamespace(
        platform=SimpleNamespace(is_cuda=lambda: True),
        afd=SimpleNamespace(
            connector=DEEPEP_M2N_CONNECTOR, is_attention_server=is_attention
        ),
        vllm=SimpleNamespace(
            kernel_config=SimpleNamespace(moe_backend="auto"),
            parallel_config=SimpleNamespace(
                enable_dbo=False,
                use_ubatching=False,
                data_parallel_size=2,
                dbo_prefill_token_threshold=SCOPE_BATCHED_TOKENS + 1,
            ),
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=SCOPE_BATCHED_TOKENS
            ),
            speculative_config=None,
            lora_config=None,
            additional_config={},
            model_config=SimpleNamespace(
                multimodal_config=SimpleNamespace(language_model_only=True)
            ),
        ),
    )


def _set_setting(scope: SimpleNamespace, setting: str, value) -> None:
    """Set one dotted ``setting`` of a ``_supported_scope``."""
    *parents, field = setting.split(".")
    target = scope
    for parent in parents:
        target = getattr(target, parent)
    setattr(target, field, value)


@pytest.mark.parametrize(
    ("setting", "value", "message"),
    [
        ("platform.is_cuda", lambda: False, "requires CUDA"),
        ("afd.connector", "P2pNcclAFDConnector", "requires DeepEPM2NAFDConnector"),
        ("vllm.kernel_config.moe_backend", "deep_gemm_mega_moe", "MegaMoE"),
        (
            "vllm.speculative_config",
            v41_speculative_config(method="mtp"),
            "only DSpark",
        ),
        (
            "vllm.speculative_config",
            v41_speculative_config(architecture="DSparkDraftModel"),
            "own drafter",
        ),
        (
            "vllm.speculative_config",
            v41_speculative_config(model="another-org/DeepSeek-V4.1-Flash"),
            "own drafter",
        ),
        (
            "vllm.speculative_config",
            v41_speculative_config(revision="refs/pr/1"),
            "own drafter",
        ),
        (
            "vllm.speculative_config",
            v41_speculative_config(target_revision="refs/pr/1"),
            "own drafter",
        ),
        (
            "vllm.speculative_config",
            v41_speculative_config(adaptive=True),
            "adaptive verification",
        ),
        ("vllm.lora_config", SimpleNamespace(), "LoRA"),
        (
            "vllm.additional_config",
            {"decode_backend": "latency_specialized"},
            "decode_backend=auto",
        ),
        (
            "vllm.model_config.multimodal_config.language_model_only",
            False,
            "--language-model-only",
        ),
    ],
    ids=[
        "not-cuda",
        "p2p",
        "megamoe",
        "other-speculator",
        "other-drafter",
        "other-checkpoint",
        "drafter-revision-only",
        "target-revision-only",
        "adaptive-verification",
        "lora",
        "specialized-decode",
        "image-input",
    ],
)
def test_unsupported_modes_fail_closed(
    monkeypatch: pytest.MonkeyPatch, setting, value, message
):
    """Why: these modes are outside the validated CUDA DeepEP M2N scope.
    MegaMoE and the specialized decode run vLLM's experts past the remote
    ones. Of the speculators, only the target checkpoint's own DSpark drafter
    runs on Attention alone; vLLM gives a draft from another model or revision
    the same architecture name, and with a revision on the target only it
    loads the draft from the default one. Adaptive verification profiles the
    target without the FFN's control data."""
    scope = _supported_scope()
    _set_setting(scope, setting, value)
    monkeypatch.setattr(adapter, "current_platform", scope.platform)

    with pytest.raises(RuntimeError, match=message):
        adapter._validate_supported_config(scope.vllm, scope.afd)


@pytest.mark.parametrize(
    ("is_attention", "setting", "value", "message"),
    [
        (True, None, None, None),
        (False, "vllm.parallel_config.data_parallel_size", 4, None),
        (True, "vllm.parallel_config.enable_dbo", False, "pass --enable-dbo"),
        (False, "vllm.parallel_config.enable_dbo", False, "pass --enable-dbo"),
        (
            True,
            "vllm.parallel_config.dbo_prefill_token_threshold",
            SCOPE_BATCHED_TOKENS,
            "splits only decode steps",
        ),
        (
            True,
            "vllm.speculative_config",
            v41_speculative_config(),
            "DBO does not support speculative decoding",
        ),
        (True, "vllm.parallel_config.data_parallel_size", 4, "DP 2 or less"),
    ],
    ids=[
        "attention",
        "ffn-dp4",
        "ubatching-without-dbo",
        "ffn-ubatching-without-dbo",
        "splits-prefill",
        "dspark",
        "attention-dp4",
    ],
)
def test_dbo_scope(
    monkeypatch: pytest.MonkeyPatch, is_attention, setting, value, message
):
    """DBO runs only with --enable-dbo, at Attention DP 1 or 2, without
    speculative decoding, and splits only decode steps; the FFN role follows
    Attention's split at any DP size.

    Why: vLLM's workspace manager has a slot per microbatch only with
    --enable-dbo; DSpark drafts from hidden states both microbatches write; a
    split prefill would hash its second microbatch's first Engram n-grams
    from the wrong history and lose bounded replay; larger Attention DP sizes
    are outside the measured scope.
    """
    scope = _supported_scope(is_attention=is_attention)
    _set_setting(scope, "vllm.parallel_config.enable_dbo", True)
    _set_setting(scope, "vllm.parallel_config.use_ubatching", True)
    if setting is not None:
        _set_setting(scope, setting, value)
    monkeypatch.setattr(adapter, "current_platform", scope.platform)

    if message is None:
        adapter._validate_supported_config(scope.vllm, scope.afd)
    else:
        with pytest.raises(RuntimeError, match=message):
            adapter._validate_supported_config(scope.vllm, scope.afd)


def test_ffn_role_ignores_attention_only_settings(monkeypatch: pytest.MonkeyPatch):
    """Why: the FFN service builds vLLM's config with no attention and no
    multimodal settings, so only Attention's settings can reject it."""
    scope = _supported_scope(is_attention=False)
    scope.vllm.model_config.multimodal_config = None
    monkeypatch.setattr(adapter, "current_platform", scope.platform)

    adapter._validate_supported_config(scope.vllm, scope.afd)


@pytest.mark.parametrize("is_attention", [True, False], ids=["attention", "ffn"])
def test_only_attention_runs_the_dspark_drafter(
    monkeypatch: pytest.MonkeyPatch, is_attention
):
    """Attention accepts V4.1's own DSpark drafter; the FFN role refuses any
    speculative config.

    Why: the drafter runs whole on Attention and never reaches the FFN, which
    holds only the target's experts.
    """
    scope = _supported_scope(is_attention=is_attention)
    scope.vllm.speculative_config = v41_speculative_config()
    monkeypatch.setattr(adapter, "current_platform", scope.platform)

    if is_attention:
        adapter._validate_supported_config(scope.vllm, scope.afd)
    else:
        with pytest.raises(RuntimeError, match="Attention role only"):
            adapter._validate_supported_config(scope.vllm, scope.afd)


def test_drafter_experts_stay_whole_on_each_attention_rank(
    cpu_m2n, monkeypatch: pytest.MonkeyPatch
):
    """Inside the drafter scope, vLLM's experts layer holds all 128 drafter
    experts on a rank whose DP group has two ranks with expert parallelism on,
    and vLLM's factory is back afterwards.

    Why: AFD Attention runs with expert parallelism over its DP ranks; the
    drafter's experts sharded there would exchange tokens between the
    Attention ranks at every draft step.
    """
    monkeypatch.setattr(
        parallel_state,
        "_DP",
        SimpleNamespace(
            world_size=2,
            rank_in_group=1,
            is_first_rank=False,
            is_last_rank=True,
            device_communicator=None,
        ),
    )
    config = _m2n_config("attention")
    config.parallel_config.enable_expert_parallel = True

    with set_current_vllm_config(config), adapter.use_local_drafter_experts():
        experts = adapter.v4_native.FusedMoEFactory(
            num_experts=128,
            top_k=3,
            hidden_size=HIDDEN_SIZE,
            intermediate_size=MOE_INTERMEDIATE_SIZE,
            prefix="mtp.0.ffn.experts",
            ckpt_names=("w1", "w2", "w3"),
        )

    parallel = experts.moe_config.moe_parallel_config
    assert experts.routed_experts.local_num_experts == 128
    assert experts.routed_experts.w13_weight.shape[0] == 128
    assert (parallel.use_ep, parallel.dp_size) == (False, 1)
    assert adapter.v4_native.FusedMoEFactory is fused_moe.FusedMoEFactory
