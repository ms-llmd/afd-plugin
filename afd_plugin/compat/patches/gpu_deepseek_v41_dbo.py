# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CUDA DeepSeek-V4.1 DBO: each microbatch keeps its own step state.

Upstream pin: vLLM v0.34.0, 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca.

vLLM's DBO runs a step's two microbatches in two threads that hand over at
the AFD routed experts' yield, between the dispatch and the combine of every
MoE layer. vLLM's NVIDIA V4.1 model keeps state that one layer writes and a
later layer reads, so with a yield in between the other microbatch would
overwrite it:

* the sparse attention's top-k indices (``DeepseekV4Model.topk_indices_buffer``):
  an index-source layer's indexer writes them, the compressed layers up to the
  next index source read them (``vllm/models/deepseek_v41/attention.py``,
  ``nvidia/flashmla.py``);
* the candidate blocks (``candidate_block_buffer``): the candidate-source
  indexer writes them, later indexers read them;
* each Engram layer's staged rows and prefetch event
  (``common/engram.py``, ``Engram.staged_rows`` and ``_prefetch_done``):
  ``DeepseekV4Model.forward`` stages them before layer 0, the Engram layer
  reads them;
* the lookback token ids, one row per request of the whole batch, which vLLM
  hands to both microbatches unsliced (``ubatch_utils.slice_model_inputs``);
* the replay starts the model state uploads for a batch's prefills, and the
  replay batch of SWA bounded replay.

``install_microbatch_state`` gives every module attribute that holds one of
the step buffers (or an Engram prefetch event) one value per microbatch,
chosen by vLLM's ``dbo_current_ubatch_id()`` each time the attribute is read,
as vLLM's shared-experts output slot is. Microbatch 0's value is vLLM's own, so
a step that runs as one batch reads what it reads without DBO. CUDA graph
capture runs each microbatch in its own thread, so each microbatch's graph
records its own buffers. ``AFDDeepseekV41ModelState`` and
``use_v41_ubatch_preparation`` cover the runner-side state.

Removal tracking: vLLM 0.34.0 rejects DBO for V4.1 with Engram
(``VllmConfig._resolve_and_verify_engram_config``) and builds no replay layers
under microbatching; no upstream PR makes the model's step state per
microbatch. Remove this module when vLLM keeps V4.1's step buffers, staged
Engram rows and lookback rows per microbatch and builds the replay layers for
steps that run as one batch. The indexer SM lease is
https://github.com/vllm-project/vllm/pull/60732, as for DeepSeek-V4.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import MethodType
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.nn as nn
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.models.deepseek_v41.attention import DeepseekV4Attention
from vllm.models.deepseek_v41.nvidia import model as native
from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadataBuilder
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker import ubatching
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.ubatch_utils import UBatchState
from vllm.v1.worker.utils import AttentionGroup

from afd_plugin.forward_context import get_afd_metadata_from_forward_context

if TYPE_CHECKING:
    from afd_plugin.v1.worker.attention_model_runner_v2 import AFDAttentionModelRunnerV2

# Where a holder keeps its per-microbatch values: attribute name -> one value
# per microbatch, microbatch 0's being vLLM's.
_MICROBATCH_VALUES = "_afd_microbatch_values"

StepState = torch.Tensor | torch.cuda.Event


class _PerMicrobatch:
    """One attribute with one value per DBO microbatch.

    A data descriptor on the holder's AFD subclass, so it shadows the holder's
    own attribute: a read returns the value of the microbatch whose thread
    reads, and microbatch 0's (vLLM's) outside microbatch threads.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    def __get__(
        self, holder: nn.Module | None, owner: type | None = None
    ) -> "StepState | _PerMicrobatch":
        if holder is None:
            return self
        values = vars(holder)[_MICROBATCH_VALUES][self.name]
        return values[ubatching.dbo_current_ubatch_id()]

    def __set__(self, holder: nn.Module, value: StepState) -> None:
        raise AttributeError(
            f"{type(holder).__name__}.{self.name} holds one value per DBO "
            "microbatch and is not reassigned"
        )


class _EmptyStageGuard(DeepseekV4Attention):
    """vLLM's V4.1 attention, skipped on a DBO stage of padding rows only."""

    # Patch reason: with Attention DP2 a rank whose batch holds fewer than
    # half the tokens its peer pads it to runs a second microbatch of padding
    # rows only (eager: vLLM runs no microbatch graph then). vLLM's V4.1
    # attention handles requests without query tokens next to others, as SWA
    # bounded replay leaves them, but not a batch without any real token: the
    # indexer and compressor have no such case.
    # Patch functionality: return zero attention output for that stage, as
    # the DeepSeek-V4 guard does (gpu_deepseek_v4_dbo._PaddingStageGuard), so
    # the decoder layer still runs its mHC and remote FFN steps. Graph capture
    # keeps full attention: vLLM's dummy capture inputs give every stage real
    # tokens.
    # Signature: matches DeepseekV4Attention.forward at vLLM 62d4bc3,
    # vllm/models/deepseek_v41/attention.py; no added parameters.
    # Delegation: other stages call vLLM's forward through super().
    # Removal: when vLLM's V4.1 attention runs a batch without real tokens.
    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # ### PATCH START: a stage of padding rows only skips attention.
        afd_metadata = get_afd_metadata_from_forward_context()
        if (
            afd_metadata is not None
            and afd_metadata.num_stages > 1
            and afd_metadata.tokens_unpadded_lens == [0]
        ):
            return torch.zeros_like(hidden_states)
        # ### PATCH END: a stage of padding rows only skips attention.
        return super().forward(positions, hidden_states, llama_4_scaling)


def _microbatch_class(
    native_cls: type[nn.Module],
    names: tuple[str, ...],
    classes: dict[tuple[type[nn.Module], tuple[str, ...]], type[nn.Module]],
) -> type[nn.Module]:
    """The AFD subclass of ``native_cls`` whose ``names`` hold one value per
    microbatch; attention also gets the empty-stage guard."""
    key = (native_cls, names)
    if key not in classes:
        bases: tuple[type, ...] = (native_cls,)
        if issubclass(native_cls, DeepseekV4Attention):
            bases = (_EmptyStageGuard, native_cls)
        classes[key] = type(
            f"AFDMicrobatch{native_cls.__name__}",
            bases,
            {"__module__": __name__, **{name: _PerMicrobatch(name) for name in names}},
        )
    return classes[key]


def _held_step_buffers(
    module: nn.Module,
    copies: dict[int, tuple[torch.Tensor, ...]],
    storages: set[int],
) -> dict[str, tuple[StepState, ...]]:
    """The attributes of ``module`` that hold a step buffer, with its copies.

    ``storages`` are the step buffers' storage addresses. Fails on a view of a
    step buffer or one kept inside a container (registered buffers included):
    a per-microbatch attribute cannot redirect those.
    """
    held: dict[str, tuple[StepState, ...]] = {}
    for name, value in vars(module).items():
        if isinstance(value, torch.Tensor):
            if id(value) in copies:
                held[name] = copies[id(value)]
            elif value.untyped_storage().data_ptr() in storages:
                raise RuntimeError(
                    f"AFD DeepSeek-V4.1 DBO cannot give {type(module).__name__}."
                    f"{name}, a view of a step buffer, one copy per microbatch"
                )
        elif isinstance(value, (list, tuple, dict)):
            items = value.values() if isinstance(value, dict) else value
            if any(id(item) in copies for item in items):
                raise RuntimeError(
                    f"AFD DeepSeek-V4.1 DBO cannot give the step buffer kept in "
                    f"{type(module).__name__}.{name} one copy per microbatch"
                )
    return held


def install_microbatch_state(model: native.DeepseekV4Model, num_ubatches: int) -> None:
    """Give each DBO microbatch its own copy of the model's step state.

    Every module attribute that holds vLLM's top-k indices, candidate blocks
    or an Engram layer's staged rows, and each Engram prefetch event, reads
    from then on the copy of the microbatch whose thread reads it. Microbatch
    0's copy is vLLM's own. The attention layers also skip a stage of padding
    rows only (``_EmptyStageGuard``).
    """
    if _MICROBATCH_VALUES in vars(model):
        raise RuntimeError("AFD DeepSeek-V4.1 microbatch state is already installed")
    layers = model.layers[model.start_layer : model.end_layer]
    engrams = [layer.engram for layer in layers if layer.engram is not None]
    # Tables split over the DP group exchange each step's rows through the
    # model's EngramBatch buffers or per-layer collectives; only tables each
    # replica holds whole (the default, shared host tables) read local rows.
    if model.engram_batch is not None or any(
        engram.embed_tokens.dp_size > 1 for engram in engrams
    ):
        raise RuntimeError(
            "AFD DeepSeek-V4.1 DBO needs Engram tables that each DP replica "
            "holds whole (the default --engram-config); DP-sharded tables "
            "exchange each step's rows through buffers the microbatches share"
        )
    # The DSpark drafter reads the hidden states both microbatches write.
    if model._mtp_hidden_buffer is not None:
        raise RuntimeError(
            "AFD DeepSeek-V4.1 DBO does not support speculative decoding"
        )
    buffers = [model.topk_indices_buffer, *(engram.staged_rows for engram in engrams)]
    if model.candidate_block_buffer is not None:
        buffers.append(model.candidate_block_buffer)
    copies = {
        id(buffer): (
            buffer,
            *(torch.empty_like(buffer) for _ in range(num_ubatches - 1)),
        )
        for buffer in buffers
    }
    storages = {buffer.untyped_storage().data_ptr() for buffer in buffers}
    holders = {
        module: _held_step_buffers(module, copies, storages)
        for module in model.modules()
    }
    for engram in engrams:
        # Set only with the tables in host memory, whose lookups prefetch.
        if engram._prefetch_done is not None:
            holders[engram]["_prefetch_done"] = (
                engram._prefetch_done,
                *(torch.cuda.Event() for _ in range(num_ubatches - 1)),
            )
    classes: dict[tuple[type[nn.Module], tuple[str, ...]], type[nn.Module]] = {}
    for module, values in holders.items():
        if not values and not isinstance(module, DeepseekV4Attention):
            continue
        for name in values:
            del vars(module)[name]
        vars(module)[_MICROBATCH_VALUES] = values
        module.__class__ = _microbatch_class(
            type(module), tuple(sorted(values)), classes
        )


# Upstream: vLLM v0.34.0, vllm/models/deepseek_v41/nvidia/model.py,
# DeepseekV4Model._decoder_replay_supported.
# Commit: 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
# Patch reason: vLLM builds no decoder replay layers under microbatching,
# because the replay batch cannot follow a microbatch's rows; AFD DBO splits
# only decode steps, whose rows never trim, so prefill steps that run as one
# batch can keep SWA bounded replay.
# Patch functionality: the same checks without the microbatching one. A split
# step prepares no replay batch (AFDDeepseekV41ModelState), and the AFD replay
# layers refuse one inside a microbatch thread (AFDDecoderReplayLayers).
# Signature: matches upstream; no added parameters.
def _decoder_replay_supported(self, vllm_config: VllmConfig, cut: int) -> bool:
    """Whether this rank may replay from layer ``cut`` on; warns when not."""
    # ### PATCH START: microbatching keeps the replay layers.
    # (vLLM reads vllm_config.parallel_config here for the microbatching check.)
    # ### PATCH END: microbatching keeps the replay layers.
    spec_config = vllm_config.speculative_config
    draft_config = spec_config.draft_model_config if spec_config else None
    draft_hf_config = getattr(draft_config, "hf_config", None)
    draft_window = getattr(draft_hf_config, "sliding_window", None)
    draft_layer_types = getattr(draft_hf_config, "layer_types", None) or ()
    window = self.config.sliding_window
    if self.start_layer > cut or self.end_layer < self.config.num_hidden_layers:
        reason = (
            "the pipeline stage holding the last KV source layer must also "
            "hold every layer after it"
        )
    # ### PATCH START: microbatching keeps the replay layers.
    elif self.use_sequence_parallel:
        reason = (
            "the replay-layer batch shrinks per rank, which sequence "
            "parallelism cannot follow"
        )
    # ### PATCH END: microbatching keeps the replay layers.
    elif any(i >= cut for i in getattr(self.config, "engram_layer_ids", ())):
        reason = "an Engram layer sits at or after the last KV source layer"
    elif draft_config is not None and (
        draft_window is None
        or draft_window > window
        or any(t != "sliding_attention" for t in draft_layer_types)
    ):
        reason = (
            f"the drafter (sliding window {draft_window}) reads hidden states "
            f"outside the target's {window}-token window"
        )
    else:
        return True
    native.logger.warning_once("Decoder SWA bounded replay is off: %s.", reason)
    return False


@contextmanager
def keep_decoder_replay_with_microbatches() -> Iterator[None]:
    """Let vLLM's V4.1 model build its replay layers under DBO while one model
    is constructed; restores vLLM's check on exit, also on error."""
    model_cls = native.DeepseekV4Model
    vllm_check = vars(model_cls)["_decoder_replay_supported"]
    model_cls._decoder_replay_supported = _decoder_replay_supported
    try:
        yield
    finally:
        model_cls._decoder_replay_supported = vllm_check


class AFDDeepseekV41ModelState(DeepseekV41ModelState):
    """vLLM's V4.1 model state, preparing a split step's microbatches apart.

    Under DBO, vLLM prepares each microbatch of a split step through
    ``prepare_attn`` with its ``ubatch_idx`` (``UBatchRunner.prepare``);
    ``microbatch_preparation`` marks those calls. Each microbatch then uploads
    its replay starts to a buffer of its own, so no microbatch's attention
    metadata points at the other's, and none gets a replay batch: the replay
    layers run inside a microbatch thread on all its rows. Every other call,
    including each step that runs as one batch, is vLLM's.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        num_ubatches = vllm_config.parallel_config.num_ubatches
        # Microbatch 0 keeps vLLM's buffer, which a whole step uses too.
        self._microbatch_replay_starts = (
            self._replay_start,
            *(torch.zeros_like(self._replay_start) for _ in range(num_ubatches - 1)),
        )
        self._preparing_microbatches = False

    @contextmanager
    def microbatch_preparation(self) -> Iterator[None]:
        """Mark the ``prepare_attn`` calls of one split step's microbatches."""
        if self._preparing_microbatches:
            raise RuntimeError("AFD DeepSeek-V4.1 is already preparing microbatches")
        self._preparing_microbatches = True
        try:
            yield
        finally:
            self._preparing_microbatches = False

    # Patch reason: vLLM uploads every prepare_attn call's replay starts into
    # one buffer, which the second microbatch of a split step overwrites
    # after the first one's metadata was built from it.
    # Patch functionality: a microbatch uploads into its own buffer
    # (microbatch 0: vLLM's); the rest of vLLM's preparation is unchanged.
    # Signature: matches DeepseekV41ModelState.prepare_attn at vLLM 62d4bc3,
    # vllm/models/deepseek_v41/nvidia/model_state.py; no added parameters.
    # Delegation: vLLM's method runs in super() with the buffer swapped in.
    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        # ### PATCH START: a microbatch's own replay starts.
        batch_replay_start = self._replay_start
        if self._preparing_microbatches:
            self._replay_start = self._microbatch_replay_starts[ubatch_idx]
        try:
            return super().prepare_attn(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                for_capture=for_capture,
                ubatch_idx=ubatch_idx,
                model_specific_attn_metadata=model_specific_attn_metadata,
            )
        finally:
            self._replay_start = batch_replay_start
        # ### PATCH END: a microbatch's own replay starts.

    # Patch reason: vLLM would prepare a replay batch for each microbatch into
    # the one replay-layers object both microbatch threads read; a split step
    # also keeps the replay batch a previous step left.
    # Patch functionality: a microbatch gets no replay batch, after checking
    # that none of its prefills is one bounded replay trims (more rows than the
    # window): a split step is a uniform decode, so a prefill there is one
    # new prompt token. A step that runs as one batch is vLLM's.
    # Signature: matches DeepseekV41ModelState._prepare_replay_batch at vLLM
    # 62d4bc3; no added parameters.
    def _prepare_replay_batch(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        replay_start: torch.Tensor,
        capture_desc: BatchExecutionDescriptor | None = None,
    ) -> None:
        if not self._preparing_microbatches:
            return super()._prepare_replay_batch(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                replay_start,
                capture_desc,
            )
        # ### PATCH START: a microbatch runs the replay layers on all its rows.
        layers = self.decoder_replay_layers
        assert layers is not None
        layers.replay_batch = None
        num_reqs = input_batch.num_reqs
        query_lens = np.diff(input_batch.query_start_loc_np[: num_reqs + 1])
        prefill_lens = query_lens[input_batch.is_prefilling_np[:num_reqs]]
        if (prefill_lens > layers.window).any():
            raise RuntimeError(
                "AFD DeepSeek-V4.1 DBO split a step with a prefill longer than "
                f"the {layers.window}-token replay window; only decode steps "
                "may split (--dbo-prefill-token-threshold above "
                "--max-num-batched-tokens)"
            )
        # ### PATCH END: a microbatch runs the replay layers on all its rows.


@contextmanager
def use_v41_ubatch_preparation(runner: "AFDAttentionModelRunnerV2") -> Iterator[None]:
    """Prepare and run CUDA V4.1 microbatches with their own step state."""
    ubatch_runner = runner.ubatch_runner
    assert ubatch_runner is not None
    # The AFD V4.1 model picks this state under DBO (get_model_state_cls).
    model_state = cast(AFDDeepseekV41ModelState, runner.model_state)
    state = vars(ubatch_runner)
    had_prepare = "prepare" in state
    previous_prepare = state.get("prepare")
    original_prepare = ubatch_runner.prepare
    had_begin = "begin_capturable_run" in state
    previous_begin = state.get("begin_capturable_run")
    original_begin = ubatch_runner.begin_capturable_run

    # Patch reason: vLLM's indexer builders plan DeepGEMM's paged MQA logits
    # for every physical SM, while DBO runs DeepGEMM on the SMs it leaves to
    # compute (as for DeepSeek-V4, vllm#60732); vLLM's model state also cannot
    # tell a microbatch's prepare_attn call from a whole batch's.
    # Patch functionality: lease the UBatchRunner compute budget to the
    # indexer builders and mark the microbatch preparation on the model state,
    # restoring both even on failure. vLLM's slicing, metadata and FULL replay
    # are unchanged.
    # Signature: matches UBatchRunner.prepare in vllm/v1/worker/gpu/
    # ubatch_utils.py at vLLM 62d4bc3; no added parameters. Delegation keeps
    # vLLM's preparation in the bound method. Remove with vllm#60732 and when
    # the V4.1 model state prepares microbatches on its own.
    def prepare(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        batch_desc: BatchExecutionDescriptor,
        dp_sync_state: DPSyncState | None = None,
        for_capture: bool = False,
    ) -> UBatchState:
        # ### PATCH START: indexer SM lease and marked microbatch preparation.
        leases: list[tuple[DeepseekV32IndexerMetadataBuilder, int]] = []
        try:
            for groups in self.attn_groups:
                for group in groups:
                    for stage in range(self.num_ubatches):
                        builder = group.get_metadata_builder(stage)
                        if isinstance(builder, DeepseekV32IndexerMetadataBuilder):
                            leases.append((builder, builder.num_sms))
                            builder.num_sms = self.sm_control.compute_sms
            with model_state.microbatch_preparation():
                return original_prepare(
                    input_batch,
                    block_tables,
                    slot_mappings,
                    batch_desc,
                    dp_sync_state,
                    for_capture,
                )
        finally:
            # Reverse order also restores correctly if groups share a builder.
            for builder, num_sms in reversed(leases):
                builder.num_sms = num_sms
        # ### PATCH END: indexer SM lease and marked microbatch preparation.

    # Patch reason: vLLM hands both microbatches the whole batch's lookback
    # token ids, one row per request, while each microbatch's Engram hash
    # numbers its requests from 0.
    # Patch functionality: each microbatch's model call gets the rows from its
    # first request on. A captured graph keeps that view; FULL replay splits a
    # batch where its capture did and refills the same buffer in place.
    # Signature: matches UBatchRunner.begin_capturable_run in vllm/v1/worker/
    # gpu/ubatch_utils.py at vLLM 62d4bc3; the callable takes vLLM's open
    # model-input dictionary. Remove when vLLM slices per-request inputs.
    def begin_capturable_run(
        self,
        model: Any,
        model_inputs: dict[str, Any],
        ubatch_state: UBatchState,
        for_capture: bool = False,
    ) -> Callable[[], Any]:
        # ### PATCH START: each microbatch's own lookback rows.
        lookback = model_inputs.get("lookback_token_ids")
        if lookback is None:
            return original_begin(
                model, model_inputs, ubatch_state, for_capture=for_capture
            )
        first_requests = [s.request_slice.start for s in ubatch_state.slices]

        def microbatch_model(**model_kwargs: Any) -> Any:
            first_request = first_requests[ubatching.dbo_current_ubatch_id()]
            model_kwargs["lookback_token_ids"] = lookback[first_request:]
            return model(**model_kwargs)

        return original_begin(
            microbatch_model, model_inputs, ubatch_state, for_capture=for_capture
        )
        # ### PATCH END: each microbatch's own lookback rows.

    ubatch_runner.prepare = MethodType(prepare, ubatch_runner)
    ubatch_runner.begin_capturable_run = MethodType(begin_capturable_run, ubatch_runner)
    try:
        yield
    finally:
        if had_begin:
            ubatch_runner.begin_capturable_run = previous_begin
        else:
            del ubatch_runner.begin_capturable_run
        if had_prepare:
            ubatch_runner.prepare = previous_prepare
        else:
            del ubatch_runner.prepare


__all__ = [
    "AFDDeepseekV41ModelState",
    "install_microbatch_state",
    "keep_decoder_replay_with_microbatches",
    "use_v41_ubatch_preparation",
]
