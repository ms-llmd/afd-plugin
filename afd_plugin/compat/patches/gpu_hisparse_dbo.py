# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""HiSparse under CUDA GLM-5.x DBO on vLLM 0.34.0.

Upstream pin: 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca.

HiSparse keeps the attention KV on the host and a hot copy on the GPU. Each
layer's runtime and cache handle hold the state of the running forward (batch
sizes, swap rows, staged-swap flags), and index rank-wide tables (request
state, block tables, resident slot mapping) with the request and token rows of
that forward. DBO micro-batches interleave layer by layer on those same
objects and count their rows from zero, so the second micro-batch reads and
overwrites the first one's rows. Native vLLM 0.34 DBO has the same gap.

``install_hisparse_ubatch_state`` keeps the native runtimes, handles and
index groups and makes their attributes resolve per micro-batch. Per-forward
state gets one value per micro-batch, next to the native one of the step
thread; a step-thread write also drops the micro-batches' values, so a reset
between steps leaves none behind. Rank-wide buffers resolve to the calling micro-batch's rows, at its
token or request offset in the parent batch; these are views, so the residency
kernel on the side stream needs no extra GPU work to wait for. Native forward
code is not copied, apart from the swap-row allocation and the swap reset.

``use_hisparse_step_metadata`` gives the connector the whole step's view that
host mirroring needs: MRV2 hands it no attention metadata on a micro-batched
step.

Upstream fix: https://github.com/vllm-project/vllm/pull/71629. Remove when
the pinned vLLM contains it.
"""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from types import MethodType
from typing import TYPE_CHECKING

import torch
from vllm.forward_context import ForwardContext
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonMetadata,
)
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
from vllm.v1.hisparse.runtime import HiSparseCacheHandle, HiSparseRuntime
from vllm.v1.worker.gpu.kv_connector import KVConnector
from vllm.v1.worker.ubatching import dbo_current_ubatch_id, dbo_enabled

from afd_plugin.forward_context import get_afd_metadata_from_forward_context

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention

_PER_UBATCH_PREFIX = "_afd_per_ubatch_"

# Per-forward state and the value a micro-batch reads before it writes one.
_RUNTIME_FORWARD_STATE: dict[str, object] = {
    "_layer_ready_event": None,
    "_swap_staged": False,
    "_swap_step": 0,
}
_HANDLE_FORWARD_STATE: dict[str, object] = {
    "dummy_batch": False,
    "decode_batch": False,
    "prefetch_decode_group": False,
    "num_actual_tokens": 0,
    "num_decode_tokens": 0,
    "req_id_per_token": None,
    "host_mirror_required": False,
    # Row mirrors cover the whole step: the step thread submits them once
    # every micro-batch has written its rows.
    "submit_layer_mirror": None,
}


def ubatch_rows(buffer: torch.Tensor, per_request: bool = False) -> torch.Tensor:
    """The calling micro-batch's rows of a buffer the rank indexes by the
    parent batch's tokens, or by its requests."""
    if not dbo_enabled():
        return buffer
    stage = get_afd_metadata_from_forward_context()
    assert stage is not None
    starts = stage.requests_start_loc if per_request else stage.tokens_start_loc
    return buffer[starts[0] :] if starts[0] else buffer


class _PerUBatch:
    """An attribute with one value per micro-batch.

    The step thread prepares and finishes the whole step around the
    micro-batches and keeps the native instance attribute. Its writes drop the
    micro-batches' values: they belong to a forward that has ended.
    """

    def __init__(self, name: str, default: object) -> None:
        self.name = name
        self.default = default

    def __get__(self, obj: object, owner: type | None = None) -> object:
        if obj is None:
            return self
        if not dbo_enabled():
            return vars(obj)[self.name]
        values = vars(obj).get(f"{_PER_UBATCH_PREFIX}{self.name}", {})
        return values.get(dbo_current_ubatch_id(), self.default)

    def __set__(self, obj: object, value: object) -> None:
        if not dbo_enabled():
            vars(obj)[self.name] = value
            vars(obj).pop(f"{_PER_UBATCH_PREFIX}{self.name}", None)
            return
        values = vars(obj).setdefault(f"{_PER_UBATCH_PREFIX}{self.name}", {})
        values[dbo_current_ubatch_id()] = value


class _UBatchRows:
    """A rank-wide buffer that a micro-batch reads from its own first row."""

    def __init__(self, name: str, per_request: bool = False) -> None:
        self.name = name
        self.per_request = per_request

    def __get__(self, obj: object, owner: type | None = None) -> object:
        if obj is None:
            return self
        try:
            buffer = vars(obj)[self.name]
        except KeyError:
            raise AttributeError(self.name) from None
        return buffer if buffer is None else ubatch_rows(buffer, self.per_request)

    def __set__(self, obj: object, value: object) -> None:
        vars(obj)[self.name] = value

    def __delete__(self, obj: object) -> None:
        try:
            del vars(obj)[self.name]
        except KeyError:
            raise AttributeError(self.name) from None


# Patch reason: native swap rows start at row 0 of the group's swap workspace
# for every forward, so both micro-batches would stage into the same rows.
# Patch functionality: a micro-batch takes the rows of its tokens in the parent
# batch.
# Signature: matches HiSparseRuntime._step_rows in vllm/v1/hisparse/runtime.py
# at vLLM v0.34.0 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca.
def _step_rows(self, num_tokens: int) -> slice:
    start = self._swap_step * num_tokens
    # ### PATCH START: offset a micro-batch into the parent batch's rows.
    if dbo_enabled():
        stage = get_afd_metadata_from_forward_context()
        assert stage is not None
        start += stage.tokens_start_loc[0]
    # ### PATCH END: offset a micro-batch into the parent batch's rows.
    stop = start + num_tokens
    if stop > self.max_swap_rows:
        raise ValueError(
            "HiSparse swap rows exceed the configured speculative decode "
            f"capacity: stop={stop}, capacity={self.max_swap_rows}."
        )
    self._swap_step += 1
    return slice(start, stop)


# Patch reason: native begin_forward resets the swap step only, so a swap a
# micro-batch staged and never consumed would be taken for the next forward's.
# Patch functionality: reset the whole swap state of the calling forward.
# Signature: matches HiSparseRuntime.begin_forward in
# vllm/v1/hisparse/runtime.py at vLLM v0.34.0
# 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca.
def begin_forward(self) -> None:
    self._swap_step = 0
    # ### PATCH START: reset the staged flag with the step.
    self._swap_staged = False
    # ### PATCH END: reset the staged flag with the step.


def install_hisparse_ubatch_state() -> None:
    """Make native HiSparse state resolve per DBO micro-batch.

    Binds the vLLM classes of this process, so it holds for the target model
    and for an MTP draft model, whose forward runs on the step thread.
    """
    for name, default in _RUNTIME_FORWARD_STATE.items():
        setattr(HiSparseRuntime, name, _PerUBatch(name, default))
    for name, default in _HANDLE_FORWARD_STATE.items():
        setattr(HiSparseCacheHandle, name, _PerUBatch(name, default))
    # A micro-batch numbers its requests from zero, so it reads the request
    # tables from its first request.
    for name in ("request_state_indices", "hot_block_table"):
        setattr(HiSparseRuntime, name, _UBatchRows(name, per_request=True))
    HiSparseCacheHandle.source_block_table = _UBatchRows(
        "source_block_table", per_request=True
    )
    HiSparseCacheHandle.slot_mapping = _UBatchRows("slot_mapping")
    # Micro-batches interleave between a group's leader and its followers.
    for name in ("physical_topk_indices", "valid_topk_counts"):
        setattr(HiSparseMLAIndexGroup, name, _UBatchRows(name))
    HiSparseRuntime._step_rows = _step_rows
    HiSparseRuntime.begin_forward = begin_forward


@dataclass(frozen=True)
class _StepMetadata:
    """What the connector reads of one layer's metadata for a whole step."""

    num_actual_tokens: int
    num_decode_tokens: int
    num_reqs: int
    max_query_len: int
    req_id_per_token: torch.Tensor


def _merge_ubatch_metadata(parts: list[SparseMLACommonMetadata]) -> _StepMetadata:
    """One layer's metadata for a whole step, from its micro-batches.

    Only uniform decode steps are micro-batched, so every request of the step
    holds the same number of rows. The micro-batches' request counts cannot be
    summed: one that falls inside the DP padding is clamped onto real requests.
    """
    num_tokens = sum(part.num_actual_tokens for part in parts)
    query_len = max(part.max_query_len for part in parts)
    req_ids = parts[0].req_id_per_token
    req_id_per_token = torch.arange(
        num_tokens, dtype=req_ids.dtype, device=req_ids.device
    )
    if query_len > 1:
        req_id_per_token //= query_len
    return _StepMetadata(
        num_actual_tokens=num_tokens,
        num_decode_tokens=sum(part.num_decode_tokens for part in parts),
        num_reqs=num_tokens // max(query_len, 1),
        max_query_len=query_len,
        req_id_per_token=req_id_per_token,
    )


@contextmanager
def use_hisparse_step_metadata(
    connector: KVConnector,
    forward_contexts: list[ForwardContext],
    layers: Mapping[str, "MLAAttention"],
) -> Iterator[None]:
    """Give host mirroring the whole step's view of a micro-batched step.

    ``layers`` maps each attention layer's name to the layer. The micro-batches
    prepare their own state inside the forward, and a FULL graph replay
    prepares none, so the step thread prepares the group leaders from the
    micro-batches' metadata before the connector mirrors the written rows.
    """
    state = vars(connector)
    had_override = "finish_forward" in state
    previous_override = state.get("finish_forward")
    original_finish = connector.finish_forward
    attn_metadata = [context.attn_metadata for context in forward_contexts]

    # Patch reason: native MRV2 passes the connector no attention metadata on
    # a micro-batched step, so the native finish mirrors nothing.
    # Patch functionality: prepare the native handles for the whole step, then
    # run the native finish unchanged.
    # Signature: matches KVConnector.finish_forward in
    # vllm/v1/worker/gpu/kv_connector.py at vLLM v0.34.0
    # 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca.
    def finish_forward(self) -> None:
        # ### PATCH START: prepare the whole step's mirror metadata.
        merged: dict[int, _StepMetadata] = {}
        for layer_name, first in attn_metadata[0].items():
            if not isinstance(first, SparseMLACommonMetadata):
                continue
            cache = layers[layer_name].hisparse_cache
            if cache is None or not cache.runtime.is_group_leader:
                continue
            parts = [metadata[layer_name] for metadata in attn_metadata]
            # Layers that share an attention group share one metadata object.
            step = merged.get(id(first))
            if step is None:
                step = merged[id(parts[0])] = _merge_ubatch_metadata(parts)
            cache.prepare_group_for_batch(step)
        # ### PATCH END: prepare the whole step's mirror metadata.
        original_finish()

    connector.finish_forward = MethodType(finish_forward, connector)
    try:
        yield
    finally:
        if had_override:
            connector.finish_forward = previous_override
        else:
            del connector.finish_forward


__all__ = [
    "install_hisparse_ubatch_state",
    "ubatch_rows",
    "use_hisparse_step_metadata",
]
