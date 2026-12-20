# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU doubles for stage-input and indexer-plan ownership, not device execution,
and microbatch threads that take turns at the DBO yield."""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from typing import TypeVar

import torch
from vllm.forward_context import ForwardContext
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadataBuilder
from vllm.v1.worker import ubatching
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.ubatch_utils import (
    UBatchState,
    create_ubatch_slices,
    slice_model_inputs,
)

T = TypeVar("T")

TEST_PHYSICAL_SMS = 8
TEST_COMPUTE_SMS = 6


class IndexerMetadataBuilder(DeepseekV32IndexerMetadataBuilder):
    """CPU planner stand-in exposing the concrete native builder's budget seam."""

    def __init__(self):
        self.num_sms = TEST_PHYSICAL_SMS

    def build_schedule(self, positions):
        # Expose the leased budget at the metadata boundary; no kernel simulation.
        return torch.full((self.num_sms + 1,), positions[0], dtype=torch.int32)


class AttentionMetadataState:
    def __init__(self):
        self.prepare_error: Exception | None = None

    def prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ):
        if self.prepare_error is not None:
            raise self.prepare_error
        metadata = {}
        for group_index, group in enumerate(kv_cache_config.kv_cache_groups):
            builder = attn_groups[group_index][0].get_metadata_builder(ubatch_idx)
            group_metadata = SimpleNamespace(
                positions=input_batch.positions,
                slot_mapping=slot_mappings[group_index],
                decode=SimpleNamespace(
                    schedule_metadata=builder.build_schedule(input_batch.positions)
                ),
            )
            metadata.update({layer: group_metadata for layer in group.layer_names})
        return metadata


class MicrobatchMetadataState(AttentionMetadataState):
    """``AttentionMetadataState`` with the AFD V4.1 model state's microbatch
    scope; records, per ``prepare_attn`` call, whether it ran inside it."""

    def __init__(self):
        super().__init__()
        self._preparing = False
        self.prepared_as_microbatch: list[bool] = []

    @contextmanager
    def microbatch_preparation(self) -> Iterator[None]:
        self._preparing = True
        try:
            yield
        finally:
            self._preparing = False

    def prepare_attn(self, *args, **kwargs):
        self.prepared_as_microbatch.append(self._preparing)
        return super().prepare_attn(*args, **kwargs)


class PreparedUBatchRunner:
    """Exercise the native prepare/begin interfaces without CUDA threads."""

    num_ubatches = 2

    def __init__(self, model_state, kv_cache_config):
        self.model_state = model_state
        self.kv_cache_config = kv_cache_config
        self.stage = 1
        self.sm_control = SimpleNamespace(compute_sms=TEST_COMPUTE_SMS)
        self.attn_groups = []
        for _ in kv_cache_config.kv_cache_groups:
            builders = [IndexerMetadataBuilder() for _ in range(self.num_ubatches)]
            self.attn_groups.append(
                [SimpleNamespace(get_metadata_builder=builders.__getitem__)]
            )

    def prepare(
        self,
        input_batch,
        block_tables,
        slot_mappings,
        batch_desc,
        dp_sync_state=None,
        for_capture=False,
    ):
        cg_mode = batch_desc.cg_mode
        slices = create_ubatch_slices(input_batch, self.num_ubatches)
        contexts = []
        for stage, ubatch_slice in enumerate(slices):
            slots = slot_mappings[:, ubatch_slice.token_slice]
            metadata = self.model_state.prepare_attn(
                replace(
                    input_batch,
                    positions=input_batch.positions[ubatch_slice.token_slice],
                ),
                cg_mode,
                block_tables,
                slots,
                self.attn_groups,
                self.kv_cache_config,
                for_capture=for_capture,
                ubatch_idx=stage,
            )
            contexts.append(
                ForwardContext(
                    no_compile_layers={},
                    attn_metadata=metadata,
                    slot_mapping=build_slot_mappings_by_layer(
                        slots, self.kv_cache_config
                    ),
                    additional_kwargs={"platform_stage": stage},
                )
            )
        return UBatchState(slices, contexts)

    def begin_capturable_run(
        self,
        model,
        model_inputs,
        ubatch_state,
        for_capture=False,
    ):
        # A retained callable proves input-address ownership/freshness only;
        # this is deliberately not a fake CUDA graph or scheduling test.
        def finish():
            return model(
                **slice_model_inputs(
                    model_inputs,
                    ubatch_state.slices[self.stage].token_slice,
                )
            )

        return finish


class NPUAttentionMetadataState:
    """Expose the vLLM 0.30 attention-preparation signature on CPU."""

    def __init__(self):
        self.prepare_error = None

    def prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
    ):
        if self.prepare_error is not None:
            raise self.prepare_error
        return {
            "kv0": SimpleNamespace(
                positions=input_batch.positions,
                slot_mapping=slot_mappings[0],
                stage=ubatch_idx,
            )
        }


class PreparedNPUUBatchRunner:
    """Build native stage contexts without CUDA state or scheduling."""

    num_ubatches = 2

    def __init__(self, model_state, kv_cache_config):
        self.model_state = model_state
        self.kv_cache_config = kv_cache_config

    def prepare(
        self,
        input_batch,
        block_tables,
        slot_mappings,
        batch_desc,
        dp_sync_state=None,
        for_capture=False,
    ):
        cg_mode = batch_desc.cg_mode
        uniform_token_count = (
            None if dp_sync_state is None else dp_sync_state.uniform_token_count
        )
        slices = create_ubatch_slices(
            input_batch, self.num_ubatches, uniform_token_count
        )
        contexts = []
        for stage, ubatch_slice in enumerate(slices):
            slots = slot_mappings[:, ubatch_slice.token_slice]
            metadata = self.model_state.prepare_attn(
                replace(
                    input_batch,
                    positions=input_batch.positions[ubatch_slice.token_slice],
                ),
                cg_mode,
                block_tables,
                slots,
                [],
                self.kv_cache_config,
                for_capture=for_capture,
                ubatch_idx=stage,
            )
            contexts.append(
                ForwardContext(
                    no_compile_layers={},
                    attn_metadata=metadata,
                    slot_mapping={"kv0": slots[0]},
                    additional_kwargs={"platform_stage": stage},
                )
            )
        return UBatchState(slices, contexts)


# Bounds every handoff; the threads never wait this long.
MICROBATCH_HANDOFF_TIMEOUT_S = 30


class MicrobatchTurns:
    """Threads take turns as vLLM's microbatch threads do: one runs at a time
    and hands over at AFD's DBO yield, in microbatch order."""

    def __init__(self, ubatch_ids: tuple[int, ...] = (0, 1)) -> None:
        self._condition = threading.Condition()
        self._order = ubatch_ids
        self._turn = ubatch_ids[0]
        self._done = dict.fromkeys(ubatch_ids, False)

    def wait_turn(self, ubatch_id: int) -> None:
        with self._condition:
            assert self._condition.wait_for(
                lambda: self._turn == ubatch_id, MICROBATCH_HANDOFF_TIMEOUT_S
            )

    def _peer(self, ubatch_id: int) -> int:
        return self._order[(self._order.index(ubatch_id) + 1) % len(self._order)]

    def yield_to_peer(self, ubatch_id: int) -> None:
        peer = self._peer(ubatch_id)
        with self._condition:
            if self._done[peer]:
                return
            self._turn = peer
            self._condition.notify_all()
            assert self._condition.wait_for(
                lambda: self._turn == ubatch_id, MICROBATCH_HANDOFF_TIMEOUT_S
            )

    def yield_from_this_thread(self) -> None:
        """The DBO yield of the calling microbatch thread."""
        self.yield_to_peer(ubatching.dbo_current_ubatch_id())

    def finish(self, ubatch_id: int) -> None:
        with self._condition:
            self._done[ubatch_id] = True
            self._turn = self._peer(ubatch_id)
            self._condition.notify_all()


def run_microbatch_threads(
    run_microbatch: Callable[[int], T],
    turns: MicrobatchTurns,
    ubatch_ids: tuple[int, ...] = (0, 1),
) -> dict[int, T]:
    """Run ``run_microbatch(ubatch_id)`` in one thread per microbatch,
    registered as vLLM's ``UBatchContext`` registers them so that
    ``dbo_current_ubatch_id()`` works, taking turns at ``turns``' yields.
    Returns each microbatch's result; fails on the first microbatch error."""
    results: dict[int, T] = {}
    errors: dict[int, BaseException] = {}

    def run(ubatch_id: int) -> None:
        ubatching._THREAD_ID_TO_CONTEXT[threading.get_ident()] = ubatch_id
        turns.wait_turn(ubatch_id)
        try:
            results[ubatch_id] = run_microbatch(ubatch_id)
        except BaseException as error:  # noqa: BLE001 - reported below
            errors[ubatch_id] = error
        finally:
            turns.finish(ubatch_id)

    threads = [threading.Thread(target=run, args=(i,)) for i in ubatch_ids]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(MICROBATCH_HANDOFF_TIMEOUT_S)
    finally:
        for thread in threads:
            ubatching._THREAD_ID_TO_CONTEXT.pop(thread.ident, None)
    if errors:
        raise next(iter(errors.values()))
    return results


def run_as_microbatch(ubatch_id: int, run: Callable[[], T]) -> T:
    """Run ``run`` alone in a thread registered as microbatch ``ubatch_id``."""
    return run_microbatch_threads(
        lambda _: run(), MicrobatchTurns((ubatch_id,)), (ubatch_id,)
    )[ubatch_id]
