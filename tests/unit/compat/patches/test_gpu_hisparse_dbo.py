# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Per-micro-batch HiSparse state for GLM-5.x DBO."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

if TYPE_CHECKING:
    import torch
else:
    torch = pytest.importorskip("torch")

pytest.importorskip("vllm")

from vllm.model_executor.layers.attention.sparse_mla_attention import (  # noqa: E402
    SparseMLACommonMetadata,
)
from vllm.v1.hisparse.runtime import (  # noqa: E402
    HiSparseCacheHandle,
    HiSparseRuntime,
)

from afd_plugin.compat.patches import gpu_hisparse_dbo as patch  # noqa: E402

# Micro-batch 1 starts at request 2, token 3 of the parent batch.
UBATCH_STARTS = ((0, 0), (2, 3))


@pytest.fixture
def run_as(monkeypatch):
    """Run the test body as a micro-batch thread, or as the step thread."""
    patch.install_hisparse_ubatch_state()

    def run_as(ubatch_id: int | None) -> None:
        monkeypatch.setattr(patch, "dbo_enabled", lambda: ubatch_id is not None)
        if ubatch_id is None:
            return
        request_start, token_start = UBATCH_STARTS[ubatch_id]
        stage = SimpleNamespace(
            requests_start_loc=[request_start], tokens_start_loc=[token_start]
        )
        monkeypatch.setattr(patch, "dbo_current_ubatch_id", lambda: ubatch_id)
        monkeypatch.setattr(
            patch, "get_afd_metadata_from_forward_context", lambda: stage
        )

    run_as(None)
    return run_as


def _metadata(num_tokens: int, num_reqs: int, max_query_len: int = 1):
    metadata = SparseMLACommonMetadata.__new__(SparseMLACommonMetadata)
    metadata.num_actual_tokens = num_tokens
    metadata.num_decode_tokens = num_tokens
    metadata.num_reqs = num_reqs
    metadata.max_query_len = max_query_len
    metadata.req_id_per_token = torch.arange(num_tokens, dtype=torch.int32)
    return metadata


def _handle(eager_host_mirror: bool = False) -> HiSparseCacheHandle:
    runtime = SimpleNamespace(
        is_group_leader=True,
        eager_host_mirror=eager_host_mirror,
        begin_forward=MagicMock(),
        max_num_reqs=4,
        max_swap_rows=4,
    )
    handle = HiSparseCacheHandle(runtime)
    handle.view = SimpleNamespace(cache=None)
    handle.slot_mapping = torch.arange(10, 14)
    return handle


def test_micro_batches_keep_their_own_forward_state(run_as):
    """DBO interleaves micro-batches layer by layer over one cache handle."""
    handle = _handle()
    submit_layer_mirror = MagicMock()
    handle.submit_layer_mirror = submit_layer_mirror

    for ubatch_id, num_tokens in ((0, 3), (1, 1)):
        run_as(ubatch_id)
        handle.prepare_group_for_batch(_metadata(num_tokens, num_tokens))

    # Each micro-batch writes its own rows of the parent batch's slot mapping.
    run_as(0)
    assert handle.write_target(4, 4)[1].tolist() == [10, 11, 12]
    run_as(1)
    assert handle.write_target(4, 4)[1].tolist() == [13]
    # Row mirrors cover the whole step, so only the step thread submits them.
    assert handle.submit_layer_mirror is None
    run_as(None)
    assert handle.submit_layer_mirror is submit_layer_mirror
    assert handle.num_actual_tokens == 0
    assert handle.slot_mapping.tolist() == [10, 11, 12, 13]
    # A reset from the step thread leaves no micro-batch state behind.
    handle.num_actual_tokens = 0
    run_as(0)
    assert handle.num_actual_tokens == 0


def test_micro_batch_reads_rank_tables_from_its_first_row(run_as):
    runtime = HiSparseRuntime.__new__(HiSparseRuntime)
    runtime.index_group = SimpleNamespace(
        shared_topk=SimpleNamespace(physical_topk_indices=torch.empty(4, 1))
    )
    runtime._swap_step = 0
    runtime.request_state_indices = torch.tensor([2, 0, 3, 1])
    # Unbound storage stays unbound: the native rebind path deletes it.
    assert not hasattr(runtime, "hot_block_table")
    runtime.hot_block_table = torch.arange(4).view(4, 1)

    run_as(1)
    assert runtime.request_state_indices.tolist() == [3, 1]
    assert runtime.hot_block_table.tolist() == [[2], [3]]
    # Swap rows are the micro-batch's token rows of the parent batch.
    assert runtime._step_rows(1) == slice(3, 4)
    # A new forward does not inherit a swap the previous one left staged.
    runtime._swap_staged = True
    runtime.begin_forward()
    assert not runtime._swap_staged
    with pytest.raises(ValueError, match="swap rows exceed"):
        runtime._step_rows(2)

    run_as(None)
    assert runtime.request_state_indices.tolist() == [2, 0, 3, 1]
    assert runtime._step_rows(4) == slice(0, 4)


def test_step_thread_prepares_the_whole_step_for_host_mirroring(run_as):
    """MRV2 gives the connector no metadata on a micro-batched step."""
    handle = _handle(eager_host_mirror=True)
    native_finish = MagicMock()
    connector = SimpleNamespace(finish_forward=native_finish)
    # The second micro-batch lies in the DP padding of a FULL graph: its
    # request slice is clamped onto the last real request.
    forward_contexts = [
        SimpleNamespace(attn_metadata={"layer": _metadata(1, 1)}),
        SimpleNamespace(attn_metadata={"layer": _metadata(1, 2, 0)}),
    ]
    layers = {"layer": SimpleNamespace(hisparse_cache=handle)}

    with patch.use_hisparse_step_metadata(connector, forward_contexts, layers):
        connector.finish_forward()

        native_finish.assert_called_once_with()
        assert handle.decode_batch and handle.host_mirror_required
        assert handle.num_actual_tokens == 2
        assert handle.req_id_per_token.tolist() == [0, 1]
    assert connector.finish_forward is native_finish
