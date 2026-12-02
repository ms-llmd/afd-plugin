# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""SiLU-and-mul between the two BF16 expert GEMMs, on received rows only.

DeepEP's expanded dispatch sizes the receive buffer for the worst case: each
token's top-k rows plus one ``expert_alignment`` of padding per local expert,
with every expert's rows starting on an aligned row. In decode most rows are
padding between expert groups, so a step over the whole buffer costs as much
at one request as at a full batch.

``silu_mul_weighted_bf16`` reads each expert's end from ``recv_count_psum`` on
the GPU, so it needs no host sync and works inside CUDA graphs, and it writes
only the rows that hold a token. It also multiplies each row by its top-k
weight: the second GEMM is linear, so its output comes out weighted and
combine needs no separate multiply. Rows it skips keep whatever ``out`` held;
combine never reads them.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

BLOCK_ROWS = 32
BLOCK_COLS = 256
# Above any row index; the end assigned to the experts past the last one.
NO_EXPERT_END = 2**31 - 1


@triton.jit
def _silu_mul_weighted_kernel(
    gate_up_ptr,
    topk_weights_ptr,
    psum_ptr,
    out_ptr,
    num_rows,
    num_experts,
    expert_alignment,
    stride_gate_up,
    stride_out,
    intermediate: tl.constexpr,
    experts_pow2: tl.constexpr,
    block_rows: tl.constexpr,
    block_cols: tl.constexpr,
    no_expert_end: tl.constexpr,
):
    rows = (tl.program_id(0) * block_rows + tl.arange(0, block_rows)).to(tl.int64)
    experts = tl.arange(0, experts_pow2)
    ends = tl.load(
        psum_ptr + experts, mask=experts < num_experts, other=no_expert_end
    ).to(tl.int64)
    # A row belongs to the first expert whose rows end after it; it holds a
    # token if it is not in the padding before that expert's aligned start.
    ended = ends[None, :] <= rows[:, None]
    expert = tl.sum(ended.to(tl.int32), axis=1)
    previous_end = tl.max(tl.where(ended, ends[None, :], 0), axis=1)
    start = (previous_end + expert_alignment - 1) // expert_alignment * expert_alignment
    received = (expert < num_experts) & (rows >= start) & (rows < num_rows)
    if tl.max(received.to(tl.int32), axis=0) == 0:
        return
    cols = tl.program_id(1) * block_cols + tl.arange(0, block_cols)
    mask = received[:, None] & (cols < intermediate)[None, :]
    gate_ptrs = gate_up_ptr + rows[:, None] * stride_gate_up + cols[None, :]
    gate = tl.load(gate_ptrs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(gate_ptrs + intermediate, mask=mask, other=0.0).to(tl.float32)
    weights = tl.load(topk_weights_ptr + rows, mask=received, other=0.0)
    y = gate / (1.0 + tl.exp(-gate)) * up * weights.to(tl.float32)[:, None]
    tl.store(
        out_ptr + rows[:, None] * stride_out + cols[None, :],
        y.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def silu_mul_weighted_bf16(
    gate_up: torch.Tensor,
    recv_count_psum: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_alignment: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """``out[r] = silu(gate[r]) * up[r] * topk_weights[r]`` on received rows.

    ``gate_up``: ``[M, 2I]`` BF16 rows of the first GEMM. ``recv_count_psum``:
    ``[E]`` end of each local expert's rows. ``topk_weights``: one weight per
    received row (at least ``M`` entries). ``out``: ``[M, I]`` BF16; rows that
    hold no token are left as they are.
    """
    num_rows, intermediate_x2 = gate_up.shape
    intermediate = intermediate_x2 // 2
    num_experts = recv_count_psum.shape[0]
    if num_rows == 0 or num_experts == 0:
        return out
    grid = (triton.cdiv(num_rows, BLOCK_ROWS), triton.cdiv(intermediate, BLOCK_COLS))
    _silu_mul_weighted_kernel[grid](
        gate_up,
        topk_weights,
        recv_count_psum,
        out,
        num_rows,
        num_experts,
        expert_alignment,
        gate_up.stride(0),
        out.stride(0),
        intermediate=intermediate,
        experts_pow2=triton.next_power_of_2(num_experts),
        block_rows=BLOCK_ROWS,
        block_cols=BLOCK_COLS,
        no_expert_end=NO_EXPERT_END,
    )
    return out
