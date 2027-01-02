# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""vLLM's Standard contract on the FFN: the ``standard`` wire.

``Standard``-format experts kernels are not specified
for ``-1`` ids or padding rows. vLLM runs them under EP only
with the allgather all2all: every id is a valid expert and the layer's
expert map sends experts held elsewhere to ``-1``.

``StandardWorkerPrepareAndFinalize`` reads the same received rows as the
``deepep_v2`` wire the same way, with no host read: inactive routes and
padding rows become a sentinel expert ``E`` (one past the layer's experts),
which one extra expert map entry sends to ``-1``.
"""

from __future__ import annotations

from typing import Final

import torch
import vllm.model_executor.layers.fused_moe.modular_kernel as mk

from afd_plugin.connectors.metadata import RoutedRows
from afd_plugin.model_executor.ffn.gpu.wires.deep_v2 import (
    DeepEPV2WorkerPrepareAndFinalize,
)


class StandardWorkerPrepareAndFinalize(DeepEPV2WorkerPrepareAndFinalize):
    """vLLM's Standard contract on rows the connector already received."""

    wire = "standard"
    FORMAT = mk.FusedMoEActivationFormat.Standard

    @property
    def inactive_id(self) -> int:
        """The sentinel expert ``E``; ``kernel_expert_space`` maps it to
        ``-1``."""
        return self.num_experts

    def kernel_expert_space(
        self, expert_map: torch.Tensor | None
    ) -> tuple[int, torch.Tensor | None]:
        """``E + 1`` experts and the layer's expert map (every expert local
        without EP) with the sentinel's entry, ``-1``, appended."""
        if expert_map is None:
            expert_map = torch.arange(self.num_experts, dtype=torch.int32)
        sentinel = expert_map.new_full((1,), -1)
        return self.num_experts + 1, torch.cat((expert_map, sentinel))


__all__ = ["StandardWorkerPrepareAndFinalize"]


_FLASH_EP_SIZE: Final = 4
_FLASH_LOCAL_EXPERTS: Final = 128
_FLASH_TOP_K: Final = 10
_FLASH_LATENT_SIZE: Final = 1536
_FLASH_INTERMEDIATE_SIZE: Final = 7168


class FlashInferMXFP4PrepareAndFinalize(DeepEPV2WorkerPrepareAndFinalize):
    """FlashInfer filters global IDs by the rank's contiguous expert range.

    The kernel ignores the expert map, so Marlin's extra map entry cannot
    mask a row. Use a valid ID outside this rank for each inactive slot.
    """

    wire = "flashinfer_ep4"
    FORMAT = mk.FusedMoEActivationFormat.Standard

    @property
    def inactive_id(self) -> int:
        return 0 if self.rank_expert_offset else self.num_local_experts

    def post_init_setup(self, fused_experts: mk.FusedMoEExperts) -> None:
        super().post_init_setup(fused_experts)
        cfg = fused_experts.moe_config
        ep = cfg.moe_parallel_config
        if (
            ep.ep_size != _FLASH_EP_SIZE
            or self.num_local_experts != _FLASH_LOCAL_EXPERTS
            or cfg.num_local_experts != self.num_local_experts
            or self.num_experts != _FLASH_EP_SIZE * _FLASH_LOCAL_EXPERTS
            or cfg.num_experts != self.num_experts
            or self.rank_expert_offset != ep.ep_rank * self.num_local_experts
            or cfg.experts_per_token != _FLASH_TOP_K
            or cfg.hidden_dim != _FLASH_LATENT_SIZE
            or cfg.intermediate_size_per_partition != _FLASH_INTERMEDIATE_SIZE
        ):
            raise ValueError("FlashInfer MXFP4 receive requires linear Flash EP4")

    def _global_ids(self, rows: RoutedRows) -> torch.Tensor:
        if (
            rows.top_k != _FLASH_TOP_K
            or rows.topk_ids is None
            or rows.psum_recv_per_rank is None
            or rows.x_scale is not None
            or rows.x.dtype != torch.bfloat16
        ):
            raise ValueError(
                "FlashInfer MXFP4 requires BF16 token rows with a prefix sum"
            )
        return super()._global_ids(rows)
