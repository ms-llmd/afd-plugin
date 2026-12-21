# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""The FFN service in ``AsyncAfdEPConnector`` async mode.

Async mode runs the FFN only here, on the standalone FFN service, never as a
``vllm serve`` FFN Worker. ``GPUFFNAsyncRoutedExpertsModelRunner`` drives the
steps without a control plane, and ``AsyncAfdEPFFNBackend`` adapts the
service lifecycle to its agreed stop step. ``create_backend`` selects this
backend when the launch sets ``AsyncAfdEPConnector`` with ``async: true``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

import torch
from vllm.config import VllmConfig

from afd_plugin.connectors import AFDConnectorBase
from afd_plugin.connectors.gpu.deepep_m2n.async_connector import AsyncAfdEPConnector
from afd_plugin.ffn_faas.platforms.gpu.backend import DeepEPM2NFFNBackend
from afd_plugin.v1.worker.cuda_graph import AFDCUDAGraphPolicy
from afd_plugin.v1.worker.ffn_routed_experts_model_runner import (
    GPUFFNRoutedExpertsModelRunner,
)

logger = logging.getLogger(__name__)

# ``_cuda_graphs`` key of the whole-step graph (the base shutdown resets it).
ASYNC_STEP_GRAPH_KEY = ("async_step",)


class GPUFFNAsyncRoutedExpertsModelRunner(GPUFFNRoutedExpertsModelRunner):
    """Runs every step without a control plane; the data plane drives it.

    A step is every MoE layer on every lane, in the sync runner's order. Its
    first dispatch waits on the GPU until every Attention rank has sent, so
    the loop is "run the step, synchronize, repeat". The first step runs
    eagerly: it serves Attention's first forward and compiles the expert
    kernels and grows the allocator, so nothing is warmed on fake rows. With
    CUDA graphs on, the runner then captures one whole-step graph (capture
    launches nothing, so it needs no peers) and replays it for every later
    step. ``AsyncAfdEPFFNBackend`` calls ``execute_connector_driven_step``
    until it returns False, then ``drain``, with the connector's default
    ``FFNExecutionSession``.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        *,
        afd_cudagraph_policy: AFDCUDAGraphPolicy,
    ) -> None:
        super().__init__(vllm_config, device, afd_cudagraph_policy=afd_cudagraph_policy)
        self.session = self.connector.ffn_session()
        self._first_step = True
        self._steps_done = 0
        self._stage_ids: list[int] = []

    def _check_connector(self, connector: AFDConnectorBase) -> None:
        if not (
            isinstance(connector, AsyncAfdEPConnector) and connector.connector_driven
        ):
            raise TypeError(
                f"{type(connector).__name__} is not a connector-driven "
                "AsyncAfdEPConnector; use GPUFFNRoutedExpertsModelRunner",
            )

    @property
    def async_connector(self) -> AsyncAfdEPConnector:
        connector = self.connector
        assert isinstance(connector, AsyncAfdEPConnector)
        return connector

    def initialize_afd_connector(self) -> None:
        super().initialize_afd_connector()
        # Lanes are contiguous from 0; every lane runs every step.
        self._stage_ids = list(range(self.async_connector.num_lanes))

    def request_stop(self) -> int:
        """Propose (or adopt) the step after which every rank stops."""
        return self.async_connector.request_stop()

    def _step(self) -> None:
        self._run_step(self._stage_ids)

    @torch.inference_mode()
    def execute_connector_driven_step(
        self, *, cancel_requested: Callable[[], bool]
    ) -> bool:
        """Run one step; False once the agreed stop step is done.

        Overrides the control-plane step with the same contract. A local
        ``cancel_requested`` goes to the session, which ends serving only
        before any stop step is agreed; afterwards the runner keeps stepping
        until the agreed stop step so every rank issues the same steps.
        """
        connector = self.async_connector
        stop_step = connector.stop_step
        if stop_step is not None and self._steps_done >= stop_step:
            return False
        if not self.session.keep_serving(cancel_requested()):
            return False
        if self._first_step:
            self.session.before_first_step()
            self._first_step = False
        graph_info = self._cuda_graphs.get(ASYNC_STEP_GRAPH_KEY)
        if graph_info is not None:
            graph_info["graph"].replay()
        else:
            self._step()
        # Waits while any Attention rank is behind.
        torch.cuda.synchronize(self.device)
        self._steps_done += 1
        connector.note_ffn_step_done()
        self.session.after_step()
        if graph_info is None and self.use_cuda_graph:
            self._capture_step_graph()
        return True

    def drain(self) -> None:
        """No remote producers remain after the agreed stop step."""
        self.session.drain(self._step)

    def _capture_step_graph(self) -> None:
        # Captured as the sync runner captures its graphs (shared pool).
        if self._graph_memory_pool is None:
            self._graph_memory_pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        start = time.perf_counter()
        with torch.cuda.graph(graph, pool=self._graph_memory_pool):
            self._step()
        self._cuda_graphs[ASYNC_STEP_GRAPH_KEY] = {"graph": graph}
        logger.info(
            "AsyncAfdEP FFN captured its %d-lane step graph in %.1f s",
            len(self._stage_ids),
            time.perf_counter() - start,
        )


def _never() -> bool:
    return False


class AsyncAfdEPFFNBackend(DeepEPM2NFFNBackend):
    """``DeepEPM2NFFNBackend`` without a control plane.

    Every step is driven by the data plane, and all ranks stop after one
    agreed step. ``cancel_receive`` proposes that step, and ``receiver_exited``
    keeps stepping up to it on the receiver thread, so the lanes close
    collectively.
    """

    runner_type = GPUFFNAsyncRoutedExpertsModelRunner
    _receiving = False

    @property
    def async_runner(self) -> GPUFFNAsyncRoutedExpertsModelRunner | None:
        runner = self.runner
        assert runner is None or isinstance(runner, GPUFFNAsyncRoutedExpertsModelRunner)
        return runner

    def start_receiver(self) -> None:
        super().start_receiver()
        self._receiving = True

    def execute_step(self) -> bool:
        """Run one step; ends after the agreed stop step, never on a local
        request (a rank that stops early leaves the others waiting)."""
        runner = self.async_runner
        assert runner is not None
        return runner.execute_connector_driven_step(cancel_requested=_never)

    def cancel_receive(self) -> None:
        """Propose the stop step; there is no control plane to close."""
        self._cancel_requested.set()
        if (runner := self.async_runner) is not None:
            runner.request_stop()

    def receiver_exited(self) -> None:
        """Run the steps up to the agreed stop step, then record the exit.

        The service loop leaves on a host stop before that step; every rank
        must issue the same steps before the lanes close.
        """
        runner = self.async_runner
        assert runner is not None
        if self._receiving:
            runner.request_stop()
            while runner.execute_connector_driven_step(cancel_requested=_never):
                pass
            runner.drain()
            runner.session.finish_receiver()
        runner.mark_receiver_exited()


__all__ = ["AsyncAfdEPFFNBackend", "GPUFFNAsyncRoutedExpertsModelRunner"]
