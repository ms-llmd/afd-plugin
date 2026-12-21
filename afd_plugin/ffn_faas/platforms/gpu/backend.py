# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""The FFN model composed with the existing GPU M2N runtime.

Imported inside the externally launched F process, after the adapter has
validated the launch. No vLLM Worker, upstream ModelRunner, EngineCore,
scheduler, KV cache or complete CausalLM is constructed. Step, graph, DBO and
transport logic are not re-implemented: they belong to
``GPUFFNRoutedExpertsModelRunner`` and ``DeepEPM2NAFDConnector`` (in
``AsyncAfdEPConnector`` async mode: ``GPUFFNAsyncRoutedExpertsModelRunner``,
which this service alone runs).
"""

from __future__ import annotations

import threading
from argparse import Namespace

import torch
from vllm.config import set_current_vllm_config

from afd_plugin.config import ASYNC_AFDEP_CONNECTOR, parse_afd_config
from afd_plugin.connectors.gpu.deepep_m2n.connector import DeepEPM2NAFDConnector
from afd_plugin.ffn_faas.model_utils import parameter_storage_bytes
from afd_plugin.ffn_faas.platforms.gpu.environment import GPUFFNEnvironment
from afd_plugin.ffn_faas.platforms.gpu.settings import GPUFFNConfig
from afd_plugin.ffn_faas.service import FFNService, ServicePhase
from afd_plugin.model_executor.ffn.experts_shell import RoutedExpertsModel
from afd_plugin.v1.worker.ffn_async_routed_experts_model_runner import (
    GPUFFNAsyncRoutedExpertsModelRunner,
)
from afd_plugin.v1.worker.ffn_routed_experts_model_runner import (
    GPUFFNRoutedExpertsModelRunner,
)
from afd_plugin.validation import validate_gpu_model_runner_v2_config


def _never() -> bool:
    return False


class DeepEPM2NFFNBackend:
    """Keep weights and communication owners until receiver exit is proven.

    Implements the ``FFNBackend`` lifecycle over DeepEP M2N: ``prepare`` runs
    on the host thread; ``start_receiver``, ``execute_step`` and
    ``receiver_exited`` run on the receiver thread; ``close`` then releases
    the runtime, the compute groups and the weights, in that order.
    ``cancel_receive`` can end an idle receive because the M2N control plane
    owns an abortable NCCL group.

    ``AsyncAfdEPConnector`` async mode has no control plane: every step is
    driven by the data plane, and all ranks stop after one agreed step.
    ``cancel_receive`` proposes that step, and ``receiver_exited`` keeps
    stepping up to it on the receiver thread, so the lanes close collectively.
    """

    def __init__(self, settings: GPUFFNConfig, args: Namespace) -> None:
        """Hold the CPU-side launch facts; native work starts in ``prepare``."""
        self.settings = settings
        self.args = args
        self.environment = GPUFFNEnvironment(settings)
        self.runner: GPUFFNRoutedExpertsModelRunner | None = None
        self.model: RoutedExpertsModel | None = None
        self._cancel_requested = threading.Event()
        self._async = False
        self._receiving = False

    def prepare(self, service: FFNService) -> None:
        """Bring this F rank from launch to paired with Attention.

        Runs on the host thread, in the order that lets a bad deployment fail
        before the expert weights are read:

        1. build the F-only ``VllmConfig`` (AFD architecture),
           which resolves ``--device-ids``, and admit the deployment with the
           Worker's GPU ModelRunnerV2 checks, which also resolve the CUDA
           graph policy; no device or weight is touched;
        2. select and check the GPU through that assignment, and the
           afdEP/DeepGEMM stack;
        3. create the F-only NCCL world and vLLM's model-parallel groups;
        4. construct the routed-experts runner with that graph policy, which
           creates the connector (no collective yet);
        5. load the FFN model through vLLM's native loader;
        6. start the connector: the collective M2N handshake with Attention,
           the model-info check, the NCCL control group, the lanes' DeepEP
           buffers and the dispatch-kernel precompile.

        Phases: ``loading`` through step 5 (with ``loaded_experts`` and
        ``total_experts`` after the load), ``connecting`` from step 5 on; the
        host marks ``ready`` afterwards. CUDA graphs are not captured here: they
        are captured lazily, driven by Attention's warmup and capture
        payloads, exactly as on the Worker path. Every owner is assigned
        before the next native step, so a failure leaves it reachable.
        """
        environment = self.environment
        config = environment.build_config(self.args)
        # No Worker runs here, so admit the deployment as AFDFFNWorker does.
        cudagraph_policy = validate_gpu_model_runner_v2_config(
            config, expected_role="ffn", device_type="cuda"
        )
        environment.initialize_device(config)
        environment.initialize_compute(config)
        afd_config = parse_afd_config(config, expected_role="ffn")
        self._async = (
            afd_config.async_dp and afd_config.connector == ASYNC_AFDEP_CONNECTOR
        )
        runner_type = (
            GPUFFNAsyncRoutedExpertsModelRunner
            if self._async
            else GPUFFNRoutedExpertsModelRunner
        )
        with set_current_vllm_config(config):
            self.runner = runner_type(
                config,
                environment.device,
                afd_cudagraph_policy=cudagraph_policy,
            )
            connector = self.runner.connector
            if not isinstance(connector, DeepEPM2NAFDConnector):
                raise TypeError(
                    f"standalone GPU FFN needs DeepEPM2NAFDConnector, got "
                    f"{type(connector).__name__}"
                )
            self.runner.load_model()
            model: RoutedExpertsModel = self.runner.get_model()
            self.model = model
            assert self.runner.experts is not None
            expert_ids = self.runner.experts.spec.expert_ids
            # vLLM's loader reports no per-expert progress; this rank's experts
            # are all loaded once it returns.
            total_experts = sum(len(ids) for ids in expert_ids.values())
            service.loading_progress(total_experts, total_experts)
            if not isinstance(model, torch.nn.Module):
                raise TypeError(
                    f"FFN model must be a torch module, got {type(model).__name__}"
                )
            parameter_bytes = parameter_storage_bytes(model)
            local_expert_ids = expert_ids[self.runner.moe_layer_indices[0]]
            service.phase(
                ServicePhase.CONNECTING,
                model_loaded=True,
                parameter_bytes=parameter_bytes,
                local_expert_first=local_expert_ids[0],
                local_expert_last=local_expert_ids[-1],
            )
            self.runner.initialize_afd_connector()
            assert connector.attn_tp_size is not None
            assert connector.capacity_tokens_per_rank is not None
            assert connector.bucket_ladder is not None
            assert connector.network_plan is not None
            service.phase(
                ServicePhase.CONNECTING,
                m2n_paired=True,
                # The wire format the FFN's experts take.
                payload_format=connector.payload_format,
                attn_tp_size=connector.attn_tp_size,
                capacity_tokens_per_rank=connector.capacity_tokens_per_rank,
                num_buckets=len(connector.bucket_ladder),
                network_hybrid=connector.network_plan.hybrid,
                compute_ep_world_size=environment.ep_group.world_size,
            )

    def start_receiver(self) -> None:
        """Select the GPU once on the receiving thread, as the Worker does."""
        self.environment.activate_thread()
        self._receiving = True

    def execute_step(self) -> bool:
        """Run one control payload's step through the shared GPU runner method.

        The runner ends every step with a device synchronize, so this method
        adds no fence of its own.

        Returns ``False`` only when ``cancel_receive`` closed the control
        plane while the receive was idle. A closed control plane without a
        cancel request, and any other error (including a DeepEP timeout after
        a peer failed), raises and fails the service with owners retained.
        """
        assert self.runner is not None
        if self._async:
            # Ends after the agreed stop step, never on a local request.
            return self.runner.execute_connector_driven_step(cancel_requested=_never)
        return self.runner.execute_connector_driven_step(
            cancel_requested=self._cancel_requested.is_set
        )

    def cancel_receive(self) -> None:
        """End an idle control receive so a host stop can exit cleanly.

        Records the request first, then closes the connector's control plane,
        which aborts its dedicated NCCL control group; a blocked
        ``recv_dp_metadata_list`` then raises ``AFDControlPlaneClosedError``
        and ``execute_step`` returns ``False``. The DeepEP lane buffers keep
        their own group, so a step already in flight still completes. Same
        mechanism as ``AFDFFNWorker.stop_ffn_server_loop``.
        """
        self._cancel_requested.set()
        if self._async and isinstance(self.runner, GPUFFNAsyncRoutedExpertsModelRunner):
            self.runner.request_stop()
            return
        if self.runner is not None:
            control_plane = self.runner.connector.control_plane
            if control_plane is not None:
                control_plane.close()

    def receiver_exited(self) -> None:
        """Record on the receiver thread that its loop ended cleanly.

        Async mode: the service loop leaves on a host stop before the agreed
        stop step; run the remaining steps first, so every rank issues the
        same steps.
        """
        assert self.runner is not None
        runner = self.runner
        if (
            self._async
            and self._receiving
            and isinstance(runner, GPUFFNAsyncRoutedExpertsModelRunner)
        ):
            runner.request_stop()
            while runner.execute_connector_driven_step(cancel_requested=_never):
                pass
            runner.drain()
            runner.session.finish_receiver()
        runner.mark_receiver_exited()

    def close(self) -> None:
        """Release CUDA graphs, DeepEP buffers, compute groups and weights.

        Only after the receiver exit was proven. ``runner.shutdown`` resets
        the captured graphs, drops their pool, clears vLLM's forward-context
        registrations and the model reference, and closes the connector
        (control group and lanes); then the environment destroys the F-only
        groups, and the last reference to the FFN model is dropped. The
        connector's gloo bootstrap group outlives this, which only matters
        for an in-process restart, which is not supported.
        """
        assert self.runner is not None
        if not self.runner.receiver_exited:
            raise RuntimeError("GPU FFN receiver has not exited; retain resources")
        self.runner.shutdown()
        self.environment.close()
        self.model = None
