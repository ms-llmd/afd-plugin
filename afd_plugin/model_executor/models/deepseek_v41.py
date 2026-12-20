# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""DeepSeek-V4.1 AFD model wrapper for CUDA execution over DeepEP M2N.

Attention runs vLLM's DeepSeek-V4.1 text model unchanged except for the routed
experts: vLLM's V4.1 MoE block builds them through DeepSeek V4's
``FusedMoEFactory`` name, which ``build_expert`` serves with remote experts
while the model is constructed. The gate, the shared experts, attention, mHC
and Engram stay vLLM's own on Attention, where DeepEP M2N routes. The FFN role
builds only the experts (``AFDDeepseekV41RoutedExperts``).

DSpark speculative decoding runs on Attention alone: vLLM's drafter (the
checkpoint's ``mtp.*`` stages) builds its own experts through the same name,
and ``use_local_drafter_experts`` keeps all of them on each Attention rank.

SWA bounded replay stays vLLM's own too: in an eager prefill step the layers
from the last KV source on run on each request's last window only, under a
forward context of their own. ``AFDDecoderReplayLayers`` gives that context the
step's AFD metadata, so those layers send their fewer rows through the same
transaction.

DBO (``--enable-dbo``) splits only decode steps into two microbatches, which
keep their own step state (``gpu_deepseek_v41_dbo``); a step with a prefill
runs as one batch and keeps bounded replay.
"""

from collections.abc import Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.config.kernel import MEGA_MOE_BACKENDS
from vllm.model_executor.layers import fused_moe
from vllm.model_executor.layers.fused_moe.moe_output import MoEOutput
from vllm.models.deepseek_v4.nvidia import model as v4_native
from vllm.models.deepseek_v41.decoder_replay_layers import DecoderReplayLayers
from vllm.models.deepseek_v41.nvidia import model as native
from vllm.models.deepseek_v41.nvidia import vl_model as native_vl
from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config
from vllm.v1.worker import ubatching
from vllm.v1.worker.gpu.model_states.interface import ModelState

from afd_plugin.compat.patches.gpu_deepseek_v41_dbo import (
    AFDDeepseekV41ModelState,
    install_microbatch_state,
    keep_decoder_replay_with_microbatches,
)
from afd_plugin.config import DEEPEP_M2N_CONNECTORS, AFDConfig, parse_afd_config
from afd_plugin.forward_context import get_afd_metadata_from_forward_context
from afd_plugin.model_executor.ffn.experts_shell import (
    AFDFFNExpertsModel,
    FFNExpertsSpec,
    is_routed_block_weight,
)
from afd_plugin.model_executor.ffn.remote import (
    BUILD_EXPERT_FIXED_ARGS,
    build_expert,
    use_remote_experts_factory,
)
from afd_plugin.model_executor.models.model_utils import (
    V41_DSPARK_DRAFT_ARCHITECTURE,
    AFDCausalLMHooks,
    has_v41_dspark_drafter,
    reject_unsupported_features,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

FFN_STAGE = "ffn"
# The Attention DP sizes DBO runs at: 1A4F and 2A4F.
MAX_DBO_ATTENTION_DP_SIZE = 2

# The checkpoint's routed-expert tensors (``layers.<i>.ffn.experts.<e>.w1.weight``
# and their scales), which only the FFN role loads.
_is_expert_weight = partial(
    is_routed_block_weight,
    ffn_submodule=FFN_STAGE,
    allowed_children=("experts",),
    layer_prefixes=("layers.",),
)


def _is_moe_layer(_config: DeepseekV41Config, _layer_idx: int) -> bool:
    """vLLM's V4.1 builds an MoE block in every decoder layer."""
    return True


def _validate_supported_config(
    vllm_config: VllmConfig,
    afd_config: AFDConfig,
) -> None:
    """Reject DeepSeek-V4.1 modes outside the first CUDA contract."""
    if not current_platform.is_cuda():
        raise RuntimeError("AFD DeepSeek-V4.1's GPU adapter requires CUDA")
    # The native block routes on Attention, which a routed-experts connector
    # serves; the FFN role then runs only the experts.
    if afd_config.connector not in DEEPEP_M2N_CONNECTORS:
        raise RuntimeError(
            f"AFD DeepSeek-V4.1 on CUDA requires {' or '.join(DEEPEP_M2N_CONNECTORS)}",
        )
    # MegaMoE builds its experts without the factory, so they would stay local.
    if vllm_config.kernel_config.moe_backend in MEGA_MOE_BACKENDS:
        raise RuntimeError("AFD DeepSeek-V4.1 does not support MegaMoE")
    if vllm_config.parallel_config.use_ubatching:
        _validate_microbatching(vllm_config, afd_config)
    reject_unsupported_features(vllm_config, "DeepSeek-V4.1", "LoRA")
    _validate_speculative_decoding(vllm_config, afd_config)
    if not afd_config.is_attention_server:
        return
    # The specialized decode runs its own MoE kernels, past the remote experts.
    if vllm_config.additional_config.get("decode_backend", "auto") != "auto":
        raise RuntimeError(
            "AFD DeepSeek-V4.1 supports only decode_backend=auto",
        )
    multimodal_config = vllm_config.model_config.multimodal_config
    if multimodal_config is not None and not multimodal_config.language_model_only:
        raise RuntimeError(
            "AFD DeepSeek-V4.1 serves the text model: pass --language-model-only",
        )


def _validate_microbatching(
    vllm_config: VllmConfig,
    afd_config: AFDConfig,
) -> None:
    """Accept DBO only where the two V4.1 microbatches keep apart.

    vLLM rejects DBO with Engram only under the native architecture name,
    which AFD rewrites, so the scope is restated where the model is built.
    """
    parallel_config = vllm_config.parallel_config
    # vLLM's workspace manager keeps a slot per microbatch only with
    # --enable-dbo, which also fixes two microbatches.
    if not parallel_config.enable_dbo:
        raise RuntimeError(
            "AFD DeepSeek-V4.1 runs microbatches only as DBO: pass --enable-dbo"
        )
    if not afd_config.is_attention_server:
        return
    # DSpark drafts after the step, from hidden states both microbatches write.
    if vllm_config.speculative_config is not None:
        raise RuntimeError(
            "AFD DeepSeek-V4.1 DBO does not support speculative decoding"
        )
    if parallel_config.data_parallel_size > MAX_DBO_ATTENTION_DP_SIZE:
        raise RuntimeError(
            "AFD DeepSeek-V4.1 DBO runs at Attention DP "
            f"{MAX_DBO_ATTENTION_DP_SIZE} or less"
        )
    # A split prefill would hash the Engram n-grams of the second
    # microbatch's first tokens from the wrong history and lose bounded
    # replay; vLLM splits a decode step under the decode threshold.
    max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    if parallel_config.dbo_prefill_token_threshold <= max_num_batched_tokens:
        raise RuntimeError(
            "AFD DeepSeek-V4.1 DBO splits only decode steps: set "
            "--dbo-prefill-token-threshold above --max-num-batched-tokens "
            f"({max_num_batched_tokens})"
        )


def _validate_speculative_decoding(
    vllm_config: VllmConfig,
    afd_config: AFDConfig,
) -> None:
    """Accept only the target checkpoint's DSpark drafter, run by Attention alone."""
    speculative_config = vllm_config.speculative_config
    if speculative_config is None:
        return
    # The drafter never reaches the FFN; its experts stay on Attention.
    if not afd_config.is_attention_server:
        raise RuntimeError(
            "AFD DeepSeek-V4.1 speculative decoding runs on the Attention role only"
        )
    if not has_v41_dspark_drafter(speculative_config):
        raise RuntimeError(
            "AFD DeepSeek-V4.1 supports only DSpark speculative decoding with "
            "the target checkpoint's own drafter (method dspark, "
            f"{V41_DSPARK_DRAFT_ARCHITECTURE}, the target's model and revision)"
        )
    # vLLM profiles adaptive verification with a dummy target forward during
    # graph capture, where AFD sends no control data to the FFN.
    if speculative_config.enable_adaptive_verification:
        raise RuntimeError(
            "AFD DeepSeek-V4.1 does not support DSpark adaptive verification"
        )


@contextmanager
def use_local_drafter_experts() -> Iterator[None]:
    """Build the DSpark drafter's experts whole on this Attention rank.

    vLLM's V4.1 drafter stages are DeepSeek V4 decoder layers whose experts go
    through the same factory name, with the target's parallel settings: an
    Attention rank would shard them over the Attention DP group and exchange
    tokens with the other Attention ranks at every draft step. Built with
    tensor, data and context parallel sizes of 1, every Attention rank holds
    all the drafter's experts (3 stages of 128) and drafts on its own.
    """

    def local_experts(**kwargs: Any) -> "MoERunner":
        kwargs.update(tp_size=1, dp_size=1, pcp_size=1)
        return fused_moe.FusedMoEFactory(**kwargs)

    # The same scoped swap, here for experts that vLLM builds on this rank.
    with use_remote_experts_factory(v4_native, local_experts):
        yield


def _build_experts(vllm_config: VllmConfig, _layer_idx: int, prefix: str) -> nn.Module:
    """vLLM's V4.1 routed experts as its MoE block builds them, without the
    gate and the shared experts: the FFN role runs the routes Attention sends,
    already scaled."""
    config = vllm_config.model_config.hf_text_config
    block = nn.Module()
    block.experts = fused_moe.FusedMoEFactory(
        num_experts=config.n_routed_experts,
        top_k=config.num_experts_per_tok,
        hidden_size=config.hidden_size,
        intermediate_size=config.moe_intermediate_size,
        renormalize=config.norm_topk_prob,
        quant_config=vllm_config.quant_config,
        prefix=f"{prefix}.experts",
        ckpt_names=("w1", "w2", "w3"),
        swiglu_limit=config.swiglu_limit,
    )
    return block


class AFDDecoderReplayLayers(DecoderReplayLayers):
    """vLLM's replay layers, whose replay batch sends through the step's AFD
    transaction.

    With SWA bounded replay, an eager prefill step runs the layers from the
    last KV source on (20 to 39 in DeepSeek-V4.1-Flash) on each request's last
    window only. vLLM's model state builds that replay batch a forward context
    of its own, with its own attention metadata, and the layers run under it.
    The remote experts read the AFD metadata from the current forward context,
    so the replay batch's context gets the step's. DeepEP M2N plans a step by
    the most rows an Attention rank sends, and every layer is an exchange of
    its own, so the replay layers send their fewer rows under the same plan.

    Under DBO a replay batch belongs to a step that runs as one batch; inside a
    microbatch thread the layers run on all of the microbatch's rows.
    """

    # Patch reason: vLLM creates the replay batch's forward context where the
    # AFD metadata provider does not see it, so the replay layers' remote
    # experts would find no AFD metadata. Under DBO, a replay batch reached
    # from a microbatch thread was prepared for another batch.
    # Patch functionality: before the layers run, give the replay batch's
    # context the AFD metadata of the forward it belongs to, then run vLLM's
    # call unchanged; inside a DBO microbatch thread, refuse a replay batch.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM v0.34.0, vllm/models/deepseek_v41/decoder_replay_layers.py,
    # DecoderReplayLayers.__call__.
    # Commit: 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
    # Delegation exception: the upstream call stays in super(); only the
    # metadata hand-over is AFD's. Remove when vLLM creates the replay batch's
    # context through a hook a plugin can extend.
    def __call__(
        self, hidden_states: torch.Tensor | MoEOutput, *states: torch.Tensor | None
    ) -> tuple[torch.Tensor, ...]:
        # ### PATCH START: the replay batch shares the step's AFD metadata.
        replay_batch = self.replay_batch
        if replay_batch is not None:
            if ubatching.dbo_enabled():
                raise RuntimeError(
                    "SWA bounded replay cannot run inside a DBO microbatch: the "
                    "replay batch belongs to a step that runs as one batch"
                )
            replay_batch.forward_context.additional_kwargs["afd_metadata"] = (
                get_afd_metadata_from_forward_context()
            )
        # ### PATCH END: the replay batch shares the step's AFD metadata.
        return super().__call__(hidden_states, *states)


class AFDDeepseekV41RoutedExperts(AFDFFNExpertsModel):
    """FFN-only DeepSeek-V4.1 model for the DeepEP M2N connector."""

    experts_spec = FFNExpertsSpec[DeepseekV41Config](
        ffn_submodule=FFN_STAGE,
        is_moe_layer=_is_moe_layer,
        build_sparse_block=_build_experts,
        is_routed_expert_weight=_is_expert_weight,
        hf_to_vllm_mapper=native.DeepseekV41LLMForCausalLM.hf_to_vllm_mapper,
        validate=_validate_supported_config,
    )


class AFDDeepseekV41ForCausalLM(AFDCausalLMHooks, native_vl.DeepseekV41ForCausalLM):
    """vLLM's DeepSeek-V4.1 causal LM whose routed experts run on the FFN role."""

    # Patch reason: vLLM's V4.1 MoE block builds its routed experts locally,
    # through DeepSeek V4's FusedMoEFactory name, and its replay layers run
    # under a forward context without AFD metadata. Under DBO, vLLM builds no
    # replay layers and keeps step state both microbatches would share.
    # Patch functionality: while vLLM's constructor runs,
    # use_remote_experts_factory() sends that name's calls to build_expert().
    # vLLM's router scales the top-k weights, so the runner does not scale the
    # output. The replay layers vLLM built, if any, are rebuilt as
    # AFDDecoderReplayLayers from the same arguments, before vLLM's model
    # state reads them. Under DBO, vLLM builds the replay layers as without it
    # (keep_decoder_replay_with_microbatches) and each microbatch gets its own
    # step state (install_microbatch_state).
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM v0.34.0, vllm/models/deepseek_v41/nvidia/vl_model.py
    # Commit: 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        afd_config = parse_afd_config(vllm_config, validate=False)
        _validate_supported_config(vllm_config, afd_config)
        parallel_config = vllm_config.parallel_config
        uses_microbatches = parallel_config.use_ubatching

        def remote_experts(**kwargs: Any) -> "MoERunner":
            for name in BUILD_EXPERT_FIXED_ARGS:
                kwargs.pop(name, None)
            return build_expert(
                vllm_config, apply_routed_scale_to_output=False, **kwargs
            )

        replay_scope: AbstractContextManager[None] = (
            keep_decoder_replay_with_microbatches()
            if uses_microbatches
            else nullcontext()
        )
        with use_remote_experts_factory(v4_native, remote_experts), replay_scope:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.uses_microbatches = uses_microbatches
        text_model = self.language_model.model
        replay_layers = text_model.decoder_replay_layers
        if replay_layers is not None:
            text_model.decoder_replay_layers = AFDDecoderReplayLayers(
                replay_layers.window,
                replay_layers.run_layers,
                replay_layers.write_batch_kv,
                replay_layers.metadata_prefixes,
                replay_layers.first_swa_prefix,
                replay_layers.has_early_aux,
            )
        if self.uses_microbatches:
            install_microbatch_state(text_model, parallel_config.num_ubatches)

    # Under DBO, AFD's subclass of vLLM's V4.1 model state prepares each
    # microbatch of a split step apart.
    def get_model_state_cls(self) -> type[ModelState]:
        model_state_cls = super().get_model_state_cls()
        if not self.uses_microbatches:
            return model_state_cls
        # The specialized decode, vLLM's other V4.1 state, is off under DBO.
        assert model_state_cls is DeepseekV41ModelState
        return AFDDeepseekV41ModelState

    # The remote experts hold no parameters; the FFN role loads their tensors.
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(
            (name, tensor) for name, tensor in weights if not _is_expert_weight(name)
        )

    # The language model is vLLM's own, without AFD hooks; the Attention runner
    # reads only this layer list.
    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return tuple(
            layer_idx
            for layer_idx in range(self.config.num_hidden_layers)
            if _is_moe_layer(self.config, layer_idx)
        )


__all__ = [
    "AFDDecoderReplayLayers",
    "AFDDeepseekV41ForCausalLM",
    "AFDDeepseekV41RoutedExperts",
    "use_local_drafter_experts",
]
