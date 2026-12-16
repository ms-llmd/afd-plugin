# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Role-aware construction of the CUDA GLM-5.x (NVIDIA DSA) AFD models."""

from __future__ import annotations

import threading
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    import torch
    from torch import nn
else:
    torch = pytest.importorskip("torch")
    nn = torch.nn

pytest.importorskip("vllm")

from vllm.config import set_current_vllm_config  # noqa: E402
from vllm.distributed import parallel_state  # noqa: E402
from vllm.model_executor.layers import fused_moe  # noqa: E402

from afd_plugin.compat.patches import gpu_deepseek_v32_dbo as dbo_patch  # noqa: E402
from afd_plugin.config import DEEPEP_M2N_CONNECTOR, AFDConfig  # noqa: E402
from afd_plugin.ffn_faas.platforms.launch import EXTERNAL_LAUNCHER  # noqa: E402
from afd_plugin.model_executor.ffn import remote  # noqa: E402
from afd_plugin.model_executor.models import deepseek_v32 as adapter  # noqa: E402
from tests.unit.fakes.glm_moe_dsa import (  # noqa: E402
    GLM53_FIRST_K_DENSE_REPLACE,
    GLM53_MOE_LAYERS,
    GLM53_NUM_HIDDEN_LAYERS,
    glm53_hf_config,
)
from tests.unit.fakes.platform import use_cpu_moe_factory  # noqa: E402
from tests.unit.fakes.vllm_config import attention_moe_vllm_config  # noqa: E402

native_v2 = adapter.native_v2
MAX_NUM_BATCHED_TOKENS = 8
M2N_AFD_CONFIG = AFDConfig(
    role="attention",
    connector=DEEPEP_M2N_CONNECTOR,
    compute_gate_on_attention=True,
)


# --- Construction over vLLM's real MoE block --------------------------------


def _m2n_config(role: str, hf_config=None):
    """A real CPU ``VllmConfig`` for one GLM-5.x DeepEP M2N role."""
    hf_config = glm53_hf_config() if hf_config is None else hf_config
    config = attention_moe_vllm_config(
        connector=DEEPEP_M2N_CONNECTOR,
        compute_gate_on_attention=True,
        hf_config=hf_config,
        hf_text_config=hf_config,
        use_mla=True,
    )
    config.additional_config["afd"]["role"] = role
    # The FFN runs on the standalone FFN service, which runs this executor.
    config.parallel_config.distributed_executor_backend = EXTERNAL_LAUNCHER
    return config


def _build(model_cls: type[nn.Module], config) -> nn.Module:
    with set_current_vllm_config(config):
        return model_cls(vllm_config=config)


def _native_causal_lm_init(self, *, vllm_config, prefix=""):
    """vLLM's DSA causal LM constructor reduced to what the swap reaches: each
    MoE layer's ``DeepseekV2MoE``, built with the DSA decoder layer's
    arguments. The DSA attention needs a GPU."""
    nn.Module.__init__(self)
    config = vllm_config.model_config.hf_config
    self.config = config
    self.model = nn.Module()
    self.model.topk_indices_buffer = torch.empty(
        MAX_NUM_BATCHED_TOKENS, config.index_topk, dtype=torch.int32
    )
    self.model.layers = nn.ModuleList(
        adapter.native.DeepseekV2MoE(
            config=config,
            parallel_config=vllm_config.parallel_config,
            quant_config=vllm_config.quant_config,
            reduce_results=False,
            prefix=f"model.layers.{layer_idx}.mlp",
            apply_routed_scale_to_output=False,
        )
        if layer_idx in GLM53_MOE_LAYERS
        else nn.Module()
        for layer_idx in range(config.num_hidden_layers)
    )


@pytest.fixture
def cpu_m2n(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build vLLM's MoE blocks on CPU as one CUDA DeepEP M2N rank."""
    use_cpu_moe_factory(monkeypatch)
    single_rank = SimpleNamespace(
        world_size=1,
        rank_in_group=0,
        is_first_rank=True,
        is_last_rank=True,
        device_communicator=None,
        device_group=SimpleNamespace(size=lambda: 1),
    )
    for group in ("_TP", "_PP", "_DP", "_PCP", "_EP"):
        monkeypatch.setattr(parallel_state, group, single_rank)
    monkeypatch.setattr(remote, "current_platform", SimpleNamespace(device_type="cuda"))
    monkeypatch.setattr(
        adapter.native.DeepseekV32ForCausalLM, "__init__", _native_causal_lm_init
    )


def test_attention_builds_native_moe_blocks_with_weightless_remote_experts(cpu_m2n):
    """Attention keeps vLLM's ``DeepseekV2MoE`` per MoE layer; only its routed
    experts are remote: they hold no parameters.

    Why: the FFN role owns every routed expert, while the gate (with its
    correction bias) and the shared experts run on Attention exactly as in
    vLLM. The DSA router scales the top-k weights, so scaling the combined
    output too would apply the routed scale twice.
    """
    config = _m2n_config("attention")

    model = _build(adapter.AFDGlmMoeDsaForCausalLM, config)

    for layer_idx in GLM53_MOE_LAYERS:
        block = model.model.layers[layer_idx]
        assert isinstance(block, native_v2.DeepseekV2MoE)
        assert {name for name, _ in block.named_parameters()} == {
            "gate.weight",
            "gate.e_score_correction_bias",
            "shared_experts.gate_up_proj.weight",
            "shared_experts.down_proj.weight",
        }
        assert isinstance(block.experts.routed_experts, remote.AFDRemoteRoutedExperts)
    experts = model.model.layers[GLM53_FIRST_K_DENSE_REPLACE].experts
    routed_scale = glm53_hf_config().routed_scaling_factor
    assert experts.router.routed_scaling_factor == routed_scale
    assert experts.routed_scaling_factor == 1.0
    assert model.get_experts_layer_indices() == GLM53_MOE_LAYERS
    assert native_v2.FusedMoEFactory is fused_moe.FusedMoEFactory


def test_attention_restores_vllm_experts_factory_when_construction_fails(
    cpu_m2n, monkeypatch: pytest.MonkeyPatch
):
    """Why: models built later in the process need vLLM's experts."""

    def failing_init(self, *, vllm_config, prefix=""):
        raise RuntimeError("native construction failed")

    monkeypatch.setattr(adapter.native.DeepseekV32ForCausalLM, "__init__", failing_init)

    with pytest.raises(RuntimeError, match="native construction failed"):
        _build(adapter.AFDGlmMoeDsaForCausalLM, _m2n_config("attention"))

    assert native_v2.FusedMoEFactory is fused_moe.FusedMoEFactory


def test_attention_refuses_a_replaced_experts_factory(
    cpu_m2n, monkeypatch: pytest.MonkeyPatch
):
    """Why: a nested swap, or someone else's, would stack with this one."""
    monkeypatch.setattr(native_v2, "FusedMoEFactory", lambda **kwargs: None)

    with pytest.raises(RuntimeError, match="already replaced"):
        _build(adapter.AFDGlmMoeDsaForCausalLM, _m2n_config("attention"))


def test_attention_refuses_fused_shared_experts(
    cpu_m2n, monkeypatch: pytest.MonkeyPatch
):
    """Why: vLLM fuses the shared experts into the routed experts, which run
    on the FFN; the remote runner needs them as Attention's own module."""
    monkeypatch.setattr(
        native_v2, "resolve_layer_fused_shared_expert", lambda *args, **kwargs: True
    )

    with pytest.raises(RuntimeError, match="fused shared experts"):
        _build(adapter.AFDGlmMoeDsaForCausalLM, _m2n_config("attention"))

    assert native_v2.FusedMoEFactory is fused_moe.FusedMoEFactory


def test_models_built_on_other_threads_keep_vllm_experts(
    cpu_m2n, monkeypatch: pytest.MonkeyPatch
):
    """While one thread builds the Attention model, another thread calling
    the experts factory gets vLLM's experts.

    Why: the swap rebinds a vLLM module attribute that every thread sees.
    """

    def vllm_factory(**kwargs):
        return "vllm experts"

    monkeypatch.setattr(fused_moe, "FusedMoEFactory", vllm_factory)
    monkeypatch.setattr(native_v2, "FusedMoEFactory", vllm_factory)
    in_swap, release = threading.Event(), threading.Event()

    def paused_build_expert(vllm_config, **kwargs):
        if not in_swap.is_set():
            in_swap.set()
            assert release.wait(timeout=30)
        return nn.Identity()

    monkeypatch.setattr(adapter, "build_expert", paused_build_expert)
    config = _m2n_config("attention")
    built: list[nn.Module | BaseException] = []

    def build() -> None:
        try:
            built.append(_build(adapter.AFDGlmMoeDsaForCausalLM, config))
        except BaseException as error:
            built.append(error)

    # Daemon: a thread stuck on a broken lock must not hang the test session.
    builder = threading.Thread(target=build, daemon=True)
    builder.start()
    try:
        assert in_swap.wait(timeout=30)
        assert native_v2.FusedMoEFactory(num_experts=1) == "vllm experts"
    finally:
        release.set()
        builder.join(timeout=30)

    [model] = built
    assert isinstance(model, nn.Module), model
    assert native_v2.FusedMoEFactory is vllm_factory


def _small_glm_config():
    """GLM-5.3's dense prefix and one MoE layer, with few experts."""
    config = glm53_hf_config()
    config.num_hidden_layers = GLM53_FIRST_K_DENSE_REPLACE + 1
    config.n_routed_experts = 4
    config.num_experts_per_tok = 2
    return config


def test_ffn_shell_builds_and_loads_only_the_routed_experts(cpu_m2n):
    """The FFN role builds vLLM's ``DeepseekV2MoE`` of each MoE layer at its
    native path, without shared experts, and loads the per-expert checkpoint
    tensors into vLLM's experts.

    Why: Attention owns everything else; the FFN runs the routes it receives
    with vLLM's experts kernel.
    """
    hf_config = _small_glm_config()
    moe_layer = GLM53_FIRST_K_DENSE_REPLACE
    shell = _build(adapter.AFDGlmMoeDsaRoutedExperts, _m2n_config("ffn", hf_config))
    hidden, inter = hf_config.hidden_size, hf_config.moe_intermediate_size
    gate_proj = torch.randn(inter, hidden)
    up_proj = torch.randn(inter, hidden)
    down_proj = torch.randn(hidden, inter)
    layer = f"model.layers.{moe_layer}.mlp"
    mtp_layer = f"model.layers.{hf_config.num_hidden_layers}.mlp"

    loaded = shell.load_weights(
        [
            (f"{layer}.experts.2.gate_proj.weight", gate_proj),
            (f"{layer}.experts.2.up_proj.weight", up_proj),
            (f"{layer}.experts.2.down_proj.weight", down_proj),
            (f"{layer}.shared_experts.gate_proj.weight", torch.randn(1)),
            (f"{mtp_layer}.experts.0.gate_proj.weight", torch.randn(1)),
            ("model.layers.0.mlp.gate_proj.weight", torch.randn(1)),
            ("model.layers.0.self_attn.q_a_proj.weight", torch.randn(1)),
            ("model.embed_tokens.weight", torch.randn(1)),
            ("lm_head.weight", torch.randn(1)),
        ]
    )

    expert_paths = (
        "experts.routed_experts.w13_weight",
        "experts.routed_experts.w2_weight",
    )
    assert {name for name, _ in shell.named_parameters()} == {
        f"{layer}.{path}"
        for path in ("gate.weight", "gate.e_score_correction_bias", *expert_paths)
    }
    assert loaded == {f"{layer}.{path}" for path in expert_paths}
    experts = shell.get_routed_experts(moe_layer)
    assert torch.equal(experts.w13_weight[2, :inter], gate_proj)
    assert torch.equal(experts.w13_weight[2, inter:], up_proj)
    assert torch.equal(experts.w2_weight[2], down_proj)
    assert shell.get_experts_layer_indices() == (moe_layer,)
    assert hf_config.n_shared_experts == 1, "the model config is not mutated"


def test_ffn_shell_rejects_the_vllm_serve_ffn_worker(cpu_m2n):
    """Why: GLM-5.x runs its FFN on the standalone FFN service only; the
    ``vllm serve`` FFN Worker runs another executor."""
    config = _m2n_config("ffn", _small_glm_config())
    config.parallel_config.distributed_executor_backend = "mp"

    with pytest.raises(RuntimeError, match="standalone FFN service"):
        _build(adapter.AFDGlmMoeDsaRoutedExperts, config)


# --- DBO top-k state ---------------------------------------------------------


def _vllm_config(**parallel_overrides):
    parallel = {
        "distributed_executor_backend": EXTERNAL_LAUNCHER,
        "enable_dbo": False,
        "eplb_config": SimpleNamespace(num_redundant_experts=0),
        "pipeline_parallel_size": 1,
        "tensor_parallel_size": 1,
        "use_sequence_parallel_moe": False,
        "use_ubatching": False,
        "num_ubatches": 2,
        # Decode-only DBO: prefill steps never reach the micro-batch threshold.
        "dbo_prefill_token_threshold": MAX_NUM_BATCHED_TOKENS + 1,
        **parallel_overrides,
    }
    hf_config = glm53_hf_config()
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=hf_config, hf_text_config=hf_config, enforce_eager=True
        ),
        parallel_config=SimpleNamespace(**parallel),
        quant_config=None,
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS, max_num_seqs=4
        ),
        speculative_config=None,
    )


@pytest.mark.parametrize("use_ubatching", [False, True], ids=["no-dbo", "dbo"])
def test_attention_causal_lm_installs_per_micro_batch_topk_only_under_dbo(
    monkeypatch, use_ubatching
):
    def native_causal_lm_init(self, *, vllm_config, prefix=""):
        # The native constructor reduced to the shared indexer top-k buffer.
        nn.Module.__init__(self)
        self.config = vllm_config.model_config.hf_config
        self.model = nn.Module()
        self.model.topk_indices_buffer = torch.empty(
            MAX_NUM_BATCHED_TOKENS, self.config.index_topk, dtype=torch.int32
        )

    monkeypatch.setattr(
        adapter.native.DeepseekV32ForCausalLM, "__init__", native_causal_lm_init
    )
    monkeypatch.setattr(adapter, "parse_afd_config", lambda *a, **k: M2N_AFD_CONFIG)
    model = adapter.AFDGlmMoeDsaForCausalLM(
        vllm_config=_vllm_config(use_ubatching=use_ubatching)
    ).model

    monkeypatch.setattr(dbo_patch, "dbo_current_ubatch_id", lambda: 0)
    first = model.topk_indices_buffer
    monkeypatch.setattr(dbo_patch, "dbo_current_ubatch_id", lambda: 1)
    second = model.topk_indices_buffer

    assert (first is not second) is use_ubatching
    assert first.shape == second.shape


# --- Deployment contracts ------------------------------------------------------


MTP = SimpleNamespace(method="mtp")


@pytest.mark.parametrize(
    "parallel_changes, speculative",
    [
        pytest.param({}, None, id="m2n"),
        pytest.param({"use_ubatching": True}, None, id="dbo"),
        pytest.param({}, MTP, id="mtp-on-attention"),
        pytest.param({"use_ubatching": True}, MTP, id="mtp-with-dbo"),
    ],
)
def test_supported_deployments_are_accepted(parallel_changes, speculative):
    vllm_config = _vllm_config(**parallel_changes)
    vllm_config.speculative_config = speculative

    adapter.require_supported_deployment(vllm_config, M2N_AFD_CONFIG)


@pytest.mark.parametrize(
    "afd_changes, parallel_changes, speculative, match",
    [
        pytest.param(
            {"connector": "P2pNcclAFDConnector"},
            {},
            None,
            "supports only",
            id="p2p-connector",
        ),
        pytest.param(
            {"compute_gate_on_attention": False},
            {},
            None,
            "compute_gate_on_attention",
            id="gate-on-ffn",
        ),
        pytest.param(
            {},
            {"tensor_parallel_size": 2},
            None,
            "tensor_parallel_size",
            id="attention-tp2",
        ),
        pytest.param({}, {"pipeline_parallel_size": 2}, None, "PP", id="pp2"),
        pytest.param(
            {},
            {"use_sequence_parallel_moe": True},
            None,
            "sequence-parallel",
            id="sp-moe",
        ),
        pytest.param({"role": "ffn"}, {}, None, "Attention role only", id="ffn-role"),
        pytest.param(
            {}, {}, SimpleNamespace(method="eagle"), "supports only", id="eagle"
        ),
        pytest.param(
            {},
            {"use_ubatching": True, "dbo_prefill_token_threshold": 8},
            None,
            "decode steps only",
            id="dbo-prefill",
        ),
    ],
)
def test_unsupported_deployments_fail_at_construction(
    afd_changes, parallel_changes, speculative, match
):
    vllm_config = _vllm_config(**parallel_changes)
    vllm_config.speculative_config = speculative

    with pytest.raises(RuntimeError, match=match):
        adapter.require_supported_deployment(
            vllm_config, replace(M2N_AFD_CONFIG, **afd_changes)
        )


@pytest.mark.parametrize("speculative", [None, MTP], ids=["dbo", "mtp-with-dbo"])
def test_dbo_with_cuda_graphs_is_accepted(speculative):
    # The padding-only trailing microbatch that the sparse FP8 MLA builder
    # rejects is kept eager by the padding sync (gpu_mrv2_ubatching), and draft
    # prefill after a microbatched step uses the draft's own builders (native
    # vLLM #61464).
    vllm_config = _vllm_config(use_ubatching=True)
    vllm_config.model_config.enforce_eager = False
    vllm_config.speculative_config = speculative

    adapter.require_supported_deployment(vllm_config, M2N_AFD_CONFIG)


@pytest.mark.parametrize(
    "parallel_changes",
    [
        pytest.param({}, id="m2n"),
        pytest.param({"use_ubatching": True}, id="dbo"),
    ],
)
def test_ffn_only_model_accepts_supported_deployments(parallel_changes):
    adapter.require_supported_ffn_deployment(
        _vllm_config(**parallel_changes), replace(M2N_AFD_CONFIG, role="ffn")
    )


@pytest.mark.parametrize(
    "afd_changes, parallel_changes, speculative, match",
    [
        pytest.param({"role": "attention"}, {}, None, "FFN-only", id="attention"),
        pytest.param(
            {"connector": "P2pNcclAFDConnector"},
            {},
            None,
            "supports only",
            id="p2p-connector",
        ),
        pytest.param(
            {"compute_gate_on_attention": False},
            {},
            None,
            "compute_gate_on_attention",
            id="gate-on-ffn",
        ),
        pytest.param(
            {}, {"tensor_parallel_size": 2}, None, "tensor_parallel_size", id="tp2"
        ),
        pytest.param({}, {"pipeline_parallel_size": 2}, None, "PP", id="pp2"),
        pytest.param(
            {},
            {"distributed_executor_backend": "mp"},
            None,
            "standalone FFN service",
            id="ffn-worker",
        ),
        pytest.param({}, {}, MTP, "Attention role only", id="mtp-on-ffn"),
    ],
)
def test_ffn_only_model_rejects_unsupported_deployments(
    afd_changes, parallel_changes, speculative, match
):
    vllm_config = _vllm_config(**parallel_changes)
    vllm_config.speculative_config = speculative

    with pytest.raises(RuntimeError, match=match):
        adapter.require_supported_ffn_deployment(
            vllm_config, replace(replace(M2N_AFD_CONFIG, role="ffn"), **afd_changes)
        )


def test_ffn_shell_spans_glm53_layer_schedule():
    """The FFN pairs connector layers with Attention by this layer list."""
    hf_config = glm53_hf_config()
    assert (
        tuple(
            layer_idx
            for layer_idx in range(GLM53_NUM_HIDDEN_LAYERS)
            if adapter.AFDGlmMoeDsaRoutedExperts.experts_spec.is_moe_layer(
                hf_config, layer_idx
            )
        )
        == GLM53_MOE_LAYERS
    )
