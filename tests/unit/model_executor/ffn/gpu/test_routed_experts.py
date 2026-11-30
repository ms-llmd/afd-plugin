# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU tests for the routed-experts FFN executor on vLLM's modular kernels.

vLLM's GPU kernels are replaced by a CPU kernel that implements the same
``FusedMoEExpertsModular`` contract; GPU parity with the real kernels is in
``tests/gpu``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.model_executor.layers.fused_moe.activation import (  # noqa: E402
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (  # noqa: E402
    FusedMoEActivationFormat,
    FusedMoEExpertsModular,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (  # noqa: E402
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config  # noqa: E402

from afd_plugin.connectors.metadata import RoutedRows, grouped_starts  # noqa: E402
from afd_plugin.model_executor.ffn.gpu import routed_experts  # noqa: E402
from afd_plugin.model_executor.ffn.gpu.routed_experts import (  # noqa: E402
    FFNRoutedExperts,
    select_ffn_moe_backend,
)

HIDDEN = 8
INTERMEDIATE = 4
NUM_LOCAL_EXPERTS = 3
# This rank holds global experts 3, 4, 5 of 6.
EXPERT_MAP = torch.tensor([-1, -1, -1, 0, 1, 2], dtype=torch.int32)
MOE_LAYER = 1


class CPUExperts(FusedMoEExpertsModular):
    """A CPU kernel with the modular contract: weights and reduces into output."""

    @staticmethod
    def activation_format() -> FusedMoEActivationFormat:
        return FusedMoEActivationFormat.PaddedStandard

    # vLLM's backend oracle asks these; the executor never does.
    @staticmethod
    def _supports_current_device() -> bool:
        return True

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key) -> bool:
        return True

    @staticmethod
    def _supports_activation(activation) -> bool:
        return True

    @staticmethod
    def _supports_parallel_config(moe_parallel_config) -> bool:
        return True

    def finalize_weight_and_reduce_impl(self):
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(self, m, n, k, topk, global_e, local_e, meta, activation):
        return (m, topk, n), (m, topk, n), (m, k)

    def apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ):
        output.zero_()
        for row in range(hidden_states.shape[0]):
            for k in range(topk_ids.shape[1]):
                expert = int(expert_map[topk_ids[row, k]])
                if expert >= 0:
                    output[row] += topk_weights[row, k] * _expert(
                        hidden_states[row], w1[expert], w2[expert]
                    )


def _expert(x, w13, w2):
    gate, up = (x @ w13.T).chunk(2)
    return (torch.nn.functional.silu(gate) * up) @ w2.T


def _cpu_experts():
    kernel = object.__new__(CPUExperts)
    kernel.quant_config = SimpleNamespace(
        quant_dtype=None,
        weight_quant_dtype=None,
        block_shape=None,
        per_act_token_quant=False,
        a1_scale=None,
        a2_scale=None,
        use_nvfp4_w4a4=False,
        is_scale_swizzled=False,
        is_scale_transposed=False,
        mx_alignment=0,
    )
    return kernel


def _routed_experts(fused_experts, *, monolithic=False, hidden=HIDDEN):
    generator = torch.Generator().manual_seed(0)
    return SimpleNamespace(
        quant_method=SimpleNamespace(
            moe_kernel=SimpleNamespace(
                is_monolithic=monolithic, fused_experts=fused_experts
            )
        ),
        apply_router_weight_on_input=False,
        moe_config=SimpleNamespace(hidden_dim=hidden, hidden_dim_unpadded=None),
        local_num_experts=NUM_LOCAL_EXPERTS,
        global_num_experts=len(EXPERT_MAP),
        expert_map_manager=SimpleNamespace(expert_map=EXPERT_MAP),
        activation=MoEActivation.SILU,
        w13_weight=torch.randn(
            NUM_LOCAL_EXPERTS, 2 * INTERMEDIATE, hidden, generator=generator
        ),
        w2_weight=torch.randn(
            NUM_LOCAL_EXPERTS, hidden, INTERMEDIATE, generator=generator
        ),
    )


def _model(layer):
    return SimpleNamespace(
        get_experts_layer_indices=lambda: (MOE_LAYER,),
        get_routed_experts=lambda layer_idx: layer,
    )


@pytest.fixture
def cpu_experts(monkeypatch):
    monkeypatch.setattr(routed_experts, "VALIDATED_EXPERTS", {"triton": (CPUExperts,)})
    layer = _routed_experts(_cpu_experts())
    experts = FFNRoutedExperts(_model(layer))
    experts.reserve(max_rows=8, top_k=2)
    return experts, layer


def _reference(rows, layer):
    weights = rows.topk_weights
    if weights is None:
        weights = torch.ones(rows.topk_ids.shape)
    out = torch.zeros(rows.num_rows, HIDDEN)
    for row in range(rows.num_rows):
        for k in range(rows.top_k):
            slot = int(rows.topk_ids[row, k])
            if slot >= 0:
                out[row] += weights[row, k] * _expert(
                    rows.x[row], layer.w13_weight[slot], layer.w2_weight[slot]
                )
    return out


@pytest.mark.parametrize(
    ("topk_ids", "weighted"),
    [
        # Grouped (token, expert) rows: one route per row, a tail row inactive.
        ([[0], [0], [2], [-1]], True),
        # The same rows unweighted: the caller weights them later.
        ([[0], [0], [2], [-1]], False),
        # Token rows: top-2 routes per row, some on other ranks.
        ([[0, 2], [-1, 1], [1, -1], [-1, -1]], True),
    ],
    ids=["grouped", "grouped-unweighted", "token-top2"],
)
def test_layer_experts_return_the_weighted_sum_of_active_local_experts(
    cpu_experts, topk_ids, weighted
):
    """``experts(rows, out)`` writes each row's routing-weighted sum over its
    active local experts; ``-1`` routes contribute nothing.

    Why: this is the result the connector's combine sends back to Attention;
    a wrong slot remap or a lost weight changes every token's MoE output.
    """
    experts, layer = cpu_experts
    ids = torch.tensor(topk_ids, dtype=torch.int32)
    rows = RoutedRows(
        x=torch.randn(ids.shape[0], HIDDEN),
        x_scale=None,
        topk_ids=ids,
        topk_weights=torch.rand(ids.shape) if weighted else None,
    )
    out = torch.full((ids.shape[0], HIDDEN), float("nan"))

    experts.layer(MOE_LAYER)(rows, out)

    active = (ids >= 0).any(dim=1)
    torch.testing.assert_close(out[active], _reference(rows, layer)[active])


FP8_HIDDEN = 256


class RecordingFP8Experts(CPUExperts):
    """An FP8 block-128 input kernel that records the input it is handed."""

    def apply(self, *, output, hidden_states, a1q_scale, **kwargs):  # type: ignore[override]
        self.inputs.append((hidden_states, a1q_scale))
        output.zero_()


def test_fp8_rows_reach_the_kernel_with_row_major_scales(monkeypatch):
    """FP8 rows whose scales arrive MN-major (as DeepEP returns them) reach
    the kernel with the same scales laid out row-major.

    Why: vLLM's DeepGEMM permute reads each row's scales as contiguous; fed
    the transport's MN-major scales it mixed up the groups and every FP8
    token came out garbage (GSM8K 0.0 on Qwen3-30B-A3B-FP8 over DeepEP M2N).
    """
    monkeypatch.setattr(
        routed_experts, "VALIDATED_EXPERTS", {"deep_gemm": (RecordingFP8Experts,)}
    )
    kernel = object.__new__(RecordingFP8Experts)
    kernel.quant_config = SimpleNamespace(
        quant_dtype=torch.float8_e4m3fn,
        weight_quant_dtype=torch.float8_e4m3fn,
        block_shape=[128, 128],
        per_act_token_quant=False,
        a1_scale=None,
        a2_scale=None,
    )
    kernel.inputs = []
    experts = FFNRoutedExperts(_model(_routed_experts(kernel, hidden=FP8_HIDDEN)))
    experts.reserve(max_rows=8, top_k=1)
    num_rows, groups = 4, FP8_HIDDEN // 128
    mn_major_scale = torch.rand(groups, num_rows).t()
    rows = RoutedRows(
        x=torch.zeros(num_rows, FP8_HIDDEN).to(torch.float8_e4m3fn),
        x_scale=mn_major_scale,
        topk_ids=torch.tensor([[0], [1], [2], [-1]], dtype=torch.int32),
        topk_weights=None,
    )

    experts.layer(MOE_LAYER)(rows, torch.empty(num_rows, FP8_HIDDEN))

    ((hidden_states, scale),) = kernel.inputs
    assert hidden_states.is_contiguous()
    assert scale.is_contiguous()
    torch.testing.assert_close(scale, mn_major_scale)


GROUP_ALIGNMENT = 4
GROUPED_ROWS = 128  # vLLM's activation kernel takes whole 128-row blocks
GROUPED_INTERMEDIATE = 128
FP8 = torch.float8_e4m3fn


class FakeDeepGemmExperts(RecordingFP8Experts):
    """Stands in for vLLM's DeepGEMM experts; ``apply`` must not run."""


def _dequant_rows(x, scale):
    return x.float() * scale.float().repeat_interleave(128, dim=1)


def _dequant_blocks(w, scale):
    return w.float() * scale.repeat_interleave(128, dim=-2).repeat_interleave(
        128, dim=-1
    )


def _quant_rows(y):
    """Per-row, per-128-channel FP8 with power-of-two scales, MN-major."""
    rows, cols = y.shape
    groups = y.float().view(rows, cols // 128, 128)
    amax = groups.abs().amax(-1).clamp_min(1e-10)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = (groups / scale[..., None]).to(FP8).view(rows, cols)
    mn_major = torch.empty(cols // 128, rows).t()
    mn_major.copy_(scale)
    return q, mn_major


class FakeDeepGemmKernels:
    """CPU versions of vLLM's grouped DeepGEMM GEMM, SiLU-quant and FP8
    quant with DeepGEMM's prefix-sum layout: a group starts at the previous
    end rounded up to the alignment; other rows are neither read nor
    written."""

    def __init__(self):
        self.gemm_inputs = []

    def gemm(self, a, b, d, group_ends, *, use_psum_layout):
        assert use_psum_layout
        self.gemm_inputs.append(a)
        x = _dequant_rows(*a)
        starts = grouped_starts(group_ends, GROUP_ALIGNMENT)
        for slot, (start, end) in enumerate(
            zip(starts.tolist(), group_ends.tolist(), strict=True)
        ):
            if end > start:
                weight = _dequant_blocks(b[0][slot], b[1][slot])
                d[start:end] = (x[start:end] @ weight.T).to(d.dtype)

    @staticmethod
    def silu_mul_quant(
        *, input, output, use_ue8m0, group_size, expert_ends, expert_alignment
    ):
        assert expert_alignment == GROUP_ALIGNMENT and group_size == 128
        gate, up = input.float().chunk(2, dim=1)
        q, scale = _quant_rows(torch.nn.functional.silu(gate) * up)
        output.copy_(q)
        return output, scale

    @staticmethod
    def quant(x, group_size, *, column_major_scales, use_ue8m0):
        assert column_major_scales and group_size == 128
        return _quant_rows(x)


def _fp8_blocks(shape, generator):
    weight = torch.randn(shape, generator=generator) * 0.1
    blocks = weight.view(*shape[:-2], shape[-2] // 128, 128, shape[-1] // 128, 128)
    amax = blocks.abs().amax(dim=(-3, -1)).clamp_min(1e-6)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = (blocks / scale[..., :, None, :, None]).to(FP8).view(shape)
    return q, scale


@pytest.fixture
def grouped_experts(monkeypatch):
    """A DeepGEMM FP8 layer on SM90 with fp32 scales: reads grouped rows."""
    kernels = FakeDeepGemmKernels()
    monkeypatch.setattr(
        routed_experts, "VALIDATED_EXPERTS", {"deep_gemm": (FakeDeepGemmExperts,)}
    )
    monkeypatch.setattr(
        routed_experts, "_COUNT_CONSUMING_EXPERTS", (FakeDeepGemmExperts,)
    )
    monkeypatch.setattr(
        routed_experts,
        "get_mk_alignment_for_contiguous_layout",
        lambda: [GROUP_ALIGNMENT, GROUP_ALIGNMENT],
    )
    monkeypatch.setattr(
        routed_experts.current_platform,
        "is_device_capability_family",
        lambda family: family == 90,
    )
    fmt = routed_experts.DeepGemmQuantScaleFMT
    monkeypatch.setattr(fmt, "from_oracle", lambda: fmt.FLOAT32_CEIL_UE8M0)
    monkeypatch.setattr(routed_experts, "is_deep_gemm_e8m0_used", lambda: True)
    monkeypatch.setattr(
        routed_experts, "m_grouped_fp8_gemm_nt_contiguous", kernels.gemm
    )
    monkeypatch.setattr(
        routed_experts,
        "silu_mul_per_token_group_quant_fp8_colmajor",
        kernels.silu_mul_quant,
    )
    monkeypatch.setattr(routed_experts, "per_token_group_quant_fp8", kernels.quant)
    generator = torch.Generator().manual_seed(0)
    w13, w13_scale = _fp8_blocks(
        (NUM_LOCAL_EXPERTS, 2 * GROUPED_INTERMEDIATE, FP8_HIDDEN), generator
    )
    w2, w2_scale = _fp8_blocks(
        (NUM_LOCAL_EXPERTS, FP8_HIDDEN, GROUPED_INTERMEDIATE), generator
    )
    kernel = object.__new__(FakeDeepGemmExperts)
    kernel.quant_config = SimpleNamespace(
        quant_dtype=FP8,
        weight_quant_dtype=FP8,
        block_shape=[128, 128],
        per_act_token_quant=False,
        a1_scale=None,
        a2_scale=None,
        w1_scale=w13_scale,
        w2_scale=w2_scale,
        gemm1_clamp_limit=None,
        gemm1_alpha=None,
        gemm1_beta=None,
    )
    kernel.inputs = []
    layer = _routed_experts(kernel, hidden=FP8_HIDDEN)
    layer.w13_weight, layer.w2_weight = w13, w2
    experts = FFNRoutedExperts(_model(layer))
    experts.reserve(max_rows=GROUPED_ROWS, top_k=1)
    return experts, kernel, kernels, (w13, w13_scale, w2, w2_scale)


@pytest.mark.parametrize("wire", ["fp8", "bf16"])
def test_grouped_rows_run_in_place_on_vllms_grouped_deepgemm(grouped_experts, wire):
    """Grouped rows on a DeepGEMM FP8 layer skip ``apply``'s scatter and
    gather: vLLM's grouped GEMMs read the connector's prefix-sum layout in
    place, the transport's MN-major FP8 scales go straight in, each row gets
    its routing weight, and alignment gaps and tail rows stay untouched.

    Why: ``apply``'s permute and gather cost about 20% of FP8 decode and
    roughly 7x the host time per layer on Qwen3-30B-A3B over DeepEP M2N;
    a row read from the wrong group or a lost weight changes tokens.
    """
    experts, kernel, kernels, (w13, w13_scale, w2, w2_scale) = grouped_experts
    assert experts.spec.group_alignment == GROUP_ALIGNMENT
    # Slot 0: rows 0-4, gap 5-7, slot 1: empty at 8, slot 2: rows 8-14,
    # tail 15-127.
    group_ends = torch.tensor([5, 8, 15], dtype=torch.int32)
    live = torch.tensor([*range(0, 5), *range(8, 15)])
    slot_of = [0] * 5 + [2] * 7
    x_bf16 = torch.randn(GROUPED_ROWS, FP8_HIDDEN).to(torch.bfloat16)
    x, x_scale = _quant_rows(x_bf16)
    weights = torch.rand(GROUPED_ROWS, 1)
    rows = RoutedRows(
        x=x if wire == "fp8" else _dequant_rows(x, x_scale).to(torch.bfloat16),
        x_scale=x_scale if wire == "fp8" else None,
        topk_ids=None,
        topk_weights=weights,
        group_ends=group_ends,
        group_alignment=GROUP_ALIGNMENT,
    )
    out = torch.full((GROUPED_ROWS, FP8_HIDDEN), float("nan"), dtype=torch.bfloat16)

    experts.layer(MOE_LAYER)(rows, out)

    assert kernel.inputs == []  # vLLM's apply (permute + gather) never ran
    if wire == "fp8":
        assert kernels.gemm_inputs[0][1] is x_scale  # no row-major copy
    x32 = _dequant_rows(x, x_scale)
    w13_32 = _dequant_blocks(w13, w13_scale)
    w2_32 = _dequant_blocks(w2, w2_scale)
    reference = torch.stack(
        [
            weights[row, 0] * _expert(x32[row], w13_32[slot], w2_32[slot])
            for row, slot in zip(live.tolist(), slot_of, strict=True)
        ]
    )
    got = out[live].float()
    assert float((got - reference).norm() / reference.norm()) < 0.05
    inactive = torch.ones(GROUPED_ROWS, dtype=torch.bool)
    inactive[live] = False
    assert out[inactive].isnan().all()


def test_grouped_rows_with_another_alignment_take_the_generic_path(grouped_experts):
    """Rows padded to another alignment than the spec asked for go through
    vLLM's ``apply`` (which derives the slots), not the in-place GEMM.

    Why: the in-place GEMM reads the groups at the spec's alignment; any other
    padding would shift every group after the first gap.
    """
    experts, kernel, kernels, _ = grouped_experts
    rows = RoutedRows(
        x=torch.zeros(GROUPED_ROWS, FP8_HIDDEN).to(FP8),
        x_scale=torch.ones(GROUPED_ROWS, FP8_HIDDEN // 128),
        topk_ids=None,
        topk_weights=None,
        group_ends=torch.tensor([5, 5, 9], dtype=torch.int32),
        group_alignment=1,
    )

    experts.layer(MOE_LAYER)(rows, torch.empty(GROUPED_ROWS, FP8_HIDDEN))

    assert kernels.gemm_inputs == []
    ((_, _),) = kernel.inputs


def test_layer_experts_reject_rows_beyond_the_reservation(cpu_experts):
    """Why: a graph replay must never allocate a kernel workspace."""
    experts, _ = cpu_experts
    rows = RoutedRows(
        x=torch.randn(9, HIDDEN),
        x_scale=None,
        topk_ids=torch.zeros(9, 1, dtype=torch.int32),
        topk_weights=None,
    )

    with pytest.raises(RuntimeError, match="reserve"):
        experts.layer(MOE_LAYER)(rows, torch.empty(9, HIDDEN))


def test_spec_reports_local_expert_ids_and_bf16_input(cpu_experts):
    """Why: the connector's handshake checks the placement against DeepEP's
    routing and the wire format against what the kernels accept."""
    experts, _ = cpu_experts

    assert experts.spec.expert_ids == {MOE_LAYER: (3, 4, 5)}
    assert experts.spec.payload_formats == frozenset({"bf16"})
    assert experts.spec.fp8_scale_pow2 is False
    assert experts.spec.descriptor[str(MOE_LAYER)]["experts"].endswith("CPUExperts")
    # Triton reads rows wherever they are: no group padding.
    assert experts.spec.group_alignment == 1


@pytest.mark.parametrize("monolithic", [False, True])
def test_binding_rejects_kernels_that_are_not_validated(monkeypatch, monolithic):
    """An unvalidated or monolithic kernel fails at startup, naming the
    validated --moe-backend values.

    Why: an unvalidated kernel may read the received rows wrongly and serve
    wrong tokens without an error.
    """
    monkeypatch.setattr(
        routed_experts,
        "VALIDATED_EXPERTS",
        {"triton": () if not monolithic else (CPUExperts,)},
    )
    layer = _routed_experts(_cpu_experts(), monolithic=monolithic)

    with pytest.raises(RuntimeError, match="moe-backend"):
        FFNRoutedExperts(_model(layer))


def _vllm_config(moe_backend, quant_config=None):
    return SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend=moe_backend),
        quant_config=quant_config,
    )


def _block_fp8():
    return Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])


@pytest.mark.parametrize(
    ("quant_config", "deep_gemm", "expected"),
    [
        (None, True, "triton"),
        (_block_fp8, True, "deep_gemm"),
        (_block_fp8, False, "triton"),
    ],
    ids=["bf16", "block-fp8", "block-fp8-without-deepgemm"],
)
def test_auto_moe_backend_resolves_to_a_validated_backend(
    monkeypatch, quant_config, deep_gemm, expected
):
    """Why: vLLM's own ``auto`` can pick a monolithic FlashInfer kernel the
    FFN rejects only after a full weight load."""
    monkeypatch.setattr(routed_experts, "is_deep_gemm_supported", lambda: deep_gemm)
    vllm_config = _vllm_config(
        "auto", quant_config() if quant_config is not None else None
    )

    assert select_ffn_moe_backend(vllm_config) == expected
    assert vllm_config.kernel_config.moe_backend == expected


def test_explicit_unvalidated_moe_backend_fails_before_load():
    with pytest.raises(RuntimeError, match="not validated"):
        select_ffn_moe_backend(_vllm_config("flashinfer_cutlass"))


@pytest.mark.parametrize(
    ("configured", "legacy", "expected"),
    [
        ("auto", "fused_experts", "triton"),
        ("auto", "deepgemm", "deep_gemm"),
        ("triton", "deepgemm", "triton"),
    ],
)
def test_deprecated_expert_backend_maps_only_while_moe_backend_is_auto(
    monkeypatch, configured, legacy, expected
):
    """Why: existing recipes set ``expert_backend``; an explicit
    ``--moe-backend`` is the newer, engine-wide choice and wins."""
    monkeypatch.setattr(routed_experts, "is_deep_gemm_supported", lambda: True)
    vllm_config = _vllm_config(configured)

    selected = select_ffn_moe_backend(vllm_config, {"expert_backend": legacy})

    assert selected == expected
