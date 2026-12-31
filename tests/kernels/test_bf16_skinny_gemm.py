# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for BF16 skinny GEMMs and model-specific selectors."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import regex as re
import torch
from torch import nn

from vllm.model_executor.kernels.linear.cute_dsl import (
    skinny_gemm_plans as skinny_plans,
)
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    SkinnyGemmConfig,
)
from vllm.model_executor.layers.utils import maybe_use_skinny_gemm
from vllm.models.deepseek_v32.nvidia import glm52_low_latency_gemm as glm52_gemm
from vllm.models.kimi_k3.nvidia import low_latency_gemm as k3_gemm
from vllm.models.kimi_k3.nvidia.low_latency_gemm import KIMI_K3_PROJECTIONS
from vllm.models.qwen4_exp.nvidia import low_latency_gemm as qwen4_exp_gemm
from vllm.platforms import current_platform

# Keyed by local (N, K): (cute token counts, dsv3 token counts). 1536x7168 is
# the unified shared_gate_up_proj/mla_g_proj entry (dsv3 M1..16).
EXPECTED_SELECTIONS = {
    (1536, 128): (set(), set(range(1, 17))),
    (3072, 128): (set(), set(range(1, 17))),
    (1536, 7168): (set(), set(range(1, 17))),
    (3072, 7168): (set(range(1, 6)), set()),
    (2112, 7168): (set(), set(range(1, 17))),
    (2304, 1536): (set(), set(range(1, 17))),
    (4608, 1536): (set(), set(range(1, 17))),
    (3584, 7168): ({1}, set()),
    (6288, 7168): (set(range(1, 5)), set()),
    (12448, 7168): (set(range(1, 4)), set()),
    (7168, 768): (set(), set(range(1, 17))),
    (7168, 1536): ({1}, set()),
    (7168, 3072): ({1, 2}, set()),
    (7168, 3584): ({1, 2}, set()),
    (7168, 4224): ({1}, set()),
    (7168, 8448): (set(range(1, 4)), set()),
    (8448, 7168): ({1, 2}, set()),
    (16896, 7168): ({1, 2}, set()),
    (7168, 14336): ({1, 2}, set()),
    (20480, 7168): (set(range(1, 5)), set()),
    (40960, 7168): (set(range(1, 5)), set()),
    # TP16.
    (3216, 7168): (set(range(1, 6)), set(range(9, 16))),
    (768, 7168): (set(range(1, 5)), set(range(5, 17))),
    (1152, 1536): ({1}, set(range(2, 17))),
    (768, 128): (set(), set(range(1, 17))),
    (7168, 384): (set(), set(range(1, 9))),
    (4224, 7168): (set(range(1, 4)), set(range(4, 9))),
    (10240, 7168): (set(range(1, 5)), set()),
}

K3ProjectionTable = dict[tuple[int, int], k3_gemm.ProjectionSpec]
K3_GPU_TABLES = (
    ((10, 3), k3_gemm.KIMI_K3_PROJECTIONS),
    ((9, 0), k3_gemm.KIMI_K3_PROJECTIONS_SM90),
)

CUTE_CASES = [
    (capability, spec.n, spec.k, num_tokens)
    for capability, table in K3_GPU_TABLES
    for spec in table.values()
    for num_tokens, _ in spec.cute_configs
]

RESIDUAL_CUTE_CASES = [
    (spec.n, spec.k, num_tokens)
    for spec in k3_gemm.KIMI_K3_PROJECTIONS.values()
    for num_tokens, _ in spec.residual_configs
]

GLM_GPU_TABLES = (
    ((10, 0), glm52_gemm.GLM52_PROJECTIONS_SM100),
    ((10, 3), glm52_gemm.GLM52_PROJECTIONS),
    ((10, 7), glm52_gemm.GLM52_PROJECTIONS_SM107),
)
GLM_GPU_TABLE_IDS = [f"sm{major}{minor}" for (major, minor), _ in GLM_GPU_TABLES]

GLM_CUTE_CASES = [
    (capability, spec.n, spec.k, num_tokens)
    for capability, table in GLM_GPU_TABLES
    for spec in table.values()
    for num_tokens, _ in spec.cute_configs
]


def _warp_splitk_probe_tokens(spec: glm52_gemm.GLM52ProjectionSpec) -> set[int]:
    """The smallest and largest M served by each planned warp split-K tactic."""
    tokens_by_tactic: dict[glm52_gemm.WarpSplitKConfig, list[int]] = {}
    for num_tokens, config in spec.warp_splitk_configs:
        tokens_by_tactic.setdefault(config, []).append(num_tokens)
    return {
        num_tokens
        for tokens in tokens_by_tactic.values()
        for num_tokens in (min(tokens), max(tokens))
    }


# Derived from the tables, so a warp split-K row cannot be added untested.
GLM_WARP_SPLITK_CASES = sorted(
    (capability, spec.n, spec.k, num_tokens)
    for capability, table in GLM_GPU_TABLES
    for spec in table.values()
    for num_tokens in _warp_splitk_probe_tokens(spec)
)

QWEN4_EXP_SM80_CASES = [
    (n, k, num_tokens, config)
    for (n, k), plans in qwen4_exp_gemm.QWEN4_EXP_SM80_GEMM_PLANS.items()
    for num_tokens, config in plans.items()
]

QWEN4_EXP_SM89_CASES = [
    (n, k, num_tokens, config)
    for (n, k), plans in qwen4_exp_gemm.QWEN4_EXP_SM89_GEMM_PLANS.items()
    for num_tokens, config in plans.items()
]

QWEN4_EXP_SM90_CASES = [
    (n, k, num_tokens, config)
    for (n, k), plans in qwen4_exp_gemm.QWEN4_EXP_SM90_GEMM_PLANS.items()
    for num_tokens, config in plans.items()
]

QWEN4_EXP_SM100_CASES = [
    (n, k, num_tokens, config)
    for (n, k), plans in qwen4_exp_gemm.QWEN4_EXP_SM100_GEMM_PLANS.items()
    for num_tokens, config in plans.items()
]

QWEN4_EXP_SM120_CASES = [
    (n, k, num_tokens, config)
    for (n, k), plans in qwen4_exp_gemm.QWEN4_EXP_SM120_GEMM_PLANS.items()
    for num_tokens, config in plans.items()
]

QWEN4_EXP_SM121_CASES = [
    (n, k, num_tokens, config)
    for (n, k), plans in qwen4_exp_gemm.QWEN4_EXP_SM121_GEMM_PLANS.items()
    for num_tokens, config in plans.items()
]

EXPECTED_CUTE_CONFIGS = {
    (3072, 7168, 1): (224, 3, 4, 8),
    (3072, 7168, 2): (128, 3, 2, 8),
    (3072, 7168, 3): (128, 2, 1, 8),
    (3072, 7168, 4): (64, 2, 2, 8),
    (3072, 7168, 5): (128, 3, 1, 8),
    (3584, 7168, 1): (224, 2, 4, 8),
    (6288, 7168, 1): (224, 3, 4, 8),
    (6288, 7168, 2): (64, 3, 2, 8),
    (6288, 7168, 3): (32, 3, 4, 8),
    (6288, 7168, 4): (128, 6, 1, 8),
    (12448, 7168, 1): (224, 4, 2, 8),
    (12448, 7168, 2): (64, 4, 2, 8),
    (12448, 7168, 3): (64, 2, 2, 8),
    (7168, 1536, 1): (96, 4, 2, 8),
    (7168, 3072, 1): (96, 2, 4, 8),
    (7168, 3072, 2): (32, 4, 4, 8),
    (7168, 3584, 1): (224, 4, 2, 8),
    (7168, 3584, 2): (64, 4, 2, 8),
    (7168, 4224, 1): (96, 4, 2, 4),
    (7168, 8448, 1): (32, 4, 4, 8),
    (7168, 8448, 2): (96, 4, 1, 8),
    (7168, 8448, 3): (96, 4, 1, 8),
    (8448, 7168, 1): (224, 3, 4, 8),
    (8448, 7168, 2): (32, 4, 4, 8),
    (16896, 7168, 1): (224, 6, 4, 8),
    (16896, 7168, 2): (32, 4, 4, 8),
    (7168, 14336, 1): (256, 2, 1, 4),
    (7168, 14336, 2): (224, 4, 2, 8),
    (20480, 7168, 1): (224, 4, 2, 8),
    (20480, 7168, 2): (64, 4, 2, 8),
    (20480, 7168, 3): (64, 2, 2, 8),
    (20480, 7168, 4): (64, 4, 1, 8),
    (40960, 7168, 1): (128, 4, 2, 8),
    (40960, 7168, 2): (64, 4, 2, 8),
    (40960, 7168, 3): (64, 2, 2, 8),
    (40960, 7168, 4): (64, 4, 1, 8),
    # TP16.
    (3216, 7168, 1): (224, 3, 4, 8),
    (3216, 7168, 2): (128, 4, 2, 8),
    (3216, 7168, 3): (128, 2, 1, 8),
    (3216, 7168, 4): (64, 2, 2, 8),
    (3216, 7168, 5): (128, 3, 1, 8),
    (768, 7168, 1): (224, 2, 4, 8),
    (768, 7168, 2): (224, 2, 2, 8),
    (768, 7168, 3): (224, 2, 2, 8),
    (768, 7168, 4): (224, 2, 2, 8),
    (1152, 1536, 1): (192, 3, 4, 8),
    (4224, 7168, 1): (224, 3, 4, 8),
    (4224, 7168, 2): (128, 2, 1, 8),
    (4224, 7168, 3): (64, 2, 2, 8),
    (10240, 7168, 1): (224, 4, 2, 8),
    (10240, 7168, 2): (32, 2, 4, 8),
    (10240, 7168, 3): (64, 4, 1, 8),
    (10240, 7168, 4): (64, 4, 1, 8),
    # Kimi K3.1 DSA packed projections: q_a/kv_a/wk/weights, q_b/wq (TP1, TP8).
    (2272, 7168, 1): (224, 4, 2, 8),
    (2272, 7168, 2): (224, 4, 2, 8),
    (2272, 7168, 3): (128, 2, 2, 8),
    (2272, 7168, 4): (224, 4, 1, 8),
    (2272, 7168, 5): (128, 2, 1, 8),
    (6400, 1536, 1): (64, 4, 2, 8),
    (22528, 1536, 1): (32, 8, 2, 8),
}

EXPECTED_RESIDUAL_CUTE_CONFIGS = {
    (7168, 3584, 1): (64, 4, 2, 8),
    (7168, 3584, 2): (64, 7, 2, 8),
    (7168, 3584, 3): (64, 2, 1, 8),
    (7168, 3584, 4): (64, 2, 1, 8),
}


def _config_tuple(config) -> tuple[int, int, int, int]:
    return (
        config.block_size,
        config.outputs_per_block,
        config.k_unroll,
        config.vector_width,
    )


def test_table_is_keyed_by_shape() -> None:
    for (n, k), spec in k3_gemm.KIMI_K3_PROJECTIONS.items():
        assert (spec.n, spec.k) == (n, k)


def test_every_dsv3_routed_shape_is_instantiated() -> None:
    """dsv3_fused_a_gemm specializes on (K, N); an unlisted shape raises.

    The table routes by shape while the kernel is built per shape, so a missing
    instantiation only shows up at the token counts that route to dsv3. Checking
    it here needs no GPU, which is the point -- a GPU-only check is exactly what
    let (3216, 7168) ship without its DISPATCH_DSV3_SHAPE(7168, 3216).
    """
    source = (
        Path(__file__).resolve().parents[2] / "csrc" / "dsv3_fused_a_gemm.cu"
    ).read_text(encoding="utf-8")
    # Benchmark-only shapes live behind VLLM_K3_BENCH_SHAPES and are not built
    # by default, so they must not count as available.
    production_macros = source.split("#ifdef VLLM_K3_BENCH_SHAPES")[0]
    explicit = source.split("#undef DISPATCH_DSV3_SHAPE")[1].split(
        "#ifdef VLLM_K3_BENCH_SHAPES"
    )[0]
    compiled = {
        (int(hd_in), int(hd_out))
        for hd_in, hd_out in re.findall(
            r"DISPATCH_DSV3_SHAPE\((\d+),\s*(\d+)\)", production_macros
        )
    } | {
        (int(hd_in), int(hd_out))
        for hd_in, hd_out in re.findall(
            r"hd_in == (\d+) && hd_out == (\d+)",
            production_macros + explicit,
        )
    }
    assert compiled, "failed to parse the dispatch list"

    specs: list[k3_gemm.ProjectionSpec | glm52_gemm.GLM52ProjectionSpec] = [
        *KIMI_K3_PROJECTIONS.values(),
        *k3_gemm.KIMI_K3_PROJECTIONS_SM100.values(),
        *k3_gemm.KIMI_K3_PROJECTIONS_SM90.values(),
        *(spec for _, table in GLM_GPU_TABLES for spec in table.values()),
    ]
    missing = sorted(
        (spec.n, spec.k)
        for spec in specs
        if spec.dsv3_tokens and (spec.k, spec.n) not in compiled
    )
    assert not missing, (
        f"routed to dsv3 with no instantiation: {missing}; add "
        "DISPATCH_DSV3_SHAPE(K, N) for each"
    )


def test_packed_row_major_rejects_single_row_slice() -> None:
    packed = torch.empty(1, 128)
    sliced = torch.empty(1, 144)[:, :128]

    assert packed.is_contiguous()
    assert sliced.is_contiguous()
    assert k3_gemm._is_packed_row_major(packed)
    assert not k3_gemm._is_packed_row_major(sliced)


def test_cute_configs_match_measured_table() -> None:
    configs = [
        (spec.n, spec.k, num_tokens, config)
        for spec in k3_gemm.KIMI_K3_PROJECTIONS.values()
        for num_tokens, config in spec.cute_configs
    ]
    actual = {
        (n, k, num_tokens): _config_tuple(config)
        for n, k, num_tokens, config in configs
    }
    assert actual == EXPECTED_CUTE_CONFIGS
    static_k_configs = {
        (n, k, num_tokens, config.static_k)
        for n, k, num_tokens, config in configs
        if config.static_k is not None
    }
    assert static_k_configs == {(7168, 14336, 1, 14336)}


def test_residual_cute_configs_match_measured_table() -> None:
    actual = {
        (spec.n, spec.k, num_tokens): _config_tuple(config)
        for spec in k3_gemm.KIMI_K3_PROJECTIONS.values()
        for num_tokens, config in spec.residual_configs
    }
    assert actual == EXPECTED_RESIDUAL_CUTE_CONFIGS


def test_kda_overlap_configs_match_measured_table() -> None:
    assert k3_gemm.KDA_PROJECTION_OVERLAP_MAX_TOKENS == 14
    assert k3_gemm.KDA_SKINNY_N_MAX_TOKENS == 14
    assert k3_gemm.KDA_SKINNY_K_MAX_TOKENS == 14
    assert _config_tuple(k3_gemm.KDA_M1_QKVG_CONFIG) == (64, 4, 2, 8)
    assert _config_tuple(k3_gemm.KDA_M1_FAB_CONFIG) == (224, 1, 2, 8)
    assert {
        num_tokens: _config_tuple(config)
        for num_tokens, config in k3_gemm.KDA_QKVG_CONFIGS.items()
    } == {
        1: (64, 4, 2, 8),
        2: (64, 3, 2, 8),
    }


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="KDA CuTeDSL helper requires CUDA"
)
@pytest.mark.parametrize(
    "compute_capability,supported",
    [((9, 0), False), ((10, 0), True), ((10, 3), True), ((12, 0), True)],
)
def test_kda_mixed_precision_bf16_fma_capability(
    monkeypatch: pytest.MonkeyPatch,
    compute_capability: tuple[int, int],
    supported: bool,
) -> None:
    from vllm.models.kimi_k3.nvidia.ops.cute_dsl import kda_skinny_gemm

    capability = compute_capability[0] * 10 + compute_capability[1]
    monkeypatch.setattr(
        kda_skinny_gemm.current_platform,
        "has_device_capability",
        lambda target, device_id=0: capability >= target,
    )

    assert kda_skinny_gemm._has_mixed_precision_bf16_fma() is supported


@pytest.mark.parametrize("num_tokens", [2, 8, 14])
def test_kda_skinny_gemms_sm90_cuda_graph(num_tokens: int) -> None:
    """Hopper must compile and capture the pre-SM100 FMA specialization."""
    _require_capability_and_cute((9, 0))
    from vllm.models.kimi_k3.nvidia.ops.cute_dsl.kda_skinny_gemm import (
        KdaSkinnyGemm,
    )

    torch.manual_seed(43 + num_tokens)
    hidden_states = torch.randn(num_tokens, 7168, dtype=torch.bfloat16, device="cuda")
    f_ab_weight = torch.randn(144, 7168, dtype=torch.bfloat16, device="cuda")
    f_b_weight = torch.randn(1536, 128, dtype=torch.bfloat16, device="cuda")
    gemm = KdaSkinnyGemm()

    gemm.run_k(gemm.run_n(hidden_states, f_ab_weight), f_b_weight)
    torch.accelerator.synchronize()

    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        projected_fab = gemm.run_n(hidden_states, f_ab_weight)
        projected_fb = gemm.run_k(projected_fab, f_b_weight)
    torch.cuda.current_stream().wait_stream(capture_stream)
    graph.replay()
    torch.accelerator.synchronize()

    expected_fab = torch.nn.functional.linear(
        hidden_states.float(), f_ab_weight.float()
    )
    expected_fb = torch.nn.functional.linear(
        expected_fab[:, :128].to(torch.bfloat16).float(), f_b_weight.float()
    )
    for actual, expected in (
        (projected_fab, expected_fab),
        (projected_fb, expected_fb),
    ):
        cosine = torch.nn.functional.cosine_similarity(
            actual.float().flatten(), expected.flatten(), dim=0
        ).item()
        assert cosine > 0.999


@pytest.mark.parametrize("tp_size", [1, 2, 4, 16])
def test_kda_projection_overlap_is_tp8_only(tp_size: int) -> None:
    from vllm.models.kimi_k3.nvidia.kda import KimiK3DeltaAttention

    kda = KimiK3DeltaAttention.__new__(KimiK3DeltaAttention)
    nn.Module.__init__(kda)
    kda.tp_size = tp_size
    kda._projection_overlap_max_tokens = 0

    assert not k3_gemm._enable_kda_projection_overlap(kda)
    assert kda._projection_overlap_max_tokens == 0


@pytest.mark.parametrize(
    ("capability", "expected"),
    [
        ((9, 0), None),
        ((10, 0), "cute-dsl"),
        ((10, 3), "cute-dsl"),
        ((10, 7), None),
        ((12, 0), None),
    ],
)
def test_kda_qkvg_flashinfer_backend(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    expected: str | None,
) -> None:
    monkeypatch.setattr(
        current_platform,
        "is_device_capability",
        lambda candidate: candidate == capability,
    )

    assert k3_gemm._kda_qkvg_flashinfer_backend() == expected


@pytest.mark.parametrize("backend", ["cute-dsl", None])
def test_kda_qkvg_autotune_enables_full_overlap(
    monkeypatch: pytest.MonkeyPatch,
    backend: str | None,
) -> None:
    flashinfer_gemm = pytest.importorskip("flashinfer.gemm")

    from vllm.models.kimi_k3.nvidia.kda import KimiK3DeltaAttention

    kda = KimiK3DeltaAttention.__new__(KimiK3DeltaAttention)
    nn.Module.__init__(kda)
    kda._projection_overlap_max_tokens = max(k3_gemm.KDA_QKVG_CONFIGS)
    kda.in_proj_qkvgfab = nn.Module()
    kda.in_proj_qkvgfab.weight = nn.Parameter(
        torch.empty(6144, 8, dtype=torch.bfloat16),
        requires_grad=False,
    )
    calls = []

    def fake_mm_bf16(a, b, *, pdl, backend):
        calls.append((a.shape, b.shape, pdl, backend))
        return torch.empty(a.shape[0], b.shape[1], dtype=a.dtype)

    monkeypatch.setattr(flashinfer_gemm, "mm_bf16", fake_mm_bf16)
    monkeypatch.setattr(
        k3_gemm,
        "_kda_qkvg_flashinfer_backend",
        lambda: backend,
    )

    k3_gemm.autotune_kda_qkvg(kda)

    expected_calls = []
    if backend is not None:
        expected_calls.append(
            (torch.Size([14, 8]), torch.Size([8, 6144]), True, "cute-dsl")
        )
    assert calls == expected_calls
    assert (
        kda._projection_overlap_max_tokens == k3_gemm.KDA_PROJECTION_OVERLAP_MAX_TOKENS
    )


def test_glm52_projection_plans_are_separate() -> None:
    qkv_a = glm52_gemm.GLM52_QKV_A_PROJECTION
    q_b = glm52_gemm.GLM52_Q_B_PROJECTION

    qkv_a_plan = qkv_a.build_plan()
    q_b_plan = q_b.build_plan()

    assert (qkv_a.n, qkv_a.k, set(qkv_a_plan)) == (
        2624,
        6144,
        set(range(1, 17)),
    )
    assert (q_b.n, q_b.k, set(q_b_plan)) == (
        2048,
        2048,
        set(range(1, 17)),
    )
    assert {
        num_tokens
        for num_tokens, (backend, _) in qkv_a_plan.items()
        if backend == "cute"
    } == {1, 2}
    assert {
        num_tokens
        for num_tokens, (backend, _) in qkv_a_plan.items()
        if backend == "dsv3_fused_a"
    } == set(range(3, 17))
    assert {
        num_tokens for num_tokens, (backend, _) in q_b_plan.items() if backend == "cute"
    } == {1, 2}
    assert {
        num_tokens
        for num_tokens, (backend, _) in q_b_plan.items()
        if backend == "dsv3_fused_a"
    } == set(range(3, 17))

    eh = glm52_gemm.GLM52_EH_PROJECTION
    eh_plan = eh.build_plan()
    assert (eh.n, eh.k) == (6144, 12288)
    # The MTP eh_proj has no dsv3 winners; M >= 4 falls back to cuBLAS.
    assert set(eh_plan) == {1, 2, 3}
    assert all(backend == "cute" for backend, _ in eh_plan.values())


@pytest.mark.parametrize(
    "capability,expected",
    [
        ((10, 3), glm52_gemm.GLM52_PROJECTIONS),
        ((10, 7), glm52_gemm.GLM52_PROJECTIONS_SM107),
        ((10, 0), glm52_gemm.GLM52_PROJECTIONS_SM100),
        ((9, 0), None),
    ],
)
def test_glm52_low_latency_table_capability_routing(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    expected: dict[tuple[int, int], glm52_gemm.GLM52ProjectionSpec] | None,
) -> None:
    monkeypatch.setattr(
        glm52_gemm.current_platform,
        "is_device_capability",
        lambda cc: cc == capability,
    )
    # Keep build_glm52_plan from registering CuTe warmup configs process-wide.
    monkeypatch.setattr(
        glm52_gemm.shape_dynamic_skinny_gemm, "is_available", lambda: False
    )
    monkeypatch.setattr(glm52_gemm, "_warp_splitk_module", lambda: None)
    assert glm52_gemm._low_latency_table() is expected

    # The MTP eh_proj is a plain nn.Linear and gets its plan from the same table.
    eh_weight = torch.empty(6144, 12288, dtype=torch.bfloat16, device="meta")
    eh_plan = glm52_gemm.build_glm52_plan(eh_weight, torch.bfloat16)
    assert eh_plan == (
        None if expected is None else expected[(6144, 12288)].build_plan()
    )


def test_glm52_layout_rejects_nonpacked_single_row_view() -> None:
    single_row = torch.empty(1, 144)[:, :128]
    multiple_rows = torch.empty(2, 144)[:, :128]

    assert single_row.stride() == multiple_rows.stride() == (144, 1)
    assert not glm52_gemm._is_supported_row_major(single_row)
    assert not glm52_gemm._is_supported_row_major(multiple_rows)


def test_glm52_sm107_warp_splitk_rows() -> None:
    small, large = (16, 8, 256, 16, 2), (32, 16, 256, 9, 2)
    assert dict(glm52_gemm._warp_splitk_rows({2: small, 4: large})) == {
        1: small,
        2: small,
        3: large,
        4: large,
    }
    assert set(dict(glm52_gemm._warp_splitk_rows({16: small}, first_m=9))) == set(
        range(9, 17)
    )

    covered = {}
    for spec in glm52_gemm.GLM52_PROJECTIONS_SM107.values():
        plan = spec.build_plan()
        tokens_by_backend = {
            "cute": {num_tokens for num_tokens, _ in spec.cute_configs},
            "dsv3_fused_a": set(spec.dsv3_tokens),
            "fi_warp_splitk": {
                num_tokens for num_tokens, _ in spec.warp_splitk_configs
            },
        }
        # Each M has one backend: a later backend must not hide another's row.
        assert sum(map(len, tokens_by_backend.values())) == len(plan)
        for backend, tokens in tokens_by_backend.items():
            assert {m for m, (b, _) in plan.items() if b == backend} == tokens
        covered[(spec.n, spec.k)] = set(plan)
    # q_b at TP8 is the SM103 entry; the shared expert down uses cuBLAS from M=25.
    assert covered.pop((2048, 2048)) == set(range(1, 17))
    assert covered.pop((6144, 512)) == set(range(1, 25))
    assert all(tokens == set(range(1, 33)) for tokens in covered.values())


def test_glm52_warp_splitk_warmup_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

    kernel = glm52_gemm._WARP_SPLITK_GEMM
    compiled: list[object] = []
    monkeypatch.setattr(glm52_gemm, "_warp_splitk_module", lambda: object())
    monkeypatch.setattr(kernel, "compile", compiled.append)
    monkeypatch.setattr(
        glm52_gemm.shape_dynamic_skinny_gemm, "is_available", lambda: False
    )
    o_proj = glm52_gemm.GLM52_PROJECTIONS_SM107[(6144, 4096)]
    wk = glm52_gemm.GLM52_PROJECTIONS_SM107[(160, 6144)]
    registry = JitWarmupRegistry(None)

    with registry.activate():
        for spec in (o_proj, wk, o_proj):
            glm52_gemm._request_warmup(torch.bfloat16, spec)
    registry.warmup()

    # One registration per projection; M is dynamic, so one key per (N, K, tactic).
    assert len(registry) == 2
    planned = {
        kernel.CompileKey(n=spec.n, k=spec.k, tactic=config)
        for spec in (o_proj, wk)
        for _, config in spec.warp_splitk_configs
    }
    assert len(compiled) == len(planned)
    assert set(compiled) == planned


@pytest.mark.parametrize("capability,table", GLM_GPU_TABLES, ids=GLM_GPU_TABLE_IDS)
def test_glm52_installer_maps_only_selected_unquantized_shapes(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    table: dict[tuple[int, int], glm52_gemm.GLM52ProjectionSpec],
) -> None:
    class FakeLinearBase(nn.Module):
        def __init__(
            self,
            n: int,
            k: int,
            quant_method: object,
        ) -> None:
            super().__init__()
            self.weight = nn.Parameter(
                torch.empty(
                    n,
                    k,
                    dtype=torch.bfloat16,
                    device="meta",
                )
            )
            self.quant_method = quant_method

    qkv_a = glm52_gemm.GLM52_QKV_A_PROJECTION
    q_b = glm52_gemm.GLM52_Q_B_PROJECTION
    root = nn.Module()
    root.attn = nn.Module()
    root.attn.fused_qkv_a_proj = FakeLinearBase(
        qkv_a.n, qkv_a.k, glm52_gemm.UnquantizedLinearMethod()
    )
    root.attn.q_b_proj = FakeLinearBase(
        q_b.n, q_b.k, glm52_gemm.UnquantizedLinearMethod()
    )
    root.same_shape_other_name = FakeLinearBase(
        qkv_a.n, qkv_a.k, glm52_gemm.UnquantizedLinearMethod()
    )
    root.quantized = nn.Module()
    quantized_method = object()
    root.quantized.q_b_proj = FakeLinearBase(q_b.n, q_b.k, quantized_method)
    root.wrong_shape = nn.Module()
    root.wrong_shape.fused_qkv_a_proj = FakeLinearBase(
        qkv_a.n + 1, qkv_a.k, glm52_gemm.UnquantizedLinearMethod()
    )
    # o_proj at TP4 is in the SM103 and SM107 tables.
    root.attn.o_proj = FakeLinearBase(6144, 4096, glm52_gemm.UnquantizedLinearMethod())
    monkeypatch.setattr(glm52_gemm, "LinearBase", FakeLinearBase)
    monkeypatch.setattr(
        glm52_gemm.current_platform,
        "is_device_capability",
        lambda cc: cc == capability,
    )
    monkeypatch.setattr(
        glm52_gemm.shape_dynamic_skinny_gemm,
        "is_available",
        lambda: False,
    )
    monkeypatch.setattr(glm52_gemm, "_warp_splitk_module", lambda: None)

    glm52_gemm.enable_glm52_low_latency_gemm(
        root,
        torch.bfloat16,
    )

    assert isinstance(
        root.attn.fused_qkv_a_proj.quant_method,
        glm52_gemm.GLM52LowLatencyLinearMethod,
    )
    assert isinstance(
        root.attn.q_b_proj.quant_method,
        glm52_gemm.GLM52LowLatencyLinearMethod,
    )
    assert (
        root.attn.fused_qkv_a_proj.quant_method._plan
        == table[(qkv_a.n, qkv_a.k)].build_plan()
    )
    assert root.attn.q_b_proj.quant_method._plan == table[(q_b.n, q_b.k)].build_plan()
    if (6144, 4096) in table:
        assert root.attn.o_proj.quant_method._plan == table[(6144, 4096)].build_plan()
    else:
        assert type(root.attn.o_proj.quant_method) is glm52_gemm.UnquantizedLinearMethod
    assert isinstance(
        root.same_shape_other_name.quant_method,
        glm52_gemm.GLM52LowLatencyLinearMethod,
    )
    assert root.quantized.q_b_proj.quant_method is quantized_method
    assert (
        type(root.wrong_shape.fused_qkv_a_proj.quant_method)
        is glm52_gemm.UnquantizedLinearMethod
    )


@pytest.mark.parametrize("key", EXPECTED_SELECTIONS)
def test_sm103_selector_table(key: tuple[int, int]) -> None:
    n, k = key
    cute_tokens, dsv3_tokens = EXPECTED_SELECTIONS[key]
    for num_tokens in range(1, 17):
        backend = k3_gemm.select_kimi_k3_backend(num_tokens, n, k)
        if num_tokens in cute_tokens:
            assert backend == "cute"
        elif num_tokens in dsv3_tokens:
            assert backend == "dsv3_fused_a"
        else:
            assert backend is None


@pytest.mark.parametrize("key", EXPECTED_SELECTIONS)
def test_selector_requires_supported_shape_and_tokens(key: tuple[int, int]) -> None:
    n, k = key
    assert k3_gemm.select_kimi_k3_backend(0, n, k) is None
    assert k3_gemm.select_kimi_k3_backend(17, n, k) is None
    assert k3_gemm.select_kimi_k3_backend(1, n + 1, k) is None
    assert k3_gemm.select_kimi_k3_backend(1, n, k + 1) is None


def test_unlisted_shape_and_unselected_tokens_fall_back() -> None:
    # Shape absent from the table.
    assert k3_gemm.select_kimi_k3_backend(1, 1000, 1000) is None
    # o_proj (7168,1536) is CuTe M1 only; M2+ falls back.
    assert k3_gemm.select_kimi_k3_backend(2, 7168, 1536) is None


@pytest.mark.parametrize("num_tokens", range(1, 17))
def test_sm103_residual_selector_table(num_tokens: int) -> None:
    backend = k3_gemm.select_kimi_k3_backend(num_tokens, 7168, 3584, has_residual=True)
    assert backend == ("cute" if num_tokens <= 4 else None)


def test_build_plan_matches_selector() -> None:
    for spec in k3_gemm.KIMI_K3_PROJECTIONS.values():
        plan = k3_gemm._build_plan(spec)
        for num_tokens in range(1, 17):
            backend = k3_gemm.select_kimi_k3_backend(num_tokens, spec.n, spec.k)
            if backend is None:
                assert num_tokens not in plan
            else:
                assert plan[num_tokens][0] == backend


# Keyed by local (N, K): (cute token counts, dsv3 token counts). Mirrors
# KIMI_K3_PROJECTIONS_SM100, measured on B200; intentionally different from
# EXPECTED_SELECTIONS (e.g. 3584x7168 uses CuTe at M1 only on SM103 but wins
# with CuTe at M1..3 on SM100).
EXPECTED_SELECTIONS_SM100 = {
    (1536, 128): (set(), {1, 16}),
    (3072, 128): (set(), {8}),
    (1536, 7168): ({1, 2}, {4, 8}),
    (3072, 7168): ({1, 2}, set()),
    (2112, 7168): ({1, 2}, {4, 16}),
    (2304, 1536): (set(), set(range(1, 17))),
    (4608, 1536): (set(), {1, 2, 4}),
    (6288, 7168): ({1}, set()),
    (12448, 7168): ({1, 2, 3, 4}, set()),
    (7168, 768): (set(), {1}),
    # SM103-tuned config wins on B200 where the heuristic config tied.
    (7168, 1536): ({1}, set()),
    # M2 config lifted from the SM103 table (wins on B200).
    (7168, 3072): ({1, 2}, set()),
    (7168, 3584): ({1, 2}, set()),
    (7168, 8448): ({1, 2, 3}, set()),
    (8448, 7168): ({1, 2}, set()),
    (16896, 7168): ({1}, set()),
    (20480, 7168): ({1, 2, 3, 4}, set()),
    (40960, 7168): ({1, 2, 3, 4}, set()),
    (10240, 7168): ({1, 2, 3, 4}, set()),
    (3584, 7168): ({1, 2, 3}, set()),
    # TP16 shapes measured on B200.
    (768, 7168): ({1, 2, 3, 4}, set()),
    (1152, 1536): ({1}, set()),
    (3216, 7168): ({1, 2}, set()),
    (4224, 7168): ({1, 2, 3}, set()),
}


@pytest.mark.parametrize(
    "table",
    [k3_gemm.KIMI_K3_PROJECTIONS_SM100, k3_gemm.KIMI_K3_PROJECTIONS_SM90],
)
def test_device_table_is_keyed_by_shape(table: K3ProjectionTable) -> None:
    for (n, k), spec in table.items():
        assert (spec.n, spec.k) == (n, k)


@pytest.mark.parametrize("key", EXPECTED_SELECTIONS_SM100)
def test_sm100_selector_table(key: tuple[int, int]) -> None:
    n, k = key
    spec = k3_gemm.KIMI_K3_PROJECTIONS_SM100[key]
    cute_tokens, dsv3_tokens = EXPECTED_SELECTIONS_SM100[key]
    for num_tokens in range(1, 17):
        backend = k3_gemm._backend_for(spec, num_tokens, has_residual=False)
        if num_tokens in cute_tokens:
            assert backend == "cute"
        elif num_tokens in dsv3_tokens:
            assert backend == "dsv3_fused_a"
        else:
            assert backend is None


@pytest.mark.parametrize(
    "table",
    [k3_gemm.KIMI_K3_PROJECTIONS_SM100, k3_gemm.KIMI_K3_PROJECTIONS_SM90],
)
def test_device_build_plan_matches_table(table: K3ProjectionTable) -> None:
    for spec in table.values():
        plan = k3_gemm._build_plan(spec)
        for num_tokens in range(1, 17):
            backend = k3_gemm._backend_for(spec, num_tokens, has_residual=False)
            if backend is None:
                assert num_tokens not in plan
            else:
                assert plan[num_tokens][0] == backend


def test_sm90_table_covers_measured_points() -> None:
    specs = k3_gemm.KIMI_K3_PROJECTIONS_SM90.values()
    assert len(k3_gemm.KIMI_K3_PROJECTIONS_SM90) == 18
    assert sum(len(spec.cute_configs) + len(spec.dsv3_tokens) for spec in specs) == 90


def test_low_latency_table_capability_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(k3_gemm, "_is_sm103", lambda: True)
    assert k3_gemm._low_latency_table() is k3_gemm.KIMI_K3_PROJECTIONS

    monkeypatch.setattr(k3_gemm, "_is_sm103", lambda: False)
    monkeypatch.setattr(
        k3_gemm.current_platform,
        "is_device_capability",
        lambda cc: cc == (10, 0),
    )
    assert k3_gemm._low_latency_table() is k3_gemm.KIMI_K3_PROJECTIONS_SM100

    monkeypatch.setattr(
        k3_gemm.current_platform,
        "is_device_capability",
        lambda cc: cc == (9, 0),
    )
    assert k3_gemm._low_latency_table() is k3_gemm.KIMI_K3_PROJECTIONS_SM90

    monkeypatch.setattr(
        k3_gemm.current_platform, "is_device_capability", lambda cc: False
    )
    assert k3_gemm._low_latency_table() is None


def test_qwen4_exp_hopper_plans_are_valid() -> None:
    plans = qwen4_exp_gemm.QWEN4_EXP_SM90_GEMM_PLANS

    assert len(plans) == 18
    assert sum(map(len, plans.values())) == 76
    assert (320, 10240) in plans
    assert (10240, 320) not in plans
    for (n, k), shape_plans in plans.items():
        for num_tokens, config in shape_plans.items():
            assert config.num_rows == num_tokens
            assert n % config.outputs_per_block == 0
            assert k % (config.block_size * config.vector_width) == 0
            assert config.static_k in (None, k)


def test_qwen4_exp_ada_plans_are_valid() -> None:
    plans = qwen4_exp_gemm.QWEN4_EXP_SM89_GEMM_PLANS

    assert len(plans) == 7
    assert sum(map(len, plans.values())) == 50
    assert (64, 2048) in plans
    assert (1024, 2048) not in plans
    for (n, k), shape_plans in plans.items():
        for num_tokens, config in shape_plans.items():
            assert config.num_rows == num_tokens
            assert config.block_size % 32 == 0
            assert n % config.outputs_per_block == 0
            k_tile = config.block_size * config.vector_width
            assert k % k_tile == 0
            assert config.static_k in (None, k)
            if config.static_k is not None:
                assert config.static_k >= 2 * k_tile


def test_qwen4_exp_ampere_plans_are_valid() -> None:
    plans = qwen4_exp_gemm.QWEN4_EXP_SM80_GEMM_PLANS

    assert len(plans) == 11
    for (n, k), shape_plans in plans.items():
        for num_tokens, config in shape_plans.items():
            assert config.num_rows == num_tokens
            assert config.block_size % 32 == 0
            assert n % config.outputs_per_block == 0
            assert k % (config.block_size * config.vector_width) == 0
            assert config.static_k in (None, k)
            if config.static_k is not None:
                assert config.static_k >= 2 * config.block_size * config.vector_width


@pytest.mark.parametrize(
    "capability,expected_plans",
    [
        ((10, 3), qwen4_exp_gemm.QWEN4_EXP_SM103_GEMM_PLANS),
        ((10, 0), qwen4_exp_gemm.QWEN4_EXP_SM100_GEMM_PLANS),
        ((9, 0), qwen4_exp_gemm.QWEN4_EXP_SM90_GEMM_PLANS),
        ((12, 1), qwen4_exp_gemm.QWEN4_EXP_SM121_GEMM_PLANS),
        ((12, 0), qwen4_exp_gemm.QWEN4_EXP_SM120_GEMM_PLANS),
        ((8, 9), qwen4_exp_gemm.QWEN4_EXP_SM89_GEMM_PLANS),
        ((8, 0), qwen4_exp_gemm.QWEN4_EXP_SM80_GEMM_PLANS),
        ((8, 6), {}),
    ],
)
def test_qwen4_exp_gemm_capability_routing(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    expected_plans: dict[tuple[int, int], dict[int, SkinnyGemmConfig]],
) -> None:
    monkeypatch.setattr(
        qwen4_exp_gemm.current_platform,
        "get_device_capability",
        lambda: capability,
    )

    assert (
        qwen4_exp_gemm.QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY.get(
            qwen4_exp_gemm.current_platform.get_device_capability(), {}
        )
        == expected_plans
    )


def test_installation_is_shape_specific_and_unquantized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeLinear(nn.Module):
        def __init__(self, quant_method: object, n: int, k: int) -> None:
            super().__init__()
            self.quant_method = quant_method
            self.weight = torch.empty(n, k)

    class FakeHead(nn.Module):
        def __init__(self, n: int, k: int) -> None:
            super().__init__()
            self.quant_method = k3_gemm.UnquantizedEmbeddingMethod()
            self.weight = torch.empty(n, k)

    root = nn.Module()
    # dsv3-only shape (no cute warmup contribution).
    root.dsv3_only = FakeLinear(k3_gemm.UnquantizedLinearMethod(), 2304, 1536)
    # quantized: must be left untouched.
    quantized_method = object()
    root.quantized = FakeLinear(quantized_method, 6288, 7168)
    # cute shape.
    root.cute = FakeLinear(k3_gemm.UnquantizedLinearMethod(), 6288, 7168)
    # cute + residual shape.
    root.residual = FakeLinear(k3_gemm.UnquantizedLinearMethod(), 7168, 3584)
    # shape absent from the table: must be left untouched.
    root.unlisted = FakeLinear(k3_gemm.UnquantizedLinearMethod(), 1234, 5678)
    root.lm_head = FakeHead(20480, 7168)

    monkeypatch.setattr(k3_gemm, "LinearBase", FakeLinear)
    monkeypatch.setattr(k3_gemm, "ParallelLMHead", FakeHead)
    monkeypatch.setattr(k3_gemm, "_is_sm103", lambda: True)
    warmup_configs: set[SkinnyGemmConfig] = set()
    residual_warmup_configs: set[SkinnyGemmConfig] = set()
    monkeypatch.setattr(k3_gemm.shape_dynamic_skinny_gemm, "is_available", lambda: True)

    def request_warmup_configs(dtype, configs, *, has_residual=False):
        target = residual_warmup_configs if has_residual else warmup_configs
        target.update(configs)

    monkeypatch.setattr(
        k3_gemm.shape_dynamic_skinny_gemm,
        "request_warmup_configs",
        request_warmup_configs,
    )

    k3_gemm.enable_kimi_k3_low_latency_gemm(root, torch.bfloat16)

    assert isinstance(root.dsv3_only.quant_method, k3_gemm.KimiK3LowLatencyLinearMethod)
    assert isinstance(root.cute.quant_method, k3_gemm.KimiK3LowLatencyLinearMethod)
    assert isinstance(root.residual.quant_method, k3_gemm.KimiK3LowLatencyLinearMethod)
    assert root.quantized.quant_method is quantized_method
    assert type(root.unlisted.quant_method) is k3_gemm.UnquantizedLinearMethod
    assert isinstance(
        root.lm_head.quant_method, k3_gemm.KimiK3LowLatencyEmbeddingMethod
    )
    # Warmup covers only the installed modules' local (N, K).
    assert warmup_configs == {
        config
        for key in ((6288, 7168), (7168, 3584), (20480, 7168))
        for _, config in k3_gemm.KIMI_K3_PROJECTIONS[key].cute_configs
    }
    assert residual_warmup_configs == {
        config
        for _, config in k3_gemm.KIMI_K3_PROJECTIONS[(7168, 3584)].residual_configs
    }


@pytest.mark.parametrize(
    "dtype,platform_enabled",
    [(torch.float16, True), (torch.bfloat16, False)],
)
def test_installation_requires_bf16_sm103(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    platform_enabled: bool,
) -> None:
    class FakeLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.quant_method = k3_gemm.UnquantizedLinearMethod()
            self.weight = torch.empty(2304, 1536)

    root = nn.Module()
    root.projection = FakeLinear()
    monkeypatch.setattr(k3_gemm, "LinearBase", FakeLinear)
    monkeypatch.setattr(k3_gemm, "_is_sm103", lambda: platform_enabled)
    # Pin the rest of the capability probe so platform_enabled=False stays a
    # no-op even when the test itself runs on SM100 hardware.
    monkeypatch.setattr(
        k3_gemm.current_platform,
        "is_device_capability",
        lambda cc: platform_enabled and cc == (10, 3),
    )

    k3_gemm.enable_kimi_k3_low_latency_gemm(root, dtype)

    assert type(root.projection.quant_method) is k3_gemm.UnquantizedLinearMethod


def _require_capability_and_dsv3(capability: tuple[int, int]) -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != capability
    ):
        pytest.skip(f"dsv3_fused_a selection requires SM{capability[0]}{capability[1]}")
    if not hasattr(torch.ops._C, "dsv3_fused_a_gemm"):
        pytest.skip("dsv3_fused_a_gemm was not built")


def _require_capability_and_cute(capability: tuple[int, int]) -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != capability
    ):
        pytest.skip(f"CuTe DSL selection requires SM{capability[0]}{capability[1]}")
    if not k3_gemm.shape_dynamic_skinny_gemm.is_available():
        pytest.skip("CuTe DSL is not available")


def _require_sm103_and_dsv3() -> None:
    _require_capability_and_dsv3((10, 3))


def _require_sm103_and_cute() -> None:
    _require_capability_and_cute((10, 3))


def _glm52_device_plan(
    weight: torch.Tensor, num_tokens: int, backend: str
) -> dict[int, glm52_gemm.ResolvedCall]:
    """Plan from the device's own table, checked to route M to `backend`."""
    plan = glm52_gemm.build_glm52_plan(weight, torch.bfloat16)
    assert plan is not None and plan[num_tokens][0] == backend
    return plan


@pytest.mark.parametrize("capability,n,k,num_tokens", GLM_CUTE_CASES)
def test_glm_cute_selected_shapes(
    capability: tuple[int, int], n: int, k: int, num_tokens: int
) -> None:
    _require_capability_and_cute(capability)
    torch.manual_seed(42)
    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    plan = _glm52_device_plan(weight, num_tokens, "cute")

    output = glm52_gemm.run_glm52_plan(plan, x, weight)

    assert output is not None
    reference = x.float() @ weight.float().t()
    torch.testing.assert_close(output.float(), reference, rtol=2e-2, atol=2e-1)


@pytest.mark.parametrize("n,k,num_tokens,config", QWEN4_EXP_SM80_CASES)
def test_qwen4_exp_sm80_selected_shapes(
    n: int,
    k: int,
    num_tokens: int,
    config: SkinnyGemmConfig,
) -> None:
    """Verify SM80 Qwen4Exp skinny GEMM configs on any SM80+ CuTe-DSL GPU."""
    if not current_platform.is_cuda() or not current_platform.has_device_capability(80):
        pytest.skip("SM80+ CUDA is required")
    if not qwen4_exp_gemm.shape_dynamic_skinny_gemm.is_available():
        pytest.skip("CuTe DSL is not available")
    gen = torch.Generator(device="cuda").manual_seed(42 + num_tokens)
    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device="cuda", generator=gen)
    weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda", generator=gen)

    selected = qwen4_exp_gemm.QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY[(8, 0)][(n, k)][
        num_tokens
    ]
    assert selected == config
    assert qwen4_exp_gemm._runtime_ok(x, weight, config)
    output = qwen4_exp_gemm.shape_dynamic_skinny_gemm(x, weight, config)

    reference = torch.nn.functional.linear(x, weight)
    cosine = torch.nn.functional.cosine_similarity(
        output.float().flatten(), reference.float().flatten(), dim=0
    ).item()
    assert cosine > 0.999


@pytest.mark.parametrize("n,k,num_tokens,config", QWEN4_EXP_SM89_CASES)
def test_qwen4_exp_sm89_selected_shapes(
    monkeypatch: pytest.MonkeyPatch,
    n: int,
    k: int,
    num_tokens: int,
    config: SkinnyGemmConfig,
) -> None:
    _require_capability_and_cute((8, 9))
    torch.manual_seed(42 + num_tokens)
    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")

    assert qwen4_exp_gemm._runtime_ok(x, weight, config)
    # Fail immediately if dispatch silently falls back to F.linear.
    monkeypatch.setattr(
        torch.nn.functional,
        "linear",
        lambda *args, **kwargs: pytest.fail("unexpected F.linear fallback"),
    )
    output = qwen4_exp_gemm._qwen4_exp_low_latency_gemm(x, weight)

    reference = x.float() @ weight.float().t()
    torch.testing.assert_close(output.float(), reference, rtol=2e-2, atol=2e-1)


@pytest.mark.parametrize("n,k,num_tokens,config", QWEN4_EXP_SM90_CASES)
def test_qwen4_exp_sm90_selected_shapes(
    n: int,
    k: int,
    num_tokens: int,
    config: SkinnyGemmConfig,
) -> None:
    _require_capability_and_cute((9, 0))
    torch.manual_seed(42 + num_tokens)
    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")

    selected = qwen4_exp_gemm.QWEN4_EXP_SM90_GEMM_PLANS[(n, k)][num_tokens]
    assert selected == config
    # Make sure the skinny kernel runs, not the F.linear fallback.
    assert qwen4_exp_gemm._runtime_ok(x, weight, config)
    output = qwen4_exp_gemm._qwen4_exp_low_latency_gemm(x, weight)

    reference = torch.nn.functional.linear(x, weight)
    torch.testing.assert_close(output.float(), reference.float(), rtol=2e-2, atol=2e-1)


@pytest.mark.parametrize("n,k,num_tokens,config", QWEN4_EXP_SM100_CASES)
def test_qwen4_exp_sm100_selected_shapes(
    n: int,
    k: int,
    num_tokens: int,
    config: SkinnyGemmConfig,
) -> None:
    _require_capability_and_cute((10, 0))
    torch.manual_seed(42 + num_tokens)
    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")

    selected = qwen4_exp_gemm.QWEN4_EXP_SM100_GEMM_PLANS[(n, k)][num_tokens]
    assert selected == config
    output = qwen4_exp_gemm._qwen4_exp_low_latency_gemm(x, weight)

    reference = torch.nn.functional.linear(x, weight)
    cosine = torch.nn.functional.cosine_similarity(
        output.float().flatten(), reference.float().flatten(), dim=0
    ).item()
    assert cosine > 0.999


@pytest.mark.parametrize("n,k,num_tokens,config", QWEN4_EXP_SM120_CASES)
def test_qwen4_exp_sm120_selected_shapes(
    n: int,
    k: int,
    num_tokens: int,
    config: SkinnyGemmConfig,
) -> None:
    """Verify SM120 Qwen4Exp skinny GEMM configs on any CuTe-DSL CUDA GPU."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    if not qwen4_exp_gemm.shape_dynamic_skinny_gemm.is_available():
        pytest.skip("CuTe DSL is not available")
    torch.manual_seed(42 + num_tokens)
    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")

    selected = qwen4_exp_gemm.QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY[(12, 0)][(n, k)][
        num_tokens
    ]
    assert selected == config
    output = qwen4_exp_gemm.shape_dynamic_skinny_gemm(x, weight, config)

    reference = torch.nn.functional.linear(x, weight)
    cosine = torch.nn.functional.cosine_similarity(
        output.float().flatten(), reference.float().flatten(), dim=0
    ).item()
    assert cosine > 0.999


@pytest.mark.parametrize("n,k,num_tokens,config", QWEN4_EXP_SM121_CASES)
def test_qwen4_exp_sm121_selected_shapes(
    n: int,
    k: int,
    num_tokens: int,
    config: SkinnyGemmConfig,
) -> None:
    _require_capability_and_cute((12, 1))
    torch.manual_seed(42 + num_tokens)
    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")

    selected = qwen4_exp_gemm.QWEN4_EXP_SM121_GEMM_PLANS[(n, k)][num_tokens]
    assert selected == config
    output = qwen4_exp_gemm._qwen4_exp_low_latency_gemm(x, weight)

    reference = torch.nn.functional.linear(x, weight)
    cosine = torch.nn.functional.cosine_similarity(
        output.float().flatten(), reference.float().flatten(), dim=0
    ).item()
    assert cosine > 0.999


@pytest.mark.parametrize(
    "n,k,num_tokens,config",
    [
        pytest.param(n, k, num_tokens, config, id=f"{capability}-{n}x{k}-m{num_tokens}")
        for capability, plans in skinny_plans.SKINNY_GEMM_PLANS_BY_CAPABILITY.items()
        for (n, k), shape_plans in plans.items()
        for num_tokens, config in shape_plans.items()
    ],
)
def test_skinny_gemm_plans_are_valid(
    n: int, k: int, num_tokens: int, config: SkinnyGemmConfig
) -> None:
    """Every registered plan must satisfy the wrapper and kernel constraints."""
    assert config.num_rows == num_tokens
    assert config.block_size % 32 == 0
    assert n % config.outputs_per_block == 0
    k_tile = config.block_size * config.vector_width
    assert k % k_tile == 0
    assert config.static_k in (None, k)
    if config.static_k is not None:
        assert config.static_k >= 2 * k_tile


def test_sm86_eager_skips_skinny_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.config_utils import create_test_vllm_config
    from vllm.config import set_current_vllm_config

    config = create_test_vllm_config(model_config_kwargs={"enforce_eager": True})
    monkeypatch.setattr(
        skinny_plans.current_platform, "get_device_capability", lambda: (8, 6)
    )
    monkeypatch.setattr(
        skinny_plans.shape_dynamic_skinny_gemm, "is_available", lambda: True
    )
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    layer = nn.Linear(1024, 2560, bias=False, dtype=torch.bfloat16, device="cpu")
    with set_current_vllm_config(config):
        maybe_use_skinny_gemm(layer)
    assert not getattr(layer, "use_skinny_gemm", False)


@pytest.mark.parametrize(
    "mode,sizes,width,enabled",
    [
        ("NONE", [], 1, False),
        ("PIECEWISE", [1, 4, 32], 1, False),
        ("FULL_DECODE_ONLY", [1, 2, 4], 1, False),
        ("FULL_DECODE_ONLY", [1, 4, 32], 1, True),
        ("FULL_AND_PIECEWISE", [1, 32], 2, False),
        ("FULL", [1, 32, 64], 2, True),
    ],
)
def test_sm86_decode_coverage(monkeypatch, mode, sizes, width, enabled):
    import vllm.config as config
    from vllm.model_executor.layers import utils

    cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=32),
        uniform_decode_query_len=width,
        compilation_config=SimpleNamespace(
            cudagraph_mode=config.CUDAGraphMode[mode],
            cudagraph_capture_sizes=sizes,
        ),
    )
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: cfg)
    monkeypatch.setattr(
        skinny_plans.current_platform, "get_device_capability", lambda: (8, 6)
    )
    monkeypatch.setattr(
        skinny_plans.shape_dynamic_skinny_gemm, "is_available", lambda: True
    )
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    layer = nn.Linear(1024, 2560, bias=False, dtype=torch.bfloat16, device="cpu")
    maybe_use_skinny_gemm(layer)
    assert getattr(layer, "use_skinny_gemm", False) == enabled
    if not enabled and torch.cuda.is_available():
        layer.cuda()

        def run(x):
            return utils.cuda_unquantized_gemm(layer, x, layer.weight)

        x = torch.randn(8, 1024, device="cuda", dtype=torch.bfloat16)
        trace = torch._dynamo.explain(run)(x)
        assert trace.graph_count == 1 and trace.graph_break_count == 0
        assert not any(
            "cuda_skinny_unquantized_gemm" in str(node.target)
            for node in trace.graphs[0].graph.nodes
        )


def test_sm86_unplanned_rows_skip_capture_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unplanned rows short-circuit before touching CUDA stream capture state."""
    monkeypatch.setattr(
        skinny_plans.current_platform, "get_device_capability", lambda: (8, 6)
    )
    monkeypatch.setattr(
        skinny_plans.shape_dynamic_skinny_gemm, "is_available", lambda: True
    )
    capture_calls = 0

    def fake_capturing() -> bool:
        nonlocal capture_calls
        capture_calls += 1
        return False

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", fake_capturing)
    assert skinny_plans.get_skinny_gemm_config(2560, 1024, 64) is None
    assert skinny_plans.get_skinny_gemm_config(2560, 1024, 16) is None
    assert skinny_plans.get_skinny_gemm_config(1024, 3072, 8) is None
    assert capture_calls == 0

    # Planned row checks stream capture and falls back when not capturing.
    assert skinny_plans.get_skinny_gemm_config(2560, 1024, 4) is None
    assert capture_calls == 1

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert (
        skinny_plans.get_skinny_gemm_config(2560, 1024, 4)
        is skinny_plans.SM86_SKINNY_GEMM_PLANS[(2560, 1024)][4]
    )

    # Non-SM86 capabilities do not query stream capture and preserve existing lookup.
    monkeypatch.setattr(
        skinny_plans.current_platform, "get_device_capability", lambda: (12, 1)
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", fake_capturing)
    capture_calls = 0
    assert (
        skinny_plans.get_skinny_gemm_config(4096, 1024, 1)
        is skinny_plans.SM121_SKINNY_GEMM_PLANS[(4096, 1024)][1]
    )
    assert skinny_plans.get_skinny_gemm_config(4096, 1024, 32) is None
    assert capture_calls == 0


def test_layers_utils_no_circular_import() -> None:
    """Importing layers.utils and kernels.linear in either order must succeed."""
    import subprocess
    import sys

    for stmt in (
        "import vllm.model_executor.layers.utils",
        (
            "import vllm.model_executor.kernels.linear; "
            "import vllm.model_executor.layers.utils"
        ),
    ):
        subprocess.run([sys.executable, "-c", stmt], check=True)


def test_sm86_outer_dispatch_and_compile_fullgraph() -> None:
    """Outer cuda_unquantized_gemm traces cleanly with fullgraph=True and dynamic M."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    from vllm.model_executor.layers import utils as layer_utils

    layer = nn.Linear(1024, 2560, bias=False, dtype=torch.bfloat16, device="cuda")
    layer.use_skinny_gemm = True
    x_small = torch.randn(4, 1024, dtype=torch.bfloat16, device="cuda")
    x_large = torch.randn(16, 1024, dtype=torch.bfloat16, device="cuda")

    # Eager outer dispatch path matches F.linear on both planned and unplanned M.
    for x in (x_small, x_large):
        expected = torch.nn.functional.linear(x, layer.weight)
        out = layer_utils.cuda_unquantized_gemm(layer, x, layer.weight)
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)

    # Compiled fullgraph traces with zero graph breaks across dynamic M.
    def run(inp: torch.Tensor) -> torch.Tensor:
        return layer_utils.cuda_unquantized_gemm(layer, inp, layer.weight)

    explained = torch._dynamo.explain(run)(x_small)
    assert explained.graph_break_count == 0
    assert any(
        "cuda_skinny_unquantized_gemm" in str(n.target)
        for g in explained.graphs
        for n in g.graph.nodes
    )

    compiled = torch.compile(run, fullgraph=True, dynamic=True)
    for x in (x_small, x_large):
        expected = torch.nn.functional.linear(x, layer.weight)
        out_c = compiled(x)
        torch.testing.assert_close(out_c, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "n,k",
    [(2560, 1024), (6144, 1024), (1024, 2048), (1024, 3072)],
)
@pytest.mark.parametrize("m", [1, 2, 4, 6, 8, 9, 12, 16])
def test_sm86_skinny_gemm_dispatch(n: int, k: int, m: int) -> None:
    """SM86 uses CuTe only during capture for planned rows via outer dispatch."""
    _require_capability_and_cute((8, 6))
    from vllm.model_executor.layers.utils import cuda_unquantized_gemm

    plan = skinny_plans.SM86_SKINNY_GEMM_PLANS[n, k]
    in_plan = m in plan
    gen = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda", generator=gen)
    layer = nn.Linear(k, n, bias=False, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        layer.weight.copy_(
            torch.randn(n, k, dtype=torch.bfloat16, device="cuda", generator=gen)
        )
    layer.use_skinny_gemm = True
    expected = torch.nn.functional.linear(x, layer.weight)
    assert skinny_plans.get_skinny_gemm_config(n, k, m) is None
    torch.testing.assert_close(
        cuda_unquantized_gemm(layer, x, layer.weight), expected, atol=0, rtol=0
    )
    if in_plan:
        reference = skinny_plans.shape_dynamic_skinny_gemm(x, layer.weight, plan[m])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        expected_cfg = plan[m] if in_plan else None
        assert skinny_plans.get_skinny_gemm_config(n, k, m) is expected_cfg
        actual = cuda_unquantized_gemm(layer, x, layer.weight)
    graph.replay()
    torch.testing.assert_close(
        cuda_unquantized_gemm(layer, x, layer.weight), expected, atol=0, rtol=0
    )
    if not in_plan:
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    else:
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
        error = torch.linalg.vector_norm(actual.float() - expected.float(), dim=1)
        norm = torch.linalg.vector_norm(expected.float(), dim=1)
        assert torch.all(error < 0.01 * norm)


@pytest.mark.parametrize(
    "dtype,bias,k,ndim,batch_invariant,expected",
    [
        pytest.param(torch.bfloat16, False, 1024, 2, False, True, id="planned"),
        pytest.param(torch.float16, False, 1024, 2, False, False, id="fp16"),
        pytest.param(torch.float32, False, 1024, 2, False, False, id="fp32"),
        pytest.param(torch.bfloat16, True, 1024, 2, False, False, id="bias"),
        pytest.param(torch.bfloat16, False, 128, 2, False, False, id="unlisted"),
        pytest.param(torch.bfloat16, False, 1024, 2, True, False, id="batch-invariant"),
        pytest.param(torch.bfloat16, False, 1024, 3, False, False, id="conv1d"),
        pytest.param(torch.bfloat16, False, 1024, 4, False, False, id="conv2d"),
    ],
)
def test_maybe_use_skinny_gemm(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    bias: bool,
    k: int,
    ndim: int,
    batch_invariant: bool,
    expected: bool,
) -> None:
    """Only eligible layers are marked; CPU tensors suffice for selection."""
    assert (4096, 1024) in skinny_plans.SM121_SKINNY_GEMM_PLANS
    assert (4096, 128) not in skinny_plans.SM121_SKINNY_GEMM_PLANS
    # Isolate hardware/dependency detection, keeping the real plan lookup.
    monkeypatch.setattr(
        skinny_plans.current_platform, "get_device_capability", lambda: (12, 1)
    )
    monkeypatch.setattr(
        skinny_plans.shape_dynamic_skinny_gemm, "is_available", lambda: True
    )
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", str(int(batch_invariant)))
    layer: nn.Module
    if ndim == 2:
        layer = nn.Linear(k, 4096, bias=bias, dtype=dtype, device="cpu")
    elif ndim == 3:
        layer = nn.Conv1d(k, 4096, 1, bias=bias, dtype=dtype, device="cpu")
    else:
        layer = nn.Conv2d(k, 4096, 1, bias=bias, dtype=dtype, device="cpu")

    maybe_use_skinny_gemm(layer)

    assert getattr(layer, "use_skinny_gemm", False) is expected


def test_glm52_q_b_nonpacked_single_row_falls_back() -> None:
    _require_sm103_and_cute()
    spec = glm52_gemm.GLM52_Q_B_PROJECTION
    storage = torch.randn(
        1,
        glm52_gemm.GLM52_QKV_A_PROJECTION.n,
        dtype=torch.bfloat16,
        device="cuda",
    )
    x = storage[:, : spec.k]
    weight = torch.randn(spec.n, spec.k, dtype=torch.bfloat16, device="cuda")

    assert x.stride() == (glm52_gemm.GLM52_QKV_A_PROJECTION.n, 1)
    assert not glm52_gemm._runtime_ok(x, weight)
    output = glm52_gemm.run_glm52_plan(spec.build_plan(), x, weight)

    assert output is None


@pytest.mark.parametrize("capability,n,k,num_tokens", GLM_CUTE_CASES)
def test_glm_cute_selected_shapes_cuda_graph_capture(
    capability: tuple[int, int], n: int, k: int, num_tokens: int
) -> None:
    _require_capability_and_cute(capability)
    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    plan = _glm52_device_plan(weight, num_tokens, "cute")
    glm52_gemm.run_glm52_plan(plan, x, weight)
    torch.accelerator.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = glm52_gemm.run_glm52_plan(plan, x, weight)
    graph.replay()
    torch.accelerator.synchronize()

    assert output is not None
    reference = x.float() @ weight.float().t()
    torch.testing.assert_close(output.float(), reference, rtol=2e-2, atol=2e-1)


def _require_capability_and_warp_splitk(capability: tuple[int, int]) -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != capability
    ):
        pytest.skip(f"warp split-K selection requires SM{capability[0]}{capability[1]}")
    if glm52_gemm._warp_splitk_module() is None:
        pytest.skip("FlashInfer warp split-K BF16 GEMM is not available")


def _check_glm52_planned_call(
    capability: tuple[int, int],
    n: int,
    k: int,
    num_tokens: int,
    backend: str,
    cuda_graph: bool,
) -> None:
    torch.manual_seed(42)
    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    if torch.cuda.get_device_capability() == capability:
        plan = _glm52_device_plan(weight, num_tokens, backend)
    else:
        # Same architecture family: run that table's row directly.
        plan = dict(GLM_GPU_TABLES)[capability][(n, k)].build_plan()
        assert plan[num_tokens][0] == backend

    output = glm52_gemm.run_glm52_plan(plan, x, weight)
    if cuda_graph:
        torch.accelerator.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = glm52_gemm.run_glm52_plan(plan, x, weight)
        # New input values, so the check needs the replayed kernel to read them.
        x.normal_()
        graph.replay()
    torch.accelerator.synchronize()

    assert output is not None
    assert output.dtype == x.dtype
    reference = x.float() @ weight.float().t()
    torch.testing.assert_close(output.float(), reference, rtol=2e-2, atol=2e-1)


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("capability,n,k,num_tokens", GLM_WARP_SPLITK_CASES)
def test_glm_warp_splitk_selected_shapes(
    capability: tuple[int, int], n: int, k: int, num_tokens: int, cuda_graph: bool
) -> None:
    _require_capability_and_warp_splitk(capability)
    _check_glm52_planned_call(
        capability, n, k, num_tokens, "fi_warp_splitk", cuda_graph
    )


def test_glm_warp_splitk_warmup_matches_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warmup compiles the FlashInfer cache entries the planned calls look up, so
    no planned call compiles at its first use (e.g. during CUDA graph capture)."""
    _require_capability_and_warp_splitk((10, 7))
    module = glm52_gemm._warp_splitk_module()
    assert module is not None
    compile_kernel = module._compile
    compile_args: list[tuple[Any, ...]] = []

    def record_compile(*args: Any) -> Any:
        compile_args.append(args)
        return compile_kernel(*args)

    monkeypatch.setattr(module, "_compile", record_compile)
    specs = [
        spec
        for spec in glm52_gemm.GLM52_PROJECTIONS_SM107.values()
        if spec.warp_splitk_configs
    ]
    kernel = glm52_gemm._WarpSplitKGemm()
    kernel.compile_many(
        kernel.get_warmup_keys(
            plans=[
                (spec.n, spec.k, config)
                for spec in specs
                for _, config in spec.warp_splitk_configs
            ]
        )
    )
    warmed = set(compile_args)
    compile_args.clear()

    for spec in specs:
        plan = spec.build_plan()
        weight = torch.zeros(spec.n, spec.k, dtype=torch.bfloat16, device="cuda")
        for num_tokens, _ in spec.warp_splitk_configs:
            x = torch.zeros(num_tokens, spec.k, dtype=torch.bfloat16, device="cuda")
            assert glm52_gemm.run_glm52_plan(plan, x, weight) is not None
    torch.accelerator.synchronize()

    assert compile_args and set(compile_args) <= warmed


@pytest.mark.parametrize("capability,n,k,num_tokens", CUTE_CASES)
def test_cute_selected_shapes(
    capability: tuple[int, int], n: int, k: int, num_tokens: int
) -> None:
    _require_capability_and_cute(capability)
    torch.manual_seed(42)
    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")

    output = k3_gemm.try_low_latency_gemm(x, weight)

    assert output is not None
    reference = torch.nn.functional.linear(x, weight)
    cosine = torch.nn.functional.cosine_similarity(
        output.float().flatten(), reference.float().flatten(), dim=0
    ).item()
    assert cosine > 0.999


@pytest.mark.parametrize("num_tokens", [1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14])
def test_kda_projection_overlap_cuda_graph(num_tokens: int) -> None:
    """The TP8 split must preserve projection results across both streams."""
    _require_sm103_and_cute()
    _require_sm103_and_dsv3()
    torch.manual_seed(43)
    hidden_states = torch.randn(num_tokens, 7168, dtype=torch.bfloat16, device="cuda")
    packed_weight = torch.randn(6288, 7168, dtype=torch.bfloat16, device="cuda")
    f_b_weight = torch.randn(1536, 128, dtype=torch.bfloat16, device="cuda")
    aux_stream = torch.cuda.Stream()
    events = (torch.cuda.Event(), torch.cuda.Event())

    k3_gemm.run_kda_projection_overlap(
        hidden_states,
        packed_weight,
        f_b_weight,
        aux_stream,
        events,
    )
    torch.accelerator.synchronize()

    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        projected_qkvg, g1, beta = k3_gemm.run_kda_projection_overlap(
            hidden_states,
            packed_weight,
            f_b_weight,
            aux_stream,
            events,
        )
    torch.cuda.current_stream().wait_stream(capture_stream)
    graph.replay()
    torch.accelerator.synchronize()

    assert beta.stride() == ((140 if num_tokens == 1 else 144), 1)

    expected_qkvg = torch.nn.functional.linear(
        hidden_states.float(), packed_weight[:6144].float()
    )
    expected_fab = torch.nn.functional.linear(
        hidden_states.float(), packed_weight[6144:6284].float()
    )
    expected_g1 = torch.nn.functional.linear(
        expected_fab[:, :128].to(torch.bfloat16).float(),
        f_b_weight.float(),
    )
    for actual, expected in (
        (projected_qkvg, expected_qkvg),
        (g1, expected_g1),
        (beta, expected_fab[:, 128:]),
    ):
        cosine = torch.nn.functional.cosine_similarity(
            actual.float().flatten(), expected.flatten(), dim=0
        ).item()
        assert cosine > 0.999


def _dsv3_probe_tokens(tokens: frozenset[int]) -> set[int]:
    """Extremes, plus both sides of the kernel's num_tokens<=8 tile_n branch."""
    if not tokens:
        return set()
    return {min(tokens), max(tokens)} | ({8, 9} & set(tokens))


# Derived from the table rather than hand-listed, so a shape routed to dsv3
# cannot be added without being exercised here.
DSV3_CASES = sorted(
    (capability, num_tokens, spec.n, spec.k)
    for capability, table in K3_GPU_TABLES
    for spec in table.values()
    for num_tokens in _dsv3_probe_tokens(spec.dsv3_tokens)
)

GLM_DSV3_CASES = sorted(
    (capability, num_tokens, spec.n, spec.k)
    for capability, table in GLM_GPU_TABLES
    for spec in table.values()
    for num_tokens in _dsv3_probe_tokens(spec.dsv3_tokens)
)


@pytest.mark.parametrize("capability,num_tokens,n,k", DSV3_CASES)
def test_dsv3_selected_shapes(
    capability: tuple[int, int], num_tokens: int, n: int, k: int
) -> None:
    _require_capability_and_dsv3(capability)
    torch.manual_seed(42)
    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")

    output = k3_gemm.try_low_latency_gemm(x, weight)

    assert output is not None
    reference = torch.nn.functional.linear(x, weight)
    cosine = torch.nn.functional.cosine_similarity(
        output.float().flatten(), reference.float().flatten(), dim=0
    ).item()
    assert cosine > 0.999


@pytest.mark.parametrize("capability,num_tokens,n,k", GLM_DSV3_CASES)
def test_glm_dsv3_selected_shapes(
    capability: tuple[int, int], num_tokens: int, n: int, k: int
) -> None:
    _require_capability_and_dsv3(capability)
    torch.manual_seed(42)
    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    plan = _glm52_device_plan(weight, num_tokens, "dsv3_fused_a")

    output = glm52_gemm.run_glm52_plan(plan, x, weight)

    assert output is not None
    reference = torch.nn.functional.linear(x, weight)
    cosine = torch.nn.functional.cosine_similarity(
        output.float().flatten(), reference.float().flatten(), dim=0
    ).item()
    assert cosine > 0.999


@pytest.mark.parametrize("num_tokens", [1, 4])
def test_kda_f_b_nonpacked_dsv3_dispatches(num_tokens: int) -> None:
    _require_sm103_and_dsv3()
    n, k = 1536, 128
    storage = torch.randn(num_tokens, 6288, dtype=torch.bfloat16, device="cuda")
    x = storage[:, 6144 : 6144 + k]
    weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    spec = k3_gemm.KIMI_K3_PROJECTIONS[(n, k)]
    method = k3_gemm.KimiK3LowLatencyLinearMethod(
        k3_gemm._build_plan(spec), k3_gemm._build_residual_plan(spec)
    )

    assert x.stride() == (6288, 1)
    assert k3_gemm._runtime_ok(x, weight)
    output = method.apply(SimpleNamespace(weight=weight), x)

    reference = torch.nn.functional.linear(x, weight)
    torch.testing.assert_close(output, reference)


@pytest.mark.parametrize("capability,table", K3_GPU_TABLES)
def test_selected_kernels_cuda_graph_capture(
    capability: tuple[int, int], table: K3ProjectionTable
) -> None:
    _require_capability_and_cute(capability)
    _require_capability_and_dsv3(capability)
    cute_spec = table[(6288, 7168)]
    dsv3_spec = table[(1536, 128)]
    cute_x = torch.randn(1, cute_spec.k, dtype=torch.bfloat16, device="cuda")
    cute_weight = torch.randn(
        cute_spec.n, cute_spec.k, dtype=torch.bfloat16, device="cuda"
    )
    dsv3_x = torch.randn(1, dsv3_spec.k, dtype=torch.bfloat16, device="cuda")
    dsv3_weight = torch.randn(
        dsv3_spec.n, dsv3_spec.k, dtype=torch.bfloat16, device="cuda"
    )
    k3_gemm.try_low_latency_gemm(cute_x, cute_weight)
    k3_gemm.try_low_latency_gemm(dsv3_x, dsv3_weight)
    torch.accelerator.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cute_output = k3_gemm.try_low_latency_gemm(cute_x, cute_weight)
        dsv3_output = k3_gemm.try_low_latency_gemm(dsv3_x, dsv3_weight)
    graph.replay()
    torch.accelerator.synchronize()

    assert cute_output is not None
    assert dsv3_output is not None
    for output, activation, weight in (
        (cute_output, cute_x, cute_weight),
        (dsv3_output, dsv3_x, dsv3_weight),
    ):
        reference = torch.nn.functional.linear(activation, weight)
        cosine = torch.nn.functional.cosine_similarity(
            output.float().flatten(), reference.float().flatten(), dim=0
        ).item()
        assert cosine > 0.999


@pytest.mark.parametrize("num_tokens", [1, 8, 9, 16])
def test_dsv3_cuda_graph_capture_tile_branches(num_tokens: int) -> None:
    """Capture DSV3 across the num_tokens<=8 vs >8 tile_n branch."""
    _require_sm103_and_dsv3()
    spec = k3_gemm.KIMI_K3_PROJECTIONS[(1536, 128)]
    x = torch.randn(num_tokens, spec.k, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(spec.n, spec.k, dtype=torch.bfloat16, device="cuda")
    k3_gemm.try_low_latency_gemm(x, weight)
    torch.accelerator.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = k3_gemm.try_low_latency_gemm(x, weight)
    graph.replay()
    torch.accelerator.synchronize()

    assert output is not None
    reference = torch.nn.functional.linear(x, weight)
    cosine = torch.nn.functional.cosine_similarity(
        output.float().flatten(), reference.float().flatten(), dim=0
    ).item()
    assert cosine > 0.999


@pytest.mark.parametrize("n,k,num_tokens", RESIDUAL_CUTE_CASES)
def test_cute_residual_epilogue(n: int, k: int, num_tokens: int) -> None:
    _require_sm103_and_cute()
    torch.manual_seed(42 + num_tokens)
    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    residual = torch.randn(num_tokens, n, dtype=torch.bfloat16, device="cuda")
    spec = k3_gemm.KIMI_K3_PROJECTIONS[(n, k)]
    config = spec.residual_config(num_tokens)
    assert config is not None

    output = k3_gemm.shape_dynamic_skinny_gemm(x, weight, config, residual)

    reference = x.float() @ weight.float().t() + residual.float()
    cosine = torch.nn.functional.cosine_similarity(
        output.float().flatten(), reference.flatten(), dim=0
    ).item()
    assert cosine > 0.999


@pytest.mark.parametrize("num_tokens", range(1, 17))
def test_cute_residual_epilogue_all_supported_token_counts(num_tokens: int) -> None:
    _require_sm103_and_cute()
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
        ShapeDynamicSkinnyGemm,
    )

    n, k = 64, 512
    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    residual = torch.randn(num_tokens, n, dtype=torch.bfloat16, device="cuda")
    config = ShapeDynamicSkinnyGemm._config(num_tokens, n, k)

    output = k3_gemm.shape_dynamic_skinny_gemm(x, weight, config, residual)

    reference = x.float() @ weight.float().t() + residual.float()
    torch.testing.assert_close(output.float(), reference, rtol=2e-2, atol=2e-1)


@pytest.mark.parametrize("num_tokens", range(1, 5))
def test_cute_residual_epilogue_cuda_graph_capture(num_tokens: int) -> None:
    _require_sm103_and_cute()
    spec = k3_gemm.KIMI_K3_PROJECTIONS[(7168, 3584)]
    config = spec.residual_config(num_tokens)
    assert config is not None
    x = torch.randn(num_tokens, spec.k, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(spec.n, spec.k, dtype=torch.bfloat16, device="cuda")
    residual = torch.randn(num_tokens, spec.n, dtype=torch.bfloat16, device="cuda")
    k3_gemm.shape_dynamic_skinny_gemm(x, weight, config, residual)
    torch.accelerator.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = k3_gemm.shape_dynamic_skinny_gemm(x, weight, config, residual)
    graph.replay()
    torch.accelerator.synchronize()

    reference = x.float() @ weight.float().t() + residual.float()
    cosine = torch.nn.functional.cosine_similarity(
        output.float().flatten(), reference.flatten(), dim=0
    ).item()
    assert cosine > 0.999


class _SkinnyGemmSpy:
    """Wraps the skinny-GEMM singleton to record whether CuTe was invoked."""

    def __init__(self, real: Any) -> None:
        self._real = real
        self.calls: list[int] = []

    def __call__(self, a, b, config=None, residual=None):
        self.calls.append(a.shape[0])
        return self._real(a, b, config, residual)

    def is_available(self) -> bool:
        return self._real.is_available()


@pytest.mark.parametrize("num_tokens", [1, 2, 3, 4])
def test_latent_moe_production_layout_residual(
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
) -> None:
    """The real Latent-MoE residual is a non-packed slice of a cat buffer.

    The strict packed-row-major guard rejects such a slice at every token count
    (a size-1 leading dim reads as contiguous but its stride is not packed), so
    the CuTe residual epilogue never fires for this production layout and the
    method falls back to addmm. Output is correct regardless of the path.
    """
    _require_sm103_and_cute()
    latent_dim, shared_dim = 3584, 7168  # routed_expert_up_proj K, N
    torch.manual_seed(7 + num_tokens)
    buf = torch.randn(
        num_tokens, latent_dim + shared_dim, dtype=torch.bfloat16, device="cuda"
    )
    latent = buf[:, :latent_dim]  # non-contiguous view (row stride = full width)
    residual = buf[:, latent_dim:]  # non-contiguous view
    weight = torch.randn(shared_dim, latent_dim, dtype=torch.bfloat16, device="cuda")

    spec = k3_gemm.KIMI_K3_PROJECTIONS[(shared_dim, latent_dim)]
    method = k3_gemm.KimiK3LowLatencyLinearMethod(
        k3_gemm._build_plan(spec), k3_gemm._build_residual_plan(spec)
    )
    spy = _SkinnyGemmSpy(k3_gemm.shape_dynamic_skinny_gemm)
    monkeypatch.setattr(k3_gemm, "shape_dynamic_skinny_gemm", spy)

    layer = SimpleNamespace(weight=weight)
    output = method.apply_with_residual(layer, latent, residual)

    reference = latent.float() @ weight.float().t() + residual.float()
    cosine = torch.nn.functional.cosine_similarity(
        output.float().flatten(), reference.flatten(), dim=0
    ).item()
    assert cosine > 0.999  # correct regardless of the path taken
    assert not spy.calls, (
        "non-packed buf-slice residual must fall back to addmm at every M"
    )


def test_residual_dispatch_falls_back_to_addmm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback = torch.randn(2, 3)
    residual = torch.randn(2, 3)
    x = torch.randn(2, 4)
    weight = torch.randn(3, 4)
    monkeypatch.setattr(torch, "addmm", lambda *args: fallback)
    # CPU tensors fail the runtime check, forcing the addmm fallback.
    method = k3_gemm.KimiK3LowLatencyLinearMethod({}, {})

    output = method.apply_with_residual(SimpleNamespace(weight=weight), x, residual)

    assert output is fallback


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="The base UnquantizedLinearMethod is platform-dispatched: on ROCm it "
    "goes through the vllm::rocm_unquantized_gemm custom op, which has no CPU "
    "kernel, so the CPU-tensor fallback cannot be exercised there.",
)
def test_fallback_preserves_default_method() -> None:
    x = torch.randn(2, 4)
    weight = torch.randn(3, 4)
    # CPU tensors fail the runtime check, forcing the base-method fallback.
    method = k3_gemm.KimiK3LowLatencyLinearMethod({}, {})

    output = method.apply(SimpleNamespace(weight=weight), x)

    torch.testing.assert_close(output, torch.nn.functional.linear(x, weight))
