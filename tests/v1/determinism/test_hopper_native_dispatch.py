# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest
import torch

import vllm.envs as envs
from vllm.compilation.compiler_interface import set_inductor_config
from vllm.config.compilation import PassConfig
from vllm.config.utils import Range
from vllm.config.vllm import enable_allreduce_rms_fusion
from vllm.model_executor.determinism import batch_invariant as bi_mod
from vllm.model_executor.determinism import batch_invariant_configs as bi_configs
from vllm.model_executor.layers import linear as linear_mod
from vllm.model_executor.layers.fused_moe import fused_moe
from vllm.model_executor.layers.fused_moe.config import _get_config_dtype_str

_IS_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def test_use_hopper_native_linear_conditions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bi_configs, "supports_hopper_native_dispatch", lambda: True)

    weight = torch.empty((128, 64), dtype=torch.bfloat16)
    x = torch.empty((4, 64), dtype=torch.bfloat16)
    assert bi_configs.use_hopper_native_linear(x, weight, None)

    # Non-contiguous activations stay eligible so F.linear(x.contiguous(), w) keeps
    # the layer on one kernel family instead of switching between cuBLAS and Triton.
    non_contig_x = torch.empty((8, 64), dtype=torch.bfloat16)[::2]
    assert not non_contig_x.is_contiguous()
    assert bi_configs.use_hopper_native_linear(non_contig_x, weight, None)

    # Narrow projections (e.g., router N=8, N=120) keep batch-invariant Triton matmul.
    for narrow_n in (8, 64, 120):
        narrow_weight = torch.empty((narrow_n, 64), dtype=torch.bfloat16)
        assert not bi_configs.use_hopper_native_linear(x, narrow_weight, None)

    # Bias, non-BF16, unaligned N/K, non-contiguous weight, or non-SM90 are excluded.
    bias = torch.zeros(128, dtype=torch.bfloat16)
    assert not bi_configs.use_hopper_native_linear(x, weight, bias)
    assert not bi_configs.use_hopper_native_linear(
        x.to(torch.float16), weight.to(torch.float16), None
    )
    assert not bi_configs.use_hopper_native_linear(
        x, torch.empty((132, 64), dtype=torch.bfloat16), None
    )
    assert not bi_configs.use_hopper_native_linear(
        torch.empty((4, 68), dtype=torch.bfloat16),
        torch.empty((128, 68), dtype=torch.bfloat16),
        None,
    )
    non_contig_w = torch.empty((64, 128), dtype=torch.bfloat16).t()
    assert not bi_configs.use_hopper_native_linear(x, non_contig_w, None)

    monkeypatch.setattr(bi_configs, "supports_hopper_native_dispatch", lambda: False)
    assert not bi_configs.use_hopper_native_linear(x, weight, None)


def test_hopper_inductor_and_pass_config_disable_allreduce_rms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setattr(bi_configs, "supports_hopper_native_dispatch", lambda: True)

    inductor_cfg: dict[str, object] = {}
    set_inductor_config(inductor_cfg, Range(start=1, end=1))
    assert inductor_cfg == bi_configs.HOPPER_DETERMINISTIC_INDUCTOR_CONFIG
    assert inductor_cfg["deterministic"] is True
    assert inductor_cfg["max_autotune"] is False
    assert inductor_cfg["coordinate_descent_tuning"] is False
    assert inductor_cfg["triton.autotune_pointwise"] is False

    # fuse_allreduce_rms is forced off when VLLM_BATCH_INVARIANT=1 on SM90.
    pass_cfg = PassConfig(fuse_allreduce_rms=True)
    assert pass_cfg.fuse_allreduce_rms is False
    assert not enable_allreduce_rms_fusion(None)  # type: ignore[arg-type]

    # Non-SM90 platforms retain explicit PassConfig(fuse_allreduce_rms=True).
    monkeypatch.setattr(bi_configs, "supports_hopper_native_dispatch", lambda: False)
    non_sm90_pass_cfg = PassConfig(fuse_allreduce_rms=True)
    assert non_sm90_pass_cfg.fuse_allreduce_rms is True

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    normal_pass_cfg = PassConfig(fuse_allreduce_rms=True)
    assert normal_pass_cfg.fuse_allreduce_rms is True


def test_hopper_moe_allowlist_requires_bf16_unquantized_exact_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fused_moe.get_moe_configs.cache_clear()
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setattr(envs, "VLLM_TUNED_CONFIG_FOLDER", "/tmp/unused-user-folder")
    monkeypatch.setattr(bi_configs, "supports_hopper_native_dispatch", lambda: True)
    monkeypatch.setattr(
        fused_moe,
        "get_config_file_name",
        lambda E, N, dtype=None, block_shape=None: (
            f"E={E},N={N},device_name=NVIDIA_H200.json"
        ),
    )

    # Confirm upstream _get_config_dtype_str maps FP16 and OCP MX to None.
    assert _get_config_dtype_str(torch.float16) is None
    assert (
        _get_config_dtype_str(torch.bfloat16, ocp_mx_scheme="w_mxfp4_a_mxfp4") is None
    )

    # Exact validated H200 unquantized BF16 (E=128, N=768, K=2048) loads cleanly.
    cfg = fused_moe.get_moe_configs(
        128,
        768,
        None,
        activation_dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        hidden_dim=2048,
        is_quantized=False,
    )
    assert cfg is not None
    assert all(tile.get("SPLIT_K", 1) == 1 for tile in cfg.values())

    # Fail closed on missing metadata (legacy direct caller signature).
    assert fused_moe.get_moe_configs(128, 768, None) is None

    # Fail closed on FP16 even though config dtype key is None.
    assert (
        fused_moe.get_moe_configs(
            128,
            768,
            None,
            activation_dtype=torch.float16,
            weight_dtype=torch.float16,
            hidden_dim=2048,
            is_quantized=False,
        )
        is None
    )

    # Fail closed on OCP MX / quantized paths even with BF16 tensor dtype.
    assert (
        fused_moe.get_moe_configs(
            128,
            768,
            None,
            activation_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            hidden_dim=2048,
            is_quantized=True,
        )
        is None
    )

    # Fail closed on mismatched K (hidden_dim) or unaudited (E, N).
    assert (
        fused_moe.get_moe_configs(
            128,
            768,
            None,
            activation_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            hidden_dim=1024,
            is_quantized=False,
        )
        is None
    )
    assert (
        fused_moe.get_moe_configs(
            64,
            640,
            None,
            activation_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            hidden_dim=2048,
            is_quantized=False,
        )
        is None
    )

    # Non-H200 tables are rejected.
    monkeypatch.setattr(
        fused_moe,
        "get_config_file_name",
        lambda E, N, dtype=None, block_shape=None: (
            f"E={E},N={N},device_name=NVIDIA_H100.json"
        ),
    )
    fused_moe.get_moe_configs.cache_clear()
    assert (
        fused_moe.get_moe_configs(
            128,
            768,
            None,
            activation_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            hidden_dim=2048,
            is_quantized=False,
        )
        is None
    )

    # Any tile with SPLIT_K != 1 must be rejected.
    monkeypatch.setattr(
        fused_moe,
        "get_config_file_name",
        lambda E, N, dtype=None, block_shape=None: (
            f"E={E},N={N},device_name=NVIDIA_H200.json"
        ),
    )
    monkeypatch.setattr(
        json,
        "load",
        lambda _f: {"1": {"BLOCK_SIZE_M": 16, "SPLIT_K": 2}},
    )
    fused_moe.get_moe_configs.cache_clear()
    assert (
        fused_moe.get_moe_configs(
            128,
            768,
            None,
            activation_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            hidden_dim=2048,
            is_quantized=False,
        )
        is None
    )
    fused_moe.get_moe_configs.cache_clear()


@pytest.fixture
def production_hopper_bi_blas(monkeypatch: pytest.MonkeyPatch):
    """Apply production Hopper BI BLAS settings and restore globals afterward."""
    orig_fp16_rp = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    orig_bf16_rp = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    orig_fp32_prec = torch.backends.cuda.matmul.fp32_precision
    orig_blas = torch.backends.cuda.preferred_blas_library()

    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(bi_configs, "_HOPPER_NATIVE_DISPATCH", None)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (False, False)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, False)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cuda.preferred_blas_library(backend="cublaslt")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = orig_fp16_rp
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = orig_bf16_rp
        torch.backends.cuda.matmul.fp32_precision = orig_fp32_prec
        torch.backends.cuda.preferred_blas_library(backend=orig_blas)


@pytest.mark.skipif(not _IS_SM90, reason="Requires Hopper SM90 CUDA GPU")
@pytest.mark.parametrize(
    ("n", "k"),
    [
        (120, 64),  # narrow negative control (Triton fallback)
        (128, 64),  # lower boundary N=128
        (136, 768),  # unaligned-to-16 boundary N=136
        (256, 768),
        (1024, 2048),
        (2048, 2048),
        (4096, 4096),
        (6144, 2048),
        (8192, 4096),
        (12288, 11008),
        (151936, 2048),
    ],
)
@pytest.mark.parametrize("strided", [False, True])
@torch.inference_mode()
def test_hopper_native_linear_raw_bit_parity_gpu(
    production_hopper_bi_blas: None, n: int, k: int, strided: bool
) -> None:
    """Verify raw uint16 batch invariance across M for admitted SM90 shapes."""
    device = torch.device("cuda")
    torch.manual_seed(0)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    m_list = (1, 2, 8, 16, 32, 128, 512, 2048) if n <= 12288 else (1, 2, 8, 16, 32, 128)
    max_m = max(m_list)
    full_x = torch.randn(
        (max_m * (2 if strided else 1), k), dtype=torch.bfloat16, device=device
    )
    x_all = full_x[::2] if strided else full_x
    assert x_all.is_contiguous() == (not strided)

    ref = bi_mod.linear_batch_invariant_dispatch(x_all[:1], weight, None)
    ref_bits = ref.contiguous().view(torch.uint16)
    for m in m_list:
        out = bi_mod.linear_batch_invariant_dispatch(x_all[:m], weight, None)
        assert torch.equal(out[:1].contiguous().view(torch.uint16), ref_bits), (
            f"SM90 linear uint16 mismatch for N={n}, K={k}, M={m}, strided={strided}"
        )


@pytest.mark.skipif(not _IS_SM90, reason="Requires Hopper SM90 CUDA GPU")
@torch.inference_mode()
def test_hopper_native_linear_compiled_parity_gpu(
    production_hopper_bi_blas: None,
) -> None:
    """Verify eager vs torch.compile(inductor) raw uint16 parity on SM90."""
    device = torch.device("cuda")
    torch.manual_seed(1)
    weight = torch.randn((256, 768), dtype=torch.bfloat16, device=device)
    x = torch.randn((32, 768), dtype=torch.bfloat16, device=device)

    @torch.compile(backend="inductor", fullgraph=True)
    def run_compiled(inp: torch.Tensor) -> torch.Tensor:
        return bi_mod.linear_batch_invariant_dispatch(inp, weight, None)

    eager_1 = bi_mod.linear_batch_invariant_dispatch(x[:1], weight, None)
    comp_32 = run_compiled(x)
    assert torch.equal(
        comp_32[:1].contiguous().view(torch.uint16),
        eager_1.contiguous().view(torch.uint16),
    )


def test_hopper_native_dispatch_is_dynamo_traceable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cache device capability before tracing so torch.compile stays fullgraph."""
    monkeypatch.setattr(bi_configs, "_HOPPER_NATIVE_DISPATCH", None)
    monkeypatch.setattr(bi_configs.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        bi_configs.current_platform,
        "is_device_capability",
        lambda cap: cap == (9, 0),
    )
    assert bi_configs.supports_hopper_native_dispatch() is True

    def _fail_in_dynamo(_cap: tuple[int, int]) -> bool:
        raise RuntimeError("must not query device capability during torch.compile")

    monkeypatch.setattr(
        bi_configs.current_platform, "is_device_capability", _fail_in_dynamo
    )
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setattr(linear_mod.current_platform, "is_cuda_alike", lambda: True)

    method = linear_mod.UnquantizedLinearMethod()
    layer = torch.nn.Linear(64, 128, bias=False, dtype=torch.bfloat16)

    @torch.compile(backend="eager", fullgraph=True)
    def run_compiled(x: torch.Tensor) -> torch.Tensor:
        return method.apply(layer, x)

    x = torch.ones((4, 64), dtype=torch.bfloat16)
    out = run_compiled(x)
    assert torch.equal(out, torch.nn.functional.linear(x, layer.weight))
    monkeypatch.setattr(bi_configs, "_HOPPER_NATIVE_DISPATCH", None)


@pytest.mark.skipif(not _IS_SM90, reason="Requires Hopper SM90 CUDA GPU")
@torch.inference_mode()
def test_hopper_moe_dynamic_tile_raw_bit_parity_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Qwen3-30B-A3B BF16 MoE dynamic-tile selection and raw uint16 parity."""
    monkeypatch.setattr(bi_configs, "_HOPPER_NATIVE_DISPATCH", None)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    fused_moe.get_moe_configs.cache_clear()

    device = torch.device("cuda")
    torch.manual_seed(2)
    E, N, K, top_k = 128, 768, 2048, 8
    w1 = torch.randn((E, 2 * N, K), dtype=torch.bfloat16, device=device) * 0.02
    w2 = torch.randn((E, K, N), dtype=torch.bfloat16, device=device) * 0.02

    dev_name = torch.cuda.get_device_name(device)
    is_h200 = "H200" in dev_name
    table = fused_moe.get_moe_configs(
        E,
        N,
        None,
        activation_dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        hidden_dim=K,
        is_quantized=False,
    )
    m_values = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
    selected_tiles = {
        tuple(
            sorted(
                fused_moe.try_get_optimal_moe_config(
                    w1.size(),
                    w2.size(),
                    top_k,
                    None,
                    m,
                    activation_dtype=torch.bfloat16,
                    weight_dtype=torch.bfloat16,
                    is_quantized=False,
                ).items()
            )
        )
        for m in m_values
    }
    if is_h200:
        assert table is not None, f"Expected H200 MoE table on {dev_name}"
        assert len(selected_tiles) >= 2, (
            f"Expected >=2 distinct M-dependent H200 tile configs, got {selected_tiles}"
        )
    else:
        assert table is None, (
            f"Non-H200 ({dev_name}) must fail closed to default BI config"
        )
        assert len(selected_tiles) == 1

    max_m = max(m_values)
    x_all = torch.randn((max_m, K), dtype=torch.bfloat16, device=device)
    topk_ids_all = torch.randint(0, E, (max_m, top_k), dtype=torch.int32, device=device)
    topk_w_all = torch.softmax(
        torch.randn((max_m, top_k), dtype=torch.float32, device=device), dim=-1
    )

    check_rows = (0, 1, 7, 31, 127, 511, max_m - 1)
    refs_bits = {
        r: fused_moe.fused_experts_impl(
            x_all[r : r + 1],
            w1,
            w2,
            topk_w_all[r : r + 1],
            topk_ids_all[r : r + 1],
        )
        .contiguous()
        .view(torch.uint16)
        for r in check_rows
    }
    for m in m_values[1:]:
        out = fused_moe.fused_experts_impl(
            x_all[:m], w1, w2, topk_w_all[:m], topk_ids_all[:m]
        )
        for r in check_rows:
            if r < m:
                assert torch.equal(
                    out[r : r + 1].contiguous().view(torch.uint16), refs_bits[r]
                ), f"SM90 MoE uint16 mismatch at M={m}, row={r}"
    fused_moe.get_moe_configs.cache_clear()
