# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools

import pytest
import torch
import torch.nn.functional as F

import vllm.utils.flashinfer as fi_utils
from vllm.model_executor.layers import utils as layer_utils
from vllm.platforms import current_platform
from vllm.utils.flashinfer import is_flashinfer_cutedsl_bf16_gemm_supported


@pytest.fixture(scope="module", autouse=True)
def require_flashinfer_bf16_cutedsl() -> None:
    if not torch.accelerator.is_available():
        pytest.skip("CUDA is required")
    if not is_flashinfer_cutedsl_bf16_gemm_supported():
        pytest.skip("FlashInfer BF16 cute-dsl backend is unavailable")


@pytest.mark.parametrize("n,k", [(1024, 1024), (2048, 3072)])
@pytest.mark.parametrize(
    "m,use_bias,pdl",
    [
        (1, False, False),
        (8, True, False),
        (16, False, True),
        (32, True, True),
        (64, True, True),
        (512, False, False),
    ],
)
def test_flashinfer_bf16_cutedsl_correctness(
    m: int,
    n: int,
    k: int,
    use_bias: bool,
    pdl: bool,
) -> None:
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.1
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.1
    bias = (
        torch.randn(n, device="cuda", dtype=torch.bfloat16) * 0.1 if use_bias else None
    )

    actual = layer_utils.cuda_flashinfer_bf16_gemm_impl(
        x, weight, bias, pdl, "flashinfer_cutedsl"
    )
    expected = F.linear(x, weight, bias)

    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-1)


@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 1024, 1024),
        (64, 2048, 3072),
        (512, 1024, 1000),
        # N not a multiple of 8 (MoE shared_expert_gate, in_proj_ba at TP8) goes
        # through FlashInfer auto.
        (64, 1, 2048),
        (64, 12, 2048),
        (4, 7, 2048),
        # K not a multiple of 8: FlashInfer keeps TGV and TinyGEMM out of auto
        # (flashinfer-ai/flashinfer#9610).
        (64, 12, 2052),
        (64, 128, 1001),
    ],
)
@pytest.mark.parametrize("tune", [False, True])
def test_flashinfer_bf16_auto_correctness(
    m: int, n: int, k: int, tune: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--linear-backend=flashinfer dispatches to mm_bf16(backend="auto") with
    an explicit pdl, with and without autotuning across FlashInfer's BF16 backends."""
    from flashinfer import autotune

    # No vLLM config here, so pretend a tuning file for the model is loaded and
    # has an entry for this GEMM (its M bucket is m).
    monkeypatch.setattr(
        layer_utils, "load_flashinfer_bf16_tuning_for_current_model", lambda: True
    )
    gemm = layer_utils.dispatch_unquantized_gemm("flashinfer")
    monkeypatch.setattr(fi_utils, "_bf16_tuning_points", frozenset({(m, n, k)}))
    monkeypatch.setattr(fi_utils, "_bf16_gemm_tuning_buckets", (m,))
    # A plain function here means the F.linear fallback.
    assert isinstance(gemm, functools.partial)
    assert gemm.keywords == {
        "vllm_backend": "flashinfer",
        "pdl": current_platform.is_arch_support_pdl(),
    }

    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.1
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.1

    with autotune(tune):
        actual = gemm(None, x, weight)
    expected = F.linear(x, weight)

    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-1)


@pytest.mark.parametrize("m", [1, 11, 64])
def test_flashinfer_bf16_gemm_without_a_tuned_entry_stays_on_torch(
    m: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A GEMM the loaded tuning file has no entry for (here its M bucket) is
    computed by torch, not by FlashInfer's default tactic."""
    monkeypatch.setattr(
        layer_utils, "load_flashinfer_bf16_tuning_for_current_model", lambda: True
    )
    gemm = layer_utils.dispatch_unquantized_gemm("flashinfer")
    assert isinstance(gemm, functools.partial)
    # Entries for another M bucket only, and capture sizes 11, 16 and 64.
    monkeypatch.setattr(fi_utils, "_bf16_tuning_points", frozenset({(16, 1024, 1024)}))
    monkeypatch.setattr(fi_utils, "_bf16_gemm_tuning_buckets", (11, 16, 64))

    torch.manual_seed(0)
    x = torch.randn(m, 1024, device="cuda", dtype=torch.bfloat16) * 0.1
    weight = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16) * 0.1

    torch.testing.assert_close(
        gemm(None, x, weight), F.linear(x, weight), rtol=0, atol=0
    )


@pytest.mark.parametrize("backend", ["flashinfer", "auto"])
def test_flashinfer_backend_bypasses_skinny_gemm_plans(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--linear-backend=flashinfer keeps ordinary BF16 GEMMs (linear layers, the
    LM head, Qwen4Exp and Kimi-K3 projections) on the unified dispatch instead of
    skinny GEMM plans; other backends keep the plans."""
    from unittest.mock import Mock

    from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers import linear, vocab_parallel_embedding
    from vllm.models.kimi_k3.nvidia import low_latency_gemm as kimi
    from vllm.models.qwen4_exp.nvidia import low_latency_gemm as qwen4_exp

    if not fi_utils.is_flashinfer_auto_bf16_gemm_supported():
        pytest.skip("FlashInfer BF16 auto backend is not supported here")
    monkeypatch.setattr(
        layer_utils, "load_flashinfer_bf16_tuning_for_current_model", lambda: True
    )
    unified = backend == "flashinfer"
    weight = torch.nn.Parameter(
        torch.empty(4096, 2560, device="cuda", dtype=torch.bfloat16),
        requires_grad=False,
    )
    with set_current_vllm_config(
        VllmConfig(kernel_config=KernelConfig(linear_backend=backend))
    ):
        method = linear.UnquantizedLinearMethod()
        head_method = vocab_parallel_embedding.UnquantizedEmbeddingMethod()
        assert method.uses_flashinfer_bf16_dispatch is unified
        assert (head_method._gemm_impl is not None) is unified

        # A layer on the default GEMM is marked for its skinny plan unless
        # the FlashInfer backend owns it.
        skinny = Mock()
        monkeypatch.setattr(linear, "maybe_use_skinny_gemm", skinny)
        method._gemm_impl = layer_utils.cuda_unquantized_gemm
        layer = torch.nn.Module()
        layer.weight = weight
        method.process_weights_after_loading(layer)
        assert skinny.called is not unified

        # Model-specific installers leave plain GEMMs on the unified dispatch.
        proj = linear.LinearBase.__new__(linear.LinearBase)
        torch.nn.Module.__init__(proj)
        proj.weight = weight
        proj.quant_method = linear.UnquantizedLinearMethod()
        model = torch.nn.Module()
        model.proj = proj
        skinny_gemm = qwen4_exp.shape_dynamic_skinny_gemm
        monkeypatch.setattr(skinny_gemm, "is_available", lambda: True)
        monkeypatch.setattr(skinny_gemm, "request_warmup_configs", Mock())
        monkeypatch.setattr(
            qwen4_exp,
            "QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY",
            {current_platform.get_device_capability(): {(4096, 2560): {1: None}}},
        )
        qwen4_exp.enable_qwen4_exp_low_latency_gemm(model, torch.bfloat16)
        assert (type(proj.quant_method) is linear.UnquantizedLinearMethod) is unified

        monkeypatch.setattr(kimi, "_unified_gemm", None)
        monkeypatch.setattr(kimi, "_low_latency_table", lambda: {})
        kimi.enable_kimi_k3_low_latency_gemm(model, torch.bfloat16)
        assert (kimi._unified_gemm is not None) is unified
        if unified:
            x = torch.randn(3, 2560, device="cuda", dtype=torch.bfloat16)
            w = torch.randn(64, 2560, device="cuda", dtype=torch.bfloat16)
            torch.testing.assert_close(
                kimi.low_latency_linear(x, w), F.linear(x, w), rtol=2e-2, atol=2e-1
            )
