# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP2: `Qwen3_5RMSNorm.forward_fused` vs the unfused chain it replaces,
(all-reduce +) Gemma norm, then scaled_fp8_quant / scaled_fp4_quant, for real
ModelOpt static FP8 and NVFP4 and compressed-tensors per-token FP8 consumers.

All cases run in one 2-rank spawn; spawning per case re-imports vLLM and
recreates the FlashInfer workspaces, which costs far more than the kernels.
"""

from types import SimpleNamespace

import pytest
import torch
from torch.multiprocessing import spawn

from tests.utils import ensure_current_vllm_config, init_test_distributed_environment
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port
from vllm.utils.torch_utils import set_random_seed

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")

WORLD_SIZE = 2
HIDDEN_SIZE = 5120
# Above the TP2 FlashInfer workspace budget (64 MiB of bf16 at H=5120):
# the all-reduce + norm-quant falls back to explicit all-reduce + Triton.
FALLBACK_TOKENS = 8192


@ensure_current_vllm_config()
def _worker(local_rank, world_size, port):
    from tests.models.qwen3_5.test_gemma_add_rms_norm_quant import (
        _fp4_codes,
        _fp8_codes,
        _swizzled_sf_rows,
    )
    from vllm import _custom_ops as ops
    from vllm.config import get_current_vllm_config
    from vllm.config.model import ModelConfig
    from vllm.config.quantization import resolve_quantization_config
    from vllm.distributed import cleanup_dist_env_and_memory
    from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
        fused_allreduce_gemma_rms_norm,
    )
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptFp8Config,
        ModelOptNvFp4Config,
    )
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
        kFp8StaticTensorSym,
        kNvfp4Dynamic,
    )
    from vllm.models.qwen3_5.nvidia.model import Qwen3_5RMSNorm

    device = torch.device(f"cuda:{local_rank}")
    torch.accelerator.set_device_index(device)
    init_test_distributed_environment(
        world_size, 1, local_rank, port, local_rank=local_rank
    )
    get_current_vllm_config().model_config = ModelConfig()
    dtype = torch.bfloat16

    def make_linear(key):
        """A loaded linear whose input quant the norm can fuse."""
        input_scale = None
        if key == kFp8DynamicTokenSym:
            # Online PTPC FP8: per-channel weights, per-token inputs.
            quant_config = OnlineQuantizationConfig(
                resolve_quantization_config("fp8_per_channel", None)
            )
        elif key == kNvfp4Dynamic:
            quant_config = ModelOptNvFp4Config(
                is_checkpoint_nvfp4_serialized=True,
                kv_cache_quant_algo=None,
                exclude_modules=[],
            )
            input_scale = 1 / 740.0
        else:
            quant_config = ModelOptFp8Config(
                quant_method="FP8",
                is_checkpoint_fp8_serialized=True,
                kv_cache_quant_method=None,
                exclude_modules=[],
            )
            input_scale = 0.11
        with torch.device(device):
            linear = ReplicatedLinear(
                HIDDEN_SIZE,
                256,
                bias=False,
                quant_config=quant_config,
                params_dtype=dtype,
            )
            for param in linear.parameters():
                if param.dtype == torch.uint8:
                    param.data.copy_(torch.randint(0, 256, param.shape))
                else:
                    param.data.copy_(torch.rand(param.shape) + 0.5)
            if input_scale is not None:
                linear.input_scale.data.fill_(input_scale)
            linear.quant_method.process_weights_after_loading(linear)
        return linear

    keys = (kFp8StaticTensorSym, kFp8DynamicTokenSym, kNvfp4Dynamic)
    linears = {key: make_linear(key) for key in keys}

    def run_one(key, allreduce, num_tokens):
        linear = None if key is None else linears[key]
        set_random_seed(42)
        norm = Qwen3_5RMSNorm(HIDDEN_SIZE, eps=1e-6, reduce_inputs=allreduce).cuda()
        with torch.no_grad():
            norm.weight.normal_(mean=0.0, std=0.1)
            norm.weight.data = norm.weight.data.to(dtype)

        # The residual is replicated; each rank holds its own partial sum.
        torch.manual_seed(42 + 7)
        residual = torch.randn(num_tokens, HIDDEN_SIZE, dtype=dtype, device=device)
        torch.manual_seed(42 + 1000 + local_rank)
        x = torch.randn(num_tokens, HIDDEN_SIZE, dtype=dtype, device=device)

        # Reference: the chain forward_fused replaces, then the quant op.
        if allreduce:
            ref_y, ref_res = fused_allreduce_gemma_rms_norm(
                x.clone(), residual.clone(), norm
            )
        else:
            ref_y, ref_res = norm(x.clone(), residual.clone())
        qa, y, res = norm.forward_fused(
            x.clone(), residual.clone(), linear, write_y=True
        )
        torch.accelerator.synchronize()

        torch.testing.assert_close(res, ref_res, atol=0, rtol=0)
        if linear is None:
            assert qa is None
            torch.testing.assert_close(y, ref_y, atol=0, rtol=0)
            return

        assert qa is not None and y is not None
        assert qa.quant_key == key
        # FlashInfer's AR+norm(+quant) matches its AR+norm bitwise; the Triton
        # norm-quant (no all-reduce, or above the workspace budget) reduces the
        # sum of squares in a different order than FlashInfer's norm, so
        # off-by-one codes appear where the normed values differ.
        exact = allreduce and num_tokens < FALLBACK_TOKENS
        if exact:
            torch.testing.assert_close(y, ref_y, atol=0, rtol=0)
        else:
            assert (y != ref_y).float().mean().item() <= 1e-4
            torch.testing.assert_close(y, ref_y, rtol=2**-7, atol=0)

        if key == kNvfp4Dynamic:
            ref_q, ref_sf = ops.scaled_fp4_quant(
                ref_y, linear.input_global_scale_inv, True, backend="flashinfer-cutedsl"
            )
            dist = (_fp4_codes(qa.data) - _fp4_codes(ref_q.view(torch.uint8))).abs()
            sf = _swizzled_sf_rows(qa.scale, num_tokens, HIDDEN_SIZE)
            ref_sf = _swizzled_sf_rows(ref_sf, num_tokens, HIDDEN_SIZE)
            sf_mismatch = (sf != ref_sf).float().mean().item()
        elif key == kFp8DynamicTokenSym:
            ref_q, ref_sf = ops.scaled_fp8_quant(ref_y, use_per_token_if_dynamic=True)
            dist = (_fp8_codes(qa.data) - _fp8_codes(ref_q)).abs()
            sf_mismatch = (qa.scale != ref_sf).float().mean().item()
        else:
            ref_q, _ = ops.scaled_fp8_quant(
                ref_y, linear.input_scale, group_shape=(-1, -1)
            )
            dist = (_fp8_codes(qa.data) - _fp8_codes(ref_q)).abs()
            sf_mismatch = 0.0
        if exact:
            assert dist.max().item() == 0
            assert sf_mismatch == 0.0
        else:
            assert dist.max().item() <= 1
            assert (dist > 0).float().mean().item() <= 1e-4
            assert sf_mismatch <= 1e-4

    for key in keys:
        for num_tokens in (1, 17, 333, FALLBACK_TOKENS):
            run_one(key, True, num_tokens)
        run_one(key, False, 17)
    for allreduce in (False, True):
        run_one(None, allreduce, 17)
    cleanup_dist_env_and_memory()


@pytest.mark.skipif(
    not current_platform.has_device_capability(100),
    reason="Qwen3.5 fused norm + FP8/NVFP4 quant targets SM100+",
)
def test_forward_fused():
    if current_platform.device_count() < WORLD_SIZE:
        pytest.skip(f"Need >= {WORLD_SIZE} GPUs")
    spawn(
        _worker,
        args=(WORLD_SIZE, str(get_open_port())),
        nprocs=WORLD_SIZE,
        join=True,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_fused_allreduce_gemma_rms_norm_quant_int8_token(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
):
    """Verify the dynamic symmetric INT8 branch in
    `fused_allreduce_gemma_rms_norm_quant` selects `kARResidualRMSNorm` and
    produces codes/scales bitwise-identical to `ops.scaled_int8_quant`."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kInt8DynamicTokenSym,
    )
    from vllm.models.qwen3_5.nvidia.ops import fused_allreduce_norm_quant as mod

    num_tokens, hidden_size = 17, 2048
    g = torch.Generator(device="cuda").manual_seed(42)
    hidden_states = torch.randn(
        num_tokens, hidden_size, generator=g, dtype=dtype, device="cuda"
    )
    x_orig = hidden_states.clone()
    residual = torch.randn(
        num_tokens, hidden_size, generator=g, dtype=dtype, device="cuda"
    )
    weight = (torch.rand(hidden_size, generator=g, device="cuda") * 3.5 - 1.0).to(dtype)

    fake_patterns = SimpleNamespace(
        kARResidualRMSNorm="kARResidualRMSNorm",
        kARResidualRMSNormOutFP8Quant="kARResidualRMSNormOutFP8Quant",
        kARResidualRMSNormOutFP4Quant="kARResidualRMSNormOutFP4Quant",
    )
    fake_layout = SimpleNamespace(SWIZZLED_128x4="SWIZZLED_128x4")
    calls: list[dict] = []

    def fake_allreduce_fusion(**kwargs):
        calls.append(kwargs)
        summed = kwargs["input"].float() + kwargs["residual_in"].float()
        kwargs["residual_out"].copy_(summed.to(kwargs["input"].dtype))
        var = summed.pow(2).mean(dim=-1, keepdim=True)
        normed = (
            summed
            * torch.rsqrt(var + kwargs["rms_eps"])
            * (kwargs["weight_bias"] + kwargs["rms_gamma"].float())
        )
        kwargs["norm_out"].copy_(normed.to(kwargs["input"].dtype))

    fake_comm = SimpleNamespace(
        AllReduceFusionPattern=fake_patterns,
        QuantizationSFLayout=fake_layout,
        allreduce_fusion=fake_allreduce_fusion,
    )
    monkeypatch.setattr(mod, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(
        mod, "_get_workspace", lambda hidden_states, tp_size: object()
    )
    monkeypatch.setattr(mod.fi_ar, "flashinfer_comm", fake_comm, raising=False)

    out = mod.fused_allreduce_gemma_rms_norm_quant(
        hidden_states, residual, weight, 1e-6, None, kInt8DynamicTokenSym
    )
    assert out is not None
    qa, norm_out, res_out = out

    assert len(calls) == 1
    assert calls[0]["pattern"] == fake_patterns.kARResidualRMSNorm
    assert calls[0]["quant_out"] is None
    assert calls[0]["scale_out"] is None
    assert calls[0]["scale_factor"] is None
    assert calls[0]["weight_bias"] == 1.0

    ref_q, ref_sf, _ = ops.scaled_int8_quant(norm_out, None, None, symmetric=True)
    assert isinstance(qa, QuantizedActivation)
    assert qa.quant_key == kInt8DynamicTokenSym
    assert qa.orig_dtype == dtype
    assert qa.orig_shape == (num_tokens, hidden_size)
    torch.testing.assert_close(qa.data, ref_q, rtol=0, atol=0)
    torch.testing.assert_close(qa.scale, ref_sf, rtol=0, atol=0)
    torch.testing.assert_close(
        res_out, (x_orig.float() + residual.float()).to(dtype), rtol=0, atol=0
    )
