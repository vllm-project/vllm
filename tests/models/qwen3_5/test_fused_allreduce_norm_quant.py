# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP2: `Qwen3_5RMSNorm.forward_fused` vs the unfused chain it replaces,
(all-reduce +) Gemma norm, then scaled_fp8_quant / scaled_fp4_quant, for real
ModelOpt static FP8 and NVFP4 and compressed-tensors per-token FP8 consumers;
with FP16 partial sums (VLLM_TP_FP16_PARTIAL_SUMS), vs all-reduce + unscale +
the no-all-reduce path.

All cases run in one 2-rank spawn; spawning per case re-imports vLLM and
recreates the FlashInfer workspaces, which costs far more than the kernels.
"""

import pytest
import torch
from torch.multiprocessing import spawn

from tests.utils import ensure_current_vllm_config, init_test_distributed_environment
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port
from vllm.utils.torch_utils import set_random_seed

pytestmark = pytest.mark.skipif(
    not current_platform.has_device_capability(100),
    reason="Qwen3.5 fused norm + FP8/NVFP4 quant targets SM100+",
)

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
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        tensor_model_parallel_all_reduce,
    )
    from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
        fused_allreduce_gemma_rms_norm,
    )
    from vllm.model_executor.layers.linear import (
        FP16_PARTIAL_SUM_SCALE,
        ReplicatedLinear,
        unscale_fp16_partial_sums,
    )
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
    from vllm.models.qwen3_5.nvidia.ops.fused_norm_quant import gemma_add_rms_norm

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

    def run_fp16_partial_sums(key, num_tokens):
        """FP16 partial sums (never fused) match all-reduce, unscale to BF16,
        then the no-all-reduce path (the Triton norm when unquantized), bit
        for bit on any GPU."""
        linear = None if key is None else linears[key]
        set_random_seed(42)
        norm = Qwen3_5RMSNorm(HIDDEN_SIZE, eps=1e-6, reduce_inputs=True).cuda()
        with torch.no_grad():
            norm.weight.normal_(mean=0.0, std=0.1)
            norm.weight.data = norm.weight.data.to(dtype)
        torch.manual_seed(42 + 7)
        residual = torch.randn(num_tokens, HIDDEN_SIZE, dtype=dtype, device=device)
        torch.manual_seed(42 + 1000 + local_rank)
        x = torch.randn(num_tokens, HIDDEN_SIZE, device=device)
        x16 = (x * FP16_PARTIAL_SUM_SCALE).half()
        # The all-reduced 24000, unscaled, only fits in BF16.
        x16[::2, 3] = 12000.0

        reduced = unscale_fp16_partial_sums(
            tensor_model_parallel_all_reduce(x16.clone()), dtype
        )
        if linear is None:
            # Unquantized: the Triton norm, as the FP16 path uses.
            ref_qa, ref_res = None, residual.clone()
            ref_y = gemma_add_rms_norm(reduced, ref_res, norm.weight, 1e-6)
        else:
            norm.reduce_inputs = False
            ref_qa, ref_y, ref_res = norm.forward_fused(
                reduced, residual.clone(), linear, write_y=True
            )
            norm.reduce_inputs = True
        qa, y, res = norm.forward_fused(
            x16.clone(), residual.clone(), linear, write_y=True
        )
        torch.accelerator.synchronize()

        torch.testing.assert_close(res, ref_res, atol=0, rtol=0)
        torch.testing.assert_close(y, ref_y, atol=0, rtol=0)
        if linear is None:
            assert qa is None and ref_qa is None
            return
        assert qa is not None and ref_qa is not None
        assert qa.orig_dtype == dtype
        assert torch.equal(qa.data.view(torch.uint8), ref_qa.data.view(torch.uint8))
        if key == kNvfp4Dynamic:
            assert torch.equal(
                _swizzled_sf_rows(qa.scale, num_tokens, HIDDEN_SIZE),
                _swizzled_sf_rows(ref_qa.scale, num_tokens, HIDDEN_SIZE),
            )
        elif key == kFp8DynamicTokenSym:
            assert torch.equal(qa.scale, ref_qa.scale)

    # The FP16 cases first: unlike some of the cases below, they do not
    # depend on the FlashInfer fused kernel being available.
    for key in (None, *keys):
        for num_tokens in (1, 17, 333):
            run_fp16_partial_sums(key, num_tokens)
    for key in keys:
        for num_tokens in (1, 17, 333, FALLBACK_TOKENS):
            run_one(key, True, num_tokens)
        run_one(key, False, 17)
    for allreduce in (False, True):
        run_one(None, allreduce, 17)
    cleanup_dist_env_and_memory()


def test_forward_fused():
    if current_platform.device_count() < WORLD_SIZE:
        pytest.skip(f"Need >= {WORLD_SIZE} GPUs")
    spawn(
        _worker,
        args=(WORLD_SIZE, str(get_open_port())),
        nprocs=WORLD_SIZE,
        join=True,
    )
