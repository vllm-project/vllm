# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test DeepEP v2 (ElasticBuffer) dispatch-combine logic.
Compares against a pure-PyTorch reference MoE implementation.

DeepEP v2 emits a padded contiguous layout (PaddedStandard), so it can only be
paired with padding-aware experts. The matrix covers TRTLLM-Gen and DeepGEMM
kernels, which skip padding rows at tile granularity.
"""

import dataclasses
import os

import pytest
import torch.distributed

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from tests.kernels.moe.utils import make_dummy_moe_config
from tests.kernels.utils import torch_experts
from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import is_deep_gemm_supported
from vllm.utils.flashinfer import has_flashinfer
from vllm.utils.import_utils import has_deep_ep_v2
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.worker.workspace import init_workspace_manager

from ...utils import multi_gpu_test
from .parallel_utils import ProcessGroupInfo, parallel_launch

if has_deep_ep_v2():
    from .parallel_utils import DeepEPV2Args, make_deepep_v2_a2a

requires_deep_ep_v2 = pytest.mark.skipif(
    not has_deep_ep_v2(),
    reason="Requires DeepEP v2 (ElasticBuffer)",
)

# TRTLLM-Gen experts (the only padding-aware experts usable with DeepEP v2)
# require FlashInfer on SM100.
requires_flashinfer_sm100 = pytest.mark.skipif(
    not has_flashinfer() or not current_platform.has_device_capability(100),
    reason="Requires FlashInfer TRTLLM fused MoE (SM100)",
)


@dataclasses.dataclass(slots=True)
class TestConfig:
    dtype: torch.dtype
    topk: int
    m: int
    k: int
    n: int
    num_experts: int


@dataclasses.dataclass(slots=True)
class TestTensors:
    rank_tokens: torch.Tensor
    rank_token_scales: torch.Tensor | None
    intermediate_scales: torch.Tensor | None
    topk: torch.Tensor
    topk_weights: torch.Tensor
    config: TestConfig

    @staticmethod
    def make(config: TestConfig) -> "TestTensors":
        assert config.dtype in [torch.bfloat16, torch.float8_e4m3fn]
        token_dtype = (
            torch.bfloat16 if config.dtype == torch.float8_e4m3fn else config.dtype
        )
        rank_tokens = (
            torch.randn((config.m, config.k), device="cuda", dtype=token_dtype) / 10
        )
        if config.dtype == torch.float8_e4m3fn:
            rank_token_scales = torch.tensor(1 / 448, device="cuda")
            intermediate_scales = torch.tensor(8 / 448, device="cuda")
        else:
            rank_token_scales = None
            intermediate_scales = None

        topk = torch.stack(
            [
                torch.randperm(config.num_experts, device="cuda")[: config.topk]
                for _ in range(config.m)
            ]
        ).to(dtype=torch.int64)
        topk_weights = torch.randn(topk.shape, dtype=torch.float32, device="cuda")
        return TestTensors(
            rank_tokens=rank_tokens,
            rank_token_scales=rank_token_scales,
            intermediate_scales=intermediate_scales,
            topk=topk,
            topk_weights=topk_weights,
            config=config,
        )


MNKs = [
    (1, 256, 256),
    (2, 256, 512),
    (3, 1024, 2048),
    (32, 256, 1024),
    (45, 512, 2048),
    (64, 1024, 1024),
    (222, 1024, 2048),
]

DTYPES = [torch.bfloat16, torch.float8_e4m3fn]

# DeepEP v2 emits a padded contiguous layout (PaddedStandard). Only experts
# that skip padding rows can consume it; flashinfer_cutlass processes all rows
# (Standard) and is therefore excluded here.
EXPERTS_BACKENDS = [
    "flashinfer_trtllm",
    "trtllm_fp8",
    "deep_gemm",
    "deep_gemm_fp4",
]


def _dtype_to_backend(dtype: torch.dtype) -> str:
    return "trtllm_fp8" if dtype == torch.float8_e4m3fn else "flashinfer_trtllm"


def _scaled_tolerances(reference: torch.Tensor, frac: float) -> tuple[float, float]:
    """Tolerances scaled to the magnitude of the reference output.

    Kernel and reference disagree by a near-constant fraction of the signal at
    every shape, while the signal itself grows with the accumulation length
    (n, k). A fixed atol is therefore simultaneously too tight for the largest
    (m, n, k) and far too loose for the smallest. Where the reference nearly
    cancels to zero the elementwise rtol contributes almost nothing, so atol
    alone has to carry that noise floor.

    Measured max_err/std over the MNKs here peaks at 0.06 (bf16) and 0.33
    (fp8), creeping up with element count as more of the error tail gets
    sampled; `frac` leaves roughly 2x headroom on top of that.
    """
    return frac * reference.std().item(), 6e-2


def _make_experts(
    experts_backend: str,
    config: TestConfig,
    moe_config,
    num_local_experts: int,
    rank: int,
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    test_tensors: TestTensors,
):
    e_start = num_local_experts * rank
    e_end = e_start + num_local_experts

    if experts_backend == "deep_gemm_fp4":
        import importlib

        from vllm.utils.deep_gemm import _import_deep_gemm

        deep_gemm = _import_deep_gemm()
        assert deep_gemm is not None
        per_token_cast_to_fp4 = importlib.import_module(
            deep_gemm.__name__ + ".utils.math"
        ).per_token_cast_to_fp4

        from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantDesc
        from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
            DeepGemmFP4Experts,
        )
        from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape

        def quantize(weights):
            packed, scales, references = [], [], []
            values = torch.tensor(
                [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
                device=weights.device,
            )
            for weight in weights:
                q, scale = per_token_cast_to_fp4(
                    weight.float(), use_ue8m0=True, gran_k=32
                )
                unpacked = torch.stack((q & 15, q >> 4), dim=-1).flatten(-2)
                references.append(
                    (values[unpacked.long()] * scale.repeat_interleave(32, dim=-1)).to(
                        torch.bfloat16
                    )
                )
                packed.append(q)
                scales.append(scale)
            return torch.stack(packed), torch.stack(scales), torch.stack(references)

        w1, w1_scale, w1_ref = quantize(w1_bf16)
        w2, w2_scale, w2_ref = quantize(w2_bf16)
        reference = torch_experts(
            test_tensors.rank_tokens,
            w1_ref,
            w2_ref,
            test_tensors.topk_weights,
            test_tensors.topk,
        )
        shape = GroupShape(128, 128)
        quant = FusedMoEQuantConfig(
            _a1=FusedMoEQuantDesc(torch.float8_e4m3fn, shape),
            _a2=FusedMoEQuantDesc(torch.float8_e4m3fn, shape),
            _w1=FusedMoEQuantDesc("mxfp4", scale=w1_scale[e_start:e_end]),
            _w2=FusedMoEQuantDesc("mxfp4", scale=w2_scale[e_start:e_end]),
        )
        return (
            DeepGemmFP4Experts(moe_config=moe_config, quant_config=quant),
            w1[e_start:e_end],
            w2[e_start:e_end],
            reference,
            6e-2,
            6e-2,
        )

    if experts_backend not in ("trtllm_fp8", "deep_gemm"):
        from vllm.model_executor.layers.fused_moe.config import (
            FUSED_MOE_UNQUANTIZED_CONFIG,
        )
        from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
            backend_to_kernel_cls,
            convert_to_unquantized_kernel_format,
            map_unquantized_backend,
        )

        torch_combined = torch_experts(
            test_tensors.rank_tokens,
            w1_bf16,
            w2_bf16,
            test_tensors.topk_weights,
            test_tensors.topk,
        )
        backend = map_unquantized_backend(experts_backend)
        w1_ep, w2_ep = convert_to_unquantized_kernel_format(
            backend,
            moe_config,
            w1_bf16[e_start:e_end].clone(),
            w2_bf16[e_start:e_end].clone(),
        )
        experts_cls = next(
            cls
            for cls in backend_to_kernel_cls(backend)
            if issubclass(cls, mk.FusedMoEExpertsModular)
        )
        fused_experts = experts_cls(
            moe_config=moe_config,
            quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
        )
        atol, rtol = _scaled_tolerances(torch_combined, 0.15)
        return fused_experts, w1_ep, w2_ep, torch_combined, atol, rtol

    from tests.kernels.moe.test_moe_layer import _quantize_fp8_halves
    from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
        DeepGemmExperts,
    )
    from vllm.model_executor.layers.fused_moe.experts.trtllm_fp8_moe import (
        TrtLlmFp8ExpertsModular,
    )
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
        convert_to_fp8_moe_kernel_format,
    )

    w1_ref = w1_bf16.to(torch.float8_e4m3fn).to(torch.bfloat16)
    w2_ref = w2_bf16.to(torch.float8_e4m3fn).to(torch.bfloat16)

    block_shape = [128, 128]
    qw = _quantize_fp8_halves(w1_ref, w2_ref, block_shape)
    assert qw.w13_weight_scale is not None
    assert qw.w2_weight_scale is not None

    reference_topk_weights = test_tensors.topk_weights.to(torch.bfloat16).to(
        torch.float32
    )
    torch_combined = torch_experts(
        test_tensors.rank_tokens,
        qw.w13_weight,
        qw.w2_weight,
        reference_topk_weights,
        test_tensors.topk,
        w1_scale=qw.w13_weight_scale,
        w2_scale=qw.w2_weight_scale,
        quant_dtype=torch.float8_e4m3fn,
        block_shape=block_shape,
    )

    class _MockLayer:
        weight_block_size = block_shape

        class moe_config:
            is_act_and_mul = True
            intermediate_size_per_partition = config.n

        class activation:
            is_gated = True

    experts_cls = (
        DeepGemmExperts if experts_backend == "deep_gemm" else TrtLlmFp8ExpertsModular
    )
    w1_ep, w2_ep, w1_scale_ep, w2_scale_ep = convert_to_fp8_moe_kernel_format(
        experts_cls=experts_cls,
        layer=_MockLayer(),
        w13=qw.w13_weight[e_start:e_end],
        w2=qw.w2_weight[e_start:e_end],
        w13_scale=qw.w13_weight_scale[e_start:e_end],
        w2_scale=qw.w2_weight_scale[e_start:e_end],
        w13_input_scale=None,
        w2_input_scale=None,
    )

    fused_experts = experts_cls(
        moe_config=moe_config,
        quant_config=FusedMoEQuantConfig.make(
            torch.float8_e4m3fn,
            block_shape=block_shape,
            w1_scale=w1_scale_ep,
            w2_scale=w2_scale_ep,
        ),
    )
    # Both sides are fp8 approximations quantized differently (the reference
    # per-token-group, the kernel in its own block layout), so fp8 needs a much
    # larger fraction than the unquantized path above.
    atol, rtol = _scaled_tolerances(torch_combined, 0.6)
    return fused_experts, w1_ep, w2_ep, torch_combined, atol, rtol


def _deep_ep_v2_moe(
    pgi: ProcessGroupInfo,
    dp_size: int,
    config: TestConfig,
    experts_backend: str,
    do_expand: bool,
    do_cpu_sync: bool,
):
    import tempfile

    from vllm.config import KernelConfig
    from vllm.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
    )

    device = torch.device(f"cuda:{pgi.local_rank}")
    init_workspace_manager(device)

    pg = torch.distributed.new_group(list(range(pgi.world_size)))
    set_random_seed(7 + pgi.rank)
    test_tensors = TestTensors.make(config)
    num_local_experts = config.num_experts // pgi.world_size
    hidden_size = config.k

    # All ranks must use the same global weights before taking their EP slice.
    w1_bf16 = (
        torch.randn(
            (config.num_experts, 2 * config.n, config.k),
            device="cuda",
            dtype=torch.bfloat16,
        )
        / 15
    )
    w2_bf16 = (
        torch.randn(
            (config.num_experts, config.k, config.n),
            device="cuda",
            dtype=torch.bfloat16,
        )
        / 15
    )
    torch.distributed.broadcast(w1_bf16, src=0, group=pg)
    torch.distributed.broadcast(w2_bf16, src=0, group=pg)

    vllm_cfg = VllmConfig()
    vllm_cfg.kernel_config = KernelConfig(
        moe_backend="deep_gemm"
        if experts_backend.startswith("deep_gemm")
        else "flashinfer_trtllm"
    )

    with set_current_vllm_config(vllm_cfg):
        fd, temp_file = tempfile.mkstemp()
        os.close(fd)
        init_distributed_environment(
            world_size=pgi.world_size,
            rank=pgi.rank,
            distributed_init_method=f"file://{temp_file}",
            local_rank=pgi.local_rank,
            backend="nccl",
        )
        initialize_model_parallel(tensor_model_parallel_size=1)

        moe_config = make_dummy_moe_config(
            num_experts=config.num_experts,
            num_local_experts=num_local_experts,
            experts_per_token=config.topk,
            hidden_dim=hidden_size,
            intermediate_size=config.n,
        )
        moe_config = dataclasses.replace(
            moe_config,
            moe_parallel_config=dataclasses.replace(
                moe_config.moe_parallel_config,
                ep_size=pgi.world_size,
                ep_rank=pgi.rank,
                use_ep=True,
                all2all_backend="deepep_v2",
            ),
        )

        (
            fused_experts,
            w1_ep,
            w2_ep,
            torch_combined,
            atol,
            rtol,
        ) = _make_experts(
            experts_backend,
            config,
            moe_config,
            num_local_experts,
            pgi.rank,
            w1_bf16,
            w2_bf16,
            test_tensors,
        )

        v2_args = DeepEPV2Args(
            num_local_experts=num_local_experts,
            num_experts=config.num_experts,
            num_topk=config.topk,
            hidden_size=hidden_size,
            max_tokens_per_rank=8192,
            use_fp8_dispatch=False,
            do_expand=do_expand,
            do_cpu_sync=do_cpu_sync,
            expert_alignment=128,
        )
        a2a = make_deepep_v2_a2a(
            pg=pg,
            pgi=pgi,
            dp_size=dp_size,
            v2_args=v2_args,
        )
        mk_kernel = FusedMoEKernel(
            prepare_finalize=a2a,
            fused_experts=fused_experts,
        )

        expert_map = None
        if experts_backend.startswith("deep_gemm"):
            expert_map = torch.full(
                (config.num_experts,), -1, device=device, dtype=torch.int32
            )
            start = pgi.rank * num_local_experts
            expert_map[start : start + num_local_experts] = torch.arange(
                num_local_experts, device=device, dtype=torch.int32
            )
            if do_expand:
                import vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe as dg

                def unexpected_permutation(*args, **kwargs):
                    raise AssertionError("Expanded DeepGEMM must skip permutation")

                dg.deepgemm_moe_permute = unexpected_permutation
                dg.deepgemm_unpermute_and_reduce = unexpected_permutation
                if experts_backend == "deep_gemm" and (
                    current_platform.is_device_capability_family(90)
                ):
                    # DeepEP's expert ends go to DeepGEMM as they are.
                    def unexpected_prepare(*args, **kwargs):
                        raise AssertionError("Expanded DeepGEMM must use DeepEP ends")

                    dg.prepare_expanded_deepgemm_input = unexpected_prepare

                    # Padding rows of the expert output stay unwritten, so
                    # combine must not read them.
                    expert_apply = fused_experts.apply

                    def apply_on_nan_output(output, *args, **kwargs):
                        output.fill_(float("nan"))
                        return expert_apply(output, *args, **kwargs)

                    fused_experts.apply = apply_on_nan_output

        def apply():
            return mk_kernel.apply(
                hidden_states=test_tensors.rank_tokens,
                w1=w1_ep,
                w2=w2_ep,
                topk_weights=test_tensors.topk_weights,
                topk_ids=test_tensors.topk,
                activation=MoEActivation.SILU,
                global_num_experts=config.num_experts,
                expert_map=expert_map,
                apply_router_weight_on_input=False,
            )

        modes = (
            CUDAGraphMode.NONE,
            CUDAGraphMode.FULL,
            CUDAGraphMode.PIECEWISE,
            CUDAGraphMode.NONE,
        )
        for mode in (CUDAGraphMode.NONE,) if do_cpu_sync else modes:
            with set_forward_context(None, vllm_cfg, cudagraph_runtime_mode=mode):
                out = apply()
                if mode == CUDAGraphMode.FULL:
                    torch.accelerator.synchronize()
                    torch.distributed.barrier(group=pg)
                    graph = torch.cuda.CUDAGraph()
                    # Capture after eager dispatch, then return to eager execution.
                    with (
                        set_forward_context(
                            None, vllm_cfg, cudagraph_runtime_mode=CUDAGraphMode.NONE
                        ),
                        torch.cuda.graph(graph),
                    ):
                        out = apply()
                    graph.replay()
                    torch.testing.assert_close(
                        torch_combined, out, atol=atol, rtol=rtol
                    )
                    original_topk = test_tensors.topk.clone()
                    test_tensors.topk.copy_((original_topk + 1) % config.num_experts)
                    changed_reference = _make_experts(
                        experts_backend,
                        config,
                        moe_config,
                        num_local_experts,
                        pgi.rank,
                        w1_bf16,
                        w2_bf16,
                        test_tensors,
                    )[3]
                    graph.replay()
                    torch.testing.assert_close(
                        changed_reference, out, atol=atol, rtol=rtol
                    )
                    test_tensors.topk.copy_(original_topk)
                    graph.replay()

            torch.testing.assert_close(torch_combined, out, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("m,n,k", MNKs)
@pytest.mark.parametrize("num_experts", [32])
@pytest.mark.parametrize("topk", [6])
@pytest.mark.parametrize("world_dp_size", [(2, 1)])
@multi_gpu_test(num_gpus=2)
@requires_deep_ep_v2
@requires_flashinfer_sm100
def test_deep_ep_v2_moe(
    dtype: torch.dtype,
    m: int,
    n: int,
    k: int,
    num_experts: int,
    topk: int,
    world_dp_size: tuple[int, int],
    workspace_init,
):
    set_random_seed(7)
    world_size, dp_size = world_dp_size
    config = TestConfig(dtype=dtype, topk=topk, m=m, k=k, n=n, num_experts=num_experts)

    parallel_launch(
        world_size,
        _deep_ep_v2_moe,
        dp_size,
        config,
        _dtype_to_backend(dtype),
        False,
        False,
    )


@pytest.mark.parametrize("m,n,k", [(32, 256, 1024), (8192, 256, 1024)])
@pytest.mark.parametrize("num_experts", [32])
@pytest.mark.parametrize("topk", [6])
@pytest.mark.parametrize("world_dp_size", [(2, 1)])
@pytest.mark.parametrize("experts_backend", EXPERTS_BACKENDS)
@pytest.mark.parametrize("do_expand", [False, True], ids=["compact", "expanded"])
@pytest.mark.parametrize("do_cpu_sync", [False, True])
@multi_gpu_test(num_gpus=2)
@requires_deep_ep_v2
def test_deep_ep_v2_moe_backends(
    m: int,
    n: int,
    k: int,
    num_experts: int,
    topk: int,
    world_dp_size: tuple[int, int],
    experts_backend: str,
    do_expand: bool,
    do_cpu_sync: bool,
    workspace_init,
):
    """Check dispatch and combine, including unwritten padding on Hopper."""
    if experts_backend in ("flashinfer_trtllm", "trtllm_fp8") and (
        not has_flashinfer() or not current_platform.has_device_capability(100)
    ):
        pytest.skip("Requires FlashInfer TRTLLM fused MoE (SM100)")
    if experts_backend in ("deep_gemm", "deep_gemm_fp4") and (
        not is_deep_gemm_supported()
    ):
        pytest.skip("Requires DeepGEMM")
    if experts_backend == "deep_gemm_fp4" and not (
        current_platform.has_device_capability(100)
    ):
        pytest.skip("Requires DeepGEMM FP4 on SM100")

    set_random_seed(7)
    world_size, dp_size = world_dp_size
    config = TestConfig(
        dtype=torch.float8_e4m3fn
        if experts_backend == "trtllm_fp8"
        else torch.bfloat16,
        topk=topk,
        m=m,
        k=k,
        n=n,
        num_experts=num_experts,
    )

    parallel_launch(
        world_size,
        _deep_ep_v2_moe,
        dp_size,
        config,
        experts_backend,
        do_expand,
        do_cpu_sync,
    )
