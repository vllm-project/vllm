# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import vllm.model_executor.kernels.mhc  # noqa: F401
import vllm.model_executor.layers.mhc as mhc_layers
from vllm.model_executor.kernels.mhc.tilelang import (
    mhc_fused_post_pre_tilelang,
    mhc_fused_post_pre_tilelang_reuse_residual,
    mhc_post_tilelang,
    mhc_pre_delayed_tilelang,
)
from vllm.model_executor.kernels.mhc.tilelang_kernels import (
    _HC_PRENORM_GEMM_TILELANG_KERNEL,
    mhc_fused_post_pre_split_config,
)
from vllm.model_executor.kernels.mhc.torch import (
    mhc_post_torch,
    mhc_pre_delayed_torch,
)
from vllm.model_executor.kernels.mhc.triton import hc_collapse_triton
from vllm.model_executor.layers.mhc import (
    HAS_AITER_MHC,
    HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM,
    HAS_TILELANG_MHC,
    MHCFusedPostPreOp,
    MHCPreDelayedOp,
    MHCPreOp,
    _aiter_mhc_op_accepts_norm,
    _has_aiter_mhc_fused,
)
from vllm.models.deepseek_v4.nvidia.model import (
    DeepseekV4DecoderLayer,
    DeepseekV4Model,
)
from vllm.models.deepseek_v41.nvidia.model import (
    DeepseekV4DecoderLayer as DeepseekV41DecoderLayer,
)
from vllm.models.deepseek_v41.nvidia.ops.mega_mhc import (
    is_mega_mhc_supported,
    mhc_shifted_post_pre_deep_gemm,
)
from vllm.models.deepseek_v41.nvidia.ops.mhc import hc_expand, mhc_boundary_weight
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype, set_random_seed

DEVICE = current_platform.device_type


@pytest.mark.parametrize(
    "tp,ep,hidden,hc,multicast,expected",
    [
        (4, False, 5120, 4, 1, True),
        (2, False, 5120, 4, 1, False),
        (4, True, 5120, 4, 1, False),
        (4, False, 4096, 4, 1, False),
        (4, False, 5120, 2, 1, False),
        (4, False, 5120, 4, 0, False),
    ],
)
def test_deepseek_v41_all_reduce_fusion_requires_kernel_support(
    monkeypatch, tp, ep, hidden, hc, multicast, expected
):
    """Eligibility depends on kernel inputs, not serving or attention settings."""
    from vllm.models.deepseek_v41.nvidia.ops import mhc

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp, enable_expert_parallel=ep
        ),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(hidden_size=hidden, hc_mult=hc)
        ),
    )
    group = SimpleNamespace(
        device_communicator=SimpleNamespace(
            ca_comm=SimpleNamespace(mnnvl_lamport_ag_multicast_ptr=multicast)
        )
    )
    monkeypatch.setattr(mhc, "get_tp_group", lambda: group)
    # The TP4 fusion is SM100's; SM90 at TP8 is in the model's own tests.
    monkeypatch.setattr(
        mhc,
        "current_platform",
        SimpleNamespace(
            is_device_capability=lambda capability: False,
            is_device_capability_family=lambda family: family == 100,
        ),
    )
    assert mhc.supports_mhc_all_reduce(config) is expected


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="CUDA or ROCm required"
)
@pytest.mark.parametrize(
    "num_tokens,hc_mult,hidden_size",
    [
        (0, 4, 5120),
        (1, 4, 5120),
        (33, 4, 5137),
        (128, 4, 5120),
        (1024, 4, 5120),
        (2, 1, 513),
        (7, 8, 5137),
        (65537, 4, 65),
    ],
)
@pytest.mark.parametrize("strided", [False, True])
def test_hc_collapse_preserves_weighted_residual_sum(
    num_tokens, hc_mult, hidden_size, strided
):
    """Handle tile tails and strided streams without changing FP32 mixing."""
    set_random_seed(0)
    x = torch.randn(
        num_tokens,
        hc_mult,
        hidden_size * (2 if strided else 1),
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    pre = torch.rand(num_tokens, hc_mult, device=DEVICE)
    if strided:
        x = x[..., ::2]
        pre = pre.t().contiguous().t()
    if num_tokens:
        pre[0].zero_()
        pre[0, -1] = 1
    if num_tokens > 1 and hc_mult == 4:
        pre[1].fill_(1)
        x[1, 1] = -x[1, 0]
        x[1, 3] = -x[1, 2]
    expected = (pre.unsqueeze(-1) * x.float()).sum(dim=1).to(x.dtype)
    actual = hc_collapse_triton(x, pre)
    assert actual.is_contiguous()
    # BF16 rounding only: ptxas <13.1 contracts the FP32 mix into FFMA despite
    # enable_fp_fusion=False, so compare within a ULP and pin the exact cases below.
    torch.testing.assert_close(actual, expected, atol=1.6e-2, rtol=1e-2)
    if num_tokens:
        torch.testing.assert_close(actual[0], x[0, -1], atol=0, rtol=0)
    if num_tokens > 1 and hc_mult == 4:
        torch.testing.assert_close(
            actual[1], torch.zeros_like(actual[1]), atol=0, rtol=0
        )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="CUDA or ROCm required"
)
def test_hc_collapse_custom_op_supports_compile():
    x = torch.randn(2, 4, 5120, dtype=torch.bfloat16, device=DEVICE)
    pre = torch.rand(2, 4, device=DEVICE)
    torch.library.opcheck(torch.ops.vllm.hc_collapse_triton.default, (x, pre))


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
@pytest.mark.parametrize("num_tokens", [1, 7])
def test_v41_dspark_head_collapses_with_last_ffn_mix(num_tokens, monkeypatch):
    """Match reference DSparkBlock.forward_head's hc_pre before its RMSNorm."""
    from vllm.models.deepseek_v41.nvidia import dspark

    set_random_seed(0)
    hidden_size, hc_mult = 5120, 4
    streams = torch.randn(
        num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16, device=DEVICE
    )
    mixes = [torch.rand(num_tokens, hc_mult, device=DEVICE) for _ in range(2)]
    carried_mixes = []

    def make_layer(mix):
        def forward(hidden, positions, ids, pre, post, res, residual, **kwargs):
            carried_mixes.append(pre)
            return hidden, None, None, None, mix, None

        return forward

    monkeypatch.setattr(dspark, "mhc_post_tilelang", lambda *args: streams)
    draft = SimpleNamespace(
        use_mega_gate=False,
        use_sequence_parallel=False,
        fuse_mhc_all_reduce=False,
        hc_mult=hc_mult,
        layers=[make_layer(mix) for mix in mixes],
    )
    actual = dspark.DSparkDeepseekV4Model.forward(
        draft,
        input_ids=torch.zeros(num_tokens, dtype=torch.long, device=DEVICE),
        positions=torch.arange(num_tokens, device=DEVICE),
        inputs_embeds=torch.zeros(
            num_tokens, hidden_size, dtype=torch.bfloat16, device=DEVICE
        ),
    )
    expected = (streams.float() * mixes[-1].unsqueeze(-1)).sum(dim=1)
    assert carried_mixes[0] is None
    assert carried_mixes[1] is mixes[0]
    torch.testing.assert_close(
        actual, expected.to(streams.dtype), atol=1.6e-2, rtol=1e-2
    )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="CUDA or ROCm required"
)
@pytest.mark.parametrize("num_tokens", [1, 7, 32])
@pytest.mark.parametrize("tp_size", [4, 8])
def test_hc_collapse_before_gather_is_bitwise_equal(num_tokens, tp_size):
    """Simulate SP on one GPU, including padding and ranks without valid tokens."""
    set_random_seed(0)
    padded_tokens = num_tokens + (-num_tokens) % tp_size
    streams = torch.randn(padded_tokens, 4, 5120, dtype=torch.bfloat16, device=DEVICE)
    pre_mix = torch.rand(padded_tokens, 4, device=DEVICE)
    stream_shards = streams.chunk(tp_size)
    mix_shards = pre_mix.chunk(tp_size)
    before = hc_collapse_triton(
        torch.cat(stream_shards)[:num_tokens], torch.cat(mix_shards)[:num_tokens]
    )
    after = torch.cat(
        [hc_collapse_triton(x, pre) for x, pre in zip(stream_shards, mix_shards)]
    )[:num_tokens]
    assert after.shape == (num_tokens, 5120)
    torch.testing.assert_close(after, before, atol=0, rtol=0)


@pytest.mark.skipif(not HAS_TILELANG_MHC, reason="TileLang MHC support required")
@pytest.mark.parametrize(
    "num_tokens,sinkhorn_repeat,norm_eps",
    [
        (0, 20, 1e-6),
        (1, 1, 1e-6),
        (1, 20, 1e-6),
        (33, 20, 1e-20),
        (128, 20, 1e-6),
        (1024, 20, 1e-6),
    ],
)
@pytest.mark.parametrize("entry", ["broadcast", "identity", "carried"])
@pytest.mark.parametrize("use_deep_gemm", [False, True])
@pytest.mark.parametrize("fused_norm", [False, True])
def test_deepseek_v41_mhc_pre_delayed(
    num_tokens,
    sinkhorn_repeat,
    norm_eps,
    entry,
    use_deep_gemm,
    fused_norm,
    monkeypatch,
):
    """Collapse with the carried pre-mix and save the new one for the next sublayer."""
    from vllm.utils.deep_gemm import is_deep_gemm_supported

    if use_deep_gemm and not is_deep_gemm_supported():
        pytest.skip("DeepGEMM not available")
    monkeypatch.setattr(
        "vllm.utils.deep_gemm.is_deep_gemm_supported", lambda: use_deep_gemm
    )
    set_random_seed(0)
    hc_mult, hidden_size = 4, 5120
    residual = torch.randn(
        num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16, device=DEVICE
    )
    if num_tokens > 1:
        residual[0].zero_()
    fn = torch.randn(24, hc_mult, hidden_size, device=DEVICE) * 0.02
    x = None
    pre_mix = None
    if entry == "broadcast":
        x = residual[:, 0].contiguous()
        residual = x.unsqueeze(1).expand(-1, hc_mult, -1).contiguous()
        fn = fn.sum(1)
    else:
        fn = fn.flatten(1)
        if entry == "carried":
            pre_mix = torch.rand(num_tokens, hc_mult, device=DEVICE)
            if num_tokens > 1:
                # A constant collapse just above 1 rounds to BF16 1 before RMSNorm.
                residual[1].fill_(1)
                pre_mix[1].zero_()
                pre_mix[1, 0] = 1.003
    scale = torch.tensor([0.5, 0.25, 1.0], device=DEVICE)
    base = torch.randn(24, device=DEVICE)
    args = (residual, fn, scale, base, 1e-20, 1e-6, 1e-6, 2.0, sinkhorn_repeat)
    expected = mhc_pre_delayed_torch(*args, pre_mix=pre_mix, x=x)
    norm_kwargs = {}
    if fused_norm:
        weight = torch.empty(hidden_size, dtype=torch.bfloat16, device=DEVICE)
        weight.uniform_(0.5, 1.5)
        norm_kwargs = dict(norm_weight=weight, norm_eps=norm_eps)
        # Compare to the original collapse + CUDA RMSNorm, including BF16 rounding.
        unfused = mhc_pre_delayed_tilelang(*args, pre_mix=pre_mix, x=x)
        normalized = torch.empty_like(unfused[2])
        if num_tokens:
            torch.ops._C.rms_norm(normalized, unfused[2], weight, norm_eps)
        expected = (*unfused[:2], normalized, unfused[3])
    actual = mhc_pre_delayed_tilelang(*args, pre_mix=pre_mix, x=x, **norm_kwargs)
    if fused_norm and num_tokens:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = mhc_pre_delayed_tilelang(
                *args, pre_mix=pre_mix, x=x, **norm_kwargs
            )
        graph.replay()
        for eager, replayed in zip(actual, captured, strict=True):
            torch.testing.assert_close(eager, replayed, atol=0, rtol=0)
    if fused_norm and entry == "carried" and num_tokens > 1:
        torch.testing.assert_close(actual[2][1], expected[2][1], atol=0, rtol=0)
    # DeepGEMM uses TF32 for the projection; the TileLang fallback uses FP32.
    atol, rtol = (1e-3, 1e-3) if use_deep_gemm else (1e-5, 1e-4)
    for i in (0, 1, 3):
        torch.testing.assert_close(actual[i], expected[i], atol=atol, rtol=rtol)
    if pre_mix is None and not fused_norm:
        torch.testing.assert_close(actual[2], expected[2], atol=0, rtol=0)
    else:
        torch.testing.assert_close(actual[2], expected[2], atol=1.6e-2, rtol=1e-2)


@pytest.mark.skipif(
    not HAS_TILELANG_MHC or not current_platform.is_device_capability_family(100),
    reason="SM100 TileLang mHC required",
)
@pytest.mark.parametrize("num_tokens", [0, 1, 8, 9, 32, 128, 256])
@pytest.mark.parametrize("entry", ["broadcast", "identity", "carried"])
@pytest.mark.parametrize("hidden_size,hc_mult", [(4096, 2), (5120, 4), (7168, 4)])
def test_deepseek_v41_mhc_overlap_preserves_outputs_on_replay(
    num_tokens, entry, hidden_size, hc_mult
):
    """The input is usable before joining; coefficients stay exact on graph replay."""
    from vllm.models.deepseek_v41.nvidia.ops.mhc import mhc_pre_delayed_overlap
    from vllm.utils.deep_gemm import is_deep_gemm_supported

    if not is_deep_gemm_supported():
        pytest.skip("DeepGEMM required")
    set_random_seed(42)
    mix_size = hc_mult * (hc_mult + 2)
    residual = torch.randn(
        num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16, device=DEVICE
    )
    fn = torch.randn(mix_size, hc_mult, hidden_size, device=DEVICE) * 0.02
    x = None
    pre_mix = None
    if entry == "broadcast":
        x = residual[:, 0].contiguous()
        residual = x.unsqueeze(1).expand(-1, hc_mult, -1).contiguous()
        fn = fn.sum(1)
    else:
        fn = fn.flatten(1)
        if entry == "carried":
            pre_mix = torch.rand(num_tokens, hc_mult, device=DEVICE)
    scale = torch.tensor([0.5, 0.25, 1.0], device=DEVICE)
    base = torch.randn(mix_size, device=DEVICE)
    weight = torch.empty(hidden_size, dtype=torch.bfloat16, device=DEVICE).uniform_(
        0.5, 1.5
    )
    args = (residual, fn, scale, base, 1e-20, 1e-6, 1e-6, 2.0, 20)
    kwargs = dict(pre_mix=pre_mix, x=x, norm_weight=weight, norm_eps=1e-20)
    side = torch.cuda.Stream()

    def run():
        outputs = mhc_pre_delayed_overlap(*args, **kwargs, stream=side)
        consumed_input = outputs[2].clone()
        torch.cuda.current_stream().wait_stream(side)
        return (*outputs, consumed_input)

    def check(actual):
        expected = mhc_pre_delayed_tilelang(*args, **kwargs)
        for a, b in zip(actual[:4], expected, strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        torch.testing.assert_close(actual[4], expected[2], atol=0, rtol=0)

    check(run())
    if num_tokens == 0:
        return
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for _ in range(5):
        if x is not None:
            x.normal_()
            residual.copy_(x.unsqueeze(1).expand_as(residual))
        else:
            residual.normal_()
        if pre_mix is not None:
            pre_mix.uniform_()
        graph.replay()
        check(captured)


@pytest.mark.skipif(
    not HAS_TILELANG_MHC or not current_platform.is_cuda(),
    reason="CUDA TileLang mHC required",
)
def test_mhc_pre_input_split_matches_fused_on_concurrent_blocks():
    """Weight loads must not overwrite the RMS reduction's shared memory. Warps
    only race on a full GPU, so launch many blocks repeatedly."""
    from vllm.model_executor.kernels.mhc.warmup import MHC_PRE_NORM_KERNEL

    set_random_seed(42)
    n, hc, hidden = 4096, 2, 4096
    mix = torch.randn(1, n, hc * (hc + 2), device=DEVICE)
    residual = torch.randn(n, hc, hidden, dtype=torch.bfloat16, device=DEVICE)
    weight = torch.rand(hidden, dtype=torch.bfloat16, device=DEVICE) + 0.5
    post, comb, pre_mix = (torch.rand(n, k, device=DEVICE) for k in (hc, hc * hc, hc))

    def run(split_mode):
        out = torch.empty(n, hidden, dtype=torch.bfloat16, device=DEVICE)
        MHC_PRE_NORM_KERNEL(
            mix,
            torch.ones(1, n, device=DEVICE),
            torch.ones(3, device=DEVICE),
            torch.zeros(hc * (hc + 2), device=DEVICE),
            residual,
            post,
            comb,
            out,
            weight,
            pre_mix,
            torch.empty_like(pre_mix),
            out,  # Unused aux output.
            hidden_size=hidden,
            rms_eps=1e-20,
            hc_pre_eps=1e-6,
            hc_sinkhorn_eps=1e-6,
            hc_post_mult_value=2.0,
            sinkhorn_repeat=20,
            norm_eps=1e-20,
            hc_mult=hc,
            use_pre_mix_in=True,
            save_pre_mix=True,
            rms_numel=hc * hidden,
            split_mode=split_mode,
        )
        return out

    expected = run("fused")
    for _ in range(100):
        torch.testing.assert_close(run("input"), expected, atol=0, rtol=0)


def mhc_fused_post_pre_delayed_ref(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    *mix_args: *tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, float, float, float, float, int
    ],
    pre_mix: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project the post result before it is rounded to BF16.

    The fused kernel keeps the updated residual streams in registers, so its
    projection sees the FP32 post result while the streams it stores are the
    BF16 rounding of it.
    """
    post = torch.einsum("tij,tih->tjh", comb_res_mix, residual.float())
    post = post + post_layer_mix * x.float().unsqueeze(-2)
    return mhc_pre_delayed_torch(
        post.bfloat16(), *mix_args, pre_mix=pre_mix, x=post.flatten(1)
    )


@pytest.mark.skipif(not HAS_TILELANG_MHC, reason="TileLang MHC support required")
@pytest.mark.parametrize("num_tokens", [0, 1, 8, 128])
@pytest.mark.parametrize("hidden_size", [4096, 7168])
@pytest.mark.parametrize("carried", [False, True])
def test_deepseek_v41_mhc_fused_post_pre_delayed(num_tokens, hidden_size, carried):
    """Fold the post block into the delayed pre without changing its outputs."""
    set_random_seed(0)
    hc_mult = 4
    mix_size = hc_mult * (hc_mult + 2)
    x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=DEVICE)
    residual = torch.randn(
        num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16, device=DEVICE
    )
    post_layer_mix = torch.rand(num_tokens, hc_mult, 1, device=DEVICE)
    comb_res_mix = torch.rand(num_tokens, hc_mult, hc_mult, device=DEVICE)
    fn = torch.randn(mix_size, hc_mult * hidden_size, device=DEVICE) * 0.02
    scale = torch.tensor([0.5, 0.25, 1.0], device=DEVICE)
    base = torch.randn(mix_size, device=DEVICE)
    pre_mix = torch.rand(num_tokens, hc_mult, device=DEVICE) if carried else None
    weight = torch.empty(hidden_size, dtype=torch.bfloat16, device=DEVICE)
    weight.uniform_(0.5, 1.5)
    mix_args = (fn, scale, base, 1e-20, 1e-6, 1e-6, 2.0, 20)

    residual_cur, post, comb, layer_input, next_pre, aux = (
        torch.ops.vllm.mhc_fused_post_pre_delayed_tilelang(
            x, residual, post_layer_mix, comb_res_mix, *mix_args, pre_mix, weight, 1e-6
        )
    )
    assert aux.shape == (0, hidden_size)
    assert [
        residual_cur.shape,
        post.shape,
        comb.shape,
        layer_input.shape,
        next_pre.shape,
    ] == [
        (num_tokens, hc_mult, hidden_size),
        (num_tokens, hc_mult, 1),
        (num_tokens, hc_mult, hc_mult),
        (num_tokens, hidden_size),
        (num_tokens, hc_mult),
    ]
    if num_tokens == 0:
        return

    # The post mapping and the collapse are what the unfused kernels produce.
    # The two kernels may round a near-midpoint residual differently (FMA
    # contraction is up to the compiler), so allow one bf16 ulp there and
    # check the collapse against the fused kernel's own residual.
    residual_ref = torch.ops.vllm.mhc_post_tilelang(
        x, residual, post_layer_mix, comb_res_mix
    )
    layer_input_ref = mhc_pre_delayed_tilelang(
        residual_cur, *mix_args, pre_mix=pre_mix, norm_weight=weight, norm_eps=1e-6
    )[2]
    torch.testing.assert_close(residual_cur, residual_ref, atol=0, rtol=2**-7)
    torch.testing.assert_close(layer_input, layer_input_ref, atol=0, rtol=0)

    post_ref, comb_ref, _, next_pre_ref = mhc_fused_post_pre_delayed_ref(
        x, residual, post_layer_mix, comb_res_mix, *mix_args, pre_mix=pre_mix
    )
    # Above the fused kernel's token count the projection falls back to a
    # split-k TF32 GEMM over the stored BF16 streams.
    tol = (
        1e-5
        if mhc_fused_post_pre_split_config(num_tokens, hidden_size, hc_mult) is not None
        else 5e-3
    )
    for actual, expected in (
        (post, post_ref),
        (comb, comb_ref),
        (next_pre, next_pre_ref),
    ):
        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)

    # Folding the stream mean into the collapse must not change it, or anything
    # else the op returns.
    captured = torch.ops.vllm.mhc_fused_post_pre_delayed_tilelang(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        *mix_args,
        pre_mix,
        weight,
        1e-6,
        True,
    )
    torch.testing.assert_close(captured[5], residual_cur.mean(dim=1), atol=0, rtol=0)
    unchanged = (residual_cur, post, comb, layer_input, next_pre)
    for with_aux, without in zip(captured[:5], unchanged, strict=True):
        torch.testing.assert_close(with_aux, without, atol=0, rtol=0)

    # The unnormalized epilogue has its own fused aux path.
    bare = torch.ops.vllm.mhc_fused_post_pre_delayed_tilelang(
        x, residual, post_layer_mix, comb_res_mix, *mix_args, pre_mix, None, 1e-6, True
    )
    torch.testing.assert_close(bare[5], bare[0].mean(dim=1), atol=0, rtol=0)

    # Decode replays this op from a captured graph.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = torch.ops.vllm.mhc_fused_post_pre_delayed_tilelang(
            x, residual, post_layer_mix, comb_res_mix, *mix_args, pre_mix, weight, 1e-6
        )
    graph.replay()
    eager = (residual_cur, post, comb, layer_input, next_pre, aux)
    for replayed, expected in zip(captured, eager, strict=True):
        torch.testing.assert_close(replayed, expected, atol=0, rtol=0)


@pytest.mark.skipif(not HAS_TILELANG_MHC, reason="TileLang MHC support required")
@pytest.mark.parametrize("carried", [False, True])
@pytest.mark.parametrize("capture_aux", [False, True])
def test_mhc_fused_post_pre_delayed_custom_op_supports_compile(carried, capture_aux):
    set_random_seed(0)
    x = torch.randn(2, 5120, dtype=torch.bfloat16, device=DEVICE)
    residual = torch.randn(2, 4, 5120, dtype=torch.bfloat16, device=DEVICE)
    post_layer_mix = torch.rand(2, 4, 1, device=DEVICE)
    comb_res_mix = torch.rand(2, 4, 4, device=DEVICE)
    fn = torch.randn(24, 20480, device=DEVICE) * 0.02
    pre_mix = torch.rand(2, 4, device=DEVICE) if carried else None
    scale = torch.ones(3, device=DEVICE)
    base = torch.zeros(24, device=DEVICE)
    torch.library.opcheck(
        torch.ops.vllm.mhc_fused_post_pre_delayed_tilelang.default,
        (
            x,
            residual,
            post_layer_mix,
            comb_res_mix,
            fn,
            scale,
            base,
            1e-20,
            1e-6,
            1e-6,
            2.0,
            20,
            pre_mix,
            None,
            1e-6,
            capture_aux,
        ),
    )


@pytest.mark.skipif(not HAS_TILELANG_MHC, reason="TileLang MHC support required")
@pytest.mark.parametrize("entry", ["broadcast", "pipeline", "residual", "engram"])
@pytest.mark.parametrize(
    "mhc_mode", ["disabled", "eager", "overlap", "piecewise", "large_batch"]
)
def test_deepseek_v41_decoder_mixes_match_torch(
    entry, mhc_mode, monkeypatch, default_vllm_config
):
    """Preserve carried pre-mixes and Engram ordering at every decoder entry."""
    from vllm.models.deepseek_v41.nvidia.ops.mhc import MHC_OVERLAP_MAX_TOKENS

    num_tokens = MHC_OVERLAP_MAX_TOKENS + 1 if mhc_mode == "large_batch" else 3
    set_random_seed(0)
    decoder = DeepseekV41DecoderLayer.__new__(DeepseekV41DecoderLayer)
    nn.Module.__init__(decoder)
    decoder.hc_mult = 4
    decoder.hc_sinkhorn_iters = 20
    decoder.hc_eps = 1e-6
    decoder.rms_norm_eps = 1e-20
    decoder.hc_post_alpha = 2.0
    decoder.use_sequence_parallel = False
    decoder.fuse_mhc_all_reduce = False
    decoder.hc_attn_boundary_weight = decoder.hc_ffn_boundary_weight = None
    decoder.mhc_stream = None
    if mhc_mode != "disabled":
        from vllm.utils.deep_gemm import is_deep_gemm_supported

        if (
            not current_platform.is_device_capability_family(100)
            or not is_deep_gemm_supported()
        ):
            pytest.skip("SM100 DeepGEMM required for overlap")
        decoder.mhc_stream = torch.cuda.Stream()
    if mhc_mode in ("eager", "piecewise", "large_batch"):

        def unexpected_overlap(*args, **kwargs):
            pytest.fail("unsupported execution must retain native mHC")

        monkeypatch.setattr(
            "vllm.models.deepseek_v41.nvidia.model.mhc_pre_delayed_overlap",
            unexpected_overlap,
        )
        monkeypatch.setattr(
            "vllm.models.deepseek_v41.nvidia.ops.mhc.mhc_pre_delayed_overlap",
            unexpected_overlap,
        )
    decoder.engram = None
    from vllm.model_executor.layers.layernorm import RMSNorm

    decoder.attn_norm = decoder.ffn_norm = RMSNorm(5120, 1e-6).to(
        device=DEVICE, dtype=torch.bfloat16
    )
    decoder.attn = lambda positions, x, _: x * 0.5
    decoder.ffn = lambda x, input_ids, mega_gate_metadata=None: x * 0.25
    with torch.device(DEVICE):
        decoder.hc_attn_fn = torch.randn(24, 20480) * 0.02
        decoder.hc_ffn_fn = torch.randn(24, 20480) * 0.02
        decoder.hc_attn_fn_broadcast = decoder.hc_attn_fn.view(24, 4, 5120).sum(1)
        decoder.hc_attn_scale = decoder.hc_ffn_scale = torch.ones(3)
        decoder.hc_attn_base = torch.randn(24)
        decoder.hc_ffn_base = torch.randn(24)
        x = torch.randn(num_tokens, 5120, dtype=torch.bfloat16)
        positions = torch.arange(num_tokens)
        kwargs = {}
        if entry != "broadcast":
            kwargs["pre_mix"] = torch.rand(num_tokens, 4)
        if entry == "pipeline":
            x = torch.randn(num_tokens, 4, 5120, dtype=torch.bfloat16)
        if entry in ("residual", "engram"):
            kwargs.update(
                residual=torch.randn(num_tokens, 4, 5120, dtype=torch.bfloat16),
                post_mix=torch.rand(num_tokens, 4, 1),
                res_mix=torch.rand(num_tokens, 4, 4),
            )
        if entry == "engram":

            class FakeEngram(nn.Module):
                layer_hash_index = 0

                def forward(self, residual, hashes, mask):
                    return residual + 0.125

            decoder.engram = FakeEngram()
            kwargs["engram_hashes"] = torch.zeros(num_tokens, 1, 1, dtype=torch.int32)

    from vllm.config import CUDAGraphMode
    from vllm.forward_context import set_forward_context

    mode = CUDAGraphMode.PIECEWISE if mhc_mode == "piecewise" else CUDAGraphMode.NONE
    overlap_calls = []
    if mhc_mode == "overlap":
        from vllm.models.deepseek_v41.nvidia.ops.mhc import mhc_pre_delayed_overlap

        def checked_overlap(*args, **kwargs):
            overlap_calls.append(torch.cuda.is_current_stream_capturing())
            return mhc_pre_delayed_overlap(*args, **kwargs)

        for module in ("model", "ops.mhc"):
            monkeypatch.setattr(
                f"vllm.models.deepseek_v41.nvidia.{module}.mhc_pre_delayed_overlap",
                checked_overlap,
            )
    with set_forward_context(None, default_vllm_config, cudagraph_runtime_mode=mode):
        actual = decoder(x, positions, None, **kwargs)
        if mhc_mode == "overlap":
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = decoder(x, positions, None, **kwargs)
            graph.replay()
            assert overlap_calls and all(overlap_calls)

    def reference(*args, norm_weight, norm_eps, **kwargs):
        post, res, collapsed, pre = mhc_pre_delayed_torch(*args, **kwargs)
        return post, res, decoder.attn_norm(collapsed), pre

    def fused_reference(
        x,
        residual,
        post_mix,
        res_mix,
        *args,
        capture_aux=False,
        stream=None,
        reduce_results=False,
        boundary_weight=None,
        **kw,
    ):
        residual = mhc_post_torch(x, residual, post_mix, res_mix)
        aux = residual.mean(dim=1) if capture_aux else residual.new_empty(0)
        return residual, *reference(residual, *args, **kw), aux

    monkeypatch.setattr(
        "vllm.models.deepseek_v41.nvidia.model.mhc_pre_delayed_tilelang",
        reference,
    )
    decoder.mhc_stream = None
    monkeypatch.setattr(
        "vllm.models.deepseek_v41.nvidia.model.mhc_shifted_post_pre",
        fused_reference,
    )
    expected = decoder(x, positions, None, **kwargs)
    assert actual[-1] is None and expected[-1] is None
    for result, ref in zip(actual[:-1], expected[:-1], strict=True):
        torch.testing.assert_close(result, ref, atol=2e-2, rtol=1e-2)


@pytest.mark.skipif(not HAS_TILELANG_MHC, reason="TileLang MHC support required")
@pytest.mark.parametrize("entry", ["fused", "engram"])
def test_deepseek_v41_capture_previous_aux(entry, monkeypatch, default_vllm_config):
    """Read the aux hidden state back out of the seam that already computed it.

    The draft model's input is the mean over hc streams of the previous
    layer's post. That post now runs inside this layer's fused pre, so the
    captured value must equal a standalone `mhc_post_tilelang` on the same
    inputs -- and Engram must not be folded into it, since the injection
    happens after the aux consumers read the stream.
    """
    set_random_seed(0)
    decoder = DeepseekV41DecoderLayer.__new__(DeepseekV41DecoderLayer)
    nn.Module.__init__(decoder)
    decoder.hc_mult = 4
    decoder.hc_sinkhorn_iters = 20
    decoder.hc_eps = 1e-6
    decoder.rms_norm_eps = 1e-6
    decoder.hc_post_alpha = 2.0
    decoder.use_sequence_parallel = False
    decoder.fuse_mhc_all_reduce = False
    decoder.hc_attn_boundary_weight = decoder.hc_ffn_boundary_weight = None
    decoder.mhc_stream = None
    decoder.engram = None
    from vllm.model_executor.layers.layernorm import RMSNorm

    decoder.attn_norm = decoder.ffn_norm = RMSNorm(5120, 1e-6).to(
        device=DEVICE, dtype=torch.bfloat16
    )
    decoder.attn = lambda positions, x, _: x * 0.5
    decoder.ffn = lambda x, input_ids, mega_gate_metadata=None: x * 0.25
    with torch.device(DEVICE):
        decoder.hc_attn_fn = torch.randn(24, 20480) * 0.02
        decoder.hc_ffn_fn = torch.randn(24, 20480) * 0.02
        decoder.hc_attn_scale = decoder.hc_ffn_scale = torch.ones(3)
        decoder.hc_attn_base = torch.randn(24)
        decoder.hc_ffn_base = torch.randn(24)
        x = torch.randn(3, 5120, dtype=torch.bfloat16)
        kwargs = dict(
            pre_mix=torch.rand(3, 4),
            residual=torch.randn(3, 4, 5120, dtype=torch.bfloat16),
            post_mix=torch.rand(3, 4, 1),
            res_mix=torch.rand(3, 4, 4),
        )
        if entry == "engram":

            class FakeEngram(nn.Module):
                layer_hash_index = 0

                def forward(self, residual, hashes, mask):
                    return residual + 0.125

            decoder.engram = FakeEngram()
            kwargs["engram_hashes"] = torch.zeros(3, 1, 1, dtype=torch.int32)
        positions = torch.arange(3)

    expected = torch.ops.vllm.mhc_post_tilelang(
        x, kwargs["residual"], kwargs["post_mix"], kwargs["res_mix"]
    ).mean(dim=1)
    previous_aux = decoder(x, positions, None, **kwargs, capture_previous_aux=True)[-1]
    torch.testing.assert_close(previous_aux, expected, atol=0, rtol=0)
    assert decoder(x, positions, None, **kwargs)[-1] is None


@pytest.mark.skipif(not HAS_TILELANG_MHC, reason="TileLang MHC support required")
@pytest.mark.parametrize("carried", [False, True])
def test_mhc_pre_delayed_custom_op_supports_compile(carried):
    set_random_seed(0)
    x = torch.randn(2, 4, 5120, dtype=torch.bfloat16, device=DEVICE)
    fn = torch.randn(24, 20480, device=DEVICE) * 0.02
    pre_mix = torch.rand(2, 4, device=DEVICE) if carried else None
    scale = torch.ones(3, device=DEVICE)
    base = torch.zeros(24, device=DEVICE)
    torch.library.opcheck(
        torch.ops.vllm.mhc_pre_delayed_tilelang.default,
        (x, fn, scale, base, 1e-20, 1e-6, 1e-6, 2.0, 20, pre_mix),
    )


@pytest.mark.skipif(not HAS_TILELANG_MHC, reason="TileLang MHC support required")
def _shifted_post_pre_case(num_tokens: int, hidden_size: int):
    """Inputs of `mhc_shifted_post_pre_deep_gemm` and the TileLang reference."""
    hc_mult = 4
    x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=DEVICE)
    residual = torch.randn(
        num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16, device=DEVICE
    )
    previous_mix = torch.rand(num_tokens, hc_mult, device=DEVICE)
    post_mix = torch.rand(num_tokens, hc_mult, 1, device=DEVICE)
    res_mix = torch.rand(num_tokens, hc_mult, hc_mult, device=DEVICE)
    fn = torch.randn(24, hc_mult * hidden_size, device=DEVICE) * 0.01
    scale = torch.randn(3, device=DEVICE) * 0.1
    base = torch.randn(24, device=DEVICE) * 0.1
    norm_weight = torch.empty(
        hidden_size, dtype=torch.bfloat16, device=DEVICE
    ).uniform_(0.9, 1.1)

    expected_residual = (
        mhc_post_tilelang(x, residual, post_mix, res_mix) if num_tokens else residual
    )
    (
        expected_post_mix,
        expected_res_mix,
        expected_y_bf16,
        expected_previous_mix,
    ) = mhc_pre_delayed_tilelang(
        expected_residual,
        fn,
        scale,
        base,
        2e-5,
        3e-4,
        2e-6,
        1.25,
        10,
        pre_mix=previous_mix,
        norm_weight=norm_weight,
        norm_eps=7e-6,
    )
    args = (
        x,
        residual,
        previous_mix,
        post_mix,
        res_mix,
        fn,
        scale,
        base,
        2e-5,
        3e-4,
        1.25,
        2e-6,
        10,
        norm_weight,
        7e-6,
    )
    expected = (
        expected_residual,
        expected_post_mix,
        expected_res_mix,
        expected_y_bf16,
        expected_previous_mix,
    )
    return args, expected


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="DeepGEMM Mega mHC requires SM100-family CUDA",
)
@pytest.mark.parametrize("num_tokens", [0, 1, 17, 128, 1024])
@pytest.mark.parametrize("hidden_size", [5120, 7168])
def test_deep_gemm_mega_mhc_correctness(num_tokens, hidden_size):
    set_random_seed(0)
    if not is_mega_mhc_supported(hidden_size, 4):
        pytest.skip("DeepGEMM Mega mHC is not available")

    args, expected = _shifted_post_pre_case(num_tokens, hidden_size)
    x = args[0]
    actual = mhc_shifted_post_pre_deep_gemm(*args)
    for i, (result, ref) in enumerate(zip(actual, expected, strict=True)):
        # Match the existing mHC BF16 tolerance: post rounding differences
        # can be amplified by cancellation in the carried collapse.
        atol, rtol = (1.6e-2, 1e-2) if i in (0, 3) else (1e-6, 1e-3)
        torch.testing.assert_close(result, ref, atol=atol, rtol=rtol)

    if num_tokens:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            # DeepGEMM initializes barriers per stream before capture.
            mhc_shifted_post_pre_deep_gemm(*args)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = mhc_shifted_post_pre_deep_gemm(*args)
            for multiplier in (0.5, -1.0):
                x.mul_(multiplier)
                graph.replay()
                eager = mhc_shifted_post_pre_deep_gemm(*args)
                for result, ref in zip(captured, eager, strict=True):
                    torch.testing.assert_close(result, ref, atol=0, rtol=0)
        torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.skipif(not HAS_TILELANG_MHC, reason="TileLang MHC support required")
@pytest.mark.parametrize("num_tokens", [1, 17, 98, 128, 196, 197, 252, 336])
def test_mhc_boundary_correctness(num_tokens):
    if mhc_boundary_weight(5120, 4, torch.device(DEVICE)) is None:
        pytest.skip("The CuTe DSL mHC boundary needs SM90 or SM100 and CuTe DSL")
    set_random_seed(0)
    from vllm.models.deepseek_v41.nvidia.ops.mhc_boundary import (
        boundary_layout,
        mhc_shifted_post_pre_boundary,
        prepare_boundary_weight,
    )

    if num_tokens > boundary_layout(5120).max_tokens:
        pytest.skip("More tokens than one wave of this device's clusters takes")
    args, expected = _shifted_post_pre_case(num_tokens, 5120)
    boundary_args = list(args)
    boundary_args[5] = prepare_boundary_weight(args[5])
    actual = mhc_shifted_post_pre_boundary(*boundary_args)
    assert actual is not None
    for i, (result, ref) in enumerate(zip(actual, expected, strict=True)):
        atol, rtol = (1.6e-2, 1e-2) if i in (0, 3) else (1e-6, 1e-3)
        torch.testing.assert_close(result, ref, atol=atol, rtol=rtol)


@pytest.mark.skipif(not HAS_TILELANG_MHC, reason="TileLang MHC support required")
def test_mhc_boundary_warmup_enables_capture():
    hidden, num_tokens = 5120, 29
    if mhc_boundary_weight(hidden, 4, torch.device(DEVICE)) is None:
        pytest.skip("The CuTe DSL mHC boundary needs SM90 or SM100 and CuTe DSL")
    from vllm.models.deepseek_v41.nvidia.ops.mhc_boundary import (
        mhc_shifted_post_pre_boundary,
        prepare_boundary_weight,
        warmup_mhc_boundary,
    )

    set_random_seed(0)
    args, _ = _shifted_post_pre_case(num_tokens, hidden)
    boundary_args = list(args)
    boundary_args[5] = prepare_boundary_weight(args[5])
    warmup_mhc_boundary(hidden, args[12], [1, num_tokens, 512])

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = mhc_shifted_post_pre_boundary(*boundary_args)
    assert captured is not None
    graph.replay()

    eager = mhc_shifted_post_pre_boundary(*boundary_args)
    assert eager is not None
    for actual, expected in zip(captured, eager, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "sm90,sixteen,expected",
    [
        # SM100 keeps its GB300 layout.
        (False, 0, (16, 24, 14)),
        # H100 launches 16-CTA clusters of this CTA.
        (True, 10, (16, 24, 10)),
        # An H20 launches clusters of at most 12 CTAs and takes 8-CTA ones.
        (True, 0, (8, 12, 15)),
    ],
)
def test_mhc_boundary_layout(monkeypatch, sm90, sixteen, expected):
    """The cluster shape per device, with two CTAs' shared memory fitting an SM."""
    pytest.importorskip("cutlass")
    from vllm.models.deepseek_v41.nvidia.ops import mhc_boundary

    queried = []

    def clusters(cluster, smem_bytes):
        queried.append(smem_bytes)
        return sixteen if cluster == 16 else 15

    monkeypatch.setattr(
        mhc_boundary,
        "current_platform",
        SimpleNamespace(is_device_capability=lambda capability: sm90),
    )
    monkeypatch.setattr(mhc_boundary, "_co_resident_clusters", clusters)
    mhc_boundary.boundary_layout.cache_clear()
    try:
        layout = mhc_boundary.boundary_layout(5120)
    finally:
        mhc_boundary.boundary_layout.cache_clear()
    assert layout is not None
    assert (layout.cluster, layout.tile, layout.clusters) == expected
    assert layout.max_tokens == expected[1] * expected[2]
    # Two CTAs and their 1 KB reservations fit an SM's 228 KB.
    assert all(smem <= 113 * 1024 for smem in queried)


@pytest.mark.skipif(
    not HAS_TILELANG_MHC or not current_platform.is_device_capability(90),
    reason="SM90 TileLang mHC required",
)
def test_mhc_shifted_post_pre_takes_the_boundary_on_sm90(monkeypatch):
    """SM90 has no DeepGEMM Mega mHC: decode-size boundaries take the CuTe DSL kernel
    and larger ones the TileLang kernels, with the same outputs."""
    if mhc_boundary_weight(5120, 4, torch.device(DEVICE)) is None:
        pytest.skip("The CuTe DSL mHC boundary needs CuTe DSL")
    from vllm.models.deepseek_v41.nvidia.ops import mhc
    from vllm.models.deepseek_v41.nvidia.ops.mhc_boundary import (
        boundary_layout,
        prepare_boundary_weight,
    )

    boundary = mhc._mhc_shifted_post_pre_boundary()
    ran = []

    def spy(*args):
        outputs = boundary(*args)
        ran.append(outputs is not None)
        return outputs

    monkeypatch.setattr(mhc, "_mhc_shifted_post_pre_boundary", lambda: spy)
    set_random_seed(0)
    for num_tokens in (1, boundary_layout(5120).max_tokens + 1):
        args, expected = _shifted_post_pre_case(num_tokens, 5120)
        x, residual, pre, post, comb, fn, scale, base = args[:8]
        rms_eps, pre_eps, post_mult, sinkhorn_eps, iters, norm_w, norm_eps = args[8:]
        actual = mhc.mhc_shifted_post_pre(
            x,
            residual,
            post,
            comb,
            fn,
            scale,
            base,
            rms_eps,
            pre_eps,
            sinkhorn_eps,
            post_mult,
            iters,
            pre_mix=pre,
            norm_weight=norm_w,
            norm_eps=norm_eps,
            boundary_weight=prepare_boundary_weight(fn),
        )
        for i, (result, ref) in enumerate(zip(actual[:5], expected, strict=True)):
            atol, rtol = (1.6e-2, 1e-2) if i in (0, 3) else (1e-6, 1e-3)
            torch.testing.assert_close(result, ref, atol=atol, rtol=rtol)
    assert ran == [True, False]


def sinkhorn_normalize_ref(x: torch.Tensor, repeat: int, eps: float) -> torch.Tensor:
    x = x.softmax(-1) + eps
    x = x / (x.sum(-2, keepdim=True) + eps)
    for _ in range(repeat - 1):
        x = x / (x.sum(-1, keepdim=True) + eps)
        x = x / (x.sum(-2, keepdim=True) + eps)
    return x


def mhc_pre_ref(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MHC pre reference kernel from tilelang repo: https://github.com/tile-ai/tilelang/blob/d135bd1cd2d2eee74fbb41dd0a0831a427194c86/examples/deepseek_mhc/example_mhc_pre.py#L303."""
    hc_mult = residual.shape[-2]

    residual_flat = residual.flatten(-2, -1).float()
    sqrsum = residual_flat.square().sum(-1)
    mixes = (
        residual_flat @ fn.T * (sqrsum.unsqueeze(-1) / fn.shape[-1] + rms_eps).rsqrt()
    )

    hc_scale = torch.cat(
        [
            hc_scale[0].expand(hc_mult),
            hc_scale[1].expand(hc_mult),
            hc_scale[2].expand(hc_mult * hc_mult),
        ],
    )
    mixes = mixes * hc_scale + hc_base

    pre_mix = mixes[:, :hc_mult].sigmoid().unsqueeze(-1) + hc_pre_eps
    post_mix = (
        mixes[:, hc_mult : 2 * hc_mult].sigmoid() * hc_post_mult_value
    ).unsqueeze(-1)
    res_mix = mixes[:, 2 * hc_mult :].view(-1, hc_mult, hc_mult)

    res_mix = sinkhorn_normalize_ref(
        res_mix, repeat=sinkhorn_repeat, eps=hc_sinkhorn_eps
    )

    layer_input = (residual * pre_mix).sum(-2).bfloat16()

    return post_mix, res_mix, layer_input


def mhc_post_ref(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> torch.Tensor:
    """MHC post reference kernel from tilelang repo: https://github.com/tile-ai/tilelang/blob/d135bd1cd2d2eee74fbb41dd0a0831a427194c86/examples/deepseek_mhc/example_mhc_post.py#L68."""
    term2 = torch.bmm(comb_res_mix.mT, residual.float())
    return (x.float().unsqueeze(-2) * post_layer_mix + term2).bfloat16()


def hc_head_ref(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
) -> torch.Tensor:
    residual_flat = residual.flatten(-2).float()
    residual_norm = residual_flat * torch.rsqrt(
        residual_flat.square().mean(dim=-1, keepdim=True) + rms_eps
    )
    pre_mix = torch.nn.functional.linear(residual_norm, fn)
    pre_mix = torch.sigmoid(pre_mix * hc_scale + hc_base) + hc_eps
    return torch.sum(pre_mix.unsqueeze(-1) * residual.float(), dim=-2).bfloat16()


@pytest.mark.skipif(
    not HAS_TILELANG_MHC,
    reason="TileLang MHC support required",
)
@pytest.mark.parametrize("num_tokens", [1, 4, 8, 128])
@pytest.mark.parametrize("hidden_size", [4096, 7168])
@pytest.mark.parametrize("hc_mult", [4])
@pytest.mark.parametrize("fused_norm", [False, True])
def test_mhc_pre_tilelang(num_tokens, hidden_size, hc_mult, fused_norm):
    torch.set_default_device(DEVICE)
    set_random_seed(0)

    residual = torch.randn((num_tokens, hc_mult, hidden_size), dtype=torch.bfloat16)
    hc_mult2 = hc_mult * hc_mult
    hc_mult3 = 2 * hc_mult + hc_mult2
    fn = (
        torch.randn((hc_mult3, hc_mult, hidden_size), dtype=torch.float)
        * 1e-4
        * (1 + torch.arange(hc_mult).mul(0.01).view(1, -1, 1))
    ).flatten(1, 2)
    hc_scale = torch.randn((3,), dtype=torch.float) * 0.1
    hc_base = torch.randn((hc_mult3,), dtype=torch.float) * 0.1

    hc_sinkhorn_eps = hc_pre_eps = rms_eps = 1e-6
    sinkhorn_repeat = 20
    hc_post_alpha = 1.0

    ref = mhc_pre_ref(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_alpha,
        sinkhorn_repeat,
    )
    norm_kwargs = {}
    if fused_norm:
        # Non-shifted mHC must still use its freshly computed pre-mix.
        weight = torch.ones(hidden_size, dtype=torch.bfloat16)
        norm_kwargs = dict(norm_weight=weight, norm_eps=rms_eps)
        ref = (*ref[:2], F.rms_norm(ref[2], (hidden_size,), weight, rms_eps))
    out = torch.ops.vllm.mhc_pre_tilelang(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_alpha,
        sinkhorn_repeat,
        **norm_kwargs,
    )

    for actual, expected in zip(out, ref, strict=True):
        torch.testing.assert_close(actual, expected, atol=5e-2, rtol=1e-2)


def _torch_hc_prenorm_gemm(
    x: torch.Tensor,
    fn: torch.Tensor,
    out: torch.Tensor,
    sqrsum: torch.Tensor,
) -> None:
    assert out.shape[0] == 1
    assert sqrsum.shape[0] == 1
    x_float = x.float()
    out[0].copy_(x_float @ fn.t())
    sqrsum[0].copy_(x_float.square().sum(dim=-1))


@pytest.mark.skipif(
    not HAS_TILELANG_MHC,
    reason="TileLang MHC support required",
)
@pytest.mark.parametrize(
    ("num_tokens", "hidden_size"),
    [
        (1, 1280),
        (512, 1280),
        (2048, 1280),
        (1, 4096),
        (64, 4096),
        (512, 4096),
        (2048, 4096),
        (1, 7168),
        (64, 7168),
        (512, 7168),
        (2048, 7168),
    ],
)
def test_hc_prenorm_gemm_tilelang(num_tokens, hidden_size):
    torch.set_default_device(DEVICE)
    set_random_seed(0)

    hc_mult = 4
    hc_mult3 = 2 * hc_mult + hc_mult * hc_mult
    x = torch.randn((num_tokens, hc_mult * hidden_size), dtype=torch.bfloat16)
    fn = torch.randn((hc_mult3, hc_mult * hidden_size), dtype=torch.float32) * 1e-4
    out_ref = torch.empty((1, num_tokens, hc_mult3), dtype=torch.float32)
    sqrsum_ref = torch.empty((1, num_tokens), dtype=torch.float32)
    out = torch.empty_like(out_ref)
    sqrsum = torch.empty_like(sqrsum_ref)

    _torch_hc_prenorm_gemm(x, fn, out_ref, sqrsum_ref)
    _HC_PRENORM_GEMM_TILELANG_KERNEL(
        x,
        fn,
        out,
        sqrsum,
        hidden_size,
        hc_mult,
    )

    torch.testing.assert_close(out, out_ref, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(sqrsum, sqrsum_ref, atol=1e-2, rtol=1e-6)


@pytest.mark.skipif(
    not HAS_TILELANG_MHC,
    reason="TileLang MHC support required",
)
@pytest.mark.parametrize("num_tokens", [1, 4, 8, 128])
@pytest.mark.parametrize("hidden_size", [4096, 7168])
@pytest.mark.parametrize("hc_mult", [4])
def test_mhc_post_tilelang(num_tokens, hidden_size, hc_mult):
    torch.set_default_device(DEVICE)
    set_random_seed(0)

    x = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16)
    residual = torch.randn((num_tokens, hc_mult, hidden_size), dtype=torch.bfloat16)
    post_layer_mix = torch.randn((num_tokens, hc_mult, 1), dtype=torch.float32)
    comb_res_mix = torch.randn((num_tokens, hc_mult, hc_mult), dtype=torch.float32)

    ref = mhc_post_ref(x, residual, post_layer_mix, comb_res_mix)
    out = torch.ops.vllm.mhc_post_tilelang(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
    )

    torch.testing.assert_close(out, ref, atol=5e-2, rtol=1e-2)


@pytest.mark.skipif(
    not (current_platform.is_rocm() and HAS_AITER_MHC),
    reason="ROCm AITER MHC support required",
)
@pytest.mark.parametrize("num_tokens", [1, 5, 160, 640])
def test_mhc_post_rocm_aiter(num_tokens):
    """`MHCPostOp`'s ROCm path, which the DeepSeek-V4.1 DSpark draft also takes for
    its last post-mix, at the draft's row counts (5 rows per request)."""
    torch.set_default_device(DEVICE)
    set_random_seed(0)
    hidden_size, hc_mult = 5120, 4

    x = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16)
    residual = torch.randn((num_tokens, hc_mult, hidden_size), dtype=torch.bfloat16)
    post_layer_mix = torch.randn((num_tokens, hc_mult, 1), dtype=torch.float32)
    comb_res_mix = torch.randn((num_tokens, hc_mult, hc_mult), dtype=torch.float32)

    ref = mhc_post_ref(x, residual, post_layer_mix, comb_res_mix)
    out = torch.ops.vllm.mhc_post_aiter(x, residual, post_layer_mix, comb_res_mix)

    torch.testing.assert_close(out, ref, atol=1e-3, rtol=2**-7)


@pytest.mark.skipif(
    not HAS_TILELANG_MHC,
    reason="TileLang MHC support required",
)
@pytest.mark.parametrize("num_tokens", [1, 4, 8, 128])
@pytest.mark.parametrize("hidden_size", [4096, 7168])
@pytest.mark.parametrize("hc_mult", [4])
def test_mhc_fused_post_pre(num_tokens, hidden_size, hc_mult):
    torch.set_default_device(DEVICE)
    set_random_seed(0)

    x = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16)
    residual = torch.randn((num_tokens, hc_mult, hidden_size), dtype=torch.bfloat16)
    post_layer_mix = torch.randn((num_tokens, hc_mult, 1), dtype=torch.float32)
    comb_res_mix = torch.randn((num_tokens, hc_mult, hc_mult), dtype=torch.float32)

    hc_mult2 = hc_mult * hc_mult
    hc_mult3 = hc_mult * 2 + hc_mult2
    fn = (
        torch.randn((hc_mult3, hc_mult, hidden_size), dtype=torch.float)
        * 1e-4
        * (1 + torch.arange(hc_mult).mul(0.01).view(1, -1, 1))
    ).flatten(1, 2)
    hc_scale = torch.randn((3,), dtype=torch.float) * 0.1
    hc_base = torch.randn((hc_mult3,), dtype=torch.float) * 0.1

    hc_sinkhorn_eps = hc_pre_eps = rms_eps = 1e-6
    sinkhorn_repeat = 20
    hc_post_alpha = 1.0

    def run_ref():
        residual_ref = mhc_post_ref(x, residual, post_layer_mix, comb_res_mix)
        post_mix_ref, res_mix_ref, layer_input_ref = mhc_pre_ref(
            residual_ref,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_alpha,
            sinkhorn_repeat,
        )
        return residual_ref, post_mix_ref, res_mix_ref, layer_input_ref

    residual_ref, post_mix_ref, res_mix_ref, layer_input_ref = run_ref()

    residual, post_mix, res_mix, x = torch.ops.vllm.mhc_fused_post_pre_tilelang(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_alpha,
        sinkhorn_repeat,
    )

    torch.testing.assert_close(residual, residual_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(post_mix, post_mix_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(res_mix, res_mix_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(x, layer_input_ref, atol=1e-2, rtol=1e-2)


def _mhc_fused_post_pre_inputs(
    num_tokens: int, hidden_size: int, hc_mult: int = 4
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        float,
        float,
        float,
        float,
        int,
    ],
    torch.Tensor,
]:
    hc_mult3 = hc_mult * 2 + hc_mult * hc_mult
    x = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16)
    residual = torch.randn((num_tokens, hc_mult, hidden_size), dtype=torch.bfloat16)
    mixes = (
        torch.randn((num_tokens, hc_mult, 1), dtype=torch.float32),
        torch.randn((num_tokens, hc_mult, hc_mult), dtype=torch.float32),
        torch.randn((hc_mult3, hc_mult * hidden_size), dtype=torch.float32) * 1e-4,
        torch.randn((3,), dtype=torch.float32) * 0.1,
        torch.randn((hc_mult3,), dtype=torch.float32) * 0.1,
        1e-6,
        1e-6,
        1e-6,
        1.0,
        20,
    )
    norm_weight = torch.randn(hidden_size, dtype=torch.bfloat16)
    return x, residual, mixes, norm_weight


@pytest.mark.skipif(not HAS_TILELANG_MHC, reason="TileLang MHC support required")
@pytest.mark.parametrize("num_tokens", [8, 33, 1024])
@pytest.mark.parametrize("hidden_size", [4096, 7168])
def test_mhc_fused_post_pre_reuse_residual_is_exact(num_tokens, hidden_size):
    """Writing the next residual into the dead input residual changes no
    output, and the unfused path then allocates no new residual."""
    torch.set_default_device(DEVICE)
    set_random_seed(0)
    x, residual, mixes, norm_weight = _mhc_fused_post_pre_inputs(
        num_tokens, hidden_size
    )

    untouched = residual.clone()
    expected = mhc_fused_post_pre_tilelang(x, residual, *mixes, norm_weight=norm_weight)
    assert torch.equal(residual, untouched)

    actual = mhc_fused_post_pre_tilelang_reuse_residual(
        x, residual, *mixes, norm_weight=norm_weight
    )
    for got, want in zip(actual, expected):
        assert torch.equal(got, want)
    unfused = mhc_fused_post_pre_split_config(num_tokens, hidden_size, 4) is None
    assert (actual[0].data_ptr() == residual.data_ptr()) == unfused


def _rocm_mhc_inputs(num_tokens=2, hidden_size=256, hc_mult=4):
    residual = torch.randn(
        (num_tokens, hc_mult, hidden_size), dtype=torch.bfloat16, device=DEVICE
    )
    hc_mult3 = 2 * hc_mult + hc_mult * hc_mult
    fn = (
        torch.randn(
            (hc_mult3, hc_mult * hidden_size), dtype=torch.float32, device=DEVICE
        )
        * 1e-4
    )
    hc_scale = torch.randn((3,), dtype=torch.float32, device=DEVICE) * 0.1
    hc_base = torch.randn((hc_mult3,), dtype=torch.float32, device=DEVICE) * 0.1
    norm_weight = torch.randn(hidden_size, dtype=torch.bfloat16, device=DEVICE)
    return residual, fn, hc_scale, hc_base, norm_weight


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm required")
def test_mhc_pre_rocm_fallback_applies_norm(monkeypatch, default_vllm_config):
    set_random_seed(0)
    residual, fn, hc_scale, hc_base, norm_weight = _rocm_mhc_inputs()
    rms_eps = hc_pre_eps = hc_sinkhorn_eps = norm_eps = 1e-6
    sinkhorn_repeat = 20
    hc_post_alpha = 1.0
    ref = mhc_pre_ref(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_alpha,
        sinkhorn_repeat,
    )
    expected_layer_input = F.rms_norm(
        ref[2], (ref[2].shape[-1],), norm_weight, norm_eps
    )
    monkeypatch.setattr(mhc_layers, "HAS_AITER_MHC", True)
    monkeypatch.setattr(mhc_layers, "HAS_TILELANG_MHC", False)
    op = MHCPreOp()
    op._aiter_supports_norm = False

    out = op.forward_hip(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_alpha,
        sinkhorn_repeat,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )

    torch.testing.assert_close(out[0], ref[0])
    torch.testing.assert_close(out[1], ref[1])
    torch.testing.assert_close(out[2], expected_layer_input)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm required")
def test_mhc_fused_rocm_fallback_applies_norm(monkeypatch, default_vllm_config):
    set_random_seed(0)
    residual, fn, hc_scale, hc_base, norm_weight = _rocm_mhc_inputs()
    x = torch.randn((2, 256), dtype=torch.bfloat16, device=DEVICE)
    post_layer_mix = torch.randn((2, 4, 1), dtype=torch.float32, device=DEVICE)
    comb_res_mix = torch.randn((2, 4, 4), dtype=torch.float32, device=DEVICE)
    rms_eps = hc_pre_eps = hc_sinkhorn_eps = norm_eps = 1e-6
    sinkhorn_repeat = 20
    hc_post_alpha = 1.0
    residual_ref = mhc_post_ref(x, residual, post_layer_mix, comb_res_mix)
    pre_ref = mhc_pre_ref(
        residual_ref,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_alpha,
        sinkhorn_repeat,
    )
    expected_layer_input = F.rms_norm(
        pre_ref[2], (pre_ref[2].shape[-1],), norm_weight, norm_eps
    )
    monkeypatch.setattr(mhc_layers, "HAS_TILELANG_MHC", False)
    op = MHCFusedPostPreOp()
    op._use_aiter = False

    out = op.forward_hip(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_alpha,
        sinkhorn_repeat,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )

    torch.testing.assert_close(out[0], residual_ref)
    torch.testing.assert_close(out[1], pre_ref[0])
    torch.testing.assert_close(out[2], pre_ref[1])
    torch.testing.assert_close(out[3], expected_layer_input)


@pytest.mark.skipif(
    not (current_platform.is_rocm() and HAS_AITER_MHC),
    reason="AITER mHC required",
)
@pytest.mark.parametrize("num_tokens", [1, 2, 7, 128, 1024])
@pytest.mark.parametrize("carried", [False, True])
def test_mhc_pre_delayed_rocm_aiter(num_tokens, carried):
    """AITER must reproduce the delayed reference on both seam variants.

    `num_tokens` spans the split-k choices AITER makes for the projection,
    since the pre-mix is recovered from that unreduced output.
    """
    set_random_seed(0)
    hc_mult, hidden_size = 4, 5120
    residual, fn, hc_scale, hc_base, _ = _rocm_mhc_inputs(
        num_tokens=num_tokens, hidden_size=hidden_size, hc_mult=hc_mult
    )
    pre_mix = (
        torch.rand(num_tokens, hc_mult, dtype=torch.float32, device=DEVICE) + 0.5
        if carried
        else None
    )
    rms_eps = hc_pre_eps = hc_sinkhorn_eps = 1e-6
    args = (
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        1.0,
        20,
    )

    expected = mhc_pre_delayed_torch(*args, pre_mix=pre_mix)
    residual_out, *actual = object.__new__(MHCPreDelayedOp).forward_hip(
        *args, pre_mix=pre_mix
    )

    # No post was requested, so the residual comes straight back.
    assert residual_out is residual
    for i in (0, 1, 3):
        torch.testing.assert_close(actual[i], expected[i], atol=1e-4, rtol=1e-3)
    # The collapse is the same FP32 multiply-and-sum in both paths.
    torch.testing.assert_close(actual[2], expected[2], atol=0, rtol=0)


@pytest.mark.skipif(
    not (current_platform.is_rocm() and HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM),
    reason="AITER fused delayed-seam kernel required (gfx950)",
)
@pytest.mark.parametrize("num_tokens", [1, 2, 7, 128, 1024])
@pytest.mark.parametrize("seam", ["post", "no_post", "identity_pre"])
def test_mhc_pre_delayed_rocm_aiter_fused_rms_norm(num_tokens, seam):
    """One fused kernel must match the whole reference seam: the post block
    (the previous seam's post/comb gates fold `sublayer_out` into the
    streams), the delayed pre block (projection + Sinkhorn producing the next
    seam's post/comb/pre gates, plus the collapse with the carried pre-mix),
    and the RMSNorm folded onto the collapse.

    `num_tokens` spans the kernel's split-K config buckets. `seam` covers
    the three call shapes the model makes: a regular seam (post folded in), an
    Engram seam (post already applied), and the draft entry seam
    (`pre_mix=None` = identity pre-mix).
    """
    set_random_seed(0)
    hc_mult, hidden_size = 4, 5120
    residual, fn, hc_scale, hc_base, norm_weight = _rocm_mhc_inputs(
        num_tokens=num_tokens, hidden_size=hidden_size, hc_mult=hc_mult
    )
    rms_eps = hc_pre_eps = hc_sinkhorn_eps = norm_eps = 1e-6
    args = (
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        1.0,
        20,
    )

    pre_mix = (
        None
        if seam == "identity_pre"
        else torch.rand(num_tokens, hc_mult, dtype=torch.float32, device=DEVICE) + 0.5
    )
    post_kwargs = {}
    residual_ref = residual
    if seam == "post":
        sublayer_out = torch.randn(
            num_tokens, hidden_size, dtype=torch.bfloat16, device=DEVICE
        )
        post_layer_mix = 2 * torch.rand(
            num_tokens, hc_mult, 1, dtype=torch.float32, device=DEVICE
        )
        comb_res_mix = torch.softmax(
            torch.randn(num_tokens, hc_mult, hc_mult, device=DEVICE), dim=-1
        )
        post_kwargs = dict(
            sublayer_out=sublayer_out,
            post_layer_mix=post_layer_mix,
            comb_res_mix=comb_res_mix,
        )
        residual_ref = mhc_post_torch(
            sublayer_out, residual, post_layer_mix, comb_res_mix
        )

    expected = mhc_pre_delayed_torch(residual_ref, *args[1:], pre_mix=pre_mix)
    expected_layer_input = F.rms_norm(
        expected[2], (hidden_size,), norm_weight, norm_eps
    )

    residual_out, *actual = object.__new__(MHCPreDelayedOp).forward_hip(
        *args,
        pre_mix=pre_mix,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        **post_kwargs,
    )

    if seam == "post":
        torch.testing.assert_close(residual_out, residual_ref)
    else:
        # No post was requested, so the residual comes straight back.
        assert residual_out is residual
    # Gates: post_mix, comb_mix, next_pre_mix (bf16 MFMA vs the fp32 reference).
    for i in (0, 1, 3):
        torch.testing.assert_close(actual[i], expected[i], atol=5e-4, rtol=1e-3)
    # The collapse is bf16 and the kernel projects the once-rounded R', so
    # near-zero values need an absolute tolerance (same bound as aiter's UT).
    torch.testing.assert_close(actual[2], expected_layer_input, atol=2e-2, rtol=1e-2)


def _on_cdna4() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import get_cdna_version

    return get_cdna_version() == 4


def _on_cdna3() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import get_cdna_version

    return get_cdna_version() == 3


requires_rocm_mhc_overlap = pytest.mark.skipif(
    not (_on_cdna4() and HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM),
    reason="gfx950 with AITER's fused delayed-seam kernel required",
)


def _stub_sublayers(decoder, attn, ffn):
    """Stand plain callables in for the decoder's attention and FFN. Neither
    has a first GEMM that reads the seam's MXFP8 layer input."""
    attn.fused_wqa_wkv = nn.Identity()
    ffn.use_mega_moe, ffn.shared_experts = False, None
    decoder.attn, decoder.ffn = attn, ffn
    decoder.attn_seam_mxfp8 = decoder.ffn_seam_mxfp8 = False


def _mega_mhc_inputs(num_tokens, hidden_size=5120):
    residual, fn, _, hc_base, norm_weight = _rocm_mhc_inputs(
        num_tokens=num_tokens, hidden_size=hidden_size, hc_mult=4
    )
    # Gate logits of order one, so the projection rather than hc_base sets them.
    hc_scale = torch.tensor([0.7, 1.3, 0.9], device=DEVICE)
    return residual, fn * 100, hc_scale, hc_base, norm_weight


def _mega_mhc_seam_kwargs(num_tokens, hidden_size, seam, norm_weight):
    kwargs = dict(
        pre_mix=None
        if seam == "identity_pre"
        else torch.rand(num_tokens, 4, device=DEVICE) + 0.5,
        norm_weight=norm_weight,
        norm_eps=1e-6,
    )
    if seam == "post":
        kwargs.update(
            sublayer_out=torch.randn(
                num_tokens, hidden_size, dtype=torch.bfloat16, device=DEVICE
            ),
            post_layer_mix=2 * torch.rand(num_tokens, 4, 1, device=DEVICE),
            comb_res_mix=torch.softmax(
                torch.randn(num_tokens, 4, 4, device=DEVICE), dim=-1
            ),
        )
    return kwargs


def _mhc_fused_seam_fp64(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    pre_mix=None,
    norm_weight=None,
    norm_eps=1e-6,
    sublayer_out=None,
    post_layer_mix=None,
    comb_res_mix=None,
):
    """The fused delayed seam in float64, rounded to bf16 where the kernels
    round: the new residual, the collapse and the normed layer input."""
    f64, n = torch.float64, residual.shape[1]
    if sublayer_out is not None:
        residual = (
            torch.einsum("tij,tih->tjh", comb_res_mix.to(f64), residual.to(f64))
            + post_layer_mix.to(f64) * sublayer_out.to(f64).unsqueeze(1)
        ).to(torch.bfloat16)
    x = residual.flatten(1).to(f64)
    mixes = x @ fn.to(f64).t() * torch.rsqrt(x.square().mean(-1, True) + rms_eps)
    scale, base = hc_scale.to(f64), hc_base.to(f64)
    pre = torch.sigmoid(mixes[:, :n] * scale[0] + base[:n]) + hc_pre_eps
    post = (
        torch.sigmoid(mixes[:, n : 2 * n] * scale[1] + base[n : 2 * n])
        * hc_post_mult_value
    )
    comb = mixes[:, 2 * n :] * scale[2] + base[2 * n :]
    comb = sinkhorn_normalize_ref(comb.view(-1, n, n), sinkhorn_repeat, hc_sinkhorn_eps)
    collapse = (
        residual[:, 0]
        if pre_mix is None
        else (pre_mix.to(f64).unsqueeze(-1) * residual.to(f64)).sum(1)
    ).to(torch.bfloat16)
    layer_input = F.rms_norm(
        collapse.to(f64), collapse.shape[-1:], norm_weight.to(f64), norm_eps
    ).to(torch.bfloat16)
    return residual, post.unsqueeze(-1), comb, layer_input, pre


def _rel_err(actual, expected):
    return float(
        (actual.double() - expected.double()).norm() / expected.double().norm()
    )


def _check_mhc_seam_gates_and_input(actual, expected):
    # The bounds the Triton seam is held to in
    # test_mhc_pre_delayed_rocm_aiter_fused_rms_norm.
    for i in (1, 2, 4):
        torch.testing.assert_close(
            actual[i], expected[i], atol=5e-4, rtol=1e-3, check_dtype=False
        )
    torch.testing.assert_close(actual[3], expected[3], atol=2e-2, rtol=1e-2)


@requires_rocm_mhc_overlap
@pytest.mark.parametrize("num_tokens", [1, 2, 7, 48, 128, 129, 1024, 4096])
@pytest.mark.parametrize("seam", ["post", "no_post", "identity_pre"])
def test_mhc_pre_delayed_rocm_aiter_mega(num_tokens, seam):
    """Mega-MHC computes every output of the fused seam at least as accurately
    as the Triton seam it replaces, against a float64 reference that rounds to
    bf16 where the kernels do. `num_tokens` spans its decode, split-K and
    single-split kernels; `seam` the three call shapes of
    `test_mhc_pre_delayed_rocm_aiter_fused_rms_norm`."""
    from vllm._aiter_ops import rocm_aiter_ops

    set_random_seed(0)
    hidden_size = 5120
    residual, fn, hc_scale, hc_base, norm_weight = _mega_mhc_inputs(num_tokens)
    args = (residual, fn, hc_scale, hc_base, 1e-6, 1e-6, 1e-6, 2.0, 20)
    kwargs = _mega_mhc_seam_kwargs(num_tokens, hidden_size, seam, norm_weight)
    op = object.__new__(MHCPreDelayedOp)
    mega = op.forward_hip(
        *args, **kwargs, fn_packed=rocm_aiter_ops.mega_mhc_pack_fn(fn)
    )
    triton = op.forward_hip(*args, **kwargs)
    expected = _mhc_fused_seam_fp64(*args, **kwargs)

    if seam == "post":
        # One bf16 rounding of a five-term fp32 sum: within one bf16 ulp of the
        # rounded exact sum, plus the fp32 error of any summation order.
        post, comb = kwargs["post_layer_mix"], kwargs["comb_res_mix"]
        terms = post * kwargs["sublayer_out"].float().abs().unsqueeze(1)
        terms += torch.einsum("tij,tih->tjh", comb, residual.float().abs())
        magnitude = torch.maximum(mega[0].float().abs(), expected[0].float().abs())
        ulp = torch.ldexp(torch.ones_like(magnitude), torch.frexp(magnitude)[1] - 8)
        error = (mega[0].float() - expected[0].float()).abs()
        assert (error <= ulp + 8 * 2**-24 * terms).all()
    else:
        assert mega[0] is residual
    _check_mhc_seam_gates_and_input(mega, expected)
    # Floors: the fp32 noise of the gates and a fraction of a bf16 ulp.
    for i, floor in ((0, 2**-12), (1, 2**-16), (2, 2**-16), (3, 2**-12), (4, 2**-16)):
        assert _rel_err(mega[i], expected[i]) <= (
            2 * _rel_err(triton[i], expected[i]) + floor
        ), f"output {i}"


@requires_rocm_mhc_overlap
def test_deepseek_v41_rocm_mega_mhc_loads_under_bf16_default_dtype():
    """The loader post-processes weights with the model's dtype, bf16, as the
    default dtype. Packing fn and preparing the side stream's Mega-MHC scratch
    must still hand AITER fp32 weights."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.models.deepseek_v41.amd.mhc import MHCOverlapStream
    from vllm.models.deepseek_v41.amd.model import DeepseekV4DecoderLayer

    set_random_seed(0)
    hidden_size = 5120
    _, fn, *_ = _mega_mhc_inputs(1, hidden_size)
    layer = DeepseekV4DecoderLayer.__new__(DeepseekV4DecoderLayer)
    nn.Module.__init__(layer)
    layer.mono = None
    layer.use_mega_mhc = True
    layer.use_sequence_parallel = False
    layer.hidden_size = hidden_size
    _stub_sublayers(layer, lambda x: x, lambda x: x)
    layer.hc_attn_fn = nn.Parameter(fn.clone(), requires_grad=False)
    layer.hc_ffn_fn = nn.Parameter(fn.clone(), requires_grad=False)
    layer.hc_attn_fn_packed = layer.hc_ffn_fn_packed = None
    layer.mhc_seam = None
    layer.mhc_overlap = MHCOverlapStream()
    with set_default_torch_dtype(torch.bfloat16):
        layer.process_weights_after_loading()
    assert layer.mhc_overlap._mega_mhc_ready
    packed = rocm_aiter_ops.mega_mhc_pack_fn(fn)
    for name in ("hc_attn_fn_packed", "hc_ffn_fn_packed"):
        torch.testing.assert_close(getattr(layer, name), packed, atol=0, rtol=0)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm required")
@pytest.mark.parametrize("num_tokens", [1, 7, 128])
def test_mhc_post_collapse_rms_norm_warmup_covers_runtime(num_tokens):
    """Warmup compiles the one variant every runtime token count launches."""
    from vllm.model_executor.kernels.mhc.triton import (
        MHC_POST_COLLAPSE_RMS_NORM_KERNEL,
        _mhc_post_collapse_rms_norm_kernel,
        mhc_post_collapse_rms_norm_triton,
    )

    hc_mult, hidden_size = 4, 5120
    kernel = _mhc_post_collapse_rms_norm_kernel
    kernel_cache = kernel.device_caches[torch.accelerator.current_device_index()][0]
    kernel_cache.clear()
    MHC_POST_COLLAPSE_RMS_NORM_KERNEL.warmup(
        hidden_size=hidden_size, weight_dtype=torch.bfloat16
    )
    assert len(kernel_cache) == 1
    residual, _, _, _, norm_weight = _rocm_mhc_inputs(
        num_tokens=num_tokens, hidden_size=hidden_size, hc_mult=hc_mult
    )
    mhc_post_collapse_rms_norm_triton(
        residual,
        torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=DEVICE),
        torch.rand(num_tokens, hc_mult, 1, device=DEVICE),
        torch.rand(num_tokens, hc_mult, hc_mult, device=DEVICE),
        torch.rand(num_tokens, hc_mult, device=DEVICE),
        norm_weight,
        1e-6,
    )
    assert len(kernel_cache) == 1


@pytest.mark.skipif(
    not (current_platform.is_rocm() and HAS_AITER_MHC),
    reason="AITER mHC required",
)
def test_mhc_pre_mix_warmup_covers_runtime(default_vllm_config):
    """Warmup compiles every variant of the pre-mix kernel a delayed pre launches.

    AITER picks the split-k count from the token count, and Triton specializes
    on the token count's value class, so one token count runs for each pair of
    them this GPU reaches, without a post and with one where the op folds it in.
    """
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.kernels.mhc.triton import _mhc_pre_mix_kernel
    from vllm.model_executor.warmup.jit_warmup_triton_helper import (
        triton_scalar_specialization_rep,
    )
    from vllm.model_executor.warmup.rocm_mhc_pre_mix_warmup import MHC_PRE_MIX_KERNEL

    hc_mult, hidden_size, max_num_tokens = 4, 5120, 8192
    kernel_cache = _mhc_pre_mix_kernel.device_caches[
        torch.accelerator.current_device_index()
    ][0]
    kernel_cache.clear()
    MHC_PRE_MIX_KERNEL.warmup(
        hc_mult=hc_mult, hidden_size=hidden_size, max_num_tokens=max_num_tokens
    )
    num_warmed = len(kernel_cache)
    assert num_warmed
    op = MHCPreDelayedOp()
    seams: dict[tuple[int, int, bool], int] = {}
    for num_tokens in range(1, max_num_tokens + 1):
        for fuse_post in (False, True):
            if fuse_post and (
                rocm_aiter_ops.mhc_fused_post_pre_delayed_prefers_unfused(num_tokens)
            ):
                continue
            splitk = rocm_aiter_ops.mhc_pre_delayed_config(
                num_tokens, hc_mult, hidden_size, fuse_post
            )[0]
            value_class = triton_scalar_specialization_rep(num_tokens)
            seams.setdefault((splitk, value_class, fuse_post), num_tokens)
    for (_, _, fuse_post), num_tokens in seams.items():
        residual, fn, hc_scale, hc_base, _ = _rocm_mhc_inputs(
            num_tokens=num_tokens, hidden_size=hidden_size, hc_mult=hc_mult
        )
        post: dict[str, torch.Tensor] = {}
        if fuse_post:
            post = dict(
                sublayer_out=torch.randn_like(residual[:, 0]),
                post_layer_mix=torch.rand(num_tokens, hc_mult, 1, device=DEVICE),
                comb_res_mix=torch.rand(num_tokens, hc_mult, hc_mult, device=DEVICE),
            )
        mix_args = (fn, hc_scale, hc_base, 1e-6, 1e-6, 1e-6, 1.0, 20)
        op.forward_hip(residual, *mix_args, **post)
    assert len(kernel_cache) == num_warmed


@requires_rocm_mhc_overlap
@pytest.mark.parametrize("num_tokens", [1, 2, 7, 16, 64, 128])
@pytest.mark.parametrize("seam", ["post", "no_post"])
def test_deepseek_v41_rocm_mhc_overlap_matches_fused_seam(
    num_tokens, seam, default_vllm_config
):
    """Moving the gate projection to a side stream keeps the residual and gates
    bit-exact and the layer input within one bf16 ulp, and the layer input is
    usable before the join; also across graph replays. A seam without a post
    block stays serial and still pairs with the caller's join."""
    from vllm.models.deepseek_v41.amd.mhc import (
        MHCOverlapStream,
        mhc_pre_delayed_overlap,
    )

    set_random_seed(0)
    hc_mult, hidden_size = 4, 5120
    residual, fn, hc_scale, hc_base, norm_weight = _rocm_mhc_inputs(
        num_tokens=num_tokens, hidden_size=hidden_size, hc_mult=hc_mult
    )
    sublayer_out = torch.randn(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=DEVICE
    )
    post_layer_mix = 2 * torch.rand(num_tokens, hc_mult, 1, device=DEVICE)
    comb_res_mix = torch.softmax(
        torch.randn(num_tokens, hc_mult, hc_mult, device=DEVICE), dim=-1
    )
    pre_mix = torch.rand(num_tokens, hc_mult, device=DEVICE) + 0.5
    args = (residual, fn, hc_scale, hc_base, 1e-6, 1e-6, 1e-6, 2.0, 20)
    kwargs = dict(pre_mix=pre_mix, norm_weight=norm_weight, norm_eps=1e-6)
    if seam == "post":
        kwargs.update(
            sublayer_out=sublayer_out,
            post_layer_mix=post_layer_mix,
            comb_res_mix=comb_res_mix,
        )
    pre_delayed = MHCPreDelayedOp()
    overlap = MHCOverlapStream()

    def run():
        outputs = mhc_pre_delayed_overlap(pre_delayed, *args, **kwargs, overlap=overlap)
        consumed_input = outputs[3].clone()
        overlap.join()
        return (*outputs, consumed_input)

    def check(actual):
        expected = pre_delayed(*args, **kwargs)
        for i in (0, 1, 2, 4):
            torch.testing.assert_close(actual[i], expected[i], atol=0, rtol=0)
        # The RMSNorm row sum is reduced in another order than AITER's split-K.
        # Zeros come out of the bit-exact collapse, so no absolute slack.
        for layer_input in (actual[3], actual[5]):
            torch.testing.assert_close(layer_input, expected[3], atol=0, rtol=2**-7)

    check(run())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        # Two seams, as in consecutive layers, reuse the fork and join events.
        captured = [run(), run()]
    for _ in range(3):
        for tensor in (residual, sublayer_out):
            tensor.normal_()
        pre_mix.uniform_(0.5, 1.5)
        graph.replay()
        for actual in captured:
            check(actual)


@requires_rocm_mhc_overlap
@pytest.mark.parametrize("seam_kernel", ["triton", "mega"])
@pytest.mark.parametrize("over_limit", [False, True], ids=["at_limit", "over_limit"])
@pytest.mark.parametrize(
    "entry,num_splits",
    [("broadcast", 1), ("pipeline", 1), ("residual", 2), ("engram", 1)],
)
def test_deepseek_v41_rocm_decoder_overlap_matches_serial(
    entry, num_splits, over_limit, seam_kernel, monkeypatch, default_vllm_config
):
    """The decoder layer splits its seams only inside a FULL graph capture of at
    most `MHC_OVERLAP_MAX_TOKENS` tokens, and the replayed layer matches the
    serial one. `num_splits` counts the seams that carry a post block: layer
    0, a pipeline entry and Engram fold none into the attention seam, and the
    FFN seam always has one. With packed weights every fused seam, the
    side-stream gates included, runs as Mega-MHC."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.kernels.mhc.triton import (
        MHC_POST_COLLAPSE_RMS_NORM_KERNEL,
        mhc_post_collapse_rms_norm_triton,
    )
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.mhc import MHCPostOp
    from vllm.models.deepseek_v41.amd import mhc as amd_mhc
    from vllm.models.deepseek_v41.amd.model import DeepseekV4DecoderLayer

    set_random_seed(0)
    num_tokens = amd_mhc.MHC_OVERLAP_MAX_TOKENS + over_limit
    hidden_size = 5120
    decoder = DeepseekV4DecoderLayer.__new__(DeepseekV4DecoderLayer)
    nn.Module.__init__(decoder)
    decoder.mono = None
    decoder.engram = None
    decoder.use_sequence_parallel = False
    decoder.fuse_seam_norm = True
    decoder.use_mega_mhc = seam_kernel == "mega"
    decoder.hc_attn_fn_packed = decoder.hc_ffn_fn_packed = None
    decoder.mhc_seam = None
    decoder.hidden_size = hidden_size
    decoder.hc_mult = 4
    decoder.hc_sinkhorn_iters = 20
    decoder.hc_eps = 1e-6
    decoder.rms_norm_eps = 1e-6
    decoder.hc_post_alpha = 2.0
    decoder.mhc_pre_delayed = MHCPreDelayedOp()
    decoder.mhc_post = MHCPostOp()
    decoder.attn_norm = decoder.ffn_norm = RMSNorm(hidden_size, 1e-6).to(
        device=DEVICE, dtype=torch.bfloat16
    )
    _stub_sublayers(
        decoder,
        lambda positions, x, _: x * 0.5,
        lambda x, input_ids: x * 0.25,
    )
    with torch.device(DEVICE):
        decoder.hc_attn_fn = torch.randn(24, 4 * hidden_size) * 0.02
        decoder.hc_ffn_fn = torch.randn(24, 4 * hidden_size) * 0.02
        decoder.hc_attn_fn_broadcast = decoder.hc_attn_fn.view(24, 4, hidden_size).sum(
            1
        )
        decoder.hc_attn_scale = decoder.hc_ffn_scale = torch.ones(3)
        decoder.hc_attn_base = torch.randn(24)
        decoder.hc_ffn_base = torch.randn(24)
        x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16)
        positions = torch.arange(num_tokens)
        kwargs = {}
        if entry != "broadcast":
            kwargs["pre_mix"] = torch.rand(num_tokens, 4) + 0.5
        if entry == "pipeline":
            x = torch.randn(num_tokens, 4, hidden_size, dtype=torch.bfloat16)
        if entry in ("residual", "engram"):
            kwargs.update(
                residual=torch.randn(num_tokens, 4, hidden_size, dtype=torch.bfloat16),
                post_mix=2 * torch.rand(num_tokens, 4, 1),
                res_mix=torch.softmax(torch.randn(num_tokens, 4, 4), dim=-1),
            )
        if entry == "engram":

            class FakeEngram(nn.Module):
                layer_hash_index = 0

                def forward(self, residual, hashes, mask):
                    return residual + 0.125

            decoder.engram = FakeEngram()
            kwargs["engram_hashes"] = torch.zeros(num_tokens, 1, 1, dtype=torch.int32)

    splits = []

    def counted_split(*args, **kwargs):
        splits.append(torch.cuda.is_current_stream_capturing())
        return mhc_post_collapse_rms_norm_triton(*args, **kwargs)

    monkeypatch.setattr(amd_mhc, "mhc_post_collapse_rms_norm_triton", counted_split)
    seams = []

    def record(owner, name, kernel):
        seam = getattr(owner, name)

        def call(*args):
            seams.append(kernel)
            return seam(*args)

        monkeypatch.setattr(owner, name, call)

    record(torch.ops.vllm, "mhc_fused_post_pre_delayed_rms_norm_aiter", "triton")
    record(rocm_aiter_ops, "mhc_mega_post_pre_delayed_rms_norm", "mega")
    MHC_POST_COLLAPSE_RMS_NORM_KERNEL.warmup(
        hidden_size=hidden_size, weight_dtype=torch.bfloat16
    )
    # Warm-up and capture share one stream, as in the model runner; Mega-MHC's
    # scratch is per stream.
    stream = torch.cuda.Stream()

    def capture(mode):
        with set_forward_context(
            None, default_vllm_config, cudagraph_runtime_mode=mode
        ):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = decoder(x, positions, None, **kwargs)
        return graph, out

    overlap = amd_mhc.MHCOverlapStream()
    decoder.mhc_overlap = overlap
    decoder.process_weights_after_loading()
    decoder.mhc_overlap = None
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), set_forward_context(None, default_vllm_config):
        expected = decoder(x, positions, None, **kwargs)
        decoder.mhc_overlap = overlap
        decoder(x, positions, None, **kwargs)
    capture(CUDAGraphMode.PIECEWISE)
    assert not splits, "the overlap must not run eagerly or in piecewise graphs"

    graph, actual = capture(CUDAGraphMode.FULL)
    assert splits == ([] if over_limit else [True] * num_splits)
    assert set(seams) == {seam_kernel}
    graph.replay()
    for result, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, ref, atol=2e-2, rtol=1e-2)


@pytest.mark.skipif(
    not (current_platform.is_rocm() and HAS_AITER_MHC),
    reason="AITER mHC required",
)
def test_mhc_pre_delayed_rocm_aiter_declines_unsupported(monkeypatch):
    """The broadcast seam must not take the AITER path; a fused norm must not
    take the unfused AITER op.

    The broadcast projects a narrower `x`, which no AITER pre kernel takes;
    `mhc_pre_gemm_sqrsum` folds no RMSNorm, so a fused norm routes to the
    fused seam kernel where it exists (gfx950) and away from AITER otherwise.
    What is asserted here is the routing decision, which is what this gate
    owns; the numerics of the paths are covered by
    `test_deepseek_v41_mhc_pre_delayed` and
    `test_mhc_pre_delayed_rocm_aiter_fused_rms_norm`.
    """
    set_random_seed(0)
    hc_mult, hidden_size = 4, 5120
    residual, fn, hc_scale, hc_base, norm_weight = _rocm_mhc_inputs(
        num_tokens=4, hidden_size=hidden_size, hc_mult=hc_mult
    )
    args = (residual, fn, hc_scale, hc_base, 1e-6, 1e-6, 1e-6, 1.0, 20)
    op = object.__new__(MHCPreDelayedOp)

    aiter_op = torch.ops.vllm.mhc_pre_delayed_aiter
    took_aiter = False

    def spy(*spy_args, **spy_kwargs):
        nonlocal took_aiter
        took_aiter = True
        return aiter_op(*spy_args, **spy_kwargs)

    monkeypatch.setattr(torch.ops.vllm, "mhc_pre_delayed_aiter", spy)

    fused_op = torch.ops.vllm.mhc_fused_post_pre_delayed_rms_norm_aiter
    took_fused = False

    def fused_spy(*spy_args, **spy_kwargs):
        nonlocal took_fused
        took_fused = True
        return fused_op(*spy_args, **spy_kwargs)

    monkeypatch.setattr(
        torch.ops.vllm, "mhc_fused_post_pre_delayed_rms_norm_aiter", fused_spy
    )

    x = residual[:, 0].contiguous()
    broadcast_fn = fn.view(-1, hc_mult, hidden_size).sum(1)
    broadcast_residual = x.unsqueeze(1).expand(-1, hc_mult, -1).contiguous()
    expected = mhc_pre_delayed_torch(broadcast_residual, broadcast_fn, *args[2:], x=x)
    # forward_hip leads with the residual; no post was requested here, so it is
    # the caller's own tensor and the reference's four outputs follow it.
    residual_out, *actual = op.forward_hip(
        broadcast_residual, broadcast_fn, *args[2:], x=x
    )
    assert residual_out is broadcast_residual
    assert not took_aiter, "the broadcast seam must not reach AITER"
    assert not took_fused, "the broadcast seam must not reach AITER"
    for i in range(4):
        torch.testing.assert_close(actual[i], expected[i], atol=1e-4, rtol=1e-3)

    # A fused norm must not reach the unfused AITER op; where the fused seam
    # kernel exists (gfx950) it routes there instead.
    op.forward_hip(*args, norm_weight=norm_weight, norm_eps=1e-6)
    assert not took_aiter, "a fused norm must not reach the unfused AITER op"
    assert took_fused == mhc_layers.HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM

    # Positive control: the same inputs without a norm do take the AITER path,
    # so the two declines above are the gate discriminating rather than the
    # path being unavailable in this environment.
    op.forward_hip(*args)
    assert took_aiter


@pytest.mark.skipif(
    not (current_platform.is_rocm() and HAS_AITER_MHC),
    reason="AITER mHC required",
)
def test_deepseek_v41_rocm_first_layer_unfolded_entry(monkeypatch, default_vllm_config):
    """gfx942 projects layer 0's expanded residual with the unfolded hc_attn_fn,
    other platforms the embedding with the folded copy; both give the same seam.

    `on_gfx942` is patched so both forms run on any ROCm GPU with AITER mHC.
    """
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.mhc import MHCPostOp
    from vllm.models.deepseek_v41.amd import model as amd_model

    set_random_seed(0)
    num_tokens, hidden_size = 24, 5120
    decoder = amd_model.DeepseekV4DecoderLayer.__new__(amd_model.DeepseekV4DecoderLayer)
    nn.Module.__init__(decoder)
    decoder.mono = None
    decoder.engram = None
    decoder.mhc_overlap = None
    decoder.use_sequence_parallel = False
    decoder.fuse_seam_norm = False
    decoder.hc_attn_fn_packed = decoder.hc_ffn_fn_packed = None
    decoder.mhc_seam = None
    decoder.hc_mult = 4
    decoder.hc_sinkhorn_iters = 20
    decoder.hc_eps = 1e-6
    decoder.rms_norm_eps = 1e-6
    decoder.hc_post_alpha = 2.0
    decoder.mhc_post = MHCPostOp()
    decoder.attn_norm = decoder.ffn_norm = RMSNorm(hidden_size, 1e-6).to(
        device=DEVICE, dtype=torch.bfloat16
    )
    _stub_sublayers(
        decoder,
        lambda positions, x, _: x * 0.5,
        lambda x, input_ids: x * 0.25,
    )
    with torch.device(DEVICE):
        decoder.hc_attn_fn = torch.randn(24, 4 * hidden_size) * 0.02
        decoder.hc_ffn_fn = torch.randn(24, 4 * hidden_size) * 0.02
        decoder.hc_attn_fn_broadcast = decoder.hc_attn_fn.view(24, 4, hidden_size).sum(
            1
        )
        decoder.hc_attn_scale = decoder.hc_ffn_scale = torch.ones(3)
        decoder.hc_attn_base = torch.randn(24)
        decoder.hc_ffn_base = torch.randn(24)
        x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16)
        positions = torch.arange(num_tokens)

    pre_delayed = MHCPreDelayedOp()
    seams = []

    def recorded_pre_delayed(residual, fn, *args, **kwargs):
        out = pre_delayed(residual, fn, *args, **kwargs)
        seams.append((fn, out))
        return out

    decoder.mhc_pre_delayed = recorded_pre_delayed

    def entry_seam(gfx942: bool):
        monkeypatch.setattr(amd_model, "on_gfx942", lambda: gfx942)
        seams.clear()
        with set_forward_context(None, default_vllm_config):
            decoder(x, positions, None)
        return seams[0]

    folded_fn, folded = entry_seam(False)
    unfolded_fn, unfolded = entry_seam(True)
    assert folded_fn is decoder.hc_attn_fn_broadcast
    assert unfolded_fn is decoder.hc_attn_fn
    # residual, post_mix, res_mix, layer input, pre_mix: the layer input is copy 0
    # of the embedding; the mixes differ only in the order the hc copies are added.
    assert torch.equal(unfolded[3], folded[3])
    for i in (1, 2, 4):
        torch.testing.assert_close(unfolded[i], folded[i], atol=1e-4, rtol=1e-3)


@pytest.mark.skipif(
    not (current_platform.is_rocm() and _aiter_mhc_op_accepts_norm("mhc_pre")),
    reason="AITER mHC with fused RMSNorm required",
)
def test_mhc_pre_rocm_aiter_fuses_norm(default_vllm_config):
    set_random_seed(0)
    residual, fn, hc_scale, hc_base, norm_weight = _rocm_mhc_inputs(
        num_tokens=2, hidden_size=7168
    )
    rms_eps = hc_pre_eps = hc_sinkhorn_eps = norm_eps = 1e-6
    sinkhorn_repeat = 20
    hc_post_alpha = 1.0
    ref = mhc_pre_ref(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_alpha,
        sinkhorn_repeat,
    )
    expected_layer_input = F.rms_norm(
        ref[2], (ref[2].shape[-1],), norm_weight, norm_eps
    )

    out = MHCPreOp().forward_hip(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_alpha,
        sinkhorn_repeat,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )

    torch.testing.assert_close(out[0], ref[0], atol=5e-2, rtol=1e-2)
    torch.testing.assert_close(out[1], ref[1], atol=5e-2, rtol=1e-2)
    torch.testing.assert_close(out[2], expected_layer_input, atol=5e-2, rtol=1e-2)


@pytest.mark.skipif(
    not (
        current_platform.is_rocm()
        and _has_aiter_mhc_fused()
        and _aiter_mhc_op_accepts_norm("mhc_fused_post_pre")
    ),
    reason="AITER fused mHC with RMSNorm required",
)
def test_mhc_fused_rocm_aiter_fuses_norm(default_vllm_config):
    set_random_seed(0)
    residual, fn, hc_scale, hc_base, norm_weight = _rocm_mhc_inputs(
        num_tokens=2, hidden_size=7168
    )
    x = torch.randn((2, 7168), dtype=torch.bfloat16, device=DEVICE)
    post_layer_mix = torch.randn((2, 4, 1), dtype=torch.float32, device=DEVICE)
    comb_res_mix = torch.randn((2, 4, 4), dtype=torch.float32, device=DEVICE)
    rms_eps = hc_pre_eps = hc_sinkhorn_eps = norm_eps = 1e-6
    sinkhorn_repeat = 20
    hc_post_alpha = 1.0
    residual_ref = mhc_post_ref(x, residual, post_layer_mix, comb_res_mix)
    pre_ref = mhc_pre_ref(
        residual_ref,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_alpha,
        sinkhorn_repeat,
    )
    expected_layer_input = F.rms_norm(
        pre_ref[2], (pre_ref[2].shape[-1],), norm_weight, norm_eps
    )

    out = MHCFusedPostPreOp().forward_hip(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_alpha,
        sinkhorn_repeat,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )

    torch.testing.assert_close(out[0], residual_ref, atol=5e-2, rtol=1e-2)
    torch.testing.assert_close(out[1], pre_ref[0], atol=5e-2, rtol=1e-2)
    torch.testing.assert_close(out[2], pre_ref[1], atol=5e-2, rtol=1e-2)
    torch.testing.assert_close(out[3], expected_layer_input, atol=5e-2, rtol=1e-2)


@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="ROCm required",
)
@pytest.mark.parametrize("num_tokens", [1, 4, 8, 128])
@pytest.mark.parametrize("hidden_size", [4096, 7168])
@pytest.mark.parametrize("hc_mult", [4])
def test_hc_head_triton(num_tokens, hidden_size, hc_mult):
    torch.set_default_device(DEVICE)
    set_random_seed(0)

    residual = torch.randn((num_tokens, hc_mult, hidden_size), dtype=torch.bfloat16)
    fn = torch.randn((hc_mult, hc_mult * hidden_size), dtype=torch.float32) * 1e-4
    hc_scale = torch.randn((1,), dtype=torch.float32) * 0.1
    hc_base = torch.randn((hc_mult,), dtype=torch.float32) * 0.1
    rms_eps = hc_eps = 1e-6

    out = torch.empty((num_tokens, hidden_size), dtype=torch.bfloat16)
    out.fill_(float("nan"))

    result = torch.ops.vllm.hc_head_triton(
        residual,
        fn,
        hc_scale,
        hc_base,
        out,
        hidden_size,
        rms_eps,
        hc_eps,
        hc_mult,
    )

    assert result is None
    assert not torch.isnan(out).any()

    out_ref = hc_head_ref(residual, fn, hc_scale, hc_base, rms_eps, hc_eps)
    torch.testing.assert_close(out, out_ref, atol=5e-2, rtol=1e-2)


@pytest.mark.skipif(
    not HAS_TILELANG_MHC,
    reason="TileLang MHC support required",
)
@pytest.mark.parametrize("num_tokens", [1, 4, 8, 128])
@pytest.mark.parametrize("hidden_size", [4096, 7168])
@pytest.mark.parametrize("hc_mult", [4])
def test_hc_head_tilelang(num_tokens, hidden_size, hc_mult):
    torch.set_default_device(DEVICE)
    set_random_seed(0)

    residual = torch.randn((num_tokens, hc_mult, hidden_size), dtype=torch.bfloat16)
    fn = torch.randn((hc_mult, hc_mult * hidden_size), dtype=torch.float32) * 1e-4
    hc_scale = torch.randn((1,), dtype=torch.float32) * 0.1
    hc_base = torch.randn((hc_mult,), dtype=torch.float32) * 0.1
    rms_eps = hc_eps = 1e-6

    out = torch.ops.vllm.hc_head_fused_kernel_tilelang(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_eps,
    )

    assert out.shape == (num_tokens, hidden_size)
    assert out.dtype == torch.bfloat16
    assert not torch.isnan(out).any()

    out_ref = hc_head_ref(residual, fn, hc_scale, hc_base, rms_eps, hc_eps)
    torch.testing.assert_close(out, out_ref, atol=5e-2, rtol=1e-2)


def _make_mhc_decoder_layer(hc_mult: int, hidden_size: int) -> DeepseekV4DecoderLayer:
    layer = DeepseekV4DecoderLayer.__new__(DeepseekV4DecoderLayer)
    nn.Module.__init__(layer)
    layer.hc_mult = hc_mult
    layer.hidden_size = hidden_size
    mix_hc = (2 + hc_mult) * hc_mult
    layer.hc_attn_fn = nn.Parameter(
        torch.randn(mix_hc, hc_mult * hidden_size, dtype=torch.float32),
        requires_grad=False,
    )
    layer.hc_attn_fn_broadcast = None
    return layer


def _patch_first_rank_pp_group(monkeypatch):
    monkeypatch.setattr(
        "vllm.models.deepseek_v4.nvidia.model.get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True),
    )


@pytest.mark.skipif(not HAS_TILELANG_MHC, reason="TileLang MHC support required")
@pytest.mark.parametrize("carried", [False, True])
def test_deepseek_v4_layer_reuse_residual_keeps_caller_input(carried):
    """reuse_residual changes no output and never writes the caller's x, even
    when a first layer starts from `residual = x`."""
    torch.set_default_device(DEVICE)
    set_random_seed(0)
    hc_mult, hidden_size, num_tokens = 4, 4096, 64
    layer = _make_mhc_decoder_layer(hc_mult=hc_mult, hidden_size=hidden_size)
    _, _, mixes, norm_weight = _mhc_fused_post_pre_inputs(num_tokens, hidden_size)
    _, _, fn, hc_scale, hc_base, *_ = mixes
    layer.hc_attn_fn.data.copy_(fn)
    layer.hc_attn_scale, layer.hc_attn_base = hc_scale, hc_base
    layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base = fn, hc_scale, hc_base
    norm = SimpleNamespace(weight=norm_weight, variance_epsilon=1e-6)
    layer.attn_norm = layer.ffn_norm = norm
    layer.rms_norm_eps, layer.hc_eps, layer.hc_post_alpha = 1e-6, 1e-6, 1.0
    layer.hc_sinkhorn_iters = 20
    layer.use_sequence_parallel = False
    layer.attn = lambda positions, x, _: x * 0.5
    layer.ffn = lambda x, input_ids, metadata: x * 2.0
    positions = torch.arange(num_tokens)

    x = torch.randn((num_tokens, hc_mult, hidden_size), dtype=torch.bfloat16)
    if carried:
        residual = torch.randn_like(x)
        x = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16)
        post_mix = torch.rand((num_tokens, hc_mult, 1), dtype=torch.float32)
        res_mix = torch.rand((num_tokens, hc_mult, hc_mult), dtype=torch.float32)
    else:
        residual = post_mix = res_mix = None

    def run(reuse_residual):
        return DeepseekV4DecoderLayer.forward(
            layer,
            x.clone() if carried else x,
            positions,
            None,
            post_mix,
            res_mix,
            None if residual is None else residual.clone(),
            reuse_residual=reuse_residual,
        )

    x_before = x.clone()
    expected = run(False)
    actual = run(True)
    assert torch.equal(x, x_before)
    for got, want in zip(actual, expected):
        assert torch.equal(got, want)


def test_deepseek_v4_mhc_broadcast_finalize_sums_hc_streams(monkeypatch):
    """First finalize (at the end of load_weights) allocates
    hc_attn_fn_broadcast as hc_attn_fn summed over hc streams."""
    _patch_first_rank_pp_group(monkeypatch)
    layer = _make_mhc_decoder_layer(hc_mult=2, hidden_size=8)
    model = SimpleNamespace(start_layer=0, end_layer=1, layers=[layer])

    DeepseekV4Model.finalize_mhc_broadcast_weights(model)

    assert layer.hc_attn_fn_broadcast is not None
    expected = layer.hc_attn_fn.detach().view(-1, 2, 8).sum(dim=1)
    assert torch.equal(layer.hc_attn_fn_broadcast, expected)


def test_deepseek_v4_mhc_broadcast_refit_refreshes_in_place(monkeypatch):
    """Re-finalizing after a weight refit must copy into the existing
    broadcast tensor so its address stays stable for captured CUDA graphs,
    while picking up the new hc_attn_fn values."""
    _patch_first_rank_pp_group(monkeypatch)
    layer = _make_mhc_decoder_layer(hc_mult=2, hidden_size=8)
    model = SimpleNamespace(start_layer=0, end_layer=1, layers=[layer])

    DeepseekV4Model.finalize_mhc_broadcast_weights(model)
    buffer = layer.hc_attn_fn_broadcast

    layer.hc_attn_fn.add_(1.0)
    DeepseekV4Model.finalize_mhc_broadcast_weights(model)

    assert layer.hc_attn_fn_broadcast is buffer
    expected = layer.hc_attn_fn.detach().view(-1, 2, 8).sum(dim=1)
    assert torch.equal(layer.hc_attn_fn_broadcast, expected)


@pytest.mark.skipif(
    not (current_platform.is_rocm() and HAS_AITER_MHC),
    reason="AITER mHC required",
)
@pytest.mark.parametrize("num_tokens", [1, 2, 7, 128])
@pytest.mark.parametrize("carried", [False, True])
def test_mhc_fused_post_pre_delayed_rocm_aiter(
    num_tokens, carried, default_vllm_config
):
    """Folding the post into the pre projection must match doing them apart.

    The residual is bfloat16, so the two accumulation orders are allowed to
    land a rounding step apart; the tolerance here is one bfloat16 ULP. AITER's
    bfloat16 rounding of the residual depends on the arch, so the pre is checked
    against the residual the op wrote.
    """
    set_random_seed(0)
    hc_mult, hidden_size = 4, 5120
    residual, fn, hc_scale, hc_base, _ = _rocm_mhc_inputs(
        num_tokens=num_tokens, hidden_size=hidden_size, hc_mult=hc_mult
    )
    x = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device=DEVICE)
    post_layer_mix = (
        torch.rand(num_tokens, hc_mult, 1, dtype=torch.float32, device=DEVICE) + 0.5
    )
    comb_res_mix = (
        torch.rand(num_tokens, hc_mult, hc_mult, dtype=torch.float32, device=DEVICE)
        + 0.2
    )
    pre_mix = (
        torch.rand(num_tokens, hc_mult, dtype=torch.float32, device=DEVICE) + 0.5
        if carried
        else None
    )
    rms_eps = hc_pre_eps = hc_sinkhorn_eps = 1e-6
    pre_args = (fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps, 1.0, 20)

    actual = MHCPreDelayedOp().forward_hip(
        residual,
        *pre_args,
        pre_mix=pre_mix,
        sublayer_out=x,
        post_layer_mix=post_layer_mix,
        comb_res_mix=comb_res_mix,
    )

    expected = (
        mhc_post_torch(x, residual, post_layer_mix, comb_res_mix),
        *mhc_pre_delayed_torch(actual[0], *pre_args, pre_mix=pre_mix),
    )
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want.reshape(got.shape), atol=2e-2, rtol=8e-3)


@pytest.mark.skipif(
    not (current_platform.is_rocm() and HAS_AITER_MHC),
    reason="AITER mHC required",
)
def test_mhc_fused_post_pre_delayed_falls_back_for_large_batches():
    """AITER's heuristic hands large batches back to the unfused path."""
    from vllm._aiter_ops import rocm_aiter_ops

    assert not rocm_aiter_ops.mhc_fused_post_pre_delayed_prefers_unfused(1)
    assert rocm_aiter_ops.mhc_fused_post_pre_delayed_prefers_unfused(1 << 20)


@pytest.mark.parametrize(
    "num_tokens,hidden_size,hc_mult",
    [(0, 17, 4), (1, 513, 1), (7, 17, 8), (33, 5137, 4), (8192, 5120, 4)],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("strided", [False, True])
def test_hc_expand_preserves_bits_in_eager_and_graph(
    num_tokens, hidden_size, hc_mult, dtype, strided
):
    """Expansion preserves every input bit, including NaNs and signed zero."""
    set_random_seed(42)
    storage = torch.randn(num_tokens, 2 * hidden_size + 1, dtype=dtype, device=DEVICE)
    x = storage[:, 1::2] if strided else storage[:, :hidden_size].contiguous()
    if num_tokens:
        x[0, 0] = float("nan")
        x[0, -1] = -0.0

    def check(actual):
        expected = x.unsqueeze(1).expand(-1, hc_mult, -1).contiguous()
        assert actual.shape == expected.shape and actual.dtype == x.dtype
        assert actual.is_contiguous()
        if actual.numel():
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))

    check(hc_expand(x, hc_mult))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = hc_expand(x, hc_mult)
    x.copy_(torch.randn_like(x))
    graph.replay()
    check(captured)


# The gfx942 delayed mHC seam of the DeepSeek-V4.1 AMD decoder.

requires_cdna3 = pytest.mark.skipif(not _on_cdna3(), reason="CDNA 3 only")
SEAM_HC, SEAM_HIDDEN = 4, 5120


@requires_cdna3
def test_deepseek_v41_gfx942_seam_supported():
    """On CDNA 3 the seam tests run instead of skipping."""
    from vllm.models.deepseek_v41.amd import mhc as amd_mhc

    assert amd_mhc.supports_mhc_seam(SEAM_HIDDEN, SEAM_HC)


def _seam_args(num_tokens):
    """A seam as the decoder sends it: contiguous residual, carried pre gate."""
    hc, hidden = SEAM_HC, SEAM_HIDDEN
    residual = torch.randn(num_tokens, hc, hidden, dtype=torch.bfloat16, device=DEVICE)
    mix_hc = 2 * hc + hc * hc
    fn = torch.randn(mix_hc, hc * hidden, dtype=torch.float32, device=DEVICE) * 1e-4
    scale = torch.randn(3, dtype=torch.float32, device=DEVICE) * 0.1
    base = torch.randn(mix_hc, dtype=torch.float32, device=DEVICE) * 0.1
    x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16, device=DEVICE)
    post = torch.rand(num_tokens, hc, 1, dtype=torch.float32, device=DEVICE) + 0.5
    comb = torch.rand(num_tokens, hc, hc, dtype=torch.float32, device=DEVICE) + 0.2
    pre_mix = torch.rand(num_tokens, hc, dtype=torch.float32, device=DEVICE) + 0.5
    return residual, fn, scale, base, x, post, comb, pre_mix


def _seam_spy(monkeypatch):
    """Count the calls `mhc_pre_delayed_seam` makes to AITER's seam."""
    from aiter.ops.mhc import mhc_fused_post_pre_delayed as fused

    calls = []

    def spy(*args, **kwargs):
        calls.append(1)
        return fused(*args, **kwargs)

    monkeypatch.setattr("aiter.ops.mhc.mhc_fused_post_pre_delayed", spy)
    return fused, calls


@requires_cdna3
@pytest.mark.parametrize("num_tokens", [63, 64])
def test_deepseek_v41_gfx942_seam_dispatch(
    num_tokens, default_vllm_config, monkeypatch
):
    """The seam runs from 64 tokens and matches post then pre.

    63 stays on `MHCPreDelayedOp`.
    """
    from vllm.models.deepseek_v41.amd import mhc as amd_mhc

    set_random_seed(0)
    residual, fn, scale, base, x, post, comb, pre_mix = _seam_args(num_tokens)
    pre_args = (fn, scale, base, 1e-2, 1e-3, 1e-4, 2.0, 20)
    _, calls = _seam_spy(monkeypatch)
    actual = amd_mhc.mhc_pre_delayed_seam(
        MHCPreDelayedOp(),
        residual,
        *pre_args,
        pre_mix=pre_mix,
        sublayer_out=x,
        post_layer_mix=post,
        comb_res_mix=comb,
    )

    assert len(calls) == (num_tokens >= amd_mhc.MHC_SEAM_MIN_TOKENS)
    next_residual = mhc_post_torch(x, residual, post, comb)
    torch.testing.assert_close(actual[0], next_residual, atol=2e-2, rtol=8e-3)
    # The pre reference runs on the kernel's own bf16 residual: a one-ulp
    # post difference otherwise shows up in the collapsed layer input.
    expected = mhc_pre_delayed_torch(actual[0], *pre_args, pre_mix=pre_mix)
    for got, want in zip(actual[1:], expected, strict=True):
        torch.testing.assert_close(got, want.reshape(got.shape), atol=2e-2, rtol=8e-3)


@requires_cdna3
def test_deepseek_v41_gfx942_write_kv_takes_seam(default_vllm_config, monkeypatch):
    """The replay KV write runs the seam from 64 tokens and hands its layer
    input to `forward_kv`."""
    from vllm.models.deepseek_v41.amd import mhc as amd_mhc
    from vllm.models.deepseek_v41.amd.model import DeepseekV4DecoderLayer

    set_random_seed(0)
    num_tokens = amd_mhc.MHC_SEAM_MIN_TOKENS
    residual, fn, scale, base, x, post, comb, pre_mix = _seam_args(num_tokens)
    fused, calls = _seam_spy(monkeypatch)
    written: dict[str, torch.Tensor] = {}
    attn_norm = nn.Identity()
    attn_norm.variance_epsilon = 1e-6
    layer = SimpleNamespace(
        engram=None,
        use_sequence_parallel=False,
        fuse_seam_norm=False,
        attn_seam_mxfp8=False,
        mhc_seam=partial(amd_mhc.mhc_pre_delayed_seam, MHCPreDelayedOp()),
        mhc_pre_delayed=None,
        hc_attn_fn=fn,
        hc_attn_fn_packed=None,
        hc_attn_scale=scale,
        hc_attn_base=base,
        rms_norm_eps=1e-2,
        hc_eps=1e-3,
        hc_post_alpha=2.0,
        hc_sinkhorn_iters=20,
        attn_norm=attn_norm,
        attn=SimpleNamespace(forward_kv=lambda positions, h: written.update(x=h)),
    )
    positions = torch.arange(num_tokens, device=DEVICE)
    DeepseekV4DecoderLayer.write_kv(
        layer, x, positions, None, pre_mix, post, comb, residual
    )

    assert calls == [1]
    expected = fused(
        residual, fn, scale, base, 1e-2, 1e-3, 1e-3, 2.0, 20, pre_mix, x, post, comb
    )
    torch.testing.assert_close(written["x"], expected[3])


@requires_cdna3
def test_deepseek_v41_gfx942_seam_graph_replay(default_vllm_config):
    """After one eager call, as vLLM makes before capture, the seam captures
    in a CUDA graph and its replay on new inputs matches the eager call."""
    from vllm.models.deepseek_v41.amd import mhc as amd_mhc

    set_random_seed(0)
    num_tokens = amd_mhc.MHC_SEAM_MIN_TOKENS
    static = _seam_args(num_tokens)
    residual, fn, scale, base, x, post, comb, pre_mix = static
    pre_delayed = MHCPreDelayedOp()

    def seam():
        return amd_mhc.mhc_pre_delayed_seam(
            pre_delayed,
            residual,
            fn,
            scale,
            base,
            1e-2,
            1e-3,
            1e-4,
            2.0,
            20,
            pre_mix=pre_mix,
            sublayer_out=x,
            post_layer_mix=post,
            comb_res_mix=comb,
        )

    seam()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = seam()

    for buf, new in zip(static, _seam_args(num_tokens), strict=True):
        buf.copy_(new)
    graph.replay()
    torch.accelerator.synchronize()
    for got, want in zip(captured, seam(), strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm required")
@pytest.mark.parametrize("seam", ["no_post", "packed_fn"])
def test_deepseek_v41_gfx942_seam_keeps_pre_delayed(seam, monkeypatch):
    """A seam without a post block (Engram) or with a packed `fn` (Mega-MHC)
    never calls the AITER seam, whatever the token count, and `pre_delayed`
    gets its arguments."""
    from vllm.models.deepseek_v41.amd import mhc as amd_mhc

    def no_seam(*args, **kwargs):
        raise AssertionError("AITER seam called")

    monkeypatch.setattr("aiter.ops.mhc.mhc_fused_post_pre_delayed", no_seam)
    seen = {}

    def pre_delayed(*args, **kwargs):
        seen.update(kwargs)
        return "pre_delayed"

    n = 4 * amd_mhc.MHC_SEAM_MIN_TOKENS
    residual = torch.empty(n, SEAM_HC, SEAM_HIDDEN, dtype=torch.bfloat16, device=DEVICE)
    t = torch.empty(1, device=DEVICE)
    kwargs = (
        {}
        if seam == "no_post"
        else dict(sublayer_out=t, post_layer_mix=t, comb_res_mix=t, fn_packed=t)
    )
    out = amd_mhc.mhc_pre_delayed_seam(
        pre_delayed, residual, t, t, t, 1e-6, 1e-6, 1e-6, 2.0, 20, pre_mix=t, **kwargs
    )
    assert out == "pre_delayed"
    assert seen["pre_mix"] is t
    for name in ("sublayer_out", "post_layer_mix", "comb_res_mix", "fn_packed"):
        assert seen[name] is kwargs.get(name)


def _fp8_epilogue_inputs(num_tokens, hidden_size, hc_mult=4):
    x = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16)
    residual = torch.randn((num_tokens, hc_mult, hidden_size), dtype=torch.bfloat16)
    post_layer_mix = torch.randn((num_tokens, hc_mult, 1), dtype=torch.float32)
    comb_res_mix = torch.randn((num_tokens, hc_mult, hc_mult), dtype=torch.float32)
    hc_mult3 = hc_mult * 2 + hc_mult * hc_mult
    fn = (
        torch.randn((hc_mult3, hc_mult, hidden_size), dtype=torch.float)
        * 1e-4
        * (1 + torch.arange(hc_mult).mul(0.01).view(1, -1, 1))
    ).flatten(1, 2)
    hc_scale = torch.randn((3,), dtype=torch.float) * 0.1
    hc_base = torch.randn((hc_mult3,), dtype=torch.float) * 0.1
    norm_weight = torch.randn(hidden_size, dtype=torch.bfloat16)
    return x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base, norm_weight


@pytest.mark.skipif(
    not HAS_TILELANG_MHC or not current_platform.is_cuda(),
    reason="TileLang MHC CUDA support required",
)
@pytest.mark.parametrize("use_ue8m0", [False, True])
@pytest.mark.parametrize("num_tokens", [1, 8, 32, 33, 128, 257])
@pytest.mark.parametrize("hidden_size", [4096, 7168])
@pytest.mark.parametrize("reuse_residual", [False, True])
def test_mhc_fused_post_pre_fp8_epilogue(
    num_tokens, hidden_size, use_ue8m0, reuse_residual
):
    """Preserve the original outputs and match CUDA FP8 quantization bitwise."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )

    torch.set_default_device(DEVICE)
    set_random_seed(0)
    eps = dict(
        rms_eps=1e-6,
        hc_pre_eps=1e-6,
        hc_sinkhorn_eps=1e-6,
        hc_post_mult_value=1.0,
        sinkhorn_repeat=20,
    )
    (
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        norm_weight,
    ) = _fp8_epilogue_inputs(num_tokens, hidden_size)

    plain = torch.ops.vllm.mhc_fused_post_pre_tilelang(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        norm_weight=norm_weight,
        norm_eps=1e-6,
        **eps,
    )
    from vllm.model_executor.kernels.mhc.tilelang import (
        mhc_fused_post_pre_fp8_tilelang_reuse_residual,
    )
    from vllm.model_executor.kernels.mhc.tilelang_kernels import (
        mhc_fused_post_pre_split_config,
    )

    quantize = (
        mhc_fused_post_pre_fp8_tilelang_reuse_residual
        if reuse_residual
        else torch.ops.vllm.mhc_fused_post_pre_fp8_tilelang
    )
    quant_residual = residual.clone()
    quantized = quantize(
        x,
        quant_residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        norm_weight=norm_weight,
        norm_eps=1e-6,
        use_ue8m0=use_ue8m0,
        **eps,
    )
    torch.accelerator.synchronize()

    if (
        reuse_residual
        and mhc_fused_post_pre_split_config(num_tokens, hidden_size, residual.shape[-2])
        is None
    ):
        assert quantized[0].data_ptr() == quant_residual.data_ptr()

    for actual, expected in zip(quantized[:4], plain, strict=True):
        assert torch.equal(actual, expected)

    # Quantize the BF16 output to preserve rounding before quantization.
    a1q, scale = quantized[4], quantized[5]
    q_ref, s_ref = per_token_group_quant_fp8(
        quantized[3].contiguous(),
        group_size=128,
        eps=1e-10,
        dtype=torch.float8_e4m3fn,
        column_major_scales=False,
        tma_aligned_scales=False,
        use_ue8m0=use_ue8m0,
    )
    torch.accelerator.synchronize()
    assert a1q.dtype == torch.float8_e4m3fn and a1q.is_contiguous()
    assert scale.dtype == torch.float32 and scale.is_contiguous()
    assert scale.shape == (num_tokens, hidden_size // 128)
    assert torch.equal(a1q.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(scale.view(torch.int32), s_ref.view(torch.int32))


@pytest.mark.skipif(
    not HAS_TILELANG_MHC or not current_platform.is_cuda(),
    reason="TileLang MHC CUDA support required",
)
@pytest.mark.parametrize("use_ue8m0", [False, True])
def test_mhc_fused_post_pre_fp8_zero_input_floor(use_ue8m0):
    """Check FP8 quantization of zero rows mixed with nonzero rows.

    A zero row must stay zero in both the BF16 RMSNorm output and the FP8
    activation. Its scale is 1e-10 / 448 in the ordinary mode. UE8M0 reapplies
    the 1e-10 floor after division and rounds up to 2**-33.
    For all rows, compare the FP8 values and FP32 scales bitwise against
    the standalone CUDA quantizer.
    """
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )

    torch.set_default_device(DEVICE)
    set_random_seed(0)
    eps = dict(
        rms_eps=1e-6,
        hc_pre_eps=1e-6,
        hc_sinkhorn_eps=1e-6,
        hc_post_mult_value=1.0,
        sinkhorn_repeat=20,
    )
    x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base, norm_weight = (
        _fp8_epilogue_inputs(8, 4096)
    )
    x[:4] = 0
    residual[:4] = 0
    out = torch.ops.vllm.mhc_fused_post_pre_fp8_tilelang(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        norm_weight=norm_weight,
        norm_eps=1e-6,
        use_ue8m0=use_ue8m0,
        **eps,
    )
    torch.accelerator.synchronize()
    q_ref, s_ref = per_token_group_quant_fp8(
        out[3].contiguous(),
        group_size=128,
        eps=1e-10,
        dtype=torch.float8_e4m3fn,
        column_major_scales=False,
        tma_aligned_scales=False,
        use_ue8m0=use_ue8m0,
    )
    assert torch.equal(out[4].view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(out[5].view(torch.int32), s_ref.view(torch.int32))
    assert bool((out[3][:4] == 0).all())
    assert bool((out[4][:4] == 0).all())
    floor_rows = out[5][:4]
    if use_ue8m0:
        expected = torch.full_like(floor_rows, 2.0**-33)
        assert torch.equal(floor_rows.view(torch.int32), expected.view(torch.int32))
    else:
        expected = torch.full_like(floor_rows, 1e-10 / 448)
        torch.testing.assert_close(floor_rows, expected, rtol=2e-7, atol=0)


@pytest.mark.skipif(
    not HAS_TILELANG_MHC or not current_platform.is_cuda(),
    reason="TileLang MHC CUDA support required",
)
@pytest.mark.parametrize("use_ue8m0", [False, True])
def test_mhc_fused_post_pre_fp8_custom_op_supports_compile(use_ue8m0):
    torch.set_default_device(DEVICE)
    set_random_seed(0)
    eps = dict(
        rms_eps=1e-6,
        hc_pre_eps=1e-6,
        hc_sinkhorn_eps=1e-6,
        hc_post_mult_value=1.0,
        sinkhorn_repeat=20,
    )
    (
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        norm_weight,
    ) = _fp8_epilogue_inputs(1, 4096)
    torch.library.opcheck(
        torch.ops.vllm.mhc_fused_post_pre_fp8_tilelang.default,
        (x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base),
        kwargs=dict(
            norm_weight=norm_weight,
            norm_eps=1e-6,
            use_ue8m0=use_ue8m0,
            **eps,
        ),
    )


@pytest.mark.skipif(
    not HAS_TILELANG_MHC or not current_platform.is_cuda(),
    reason="TileLang MHC CUDA support required",
)
@pytest.mark.parametrize(
    "amax,expected_scale",
    [(446.0, 1.0), (448.0, 1.0), (450.0, 2.0), (672.0, 2.0)],
)
def test_mhc_fused_post_pre_fp8_ue8m0_scale_rounding(amax, expected_scale):
    """Preserve power-of-two scales and round nonzero mantissas upward."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )

    torch.set_default_device(DEVICE)
    x = torch.ones((1, 4096), dtype=torch.bfloat16)
    residual = torch.zeros((1, 4, 4096), dtype=torch.bfloat16)
    post_layer_mix = torch.ones((1, 4, 1), dtype=torch.float32)
    comb_res_mix = torch.zeros((1, 4, 4), dtype=torch.float32)
    fn = torch.zeros((24, 4 * 4096), dtype=torch.float32)
    hc_scale = torch.zeros(3, dtype=torch.float32)
    hc_base = torch.zeros(24, dtype=torch.float32)
    norm_weight = torch.full((4096,), amax, dtype=torch.bfloat16)

    # Each residual stream becomes one and each pre-mix is 0.5. With zero
    # norm epsilon, the collapsed value 2 normalizes to 1 before weighting.
    out = torch.ops.vllm.mhc_fused_post_pre_fp8_tilelang(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps=1e-6,
        hc_pre_eps=0.0,
        hc_sinkhorn_eps=1e-6,
        hc_post_mult_value=1.0,
        sinkhorn_repeat=20,
        norm_weight=norm_weight,
        norm_eps=0.0,
        use_ue8m0=True,
    )
    # Confirm the intended amax reaches every group after mHC and RMSNorm.
    assert torch.equal(out[3], torch.full_like(out[3], amax))
    q_ref, s_ref = per_token_group_quant_fp8(
        out[3].contiguous(),
        group_size=128,
        eps=1e-10,
        dtype=torch.float8_e4m3fn,
        column_major_scales=False,
        tma_aligned_scales=False,
        use_ue8m0=True,
    )
    expected = torch.full_like(out[5], expected_scale)
    assert torch.equal(out[5].view(torch.int32), expected.view(torch.int32))
    assert torch.equal(out[5].view(torch.int32), s_ref.view(torch.int32))
    assert torch.equal(out[4].view(torch.uint8), q_ref.view(torch.uint8))


@pytest.mark.skipif(
    not HAS_TILELANG_MHC or not current_platform.is_cuda(),
    reason="TileLang MHC CUDA support required",
)
@pytest.mark.parametrize("use_ue8m0", [False, True])
def test_mhc_fused_post_pre_fp8_ue8m0_graph_replay(use_ue8m0):
    """Graph replay uses refreshed inputs and matches eager outputs."""
    torch.set_default_device(DEVICE)
    set_random_seed(0)
    x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base, norm_weight = (
        _fp8_epilogue_inputs(8, 4096)
    )

    def run():
        return torch.ops.vllm.mhc_fused_post_pre_fp8_tilelang(
            x,
            residual,
            post_layer_mix,
            comb_res_mix,
            fn,
            hc_scale,
            hc_base,
            rms_eps=1e-6,
            hc_pre_eps=1e-6,
            hc_sinkhorn_eps=1e-6,
            hc_post_mult_value=1.0,
            sinkhorn_repeat=20,
            norm_weight=norm_weight,
            norm_eps=1e-6,
            use_ue8m0=use_ue8m0,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    x.normal_()
    residual.normal_()
    graph.replay()
    eager = run()
    for actual, expected in zip(captured, eager, strict=True):
        assert torch.equal(actual, expected)
