# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for the RDNA4 (gfx1200/gfx1201) FP8 block MoE decode kernel.

`moe_fp8_block_decode_rdna4` consumes the TritonExperts 128x128 block-FP8
tensors and the per-token-group-128 quantized activations of the modular
kernel, and re-quantizes the SiLU-and-mul output per 128 values as
`silu_and_mul_per_block_quant` does. It is checked against:
  - a torch fp32 model of the Triton block-FP8 experts' math on the same
    tensors, and
  - `TritonExperts` itself on the same tensors, which also pins the layout.
Both agree with the kernel up to summation order.

Run `pytest tests/kernels/quantization/test_rdna4_fp8_block_moe_decode.py`.
"""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("RDNA4 FP8 MoE decode kernel is ROCm-only", allow_module_level=True)

from tests.kernels.moe.utils import make_dummy_moe_config  # noqa: E402
from vllm import _custom_ops as ops  # noqa: E402
from vllm.config import VllmConfig, set_current_vllm_config  # noqa: E402
from vllm.model_executor.layers.fused_moe.activation import (  # noqa: E402
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.config import (  # noqa: E402
    fp8_w8a8_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts import (  # noqa: E402
    rdna4_fp8_moe,
)
from vllm.model_executor.layers.fused_moe.experts.rdna4_fp8_moe import (  # noqa: E402
    RDNA4_FP8_DECODE_MAX_TOKENS,
    Rdna4Fp8BlockDecodeExperts,
    _chunk_layout_supported,
    moe_fp8_block_decode_workspace_bytes,
    rdna4_fp8_moe_kernel_available,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import (  # noqa: E402
    TritonExperts,
)
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (  # noqa: E402
    Fp8MoeBackend,
    make_fp8_moe_kernel,
)
from vllm.model_executor.layers.fused_moe.utils import (  # noqa: E402
    moe_kernel_quantize_input,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (  # noqa: E402
    GroupShape,
    create_fp8_quant_key,
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticTensorSym,
)

pytestmark = pytest.mark.skipif(
    not rdna4_fp8_moe_kernel_available(),
    reason="Requires a gfx1200/gfx1201 GPU and the moe_fp8_block_decode_rdna4 op",
)

device = "cuda"
FP8 = torch.float8_e4m3fn
BLOCK = 128

# (E, K=hidden, inter=intermediate, top_k). E is capped; the kernel is expert-count
# independent.
SHAPES = [
    pytest.param(16, 2048, 512, 8, id="qwen4-35b-a3b-tp1"),
    pytest.param(16, 2048, 256, 8, id="qwen4-35b-a3b-tp2"),
    pytest.param(16, 2048, 768, 8, id="qwen3-30b-a3b"),
    pytest.param(16, 2048, 384, 8, id="qwen3-30b-a3b-tp2-8-lanes-per-row"),
    pytest.param(8, 384, 256, 4, id="8-lanes-per-row-hidden"),
    pytest.param(8, 256, 128, 2, id="small"),
    pytest.param(4, 4096, 1536, 4, id="h4096-i1536"),
    # 5 chunks per lane (8 or 16 lanes per row): _chunk_layout_supported
    # accepts these, so the kernel's dispatch table must too.
    pytest.param(8, 640, 256, 4, id="hidden-640-5-chunks-per-lane"),
    pytest.param(8, 256, 640, 4, id="inter-640-5-chunks-per-lane"),
    pytest.param(4, 1280, 256, 2, id="hidden-1280-5-chunks-per-lane"),
]
NUM_TOKENS = [1, 2, 4, 8]


@pytest.fixture(autouse=True)
def vllm_config():
    with set_current_vllm_config(VllmConfig()):
        yield


@pytest.fixture
def decode_calls(monkeypatch):
    """Counts launches of the HIP decode kernel."""
    calls = []
    real = ops.moe_fp8_block_decode_rdna4

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(rdna4_fp8_moe.ops, "moe_fp8_block_decode_rdna4", spy)
    return calls


def _dequant(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return w.float() * scale.repeat_interleave(BLOCK, dim=1).repeat_interleave(
        BLOCK, dim=2
    )


def _make_expert_weights(E, rows, cols, gen):
    # Outputs of order 1, well inside the fp16 normal range.
    w = torch.randn((E, rows, cols), device=device, generator=gen).to(FP8)
    scale = (
        torch.rand((E, rows // BLOCK, cols // BLOCK), device=device, generator=gen)
        * 0.04
        + 0.02
    )
    return w, scale


def _quantize_input(x: torch.Tensor):
    """The activation quantization the modular kernel runs in prepare()."""
    aq, a_scale = moe_kernel_quantize_input(x, None, FP8, False, [BLOCK, BLOCK])
    assert a_scale is not None
    return aq, a_scale


def _reference(x, ids, wts, w13_deq, w2_deq, dtype=torch.bfloat16):
    """The Triton block-FP8 experts' math in fp32: activations quantized per
    128 values, gate_up output rounded to `dtype`, SiLU-and-mul re-quantized
    per 128 values (`silu_and_mul_per_block_quant`), each slot's weighted
    down output rounded to `dtype` and the slots summed in fp32."""
    aq, a_scale = _quantize_input(x)
    xq = aq.float() * a_scale.repeat_interleave(BLOCK, dim=-1)
    E = w13_deq.size(0)
    out = torch.zeros(x.size(0), w2_deq.size(1), device=device)
    for m, (row_ids, row_w) in enumerate(zip(ids.tolist(), wts.tolist())):
        for e, weight in zip(row_ids, row_w):
            if e < 0 or e >= E:
                continue
            gu = (w13_deq[e] @ xq[m]).to(dtype)
            hq, h_scale = ops.silu_and_mul_per_block_quant(
                gu[None], group_size=BLOCK, quant_dtype=FP8
            )
            h = hq[0].float() * h_scale[0].repeat_interleave(BLOCK)
            out[m] += ((w2_deq[e] @ h) * weight).to(dtype).float()
    return out


def _routing(M, E, top_k, gen):
    ids = torch.stack(
        [torch.randperm(E, device=device, generator=gen)[:top_k] for _ in range(M)]
    ).to(torch.int32)
    logits = torch.randn(M, top_k, device=device, generator=gen)
    return ids, torch.softmax(logits, dim=-1)


# Relative L2 error of the kernel against the fp32 model and TritonExperts:
# summation order only. (Without the SiLU-and-mul re-quantization it is
# ~2e-2.)
TOL = 5e-3


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


def _setup(E, K, inter, top_k, M, seed=0):
    gen = torch.Generator(device=device).manual_seed(seed)
    w13, w13_s = _make_expert_weights(E, 2 * inter, K, gen)
    w2, w2_s = _make_expert_weights(E, K, inter, gen)
    x = torch.randn(M, K, device=device, generator=gen).to(torch.bfloat16)
    ids, wts = _routing(M, E, top_k, gen)
    return x, ids, wts, (w13, w13_s, w2, w2_s)


def _run(x, ids, wts, w, expert_map=None, out_dtype=torch.bfloat16, workspace=None):
    w13, w13_s, w2, w2_s = w
    M, K = x.shape
    inter = w2.size(2)
    out = torch.empty(M, K, dtype=out_dtype, device=device)
    if workspace is None:
        workspace = torch.empty(
            moe_fp8_block_decode_workspace_bytes(M, ids.size(1), inter),
            dtype=torch.uint8,
            device=device,
        )
    aq, a_scale = _quantize_input(x)
    ops.moe_fp8_block_decode_rdna4(
        out, aq, a_scale, ids, wts, expert_map, workspace, w13, w13_s, w2, w2_s
    )
    return out


def _deq(w) -> tuple[torch.Tensor, torch.Tensor]:
    return _dequant(w[0], w[1]), _dequant(w[2], w[3])


@pytest.mark.parametrize("E,K,inter,top_k", SHAPES)
@pytest.mark.parametrize("M", NUM_TOKENS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_matches_fp32_reference(E, K, inter, top_k, M, dtype):
    x, ids, wts, w = _setup(E, K, inter, top_k, M)
    out = _run(x, ids, wts, w, out_dtype=dtype)
    assert out.dtype == dtype
    assert _rel_err(out, _reference(x, ids, wts, *_deq(w), dtype)) < TOL


@pytest.mark.parametrize("E,K,inter,top_k", SHAPES)
@pytest.mark.parametrize("M", [1, RDNA4_FP8_DECODE_MAX_TOKENS])
def test_matches_triton_block_fp8(E, K, inter, top_k, M):
    """Same tensors through `TritonExperts`, the path the kernel replaces:
    the same quantization points, so only summation order differs."""
    x, ids, wts, w = _setup(E, K, inter, top_k, M)
    out = _run(x, ids, wts, w)
    ref = _apply(_experts(TritonExperts, E, K, inter, top_k, w), x, w, ids, wts)
    assert _rel_err(out, ref) < TOL


def test_masked_slots_are_skipped():
    E, K, inter, top_k = 8, 256, 128, 4
    x, ids, wts, w = _setup(E, K, inter, top_k, 4)
    ids[0, 1] = -1
    ids[2, :] = -1
    ids[3, 3] = E
    out = _run(x, ids, wts, w)
    assert torch.all(out[2] == 0)
    assert _rel_err(out, _reference(x, ids, wts, *_deq(w))) < TOL


def test_repeated_expert_and_zero_input():
    E, K, inter, top_k = 8, 256, 128, 4
    x, ids, wts, w = _setup(E, K, inter, top_k, 2)
    ids[:] = 3
    out = _run(x, ids, wts, w)
    assert _rel_err(out, _reference(x, ids, wts, *_deq(w))) < TOL
    assert torch.all(_run(torch.zeros_like(x), ids, wts, w) == 0)


def test_deterministic():
    x, ids, wts, w = _setup(16, 2048, 256, 8, 4)
    first = _run(x, ids, wts, w)
    for _ in range(3):
        assert torch.equal(_run(x, ids, wts, w), first)


def test_top_k_up_to_16():
    E, K, inter, top_k = 32, 512, 256, 16
    x, ids, wts, w = _setup(E, K, inter, top_k, 2)
    out = _run(x, ids, wts, w)
    assert _rel_err(out, _reference(x, ids, wts, *_deq(w))) < TOL


def test_int64_topk_ids():
    E, K, inter, top_k = 16, 512, 256, 4
    x, ids, wts, w = _setup(E, K, inter, top_k, 4)
    assert torch.equal(_run(x, ids.long(), wts, w), _run(x, ids, wts, w))


def test_expert_map():
    """Global ids go through expert_map; experts of other ranks (-1) are
    skipped."""
    E_global, K, inter, top_k = 16, 256, 128, 4
    x, ids, wts, w = _setup(E_global, K, inter, top_k, 6)
    local = torch.arange(E_global, device=device) % 2 == 0  # this rank: even ids
    expert_map = torch.full((E_global,), -1, dtype=torch.int32, device=device)
    expert_map[local] = torch.arange(int(local.sum()), dtype=torch.int32, device=device)
    sel = local.nonzero().flatten()
    out = _run(x, ids, wts, tuple(t[sel] for t in w), expert_map=expert_map)
    masked = torch.where(local[ids.long()], ids, torch.full_like(ids, -1))
    assert _rel_err(out, _reference(x, masked, wts, *_deq(w))) < TOL


def test_workspace_too_small_is_rejected():
    E, K, inter, top_k = 8, 256, 128, 4
    x, ids, wts, w = _setup(E, K, inter, top_k, 2)
    small = torch.empty(
        moe_fp8_block_decode_workspace_bytes(2, top_k, inter) - 16,
        dtype=torch.uint8,
        device=device,
    )
    with pytest.raises(RuntimeError, match="workspace"):
        _run(x, ids, wts, w, workspace=small)


@pytest.mark.parametrize(
    "K,inter,top_k,match",
    [
        (192, 128, 2, "multiples of 128"),
        (256, 192, 2, "multiples of 128"),
        (7168, 256, 2, "unsupported hidden size"),
        (256, 128, 17, "top_k"),
    ],
)
def test_unsupported_shapes_are_rejected(K, inter, top_k, match):
    E = max(top_k, 2)

    def zeros(*shape, dtype):
        return torch.zeros(shape, dtype=dtype, device=device)

    with pytest.raises(RuntimeError, match=match):
        ops.moe_fp8_block_decode_rdna4(
            zeros(1, K, dtype=torch.bfloat16),
            zeros(1, K, dtype=FP8),
            zeros(1, K // BLOCK, dtype=torch.float32),
            zeros(1, top_k, dtype=torch.int32),
            zeros(1, top_k, dtype=torch.float32),
            None,
            zeros(top_k * inter * 4, dtype=torch.uint8),
            zeros(E, 2 * inter, K, dtype=FP8),
            zeros(E, 2 * inter // BLOCK, K // BLOCK, dtype=torch.float32),
            zeros(E, K, inter, dtype=FP8),
            zeros(E, K // BLOCK, inter // BLOCK, dtype=torch.float32),
        )


@pytest.mark.parametrize(
    "dim,supported",
    [
        (128, True),  # 8 chunks: 8 lanes per row
        (256, True),  # 16 chunks: 16 lanes
        (384, True),  # 24 chunks: 8 lanes x 3
        (512, True),
        (640, True),  # 40 chunks: 8 lanes x 5
        (768, True),  # 48 chunks: 16 lanes x 3
        (1536, True),  # 96 chunks: 32 lanes x 3
        (2048, True),
        (4096, True),
        (192, False),  # not a multiple of the 128 quantization block
        (7168, False),  # 448 chunks: 32 lanes x 14, not instantiated
    ],
)
def test_chunk_layout_supported(dim, supported):
    assert _chunk_layout_supported(dim) is supported


# ------------------------------------------------ through Rdna4Fp8BlockDecodeExperts


def _experts(cls, E, K, inter, top_k, w, num_experts=None):
    moe_config = make_dummy_moe_config(
        num_experts=num_experts or E,
        num_local_experts=E,
        experts_per_token=top_k,
        hidden_dim=K,
        intermediate_size=inter,
        in_dtype=torch.bfloat16,
    )
    quant_config = fp8_w8a8_moe_quant_config(
        w1_scale=w[1], w2_scale=w[3], block_shape=[BLOCK, BLOCK]
    )
    return cls(moe_config, quant_config)


def _apply(
    experts,
    x,
    w,
    ids,
    wts,
    expert_map=None,
    global_num_experts=-1,
    router_on_input=False,
):
    w13, w2 = w[0], w[2]
    M, K = x.shape
    ws13_shape, ws2_shape, out_shape = experts.workspace_shapes(
        M, w13.size(1), K, ids.size(1), global_num_experts, w13.size(0), None,
        MoEActivation.SILU,
    )  # fmt: skip
    ws13 = torch.empty(ws13_shape, dtype=x.dtype, device=device)
    ws2 = torch.empty(ws2_shape, dtype=x.dtype, device=device)
    out = torch.zeros(out_shape, dtype=x.dtype, device=device)
    aq, a_scale = _quantize_input(x)
    experts.apply(
        out, aq, w13, w2, wts, ids, MoEActivation.SILU, global_num_experts,
        expert_map, a_scale, None, ws13, ws2, None, router_on_input,
    )  # fmt: skip
    return out


@pytest.mark.parametrize("E,K,inter,top_k", SHAPES)
@pytest.mark.parametrize("M", [1, 3, RDNA4_FP8_DECODE_MAX_TOKENS])
def test_apply_decodes_and_matches_triton(decode_calls, E, K, inter, top_k, M):
    x, ids, wts, w = _setup(E, K, inter, top_k, M)
    out = _apply(
        _experts(Rdna4Fp8BlockDecodeExperts, E, K, inter, top_k, w), x, w, ids, wts
    )
    assert len(decode_calls) == 1
    ref = _apply(_experts(TritonExperts, E, K, inter, top_k, w), x, w, ids, wts)
    assert _rel_err(out, ref) < TOL
    assert _rel_err(out, _reference(x, ids, wts, *_deq(w))) < TOL


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_apply_output_dtype(decode_calls, dtype):
    E, K, inter, top_k = 16, 512, 256, 4
    x, ids, wts, w = _setup(E, K, inter, top_k, 2)
    x = x.to(dtype)
    out = _apply(
        _experts(Rdna4Fp8BlockDecodeExperts, E, K, inter, top_k, w), x, w, ids, wts
    )
    assert out.dtype == dtype and len(decode_calls) == 1
    ref = _reference(x, ids, wts, *_deq(w), dtype)
    assert _rel_err(out, ref) < TOL


def test_apply_falls_back_to_triton_above_max_tokens(decode_calls):
    E, K, inter, top_k = 16, 512, 256, 4
    M = RDNA4_FP8_DECODE_MAX_TOKENS + 1
    x, ids, wts, w = _setup(E, K, inter, top_k, M)
    out = _apply(
        _experts(Rdna4Fp8BlockDecodeExperts, E, K, inter, top_k, w), x, w, ids, wts
    )
    ref = _apply(_experts(TritonExperts, E, K, inter, top_k, w), x, w, ids, wts)
    assert not decode_calls
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_apply_falls_back_with_router_weight_on_input(decode_calls):
    E, K, inter, top_k = 16, 512, 256, 1
    x, ids, wts, w = _setup(E, K, inter, top_k, 2)
    kwargs = dict(router_on_input=True)
    out = _apply(
        _experts(Rdna4Fp8BlockDecodeExperts, E, K, inter, top_k, w),
        x,
        w,
        ids,
        wts,
        **kwargs,
    )
    ref = _apply(
        _experts(TritonExperts, E, K, inter, top_k, w), x, w, ids, wts, **kwargs
    )
    assert not decode_calls
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_apply_falls_back_for_unsupported_layout(decode_calls):
    """7168 = 448 chunks has no instantiated lane layout."""
    E, K, inter, top_k = 2, 7168, 256, 2
    x, ids, wts, w = _setup(E, K, inter, top_k, 1)
    out = _apply(
        _experts(Rdna4Fp8BlockDecodeExperts, E, K, inter, top_k, w), x, w, ids, wts
    )
    ref = _apply(_experts(TritonExperts, E, K, inter, top_k, w), x, w, ids, wts)
    assert not decode_calls
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_apply_expert_map(decode_calls):
    """EP: global ids are remapped and remote experts (-1) contribute 0, as in
    the Triton path."""
    E_global, K, inter, top_k = 16, 512, 256, 4
    x, ids, wts, w = _setup(E_global, K, inter, top_k, 4)
    local = torch.arange(E_global, device=device) >= E_global // 2  # upper half
    expert_map = torch.full((E_global,), -1, dtype=torch.int32, device=device)
    expert_map[local] = torch.arange(int(local.sum()), dtype=torch.int32, device=device)
    sel = local.nonzero().flatten()
    w_local = tuple(t[sel] for t in w)
    E = int(local.sum())
    kwargs = dict(expert_map=expert_map, global_num_experts=E_global)
    out = _apply(
        _experts(Rdna4Fp8BlockDecodeExperts, E, K, inter, top_k, w_local, E_global),
        x, w_local, ids, wts, **kwargs,
    )  # fmt: skip
    ref = _apply(
        _experts(TritonExperts, E, K, inter, top_k, w_local, E_global),
        x, w_local, ids, wts, **kwargs,
    )  # fmt: skip
    assert len(decode_calls) == 1
    assert _rel_err(out, ref) < TOL


def test_apply_fused_shared_expert(decode_calls):
    """A fused shared expert is an extra row of w13/w2 that every token selects."""
    E_routed, K, inter, top_k = 16, 512, 256, 4
    x, ids, wts, w = _setup(E_routed + 1, K, inter, top_k, 4)
    ids = ids % E_routed
    ids[:, -1] = E_routed  # the shared expert slot
    E = E_routed + 1
    out = _apply(
        _experts(Rdna4Fp8BlockDecodeExperts, E, K, inter, top_k, w), x, w, ids, wts
    )
    ref = _apply(_experts(TritonExperts, E, K, inter, top_k, w), x, w, ids, wts)
    assert len(decode_calls) == 1
    assert _rel_err(out, ref) < TOL


@pytest.mark.usefixtures("workspace_init")
def test_modular_kernel_end_to_end(decode_calls):
    """prepare() quantizes the activations; the experts see them as the HIP
    kernel expects (contiguous fp32 [M, K/128] scales)."""
    E, K, inter, top_k = 16, 2048, 256, 8
    x, ids, wts, w = _setup(E, K, inter, top_k, 4)
    moe_config = make_dummy_moe_config(
        num_experts=E,
        experts_per_token=top_k,
        hidden_dim=K,
        intermediate_size=inter,
    )
    quant_config = fp8_w8a8_moe_quant_config(
        w1_scale=w[1], w2_scale=w[3], block_shape=[BLOCK, BLOCK]
    )
    outs = {}
    for cls in (Rdna4Fp8BlockDecodeExperts, TritonExperts):
        kernel = make_fp8_moe_kernel(
            quant_config, moe_config, cls, Fp8MoeBackend.TRITON
        )
        outs[cls] = kernel.apply(
            x, w[0], w[2], wts, ids, MoEActivation.SILU, E, None, False
        )
    assert len(decode_calls) == 1
    assert _rel_err(outs[Rdna4Fp8BlockDecodeExperts], outs[TritonExperts]) < TOL


# ------------------------------------------------------------- support checks


def test_supports_only_the_block_fp8_scheme():
    cls = Rdna4Fp8BlockDecodeExperts
    assert cls._supports_quant_scheme(kFp8Static128BlockSym, kFp8Dynamic128Sym)
    refined = create_fp8_quant_key(static=True, group_shape=GroupShape(128, 64))
    for weight_key, act_key in [
        (None, None),
        (kFp8StaticTensorSym, kFp8DynamicTokenSym),
        (kFp8Static128BlockSym, kFp8DynamicTokenSym),
        (refined, kFp8Dynamic128Sym),
    ]:
        assert not cls._supports_quant_scheme(weight_key, act_key)
    assert cls._supports_activation(MoEActivation.SILU)
    assert not cls._supports_activation(MoEActivation.GELU)
    assert cls._supports_shape(2048) and not cls._supports_shape(7168)


def test_workspace_holds_h():
    """workspace2 of the Triton parent already covers fp32 h at decode size;
    workspace_shapes keeps it that way for any dtype."""
    E, K, inter, top_k = 8, 256, 128, 8
    _, _, _, w = _setup(E, K, inter, top_k, 1)
    experts = _experts(Rdna4Fp8BlockDecodeExperts, E, K, inter, top_k, w)
    for M in range(1, RDNA4_FP8_DECODE_MAX_TOKENS + 1):
        _, ws2, _ = experts.workspace_shapes(
            M, 2 * inter, K, top_k, E, E, None, MoEActivation.SILU
        )
        itemsize = experts.workspace_dtype(torch.bfloat16).itemsize
        assert torch.Size(
            ws2
        ).numel() * itemsize >= moe_fp8_block_decode_workspace_bytes(M, top_k, inter)
