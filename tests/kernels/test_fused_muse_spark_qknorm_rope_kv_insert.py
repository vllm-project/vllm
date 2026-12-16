# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

import vllm._custom_ops as ops
import vllm.models.muse_spark.common.ops.fused_qk_norm_rope_kv as fused_ops
from vllm.platforms import current_platform

HEAD_DIM = 64


pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike() or not torch.cuda.is_available(),
    reason="Muse Spark kernel requires a CUDA or ROCm GPU",
)


def make_cos_sin_cache(max_pos, rotary_dim, base, device, dtype=torch.float32):
    """The table `RotaryEmbedding` builds: cos||sin, fp32 for Muse-Spark."""
    inv_freq = 1.0 / (
        base
        ** (
            torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device)
            / rotary_dim
        )
    )
    t = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype)


def qk_norm_rope_ref(x, positions, cos_sin_cache, rotary_dim, eps):
    """fp32 reference for one q or k branch, rounded once; no table means NoPE."""
    out = x.float()
    out = out * torch.rsqrt(out.pow(2).mean(dim=-1, keepdim=True) + eps)
    if cos_sin_cache is not None:
        half = rotary_dim // 2
        cs = cos_sin_cache[positions].float()
        cos = cs[..., :half].unsqueeze(1)
        sin = cs[..., half:].unsqueeze(1)
        # GPT-J interleaved: the rotated pair is (2i, 2i+1).
        x0 = out[..., :rotary_dim:2]
        x1 = out[..., 1:rotary_dim:2]
        out = out.clone()
        out[..., :rotary_dim:2] = x0 * cos - x1 * sin
        out[..., 1:rotary_dim:2] = x0 * sin + x1 * cos
    return out.to(x.dtype)


def assert_fp8_cache_close(got, expected, exact_fraction=0.999):
    """Compare raw cache codes in the platform's FP8 encoding."""
    diff = (got.int() - expected.int()).abs()
    within = diff <= 1
    assert bool(within.all()), (
        f"fp8 cache differs by more than one code in {int((~within).sum())} "
        f"of {diff.numel()} elements"
    )
    exact = float((diff == 0).float().mean())
    assert exact >= exact_fraction, (
        f"only {exact:.5f} of the fp8 cache is bit-identical to "
        f"reshape_and_cache_flash, expected at least {exact_fraction}"
    )


def make_case(num_tokens, nq, nkv, dtype, device, with_gate=True, seed=0):
    torch.manual_seed(seed)
    qsz, kvsz = nq * HEAD_DIM, nkv * HEAD_DIM
    gate = qsz if with_gate else 0
    qkv = torch.randn(num_tokens, qsz + 2 * kvsz + gate, dtype=dtype, device=device)
    return qkv, qsz, kvsz, gate


def split_qkv(qkv, qsz, kvsz, gate):
    return qkv.split([qsz, kvsz, kvsz, gate], dim=-1)


def check_qk_norm_rope(
    num_tokens,
    nq,
    nkv,
    dtype,
    use_rope,
    rotary_dim=HEAD_DIM,
    with_gate=True,
    rope_dtype=torch.float32,
):
    device, eps, max_pos = "cuda", 1e-5, 4096

    qkv, qsz, kvsz, gate = make_case(num_tokens, nq, nkv, dtype, device, with_gate)
    qkv_orig = qkv.clone()
    cos_sin = (
        make_cos_sin_cache(max_pos, rotary_dim, 500_000.0, device, rope_dtype)
        if use_rope
        else None
    )
    positions = torch.randint(
        0, max_pos, (num_tokens,), dtype=torch.int64, device=device
    )

    ops.fused_muse_spark_qknorm_rope_kv_insert(
        qkv,
        positions,
        nq,
        nkv,
        HEAD_DIM,
        eps,
        cos_sin_cache=cos_sin,
        rotary_dim=rotary_dim if use_rope else 0,
    )

    q_out, k_out, v_out, og_out = split_qkv(qkv, qsz, kvsz, gate)
    q_in, k_in, v_in, og_in = split_qkv(qkv_orig, qsz, kvsz, gate)

    q_ref = qk_norm_rope_ref(
        q_in.view(num_tokens, nq, HEAD_DIM), positions, cos_sin, rotary_dim, eps
    ).view(num_tokens, qsz)
    k_ref = qk_norm_rope_ref(
        k_in.view(num_tokens, nkv, HEAD_DIM), positions, cos_sin, rotary_dim, eps
    ).view(num_tokens, kvsz)

    # rsqrtf and lane summation order cost a couple of fp32 ulp, well inside
    # one ulp of the stored dtype.
    torch.testing.assert_close(q_out, q_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(k_out, k_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(v_out, v_in, rtol=0, atol=0)
    torch.testing.assert_close(og_out, og_in, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_rope", [True, False])
def test_qk_norm_rope(dtype, use_rope):
    check_qk_norm_rope(17, 32, 4, dtype, use_rope)


@pytest.mark.parametrize(
    "num_tokens,variant",
    [
        pytest.param(64, {"rotary_dim": 32}, id="partial_rotary_dim"),
        # A [q | k | v] row (no o-gate) is addressed by its own stride.
        pytest.param(33, {"with_gate": False}, id="no_gate_row"),
        pytest.param(128, {"rope_dtype": torch.bfloat16}, id="bf16_cos_sin_cache"),
    ],
)
def test_qk_norm_rope_layout_variants(num_tokens, variant):
    check_qk_norm_rope(num_tokens, 32, 4, torch.bfloat16, True, **variant)


# Cover narrow/wide head groups for TP4/TP8 and the one-chunk-per-token case.
@pytest.mark.parametrize(
    "num_tokens,nq,nkv,kv_cache_dtype,use_rope",
    [
        pytest.param(1, 32, 4, "auto", True, id="tp4-decode"),
        pytest.param(1, 16, 2, "fp8", False, id="tp8-decode-fp8-nope"),
        pytest.param(1025, 32, 4, "auto", True, id="tp4-group2"),
        pytest.param(1025, 32, 4, "fp8", True, id="tp4-group2-fp8"),
        pytest.param(1537, 32, 4, "auto", True, id="tp4-group4"),
        pytest.param(1537, 32, 4, "auto", False, id="tp4-nope"),
        pytest.param(3073, 16, 2, "auto", True, id="tp8-group4"),
        pytest.param(3073, 16, 2, "fp8", False, id="tp8-fp8-nope"),
        pytest.param(40000, 2, 1, "auto", True, id="single-chunk-per-token"),
    ],
)
def test_kv_insert(num_tokens, nq, nkv, kv_cache_dtype, use_rope):
    device, dtype, eps = "cuda", torch.bfloat16, 1e-5
    rotary_dim, max_pos, block_size = HEAD_DIM, 4096, 16

    qkv, qsz, kvsz, gate = make_case(num_tokens, nq, nkv, dtype, device, seed=1)
    qkv_orig = qkv.clone()
    cos_sin = (
        make_cos_sin_cache(max_pos, rotary_dim, 500_000.0, device) if use_rope else None
    )
    positions = torch.randint(
        0, max_pos, (num_tokens,), dtype=torch.int64, device=device
    )

    num_blocks = (num_tokens + block_size - 1) // block_size + 1
    storage = torch.uint8 if kv_cache_dtype == "fp8" else dtype
    kv_cache = torch.zeros(
        num_blocks, nkv, block_size, 2 * HEAD_DIM, dtype=storage, device=device
    )
    slot_mapping = torch.randperm(
        num_blocks * block_size, dtype=torch.int64, device=device
    )[:num_tokens]
    if num_tokens > 1:
        # -1 marks a token the scheduler did not place; the kernel must skip it
        # and leave the cache alone.
        slot_mapping[::3] = -1

    # Non-unit scales, so a kernel that ignored them would fail loudly.
    k_scale = torch.tensor(0.37, dtype=torch.float32, device=device)
    v_scale = torch.tensor(1.83, dtype=torch.float32, device=device)

    ops.fused_muse_spark_qknorm_rope_kv_insert(
        qkv,
        positions,
        nq,
        nkv,
        HEAD_DIM,
        eps,
        cos_sin_cache=cos_sin,
        rotary_dim=rotary_dim if use_rope else 0,
        slot_mapping=slot_mapping,
        kv_cache=kv_cache,
        block_size=block_size,
        kv_cache_dtype=kv_cache_dtype,
        k_scale=k_scale if kv_cache_dtype != "auto" else None,
        v_scale=v_scale if kv_cache_dtype != "auto" else None,
    )

    q_out, k_out, v_out, og_out = split_qkv(qkv, qsz, kvsz, gate)
    q_in, k_in, v_in, og_in = split_qkv(qkv_orig, qsz, kvsz, gate)

    q_ref = qk_norm_rope_ref(
        q_in.view(num_tokens, nq, HEAD_DIM), positions, cos_sin, rotary_dim, eps
    ).view(num_tokens, qsz)
    k_ref = qk_norm_rope_ref(
        k_in.view(num_tokens, nkv, HEAD_DIM), positions, cos_sin, rotary_dim, eps
    ).view(num_tokens, kvsz)
    torch.testing.assert_close(q_out, q_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(k_out, k_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(v_out, v_in, rtol=0, atol=0)
    torch.testing.assert_close(og_out, og_in, rtol=0, atol=0)

    expected = torch.zeros_like(kv_cache)
    exp_k, exp_v = expected.transpose(1, 2).split(HEAD_DIM, dim=-1)
    ops.reshape_and_cache_flash(
        k_out.view(num_tokens, nkv, HEAD_DIM),
        v_out.view(num_tokens, nkv, HEAD_DIM),
        exp_k,
        exp_v,
        slot_mapping,
        kv_cache_dtype,
        k_scale,
        v_scale,
    )
    if kv_cache_dtype == "auto":
        torch.testing.assert_close(kv_cache, expected, rtol=0, atol=0)
    else:
        assert_fp8_cache_close(kv_cache, expected)


# The fused Q output requires E4M3FN; scaled_fp8_quant uses the platform dtype.
@pytest.mark.skipif(
    current_platform.is_rocm() and current_platform.fp8_dtype() != torch.float8_e4m3fn,
    reason="Fused E4M3FN Q output cannot be compared with ROCm FNUZ quantization",
)
@pytest.mark.parametrize(
    "head_dim,num_tokens,rotary_fraction,use_cuda_graph",
    [
        pytest.param(64, 17, 0, False, id="head64-nope"),
        pytest.param(128, 17, 0.5, False, id="head128-partial-rope"),
        pytest.param(256, 17, 0, False, id="head256-nope"),
        pytest.param(256, 3073, 0.5, False, id="head256-partial-rope-large"),
        pytest.param(64, 3073, 0.5, True, id="graph-rope"),
        pytest.param(64, 3073, 0, True, id="graph-nope"),
    ],
)
def test_fused_query_quant_matches_separate_quant(
    head_dim, num_tokens, rotary_fraction, use_cuda_graph
):
    """Preserve the rounding boundary, scales, padded Q, and KV/gate writes."""
    torch.manual_seed(42)
    nq, nkv, block_size = 16, 2, 16
    qsz, kvsz = nq * head_dim, nkv * head_dim
    qkv = torch.randn(num_tokens, 2 * (qsz + kvsz), device="cuda", dtype=torch.bfloat16)
    original = qkv.clone()
    reference = qkv.clone()
    q_fp8 = torch.empty(num_tokens, qsz, device="cuda", dtype=torch.float8_e4m3fn)
    positions = torch.arange(num_tokens, device="cuda", dtype=torch.int64)
    rotary_dim = int(head_dim * rotary_fraction)
    cos_sin = (
        make_cos_sin_cache(num_tokens, rotary_dim, 500_000.0, "cuda")
        if rotary_dim
        else None
    )
    cache = torch.zeros(
        (num_tokens + block_size - 1) // block_size,
        nkv,
        block_size,
        2 * head_dim,
        device="cuda",
        dtype=torch.uint8,
    )
    expected_cache = torch.zeros_like(cache)
    slots = positions.clone()
    slots[::3] = -1
    # Small enough that part of Q saturates the e4m3 range.
    scale = torch.tensor(0.001, device="cuda", dtype=torch.float32)
    kwargs = dict(
        cos_sin_cache=cos_sin,
        rotary_dim=rotary_dim,
        slot_mapping=slots,
        block_size=block_size,
        kv_cache_dtype="fp8",
        k_scale=torch.tensor(0.37, device="cuda"),
        v_scale=torch.tensor(1.83, device="cuda"),
    )
    ops.fused_muse_spark_qknorm_rope_kv_insert(
        reference,
        positions,
        nq,
        nkv,
        head_dim,
        1e-5,
        kv_cache=expected_cache,
        **kwargs,
    )
    expected_q, _ = ops.scaled_fp8_quant(reference[:, :qsz], scale=scale)

    def run():
        qkv.copy_(original)
        ops.fused_muse_spark_qknorm_rope_kv_insert(
            qkv,
            positions,
            nq,
            nkv,
            head_dim,
            1e-5,
            kv_cache=cache,
            q_fp8_out=q_fp8,
            q_scale=scale,
            **kwargs,
        )

    run()
    if use_cuda_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        qkv.zero_()
        cache.zero_()
        q_fp8.zero_()
        graph.replay()
    torch.testing.assert_close(
        q_fp8.view(torch.uint8), expected_q.view(torch.uint8), rtol=0, atol=0
    )
    torch.testing.assert_close(cache, expected_cache, rtol=0, atol=0)
    torch.testing.assert_close(qkv[:, :qsz], original[:, :qsz], rtol=0, atol=0)
    torch.testing.assert_close(qkv[:, qsz:], reference[:, qsz:], rtol=0, atol=0)


def test_fused_kv_insert_requires_backend_bypass_support(monkeypatch):
    monkeypatch.setattr(
        fused_ops,
        "get_current_vllm_config",
        lambda: SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=1)
        ),
    )
    backend = SimpleNamespace(
        forward_includes_kv_cache_update=False,
        supports_kv_cache_update_bypass=False,
    )
    attn_layer = SimpleNamespace(
        attn_backend=backend,
        kv_sharing_target_layer_name=None,
        kv_cache_dtype="auto",
    )

    assert not fused_ops.supports_fused_kv_insert(attn_layer)
    backend.supports_kv_cache_update_bypass = True
    assert fused_ops.supports_fused_kv_insert(attn_layer)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm backend gate")
def test_rocm_aiter_fa_takes_the_fused_kv_insert(monkeypatch):
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.backends.rocm_aiter_fa import AiterFlashAttentionBackend

    monkeypatch.setattr(
        fused_ops,
        "get_current_vllm_config",
        lambda: SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=1)
        ),
    )
    attn_layer = SimpleNamespace(
        attn_backend=AiterFlashAttentionBackend,
        kv_sharing_target_layer_name=None,
        kv_cache_dtype="auto",
    )
    # The kernel writes the packed [B, H, N, 2*hd] page, so the backend only
    # accepts the bypass outside the shuffle layout.
    shuffle = rocm_aiter_ops.is_shuffle_kv_cache_enabled()
    assert AiterFlashAttentionBackend.supports_kv_cache_update_bypass is not shuffle
    assert fused_ops.supports_fused_kv_insert(attn_layer) is not shuffle


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm compile boundary")
def test_rocm_compiled_caller_keeps_the_kv_insert(monkeypatch):
    from vllm.models.muse_spark.amd import model as amd_model

    kv_cache = torch.zeros(4, 1, 16, 128, device="cuda", dtype=torch.bfloat16)
    attn_layer = SimpleNamespace(
        attn_backend=SimpleNamespace(get_name=lambda: "ROCM_AITER_FA"),
        kv_cache_dtype="auto",
    )
    slot_mapping: list[torch.Tensor | None] = [None]
    inserted: list[bool] = []

    monkeypatch.setattr(
        fused_ops,
        "get_attention_context",
        lambda layer_name: (None, attn_layer, kv_cache, slot_mapping[0]),
    )
    monkeypatch.setattr(
        fused_ops.ops,
        "fused_muse_spark_qknorm_rope_kv_insert",
        lambda *args, **kwargs: inserted.append("slot_mapping" in kwargs),
    )

    @torch.compile(backend="eager", fullgraph=True)
    def forward(qkv: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        amd_model.rocm_fused_qk_norm_rope_kv_insert(
            qkv, positions, None, "layer", 1, 1, HEAD_DIM, 0, 1e-5
        )
        return qkv + 1

    qkv = torch.zeros(2, 4 * HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    positions = torch.zeros(2, device="cuda", dtype=torch.int64)
    forward(qkv, positions)
    slot_mapping[0] = torch.arange(2, device="cuda", dtype=torch.int64)
    with torch.compiler.set_stance("fail_on_recompile"):
        forward(qkv, positions)

    assert inserted == [False, True]


@pytest.mark.parametrize(
    "prefill_tokens,decode_tokens,prefill_dtype,decode_dtype,expected_fp8",
    [
        (0, 2, torch.bfloat16, torch.float8_e4m3fn, True),
        (2, 0, torch.float8_e4m3fn, torch.bfloat16, True),
        (1, 1, torch.float8_e4m3fn, torch.float8_e4m3fn, True),
        (1, 1, torch.float8_e4m3fn, torch.bfloat16, False),
        (0, 2, torch.float8_e4m3fn, torch.bfloat16, False),
    ],
)
def test_query_fusion_respects_attention_metadata(
    monkeypatch,
    prefill_tokens,
    decode_tokens,
    prefill_dtype,
    decode_dtype,
    expected_fp8,
):
    from vllm.v1.attention.backends.flashinfer import FlashInferMetadata

    metadata = FlashInferMetadata(
        kv_cache_layout=None,
        num_actual_tokens=2,
        q_data_type_prefill=prefill_dtype,
        q_data_type_decode=decode_dtype,
        num_decodes=decode_tokens,
        num_decode_tokens=decode_tokens,
        num_prefills=int(prefill_tokens > 0),
        num_prefill_tokens=prefill_tokens,
        causal=True,
        prefill=None,
        decode=None,
    )
    layer = SimpleNamespace(
        attn_backend=SimpleNamespace(get_name=lambda: "FLASHINFER"),
        kv_cache_dtype="fp8",
        _q_scale=torch.tensor(0.37, device="cuda"),
    )
    monkeypatch.setattr(
        fused_ops,
        "get_attention_context",
        lambda _: (metadata, layer, torch.empty(0, device="cuda"), None),
    )
    qkv = torch.randn(2, 20 * HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    ref = qkv.clone()
    positions = torch.arange(2, device="cuda", dtype=torch.int64)
    ops.fused_muse_spark_qknorm_rope_kv_insert(ref, positions, 16, 2, HEAD_DIM, 1e-5)
    q_fp8 = fused_ops.fused_qk_norm_rope_kv_insert(
        qkv,
        positions,
        None,
        "layer",
        16,
        2,
        HEAD_DIM,
        0,
        1e-5,
    )
    assert (q_fp8 is not None) == expected_fp8
    if expected_fp8:
        assert q_fp8 is not None
        expected_q, _ = ops.scaled_fp8_quant(ref[:, : 16 * HEAD_DIM], layer._q_scale)
        torch.testing.assert_close(q_fp8.float(), expected_q.float(), rtol=0, atol=0)
    else:
        torch.testing.assert_close(qkv, ref, rtol=0, atol=0)


def test_attention_accepts_fused_fp8_query_without_requantizing(monkeypatch):
    """The model's FP8 Q must reach attention unchanged with BF16 output."""
    from vllm.model_executor.layers.attention import attention as attention_module

    layer = attention_module.Attention.__new__(attention_module.Attention)
    torch.nn.Module.__init__(layer)
    layer.kv_cache_dtype = "fp8"
    layer.impl = SimpleNamespace(supports_quant_query_input=True)
    layer.num_heads = 16
    layer.head_size = layer.head_size_v = HEAD_DIM
    layer.layer_name = "layer"
    layer.use_direct_call = True
    layer.attn_backend = SimpleNamespace(forward_includes_kv_cache_update=False)
    layer.kv_sharing_target_layer_name = None

    def unexpected_quant(*args):
        pytest.fail("an already quantized query must not be quantized again")

    layer.query_quant = unexpected_quant
    query = torch.randn(2, 16 * HEAD_DIM, device="cuda").to(torch.float8_e4m3fn)

    def attend(q, k, v, output, *args, **kwargs):
        assert q.data_ptr() == query.data_ptr()
        assert q.dtype == torch.float8_e4m3fn
        assert output.dtype == torch.bfloat16
        output.copy_(q)

    monkeypatch.setattr(attention_module, "unified_attention_with_output", attend)
    result = layer(query, None, None, output_dtype=torch.bfloat16)
    torch.testing.assert_close(result, query.bfloat16(), rtol=0, atol=0)


@pytest.mark.skipif(
    current_platform.is_rocm() and current_platform.fp8_dtype() != torch.float8_e4m3fn,
    reason="Fused E4M3FN Q output cannot be compared with ROCm FNUZ quantization",
)
@pytest.mark.parametrize("num_tokens", [1, 37, 3073])
@pytest.mark.parametrize("use_rope", [True, False], ids=["rope", "nope"])
def test_norm_weights_match_qk_norm_rope_then_cache(num_tokens, use_rope):
    """With fp32 norm weights the fused op reproduces the path it replaces:
    fused_qk_norm_rope, reshape_and_cache_flash and the attention layer's Q
    quantization."""
    torch.manual_seed(0)
    head_dim, nq, nkv, block_size, eps, max_pos = 128, 8, 1, 16, 1e-6, 4096
    qsz, kvsz = nq * head_dim, nkv * head_dim
    qkv = torch.randn(num_tokens, qsz + 2 * kvsz, device="cuda", dtype=torch.bfloat16)
    reference = qkv.clone()
    q_weight = torch.rand(head_dim, device="cuda") + 0.5
    k_weight = torch.rand(head_dim, device="cuda") + 0.5
    cos_sin = make_cos_sin_cache(max_pos, head_dim, 1e6, "cuda") if use_rope else None
    positions = torch.randint(
        0, max_pos, (num_tokens,), dtype=torch.int64, device="cuda"
    )
    num_blocks = (num_tokens + block_size - 1) // block_size + 1
    slots = torch.randperm(num_blocks * block_size, device="cuda")[:num_tokens]
    slots[::3] = -1
    k_scale = torch.tensor(0.37, device="cuda")
    v_scale = torch.tensor(1.83, device="cuda")
    q_scale = torch.tensor(0.05, device="cuda")
    cache = torch.zeros(
        num_blocks, nkv, block_size, 2 * head_dim, device="cuda", dtype=torch.uint8
    )
    q_fp8 = torch.empty(num_tokens, qsz, device="cuda", dtype=torch.float8_e4m3fn)

    ops.fused_muse_spark_qknorm_rope_kv_insert(
        qkv,
        positions,
        nq,
        nkv,
        head_dim,
        eps,
        cos_sin_cache=cos_sin,
        rotary_dim=head_dim if use_rope else 0,
        slot_mapping=slots,
        kv_cache=cache,
        block_size=block_size,
        kv_cache_dtype="fp8",
        k_scale=k_scale,
        v_scale=v_scale,
        q_fp8_out=q_fp8,
        q_scale=q_scale,
        q_weight=q_weight,
        k_weight=k_weight,
    )

    ops.fused_qk_norm_rope(
        reference,
        nq,
        nkv,
        nkv,
        head_dim,
        eps,
        q_weight,
        k_weight,
        cos_sin,
        False,
        positions if use_rope else None,
    )
    expected_q, _ = ops.scaled_fp8_quant(reference[:, :qsz], scale=q_scale)
    expected_cache = torch.zeros_like(cache)
    exp_k, exp_v = expected_cache.transpose(1, 2).split(head_dim, dim=-1)
    ops.reshape_and_cache_flash(
        reference[:, qsz : qsz + kvsz].view(num_tokens, nkv, head_dim),
        reference[:, qsz + kvsz :].view(num_tokens, nkv, head_dim),
        exp_k,
        exp_v,
        slots,
        "fp8",
        k_scale,
        v_scale,
    )

    # The two kernels sum the norm's squares in different orders.
    torch.testing.assert_close(qkv[:, qsz:], reference[:, qsz:])
    assert_fp8_cache_close(q_fp8.view(torch.uint8), expected_q.view(torch.uint8))
    assert_fp8_cache_close(cache, expected_cache)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm backend gate")
@pytest.mark.parametrize(
    "layer_id,backend_bypass,kv_cache_dtype,monokernel,fused,bypass",
    [
        (0, True, "auto", False, True, True),
        (3, True, "auto", False, True, True),
        (0, False, "auto", False, False, False),
        (0, True, "fp8", False, True, True),
        # The ROCm KV-dtype dispatch has no E5M2 case.
        (0, True, "fp8_e5m2", False, False, False),
        # `--monokernel` writes K/V in its own launches and sets the bypass;
        # its stock steps keep passing K/V to the attention layer.
        (3, True, "auto", True, False, True),
        (3, True, "fp8_e5m2", True, False, True),
    ],
    ids=["swa", "global", "no-bypass", "fp8", "fp8_e5m2", "mono", "mono-fp8_e5m2"],
)
def test_rocm_ergo_attention_takes_the_fused_kv_insert(
    monkeypatch,
    dist_init,
    layer_id,
    backend_bypass,
    kv_cache_dtype,
    monokernel,
    fused,
    bypass,
):
    """Ergo's AMD attention writes K/V in the fused op and passes attention no
    K/V, unless the backend keeps its own KV write, the cache dtype is one
    the fused op cannot write, or `--monokernel` writes K/V itself."""
    from tests.v1.attention.utils import create_vllm_config
    from vllm.config import set_current_vllm_config
    from vllm.models.ergo.amd import attention as ergo_attention
    from vllm.models.ergo.amd.mono import runtime as mono_runtime
    from vllm.models.ergo.configs import ErgoConfig
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.backends.rocm_aiter_fa import AiterFlashAttentionBackend

    monkeypatch.setattr(
        AiterFlashAttentionBackend, "supports_kv_cache_update_bypass", backend_bypass
    )
    vllm_config = create_vllm_config(dtype="bfloat16")
    vllm_config.attention_config.backend = AttentionBackendEnum.ROCM_AITER_FA
    vllm_config.cache_config.cache_dtype = kv_cache_dtype
    vllm_config.kernel_config.monokernel = monokernel
    monkeypatch.setattr(mono_runtime, "launch_writes_kv", lambda config, layer_id: True)
    config = ErgoConfig(hidden_size=256, num_attention_heads=8, num_key_value_heads=1)
    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        layer = ergo_attention.ErgoAttention(
            config, layer_id, vllm_config.cache_config, None, f"layers.{layer_id}"
        )
    layer.wqkv.weight.data.normal_(std=0.02)
    layer.wo.weight.data.normal_(std=0.02)

    num_tokens, block_size = 5, vllm_config.cache_config.block_size
    storage = torch.bfloat16 if kv_cache_dtype == "auto" else torch.uint8
    kv_cache = torch.zeros(
        4, 1, block_size, 2 * config.head_dim, device="cuda", dtype=storage
    )
    slots = torch.arange(num_tokens, device="cuda", dtype=torch.int64)
    monkeypatch.setattr(
        ergo_attention,
        "get_attention_context",
        lambda _: (None, layer.attn, kv_cache, slots),
    )
    inserts: list[dict] = []
    insert = ops.fused_muse_spark_qknorm_rope_kv_insert

    def spy(*args, **kwargs):
        inserts.append(kwargs)
        insert(*args, **kwargs)

    monkeypatch.setattr(
        ergo_attention.ops, "fused_muse_spark_qknorm_rope_kv_insert", spy
    )
    attended: list[tuple] = []

    def attend(query, key, value, **kwargs):
        attended.append((key, value))
        return torch.zeros_like(query)

    monkeypatch.setattr(layer.attn, "forward", attend)

    positions = torch.arange(num_tokens, device="cuda", dtype=torch.int64)
    x = torch.randn(num_tokens, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    layer(positions, x)

    assert layer.fuse_kv_insert is fused
    assert layer.attn.kv_cache_update_bypass is bypass
    ((key, value),) = attended
    if fused:
        (kwargs,) = inserts
        assert kwargs["kv_cache"] is kv_cache and kwargs["slot_mapping"] is slots
        assert key is None and value is None
        assert kv_cache[0, :, :num_tokens].ne(0).any(dim=-1).all()
        assert not kv_cache[0, :, num_tokens:].any()
    else:
        assert not inserts
        assert key is not None and value is not None
