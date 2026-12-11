# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify native mixed FMHA against the real vLLM writer, not a simulated pack."""

from math import log
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def fi_backend():
    if torch.version.cuda is None:
        pytest.skip("requires CUDA builds of vLLM and FlashInfer, not a GPU")
    pytest.importorskip("flashinfer")
    from vllm.v1.attention.backends import flashinfer

    return flashinfer


@pytest.mark.parametrize(
    ("direct", "has_api", "dim", "expected"),
    [
        (True, True, 128, None),
        (True, True, 256, None),
        (True, True, 64, "head_size=128 or 256"),
        (True, False, 128, "lacks paged_fp8_k_nvfp4_v_fmha"),
        (False, True, 128, "registry does not advertise"),
    ],
)
def test_mixed_reader_requires_only_its_own_implementation(
    monkeypatch, direct, has_api, dim, expected, fi_backend
):
    import flashinfer as fi
    from flashinfer import artifacts

    flashinfer = fi_backend

    monkeypatch.setattr(flashinfer.envs, "VLLM_FLASHINFER_MIXED_KV_QMUL", direct)
    monkeypatch.setattr(
        fi, "paged_fp8_k_nvfp4_v_fmha", object if has_api else None, raising=False
    )

    def check_registry(*args):
        assert not direct, "direct attention must not consult a cubin registry"
        return False

    monkeypatch.setattr(
        artifacts, "supports_trtllm_gen_mixed_kv", check_registry, raising=False
    )
    reason = flashinfer.FlashInferBackend.supports_combination(
        dim,
        torch.bfloat16,
        "fp8_k_nvfp4_v",
        64,
        False,
        False,
        False,
        False,
        flashinfer.DeviceCapability(10, 3),
    )
    if expected is None:
        assert reason is None
    else:
        assert reason and expected in reason


def test_direct_reader_skips_trtllm_decode_workspace(monkeypatch, fi_backend):
    flashinfer = fi_backend
    monkeypatch.setattr(flashinfer.envs, "VLLM_FLASHINFER_MIXED_KV_QMUL", True)
    monkeypatch.setattr(
        flashinfer.envs, "VLLM_FLASHINFER_MIXED_KV_QMUL_PREFILL", "direct"
    )
    monkeypatch.setattr(
        flashinfer,
        "can_use_trtllm_attention",
        lambda *a, **kw: pytest.fail("direct decoder probed TRTLLM"),
    )
    monkeypatch.setattr(
        flashinfer.current_platform, "is_device_capability_family", lambda x: x == 100
    )
    config = SimpleNamespace(
        attention_config=SimpleNamespace(
            flashinfer_paged_backend="trtllm-gen",
            disable_flashinfer_q_quantization=False,
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )
    monkeypatch.setattr(flashinfer, "get_current_vllm_config_or_none", lambda: config)
    impl = flashinfer.FlashInferImpl(8, 128, 0.125, 2, None, None, "fp8_k_nvfp4_v")
    assert impl.supports_quant_query_input
    assert impl._multi_ctas_kv_counter_buffer is None


def test_direct_metadata_preserves_layout_and_device_views(fi_backend):
    builder = object.__new__(fi_backend.FlashInferMetadataBuilder)
    builder.is_kvcache_fp8_k_nvfp4_v = builder.use_mixed_qmul = True
    builder.use_doc_segments = False
    builder.mm_prefix_query_ranges = None
    layout = object()
    builder.cache_config = SimpleNamespace(get_resolved_kv_cache_layout=lambda: layout)
    builder.q_data_type_prefill = builder.q_data_type_decode = torch.float8_e4m3fn
    offsets = torch.tensor([0, 1, 4], dtype=torch.int32)
    common = SimpleNamespace(
        num_reqs=2,
        num_actual_tokens=4,
        causal=True,
        max_query_len=3,
        max_seq_len=84,
        seq_lens=torch.tensor([84, 19], dtype=torch.int32),
        block_table_tensor=torch.tensor([[2, 0], [1, -1]], dtype=torch.int32),
        query_start_loc_cpu=offsets,
        query_start_loc=offsets,
    )
    meta = builder.build(0, common)
    assert meta.kv_cache_layout is layout
    assert (meta.num_decode_tokens, meta.num_prefill_tokens) == (1, 3)
    batch = meta.mixed_qmul
    assert batch is not None and (batch.max_query_len, batch.max_seq_len) == (3, 84)
    assert batch.block_table.data_ptr() == common.block_table_tensor.data_ptr()
    assert batch.seq_lens.data_ptr() == common.seq_lens.data_ptr()
    assert batch.query_start_loc.data_ptr() == offsets.data_ptr()


@pytest.mark.parametrize("head_size", [128, 256])
@pytest.mark.parametrize("layout_name", ["LBHNC", "LBNHC"])
def test_mixed_allocator_page_capacity(fi_backend, head_size, layout_name):
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheTensor,
        KVQuantMode,
        create_kv_cache_views,
    )
    from vllm.v1.kv_cache_layout import KVCacheLayout

    elements = 64 * 2 * head_size
    budget = 450 * elements
    for mode, pages in (
        (KVQuantMode.FP8_PER_TENSOR, 225),
        (KVQuantMode.FP8_K_NVFP4_V, 288),
        (KVQuantMode.NVFP4, 400),
    ):
        spec = fi_backend.FlashInferBackend.customize_spec(
            AttentionSpec(
                block_size=64,
                num_kv_heads=2,
                head_size=head_size,
                dtype=torch.uint8,
                kv_quant_mode=mode,
            )
        )
        page = spec.page_size_bytes
        assert page * pages == budget
        raw = torch.zeros(2 * page, dtype=torch.int8)
        desc = KVCacheTensor(
            size=raw.numel(),
            layers=["attn"],
            layer_stride=raw.numel(),
            block_stride=page,
        )
        (view,) = create_kv_cache_views(raw, spec, 2, KVCacheLayout[layout_name], desc)
        view[1].fill_(1)
        assert not raw[:page].any()
        assert raw[page:].eq(1).all()


@pytest.mark.parametrize("pages,heads", [(1, 2), (3, 1), (1, 1)])
def test_staged_packed_v_words_preserve_singleton_views(pages, heads):
    from vllm.v1.attention.ops.flashinfer_mixed_kv_prefill import _packed_v_words

    raw = torch.randint(256, (2 + pages * 16384,), dtype=torch.uint8)
    strides = (1 if pages == 1 else 16384, 1 if heads == 1 else 4096, 64, 1)
    v = raw.as_strided((pages, heads, 64, 64), strides, 2)
    words = _packed_v_words(v)
    assert words is not None and words.data_ptr() == v.data_ptr()
    assert torch.equal(words.view(torch.uint8), v)
    # Never round away an offset or stride that changes an actual address.
    assert _packed_v_words(raw.as_strided(v.shape, v.stride(), 1)) is None
    for axis in (0, 1):
        if v.size(axis) > 1:
            used = list(strides)
            used[axis] -= 1
            assert _packed_v_words(raw.as_strided(v.shape, used, 2)) is None


def test_staged_prefill_budget_falls_back_before_allocation():
    from vllm.v1.attention.ops.flashinfer_mixed_kv_prefill import maybe_staged_prefill

    k = torch.empty(1, 2, 64, 128, dtype=torch.float8_e4m3fn)
    v, sf = torch.empty(1, 2, 64, 64), torch.empty(1, 2, 64, 8)
    table = torch.empty(1, 1, dtype=torch.int32).expand(32, 160)
    sentinel = torch.tensor(17.0)
    assert not maybe_staged_prefill(
        torch.empty(0, dtype=k.dtype),
        k,
        v,
        sf,
        table,
        sentinel,
        sentinel,
        sentinel,
        max_q_len=8,
        num_decodes=0,
        num_decode_tokens=0,
        qk_scale=1.0,
        v_scale=1.0,
        get_workspace=lambda: pytest.fail("must not allocate workspace"),
    )
    assert sentinel.item() == 17.0


def _exact_attention_inputs(dim, device):
    tokens, heads = 69, 2
    rng = torch.Generator(device=device).manual_seed(23)
    exponents = torch.randint(
        -3, 4, (tokens, heads, dim // 16), device=device, generator=rng
    )
    # Every group of 16 and its scale are exactly representable in NVFP4.
    v = (6 * (2.0**exponents)).repeat_interleave(16, -1).bfloat16()
    k = torch.zeros_like(v)
    positions = torch.arange(tokens, device=device)[:, None]
    kv_heads = torch.arange(heads, device=device)
    k[..., -1] = 2 * ((positions + kv_heads) % 2) - 1
    q = torch.zeros(tokens, heads * 4, dim, device=device)
    q[..., -1] = 2 * (torch.arange(heads * 4, device=device) % 2) - 1
    # Logits are +/-log(2): a matching sign has four times the other weight.
    w = torch.where(k[..., -1:].repeat_interleave(4, 1) == q[..., -1:], 4.0, 1.0)
    expected = (v.float().repeat_interleave(4, 1) * w).cumsum(0) / w.cumsum(0)
    return k, v, q.to(torch.float8_e4m3fn), expected


@pytest.mark.parametrize("dim", [128, 256])
def test_writer_reader_oracle_observes_last_key_lane(dim):
    k, v, q, expected = _exact_attention_inputs(dim, "cpu")
    keys = k.float().repeat_interleave(4, 1).transpose(0, 1)
    values = v.float().repeat_interleave(4, 1).transpose(0, 1)

    def attention(keys):
        return torch.nn.functional.scaled_dot_product_attention(
            q.float().transpose(0, 1), keys, values, is_causal=True, scale=log(2)
        ).transpose(0, 1)

    torch.testing.assert_close(attention(keys), expected)
    wrong = attention(torch.zeros_like(keys))
    # Last row is also the one-token decode case.
    assert not torch.allclose(wrong[-1], expected[-1], rtol=0.006, atol=0.01)


@pytest.mark.parametrize("dim,layout", [(128, "HND"), (256, "NHD")])
def test_vllm_packed_writer_to_qmul(dim, layout):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell")
    native = pytest.importorskip("flashinfer.attention.mixed_kv")
    from vllm import _custom_ops  # noqa: F401 (register the compiled cache ops)
    from vllm.utils.torch_utils import fp8_k_nvfp4_v_cache_split_views
    from vllm.v1.attention.ops.flashinfer_mixed_kv_prefill import maybe_staged_prefill

    device = "cuda"
    k, v, q, expected = _exact_attention_inputs(dim, device)
    tokens, heads, _ = k.shape
    pages, page = 3, 64
    width = dim + dim // 2 + dim // 16
    shape = (pages, heads, page, width)
    if layout == "HND":
        writer_cache = torch.zeros(shape, device=device, dtype=torch.uint8).transpose(
            1, 2
        )
    else:
        writer_cache = torch.zeros(
            (pages, page, heads, width), device=device, dtype=torch.uint8
        )
    # Unwritten K and scale bytes may encode NaNs, including within a live page.
    writer_cache.fill_(0x7F)
    slots = torch.arange(tokens, device=device)
    slots = torch.where(slots < page, 2 * page + slots, slots - page)
    scale = torch.tensor(0.5, device=device)
    torch.ops._C_cache_ops.reshape_and_cache_flash(
        k, v, writer_cache, writer_cache, slots, "fp8_k_nvfp4_v", scale, scale
    )
    views = fp8_k_nvfp4_v_cache_split_views(writer_cache, dim)
    k_cache, v_cache, sf = (x.transpose(1, 2) for x in views)
    out = torch.empty_like(q, dtype=torch.bfloat16)
    table = torch.tensor([[2, 0]], device=device, dtype=torch.int32)
    length = torch.tensor([tokens], device=device, dtype=torch.int32)
    for n in (tokens, 1):
        ptr = torch.tensor([0, n], device=device, dtype=torch.int32)
        native.paged_fp8_k_nvfp4_v_fmha(
            q[:n],
            k_cache,
            v_cache,
            sf,
            table,
            length,
            ptr,
            max_q_len=n,
            out=out[:n],
            qk_scale=0.5 * log(2),
            v_scale=0.5,
        )
        torch.testing.assert_close(
            out[:n].float(), expected[-n:], rtol=0.006, atol=0.01
        )
        if n == tokens:
            out.fill_(float("nan"))
            staged = maybe_staged_prefill(
                q,
                k_cache,
                v_cache,
                sf,
                table,
                length,
                ptr,
                out,
                max_q_len=n,
                num_decodes=0,
                num_decode_tokens=0,
                qk_scale=0.5 * log(2),
                v_scale=0.5,
                get_workspace=lambda: torch.empty(
                    256 << 20, device=device, dtype=torch.uint8
                ),
            )
            assert staged == (layout == "HND")
            if staged:
                torch.testing.assert_close(out.float(), expected, rtol=0.006, atol=0.01)


@pytest.mark.parametrize(
    ("page_stride", "compact_v"),
    [(2 * 64 * 128, False), (2 * 64 * 200, False), (2 * 64 * 200, True)],
)
def test_staged_mixed_batch_graph(page_stride, compact_v):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires SM100a or SM103a")
    pytest.importorskip("flashinfer.attention.mixed_kv")
    if compact_v:
        from flashinfer import prefill

        supports = getattr(
            prefill, "trtllm_context_supports_independent_kv_strides", None
        )
        if not callable(supports) or not supports():
            pytest.skip("requires independent K/V strides in the context launcher")
    from vllm.v1.attention.ops.flashinfer_mixed_kv_prefill import maybe_staged_prefill

    dev, fp8 = "cuda", torch.float8_e4m3fn
    q = torch.ones(10, 8, 128, device=dev, dtype=fp8)
    k = torch.empty_strided(
        (3, 2, 64, 128), (page_stride, 64 * 128, 128, 1), device=dev, dtype=fp8
    ).zero_()
    v = torch.empty(3, 2, 64, 64, device=dev, dtype=torch.uint8)
    for page, code in enumerate((0x11, 0x22, 0x44)):
        v[page].fill_(code)
    sf = torch.ones(3, 2, 64, 8, device=dev, dtype=fp8)
    tab = (
        (torch.arange(10, device=dev, dtype=torch.int32) % 3)[:, None]
        .expand(-1, 40)
        .contiguous()
    )
    lens = torch.full((10,), 65, device=dev, dtype=torch.int32)
    ptr = torch.tensor(
        [0, 1, 1, 1, 1, 2, 2, 2, 2, 5, 10], device=dev, dtype=torch.int32
    )
    ws = torch.empty(256 << 20, device=dev, dtype=torch.uint8)
    out = torch.empty_like(q, dtype=torch.bfloat16)

    def run():
        assert maybe_staged_prefill(
            q,
            k,
            v,
            sf,
            tab,
            lens,
            ptr,
            out,
            max_q_len=5,
            compact_v=compact_v,
            num_decodes=8,
            num_decode_tokens=2,
            qk_scale=0.125,
            v_scale=1.0,
            get_workspace=lambda: ws,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for counts in ([1, 0, 0, 0, 1, 0, 0, 0, 3, 5], [0, 1, 1, 0, 0, 0, 0, 0, 5, 3]):
        c = torch.tensor(counts, device=dev, dtype=torch.int32)
        torch.cumsum(c, 0, out=ptr[1:])
        lens.copy_(torch.where(c > 0, 65, 0))
        out.fill_(float("nan"))
        graph.replay()
        vals = torch.tensor([0.5, 1.0, 2.0], device=dev)[
            torch.arange(10, device=dev) % 3
        ]
        want = vals.repeat_interleave(c.long())[:, None, None].expand_as(out)
        torch.testing.assert_close(out.float(), want, rtol=0.01, atol=0.003)


def test_wide_staged_prefill_uses_only_safe_host_bound():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires SM100a or SM103a")
    from vllm.v1.attention.ops.flashinfer_mixed_kv_prefill import maybe_staged_prefill

    dev, fp8 = "cuda", torch.float8_e4m3fn
    q = torch.zeros(4, 8, 128, device=dev, dtype=fp8)
    k = torch.zeros(2, 1, 64, 128, device=dev, dtype=fp8)
    v = torch.full((2, 1, 64, 64), 0x22, device=dev, dtype=torch.uint8)
    v[1].fill_(0x44)
    v = v.squeeze(1).unsqueeze(-1).movedim(-1, 1)
    assert v.stride(1) == 1
    sf = torch.ones(2, 1, 64, 8, device=dev, dtype=fp8)
    table = (
        torch.arange(2, device=dev, dtype=torch.int32)[:, None]
        .expand(-1, 4116)
        .contiguous()
    )
    lens = torch.tensor([256000, 256511], device=dev, dtype=torch.int32)
    ptr = torch.tensor([0, 2, 4], device=dev, dtype=torch.int32)
    out = torch.full(q.shape, torch.nan, device=dev, dtype=torch.bfloat16)
    ws = torch.empty(256 << 20, device=dev, dtype=torch.uint8)

    def run(bound):
        return maybe_staged_prefill(
            q,
            k,
            v,
            sf,
            table,
            lens,
            ptr,
            out,
            max_q_len=2,
            num_decodes=0,
            num_decode_tokens=0,
            max_kv_len=bound,
            qk_scale=0.1,
            v_scale=1.0,
            get_workspace=lambda: ws,
        )

    assert not run(None) and not run(262144)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out.fill_(torch.nan)
        assert not run(256511)
    graph.replay()
    assert out.isnan().all()
    assert run(256511)
    want = torch.tensor([1, 1, 2, 2], device=dev)[:, None, None].expand_as(out)
    torch.testing.assert_close(out.float(), want.float(), rtol=0.015, atol=0.003)
