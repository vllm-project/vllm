# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDN-2 state transitions on real strided Mamba pages."""

from itertools import accumulate

import pytest
import torch
import torch.nn.functional as F

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.mamba.gdn.gdn2 import GatedDeltaNet2Attention
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.platforms import current_platform
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA")
PREFIX = "model.layers.0.gdn2"


def _layer(h, k, v, width, dtype, normalize=True, threshold=None):
    cfg = VllmConfig()
    cfg.additional_config = {"gdn_prefill_backend": "triton"}
    cfg.cache_config.mamba_block_size = 256
    with set_current_vllm_config(cfg), torch.device("cuda"):
        layer = GatedDeltaNet2Attention(
            vllm_config=cfg,
            prefix=PREFIX,
            num_heads=h,
            key_dim=k,
            value_dim=v,
            dtype=dtype,
            conv_kernel_size=width,
            normalize_qk=normalize,
            chunk_threshold=threshold,
        )
    assert cfg.compilation_config.static_forward_context[PREFIX] is layer
    nbytes = layer.get_kv_cache_spec(cfg).page_size_bytes
    pages = torch.full((8, 1, 1, nbytes + 128), 42, dtype=torch.int8, device="cuda")
    layer.bind_kv_cache(pages[..., :nbytes])
    assert layer.kv_cache[-1].shape == (8, h, k, v)
    for cache in layer.kv_cache:
        cache.normal_(std=0.1)
    return cfg, layer, pages


def _meta(lengths, slots, warm=None, decodes=0, split=False):
    cu = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32)
    # A column of a multi-block table need not be contiguous.
    ids = torch.tensor(slots, device="cuda", dtype=torch.int32)
    m = GDNAttentionMetadata(
        num_prefills=0 if warm is None else len(lengths) - decodes,
        num_prefill_tokens=sum(lengths) - decodes,
        num_decodes=decodes,
        num_decode_tokens=decodes,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=sum(lengths),
        non_spec_state_indices_tensor=torch.stack((ids, ids), dim=1)[:, 0],
        non_spec_query_start_loc=cu.cuda(),
        convolve_decodes_separately=split,
    )
    if warm is not None:
        m.has_initial_state = torch.tensor(warm, device="cuda")
        conv_cu = cu[decodes:] - decodes if split else cu
        m.prefill_query_start_loc = (cu[decodes:] - decodes).cuda()
        m.nums_dict, m.batch_ptr, m.token_chunk_offset_ptr = (
            compute_causal_conv1d_metadata(conv_cu, device=torch.device("cuda"))
        )
    return m


def _inputs(n, h, k, v, dtype):
    def rand(d):
        return torch.randn(n, h, d, device="cuda", dtype=dtype)

    return (
        rand(k),
        rand(k),
        rand(v),
        -5 * torch.rand(n, h, k, device="cuda"),
        rand(k).sigmoid(),
        rand(v).sigmoid(),
    )


def _reference(xs, state, normalize):
    q, k, v, g, b, w = (x.double() for x in xs)
    if normalize:
        q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    s = state.double()
    outputs = []
    for i in range(len(q)):
        a = g[i].exp().unsqueeze(-1) * s
        erase = torch.einsum("hk,hkv->hv", b[i] * k[i], a)
        s = a + torch.einsum("hk,hv->hkv", k[i], w[i] * v[i] - erase)
        outputs.append(torch.einsum("hk,hkv->hv", q[i], s) / q.size(-1) ** 0.5)
    return torch.stack(outputs), s


@pytest.mark.parametrize("width,split", [(0, False), (4, False), (4, True)])
@torch.inference_mode()
def test_packed_gdn2(width, split):
    torch.manual_seed(27)
    h, k, v = 2, 64, 48
    cfg, layer, pages = _layer(h, k, v, width, torch.float32)
    lengths, slots, warm = [1, 5, 67, 1], [4, 1, 6, 2], [True, True, False, False]
    m = _meta(lengths, slots, warm, 1, split)
    inputs = _inputs(sum(lengths), h, k, v, torch.float32)
    before = pages.clone()
    expected = [a.clone() for a in layer.kv_cache]
    with set_current_vllm_config(cfg), set_forward_context({PREFIX: m}, cfg):
        output = layer(*inputs)
    start = 0
    for size, slot, carry in zip(lengths, slots, warm):
        piece = slice(start, start + size)
        xs = [x[piece] for x in inputs]
        if not carry:
            for cache in expected:
                cache[slot].zero_()
        if width:
            hist = expected[0][slot]
            if is_conv_state_dim_first():
                hist = hist.T
            raw = torch.cat([x.flatten(1) for x in xs[:3]], -1)
            window = torch.cat((hist, raw))
            weight = layer.conv1d.weight.squeeze(1)
            y = F.silu((window.unfold(0, width, 1) * weight).sum(-1))
            hist.copy_(window[1 - width :])
            xs[:3] = [
                t.reshape(size, h, -1) for t in y.split((h * k, h * k, h * v), -1)
            ]
        ref, last = _reference(xs, expected[-1][slot], True)
        expected[-1][slot].copy_(last)
        torch.testing.assert_close(output[piece], ref.float(), atol=2e-6, rtol=2e-5)
        start += size
    torch.testing.assert_close(layer.kv_cache[-1], expected[-1], atol=2e-6, rtol=2e-5)
    if width:
        assert torch.equal(layer.kv_cache[0], expected[0])
    assert torch.equal(before[..., -128:], pages[..., -128:])
    assert torch.equal(pages[[0, 3, 5, 7]], before[[0, 3, 5, 7]])


@pytest.mark.parametrize("width", [0, 4])
@torch.inference_mode()
def test_gdn2_graph_reorder(width):
    torch.manual_seed(48)
    cfg, layer, pages = _layer(2, 128, 128, width, torch.bfloat16)
    m = _meta([1] * 4, [1, 3, 5, 6], decodes=4)
    xs = _inputs(4, 2, 128, 128, torch.bfloat16)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with set_current_vllm_config(cfg), set_forward_context({PREFIX: m}, cfg):
        with torch.cuda.stream(stream):
            layer(*xs)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(graph, stream=stream):
            out = layer(*xs)
        # Change both the token data and the live slots after capture.
        for x, other in zip(xs, _inputs(4, 2, 128, 128, torch.bfloat16)):
            x.copy_(other)
        m.non_spec_state_indices_tensor.copy_(torch.tensor([6, 1, 0, 0], device="cuda"))
        m.non_spec_query_start_loc.copy_(torch.tensor([0, 1, 2, 2, 2], device="cuda"))
        initial = pages.clone()
        eager = layer(*xs)
        final = pages.clone()
        pages.copy_(initial)
        graph.replay()
    assert torch.equal(out, eager)
    assert torch.equal(pages, final)
    assert torch.equal(pages[[0, 2, 3, 4, 5, 7]], initial[[0, 2, 3, 4, 5, 7]])
    assert out[:2].count_nonzero() > 0
    assert out[2:].count_nonzero() == 0


@torch.inference_mode()
def test_gdn2_split_prefill_and_decode():
    """Splitting across the short-convolution window must preserve history."""
    torch.manual_seed(19)
    cfg, layer, pages = _layer(2, 128, 128, 4, torch.bfloat16)
    initial = pages.clone()
    xs = _inputs(135, 2, 128, 128, torch.bfloat16)

    def run(a, b, decode=False):
        meta = _meta([b - a], [3], None if decode else [a != 0], int(decode))
        with set_current_vllm_config(cfg), set_forward_context({PREFIX: meta}, cfg):
            return layer(*(x[a:b] for x in xs))

    expected = run(0, 135)
    final = [x.clone() for x in layer.kv_cache]
    pages.copy_(initial)
    parts = [run(0, 1), run(1, 3), run(3, 66), run(66, 131)]
    parts.extend(run(i, i + 1, True) for i in range(131, 135))
    torch.testing.assert_close(torch.cat(parts), expected, atol=2e-4, rtol=1e-2)
    assert torch.equal(layer.kv_cache[0], final[0])
    torch.testing.assert_close(layer.kv_cache[1], final[1], atol=2e-5, rtol=1e-2)


@torch.inference_mode()
def test_gdn2_profile_and_invalid_inputs():
    cfg, layer, pages = _layer(2, 64, 48, 0, torch.float32)
    xs = _inputs(4, 2, 64, 48, torch.float32)
    original = pages.clone()
    with set_current_vllm_config(cfg), set_forward_context(None, cfg):
        assert layer(*xs).count_nonzero() == 0
        with pytest.raises(ValueError, match="q/k/g/b"):
            layer(*xs[:4], xs[5], xs[4])
    m = _meta([1] * 4, [1, 2, 3, 4], decodes=4)
    m.num_spec_decodes = 1
    with (
        set_current_vllm_config(cfg),
        set_forward_context({PREFIX: m}, cfg),
        pytest.raises(NotImplementedError, match="speculative"),
    ):
        layer(*xs)
    assert torch.equal(original, pages)


@pytest.mark.parametrize("threshold", [64, 127, 128])
@torch.inference_mode()
def test_gdn2_chunk_dispatch(threshold):
    # 192 prefill tokens split across two requests, after one decode.
    if threshold <= 127:
        pytest.importorskip("fla.ops.gdn2.chunk_fwd")
    from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices

    torch.manual_seed(72)
    cfg, layer, pages = _layer(4, 128, 128, 4, torch.bfloat16, threshold=threshold)
    initial = pages.clone()
    xs = _inputs(196, 4, 128, 128, torch.bfloat16)
    xs[3].mul_(0.04)
    # Last three tokens are padding. The output and unused pages stay untouched.
    m = _meta([1, 65, 127], [2, 3, 5], [True, False, True], 1)
    offsets = torch.tensor([0, 1, 66, 193], dtype=torch.int32)
    assert layer._should_chunk(m, offsets) == (threshold <= 127)
    assert layer._should_chunk(m, None) == (threshold == 64)
    if threshold <= 127:
        m.chunk_indices = prepare_chunk_indices(
            torch.tensor([0, 65, 192], dtype=torch.int32), 64
        ).cuda()
    with (
        set_current_vllm_config(cfg),
        set_forward_context({PREFIX: m}, cfg, query_start_loc_cpu=offsets),
    ):
        actual = layer(*xs)
        final = [x.clone() for x in layer.kv_cache]
        pages.copy_(initial)
        layer.chunk_threshold = None
        ref = layer(*xs)
    assert torch.equal(actual[:1], ref[:1])
    assert actual[193:].count_nonzero() == 0
    assert torch.equal(final[0], layer.kv_cache[0])
    torch.testing.assert_close(
        actual, ref, rtol=0, atol=0.002 if threshold <= 127 else 0
    )
    torch.testing.assert_close(
        final[1], layer.kv_cache[1], rtol=0, atol=0.02 if threshold <= 127 else 0
    )


@torch.inference_mode()
def test_gdn2_decode_fp32_input_bf16_conv_cache():
    torch.manual_seed(82)
    cfg, layer, pages = _layer(2, 64, 48, 4, torch.bfloat16)
    initial = pages.clone()
    xs = _inputs(1, 2, 64, 48, torch.float32)
    with set_current_vllm_config(cfg):
        with set_forward_context({PREFIX: _meta([1], [3], [True])}, cfg):
            expected = layer(*xs)
        final = pages.clone()
        pages.copy_(initial)
        with set_forward_context({PREFIX: _meta([1], [3], decodes=1)}, cfg):
            actual = layer(*xs)
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=1e-2)
    assert torch.equal(pages, final)


@torch.inference_mode()
def test_gdn2_unaligned_chunk_falls_back_to_scan():
    from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices

    torch.manual_seed(83)
    # The 2292-byte convolution history leaves the FP32 state off a 16-byte boundary.
    cfg, layer, pages = _layer(1, 128, 126, 4, torch.bfloat16, threshold=64)
    initial = pages.clone()
    xs = _inputs(65, 1, 128, 126, torch.bfloat16)
    m = _meta([65], [3], [True])
    m.chunk_indices = prepare_chunk_indices(
        torch.tensor([0, 65], dtype=torch.int32), 64
    ).cuda()
    with set_current_vllm_config(cfg), set_forward_context({PREFIX: m}, cfg):
        actual = layer(*xs)
        final = pages.clone()
        pages.copy_(initial)
        layer.chunk_threshold = None
        expected = layer(*xs)
    assert torch.equal(actual, expected)
    assert torch.equal(pages, final)
