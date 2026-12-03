# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer trtllm-gen with an NVFP4 KV cache writes FP8 straight into the
attention output, and each layer builds its KV cache views once."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.attention import attention as attention_module
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import nvfp4_kv_cache_full_dim
from vllm.v1.kv_cache_interface import KVCacheLayout
from vllm.v1.worker.utils import clear_layer_kv_caches

IS_CUDA = current_platform.is_cuda()
if IS_CUDA:
    from vllm.v1.attention.backends import flashinfer as fi
else:
    fi = None  # type: ignore[assignment]

requires_cuda = pytest.mark.skipif(
    not IS_CUDA,
    reason="FlashInfer backend requires a CUDA platform.",
)

FP8 = current_platform.fp8_dtype()
DEVICE = torch.device("cuda" if IS_CUDA else "cpu")

# Gemma 4 31B attention layers: sliding (NVFP4 KV) and full (FP8 KV).
LAYERS = {
    "sliding_nvfp4": dict(
        kv_cache_dtype="nvfp4",
        head_size=256,
        num_heads=32,
        num_kv_heads=16,
        block_size=32,
        sliding_window=1024,
    ),
    "full_fp8": dict(
        kv_cache_dtype="fp8",
        head_size=512,
        num_heads=32,
        num_kv_heads=4,
        block_size=64,
        sliding_window=None,
    ),
}
# (num_decodes, decode query length, num_prefills, prefill query length)
STEPS = {
    "decode": (6, 4, 0, 0),
    "prefill": (0, 0, 2, 96),
    "mixed": (6, 4, 1, 160),
}
KV_LEN = 1536
PADDING = 3


class _AtenOps(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops: list = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(func.overloadpacket)
        return func(*args, **(kwargs or {}))

    def copies(self) -> int:
        return sum(
            op in (torch.ops.aten.copy_, torch.ops.aten._to_copy) for op in self.ops
        )


def _make_impl(layer: dict, fuse_attn_quant: bool = False):
    config = VllmConfig()
    config.scheduler_config.max_num_batched_tokens = 512
    config.compilation_config.pass_config.fuse_attn_quant = fuse_attn_quant
    with set_current_vllm_config(config):
        return fi.FlashInferImpl(
            num_heads=layer["num_heads"],
            head_size=layer["head_size"],
            scale=layer["head_size"] ** -0.5,
            num_kv_heads=layer["num_kv_heads"],
            alibi_slopes=None,
            sliding_window=layer["sliding_window"],
            kv_cache_dtype=layer["kv_cache_dtype"],
        )


def _attention_layer() -> SimpleNamespace:
    def scale(value: float) -> torch.Tensor:
        return torch.tensor(value, dtype=torch.float32, device=DEVICE)

    return SimpleNamespace(
        _q_scale=scale(0.05),
        _k_scale=scale(1.0),
        _v_scale=scale(1.0),
        _q_scale_float=0.05,
        _k_scale_float=1.0,
        _v_scale_float=1.0,
        _o_scale_float=None,
    )


def _fp8_bytes(shape, generator, low=0x18, high=0x48) -> torch.Tensor:
    """FP8 E4M3 bytes of finite values (no NaN encodings), random sign."""
    magnitude = torch.randint(
        low, high, shape, dtype=torch.uint8, device=DEVICE, generator=generator
    )
    sign = torch.randint(
        0, 2, shape, dtype=torch.uint8, device=DEVICE, generator=generator
    )
    return magnitude | (sign << 7)


def _kv_cache(layer: dict, num_blocks: int, generator) -> torch.Tensor:
    heads, size = layer["num_kv_heads"], layer["block_size"]
    if layer["kv_cache_dtype"] == "nvfp4":
        # Bytes of FP8 values in [0.25, 2): valid FP4 pairs and positive block
        # scales wherever the scales sit in the page.
        shape = (
            num_blocks,
            2 * heads,
            size,
            nvfp4_kv_cache_full_dim(layer["head_size"]),
        )
        return torch.randint(
            0x28, 0x40, shape, dtype=torch.uint8, device=DEVICE, generator=generator
        )
    return _fp8_bytes((num_blocks, heads, size, 2 * layer["head_size"]), generator)


def _metadata(layer: dict, step: str):
    num_decodes, decode_len, num_prefills, prefill_len = STEPS[step]
    num_decode_tokens = num_decodes * decode_len
    num_prefill_tokens = num_prefills * prefill_len
    blocks = cdiv(KV_LEN, layer["block_size"])
    num_reqs = num_decodes + num_prefills
    block_table = torch.arange(
        num_reqs * blocks, dtype=torch.int32, device=DEVICE
    ).view(num_reqs, blocks)
    seq_lens = torch.full((num_reqs,), KV_LEN, dtype=torch.int32, device=DEVICE)
    decode = prefill = None
    if num_decodes:
        decode = fi.FlashInferTrtllmAPIDecode(
            kernel=fi.FlashInferDecodeKernel.TRTLLM_GEN,
            block_tables=block_table[:num_decodes],
            seq_lens=seq_lens[:num_decodes],
            max_seq_len=KV_LEN,
            q_len_per_req=decode_len,
        )
    if num_prefills:
        offsets = torch.arange(num_prefills + 1, dtype=torch.int32, device=DEVICE)
        prefill = fi.TRTLLMPrefill(
            block_tables=block_table[num_decodes:],
            seq_lens=seq_lens[num_decodes:],
            cum_seq_lens_q=offsets * prefill_len,
            cum_seq_lens_kv=offsets * blocks,
            max_q_len=prefill_len,
            max_seq_len=KV_LEN,
        )
    num_tokens = num_decode_tokens + num_prefill_tokens
    return fi.FlashInferMetadata(
        kv_cache_layout=KVCacheLayout.LBHNC,
        num_actual_tokens=num_tokens,
        slot_mapping=torch.zeros(num_tokens, dtype=torch.int64, device=DEVICE),
        q_data_type_prefill=FP8,
        q_data_type_decode=FP8,
        num_decodes=num_decodes,
        num_decode_tokens=num_decode_tokens,
        num_prefills=num_prefills,
        num_prefill_tokens=num_prefill_tokens,
        causal=True,
        prefill=prefill,
        decode=decode,
    )


def _inputs(layer: dict, step: str, seed: int = 0):
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    metadata = _metadata(layer, step)
    num_reqs = metadata.num_decodes + metadata.num_prefills
    kv_cache = _kv_cache(layer, num_reqs * cdiv(KV_LEN, layer["block_size"]), generator)
    shape = (
        metadata.num_actual_tokens + PADDING,
        layer["num_heads"],
        layer["head_size"],
    )
    query = _fp8_bytes(shape, generator).view(FP8)
    return metadata, kv_cache, query


def _forward(impl, metadata, kv_cache, query, output_dtype, layer=None):
    output = torch.empty(query.shape, dtype=output_dtype, device=DEVICE)
    layer = layer or _attention_layer()
    impl.forward(layer, query, None, None, kv_cache, metadata, output)
    return output


def _stub_trtllm_kernels(monkeypatch) -> dict:
    outs: dict = {}

    def context(**kwargs):
        outs["prefill"] = kwargs["out"]

    def decode(**kwargs):
        outs["decode"] = kwargs["out"]

    monkeypatch.setattr(fi, "trtllm_batch_context_with_kv_cache", context)
    monkeypatch.setattr(fi, "trtllm_batch_decode_with_kv_cache", decode)
    return outs


@requires_cuda
def test_nvfp4_layer_requests_fp8_output(monkeypatch):
    monkeypatch.setattr(fi, "_nvfp4_kv_on_fa2", lambda: False)
    nvfp4 = _make_impl(LAYERS["sliding_nvfp4"])
    assert nvfp4.native_output_dtype == FP8
    assert nvfp4._nvfp4_fp8_out is None
    # The attn+quant fusion pass matches a model-dtype attention output.
    fused = _make_impl(LAYERS["sliding_nvfp4"], fuse_attn_quant=True)
    assert fused.native_output_dtype is None
    assert fused._nvfp4_fp8_out is not None
    # DCP needs the BF16 scratch-copy fallback.
    with monkeypatch.context() as mp:
        mp.setattr(
            "vllm.distributed.parallel_state.get_dcp_world_size_and_rank",
            lambda *_, **__: (2, 0),
        )
        dcp = _make_impl(LAYERS["sliding_nvfp4"])
        assert dcp.native_output_dtype is None
        assert dcp._nvfp4_fp8_out is not None
    # FA2 NVFP4 KV does not set nvfp4_trtllm or native_output_dtype.
    monkeypatch.setattr(fi, "_nvfp4_kv_on_fa2", lambda: True)
    fa2 = _make_impl(LAYERS["sliding_nvfp4"])
    assert fa2.native_output_dtype is None
    assert fa2._nvfp4_fp8_out is None
    assert _make_impl(LAYERS["full_fp8"]).native_output_dtype is None


@requires_cuda
@pytest.mark.parametrize("output_dtype", [FP8, torch.bfloat16])
def test_nvfp4_kernels_write_into_fp8_output(monkeypatch, output_dtype):
    """With an FP8 output both kernels write into its slices and nothing is
    copied; a BF16 output goes through FP8 scratch and one copy per phase."""
    monkeypatch.setattr(fi, "_nvfp4_kv_on_fa2", lambda: False)
    outs = _stub_trtllm_kernels(monkeypatch)
    layer = LAYERS["sliding_nvfp4"]
    impl = _make_impl(layer)
    metadata, kv_cache, query = _inputs(layer, "mixed")
    output = torch.empty(query.shape, dtype=output_dtype, device=DEVICE)
    attention_layer = _attention_layer()

    with _AtenOps() as ops:
        impl.forward(attention_layer, query, None, None, kv_cache, metadata, output)

    if output_dtype == FP8:
        assert ops.copies() == 0
        assert outs["decode"].data_ptr() == output.data_ptr()
        prefill_start = output[metadata.num_decode_tokens]
        assert outs["prefill"].data_ptr() == prefill_start.data_ptr()
    else:
        assert ops.copies() == 2
        assert outs["decode"].dtype == outs["prefill"].dtype == FP8


@requires_cuda
@pytest.mark.parametrize("layout", [KVCacheLayout.LBHNC, KVCacheLayout.BLHNC])
@pytest.mark.parametrize("layer_name", list(LAYERS))
def test_kv_cache_views_are_built_once_per_cache(monkeypatch, layer_name, layout):
    monkeypatch.setattr(fi, "_nvfp4_kv_on_fa2", lambda: False)
    _stub_trtllm_kernels(monkeypatch)
    layer = LAYERS[layer_name]
    impl = _make_impl(layer)
    metadata, layer_cache, query = _inputs(layer, "mixed")
    metadata.kv_cache_layout = layout
    if layout == KVCacheLayout.BLHNC:
        # Block-major: each layer's view strides over every layer's pages.
        pages = torch.stack([layer_cache, torch.zeros_like(layer_cache)], dim=1)
        layer_cache = pages[:, 0]
    output_dtype = impl.native_output_dtype or torch.bfloat16

    _forward(impl, metadata, layer_cache, query, output_dtype)
    views = impl._kv_cache_views
    assert views is not None and views.source is layer_cache
    _forward(impl, metadata, layer_cache, query, output_dtype)
    assert impl._kv_cache_views is views

    if layer["kv_cache_dtype"] == "nvfp4":
        data, scales, kv_layout = fi._nvfp4_kv_views(layer_cache, layer["num_kv_heads"])
        assert views.layout_name == kv_layout == "HND"
        for got, expected in zip(
            (*views.nvfp4_data, *views.nvfp4_block_scales), (*data, *scales)
        ):
            assert got.data_ptr() == expected.data_ptr()
            assert got.shape == expected.shape and got.stride() == expected.stride()
    else:
        k_cache, v_cache = views.kv
        assert k_cache.dtype == v_cache.dtype == FP8
        assert k_cache.shape[-1] == layer["head_size"]
        assert v_cache.data_ptr() - k_cache.data_ptr() == layer["head_size"]
    assert views.inner_dims_contiguous

    # A new cache tensor (e.g. after the KV cache is reallocated) is re-viewed.
    new_cache = layer_cache.clone()
    _forward(impl, metadata, new_cache, query, output_dtype)
    assert impl._kv_cache_views.source is new_cache


def test_attention_layer_casts_native_output():
    """The layer allocates the impl's native dtype and returns the model dtype."""
    written = {}

    def unified_attention_with_output(query, key, value, output, layer_name, **_):
        written["dtype"] = output.dtype
        output.view(torch.uint8).fill_(0x38)  # 1.0 in FP8 E4M3

    layer = SimpleNamespace(
        query_quant=None,
        impl=SimpleNamespace(native_output_dtype=FP8),
        num_heads=2,
        num_kv_heads=1,
        head_size=8,
        head_size_v=8,
        use_direct_call=True,
        attn_backend=SimpleNamespace(forward_includes_kv_cache_update=False),
        kv_sharing_target_layer_name=None,
        layer_name="layer.0",
    )
    query = torch.randn(5, 16, dtype=torch.bfloat16, device=DEVICE)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            attention_module,
            "unified_attention_with_output",
            unified_attention_with_output,
        )
        out = attention_module.Attention.forward(layer, query, None, None)
    assert written["dtype"] == FP8
    assert out.dtype == torch.bfloat16 and out.shape == (5, 16)
    assert torch.equal(out, torch.ones_like(out))


def test_clear_layer_kv_caches_drops_cached_views():
    """clear_layer_kv_caches releases _kv_cache_views on direct and composite impls."""
    sentinel = object()
    direct_impl = SimpleNamespace(_kv_cache_views=sentinel)
    direct_layer = SimpleNamespace(kv_cache=[torch.empty(4)], impl=direct_impl)

    inner_a = SimpleNamespace(_kv_cache_views=sentinel)
    inner_b = SimpleNamespace(_kv_cache_views=sentinel)
    composite_impl = SimpleNamespace(get_impl_variants=lambda: (inner_a, inner_b))
    composite_layer = SimpleNamespace(kv_cache=torch.empty(4), impl=composite_impl)

    clear_layer_kv_caches([direct_layer, composite_layer])

    assert direct_impl._kv_cache_views is None
    assert inner_a._kv_cache_views is None
    assert inner_b._kv_cache_views is None
    assert direct_layer.kv_cache == []
    assert composite_layer.kv_cache.numel() == 0


requires_sm100 = pytest.mark.skipif(
    not (IS_CUDA and current_platform.is_device_capability_family(100)),
    reason="trtllm-gen kernels need SM100.",
)


@requires_sm100
@pytest.mark.parametrize("step", list(STEPS))
@pytest.mark.parametrize("layer_name", list(LAYERS))
@torch.inference_mode()
def test_fp8_output_matches_scratch_copy(layer_name, step):
    """Writing FP8 straight into the output gives the same bits as the FP8
    scratch + copy path, with no copy kernels."""
    layer = LAYERS[layer_name]
    copy_path = _make_impl(layer, fuse_attn_quant=True)
    native = _make_impl(layer)
    metadata, kv_cache, query = _inputs(layer, step)
    num_tokens = metadata.num_actual_tokens

    expected = _forward(copy_path, metadata, kv_cache, query, torch.bfloat16)
    output_dtype = native.native_output_dtype or torch.bfloat16
    attention_layer = _attention_layer()
    with _AtenOps() as ops:
        output = _forward(
            native, metadata, kv_cache, query, output_dtype, attention_layer
        )
    assert ops.copies() == 0
    # Second call reads the cached KV views.
    again = _forward(native, metadata, kv_cache, query, output_dtype)

    got = output[:num_tokens].to(torch.bfloat16)
    assert torch.isfinite(got).all()
    assert torch.equal(got, expected[:num_tokens])
    assert torch.equal(again[:num_tokens], output[:num_tokens])


@requires_sm100
@pytest.mark.parametrize("step", ["decode", "mixed"])
@torch.inference_mode()
def test_fp8_output_replays_in_cuda_graph(step):
    layer = LAYERS["sliding_nvfp4"]
    impl = _make_impl(layer)
    metadata, kv_cache, query = _inputs(layer, step)
    output = torch.empty(query.shape, dtype=FP8, device=DEVICE)
    attention_layer = _attention_layer()

    def run():
        impl.forward(attention_layer, query, None, None, kv_cache, metadata, output)

    run()
    eager = output.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    output.zero_()
    graph.replay()
    torch.cuda.synchronize()
    num_tokens = metadata.num_actual_tokens
    assert torch.equal(
        output[:num_tokens].view(torch.uint8), eager[:num_tokens].view(torch.uint8)
    )
