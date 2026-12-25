# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer soft-capped attention, kernel selection and group validation."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip("FlashInfer requires CUDA.", allow_module_level=True)

from tests.config_utils import create_test_vllm_config
from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
from vllm.config import AttentionConfig, CUDAGraphMode, set_current_vllm_config
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.utils import flashinfer as fi_utils
from vllm.v1.attention.backend import AttentionCGSupport, AttentionImpl
from vllm.v1.attention.backends import flashinfer as fi
from vllm.v1.attention.backends.flashinfer import (
    FlashInferBackend,
    FlashInferMetadataBuilder,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadata
from vllm.v1.attention.backends.triton_flashinfer import TritonFlashInferBackend
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout, get_kv_quant_mode

DEVICE = torch.device("cuda")
BLOCK_SIZE = 16
DTYPE = torch.float16


@pytest.fixture
def config():
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=DTYPE,
            max_model_len=256,
            get_num_attention_heads=lambda _: 32,
            get_num_kv_heads=lambda _: 8,
            hf_text_config=SimpleNamespace(),
            is_mm_prefix_lm=False,
        ),
        attention_config=AttentionConfig(),
        cache_config=SimpleNamespace(
            cache_dtype="auto", get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC
        ),
        compilation_config=SimpleNamespace(
            static_forward_context={}, cudagraph_mode=CUDAGraphMode.NONE
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1, cp_kv_cache_interleave_size=1
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=256, max_num_seqs=2),
        speculative_config=None,
        num_speculative_tokens=0,
        diffusion_config=None,
    )
    with set_current_vllm_config(cfg):
        yield cfg


def _layer(config, cap, name="layer", *, shape=(32, 8, 128), swa=None, sinks=False):
    heads, kv_heads, dim = shape
    impl = fi.FlashInferImpl(
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_size=dim,
        scale=dim**-0.5,
        alibi_slopes=None,
        sliding_window=swa,
        kv_cache_dtype=config.cache_config.cache_dtype,
        logits_soft_cap=cap,
        sinks=torch.zeros(heads, device=DEVICE) if sinks else None,
    )
    layer = Mock(
        spec=AttentionLayerBase,
        impl=impl,
        _q_scale=torch.ones((), device=DEVICE),
        _q_scale_float=1.0,
        _k_scale_float=1.0,
        _v_scale_float=1.0,
        use_mm_prefix=True,
    )
    config.compilation_config.static_forward_context[name] = layer
    return layer


def _spec(config, kv_heads=8, dim=128):
    dtype = config.cache_config.cache_dtype
    return AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=kv_heads,
        head_size=dim,
        dtype=DTYPE if dtype == "auto" else torch.uint8,
        kv_quant_mode=get_kv_quant_mode(dtype),
    )


def _builder(config, *names):
    layers = config.compilation_config.static_forward_context
    group = list(names or layers)
    impl = layers[group[0]].impl
    spec = _spec(config, impl.num_kv_heads, impl.head_size)
    return FlashInferMetadataBuilder(spec, group, config, DEVICE)


def _ref_attention_last_token(q, k, v, scale, soft_cap, swa):
    repeats = q.shape[0] // k.shape[1]
    k = k.float().repeat_interleave(repeats, dim=1)
    v = v.float().repeat_interleave(repeats, dim=1)
    scores = torch.einsum("hd,thd->ht", q.float(), k) * scale
    if soft_cap:
        scores = soft_cap * torch.tanh(scores / soft_cap)
    if swa is not None:
        scores[:, :-swa] = float("-inf")
    return torch.einsum("ht,thd->hd", scores.softmax(dim=-1), v)


def test_swa_masks_after_softcap():
    q = torch.ones(1, 1)
    k = torch.tensor([0.0, -100.0, -100.0]).view(3, 1, 1)
    v = torch.tensor([100.0, 1.0, 3.0]).view_as(k)
    out = _ref_attention_last_token(q, k, v, 1.0, 30.0, 2)
    torch.testing.assert_close(out, torch.tensor([[2.0]]))


@pytest.mark.parametrize(
    "shape,cap,swa,cache_dtype",
    [
        pytest.param((32, 16, 128), 50.0, None, "auto", id="gemma2_cap50"),
        pytest.param((16, 8, 256), 50.0, 64, "auto", id="gemma2_swa_cap50"),
        pytest.param((48, 8, 128), 30.0, None, "auto", id="gqa6_cap30"),
        pytest.param((32, 8, 128), 50.0, None, "fp8", id="fp8_kv_cap50"),
        pytest.param((32, 8, 128), None, None, "auto", id="control_no_softcap"),
    ],
)
def test_flashinfer_softcap_prefill_decode_parity(config, shape, cap, swa, cache_dtype):
    heads, kv_heads, dim = shape
    config.cache_config.cache_dtype = cache_dtype
    layer = _layer(config, cap, shape=shape, swa=swa)
    builder = _builder(config)
    # One decode followed by a full prefill. Page zero is the null block.
    length = 128
    common = create_common_attn_metadata(
        BatchSpec([length, length], [1, length]),
        BLOCK_SIZE,
        DEVICE,
        arange_block_indices=True,
    )
    next_blk = 1
    common.block_table_tensor.add_(next_blk)
    total_blocks = next_blk + common.block_table_tensor.numel()
    rng = torch.Generator(device=DEVICE).manual_seed(42)
    kwargs = dict(dtype=DTYPE, device=DEVICE, generator=rng)
    # The reference must see the same FP8-rounded keys and values as the kernel.
    kv = torch.randn(2, length, kv_heads, 2 * dim, **kwargs).to(builder.kv_cache_dtype)
    k, v = kv.chunk(2, dim=-1)
    cache = kv.new_zeros((total_blocks, kv_heads, BLOCK_SIZE, 2 * dim))
    cache[next_blk:].copy_(kv.view(-1, BLOCK_SIZE, kv_heads, 2 * dim).transpose(1, 2))
    if cache_dtype == "fp8":
        cache = cache.view(torch.uint8)
    # Make soft-capping visible well above the rounding error of FP16.
    q = torch.randn(length + 1, heads, dim, **kwargs) * 10
    metadata = builder.build(0, common)
    if cap:
        assert metadata.q_data_type_prefill == metadata.q_data_type_decode == DTYPE
        assert isinstance(metadata.decode, fi.FIDecode)
        assert isinstance(metadata.prefill, fi.FIPrefill)
    elif fi.can_use_trtllm_attention(heads, kv_heads, is_prefill=False):
        assert isinstance(metadata.decode, fi.FlashInferTrtllmAPIDecode)
        assert builder.use_xqa == (
            not current_platform.is_device_capability_family(100)
        )

    out = layer.impl.forward(layer, q, None, None, cache, metadata, torch.empty_like(q))
    for row, idx in enumerate((0, -1)):
        ref = _ref_attention_last_token(q[idx], k[row], v[row], dim**-0.5, cap, swa)
        torch.testing.assert_close(out[idx].float(), ref, atol=0.02, rtol=0.02)


def _mock_sm(monkeypatch, sm):
    capability = fi.DeviceCapability(sm // 10, 0)
    monkeypatch.setattr(
        type(current_platform),
        "get_device_capability",
        staticmethod(lambda device_id=0: capability),
    )

    def supported(is_prefill=False):
        return not is_prefill or sm == 100

    for module in (fi, fi_utils):
        monkeypatch.setattr(module, "supports_trtllm_attention", supported)


@pytest.mark.parametrize("sm", [90, 100, 120])
@pytest.mark.parametrize("cap", [0.0, 50.0])
def test_softcap_gates(monkeypatch, config, sm, cap):
    _mock_sm(monkeypatch, sm)
    config.model_config.hf_text_config.attn_logit_softcapping = cap
    config.cache_config.cache_dtype = "fp8"
    spec = _spec(config)
    fast = cap == 0.0
    trt = fast and sm == 100
    # Backend selection runs before layers have been registered.
    assert (128 in FlashInferBackend.get_supported_kernel_block_sizes(spec)) == trt
    assert FlashInferBackend.supports_device_cpu_query_lens_mismatch() == trt
    assert FlashInferBackend.supports_sink() == fast
    assert FlashInferBackend.supports_kv_cache_dtype("nvfp4") == (sm != 100 or fast)
    assert FlashInferBackend.supports_kv_cache_dtype("nvfp4_4over6") == trt
    cg = FlashInferMetadataBuilder.get_cudagraph_support(config, spec)
    assert cg == (
        AttentionCGSupport.UNIFORM_BATCH
        if fast
        else AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )
    impl = _layer(config, cap).impl
    builder = _builder(config)
    assert builder.use_trtllm_decode_attention == fast
    assert builder.use_xqa == (fast and sm != 100)
    assert impl.supports_xqa_or_trtllm_gen_decode == fast
    assert impl.supports_quant_query_input == trt
    assert impl.fused_output_quant_supported(fi.kNvfp4Dynamic) == trt
    assert builder.q_data_type_decode == (fi.FP8_DTYPE if trt else DTYPE)
    fp8_prefill = fast and sm in (90, 100)
    assert builder.q_data_type_prefill == (fi.FP8_DTYPE if fp8_prefill else DTYPE)
    if sm == 90:
        config.attention_config.use_trtllm_attention = False
        assert _builder(config).q_data_type_decode == (fi.FP8_DTYPE if fast else DTYPE)


@pytest.mark.parametrize("wrapped", [False, True])
def test_layer_softcap(monkeypatch, config, wrapped):
    _mock_sm(monkeypatch, 100)
    spec = _spec(config)
    layers = config.compilation_config.static_forward_context
    layers["other"] = SimpleNamespace(impl=object())
    layer = _layer(config, 50.0)
    if wrapped:
        wrapper = Mock(spec=AttentionImpl, num_heads=32, num_kv_heads=8, head_size=128)
        wrapper.get_impl_variants.return_value = (layer.impl,)
        layer.impl = wrapper
    _layer(config, None, "plain")
    sizes = FlashInferBackend.get_supported_kernel_block_sizes_for_layers
    assert sizes(spec, ["layer"]) == [16, 32, 64]
    assert not _builder(config, "layer").use_trtllm_decode_attention
    assert not FlashInferBackend.supports_device_cpu_query_lens_mismatch()
    assert not FlashInferBackend.supports_kv_cache_dtype("nvfp4")
    assert not FlashInferBackend.supports_sink()
    config.model_config.hf_text_config.attn_logit_softcapping = 50.0
    assert 128 in sizes(spec, ["plain"])
    assert _builder(config, "plain").use_trtllm_decode_attention
    del layers["layer"]
    assert not FlashInferBackend.supports_device_cpu_query_lens_mismatch()
    assert fi._has_attn_logit_softcapping(config, ["other"])


@pytest.mark.parametrize("sm", [90, 100, 120])
def test_softcap_sinks(monkeypatch, config, sm):
    _mock_sm(monkeypatch, sm)
    _layer(config, 50.0, "a")
    _layer(config, 50.0, "b", sinks=True)
    for names in [("a", "b"), ("b", "a")]:
        with pytest.raises(NotImplementedError, match="sinks"):
            _builder(config, *names)
    _layer(config, None, "plain", sinks=True)
    assert not FlashInferBackend.supports_sink()
    assert _builder(config, "plain").has_sinks


@pytest.mark.parametrize(
    "cap,swa,error",
    [
        (None, None, "logits_soft_cap"),
        (30.0, None, "logits_soft_cap"),
        (50.0, None, "sm_scale"),
        (50.0, 64, "window_left"),
    ],
)
def test_incompatible_group(config, cap, swa, error):
    _layer(config, 50.0, "a")
    layer = _layer(config, cap, "b", swa=swa)
    if error == "sm_scale":
        layer.impl.scale *= 2
    with pytest.raises(ValueError, match=error):
        _builder(config)


@pytest.mark.parametrize(
    "caps,force_trt,expected",
    [
        ((None, 0.0), True, fi.TRTLLMPrefill),
        ((None, 0.0), False, fi.FIPrefill),
        ((50.0, 50.0), True, fi.FIPrefill),
    ],
)
def test_group_prefill(monkeypatch, config, caps, force_trt, expected):
    _mock_sm(monkeypatch, 100)
    config.attention_config.use_trtllm_attention = force_trt
    _layer(config, caps[0], "a")
    _layer(config, caps[1], "b")
    builder = _builder(config)
    assert builder.logits_soft_cap == caps[0]
    assert builder.global_hyperparameters.has_same_all_params
    common = create_common_attn_metadata(BatchSpec([16], [16]), BLOCK_SIZE, DEVICE)
    prefill = builder.build(0, common).prefill
    assert isinstance(prefill, expected)


@pytest.mark.parametrize("cap", [None, 50.0])
def test_dcp_prefill(monkeypatch, config, cap):
    _mock_sm(monkeypatch, 100)
    config.parallel_config.decode_context_parallel_size = 2
    config.parallel_config.dcp_comm_backend = "ag_rs"
    monkeypatch.setattr(fi, "get_dcp_world_size_and_rank", lambda _: (2, 0))
    _layer(config, cap)
    assert _builder(config).use_trtllm_dcp_prefill == (cap is None)


def test_softcap_nvfp4(monkeypatch, config):
    _mock_sm(monkeypatch, 100)
    config.cache_config.cache_dtype = "nvfp4"
    _layer(config, 50.0)
    with pytest.raises(ValueError, match="NVFP4"):
        _builder(config)


def test_softcap_mm_prefix(monkeypatch, config):
    _mock_sm(monkeypatch, 100)
    config.model_config.is_mm_prefix_lm = True
    config.cache_config.cache_dtype = "fp8"
    config.model_config.hf_text_config.attn_logit_softcapping = 50.0
    layer = _layer(config, 50.0)
    with pytest.raises(NotImplementedError, match="mm-prefix"):
        _builder(config)
    config.attention_config.backend = AttentionBackendEnum.FLASHINFER
    layer.use_mm_prefix = False
    assert not FlashInferBackend.supports_mm_prefix()
    with pytest.raises(NotImplementedError, match="mm-prefix"):
        _builder(config)
    plain = _layer(config, None, "plain")
    assert _builder(config, "plain").mm_prefix_query_ranges is not None
    assert plain.impl.fused_output_quant_supported(fi.kFp8StaticTensorSym)
    assert not plain.impl.fused_output_quant_supported(fi.kNvfp4Dynamic)


@pytest.mark.parametrize("other_backend", [None, AttentionBackendEnum.FLASHINFER])
def test_softcap_composite_mm_prefix(monkeypatch, other_backend):
    cfg = create_test_vllm_config(
        model_config_kwargs={
            "dtype": DTYPE,
            "enforce_eager": True,
            "hf_overrides": {"is_mm_prefix_lm": True},
        }
    )
    _mock_sm(monkeypatch, 100)
    assert cfg.model_config.is_mm_prefix_lm
    cfg.cache_config.kv_cache_layout = "LBHNC"
    if other_backend is not None:
        cfg.attention_config.backend_per_kind["full_attention"] = other_backend
    spec = AttentionSpec(block_size=64, num_kv_heads=2, head_size=256, dtype=DTYPE)
    with set_current_vllm_config(cfg):
        layer = Attention(
            8,
            256,
            256**-0.5,
            num_kv_heads=2,
            per_layer_sliding_window=128,
            mm_prefix_clamp_sliding_window=True,
            logits_soft_cap=50.0,
            prefix="sliding",
            attn_backend=TritonFlashInferBackend,
        )
        builder = layer.get_attn_backend().get_builder_cls()(
            spec, ["sliding"], cfg, DEVICE
        )
        common = create_common_attn_metadata(
            BatchSpec([16, 16], [1, 16]), 64, DEVICE, arange_block_indices=True
        )
        common.mm_req_doc_ranges = {1: [(2, 8)]}
        image = builder.build(0, common)
        assert isinstance(image, TritonAttentionMetadata)
        assert image.mm_prefix_range_tensor is not None
        common.mm_req_doc_ranges = None
        causal = builder.build(0, common)
        assert isinstance(causal.prefill, fi.FIPrefill)
        assert isinstance(causal.decode, fi.FIDecode)
        assert causal.mm_wrapper is None
