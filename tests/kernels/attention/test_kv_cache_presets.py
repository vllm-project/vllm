# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""On CPU, run the packed kernels with TRITON_INTERPRET=1."""

import pytest
import torch

from tests.config_utils import create_test_vllm_config
from vllm.config import CacheConfig, set_current_vllm_config
from vllm.model_executor.layers.attention.attention import Attention
from vllm.model_executor.layers.quantization.kv_cache_presets import (
    center_keys,
    key_logit_correction,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.protected_int4 import split_int4_pages
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionMetadata,
)
from vllm.v1.attention.ops.int4_per_token_head import single_rht
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode
from vllm.v1.worker.utils import customize_layer_config

pytestmark = pytest.mark.skip_global_cleanup


@pytest.mark.parametrize(
    "preset", ["layer0_bf16", "layer0_bf16_key_centered", "layer0_bf16_sink_protected"]
)
@pytest.mark.parametrize("skips", [[], ["3", "sliding_window"], ["0", "7"]])
def test_preset_preserves_skips(preset, skips):
    original = skips.copy()
    config = CacheConfig(
        cache_dtype="int4_per_token_head",
        kv_cache_preset=preset,
        kv_cache_dtype_skip_layers=skips,
    )
    assert config.kv_cache_dtype_skip_layers == list(dict.fromkeys([*original, "0"]))
    assert skips == original


def test_default_path_has_no_protection():
    skips = ["7", "sliding_window"]
    config = CacheConfig(
        cache_dtype="int4_per_token_head", kv_cache_dtype_skip_layers=skips
    )
    assert config.kv_cache_preset is None
    assert config.kv_cache_dtype_skip_layers == skips
    for name in ("kv_cache_preset", "num_sink_tokens"):
        assert name not in config.compile_factors()
        assert name not in config.metrics_info()


def test_key_centering_resolves_auto_only_when_requested():
    assert CacheConfig().cache_dtype == "auto"
    config = CacheConfig(kv_cache_preset="layer0_bf16_key_centered")
    assert config.cache_dtype == "int4_per_token_head"


def test_layer_zero_uses_model_dtype():
    config = create_test_vllm_config(
        model_config_kwargs={"dtype": "bfloat16"},
        cache_config=CacheConfig(
            cache_dtype="int4_per_token_head",
            kv_cache_preset="layer0_bf16_sink_protected",
        ),
    )
    with set_current_vllm_config(config):
        layer = Attention(
            num_heads=4,
            head_size=64,
            scale=0.125,
            num_kv_heads=2,
            cache_config=config.cache_config,
            prefix="model.layers.0.self_attn.attn",
            attn_backend=TritonAttentionBackend,
        )
    layer_config = layer.get_kv_cache_config(config)
    assert layer_config is not None
    spec = layer_config.spec
    assert isinstance(spec, AttentionSpec)
    assert spec.dtype == torch.bfloat16
    assert spec.kv_quant_mode == KVQuantMode.NONE


def test_invalid_preset_options():
    with pytest.raises(ValueError, match="Unknown kv_cache_preset"):
        CacheConfig(kv_cache_preset="unknown")
    with pytest.raises(ValueError, match="num_sink_tokens"):
        CacheConfig(num_sink_tokens=-1)
    with pytest.raises(ValueError, match="requires int4_per_token_head"):
        CacheConfig(cache_dtype="fp8", kv_cache_preset="layer0_bf16_key_centered")
    with pytest.raises(ValueError, match="kv_cache_dtype_skip_layers"):
        CacheConfig(
            kv_cache_preset="layer0_bf16", kv_cache_dtype_per_layer={"fp8_ds_mla": "0"}
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_key_centering_logit_identity(dtype):
    generator = torch.Generator().manual_seed(39)
    keys = torch.randn(2, 3, 32, 16, generator=generator) * 0.1
    keys += torch.randn(2, 3, 1, 16, generator=generator) * 2
    query = torch.randn(2, 3, 5, 16, generator=generator) * 0.25
    keys, query = (
        tensor.to(current_platform.device_type, dtype) for tensor in (keys, query)
    )
    centered, mean = center_keys(keys)
    expected = query.float() @ keys.float().transpose(-1, -2)
    actual = query.float() @ centered.transpose(-1, -2) + key_logit_correction(
        query, mean
    )
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
    torch.testing.assert_close(
        centered.mean(-2), torch.zeros_like(mean.squeeze(-2)), atol=1e-6, rtol=0
    )


def _unpack(cache, scale, slots):
    packed = cache[..., :-4]
    codes = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
    bits = scale.view(torch.int32)
    values = (codes.float() - (bits & 15).unsqueeze(-1)) * (bits & -16).view(
        torch.float32
    ).unsqueeze(-1)
    return values.flatten(0, 1)[slots]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_protected_int4_paged_decode(dtype, monkeypatch):
    device = current_platform.device_type
    if current_platform.is_cpu():
        # The Triton backend requests an accelerator index to prebuild RHT signs.
        monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    generator = torch.Generator().manual_seed(912)
    keys = torch.randn(24, 2, 64, generator=generator) * 0.15
    keys += torch.randn(1, 2, 64, generator=generator) * 2
    keys = keys.to(device, dtype)
    values = torch.randn(24, 2, 64, generator=generator).to(device, dtype)
    query = torch.randn(1, 2, 64, generator=generator).to(device, dtype)
    slots = torch.tensor([*range(32, 48), *range(16, 24)], device=device)
    metadata = TritonAttentionMetadata(
        num_actual_tokens=1,
        max_query_len=1,
        query_start_loc=torch.tensor([0, 1], device=device, dtype=torch.int32),
        max_seq_len=24,
        seq_lens=torch.tensor([24], device=device, dtype=torch.int32),
        block_table=torch.tensor([[2, 1, 0, 0]], device=device, dtype=torch.int32),
        seq_threshold_3D=0,
        num_par_softmax_segments=1,
        softmax_segm_output=torch.empty(0, device=device),
        softmax_segm_max=torch.empty(0, device=device),
        softmax_segm_expsum=torch.empty(0, device=device),
        causal=True,
    )
    reference = (keys.float() * query.float()).sum(-1) / 8
    rotated = single_rht(query.float()).to(dtype).float()

    def run(sinks):
        preset = {
            None: None,
            0: "layer0_bf16_key_centered",
            4: "layer0_bf16_sink_protected",
        }[sinks]
        config = create_test_vllm_config(
            model_config_kwargs={"dtype": dtype},
            cache_config=CacheConfig(
                cache_dtype="int4_per_token_head", kv_cache_preset=preset, block_size=16
            ),
        )
        name = "model.layers.1.self_attn.attn"
        with set_current_vllm_config(config), set_default_torch_dtype(dtype):
            layer = Attention(
                num_heads=2,
                head_size=64,
                scale=0.125,
                num_kv_heads=2,
                cache_config=config.cache_config,
                prefix=name,
                attn_backend=TritonAttentionBackend,
            )
            layer_config = layer.get_kv_cache_config(config)
            assert layer_config is not None
            spec = customize_layer_config(
                layer.get_attn_backend(), layer_config, name
            ).spec
        assert isinstance(spec, AttentionSpec)
        width = spec.state_content_size_bytes
        cache = torch.zeros(4, 2, 16, width, dtype=torch.uint8, device=device)
        assert cache.nbytes == spec.real_page_size_bytes * 4
        prefix = None
        packed = cache
        if sinks is not None:
            packed, prefix = split_int4_pages(cache, 64, sinks, dtype)
        key_cache, value_cache = packed.transpose(1, 2).chunk(2, dim=-1)
        key_scale = key_cache[..., -4:].view(torch.float32).squeeze(-1)
        value_scale = value_cache[..., -4:].view(torch.float32).squeeze(-1)
        for chunk in (slice(0, 17), slice(17, 24)):
            layer.impl.do_kv_cache_update(
                layer, keys[chunk], values[chunk], cache, slots[chunk]
            )
        decoded = _unpack(key_cache, key_scale, slots)
        decoded_values = _unpack(value_cache, value_scale, slots)
        if prefix is not None:
            decoded += prefix[slots // 16, :, (slots % 16).clamp_max(1)].float()
            decoded[:sinks] = prefix[2, :, 2::2].transpose(0, 1)
            decoded_values[:sinks] = prefix[2, :, 3::2].transpose(0, 1)
            torch.testing.assert_close(
                decoded[:sinks].to(dtype),
                single_rht(keys.float()).to(dtype)[:sinks],
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                decoded_values[:sinks].to(dtype),
                single_rht(values.float()).to(dtype)[:sinks],
                rtol=0,
                atol=0,
            )
        logits = (decoded * rotated).sum(-1) / 512
        weighted = (logits.softmax(0).unsqueeze(-1) * decoded_values).sum(0)
        expected = single_rht(weighted.to(dtype).float(), inverse=True) / 64
        output = torch.empty_like(query)
        result = layer.impl.forward(
            layer, query, keys[-1:], values[-1:], cache, metadata, output
        )
        assert result is output
        torch.testing.assert_close(
            output[0],
            expected.to(dtype),
            rtol=0,
            atol=1e-5 if dtype == torch.float32 else 0.004,
        )
        error = (reference - logits).abs()
        mse = (keys.float() - single_rht(decoded, inverse=True) / 64).square().mean()
        return mse, error.square().mean(), error.max()

    baseline = run(None)
    for sinks in (0, 4):
        protected = run(sinks)
        for measured, raw in zip(protected, baseline):
            assert measured < raw
