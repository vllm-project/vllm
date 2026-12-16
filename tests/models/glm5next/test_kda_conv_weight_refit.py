# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash KDA q|k|v short convs are one fused parameter.

The conv kernels read `conv1d.weight` directly, so an RL refit must reach it
through every write path (#55087), and FULL cudagraphs capture its address, so
it must never move.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import Glm5NextConfig, Glm5NextTextConfig

from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.lora.layers import ColumnParallelLinearWithLoRA
from vllm.model_executor.layers.attention import is_deferred_attention_layer
from vllm.model_executor.model_loader.reload import finish_reload, start_reload
from vllm.model_executor.model_loader.reload.inplace import reload_weights
from vllm.model_executor.model_loader.reload.layerwise import (
    finalize_layerwise_reload,
    initialize_layerwise_reload,
    record_metadata_for_reloading,
)
from vllm.models.glm5next.common import kda
from vllm.models.glm5next.common.model import Glm5NextModel
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

CHANNELS, KERNEL = 8, 4


def _checkpoint_weights(seed: int) -> list[torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(CHANNELS, 1, KERNEL, generator=gen) for _ in range(3)]


def _load(conv1d: nn.Module, weights: list[torch.Tensor]) -> None:
    for shard_id, weight in enumerate(weights):
        conv1d.weight.weight_loader(conv1d.weight, weight, shard_id)


def _kernel_view(conv1d: nn.Module) -> torch.Tensor:
    return conv1d.weight.view(conv1d.weight.size(0), conv1d.weight.size(-1))


@pytest.fixture
def conv1d(dist_init) -> nn.Module:
    return kda._fused_qkv_conv1d(KERNEL, CHANNELS, 1, 0, prefix="conv1d")


def test_fused_conv_loads_checkpoint_shards_in_qkv_order(conv1d):
    weights = _checkpoint_weights(seed=0)
    _load(conv1d, [w.view(CHANNELS, KERNEL) for w in weights[:1]] + weights[1:])
    assert conv1d.weight.shape == (3 * CHANNELS, 1, KERNEL)
    assert torch.equal(_kernel_view(conv1d), torch.cat(weights).squeeze(1))


def test_model_refits_lora_wrapped_conv(dist_init, tmp_path):
    """A refit after LoRA wrapping takes plain HF shard names and updates the
    packed parameter, and the wrapper stays in place."""
    text_config = Glm5NextTextConfig(
        vocab_size=32,
        pad_token_id=0,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        layer_types=["linear_attention"],
        mlp_layer_types=["dense"],
        linear_num_heads=1,
        linear_head_dim=CHANNELS,
        linear_conv_kernel_dim=KERNEL,
        index_topk=16,
        mla_use_nope=True,
        mhc=False,
    )
    Glm5NextConfig(
        text_config=text_config, architectures=["Glm5NextForConditionalGeneration"]
    ).save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=32,
        )
    )
    with set_current_vllm_config(config):
        model = Glm5NextModel(vllm_config=config)
        record_metadata_for_reloading(model)
        attn = model.layers[0].self_attn
        attn.conv1d = wrapper = ColumnParallelLinearWithLoRA(attn.conv1d)
        weights = _checkpoint_weights(seed=0)
        start_reload(model)
        loaded = model.load_weights(
            (f"layers.0.self_attn.{part}_conv1d.weight", weight)
            for part, weight in zip("qkv", weights, strict=True)
        )
        finish_reload(model, config.model_config, torch.device("cpu"))
    assert loaded == {"layers.0.self_attn.conv1d.weight"}
    assert attn.conv1d is wrapper
    assert torch.equal(_kernel_view(wrapper), torch.cat(weights).squeeze(1))


def test_refit_updates_fused_conv_without_moving_it(conv1d):
    """Refits through load_weights (RL weight sync) and through the layerwise
    reload (`reload_weights`) both land at the original address."""
    data_ptr = conv1d.weight.data_ptr()
    _load(conv1d, _checkpoint_weights(seed=0))

    refit = _checkpoint_weights(seed=1)
    _load(conv1d, refit)
    assert torch.equal(_kernel_view(conv1d), torch.cat(refit).squeeze(1))

    reload = _checkpoint_weights(seed=2)
    model = nn.Sequential(conv1d)
    record_metadata_for_reloading(model)
    initialize_layerwise_reload(model)
    _load(conv1d, reload)
    finalize_layerwise_reload(model, model_config=None)
    assert torch.equal(_kernel_view(conv1d), torch.cat(reload).squeeze(1))
    assert conv1d.weight.data_ptr() == data_ptr


def _decode_layer(conv1d: nn.Module) -> kda.Glm5NextLinearAttention:
    layer = object.__new__(kda.Glm5NextLinearAttention)
    nn.Module.__init__(layer)
    layer.prefix = "layer.0"
    layer.conv1d = conv1d
    layer.local_num_heads, layer.head_dim = 1, CHANNELS
    layer.local_projection_size = CHANNELS
    layer.kda_safe_gate, layer.kda_lower_bound = True, -5.0
    layer.A_log = layer.dt_bias = None
    layer._conv_state_dim_first = True
    layer.kda_decode_backend = "triton"
    layer._use_aiter_decode = False
    layer.kv_cache = (torch.zeros(1, 3 * CHANNELS, KERNEL - 1), None)
    layer._use_aiter_conv1d = False
    layer._register_aiter_conv1d_weight()
    layer._batch_gate_b = False
    return layer


def _patch_one_decode_step(monkeypatch, layer: kda.Glm5NextLinearAttention) -> None:
    metadata = GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=1,
        num_decode_tokens=1,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=1,
        non_spec_query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        non_spec_state_indices_tensor=torch.zeros(1, dtype=torch.int32),
    )
    monkeypatch.setattr(
        kda,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={layer.prefix: metadata}),
    )


def test_decode_reads_refitted_fused_conv(conv1d, monkeypatch):
    """Decode must hand the conv kernel `conv1d.weight` itself, not a copy
    cached by an earlier forward, so refits reach the address FULL cudagraphs
    capture (#55087)."""
    layer = _decode_layer(conv1d)
    _patch_one_decode_step(monkeypatch, layer)
    seen = []

    def conv_update(x, conv_state, weight, *args, **kwargs):
        seen.append(weight)
        return x

    monkeypatch.setattr(kda, "causal_conv1d_update", conv_update)
    monkeypatch.setattr(
        kda, "fused_recurrent_kda", lambda **kwargs: (kwargs["out"], None)
    )

    def decode() -> torch.Tensor:
        layer._forward(
            torch.zeros(1, 3 * CHANNELS),
            torch.zeros(1, 1, 1, CHANNELS),
            torch.zeros(1, 1, 1),
            torch.zeros(1, 1, 1, CHANNELS),
            torch.zeros(1, 1, CHANNELS),
        )
        return seen.pop()

    for seed in (0, 1):
        weights = _checkpoint_weights(seed)
        _load(conv1d, weights)
        weight = decode()
        assert weight.data_ptr() == conv1d.weight.data_ptr()
        assert torch.equal(weight, torch.cat(weights).squeeze(1))


def _aiter_layout(weights: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack([weight.squeeze(1).transpose(0, 1) for weight in weights])


def _reload_kernel_format(model: nn.Module, weights: list[torch.Tensor]) -> None:
    """Kernel-format weights are copied into the parameters, bypassing the
    loader, and the post-load hooks run under `weights_already_processed()`."""
    reload_weights(
        SimpleNamespace(
            model_config=SimpleNamespace(quantization=None),
            load_config=None,
            lora_config=None,
        ),
        model,
        [("0.conv1d.weight", torch.cat(weights))],
        weights_path=None,
        is_checkpoint_format=False,
    )


def test_aiter_decode_reads_refitted_fused_conv(conv1d, monkeypatch):
    """AITER's decode reads `decode_conv1d_weight`, a `[3, K, C]` copy of
    `conv1d.weight`. Refits through load_weights, the layerwise reload and the
    kernel-format in-place reload must refresh it in place, at the address FULL
    cudagraphs capture."""
    layer = _decode_layer(conv1d)
    layer.conv_size = KERNEL
    layer.o_norm = SimpleNamespace(weight=None, eps=1e-6)
    layer._use_aiter_decode = True
    layer._register_decode_conv1d_weight()
    # vLLM's loaders and the layerwise reload call its
    # process_weights_after_loading only if this holds.
    assert is_deferred_attention_layer(layer)
    data_ptr = layer.decode_conv1d_weight.data_ptr()
    _patch_one_decode_step(monkeypatch, layer)
    seen = []
    monkeypatch.setattr(
        kda.rocm_aiter_ops,
        "kda_fused_recurrent_packed_decode",
        lambda **kwargs: seen.append(kwargs["conv_weight"]),
    )

    def decode() -> torch.Tensor:
        layer._forward(
            torch.zeros(1, 3 * CHANNELS),
            torch.zeros(1, 1, 1, CHANNELS),
            torch.zeros(1, 1, 1),
            torch.zeros(1, 1, 1, CHANNELS),
            g2=torch.zeros(1, 1, CHANNELS),
        )
        return seen.pop()

    for seed in (0, 1):
        weights = _checkpoint_weights(seed)
        _load(conv1d, weights)
        weight = decode()
        assert weight.data_ptr() == data_ptr
        assert torch.equal(weight, _aiter_layout(weights))

    reload = _checkpoint_weights(seed=2)
    model = nn.Sequential(layer)
    record_metadata_for_reloading(model)
    initialize_layerwise_reload(model)
    _load(conv1d, reload)
    finalize_layerwise_reload(model, SimpleNamespace(dtype=torch.float32))
    weight = decode()
    assert weight.data_ptr() == data_ptr
    assert torch.equal(weight, _aiter_layout(reload))

    kernel_format = _checkpoint_weights(seed=3)
    _reload_kernel_format(model, kernel_format)
    weight = decode()
    assert weight.data_ptr() == data_ptr
    assert torch.equal(weight, _aiter_layout(kernel_format))


def test_aiter_prefill_conv_weight_follows_refits(conv1d):
    """AITER's prefill conv reads `aiter_conv1d_weight`, a bf16 copy of
    `conv1d.weight`. Refits through load_weights, the layerwise reload and the
    kernel-format in-place reload must refresh it in place, and the layer may
    take that conv only while the copy holds the fp32 weight exactly."""
    layer = _decode_layer(conv1d)
    layer._register_decode_conv1d_weight()
    layer._use_aiter_conv1d = True
    layer._register_aiter_conv1d_weight()
    data_ptr = layer.aiter_conv1d_weight.data_ptr()

    def bf16_values(seed: int) -> list[torch.Tensor]:
        """Checkpoint weights that a bf16 checkpoint can hold."""
        return [weight.bfloat16().float() for weight in _checkpoint_weights(seed)]

    def check(weights: list[torch.Tensor], exact: bool) -> None:
        assert layer._aiter_conv1d_exact == exact
        assert layer.aiter_conv1d_weight.data_ptr() == data_ptr
        expected = torch.cat(weights).squeeze(1).bfloat16()
        assert torch.equal(layer.aiter_conv1d_weight, expected)

    for seed in (0, 1):
        _load(conv1d, bf16_values(seed))
        check(bf16_values(seed), exact=True)
    _load(conv1d, _checkpoint_weights(seed=2))
    check(_checkpoint_weights(seed=2), exact=False)

    model = nn.Sequential(layer)
    record_metadata_for_reloading(model)
    initialize_layerwise_reload(model)
    _load(conv1d, bf16_values(seed=3))
    finalize_layerwise_reload(model, SimpleNamespace(dtype=torch.float32))
    check(bf16_values(seed=3), exact=True)

    _reload_kernel_format(model, bf16_values(seed=4))
    check(bf16_values(seed=4), exact=True)
    _reload_kernel_format(model, _checkpoint_weights(seed=5))
    check(_checkpoint_weights(seed=5), exact=False)
