# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.model_executor.layers.linear import StackedColumnParallelLinear
from vllm.model_executor.models.qwen_audio_jev import (
    N_MELS,
    JevAudioAdaptor,
    JevAudioEncoder,
    JevAudioInputs,
    JevTinyAudioEncoder,
)
from vllm.platforms import current_platform

CONFIG = {
    "input_size": 8,
    "encoder_dim": 32,
    "conv_dim": 24,
    "num_blocks": 2,
    "attention_heads": 4,
    "kv_heads": 2,
    "head_dim": 8,
    "intermediate_size": 48,
    "kernel_size": 5,
    "block_causal_size": 4,
    "rope_theta": 10000.0,
    "rms_norm_eps": 1e-6,
    "adaptor_downsample_rate": 2,
    "adaptor_num_layers": 2,
    "adaptor_ffn_dim": 64,
    "adaptor_attention_heads": 4,
}


def _init_stacked_linears(module: nn.Module) -> None:
    """Initialize vLLM parallel linear weights (allocated uninitialized)."""
    with torch.no_grad():
        for sub in module.modules():
            if hasattr(sub, "quant_method") and hasattr(sub, "weight"):
                sub.weight.normal_(0.0, sub.input_size**-0.5)
                if getattr(sub, "bias", None) is not None:
                    sub.bias.normal_(0.0, 0.1)


def _ref_base_encoder_single(
    weights: dict[str, torch.Tensor],
    config: dict,
    speech: torch.Tensor,
) -> torch.Tensor:
    size = config["encoder_dim"]
    heads = config["attention_heads"]
    head_dim = size // heads
    pad = (config["kernel_size"] - 1) // 2

    x = F.gelu(
        F.conv1d(
            speech.transpose(0, 1).unsqueeze(0),
            weights["conv1.conv.weight"],
            weights["conv1.conv.bias"],
            stride=2,
            padding=1,
        )
    )
    x = F.gelu(
        F.conv1d(
            x,
            weights["conv2.conv.weight"],
            weights["conv2.conv.bias"],
            stride=2,
            padding=1,
        )
    )[0].transpose(0, 1)
    time = x.shape[0]

    freq = 1.0 / (
        config["rope_theta"]
        ** (torch.arange(0, head_dim, 2, device=x.device).float() / head_dim)
    )
    angle = torch.outer(torch.arange(time, device=x.device).float(), freq)
    angle = torch.cat((angle, angle), dim=-1)
    cos = angle.cos().to(x.dtype)[None, None]
    sin = angle.sin().to(x.dtype)[None, None]

    def rotate(t: torch.Tensor) -> torch.Tensor:
        left, right = t.chunk(2, dim=-1)
        return t * cos + torch.cat((-right, left), dim=-1) * sin

    for i in range(config["num_blocks"]):
        p = f"blocks.{i}"
        h = F.layer_norm(
            x, (size,), weights[f"{p}.attn_ln.weight"], weights[f"{p}.attn_ln.bias"]
        )
        q = F.linear(
            h, weights[f"{p}.attn.query.weight"], weights[f"{p}.attn.query.bias"]
        )
        k = F.linear(h, weights[f"{p}.attn.key.weight"])
        v = F.linear(
            h, weights[f"{p}.attn.value.weight"], weights[f"{p}.attn.value.bias"]
        )
        mem = F.conv1d(
            F.pad(v.transpose(0, 1).unsqueeze(0), (pad, pad)),
            weights[f"{p}.attn.fsmn_block.weight"],
            groups=size,
        )[0].transpose(0, 1)
        mem = mem + v
        q, k, v = (
            t.reshape(1, time, heads, head_dim).transpose(1, 2) for t in (q, k, v)
        )
        attn_out = F.scaled_dot_product_attention(rotate(q), rotate(k), v)
        attn_out = F.linear(
            attn_out.transpose(1, 2).reshape(time, size),
            weights[f"{p}.attn.out.weight"],
            weights[f"{p}.attn.out.bias"],
        )
        x = x + attn_out + mem
        h = F.layer_norm(
            x, (size,), weights[f"{p}.mlp_ln.weight"], weights[f"{p}.mlp_ln.bias"]
        )
        h = F.gelu(
            F.linear(h, weights[f"{p}.mlp.0.weight"], weights[f"{p}.mlp.0.bias"])
        )
        x = x + F.linear(h, weights[f"{p}.mlp.2.weight"], weights[f"{p}.mlp.2.bias"])

    return F.layer_norm(x, (size,), weights["ln_post.weight"], weights["ln_post.bias"])


def _ref_tiny_encoder_single(
    weights: dict[str, torch.Tensor],
    config: dict,
    speech: torch.Tensor,
) -> torch.Tensor:
    heads, kv_heads = config["attention_heads"], config["kv_heads"]
    head_dim = config["head_dim"]
    eps = config["rms_norm_eps"]

    def rms_norm(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        val = t.float()
        val = val * torch.rsqrt(val.square().mean(-1, keepdim=True) + eps)
        return w * val.to(t.dtype)

    x = F.gelu(
        F.conv1d(
            speech.transpose(0, 1).unsqueeze(0),
            weights["conv1.conv.weight"],
            weights["conv1.conv.bias"],
            stride=2,
            padding=1,
        )
    )
    x = F.gelu(
        F.conv1d(
            x,
            weights["conv2.conv.weight"],
            weights["conv2.conv.bias"],
            stride=2,
            padding=1,
        )
    )[0].transpose(0, 1)
    time = x.shape[0]
    positions = torch.arange(time, device=x.device)
    blocks = positions // config["block_causal_size"]
    mask = blocks[None, :] <= blocks[:, None]
    freq = 1.0 / (
        config["rope_theta"]
        ** (torch.arange(0, head_dim, 2, device=x.device).float() / head_dim)
    )
    angle = torch.outer(positions.float(), freq)
    angle = torch.cat((angle, angle), dim=-1)
    cos = angle.cos().to(x.dtype)[None, None]
    sin = angle.sin().to(x.dtype)[None, None]

    def rotate(t: torch.Tensor) -> torch.Tensor:
        left, right = t.chunk(2, dim=-1)
        return t * cos + torch.cat((-right, left), dim=-1) * sin

    groups = heads // kv_heads
    for i in range(config["num_blocks"]):
        p = f"layers.{i}"
        h = rms_norm(x, weights[f"{p}.input_layernorm.weight"])
        q = rms_norm(
            F.linear(h, weights[f"{p}.self_attn.q_proj.weight"]).view(
                1, time, heads, head_dim
            ),
            weights[f"{p}.self_attn.q_norm.weight"],
        )
        k = rms_norm(
            F.linear(h, weights[f"{p}.self_attn.k_proj.weight"]).view(
                1, time, kv_heads, head_dim
            ),
            weights[f"{p}.self_attn.k_norm.weight"],
        )
        v = F.linear(h, weights[f"{p}.self_attn.v_proj.weight"]).view(
            1, time, kv_heads, head_dim
        )
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        q, k = rotate(q), rotate(k)
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        attn_out = F.linear(
            attn_out.transpose(1, 2).reshape(time, heads * head_dim),
            weights[f"{p}.self_attn.o_proj.weight"],
        )
        x = x + attn_out
        h = rms_norm(x, weights[f"{p}.post_attention_layernorm.weight"])
        gate = F.linear(h, weights[f"{p}.mlp.gate_proj.weight"])
        up = F.linear(h, weights[f"{p}.mlp.up_proj.weight"])
        x = x + F.linear(F.silu(gate) * up, weights[f"{p}.mlp.down_proj.weight"])

    return rms_norm(x, weights["norm.weight"])


@pytest.mark.usefixtures("dist_init")
@pytest.mark.parametrize("encoder_cls", [JevAudioEncoder, JevTinyAudioEncoder])
@pytest.mark.parametrize("frames", [1, 5, 16, 21, 22, 23])
def test_encoder_batch_independence(encoder_cls, frames):
    """A clip encodes the same alone and alongside a longer neighbour."""
    torch.manual_seed(0)
    device = current_platform.device_type
    encoder = encoder_cls(CONFIG).to(device=device, dtype=torch.float32).eval()
    _init_stacked_linears(encoder)
    clip = torch.randn(frames, 8, device=device, dtype=torch.float32)
    neighbour = torch.randn(40, 8, device=device, dtype=torch.float32)

    with torch.inference_mode():
        alone, alone_lens = encoder([clip])
        batched, batched_lens = encoder([clip, neighbour])

    assert batched_lens == [alone_lens[0], 10]
    first, second = batched.split(batched_lens)
    assert second.shape[0] == 10
    torch.testing.assert_close(first, alone, rtol=1e-3, atol=1e-3)


@pytest.mark.usefixtures("dist_init")
def test_fused_base_encoder_matches_reference_and_loads_weights():
    torch.manual_seed(0)
    device = current_platform.device_type
    size = CONFIG["encoder_dim"]
    weights: dict[str, torch.Tensor] = {
        "conv1.conv.weight": torch.randn(size, CONFIG["input_size"], 3) * 0.1,
        "conv1.conv.bias": torch.randn(size) * 0.1,
        "conv2.conv.weight": torch.randn(size, size, 3) * 0.1,
        "conv2.conv.bias": torch.randn(size) * 0.1,
        "ln_post.weight": torch.ones(size) + torch.randn(size) * 0.05,
        "ln_post.bias": torch.randn(size) * 0.05,
    }
    for i in range(CONFIG["num_blocks"]):
        p = f"blocks.{i}"
        weights.update(
            {
                f"{p}.attn.query.weight": torch.randn(size, size) * 0.1,
                f"{p}.attn.query.bias": torch.randn(size) * 0.1,
                f"{p}.attn.key.weight": torch.randn(size, size) * 0.1,
                f"{p}.attn.value.weight": torch.randn(size, size) * 0.1,
                f"{p}.attn.value.bias": torch.randn(size) * 0.1,
                f"{p}.attn.out.weight": torch.randn(size, size) * 0.1,
                f"{p}.attn.out.bias": torch.randn(size) * 0.1,
                f"{p}.attn.fsmn_block.weight": torch.randn(
                    size, 1, CONFIG["kernel_size"]
                )
                * 0.1,
                f"{p}.attn_ln.weight": torch.ones(size) + torch.randn(size) * 0.05,
                f"{p}.attn_ln.bias": torch.randn(size) * 0.05,
                f"{p}.mlp.0.weight": torch.randn(size * 4, size) * 0.1,
                f"{p}.mlp.0.bias": torch.randn(size * 4) * 0.1,
                f"{p}.mlp.2.weight": torch.randn(size, size * 4) * 0.1,
                f"{p}.mlp.2.bias": torch.randn(size) * 0.1,
                f"{p}.mlp_ln.weight": torch.ones(size) + torch.randn(size) * 0.05,
                f"{p}.mlp_ln.bias": torch.randn(size) * 0.05,
            }
        )

    encoder = JevAudioEncoder(CONFIG).to(device=device, dtype=torch.float32).eval()
    encoder.load_weights((k, v.to(device)) for k, v in weights.items())
    for mod in encoder.modules():
        if isinstance(mod, StackedColumnParallelLinear):
            assert mod.pop_missing_shards() == []

    dev_weights = {k: v.to(device) for k, v in weights.items()}
    for frame_lens in ([40], [5, 21, 40], [40, 40]):
        chunks = [
            torch.randn(n, CONFIG["input_size"], device=device) for n in frame_lens
        ]
        with torch.inference_mode():
            out, out_lens = encoder(chunks)
            refs = [_ref_base_encoder_single(dev_weights, CONFIG, c) for c in chunks]
        assert out_lens == [r.shape[0] for r in refs]
        torch.testing.assert_close(out, torch.cat(refs), rtol=1e-3, atol=1e-3)


@pytest.mark.usefixtures("dist_init")
def test_fused_tiny_encoder_matches_reference_and_loads_weights():
    torch.manual_seed(0)
    device = current_platform.device_type
    size = CONFIG["encoder_dim"]
    q_size = CONFIG["attention_heads"] * CONFIG["head_dim"]
    kv_size = CONFIG["kv_heads"] * CONFIG["head_dim"]
    inter = CONFIG["intermediate_size"]
    weights: dict[str, torch.Tensor] = {
        "conv1.conv.weight": torch.randn(CONFIG["conv_dim"], CONFIG["input_size"], 3)
        * 0.1,
        "conv1.conv.bias": torch.randn(CONFIG["conv_dim"]) * 0.1,
        "conv2.conv.weight": torch.randn(size, CONFIG["conv_dim"], 3) * 0.1,
        "conv2.conv.bias": torch.randn(size) * 0.1,
        "norm.weight": torch.ones(size) + torch.randn(size) * 0.05,
    }
    for i in range(CONFIG["num_blocks"]):
        p = f"layers.{i}"
        weights.update(
            {
                f"{p}.self_attn.q_proj.weight": torch.randn(q_size, size) * 0.1,
                f"{p}.self_attn.k_proj.weight": torch.randn(kv_size, size) * 0.1,
                f"{p}.self_attn.v_proj.weight": torch.randn(kv_size, size) * 0.1,
                f"{p}.self_attn.o_proj.weight": torch.randn(size, q_size) * 0.1,
                f"{p}.self_attn.q_norm.weight": torch.ones(CONFIG["head_dim"])
                + torch.randn(CONFIG["head_dim"]) * 0.05,
                f"{p}.self_attn.k_norm.weight": torch.ones(CONFIG["head_dim"])
                + torch.randn(CONFIG["head_dim"]) * 0.05,
                f"{p}.mlp.gate_proj.weight": torch.randn(inter, size) * 0.1,
                f"{p}.mlp.up_proj.weight": torch.randn(inter, size) * 0.1,
                f"{p}.mlp.down_proj.weight": torch.randn(size, inter) * 0.1,
                f"{p}.input_layernorm.weight": torch.ones(size)
                + torch.randn(size) * 0.05,
                f"{p}.post_attention_layernorm.weight": torch.ones(size)
                + torch.randn(size) * 0.05,
            }
        )

    encoder = JevTinyAudioEncoder(CONFIG).to(device=device, dtype=torch.float32).eval()
    encoder.load_weights((k, v.to(device)) for k, v in weights.items())
    for mod in encoder.modules():
        if isinstance(mod, StackedColumnParallelLinear):
            assert mod.pop_missing_shards() == []

    dev_weights = {k: v.to(device) for k, v in weights.items()}
    for frame_lens in ([40], [5, 21, 40], [40, 40]):
        chunks = [
            torch.randn(n, CONFIG["input_size"], device=device) for n in frame_lens
        ]
        with torch.inference_mode():
            out, out_lens = encoder(chunks)
            refs = [_ref_tiny_encoder_single(dev_weights, CONFIG, c) for c in chunks]
        assert out_lens == [r.shape[0] for r in refs]
        torch.testing.assert_close(out, torch.cat(refs), rtol=1e-3, atol=1e-3)


@pytest.mark.usefixtures("dist_init")
def test_adaptor_batch_independence():
    torch.manual_seed(0)
    device = current_platform.device_type
    adaptor = JevAudioAdaptor(CONFIG, hidden_size=32).to(device=device).eval()
    _init_stacked_linears(adaptor)
    x0 = torch.randn(5, CONFIG["encoder_dim"], device=device)
    x1 = torch.randn(10, CONFIG["encoder_dim"], device=device)

    with torch.inference_mode():
        (alone,) = adaptor.adapt(x0, [5])
        out0, out1 = adaptor.adapt(torch.cat([x0, x1]), [5, 10])

    assert out0.shape == (3, 32)
    assert out1.shape == (5, 32)
    torch.testing.assert_close(out0, alone, rtol=1e-3, atol=1e-3)


def test_jev_audio_inputs_tensor_schema():
    batched = JevAudioInputs(input_features=torch.randn(2, 50, N_MELS))
    assert batched["input_features"].shape == (2, 50, N_MELS)
    varlen = JevAudioInputs(
        input_features=[torch.randn(30, N_MELS), torch.randn(80, N_MELS)]
    )
    assert len(varlen["input_features"]) == 2
    with pytest.raises(ValueError):
        JevAudioInputs(input_features=torch.randn(2, 50, N_MELS - 1))
