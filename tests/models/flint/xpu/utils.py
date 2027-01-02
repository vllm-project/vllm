# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Torch references, the platform gate and the tiny config of the Flint XPU
tests. The references are kept here rather than imported from the CUDA tests
in `tests/models/flint/`, which skip off CUDA and compare against CUDA-only
ops."""

import json
from typing import Any

import pytest
import torch

from vllm.platforms import current_platform

DEVICE = "xpu"

requires_xpu = pytest.mark.skipif(not current_platform.is_xpu(), reason="Flint XPU")

# Real Flint dimensions (RecursiveSI/flint config.json).
HIDDEN = 2048
HEAD_DIM = 128
NUM_HEADS = 32
NUM_KV_HEADS = 4
EPS = 1e-6
ROPE_THETA = 10000.0

# Six layers cover every Flint layer type: dense + full/NoPE (0, 1),
# MoE + sliding/RoPE (2-4), MoE + full/NoPE (5). The window is shorter than
# the test prompts, so sliding layers drop keys.
TINY_CONFIG: dict[str, Any] = {
    "architectures": ["FlintForCausalLM"],
    "model_type": "flint",
    "torch_dtype": "bfloat16",
    "vocab_size": 1024,
    "hidden_size": 512,
    "intermediate_size": 768,
    "num_hidden_layers": 6,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": HEAD_DIM,
    "max_position_embeddings": 4096,
    "rms_norm_eps": EPS,
    "rope_theta": ROPE_THETA,
    "sliding_window": 33,
    "use_sliding_window": True,
    "layer_types": [
        "full_attention",
        "full_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ],
    "no_rope_layer_indices": [0, 1, 5],
    "mlp_only_layers": [0, 1],
    "num_experts": 16,
    "num_experts_per_tok": 6,
    "moe_intermediate_size": 64,
    "shared_expert_intermediate_size": 128,
    "norm_topk_prob": True,
    "router_score_function": "sigmoid",
    "softmax_type": "learnable",
    "tie_word_embeddings": False,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": 0,
}


def write_config(path, config: dict[str, Any]) -> str:
    """Write `config` as the `config.json` of model directory `path`."""
    (path / "config.json").write_text(json.dumps(config))
    return str(path)


def assert_bf16_ulp(actual: torch.Tensor, expected: torch.Tensor, ulps: int = 1):
    """`actual` and `expected` (bf16) differ by at most `ulps` bf16 units in
    the last place: the kernels and the references round once, from fp32 values
    that differ only in the last fp32 bits (`rsqrt`, summation order)."""
    assert actual.dtype == expected.dtype == torch.bfloat16
    assert actual.shape == expected.shape
    a = actual.view(torch.int16).to(torch.int32)
    e = expected.view(torch.int16).to(torch.int32)
    # Order bf16 bit patterns monotonically (sign-magnitude -> two's complement).
    a = torch.where(a < 0, -32768 - a, a)
    e = torch.where(e < 0, -32768 - e, e)
    diff = (a - e).abs()
    assert int(diff.max()) <= ulps, (
        f"max {int(diff.max())} ulp, {int((diff > ulps).sum())} of {diff.numel()}"
    )


def ref_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """`bf16(x * rsqrt(mean(x^2) + eps) * w)` in fp32."""
    xf = x.float()
    rs = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * rs * w.float()).bfloat16()


def ref_fused_add_rms_norm(x, residual, w, eps: float = EPS):
    """`(rms_norm(x + residual) from the unrounded sum, bf16(x + residual))`."""
    s = x.float() + residual.float()
    rs = torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps)
    return (s * rs * w.float()).bfloat16(), s.bfloat16()


def ref_silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    g, u = x[:, :d].float(), x[:, d:].float()
    return (g / (1.0 + torch.exp(-g)) * u).bfloat16()


def rope_cos_sin(max_pos: int, head_dim: int = HEAD_DIM) -> torch.Tensor:
    """[max_pos, D] fp32 `cos | sin` table of NeoX RoPE (theta 1e4), as
    `get_rope(..., dtype=torch.float32)` builds it."""
    inv_freq = 1.0 / (
        ROPE_THETA ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    freqs = torch.outer(torch.arange(max_pos, dtype=torch.float32), inv_freq)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1)


def ref_qk_norm_rope(x, w, positions, cos_sin, eps: float = EPS):
    """Per-head RMSNorm (rounded to bf16) then NeoX RoPE in fp32 from the fp32
    table, rounded to bf16. `x` [T, H, D]; no RoPE if `cos_sin` is None."""
    n = ref_rms_norm(x, w, eps).float()
    if cos_sin is None:
        return n.bfloat16()
    half = x.shape[-1] // 2
    cs = cos_sin[positions.long()]
    cos, sin = cs[:, None, :half], cs[:, None, half:]
    n1, n2 = n[..., :half], n[..., half:]
    return torch.cat([n1 * cos - n2 * sin, n2 * cos + n1 * sin], dim=-1).bfloat16()


def assert_rope_close(actual, expected, x, w, eps: float = EPS):
    """RoPE output vs `ref_qk_norm_rope`. The normalized inputs may differ by
    1 bf16 ulp (`rsqrt`, as `assert_bf16_ulp` allows for the norm), and RoPE
    mixes each element with its partner, so the bound scales with the pair's
    magnitude: `|a - e| <= 2^-7 * (|n1| + |n2|) + 2^-8 * |e|`."""
    n = ref_rms_norm(x, w, eps).float()
    half = x.shape[-1] // 2
    pair = n[..., :half].abs() + n[..., half:].abs()
    bound = 2.0**-7 * torch.cat([pair, pair], dim=-1) + 2.0**-8 * expected.float().abs()
    err = (actual.float() - expected.float()).abs()
    assert (err <= bound).all(), (
        f"{int((err > bound).sum())} of {err.numel()} elements, "
        f"max excess {float((err - bound).max()):.3e}"
    )


def random_checkpoint(path, config: dict[str, Any], seed: int = 0) -> str:
    """Write `config` plus seeded random bf16 weights (HF tensor names, a
    distinct sink logit per head) as a loadable checkpoint in `path`."""
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(seed)
    h, d = config["hidden_size"], config["head_dim"]
    nq, nkv = config["num_attention_heads"], config["num_key_value_heads"]

    def rnd(*shape, scale=0.05):
        return (scale * torch.randn(*shape, generator=g)).bfloat16()

    def norm(n):
        return (1.0 + 0.1 * torch.randn(n, generator=g)).bfloat16()

    def mlp(prefix, inter):
        return {
            f"{prefix}.gate_proj.weight": rnd(inter, h),
            f"{prefix}.up_proj.weight": rnd(inter, h),
            f"{prefix}.down_proj.weight": rnd(h, inter),
        }

    w = {
        "model.embed_tokens.weight": rnd(config["vocab_size"], h, scale=1.0),
        "model.norm.weight": norm(h),
        "lm_head.weight": rnd(config["vocab_size"], h),
    }
    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}."
        w |= {
            p + "input_layernorm.weight": norm(h),
            p + "post_attention_layernorm.weight": norm(h),
            p + "self_attn.q_proj.weight": rnd(nq * d, h),
            p + "self_attn.k_proj.weight": rnd(nkv * d, h),
            p + "self_attn.v_proj.weight": rnd(nkv * d, h),
            p + "self_attn.o_proj.weight": rnd(h, nq * d),
            p + "self_attn.q_norm.weight": norm(d),
            p + "self_attn.k_norm.weight": norm(d),
            p + "self_attn.softmax_offset": torch.linspace(-2.0, 4.0, nq).bfloat16(),
        }
        if i in config["mlp_only_layers"]:
            w |= mlp(p + "mlp", config["intermediate_size"])
        else:
            w[p + "mlp.gate.weight"] = rnd(config["num_experts"], h, scale=0.5)
            w |= mlp(p + "mlp.shared_expert", config["shared_expert_intermediate_size"])
            for e in range(config["num_experts"]):
                w |= mlp(f"{p}mlp.experts.{e}", config["moe_intermediate_size"])
    save_file(
        {k: v.contiguous() for k, v in w.items()}, str(path / "model.safetensors")
    )
    write_config(path, config)
    return str(path)


def ref_prompt_logprobs(path, config: dict[str, Any], ids: list[int]) -> torch.Tensor:
    """fp32 torch reference of Flint (written from the architecture, not from
    vLLM): log-probability of each `ids[t + 1]` given `ids[: t + 1]`."""
    import math

    from safetensors.torch import load_file

    w = {k: v.float() for k, v in load_file(str(path / "model.safetensors")).items()}
    eps, d = config["rms_norm_eps"], config["head_dim"]
    nq, nkv = config["num_attention_heads"], config["num_key_value_heads"]
    t = len(ids)
    pos = torch.arange(t)

    def rms(x, wt):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * wt

    def mlp(prefix, x):
        gate = x @ w[prefix + "gate_proj.weight"].t()
        up = x @ w[prefix + "up_proj.weight"].t()
        return (torch.nn.functional.silu(gate) * up) @ w[
            prefix + "down_proj.weight"
        ].t()

    r = w["model.embed_tokens.weight"][torch.tensor(ids)]
    cos_sin = rope_cos_sin(t, d)
    half = d // 2
    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}."
        x = rms(r, w[p + "input_layernorm.weight"])
        q = rms(
            (x @ w[p + "self_attn.q_proj.weight"].t()).view(t, nq, d),
            w[p + "self_attn.q_norm.weight"],
        )
        k = rms(
            (x @ w[p + "self_attn.k_proj.weight"].t()).view(t, nkv, d),
            w[p + "self_attn.k_norm.weight"],
        )
        v = (x @ w[p + "self_attn.v_proj.weight"].t()).view(t, nkv, d)
        if i not in config["no_rope_layer_indices"]:
            cos, sin = cos_sin[:, None, :half], cos_sin[:, None, half:]
            q = torch.cat(
                [
                    q[..., :half] * cos - q[..., half:] * sin,
                    q[..., half:] * cos + q[..., :half] * sin,
                ],
                -1,
            )
            k = torch.cat(
                [
                    k[..., :half] * cos - k[..., half:] * sin,
                    k[..., half:] * cos + k[..., :half] * sin,
                ],
                -1,
            )
        k, v = k.repeat_interleave(nq // nkv, 1), v.repeat_interleave(nq // nkv, 1)
        s = torch.einsum("thd,shd->hts", q, k) / math.sqrt(d)
        allowed = pos[None, :] <= pos[:, None]
        if config["layer_types"][i] == "sliding_attention":
            allowed &= (pos[:, None] - pos[None, :]) < config["sliding_window"]
        s = s.masked_fill(~allowed[None], float("-inf"))
        sink = w[p + "self_attn.softmax_offset"].view(nq, 1, 1).expand(nq, t, 1)
        prob = torch.softmax(torch.cat([s, sink], -1), -1)[..., :t]
        a = torch.einsum("hts,shd->thd", prob, v).reshape(t, nq * d)
        r = r + a @ w[p + "self_attn.o_proj.weight"].t()
        x = rms(r, w[p + "post_attention_layernorm.weight"])
        if i in config["mlp_only_layers"]:
            r = r + mlp(p + "mlp.", x)
            continue
        scores = torch.sigmoid(x @ w[p + "mlp.gate.weight"].t())
        top_w, top_i = scores.topk(config["num_experts_per_tok"], -1)
        top_w = top_w / top_w.sum(-1, keepdim=True)
        m = mlp(p + "mlp.shared_expert.", x)
        for e in top_i.unique().tolist():
            rows, slot = (top_i == e).nonzero(as_tuple=True)
            m[rows] += top_w[rows, slot, None] * mlp(f"{p}mlp.experts.{e}.", x[rows])
        r = r + m
    logits = rms(r, w["model.norm.weight"]) @ w["lm_head.weight"].t()
    return torch.log_softmax(logits, -1)[torch.arange(t - 1), torch.tensor(ids[1:])]
