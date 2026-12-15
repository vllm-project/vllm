# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Torch references, the platform gate, the tiny config and a random
checkpoint in the Ergo checkpoint format for the Ergo XPU tests."""

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from vllm.platforms import current_platform

DEVICE = "xpu"

requires_xpu = pytest.mark.skipif(not current_platform.is_xpu(), reason="Ergo XPU")

# Real Ergo dimensions (Amazon-FMR/Ergo config.json).
HIDDEN = 8192
HEAD_DIM = 128
NUM_HEADS = 64
NUM_KV_HEADS = 8
EPS = 1e-12
ROPE_THETA = 1_000_000.0

# Four layers cover every Ergo layer type: dense FFN (0), MoE (1-3),
# sliding-window RoPE attention (0-2) and global NoPE attention (3). The window
# is shorter than the test prompts, so the sliding layers drop keys.
TINY_CONFIG: dict[str, Any] = {
    "architectures": ["ErgoForCausalLM"],
    "model_type": "ergo",
    "torch_dtype": "bfloat16",
    "vocab_size": 1024,
    "hidden_size": 1024,
    "num_hidden_layers": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": HEAD_DIM,
    "max_position_embeddings": 4096,
    "rope_theta": ROPE_THETA,
    "rms_norm_eps": EPS,
    "global_attention_every_n_layers": 4,
    "local_attention_window": 33,
    "num_experts": 16,
    "num_experts_per_tok": 4,
    "num_dense_blocks": 1,
    "first_dense_intermediate_size": 1024,
    "moe_intermediate_size": 256,
    "shared_intermediate_size": 512,
    "moe_routed_scaling_factor": 2 * math.sqrt(2),
    "moe_expert_output_rms_norm": True,
    "tie_word_embeddings": False,
    "bos_token_id": 2,
    "eos_token_id": 1,
    "pad_token_id": 0,
}


def write_config(path: Path, cfg: dict[str, Any]) -> str:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(cfg))
    return str(path)


def rms_norm(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x if w is None else x * w


def interleaved_rope(
    x: torch.Tensor, positions: torch.Tensor, theta: float
) -> torch.Tensor:
    """Rotate pairs `(x[2i], x[2i + 1])` of `[T, H, D]` by `pos * theta^(-2i/D)`."""
    d = x.shape[-1]
    inv_freq = theta ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
    angle = positions.double()[:, None] * inv_freq.to(positions.device)[None, :]
    cos = angle.cos().float()[:, None, :]
    sin = angle.sin().float()[:, None, :]
    even, odd = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = even * cos - odd * sin
    out[..., 1::2] = even * sin + odd * cos
    return out


def ref_qk_norm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """fp32 per-head RMSNorm + interleaved RoPE from the (cos | sin) cache,
    rounded once to `qkv.dtype`; v unchanged."""
    t = qkv.shape[0]
    x = qkv.float().view(t, num_q_heads + 2 * num_kv_heads, head_dim)
    q = x[:, :num_q_heads]
    k = x[:, num_q_heads : num_q_heads + num_kv_heads]
    q = rms_norm(q, q_weight.float(), eps)
    k = rms_norm(k, k_weight.float(), eps)
    if cos_sin_cache is not None:
        half = head_dim // 2
        cs = cos_sin_cache.float()[positions]
        cos, sin = cs[:, None, :half], cs[:, None, half:]
        for h in (q, k):
            even, odd = h[..., 0::2].clone(), h[..., 1::2].clone()
            h[..., 0::2] = even * cos - odd * sin
            h[..., 1::2] = even * sin + odd * cos
    out = x.clone()
    out[:, :num_q_heads] = q
    out[:, num_q_heads : num_q_heads + num_kv_heads] = k
    out = out.view(t, -1).to(qkv.dtype)
    v0 = (num_q_heads + num_kv_heads) * head_dim
    out[:, v0:] = qkv[:, v0:]
    return out


def residual_coefficients(scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s = torch.sigmoid(scale.double())
    return s.float(), torch.sqrt(1.0 - s * s).float()


def ref_residual_norm(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    shared: torch.Tensor | None = None,
    shared_scale: torch.Tensor | None = None,
    round_like_kernel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The `residual_norm` docstring formula in fp32. `round_like_kernel`
    applies the kernel's two bf16 roundings of the shared-expert sum."""
    b = branch.float()
    if shared is not None:
        assert shared_scale is not None
        sh = rms_norm(shared.float(), shared_scale.float(), eps)
        if round_like_kernel:
            sh = sh.bfloat16().float()
            b = (b + sh).bfloat16().float()
        else:
            b = b + sh
    b = rms_norm(b, post_weight.float(), eps)
    new_residual = branch_coef * b + residual_coef * residual.float()
    return new_residual, rms_norm(new_residual, next_weight.float(), eps)


def _randn(gen: torch.Generator, *shape: int, std: float = 1.0) -> torch.Tensor:
    return torch.randn(shape, generator=gen, dtype=torch.float32) * std


def random_checkpoint(
    path: Path, cfg: dict[str, Any], seed: int = 0
) -> dict[str, torch.Tensor]:
    """Write a random BF16 Ergo checkpoint (checkpoint names, dtypes and
    `[in, out]` layouts of `Amazon-FMR/Ergo-bf16`) and return its tensors.

    The router bias gives a random set of `top_k` experts per layer +1 over
    the rest. Sigmoid scores lie in (0, 1), so every token selects that set
    while its routing weights still follow its own scores. Random routers
    alone leave top-k margins down to 1e-5, and bf16 rounding then flips
    single routes against the fp32 reference (and between prefill and
    decode), which moves a token's MoE output by a whole expert; top-k
    selection is covered by `test_moe.py`, which builds unambiguous routes.
    """
    from safetensors.torch import save_file

    gen = torch.Generator().manual_seed(seed)
    h, v = cfg["hidden_size"], cfg["vocab_size"]
    hq, hkv, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    e, inter = cfg["num_experts"], cfg["moe_intermediate_size"]
    shared, dense = (
        cfg["shared_intermediate_size"],
        cfg["first_dense_intermediate_size"],
    )
    bf16 = torch.bfloat16

    def gain(n: int) -> torch.Tensor:
        return 1.0 + _randn(gen, n, std=0.1)

    t: dict[str, torch.Tensor] = {
        "tok_embeddings.weight": _randn(gen, v, h),
        "norm.weight": gain(h),
        "output.weight": _randn(gen, v, h, std=2.0 / math.sqrt(h)).to(bf16),
    }
    for i in range(cfg["num_hidden_layers"]):
        p = f"layers.{i}."
        t |= {
            p + "attention.wqkv.weight": _randn(
                gen, (hq + 2 * hkv) * d, h, std=h**-0.5
            ).to(bf16),
            p + "attention.wo.weight": _randn(gen, h, hq * d, std=(hq * d) ** -0.5).to(
                bf16
            ),
            p + "attention.q_norm.weight": gain(d),
            p + "attention.k_norm.weight": gain(d),
            p + "attention_norm.weight": gain(h),
            p + "post_attention_norm.weight": gain(h),
            p + "ffn_norm.weight": gain(h),
            p + "post_ffn_norm.weight": gain(h),
            p + "post_attention_residual.scale": _randn(gen, h),
            p + "post_ffn_residual.scale": _randn(gen, h),
        }
        f = p + "feed_forward."
        if i < cfg["num_dense_blocks"]:
            t |= {
                f + "up.weight": _randn(gen, dense, h, std=h**-0.5).to(bf16),
                f + "down.weight": _randn(gen, h, dense, std=dense**-0.5).to(bf16),
            }
        else:
            t |= {
                f + "gate_kernel": _randn(gen, h, e, std=h**-0.5).to(bf16),
                f + "router_bias": torch.zeros(e).index_fill_(
                    0,
                    torch.randperm(e, generator=gen)[: cfg["num_experts_per_tok"]],
                    1.0,
                ),
                f + "up_proj": _randn(gen, e, h, inter, std=h**-0.5).to(bf16),
                f + "down_proj": _randn(gen, e, inter, h, std=inter**-0.5).to(bf16),
                f + "expert_output_norm.scale": 1.0 + _randn(gen, e, h, std=0.1),
                f + "shared_up_proj": _randn(gen, h, shared, std=h**-0.5).to(bf16),
                f + "shared_down_proj": _randn(gen, shared, h, std=shared**-0.5).to(
                    bf16
                ),
                f + "shared_expert_output_norm.scale": gain(h),
            }
    write_config(path, cfg)
    save_file(
        {k: x.contiguous() for k, x in t.items()}, str(path / "model.safetensors")
    )
    return t


def _ref_attention(
    x: torch.Tensor,
    w: dict[str, torch.Tensor],
    p: str,
    cfg: dict[str, Any],
    layer: int,
) -> torch.Tensor:
    hq, hkv, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    eps = cfg["rms_norm_eps"]
    n = x.shape[0]
    qkv = x @ w[p + "attention.wqkv.weight"].float().t()
    q, k, v = qkv.split([hq * d, hkv * d, hkv * d], dim=-1)
    q = rms_norm(q.view(n, hq, d), w[p + "attention.q_norm.weight"], eps)
    k = rms_norm(k.view(n, hkv, d), w[p + "attention.k_norm.weight"], eps)
    v = v.view(n, hkv, d)
    pos = torch.arange(n)
    is_local = (layer + 1) % cfg["global_attention_every_n_layers"] != 0
    allowed = pos[None, :] <= pos[:, None]
    if is_local:
        q = interleaved_rope(q, pos, cfg["rope_theta"])
        k = interleaved_rope(k, pos, cfg["rope_theta"])
        # vLLM's window counts the current token.
        allowed &= pos[:, None] - pos[None, :] < cfg["local_attention_window"]
    k = k.repeat_interleave(hq // hkv, dim=1)
    v = v.repeat_interleave(hq // hkv, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q, k) * d**-0.5
    scores = scores.masked_fill(~allowed[None], float("-inf"))
    out = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v).reshape(n, hq * d)
    return out @ w[p + "attention.wo.weight"].float().t()


def _relu2(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x).square()


# e2m1 code -> value; the low nibble holds the even element.
E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def _e8m0_codes(num_experts, rows, cols, exponent, gen, spread):
    """`[E, rows, cols / 32]` e8m0 codes of `2^exponent` times random powers
    of two in `[2^-1, 2]`, or, with `spread`, `2^(g % 5 - 2 + e % 3 - 1)` for
    K group `g` of expert `e`: a fixed pattern up to `2^±3` that differs
    between the K groups of one row and between experts."""
    shape = (num_experts, rows, cols // 32)
    if spread:
        e = torch.arange(num_experts)[:, None, None]
        g = torch.arange(cols // 32)[None, None, :]
        offsets = (g % 5 - 2 + e % 3 - 1).expand(shape)
    else:
        offsets = torch.randint(-1, 2, shape, generator=gen)
    return (offsets + 127 + exponent).to(torch.uint8)


def mxfp4_weights(num_experts, rows, cols, exponent, gen, spread=False):
    """Random `[E, rows, cols / 2]` packed e2m1 codes and `[E, rows, cols / 32]`
    e8m0 block scales around `2^exponent` (`_e8m0_codes`; checkpoint layout
    `[E, out, in]`), and their fp32 values transposed to the reference's
    `[E, in, out]`."""
    codes = torch.randint(0, 16, (num_experts, rows, cols), generator=gen)
    scales = _e8m0_codes(num_experts, rows, cols, exponent, gen, spread)
    values = E2M1[codes] * torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
    packed = (codes[..., 0::2] | codes[..., 1::2] << 4).to(torch.uint8)
    return packed, scales, values.transpose(1, 2)


def mxfp8_weights(num_experts, rows, cols, exponent, gen, spread=False):
    """Random `[E, rows, cols]` e4m3 values and `[E, rows, cols / 32]` e8m0
    block scales around `2^exponent` (`_e8m0_codes`; checkpoint layout
    `[E, out, in]`), and their fp32 values transposed to the reference's
    `[E, in, out]`."""
    codes = (2 * torch.randn(num_experts, rows, cols, generator=gen)).to(
        torch.float8_e4m3fn
    )
    scales = _e8m0_codes(num_experts, rows, cols, exponent, gen, spread)
    values = codes.float() * torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
    return codes, scales, values.transpose(1, 2)


def ref_moe(
    x: torch.Tensor,
    w: dict[str, torch.Tensor],
    f: str,
    cfg: dict[str, Any],
    expert_x: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Routed output (sigmoid + bias top-k, renormalized and scaled weights,
    ReLU² experts each RMS-normalized by its own scale), the shared expert
    before its norm, and the chosen expert ids. `expert_x` replaces `x` as
    the routed experts' input."""
    expert_x = x if expert_x is None else expert_x
    eps = cfg["rms_norm_eps"]
    scores = torch.sigmoid(x @ w[f + "gate_kernel"].float())
    _, ids = (scores + w[f + "router_bias"].float()).topk(
        cfg["num_experts_per_tok"], dim=-1
    )
    weights = scores.gather(-1, ids)
    weights = weights / weights.sum(-1, keepdim=True)
    weights = weights * cfg["moe_routed_scaling_factor"]
    up, down = w[f + "up_proj"].float(), w[f + "down_proj"].float()
    scale = w[f + "expert_output_norm.scale"].float()
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(ids.shape[1]):
            e = int(ids[t, j])
            route = _relu2(expert_x[t] @ up[e]) @ down[e]
            out[t] += weights[t, j] * rms_norm(route, scale[e], eps)
    shared = (
        _relu2(x @ w[f + "shared_up_proj"].float()) @ w[f + "shared_down_proj"].float()
    )
    return out, shared, ids


def ref_logprobs(
    w: dict[str, torch.Tensor], cfg: dict[str, Any], tokens: list[int]
) -> torch.Tensor:
    """fp32 forward of the random checkpoint on CPU: `[T, vocab]` log-softmax."""
    eps = cfg["rms_norm_eps"]
    n_layers = cfg["num_hidden_layers"]
    residual = w["tok_embeddings.weight"].float()[torch.tensor(tokens)]
    x = rms_norm(residual, w["layers.0.attention_norm.weight"], eps)
    for i in range(n_layers):
        p = f"layers.{i}."
        next_w = (
            w[f"layers.{i + 1}.attention_norm.weight"]
            if i + 1 < n_layers
            else w["norm.weight"]
        )
        bc, rc = residual_coefficients(w[p + "post_attention_residual.scale"])
        residual, x = ref_residual_norm(
            _ref_attention(x, w, p, cfg, i),
            residual,
            w[p + "post_attention_norm.weight"],
            bc,
            rc,
            w[p + "ffn_norm.weight"],
            eps,
        )
        f = p + "feed_forward."
        shared = shared_scale = None
        if i < cfg["num_dense_blocks"]:
            out = (
                _relu2(x @ w[f + "up.weight"].float().t())
                @ w[f + "down.weight"].float().t()
            )
        else:
            out, shared, _ = ref_moe(x, w, f, cfg)
            shared_scale = w[f + "shared_expert_output_norm.scale"]
        bc, rc = residual_coefficients(w[p + "post_ffn_residual.scale"])
        residual, x = ref_residual_norm(
            out,
            residual,
            w[p + "post_ffn_norm.weight"],
            bc,
            rc,
            next_w,
            eps,
            shared=shared,
            shared_scale=shared_scale,
            round_like_kernel=False,
        )
    logits = x @ w["output.weight"].float().t()
    return logits.log_softmax(-1)
