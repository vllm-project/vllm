# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serve the NVIDIA ModelOpt checkpoint nvidia/Kimi-K3.1-Pro-NVFP4 through the MXFP4 (compressed-tensors) model.

The checkpoint (`modelopt_mixed`, variant final-R3-nvfp4_experts-mxfp8_shared-mxfp8_kda-bf16_rest) holds:
  routed experts  NVFP4: E2M1 codes [N, K/2] U8 + E4M3 scale per 16 [N, K/16] + FP32 weight_scale_2 + input_scale
  KDA q/k/v/g/b/f_a/o projections, shared experts gate/up/down  MXFP8: E4M3 [N, K] + E8M0 scale per 32 [N, K/32] U8
  everything else BF16/FP32, as in moonshotai/Kimi-K3.1-Pro.
`view_weights` rewrites the weight stream, exactly, into the moonshotai checkpoint's form:
  * NVFP4 experts -> MXFP4 `weight_packed` (same codes) + E8M0 `weight_scale`: each pair of 16-element E4M3 scales must
    be equal and E4M3(sf) x weight_scale_2 a power of two (it is: 2^-13 x 2^j); the E8M0 byte is log2 + 127. Any pair
    that differs or is not a power of two raises (no silent rounding). `input_scale` (1.0, static NVFP4 activations) is
    dropped: the experts run W4A8 with MXFP8 activations as today, which is above the checkpoint's own A4.
  * MXFP8 weights -> BF16 `weight` = E4M3 x 2^(s - 127), exact (3 mantissa bits fit BF16's 7; the exponent range is
    checked). These are the checkpoint's own MXFP8 values; they differ from moonshotai's BF16 weights.
Bytes and kernels of the served path are unchanged; the model is built with the moonshotai compressed-tensors MXFP4
config. Enable with a config shim directory (`make_view_dir`): the NVIDIA shards (symlinked) plus a config.json whose
quantization_config is the moonshotai one and which carries `k31_nvfp4_view`. Width-agnostic (full tensors are
converted before the per-rank shard is taken), so TP32 and TP48 load the same way."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator

import torch

MARKER = "k31_nvfp4_view"
_NVFP4_PARTS = ("weight", "weight_scale", "weight_scale_2", "input_scale")
_MXFP8_PARTS = ("weight", "weight_scale")


def nvfp4_scales_to_e8m0(scale: torch.Tensor, scale_2: torch.Tensor) -> torch.Tensor:
    """[N, K/16] E4M3 x FP32 scalar -> [N, K/32] E8M0 (uint8). Raises unless pairs are equal powers of two."""
    if scale.dtype != torch.float8_e4m3fn or scale.shape[-1] % 2:
        raise ValueError(f"NVFP4 view: weight_scale {scale.dtype} {tuple(scale.shape)}")
    v = scale.float() * scale_2.float().reshape(())
    a, b = v[..., 0::2], v[..., 1::2]
    if not torch.equal(a, b):
        raise ValueError("NVFP4 view: a 32-element block has two different 16-element scales")
    m, e = torch.frexp(a)  # a = m * 2^e, m in [0.5, 1)
    zero = a == 0
    if not bool(((m == 0.5) | zero).all()):
        raise ValueError("NVFP4 view: a block scale is not a power of two")
    e8 = (e.to(torch.int32) - 1) + 127
    if bool(((e8 < 0) | (e8 > 254))[~zero].any()):
        raise ValueError("NVFP4 view: block scale outside the E8M0 range")
    return torch.where(zero, torch.zeros_like(e8), e8).to(torch.uint8)


def mxfp8_to_bf16(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """E4M3 [N, K] x E8M0 [N, K/32] -> BF16 [N, K], exact (raises if any value does not round-trip)."""
    if weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.uint8:
        raise ValueError(f"NVFP4 view: MXFP8 {weight.dtype} / {scale.dtype}")
    n, k = weight.shape
    if scale.shape != (n, k // 32):
        raise ValueError(f"NVFP4 view: MXFP8 scale {tuple(scale.shape)} for {tuple(weight.shape)}")
    f = weight.float().view(n, k // 32, 32) * torch.exp2(scale.float() - 127.0).unsqueeze(-1)
    f = f.view(n, k)
    out = f.to(torch.bfloat16)
    if not torch.equal(out.float(), f):
        raise ValueError("NVFP4 view: an MXFP8 value is not exact in BF16")
    return out


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def view_weights(weights: Iterable, device: torch.device | None = None) -> Iterator:
    """The NVIDIA NVFP4/MXFP8 weight stream as the moonshotai MXFP4/BF16 stream (names and values, see module doc).
    Groups siblings by module prefix (all parts of a module live in one shard). Raises on an incomplete group."""
    dev = device or _device()
    pend: dict[str, dict[str, torch.Tensor]] = {}
    extra = {}  # optional third tuple element per module (kept from the `weight` entry)
    for item in weights:
        name, t = item[0], item[1]
        prefix, _, part = name.rpartition(".")
        is_expert = ".experts." in name and ".shared_experts." not in name
        if part in _NVFP4_PARTS and (is_expert or t.dtype == torch.float8_e4m3fn or part == "weight_scale"):
            g = pend.setdefault(prefix, {})
            g[part] = t
            if part == "weight" and len(item) > 2:
                extra[prefix] = item[2:]
            out = _complete(prefix, g, is_expert, dev)
            if out is not None:
                del pend[prefix]
                tail = extra.pop(prefix, ())
                for nm, tt in out:
                    yield (nm, tt, *tail)
            continue
        yield item
    if pend:
        raise ValueError("NVFP4 view: incomplete modules at end of stream: %s" % sorted(pend)[:4])


def _complete(prefix, g, is_expert, dev):
    if is_expert:
        if not all(p in g for p in _NVFP4_PARTS):
            return None
        codes = g["weight"]
        if codes.dtype != torch.uint8:
            raise ValueError(f"NVFP4 view: {prefix}.weight {codes.dtype}")
        e8 = nvfp4_scales_to_e8m0(g["weight_scale"].to(dev), g["weight_scale_2"].to(dev))
        return [(prefix + ".weight_packed", codes), (prefix + ".weight_scale", e8)]
    if "weight" not in g:
        return None
    w = g["weight"]
    if w.dtype != torch.float8_e4m3fn:  # a BF16 module that happens to carry a scale-named sibling: none in this ckpt
        raise ValueError(f"NVFP4 view: {prefix} has weight_scale but weight {w.dtype}")
    if "weight_scale" not in g:
        return None
    return [(prefix + ".weight", mxfp8_to_bf16(w.to(dev), g["weight_scale"].to(dev)))]


def enabled(config) -> bool:
    for c in (config, getattr(config, "text_config", None)):
        if c is not None and getattr(c, MARKER, None):
            return True
    return False


def make_view_dir(nvidia: str, moonshot: str, out: str) -> None:
    """Config shim directory: symlinks to every NVIDIA file except config.json / hf_quant_config.json, and a config.json
    = NVIDIA's with the moonshotai quantization_config (in text_config, where moonshotai has it) and the view marker."""
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(nvidia):
        if f in ("config.json", "hf_quant_config.json"):
            continue
        dst = os.path.join(out, f)
        if not os.path.lexists(dst):
            os.symlink(os.path.join(nvidia, f), dst)
    cfg = json.load(open(os.path.join(nvidia, "config.json")))
    ms = json.load(open(os.path.join(moonshot, "config.json")))
    cfg.pop("quantization_config", None)
    cfg["text_config"].pop("quantization_config", None)
    cfg["text_config"]["quantization_config"] = ms["text_config"]["quantization_config"]
    src = "nvidia/Kimi-K3.1-Pro-NVFP4@" + os.path.basename(nvidia.rstrip("/")).rsplit("-", 1)[-1]
    cfg[MARKER] = src
    cfg["text_config"][MARKER] = src
    tmp = os.path.join(out, "config.json.tmp")
    json.dump(cfg, open(tmp, "w"), indent=2)
    os.replace(tmp, os.path.join(out, "config.json"))
