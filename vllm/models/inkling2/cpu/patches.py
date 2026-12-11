# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route the NVIDIA Inkling2 modules to the CPU ops.

The CPU port reuses `nvidia/` for the model structure, cache specs, weight
loading and the loop schedule, and replaces each Triton / CUDA call it makes
with a PyTorch reference from `cpu.ops`. `apply()` is idempotent and only
runs on the CPU platform (from `cpu.model` / `cpu.loop`).
"""

from typing import cast

import torch

import vllm.models.inkling.nvidia.sconv_swa_attn as sconv_swa_attn
import vllm.models.inkling2.nvidia.attention as nv_attention
import vllm.models.inkling2.nvidia.loop as nv_loop
import vllm.models.inkling2.nvidia.model as nv_model
import vllm.models.inkling2.nvidia.moe as nv_moe
import vllm.models.inkling2.nvidia.sconv as nv_sconv
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger

from . import ops
from .backends import (
    Inkling2CPUAttentionBackend,
    Inkling2CPUAttentionMetadata,
    InklingSconvCPUBackend,
)
from .experts import Inkling2CPUExperts

logger = init_logger(__name__)


def _moe_forward(
    self,
    x: torch.Tensor,
    reduce: bool = True,
    push=None,
    lora=None,
    pass_idx: int = 0,
) -> torch.Tensor:
    """`Inkling2MoE.forward`: torch router, BF16 experts, fp32 combine."""
    if not reduce or push is not None or lora is not None:
        raise NotImplementedError("Inkling2 CPU MoE: TP=1 without LoRA only")
    x = x.contiguous()
    gate, experts = self.gate, self.experts
    ids, weights = ops.select_experts(
        x, gate.weight, gate.bias, gate.topk, gate.route_scale
    )
    capture_fn = self.routing_captures[pass_idx].capture_fn
    if capture_fn is not None:
        capture_fn(ids.to(torch.int32))
    return ops.moe_bf16(
        x,
        experts.w13_weight,
        experts.w2_weight,
        ids,
        weights,
        experts.gate_cap,
        experts.up_cap,
    )


def _attention(
    self,
    positions: torch.Tensor,
    q: torch.Tensor,
    r: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_dynamic: torch.Tensor | None,
    v_dynamic: torch.Tensor | None,
    tau: torch.Tensor | None,
    output: torch.Tensor,
    pass_idx: int = 0,
) -> None:
    """`Inkling2Attention._attention`: K/V short convs (L2-clip K,
    RMS-normalize V) into the paged KV cache, L2-clipped q/r with the
    relative logits, relative-bias attention, then `out * sigmoid(gate) *
    sigmoid(lse - sink)`."""
    num_tokens = q.shape[0]
    hq, d, d_rel = self.num_heads, self.head_dim, self.d_rel
    attn_metadata = get_forward_context().attn_metadata
    layer_name, kv_cache = self._pass_cache(pass_idx)
    conv_state = self.conv_states[pass_idx]
    md = None
    if isinstance(attn_metadata, dict) and kv_cache.numel() > 0:
        md = cast(Inkling2CPUAttentionMetadata | None, attn_metadata.get(layer_name))
    if md is None:
        # Profile / dummy run without caches: zero output, as on GPU.
        output.zero_()
        return
    conv_md = nv_sconv.conv_metadata(conv_state)
    assert conv_md is not None
    key_cache, value_cache = self._split_kv_cache(kv_cache)  # (B, N, H, D)
    hkv = self.num_kv_heads

    conv_args = (
        positions,
        conv_md.block_table,
        conv_md.seq_idx,
        conv_md.slot_mapping,
        conv_md.query_start,
    )
    ys = []
    for stream, x, sconv, dyn in (
        (nv_sconv.K_STREAM, k, self.k_sconv, k_dynamic),
        (nv_sconv.V_STREAM, v, self.v_sconv, v_dynamic),
    ):
        offset, width = conv_state.stream_ranges[stream]
        if dyn is not None:
            taps = sconv.conv_weight.shape[0]
            y = ops.conv_taps(
                x,
                conv_state.kv_cache,
                *conv_args,
                offset,
                width,
                dyn_static=sconv.conv_weight,
                dyn_delta=dyn.view(num_tokens, hkv, taps),
                head_dim=d,
            )
        else:
            y = ops.conv_taps(
                x,
                conv_state.kv_cache,
                *conv_args,
                offset,
                width,
                static_weight=sconv.conv_weight,
            )
        ys.append(y.to(q.dtype).float().view(num_tokens, hkv, d))
    ky, vy = ys
    norm = ky.square().sum(-1, keepdim=True).sqrt()
    ky = ky * torch.clamp(self.qk_clip / (norm + 1e-6), max=1.0)
    vy = vy * torch.rsqrt(vy.square().mean(-1, keepdim=True) + self.eps)

    slots = md.slot_mapping[:num_tokens]
    valid = slots >= 0
    if bool(valid.any()):
        idx = valid.nonzero().squeeze(1)
        s = slots[idx]
        bs = key_cache.shape[1]
        key_cache[s // bs, s % bs] = ky[idx].to(key_cache.dtype)
        value_cache[s // bs, s % bs] = vy[idx].to(value_cache.dtype)

    qc = ops.l2_clip(q.view(num_tokens, hq, d), self.q_scale, self.qk_clip, tau=tau)
    rc = ops.l2_clip(
        r.view(num_tokens, hq, d_rel), self.r_scale, self.rel_clip, tau=tau
    )
    rel = torch.einsum("thr,re->the", rc.float(), self.rel_logits_proj.float())
    rel = rel.to(q.dtype).float()

    out = torch.zeros((num_tokens, hq, d), dtype=torch.float32)
    lse = torch.full((num_tokens, hq), float("-inf"), dtype=torch.float32)
    window = self.sliding_window if self.is_local else 0
    qsl = md.query_start_loc
    for i in range(md.num_reqs):
        q0, q1 = qsl[i], qsl[i + 1]
        if q1 <= q0:
            continue
        req_out, req_lse = ops.rel_attention(
            qc[q0:q1],
            rel[q0:q1],
            key_cache,
            value_cache,
            md.block_table[i],
            md.seq_lens[i],
            self.scaling,
            window,
        )
        out[q0:q1] = req_out
        lse[q0:q1] = req_lse
    result = out * torch.sigmoid(gate.float().view(num_tokens, hq, d))
    result = result * torch.sigmoid(lse - sinks.float()).unsqueeze(-1)
    output.copy_(result.view(num_tokens, hq * d).to(output.dtype))


def _blend(self, streams, dest, message, norm_weight, norm_eps):
    """`Inkling2LoopDecoderLayer.blend`: the loop message controllers."""
    pair = ops.pair_rms_norm(dest, message)
    down = self.controller_down[streams]
    up = self.controller_gain_forget[streams]
    hidden = torch.bmm(pair, down.transpose(1, 2))  # bf16
    gain_forget = torch.bmm(hidden.float(), up.float().transpose(1, 2))
    return ops.blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps)


_nv_attention_init = nv_attention.Inkling2Attention.__init__


def _attention_init(self, *args, **kwargs) -> None:
    _nv_attention_init(self, *args, **kwargs)
    # The CPU unquantized linear method repacks weights for oneDNN and drops
    # `layer.weight`; Inkling2Attention slices `qkvr.weight` and reads
    # `wo_ud.weight` directly, so keep both unpacked.
    for layer in (self.qkvr, self.wo_ud):
        layer.quant_method.process_weights_after_loading = lambda layer: None


def _attention_backend(self) -> type[Inkling2CPUAttentionBackend]:
    return Inkling2CPUAttentionBackend


def _sconv_backend(self) -> type[InklingSconvCPUBackend]:
    return InklingSconvCPUBackend


_applied = False


def apply() -> None:
    global _applied
    if _applied:
        return
    # (owner, attribute, CPU replacement); set through setattr since these
    # deliberately replace typed module functions and methods.
    replacements: list[tuple[object, str, object]] = [
        (nv_attention, "linear", ops.linear),
        (nv_loop, "linear_k_groups", ops.linear_k_groups),
        (nv_sconv, "linear_k_groups", ops.linear_k_groups),
        (nv_model, "rms_norm", ops.rms_norm),
        (nv_model, "attn_res", ops.attn_res),
        (nv_model, "compute_log_scaling_tau", ops.compute_log_scaling_tau),
        (nv_loop, "attn_res", ops.attn_res),
        (nv_loop.Inkling2LoopDecoderLayer, "blend", _blend),
        (nv_sconv, "short_conv", ops.short_conv),
        (nv_sconv, "fused_conv_mix", ops.conv_mix),
        (nv_moe, "Inkling2Experts", Inkling2CPUExperts),
        (nv_moe.Inkling2MoE, "forward", _moe_forward),
        (nv_attention.Inkling2Attention, "__init__", _attention_init),
        (nv_attention.Inkling2Attention, "_attention", _attention),
        (nv_attention.Inkling2Attention, "get_attn_backend", _attention_backend),
        (
            nv_attention.Inkling2AttentionPassCache,
            "get_attn_backend",
            _attention_backend,
        ),
        (sconv_swa_attn.InklingConvState, "get_attn_backend", _sconv_backend),
    ]
    for owner, name, value in replacements:
        setattr(owner, name, value)
    _applied = True
    logger.info_once("Inkling2: using the CPU (PyTorch) implementation")
