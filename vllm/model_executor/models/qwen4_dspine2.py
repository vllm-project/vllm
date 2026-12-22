# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared eager BF16 implementation of the Qwen4-DSpine2 draft model."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.v1.worker.gpu.spec_decode.dspine.qwen4_config import (
    DSpine2SpeculatorConfig,
    parse_dspine2_config,
)


def _rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, *, one_plus: bool = False
) -> torch.Tensor:
    xf = x.float()
    w = (1.0 + weight.float()) if one_plus else weight.float()
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * w).to(x.dtype)


def _rmsnorm_f32(
    x: torch.Tensor, weight: torch.Tensor, eps: float, *, one_plus: bool = False
) -> torch.Tensor:
    xf = x.float()
    w = (1.0 + weight.float()) if one_plus else weight.float()
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return xf * inv * w


def _swiglu(gu: torch.Tensor, d_ff: int) -> torch.Tensor:
    gate, up = gu.float().split(d_ff, dim=-1)
    return (F.silu(gate) * up).to(gu.dtype)


def _apply_rope(
    x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor
) -> torch.Tensor:
    """Apply the checkpoint's 64-dim NeoX-style rotation to the first 64 dims."""
    xf = x.float()
    out = xf.clone()
    rope_dim = int(inv_freq.numel() * 2)
    if rope_dim == 0:
        return out
    angles = positions.float().unsqueeze(-1) * inv_freq.float()
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    while cos.ndim < xf.ndim:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    x1 = xf[..., : rope_dim // 2]
    x2 = xf[..., rope_dim // 2 : rope_dim]
    out[..., : rope_dim // 2] = x1 * cos - x2 * sin
    out[..., rope_dim // 2 : rope_dim] = x2 * cos + x1 * sin
    return out.to(x.dtype)


def _dflash_conv_prep(
    hn: torch.Tensor,
    proj_out: torch.Tensor,
    base: torch.Tensor,
) -> torch.Tensor:
    """Apply the 2-tap sublayer convolution."""
    c, bsz, hidden = hn.shape
    # c_ptr layout: [prep0(128), prep1(128), finish0(128), finish1(128)].
    prep0 = proj_out[..., :128].float().repeat_interleave(16, dim=-1)
    prep1 = proj_out[..., 128:256].float().repeat_interleave(16, dim=-1)
    base_flat = base.reshape(-1, hidden)
    out = (base_flat[0].float() + prep0) * hn.float()
    if bsz > 1:
        out[:, 1:] += (base_flat[1].float() + prep1[:, 1:]) * hn[:, :-1].float()
    return out.to(torch.bfloat16)


def _dflash_conv_finish(
    sub: torch.Tensor,
    proj_out: torch.Tensor,
    base: torch.Tensor,
    res: torch.Tensor,
    *,
    extra: torch.Tensor | None = None,
) -> torch.Tensor:
    """Finish the 2-tap sublayer convolution and add the residual."""
    c, bsz, hidden = sub.shape
    base_flat = base.reshape(-1, hidden)
    finish0 = proj_out[..., 256:384].float().repeat_interleave(16, dim=-1)
    finish1 = proj_out[..., 384:512].float().repeat_interleave(16, dim=-1)
    acc = (base_flat[2].float() + finish0) * sub.float()
    if bsz > 1:
        acc[:, 1:] += (base_flat[3].float() + finish1[:, 1:]) * sub[:, :-1].float()
    out = (res.float() + acc.to(torch.bfloat16).float()).to(torch.bfloat16)
    if extra is not None:
        out = (out.float() + extra.unsqueeze(1)).to(torch.bfloat16)
    return out


def _expected_weight_keys(cfg: dict[str, Any]) -> set[str]:
    keys: set[str] = {
        "aux_fusion.down.weight",
        "aux_fusion.up.weight",
        "context_norm.weight",
        "context_proj.weight",
        "layer_fusion_weights",
        "mtp_slot0.eh_proj.weight",
        "mtp_slot0.enorm.weight",
        "mtp_slot0.gate",
        "mtp_slot0.hnorm.weight",
        "norm.weight",
        "slot_init.down.weight",
        "slot_init.enorm.weight",
        "slot_init.hnorm.weight",
        "slot_init.slot_embed",
        "slot_init.up",
        "bridge.adj_v.weight",
        "bridge.centroids_raw",
        "bridge.centroids_unit",
        "bridge.cluster_is_novel",
        "bridge.cluster_token_ids",
        "bridge.cluster_valid_mask",
        "bridge.core_ids",
        "bridge.gate_biases",
        "bridge.gate_e.weight",
        "bridge.gate_q.weight",
        "bridge.innov_down.weight",
        "bridge.innov_norm.weight",
        "bridge.innov_up.weight",
        "bridge.pfx_k.weight",
        "bridge.pfx_q.weight",
        "bridge.pfx_v.weight",
        "bridge.raw_inv_temp",
        "bridge.read_res_scales",
        "bridge.rec_gate_biases",
        "bridge.spine_norm.weight",
        "bridge.steer_scales",
        "bridge.write_scales",
    }
    for i in range(5):
        keys.add(f"aux_fusion.norms.{i}.weight")
    for i in range(4):
        for prefix in (
            "bridge.cluster_routers",
            "bridge.ctx_mods",
            "bridge.emb_norms",
            "bridge.read_down",
            "bridge.read_gate",
            "bridge.read_norms",
            "bridge.read_up",
            "bridge.state_norms",
            "bridge.steer_e_projs",
            "bridge.steer_out_projs",
            "bridge.write_projs",
        ):
            keys.add(f"{prefix}.{i}.weight")
    for i in range(5):
        p = f"layers.{i}"
        keys.update(
            {
                f"{p}.attn_conv.base_kernel",
                f"{p}.attn_conv.kernel_projection.weight",
                f"{p}.ctx_inject_gate",
                f"{p}.ctx_inject_proj.weight",
                f"{p}.input_layernorm.weight",
                f"{p}.mlp.down_proj.weight",
                f"{p}.mlp.gate_proj.weight",
                f"{p}.mlp.up_proj.weight",
                f"{p}.mlp_conv.base_kernel",
                f"{p}.mlp_conv.kernel_projection.weight",
                f"{p}.post_attention_layernorm.weight",
                f"{p}.qsa_reader.k_norm.weight",
                f"{p}.qsa_reader.k_proj.weight",
                f"{p}.qsa_reader.o_adapt_down.weight",
                f"{p}.qsa_reader.o_adapt_up.weight",
                f"{p}.qsa_reader.o_proj.weight",
                f"{p}.qsa_reader.q_norm.weight",
                f"{p}.qsa_reader.q_proj.weight",
                f"{p}.qsa_reader.q_scale",
                f"{p}.qsa_reader.sink_logits",
                f"{p}.qsa_reader.v_proj.weight",
            }
        )
    for i, mode in enumerate(cfg["gdn_modes"]):
        if mode == "none":
            continue
        p = f"layers.{i}"
        keys.update(
            {
                f"{p}.clsm_gate.base_scale",
                f"{p}.clsm_gate.gate_up.weight",
                f"{p}.clsm_gate.h_down.weight",
                f"{p}.clsm_gate.s_down.bias",
                f"{p}.clsm_gate.s_down.weight",
                f"{p}.gdn_reader.conv_q_weight",
                f"{p}.gdn_reader.norm.weight",
                f"{p}.gdn_reader.out_proj.weight",
                f"{p}.gdn_reader.q_proj.weight",
            }
        )
        if mode == "readonly":
            keys.add(f"{p}.gdn_reader.in_proj_z.weight")
        else:
            keys.update(
                {
                    f"{p}.gdn_reader.A_log",
                    f"{p}.gdn_reader.conv_kv_weight",
                    f"{p}.gdn_reader.dt_bias",
                    f"{p}.gdn_reader.in_proj_a.weight",
                    f"{p}.gdn_reader.in_proj_b.weight",
                    f"{p}.gdn_reader.in_proj_z.weight",
                    f"{p}.gdn_reader.kv_proj.weight",
                }
            )
    keys.update(
        {
            "tail_corrector.down_proj.weight",
            "tail_corrector.embed_norm.weight",
            "tail_corrector.gate_proj.weight",
            "tail_corrector.h_norm.weight",
            "tail_corrector.lm_norm.weight",
            "tail_corrector.pfx_k.weight",
            "tail_corrector.pfx_norm.weight",
            "tail_corrector.pfx_o.weight",
            "tail_corrector.pfx_q.weight",
            "tail_corrector.pfx_v.weight",
            "tail_corrector.up_proj.weight",
        }
    )
    return keys


class Qwen4DSpine2DraftModel(nn.Module):
    """Draft-only model for `tencent/Qwen4-35B-A3B-DSpine2-b8`."""

    speculator_config_class = DSpine2SpeculatorConfig

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.prefix = prefix
        assert vllm_config.speculative_config is not None
        self.draft_model_config = vllm_config.speculative_config.draft_model_config
        assert self.draft_model_config is not None
        self.hf_config = self.draft_model_config.hf_config
        self.cfg = parse_dspine2_config(self.hf_config)
        self.block_size = int(self.cfg["block_size"])
        self.num_proposals = int(self.cfg["num_proposals"])
        self.hidden_size = int(self.cfg["hidden_size"])
        self.vocab_size = int(self.cfg["vocab_size"])
        self.eps = float(getattr(self.hf_config, "rms_norm_eps", 1e-6))
        self.rope_theta = float(getattr(self.hf_config, "rope_theta", 10_000_000.0))
        self._raw_state: dict[str, torch.Tensor] = {}
        self._packed = False
        self._expected_keys = _expected_weight_keys(self.cfg)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        seen: set[str] = set()
        raw: dict[str, torch.Tensor] = {}
        for name, tensor in weights:
            clean = name[len("model.") :] if name.startswith("model.") else name
            if clean in seen:
                raise ValueError(f"Duplicate DSpine2 checkpoint weight: {clean}")
            seen.add(clean)
            raw[clean] = tensor.detach()
            loaded.add(name)
        unknown = sorted(seen - self._expected_keys)
        missing = sorted(self._expected_keys - seen)
        if unknown or missing:
            raise ValueError(
                "DSpine2 checkpoint key mismatch: "
                f"missing={missing}, unexpected={unknown}"
            )
        self._raw_state = raw
        return loaded

    def _validate_codebook(self, raw: dict[str, torch.Tensor]) -> None:
        core_ids = raw["bridge.core_ids"]
        cluster_ids = raw["bridge.cluster_token_ids"]
        cluster_valid = raw["bridge.cluster_valid_mask"]
        cluster_novel = raw["bridge.cluster_is_novel"]
        if core_ids.dtype != torch.int64 or core_ids.shape != (8192,):
            raise ValueError("DSpine2 bridge.core_ids must be int64[8192].")
        if (core_ids < 0).any() or (core_ids >= self.vocab_size).any():
            raise ValueError("DSpine2 core token ID outside target vocabulary.")
        if (cluster_ids >= self.vocab_size).any():
            raise ValueError("DSpine2 cluster token ID outside target vocabulary.")
        if torch.unique(core_ids).numel() != 8192:
            raise ValueError("DSpine2 bridge.core_ids must contain 8192 unique IDs.")
        if cluster_ids.shape != (1024, 256) or cluster_ids.dtype != torch.int32:
            raise ValueError(
                "DSpine2 bridge.cluster_token_ids must be int32[1024, 256]."
            )
        valid = cluster_ids >= 0
        if cluster_valid.shape != cluster_ids.shape or not torch.equal(
            cluster_valid.bool(), valid
        ):
            raise ValueError(
                "DSpine2 bridge.cluster_valid_mask must equal cluster_token_ids >= 0."
            )
        in_core = torch.isin(cluster_ids.clamp_min(0), core_ids)
        expected_novel = valid & ~in_core
        if cluster_novel.shape != cluster_ids.shape or not torch.equal(
            cluster_novel.bool(), expected_novel
        ):
            raise ValueError(
                "DSpine2 bridge.cluster_is_novel must equal valid & ~in_core."
            )
        if tuple(raw["bridge.centroids_raw"].shape) != (1024, self.hidden_size):
            raise ValueError("DSpine2 bridge.centroids_raw has an invalid shape.")
        if tuple(raw["bridge.centroids_unit"].shape) != (1024, self.hidden_size):
            raise ValueError("DSpine2 bridge.centroids_unit has an invalid shape.")
        if not torch.isfinite(raw["bridge.centroids_raw"]).all():
            raise ValueError("DSpine2 bridge.centroids_raw contains non-finite values.")
        if not torch.isfinite(raw["bridge.centroids_unit"]).all():
            raise ValueError(
                "DSpine2 bridge.centroids_unit contains non-finite values."
            )

    @torch.no_grad()
    def bind_target_vocab_and_pack(
        self,
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        device: torch.device,
        tp_rank: int = 0,
        tp_size: int = 1,
    ) -> None:
        if self._packed:
            return
        if tp_size <= 0 or not 0 <= tp_rank < tp_size:
            raise ValueError(f"Invalid TP geometry: rank={tp_rank}, size={tp_size}.")
        if 16 % tp_size or 32 % tp_size:
            raise ValueError(
                "DSpine2 requires TP size to divide 16 QSA/GDN K heads and "
                f"32 GDN V heads, got {tp_size}."
            )
        if embed_weight.shape != (self.vocab_size, self.hidden_size):
            raise ValueError(
                "Target embedding weight must be "
                f"[{self.vocab_size}, {self.hidden_size}], got "
                f"{tuple(embed_weight.shape)}."
            )
        if lm_head_weight.shape != (self.vocab_size, self.hidden_size):
            raise ValueError(
                "Target lm_head weight must be "
                f"[{self.vocab_size}, {self.hidden_size}], got "
                f"{tuple(lm_head_weight.shape)}."
            )
        if not self._raw_state:
            raise RuntimeError("DSpine2 draft weights were not loaded.")
        raw = {k: v.to(device) for k, v in self._raw_state.items()}
        self._validate_codebook(raw)

        self.device = device
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.local_q_heads = 16 // tp_size
        if tp_size <= 2:
            self.local_kv_heads = 2 // tp_size
            self.kv_head_start = tp_rank * self.local_kv_heads
        else:
            self.local_kv_heads = 1
            self.kv_head_start = tp_rank // (tp_size // 2)
        self.group_size = self.local_q_heads // self.local_kv_heads
        self.local_v_heads = 32 // tp_size
        self.local_k_heads = 16 // tp_size
        q_h0 = tp_rank * self.local_q_heads
        q_h1 = q_h0 + self.local_q_heads
        kv_h0 = self.kv_head_start
        kv_h1 = kv_h0 + self.local_kv_heads
        hv0 = tp_rank * self.local_v_heads
        hv1 = hv0 + self.local_v_heads
        hk0 = tp_rank * self.local_k_heads
        hk1 = hk0 + self.local_k_heads

        self.embed_w = embed_weight.to(device=device, dtype=torch.bfloat16).contiguous()
        self.lm_head_w = lm_head_weight.to(
            device=device, dtype=torch.bfloat16
        ).contiguous()

        self.core_ids = raw["bridge.core_ids"].long().contiguous()
        self.emb_core = self.embed_w.index_select(0, self.core_ids).contiguous()
        self.lm_head_core = self.lm_head_w.index_select(0, self.core_ids).contiguous()
        self.cluster_token_ids = (
            raw["bridge.cluster_token_ids"].to(torch.int32).contiguous()
        )
        self.cluster_is_novel = (
            raw["bridge.cluster_is_novel"].to(torch.bool).contiguous()
        )

        self.aux_norm_w5 = (
            torch.stack([raw[f"aux_fusion.norms.{i}.weight"] for i in range(5)], dim=0)
            .to(torch.bfloat16)
            .contiguous()
        )
        self.aux_down_w = raw["aux_fusion.down.weight"].to(torch.bfloat16).contiguous()
        self.aux_up_w = raw["aux_fusion.up.weight"].to(torch.bfloat16).contiguous()
        self.mtp_ew = raw["mtp_slot0.enorm.weight"].to(torch.bfloat16).contiguous()
        self.mtp_hw = raw["mtp_slot0.hnorm.weight"].to(torch.bfloat16).contiguous()
        self.mtp_eh_w = (
            (
                raw["mtp_slot0.eh_proj.weight"].float()
                * raw["mtp_slot0.gate"].float()[:, None]
            )
            .to(torch.bfloat16)
            .contiguous()
        )
        self.si_ew = raw["slot_init.enorm.weight"].to(torch.bfloat16).contiguous()
        self.si_hw = raw["slot_init.hnorm.weight"].to(torch.bfloat16).contiguous()
        self.si_down_w = raw["slot_init.down.weight"].to(torch.bfloat16).contiguous()
        self.si_up = raw["slot_init.up"].to(torch.bfloat16).contiguous()
        self.si_embed = raw["slot_init.slot_embed"].to(torch.bfloat16).contiguous()
        self.ctx_proj_w = raw["context_proj.weight"].to(torch.bfloat16).contiguous()
        self.ctx_norm_w = raw["context_norm.weight"].to(torch.bfloat16).contiguous()
        probs_5x6 = F.softmax(raw["layer_fusion_weights"].float(), dim=-1)
        self.probs_5x6_t = probs_5x6.t().to(torch.bfloat16).contiguous()
        w_ctx_list = []
        for li in range(5):
            w_ci = (
                raw[f"layers.{li}.ctx_inject_proj.weight"].float()
                * raw[f"layers.{li}.ctx_inject_gate"].float()[:, None]
            )
            w_ctx_list.append(w_ci.to(torch.bfloat16).t().contiguous())
        self.w_ctx_inject_5_t = torch.stack(w_ctx_list, dim=0).contiguous()
        self.rope_inv_freq = (
            1.0
            / (
                self.rope_theta
                ** (torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64.0)
            )
        ).contiguous()

        self.layers: list[dict[str, Any]] = []
        for li in range(5):
            p = f"layers.{li}"
            wq_full = raw[f"{p}.qsa_reader.q_proj.weight"]
            wk_full = raw[f"{p}.qsa_reader.k_proj.weight"]
            wv_full = raw[f"{p}.qsa_reader.v_proj.weight"]
            wq = wq_full[q_h0 * 512 : q_h1 * 512].contiguous()
            wk = wk_full[kv_h0 * 256 : kv_h1 * 256].contiguous()
            wv = wv_full[kv_h0 * 256 : kv_h1 * 256].contiguous()
            w_qkv = torch.cat((wq, wk, wv), dim=0).contiguous()
            w_kv = torch.cat((wk, wv), dim=0).contiguous()
            o_proj = raw[f"{p}.qsa_reader.o_proj.weight"][
                :, q_h0 * 256 : q_h1 * 256
            ].contiguous()
            q_norm_1p = (
                1.0 + raw[f"{p}.qsa_reader.q_norm.weight"].float()
            ).contiguous()
            k_norm_1p = (
                1.0 + raw[f"{p}.qsa_reader.k_norm.weight"].float()
            ).contiguous()
            q_scale_1p = (
                (1.0 + raw[f"{p}.qsa_reader.q_scale"].float())
                .view(16, 256)[q_h0:q_h1]
                .contiguous()
            )
            sink = raw[f"{p}.qsa_reader.sink_logits"].float()[q_h0:q_h1].contiguous()
            w_gu = torch.cat(
                (
                    raw[f"{p}.mlp.gate_proj.weight"],
                    raw[f"{p}.mlp.up_proj.weight"],
                ),
                dim=0,
            ).contiguous()

            gdn: dict[str, Any] | None = None
            mode = self.cfg["gdn_modes"][li]
            target_lid = self.cfg["gdn_layer_map"][li]
            if mode != "none" and target_lid is not None:
                gp = f"{p}.gdn_reader"
                cp = f"{p}.clsm_gate"
                gq = raw[f"{gp}.q_proj.weight"][hk0 * 128 : hk1 * 128].contiguous()
                gz = raw[f"{gp}.in_proj_z.weight"][hv0 * 128 : hv1 * 128].contiguous()
                gout = raw[f"{gp}.out_proj.weight"][
                    :, hv0 * 128 : hv1 * 128
                ].contiguous()
                conv_q = (
                    raw[f"{gp}.conv_q_weight"][hk0 * 128 : hk1 * 128]
                    .to(torch.bfloat16)
                    .contiguous()
                )
                if mode == "readonly":
                    gdn = {
                        "mode": mode,
                        "target_lid": int(target_lid),
                        "w_qz": torch.cat((gq, gz), dim=0).contiguous(),
                        "w_q": gq,
                        "conv_w": conv_q,
                        "norm_w": raw[f"{gp}.norm.weight"]
                        .to(torch.bfloat16)
                        .contiguous(),
                        "out_proj": gout,
                    }
                else:
                    kv_full = raw[f"{gp}.kv_proj.weight"]
                    gk = kv_full[hk0 * 128 : hk1 * 128].contiguous()
                    gv = kv_full[2048 + hv0 * 128 : 2048 + hv1 * 128].contiguous()
                    gkv = torch.cat((gk, gv), dim=0).contiguous()
                    ga = raw[f"{gp}.in_proj_a.weight"][hv0:hv1].contiguous()
                    gb = raw[f"{gp}.in_proj_b.weight"][hv0:hv1].contiguous()
                    w_kvzab = torch.cat((gkv, gz, ga, gb), dim=0).contiguous()
                    w_qkv_bnd = torch.cat((gq, gkv), dim=0).contiguous()
                    ckv_full = raw[f"{gp}.conv_kv_weight"]
                    conv_qkv = torch.cat(
                        (
                            conv_q,
                            ckv_full[hk0 * 128 : hk1 * 128].to(torch.bfloat16),
                            ckv_full[2048 + hv0 * 128 : 2048 + hv1 * 128].to(
                                torch.bfloat16
                            ),
                        ),
                        dim=0,
                    ).contiguous()
                    gdn = {
                        "mode": mode,
                        "target_lid": int(target_lid),
                        "w_q": gq,
                        "w_kvzab": w_kvzab,
                        "w_qkv_bnd": w_qkv_bnd,
                        "conv_w": conv_qkv,
                        "dt_bias": raw[f"{gp}.dt_bias"].float()[hv0:hv1].contiguous(),
                        "A_log": raw[f"{gp}.A_log"].float()[hv0:hv1].contiguous(),
                        "norm_w": raw[f"{gp}.norm.weight"]
                        .to(torch.bfloat16)
                        .contiguous(),
                        "out_proj": gout,
                    }
                s_down_full = raw[f"{cp}.s_down.weight"].float()
                s_down_tp = torch.cat(
                    (
                        s_down_full[:, q_h0:q_h1],
                        s_down_full[:, 16 + q_h0 : 16 + q_h1],
                    ),
                    dim=1,
                ).contiguous()
                gdn["gate_base_scale"] = raw[f"{cp}.base_scale"].float().contiguous()
                gdn["gate_h_down_w"] = (
                    raw[f"{cp}.h_down.weight"].to(torch.bfloat16).contiguous()
                )
                gdn["gate_s_down_w"] = s_down_tp
                gdn["gate_s_down_b"] = raw[f"{cp}.s_down.bias"].float().contiguous()
                gdn["gate_up_w"] = (
                    raw[f"{cp}.gate_up.weight"].to(torch.bfloat16).contiguous()
                )

            self.layers.append(
                {
                    "qsa_lid": int(self.cfg["qsa_target_layers"][li]),
                    "in_norm_w": raw[f"{p}.input_layernorm.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "post_norm_w": raw[f"{p}.post_attention_layernorm.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "attn_conv_base": raw[f"{p}.attn_conv.base_kernel"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "attn_conv_proj": raw[f"{p}.attn_conv.kernel_projection.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "mlp_conv_base": raw[f"{p}.mlp_conv.base_kernel"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "mlp_conv_proj": raw[f"{p}.mlp_conv.kernel_projection.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "qsa_w_qkv": w_qkv,
                    "qsa_w_q": wq,
                    "qsa_w_kv": w_kv,
                    "qsa_o_proj": o_proj,
                    "qsa_q_norm_1p": q_norm_1p,
                    "qsa_k_norm_1p": k_norm_1p,
                    "qsa_q_scale_1p": q_scale_1p,
                    "qsa_sink": sink,
                    "qsa_oadapt_down": raw[f"{p}.qsa_reader.o_adapt_down.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "qsa_oadapt_up": raw[f"{p}.qsa_reader.o_adapt_up.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "gdn": gdn,
                    "mlp_w_gu": w_gu,
                    "mlp_down": raw[f"{p}.mlp.down_proj.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                }
            )
        self.final_norm_w = raw["norm.weight"].to(torch.bfloat16).contiguous()

        slopes_q = torch.tensor(
            [-0.25 * (2.0 ** (i / 7.0)) for i in range(8)],
            device=device,
            dtype=torch.float32,
        )
        dist = (
            (
                torch.arange(7, device=device).unsqueeze(1)
                - torch.arange(7, device=device).unsqueeze(0)
            )
            .clamp_min(0)
            .float()
        )
        self.qsp_alibi = (slopes_q.view(8, 1, 1) * dist.unsqueeze(0)).contiguous()
        self.qsp_hops: list[dict[str, Any]] = []
        for hop in range(4):
            w_rgd = torch.cat(
                (
                    raw[f"bridge.read_gate.{hop}.weight"],
                    raw[f"bridge.read_down.{hop}.weight"],
                ),
                dim=0,
            ).contiguous()
            w_hna = torch.cat(
                (
                    raw["bridge.pfx_q.weight"],
                    raw["bridge.gate_q.weight"],
                    raw[f"bridge.ctx_mods.{hop}.weight"],
                ),
                dim=0,
            ).contiguous()
            w_ena = torch.cat(
                (
                    raw["bridge.pfx_k.weight"],
                    raw["bridge.pfx_v.weight"],
                    raw["bridge.adj_v.weight"],
                    raw["bridge.gate_e.weight"],
                    raw[f"bridge.steer_e_projs.{hop}.weight"],
                ),
                dim=0,
            ).contiguous()
            beta = float(
                (
                    0.5 + 11.5 * torch.sigmoid(raw["bridge.raw_inv_temp"][hop].float())
                ).item()
            )
            write_scale = float(raw["bridge.write_scales"][hop].float().item())
            steer_scale = float(raw["bridge.steer_scales"][hop].float().item())
            read_scale = float(raw["bridge.read_res_scales"][hop].float().item())
            read_up = (
                (raw[f"bridge.read_up.{hop}.weight"].float() * read_scale)
                .to(torch.bfloat16)
                .contiguous()
            )
            steer_out = (
                (raw[f"bridge.steer_out_projs.{hop}.weight"].float() * steer_scale)
                .to(torch.bfloat16)
                .contiguous()
            )
            self.qsp_hops.append(
                {
                    "read_norm_w": raw[f"bridge.read_norms.{hop}.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "w_read_gd": w_rgd,
                    "read_up_w": read_up,
                    "router_w": raw[f"bridge.cluster_routers.{hop}.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "beta": beta,
                    "emb_norm_w": raw[f"bridge.emb_norms.{hop}.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "state_norm_w": raw[f"bridge.state_norms.{hop}.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "w_hn_all": w_hna,
                    "w_en_all": w_ena,
                    "gate_bias": raw["bridge.gate_biases"][hop].float().contiguous(),
                    "rec_bias": raw["bridge.rec_gate_biases"][max(0, hop - 1)]
                    .float()
                    .contiguous(),
                    "write_proj": raw[f"bridge.write_projs.{hop}.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "write_scale": write_scale,
                    "steer_out": steer_out,
                }
            )
        self.innov_norm_w = (
            raw["bridge.innov_norm.weight"].to(torch.bfloat16).contiguous()
        )
        self.spine_norm_w = (
            raw["bridge.spine_norm.weight"].to(torch.bfloat16).contiguous()
        )
        self.innov_down_w = (
            raw["bridge.innov_down.weight"].to(torch.bfloat16).contiguous()
        )
        self.innov_up_w = raw["bridge.innov_up.weight"].to(torch.bfloat16).contiguous()

        self.tail_hn_w = (
            raw["tail_corrector.h_norm.weight"].to(torch.bfloat16).contiguous()
        )
        self.tail_en_w = (
            raw["tail_corrector.embed_norm.weight"].to(torch.bfloat16).contiguous()
        )
        self.tail_ln_w = (
            raw["tail_corrector.lm_norm.weight"].to(torch.bfloat16).contiguous()
        )
        self.tail_w_gu = (
            torch.cat(
                (
                    raw["tail_corrector.gate_proj.weight"],
                    raw["tail_corrector.up_proj.weight"],
                ),
                dim=0,
            )
            .to(torch.bfloat16)
            .contiguous()
        )
        self.tail_down_w = (
            raw["tail_corrector.down_proj.weight"].to(torch.bfloat16).contiguous()
        )
        self.tail_pfx_norm_w = (
            raw["tail_corrector.pfx_norm.weight"].to(torch.bfloat16).contiguous()
        )
        self.tail_w_qkv = (
            torch.cat(
                (
                    raw["tail_corrector.pfx_q.weight"],
                    raw["tail_corrector.pfx_k.weight"],
                    raw["tail_corrector.pfx_v.weight"],
                ),
                dim=0,
            )
            .to(torch.bfloat16)
            .contiguous()
        )
        self.tail_pfx_o_w = (
            raw["tail_corrector.pfx_o.weight"].to(torch.bfloat16).contiguous()
        )
        slopes_t = torch.tensor(
            [-0.25 * (2.0 ** (i / 15.0)) for i in range(16)],
            device=device,
            dtype=torch.float32,
        )
        self.tail_alibi = (slopes_t.view(16, 1, 1) * dist.unsqueeze(0)).contiguous()

        self._raw_state.clear()
        self._packed = True

    def _qsa_attention(
        self,
        lp: dict[str, Any],
        hn_conv: torch.Tensor,
        q_steer: torch.Tensor | None,
        anc_pos: torch.Tensor,
        qsa_sel_positions: dict[int, torch.Tensor],
        qsa_sel_counts: dict[int, torch.Tensor],
        qsa_kv_reader: Callable[
            [int, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]
        ],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c, bsz, hidden = hn_conv.shape
        n_rows = c * bsz
        n_qh = self.local_q_heads
        n_kvh = self.local_kv_heads
        g_per_kv = self.group_size
        q_cols = n_qh * 512
        kv_cols = n_kvh * 512

        if q_steer is None:
            qkv = F.linear(hn_conv, lp["qsa_w_qkv"])
            q_src = qkv[..., :q_cols]
            kv_src = qkv[..., q_cols : q_cols + kv_cols]
        else:
            q_src = F.linear(hn_conv + q_steer, lp["qsa_w_q"])
            kv_src = F.linear(hn_conv + 0.5 * q_steer, lp["qsa_w_kv"])

        q_raw = q_src.reshape(n_rows, n_qh, 512)
        q_vec_raw = q_raw[..., :256].float()
        gate = q_raw[..., 256:].to(torch.bfloat16)
        # Projection rows are [K0, K1, ..., V0, V1, ...].
        k_vec_raw, v_blk = kv_src.reshape(n_rows, 2, n_kvh, 256).unbind(1)

        q_norm = _rmsnorm_f32(q_vec_raw, lp["qsa_q_norm_1p"], self.eps).to(
            torch.bfloat16
        )
        k_norm = _rmsnorm_f32(k_vec_raw, lp["qsa_k_norm_1p"], self.eps).to(
            torch.bfloat16
        )

        positions = (
            anc_pos[:, None] + torch.arange(bsz, device=anc_pos.device)
        ).reshape(n_rows)
        q_norm = _apply_rope(q_norm, positions, self.rope_inv_freq)
        k_norm = _apply_rope(k_norm, positions, self.rope_inv_freq)
        q = (q_norm.float() * lp["qsa_q_scale_1p"][None]).to(torch.bfloat16)
        q = q.reshape(c, bsz, n_qh, 256)
        k_blk = k_norm.reshape(c, bsz, n_kvh, 256)
        v_blk = v_blk.reshape(c, bsz, n_kvh, 256)
        gate = gate.reshape(c, bsz, n_qh, 256)

        qsa_lid = lp["qsa_lid"]
        sel_positions = qsa_sel_positions[qsa_lid]
        sel_counts = qsa_sel_counts[qsa_lid]
        k_hist, v_hist = qsa_kv_reader(qsa_lid, sel_positions, sel_counts)
        # [c, K_SEL, local_kv_heads, 256]
        k_hist = k_hist.float()
        v_hist = v_hist.float()
        hist_mask = (
            torch.arange(sel_positions.shape[1], device=hn_conv.device)[None, :]
            < sel_counts[:, None]
        )
        sink = lp["qsa_sink"].float()

        ao_rows: list[torch.Tensor] = []
        stats_rows: list[torch.Tensor] = []
        for s in range(bsz):
            q_s = q[:, s].view(c, n_kvh, g_per_kv, 256).float()
            # Historical attention [c, n_kvh, g_per_kv, K_SEL].
            scores_hist = torch.einsum("chgd,ckhd->chgk", q_s, k_hist) * 0.0625
            scores_hist = scores_hist.masked_fill(
                ~hist_mask[:, None, None, :], -float("inf")
            )
            has_hist = sel_counts > 0
            lse_pre = torch.logsumexp(scores_hist, dim=-1)
            p_hist = torch.softmax(scores_hist, dim=-1)
            p_hist = torch.where(has_hist[:, None, None, None], p_hist, 0.0)
            o_pre = torch.einsum("chgk,ckhd->chgd", p_hist, v_hist)
            lse_pre = torch.where(has_hist[:, None, None], lse_pre, -float("inf"))
            o_pre = torch.where(has_hist[:, None, None, None], o_pre, 0.0)

            # Causal in-block attention over j <= s.
            k_j = k_blk[:, : s + 1].float()
            v_j = v_blk[:, : s + 1].float()
            scores_blk = torch.einsum("chgd,cjhd->chgj", q_s, k_j) * 0.0625
            lse_blk = torch.logsumexp(scores_blk, dim=-1)
            p_blk = torch.softmax(scores_blk, dim=-1)
            o_blk = torch.einsum("chgj,cjhd->chgd", p_blk, v_j)

            lse_pre_flat = lse_pre.reshape(c, n_qh)
            lse_blk_flat = lse_blk.reshape(c, n_qh)
            lse_kv = torch.logaddexp(lse_pre_flat, lse_blk_flat)
            sink_flat = sink[None].expand(c, -1)
            p_sink = torch.sigmoid(sink_flat - lse_kv)
            lse_all = torch.logaddexp(lse_kv, sink_flat)
            w_pre = torch.exp(lse_pre_flat - lse_all)
            w_blk = torch.exp(lse_blk_flat - lse_all)
            w_pre = torch.where(torch.isneginf(lse_pre_flat), 0.0, w_pre)

            o_pre_flat = o_pre.reshape(c, n_qh, 256)
            o_blk_flat = o_blk.reshape(c, n_qh, 256)
            o = w_pre[..., None] * o_pre_flat + w_blk[..., None] * o_blk_flat
            ao = (o * torch.sigmoid(gate[:, s].float())).to(torch.bfloat16)
            ao_rows.append(ao)
            stats_rows.append(torch.cat((p_sink, torch.tanh(0.1 * lse_kv)), dim=-1))

        ao_heads = torch.stack(ao_rows, dim=1).reshape(n_rows, n_qh * 256)
        qsa_stats = torch.stack(stats_rows, dim=1).reshape(n_rows, 2 * n_qh)
        ao = F.linear(ao_heads, lp["qsa_o_proj"]).view(c, bsz, hidden)
        return ao, qsa_stats

    def _gdn_reader(
        self,
        lp: dict[str, Any],
        hn_conv: torch.Tensor,
        q_steer: torch.Tensor | None,
        qkv_bnd: torch.Tensor,
        bnd_valid: torch.Tensor,
        ssm_pool: torch.Tensor | None,
        state_slot: torch.Tensor,
        valid_prev: torch.Tensor,
    ) -> torch.Tensor:
        gd = lp["gdn"]
        assert gd is not None
        c, bsz, hidden = hn_conv.shape
        n_rows = c * bsz
        n_hk = self.local_k_heads
        n_hv = self.local_v_heads
        k_dim = n_hk * 128
        v_dim = n_hv * 128
        mode = gd["mode"]

        if mode == "readonly":
            if q_steer is None:
                qz = F.linear(hn_conv, gd["w_qz"]).view(c, bsz, k_dim + v_dim)
                q_d = qz
                z_src = qz.reshape(n_rows, k_dim + v_dim)
                z_off = k_dim
            else:
                q_d = F.linear(hn_conv + q_steer, gd["w_q"]).view(c, bsz, k_dim)
                z_src = F.linear(hn_conv, gd["w_qz"][k_dim:]).view(n_rows, v_dim)
                z_off = 0
            kvzab = None
            conv_w = gd["conv_w"]
        else:
            q_in = hn_conv + q_steer if q_steer is not None else hn_conv
            q_d = F.linear(q_in, gd["w_q"]).view(c, bsz, k_dim)
            kvzab = F.linear(hn_conv, gd["w_kvzab"]).view(c, bsz, -1)
            z_src = kvzab.reshape(n_rows, -1)
            z_off = k_dim + v_dim
            conv_w = gd["conv_w"]

        # Conv4 + SiLU (+ L2 norm for Q/K) and WY gates.
        q_hv = torch.empty(
            (c, n_hv, bsz, 128), device=hn_conv.device, dtype=torch.float32
        )
        k_hv = torch.empty_like(q_hv) if mode != "readonly" else None
        v_hv = torch.empty_like(q_hv) if mode != "readonly" else None
        g_buf = (
            torch.empty((c, n_hv, bsz), device=hn_conv.device, dtype=torch.float32)
            if mode != "readonly"
            else None
        )
        beta_buf = torch.empty_like(g_buf) if mode != "readonly" else None

        bnd_valid_f = bnd_valid.bool()
        qb = qkv_bnd.float()
        for hv in range(n_hv):
            hk = hv // 2
            q_col = hk * 128
            cwq = conv_w[q_col : q_col + 128].float()
            qm3 = torch.where(
                bnd_valid_f[:, 0, None], qb[:, 0, q_col : q_col + 128], 0.0
            )
            qm2 = torch.where(
                bnd_valid_f[:, 1, None], qb[:, 1, q_col : q_col + 128], 0.0
            )
            qm1 = torch.where(
                bnd_valid_f[:, 2, None], qb[:, 2, q_col : q_col + 128], 0.0
            )
            if mode != "readonly":
                k_col = k_dim + hk * 128
                v_col = 2 * k_dim + hv * 128
                cwk = conv_w[k_col : k_col + 128].float()
                cwv = conv_w[v_col : v_col + 128].float()
                km3 = torch.where(
                    bnd_valid_f[:, 0, None], qb[:, 0, k_col : k_col + 128], 0.0
                )
                km2 = torch.where(
                    bnd_valid_f[:, 1, None], qb[:, 1, k_col : k_col + 128], 0.0
                )
                km1 = torch.where(
                    bnd_valid_f[:, 2, None], qb[:, 2, k_col : k_col + 128], 0.0
                )
                vm3 = torch.where(
                    bnd_valid_f[:, 0, None], qb[:, 0, v_col : v_col + 128], 0.0
                )
                vm2 = torch.where(
                    bnd_valid_f[:, 1, None], qb[:, 1, v_col : v_col + 128], 0.0
                )
                vm1 = torch.where(
                    bnd_valid_f[:, 2, None], qb[:, 2, v_col : v_col + 128], 0.0
                )
                exp_a = torch.exp(gd["A_log"][hv])
                dtb = gd["dt_bias"][hv]
                ab_off = k_dim + 2 * v_dim
                a_val = kvzab[..., ab_off + hv].float()
                b_val = kvzab[..., ab_off + n_hv + hv].float()
                x_sp = a_val + dtb
                sp = torch.where(x_sp > 20.0, x_sp, torch.log1p(torch.exp(x_sp)))
                g_buf[:, hv] = -exp_a * sp
                beta_buf[:, hv] = torch.sigmoid(b_val)

            for s in range(bsz):
                q_cur = q_d[:, s, q_col : q_col + 128].float()
                qc = (
                    cwq[:, 3] * q_cur
                    + cwq[:, 2] * qm1
                    + cwq[:, 1] * qm2
                    + cwq[:, 0] * qm3
                )
                q_silu = F.silu(qc)
                q_hv[:, hv, s] = q_silu * torch.rsqrt(
                    q_silu.square().sum(dim=-1, keepdim=True) + 1e-6
                )
                qm3, qm2, qm1 = qm2, qm1, q_cur
                if mode != "readonly":
                    k_cur = kvzab[:, s, hk * 128 : (hk + 1) * 128].float()
                    v_cur = kvzab[
                        :, s, k_dim + hv * 128 : k_dim + (hv + 1) * 128
                    ].float()
                    kc = (
                        cwk[:, 3] * k_cur
                        + cwk[:, 2] * km1
                        + cwk[:, 1] * km2
                        + cwk[:, 0] * km3
                    )
                    k_silu = F.silu(kc)
                    k_hv[:, hv, s] = k_silu * torch.rsqrt(
                        k_silu.square().sum(dim=-1, keepdim=True) + 1e-6
                    )
                    vc = (
                        cwv[:, 3] * v_cur
                        + cwv[:, 2] * vm1
                        + cwv[:, 1] * vm2
                        + cwv[:, 0] * vm3
                    )
                    v_hv[:, hv, s] = F.silu(vc)
                    km3, km2, km1 = km2, km1, k_cur
                    vm3, vm2, vm1 = vm2, vm1, v_cur

        scale = 128.0**-0.5
        out = torch.empty((n_rows, v_dim), device=hn_conv.device, dtype=torch.bfloat16)
        z_flat = z_src.view(n_rows, -1)
        for hv in range(n_hv):
            q_vec = q_hv[:, hv]  # [c, bsz, 128]
            if ssm_pool is not None:
                safe_slot = state_slot.clamp_min(0).long()
                state = ssm_pool[safe_slot, hv].float()  # [c, 128(V), 128(K)]
                state_valid = valid_prev & (state_slot > 0)
                state = torch.where(state_valid[:, None, None], state, 0.0)
                r_q = torch.einsum("csk,cvk->csv", q_vec, state)
            else:
                r_q = torch.zeros(
                    (c, bsz, 128), device=hn_conv.device, dtype=torch.float32
                )

            if mode == "readonly":
                o_s = r_q * scale
            else:
                assert k_hv is not None and v_hv is not None
                assert g_buf is not None and beta_buf is not None
                k_vec = k_hv[:, hv]
                v_vec = v_hv[:, hv]
                if ssm_pool is not None:
                    state = ssm_pool[state_slot.clamp_min(0).long(), hv].float()
                    state_valid = valid_prev & (state_slot > 0)
                    state = torch.where(state_valid[:, None, None], state, 0.0)
                    r_k = torch.einsum("csk,cvk->csv", k_vec, state)
                else:
                    r_k = torch.zeros_like(r_q)
                g_s = g_buf[:, hv]  # [c, bsz]
                beta_s = beta_buf[:, hv]
                cg = g_s.cumsum(dim=1)
                exp_cg = torch.exp(cg)
                pd = torch.zeros(
                    (c, bsz, bsz), device=hn_conv.device, dtype=torch.float32
                )
                for i in range(bsz):
                    for j in range(i):
                        pd[:, i, j] = torch.exp(cg[:, i] - cg[:, j])
                eye = torch.eye(bsz, device=hn_conv.device, dtype=torch.float32)[None]
                kkT = torch.einsum("cik,cjk->cij", k_vec, k_vec)
                qkT = torch.einsum("cik,cjk->cij", q_vec * scale, k_vec)
                L_mat = kkT * beta_s[:, :, None] * pd
                L2 = L_mat @ L_mat
                L4 = L2 @ L2
                inv_ut = (eye - L_mat) @ (eye + L2) @ (eye + L4)
                rhs = (v_vec - r_k * exp_cg[:, :, None]) * beta_s[:, :, None]
                delta = inv_ut @ rhs
                qk_mat = qkT * (pd + eye)
                intra = qk_mat @ delta
                o_s = (r_q * scale) * exp_cg[:, :, None] + intra

            z_hv = z_flat[:, z_off + hv * 128 : z_off + (hv + 1) * 128].view(
                c, bsz, 128
            )
            inv_o = torch.rsqrt(o_s.square().mean(dim=-1, keepdim=True) + self.eps)
            o_gated = (
                o_s
                * inv_o
                * gd["norm_w"].float()[None, None, :]
                * torch.sigmoid(z_hv.float())
            ).to(torch.bfloat16)
            out[:, hv * 128 : (hv + 1) * 128] = o_gated.reshape(n_rows, 128)
        return F.linear(out, gd["out_proj"]).view(c, bsz, hidden)

    def _qsp_hop(
        self,
        hop: int,
        h: torch.Tensor,
        raw_e_a: torch.Tensor,
        u_prev: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hv = self.qsp_hops[hop]
        c, bsz, hidden = h.shape
        snd = bsz - 1
        n_snd = c * snd
        # The six senders are positions 0..5; their predictions fill positions
        # 1..6 after the anchor is prepended.
        hq_n = _rmsnorm(h[:, :-1], hv["read_norm_w"], self.eps)
        gd_qsp = F.linear(hq_n.reshape(n_snd, hidden), hv["w_read_gd"])
        v_act = _swiglu(gd_qsp, 384)
        h_q = hq_n.reshape(n_snd, hidden) + F.linear(v_act, hv["read_up_w"])

        logits_core = F.linear(h_q, self.lm_head_core)
        c_logits = F.linear(h_q, hv["router_w"])
        top_c = c_logits.topk(2, dim=-1).indices
        dyn_ids = self.cluster_token_ids[top_c].reshape(n_snd, 512)
        dyn_nov = self.cluster_is_novel[top_c].reshape(n_snd, 512)
        safe_ids = dyn_ids.clamp_min(0).long()
        lm_dyn = self.lm_head_w[safe_ids]  # [n_snd, 512, H]
        logits_dyn = torch.einsum("nh,nkh->nk", h_q.float(), lm_dyn.float())
        logits_dyn = logits_dyn.masked_fill(~dyn_nov, -1.0e9)

        beta = hv["beta"]
        all_logits = torch.cat((logits_core.float() * beta, logits_dyn * beta), dim=-1)
        probs = torch.softmax(all_logits, dim=-1)
        p_core = probs[:, :8192].to(torch.bfloat16)
        p_dyn = probs[:, 8192:].to(torch.bfloat16)
        e_pred = torch.matmul(p_core.float(), self.emb_core.float())
        dyn_emb = self.embed_w[safe_ids]  # [n_snd, 512, H]
        e_pred += torch.einsum("nk,nkh->nh", p_dyn.float(), dyn_emb.float())
        e_in = torch.cat(
            (raw_e_a[:, None, :], e_pred.view(c, snd, hidden).to(torch.bfloat16)),
            dim=1,
        )

        en_all = F.linear(
            _rmsnorm(e_in, hv["emb_norm_w"], self.eps), hv["w_en_all"]
        ).view(c, bsz, -1)
        hn_all = F.linear(
            _rmsnorm(h, hv["state_norm_w"], self.eps), hv["w_hn_all"]
        ).view(c, bsz, -1)

        q_p = hn_all[..., :512].float()
        gq_p = hn_all[..., 512:1024].float()
        cx = hn_all[..., 1024:1536].float()
        k_p = en_all[..., :512].float()
        v_p = en_all[..., 512:1024].float()
        adj_v = en_all[..., 1024:1536].float()
        ge_p = en_all[..., 1536:2048].float()
        e_lat = en_all[..., 2048:2560].to(torch.bfloat16)

        gate_bias = hv["gate_bias"]
        rec_g = torch.sigmoid(hv["rec_bias"]) if hop > 0 else None
        u_next = torch.empty((c, bsz, 512), device=h.device, dtype=torch.float32)
        u_mod = torch.empty((c, bsz, 512), device=h.device, dtype=torch.bfloat16)
        steer_in = torch.empty((c, bsz, 1024), device=h.device, dtype=torch.bfloat16)

        for i in range(bsz):
            qi = q_p[:, i].view(c, 8, 64)
            agg = torch.zeros((c, 8, 64), device=h.device, dtype=torch.float32)
            m = torch.full((c, 8), -1.0e30, device=h.device, dtype=torch.float32)
            denom = torch.zeros((c, 8), device=h.device, dtype=torch.float32)
            for j in range(i + 1):
                kj = k_p[:, j].view(c, 8, 64)
                vj = v_p[:, j].view(c, 8, 64)
                sc = (qi * kj).sum(dim=-1) * 0.125 + self.qsp_alibi[:, i, j][None]
                m_new = torch.maximum(m, sc)
                a0 = torch.exp(m - m_new)
                pj = torch.exp(sc - m_new)
                agg = agg * a0[..., None] + pj[..., None] * vj
                denom = denom * a0 + pj
                m = m_new
            agg = agg / denom[..., None]
            gate = torch.sigmoid(gq_p[:, i] + ge_p[:, i] + gate_bias)
            msg = gate * (agg.reshape(c, 512) + adj_v[:, i])
            if hop > 0:
                assert rec_g is not None and u_prev is not None
                ui = rec_g[None] * u_prev[:, i] + msg
            else:
                ui = msg
            u_next[:, i] = ui
            ctx_m = torch.tanh(cx[:, i])
            u_mod[:, i] = (ui * (1.0 + ctx_m)).to(torch.bfloat16)
            steer_in[:, i, :512] = e_lat[:, i]
            steer_in[:, i, 512:] = ui.to(torch.bfloat16)

        wproj = F.linear(u_mod.reshape(c * bsz, 512), hv["write_proj"]).view(
            c, bsz, hidden
        )
        rms = torch.sqrt(
            h.float().square().mean(dim=-1, keepdim=True).clamp_min(1.0e-30)
        )
        h_wb = (h.float() + rms * hv["write_scale"] * wproj.float()).to(torch.bfloat16)
        q_steer = F.linear(steer_in.reshape(c * bsz, 1024), hv["steer_out"]).view(
            c, bsz, hidden
        )
        return h_wb, e_in, u_next, q_steer

    @torch.no_grad()
    def forward_draft_step(
        self,
        *,
        anc_tok: torch.Tensor,
        anc_pos: torch.Tensor,
        valid_prev: torch.Tensor,
        h_prev: torch.Tensor,
        aux_prev: torch.Tensor,
        qsa_sel_positions: dict[int, torch.Tensor],
        qsa_sel_counts: dict[int, torch.Tensor],
        qsa_kv_reader: Callable[
            [int, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]
        ],
        gdn_ssm_pools: dict[int, torch.Tensor],
        gdn_state_slots: dict[int, torch.Tensor],
        gdn_bnd_x: dict[int, torch.Tensor],
        gdn_bnd_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._packed:
            raise RuntimeError("DSpine2 draft model is not packed/bound.")
        c = anc_tok.shape[0]
        bsz = self.num_proposals
        hidden = self.hidden_size
        eps = self.eps
        n_rows = c * bsz

        # Entry and five-layer target context.
        raw_e_a = F.embedding(anc_tok.long(), self.embed_w)
        aux_cat = _rmsnorm(aux_prev, self.aux_norm_w5, eps).reshape(c, 5 * hidden)
        aux_cat = torch.where(valid_prev[:, None], aux_cat, 0.0)
        aux_lat = F.silu(F.linear(aux_cat, self.aux_down_w).float()).to(torch.bfloat16)
        h_fused = (h_prev.float() + F.linear(aux_lat, self.aux_up_w).float()).to(
            torch.bfloat16
        )
        mtp_e = _rmsnorm(raw_e_a, self.mtp_ew, eps)
        si_e = _rmsnorm(raw_e_a, self.si_ew, eps)
        h_mtp = _rmsnorm(h_fused, self.mtp_hw, eps)
        h_si = _rmsnorm(h_fused, self.si_hw, eps)
        zero_h = torch.zeros_like(h_mtp)
        h_mtp = torch.where(valid_prev[:, None], h_mtp, zero_h)
        h_si = torch.where(valid_prev[:, None], h_si, zero_h)
        mtp_delta = F.linear(torch.cat((mtp_e, h_mtp), dim=-1), self.mtp_eh_w)
        si_lat = F.silu(
            F.linear(torch.cat((si_e, h_si), dim=-1), self.si_down_w).float()
        ).to(torch.bfloat16)
        tail_delta = (
            torch.bmm(si_lat.view(c, 6, 512).transpose(0, 1), self.si_up)
            .transpose(0, 1)
            .contiguous()
        )

        anc_rms = torch.sqrt(raw_e_a.float().square().mean(dim=-1).clamp_min(1.0e-6))
        vp_m = valid_prev[:, None].to(torch.bfloat16)
        taps6 = torch.cat(
            (
                aux_prev * vp_m[:, :, None],
                (h_prev * vp_m).unsqueeze(1),
            ),
            dim=1,
        )
        base_ctx = F.linear(taps6.reshape(c, 6 * hidden), self.ctx_proj_w)
        res_ctx_5 = torch.matmul(taps6.permute(0, 2, 1), self.probs_5x6_t).permute(
            2, 0, 1
        )
        raw_ctx_5 = (base_ctx.unsqueeze(0) + res_ctx_5).contiguous().view(5 * c, hidden)
        ctx5_n = _rmsnorm(raw_ctx_5, self.ctx_norm_w, eps).view(5, c, hidden)
        all_ctx_deltas = torch.bmm(ctx5_n, self.w_ctx_inject_5_t)

        h = torch.empty((c, bsz, hidden), device=anc_tok.device, dtype=torch.bfloat16)
        h[:, 0] = torch.where(
            valid_prev[:, None],
            (raw_e_a + mtp_delta).to(torch.bfloat16),
            raw_e_a,
        )
        for s in range(1, bsz):
            slot_emb = self.si_embed[s - 1][None]
            td = tail_delta[:, s - 1]
            h[:, s] = torch.where(
                valid_prev[:, None],
                (anc_rms[:, None] * (slot_emb.float() + td.float())).to(torch.bfloat16),
                (anc_rms[:, None] * slot_emb.float()).to(torch.bfloat16),
            )
        h = torch.where(
            valid_prev[:, None, None],
            (h + all_ctx_deltas[0][:, None, :]).to(torch.bfloat16),
            h,
        )
        hn = _rmsnorm(h, self.layers[0]["in_norm_w"], eps)

        q_steer: torch.Tensor | None = None
        u_spine: torch.Tensor | None = None
        e_in_last: torch.Tensor | None = None
        for li, lp in enumerate(self.layers):
            res_attn = h
            ak = F.linear(hn, lp["attn_conv_proj"])
            hn_conv = _dflash_conv_prep(hn, ak, lp["attn_conv_base"])
            ao, qsa_stats = self._qsa_attention(
                lp,
                hn_conv,
                q_steer,
                anc_pos,
                qsa_sel_positions,
                qsa_sel_counts,
                qsa_kv_reader,
            )
            gd = lp["gdn"]
            if gd is None:
                if self.tp_size > 1:
                    ao = tensor_model_parallel_all_reduce(ao)
                ao = ao + F.linear(
                    F.silu(F.linear(ao, lp["qsa_oadapt_down"])),
                    lp["qsa_oadapt_up"],
                )
            else:
                target_lid = gd["target_lid"]
                qkv_bnd = F.linear(
                    gdn_bnd_x[target_lid],
                    gd["w_q"] if gd["mode"] == "readonly" else gd["w_qkv_bnd"],
                )
                go = self._gdn_reader(
                    lp,
                    hn_conv,
                    q_steer,
                    qkv_bnd,
                    gdn_bnd_valid,
                    gdn_ssm_pools.get(target_lid),
                    gdn_state_slots[target_lid],
                    valid_prev,
                )
                s_lat = F.linear(qsa_stats, gd["gate_s_down_w"])
                if self.tp_size > 1:
                    # Reduce both projections and the gate statistics together.
                    partial = torch.cat(
                        (
                            ao.view(n_rows, hidden).float(),
                            go.view(n_rows, hidden).float(),
                            s_lat,
                        ),
                        dim=1,
                    )
                    merged = tensor_model_parallel_all_reduce(partial)
                    ao_part, go_part, s_lat = merged.split(
                        (hidden, hidden, s_lat.shape[1]), dim=1
                    )
                    ao = ao_part.bfloat16().view(c, bsz, hidden)
                    go = go_part.bfloat16().view(c, bsz, hidden)
                s_lat = s_lat + gd["gate_s_down_b"]
                ao = ao + F.linear(
                    F.silu(F.linear(ao, lp["qsa_oadapt_down"])),
                    lp["qsa_oadapt_up"],
                )
                lat_g = F.silu(
                    F.linear(
                        hn_conv.reshape(n_rows, hidden), gd["gate_h_down_w"]
                    ).float()
                    + s_lat
                ).to(torch.bfloat16)
                dyn_g = F.linear(lat_g, gd["gate_up_w"]).view(c, bsz, hidden)
                th = torch.tanh(dyn_g.float())
                gated = (go * (gd["gate_base_scale"][None] + 0.5 * th)).to(
                    torch.bfloat16
                )
                ao = (ao + gated).to(torch.bfloat16)

            h = _dflash_conv_finish(ao, ak, lp["attn_conv_base"], res_attn)
            hn = _rmsnorm(h, lp["post_norm_w"], eps)
            res_mlp = h
            mk = F.linear(hn, lp["mlp_conv_proj"])
            hn_conv = _dflash_conv_prep(hn, mk, lp["mlp_conv_base"])
            gu = F.linear(hn_conv, lp["mlp_w_gu"])
            act = _swiglu(gu, 6144)
            mo = F.linear(act, lp["mlp_down"]).view(c, bsz, hidden)
            h = _dflash_conv_finish(mo, mk, lp["mlp_conv_base"], res_mlp)
            if li == 4:
                hn = _rmsnorm(h, self.final_norm_w, eps)
            else:
                h, e_in_last, u_spine, q_steer = self._qsp_hop(li, h, raw_e_a, u_spine)
                h = torch.where(
                    valid_prev[:, None, None],
                    (h + all_ctx_deltas[li + 1][:, None, :]).to(torch.bfloat16),
                    h,
                )
                hn = _rmsnorm(h, self.layers[li + 1]["in_norm_w"], eps)

        h_raw = hn
        p1_logits = F.linear(h_raw.reshape(n_rows, hidden), self.lm_head_w)
        p1_cand_ids = self._fast_vocab_topk(p1_logits, 1024).view(c, bsz, 1024)

        # Greedy CausalTailCorrector walk.
        cur_tok = anc_tok.long()
        out_toks = torch.empty((c, bsz), device=anc_tok.device, dtype=torch.int64)
        k_tail = torch.empty(
            (c, 16, bsz, 128), device=anc_tok.device, dtype=torch.float32
        )
        v_tail = torch.empty_like(k_tail)
        for s in range(bsz):
            hs = h_raw[:, s]
            if e_in_last is None or u_spine is None:
                cat = torch.cat(
                    (
                        _rmsnorm(hs, self.tail_hn_w, eps),
                        _rmsnorm(
                            F.embedding(cur_tok, self.embed_w),
                            self.tail_en_w,
                            eps,
                        ),
                        _rmsnorm(
                            self.lm_head_w[cur_tok.long()],
                            self.tail_ln_w,
                            eps,
                        ),
                    ),
                    dim=-1,
                )
                h_base = hs
            else:
                e = F.embedding(cur_tok, self.embed_w).float()
                w = self.lm_head_w[cur_tok.long()].float()
                eh = e_in_last[:, s].float()
                u = u_spine[:, s].float()
                en = _rmsnorm(e, self.tail_en_w, eps).float()
                wn = _rmsnorm(w, self.tail_ln_w, eps).float()
                diff = (e - eh).to(torch.bfloat16).float()
                d_inv = torch.rsqrt(diff.square().mean(dim=-1, keepdim=True) + eps)
                u_bf = u.to(torch.bfloat16).float()
                u_inv = torch.rsqrt(u_bf.square().mean(dim=-1, keepdim=True) + eps)
                innov = torch.cat(
                    (
                        diff * d_inv * self.innov_norm_w.float()[None],
                        u_bf * u_inv * self.spine_norm_w.float()[None],
                    ),
                    dim=-1,
                ).to(torch.bfloat16)
                in_lat = F.silu(F.linear(innov, self.innov_down_w).float()).to(
                    torch.bfloat16
                )
                in_delta = F.linear(in_lat, self.innov_up_w)
                h_base = (hs.float() + in_delta.float()).to(torch.bfloat16)
                cat = torch.cat(
                    (_rmsnorm(h_base, self.tail_hn_w, eps), en, wn), dim=-1
                ).to(torch.bfloat16)

            gu_t = F.linear(cat, self.tail_w_gu)
            sw = _swiglu(gu_t, 2048)
            sw_delta = F.linear(sw, self.tail_down_w)
            m = (h_base.float() + sw_delta.float()).to(torch.bfloat16)
            mn = _rmsnorm(m, self.tail_pfx_norm_w, eps)
            qkv_t = F.linear(mn, self.tail_w_qkv)
            q_t, k_t, v_t = qkv_t.split(hidden, dim=-1)
            q_t = q_t.view(c, 16, 128).float()
            k_t = k_t.view(c, 16, 128).float()
            v_t = v_t.view(c, 16, 128).float()
            k_tail[:, :, s] = k_t
            v_tail[:, :, s] = v_t
            if s == 0:
                ao_t = v_t.to(torch.bfloat16).reshape(c, hidden)
            else:
                k_prev = k_tail[:, :, : s + 1]
                v_prev = v_tail[:, :, : s + 1]
                scores = torch.einsum("chd,chjd->chj", q_t, k_prev) * (128.0**-0.5)
                scores = scores + self.tail_alibi[:, s, : s + 1][None]
                probs = torch.softmax(scores, dim=-1)
                ao_t = (
                    torch.einsum("chj,chjd->chd", probs, v_prev)
                    .reshape(c, hidden)
                    .to(torch.bfloat16)
                )
            pfx_delta = F.linear(ao_t, self.tail_pfx_o_w)
            x = (m + pfx_delta).to(torch.bfloat16)
            cids = p1_cand_ids[:, s].long()
            cand_w = self.lm_head_w[cids]  # [c, K, H]
            cand_logits = torch.einsum("ch,ckh->ck", x.float(), cand_w.float())
            best = cand_logits.argmax(dim=-1)
            cur_tok = cids.gather(1, best[:, None]).squeeze(1)
            out_toks[:, s] = cur_tok

        return out_toks, p1_cand_ids

    def _fast_vocab_topk(self, logits: torch.Tensor, k_cand: int) -> torch.Tensor:
        """Reproduce the reference two-stage per-tile top-k shortlist."""
        n_rows, vocab = logits.shape
        tile = 1024
        n_tiles = (vocab + tile - 1) // tile
        top_t = 8 if k_cand <= 1024 else 12
        if k_cand > n_tiles * top_t or top_t > tile:
            return logits.topk(k_cand, dim=-1).indices.to(torch.int32).contiguous()
        # The checkpoint maps tile lanes as ((j // 4) * n_tiles + t) * 4 + j % 4.
        lane = torch.arange(tile, device=logits.device)
        tile_ids = (
            (lane // 4) * n_tiles + torch.arange(n_tiles, device=logits.device)[:, None]
        ) * 4 + (lane % 4)[None, :]
        tile_ids = tile_ids.reshape(-1)
        valid = tile_ids < vocab
        safe_ids = tile_ids.clamp_max(vocab - 1)
        out = torch.empty((n_rows, k_cand), device=logits.device, dtype=torch.int32)
        chunk = 16
        for start in range(0, n_rows, chunk):
            end = min(start + chunk, n_rows)
            gathered = logits[start:end].float()[:, safe_ids]
            gathered = gathered.masked_fill(~valid[None], -float("inf"))
            gathered = gathered.view(end - start, n_tiles, tile)
            vals, locs = torch.sort(gathered, dim=-1, descending=True, stable=True)
            vals = vals[..., :top_t]
            locs = locs[..., :top_t]
            ids = tile_ids.view(n_tiles, tile)[None].expand(end - start, -1, -1)
            ids = ids.gather(-1, locs).reshape(end - start, n_tiles * top_t)
            vals = vals.reshape(end - start, n_tiles * top_t)
            _, rel = torch.topk(vals, k_cand, dim=-1)
            out[start:end] = ids.gather(1, rel).to(torch.int32)
        return out
