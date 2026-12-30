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
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.model_executor.layers.mamba.mamba_mixer2 import mamba_v2_sharded_weight_loader
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
from vllm.model_executor.models.qwen3_dflash2 import _grouped_conv
from vllm.model_executor.models.qwen3_dspine import (
    AdjacentCausalInjection,
    _candidate_logits,
)
from vllm.model_executor.models.utils import WeightsMapper
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.dspine.config import (
    DSpine2SpeculatorConfig,
)


@triton.jit
def _candidate_dot_bf16_kernel(
    x_ptr,
    weight_ptr,
    ids_ptr,
    out_ptr,
    k_cand,
    stride_x,
    stride_ids,
    stride_out,
    DIM: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    k_offs = block * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < k_cand
    ids = tl.load(ids_ptr + row * stride_ids + k_offs, mask=k_mask, other=0).to(
        tl.int64
    )
    acc = tl.zeros([BLOCK_K], dtype=tl.float32)
    for d0 in range(0, DIM, BLOCK_D):
        d = d0 + tl.arange(0, BLOCK_D)
        x = tl.load(x_ptr + row * stride_x + d).to(tl.float32)
        w = tl.load(
            weight_ptr + ids[:, None] * DIM + d[None, :],
            mask=k_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)
    tl.store(out_ptr + row * stride_out + k_offs, acc, mask=k_mask)


@triton.jit
def _vocab_tile_topk_kernel(
    logits_ptr,
    out_vals_ptr,
    out_ids_ptr,
    vocab_size,
    stride_lm,
    N_TILES: tl.constexpr,
    BLOCK_V: tl.constexpr,
    TOP_T: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    offs = tl.arange(0, BLOCK_V)
    sub_group = offs >> 2
    lane = offs & 3
    g_idx = (sub_group * N_TILES + tile) * 4 + lane
    mask = g_idx < vocab_size
    vals = tl.load(
        logits_ptr + row * stride_lm + g_idx, mask=mask, other=-1.0e30
    ).to(tl.float32)
    out_v = out_vals_ptr + (row * N_TILES + tile) * TOP_T
    out_i = out_ids_ptr + (row * N_TILES + tile) * TOP_T
    for t in tl.static_range(TOP_T):
        best_loc = tl.argmax(vals, axis=0)
        best_val = tl.max(vals, axis=0)
        best_ids = ((best_loc >> 2) * N_TILES + tile) * 4 + (best_loc & 3)
        tl.store(out_v + t, best_val)
        tl.store(out_i + t, tl.minimum(best_ids, vocab_size - 1))
        vals = tl.where(offs == best_loc, -1.0e30, vals)


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return RMSNormGated.forward_static(x, None, weight, eps, x.dtype)


def _mlp(x: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    # Match the checkpoint's FP32 SwiGLU before rounding for the down projection.
    act = SiluAndMul.forward_native(F.linear(x, gate_up).float())
    return F.linear(act.to(x.dtype), down)


def _sublayer_conv(
    x: torch.Tensor, projection: torch.Tensor, base: torch.Tensor, side: int
) -> torch.Tensor:
    """Apply the prepare (0) or finish (1) half of a DFlash2 kernel."""
    # Only proposal rows enter the convolution. The anchor is external.
    _, width, hidden = x.shape
    taps, group_size = 2, 16
    groups = hidden // group_size
    delta = projection.reshape(-1, 2, taps, groups)[:, side]
    kernel = base.view(2, taps, hidden)[side]
    out = _grouped_conv(x.flatten(0, 1), delta, kernel, width, groups, group_size, taps)
    return out.to(x.dtype).view_as(x)


def _gdn_conv(
    x: torch.Tensor, boundary: torch.Tensor, valid: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Causal four-tap convolution over Q or packed QKV, followed by SiLU."""
    history = torch.where(valid.bool().unsqueeze(-1), boundary, 0.0)
    rows = torch.cat((history, x), dim=1).float()
    w = weight.float()
    out = rows[:, 3:] * w[:, 3]
    for tap in (2, 1, 0):
        out += rows[:, tap : tap + x.shape[1]] * w[:, tap]
    return F.silu(out)


def _normalize_head(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + 1e-6)


class _DraftWeights(dict[str, torch.Tensor]):
    """Use the packing code as the checkpoint schema, including shared weights."""

    def __init__(
        self,
        weights: dict[str, torch.Tensor],
        device: torch.device,
        tp_size: int = 1,
        tp_rank: int = 0,
    ):
        super().__init__()
        self.pending = weights.copy()
        self.device = device
        self.tp_size = tp_size
        self.tp_rank = tp_rank

    def _take(self, name: str) -> torch.Tensor:
        if name not in self.pending:
            raise ValueError(f"Missing DSpine2 checkpoint weight: {name}")
        return self.pending.pop(name)

    def __missing__(self, name: str) -> torch.Tensor:
        self[name] = self._take(name).to(self.device)
        return self[name]

    def shard(
        self, name: str, *, dim: int = 0, widths: tuple[int, ...] = (), kv: bool = False
    ) -> torch.Tensor:
        """Copy local sections straight from the checkpoint into the TP shard."""
        weight = self._take(name)
        # QSA has two KV heads. Ranks sharing a head load the same shard.
        size = min(2, self.tp_size) if kv else self.tp_size
        rank = self.tp_rank // (self.tp_size // size)
        widths = widths or (weight.size(dim),)
        if sum(widths) != weight.size(dim) or any(w % size for w in widths):
            raise ValueError(
                f"Invalid TP partition for {name}: {widths} across {size} ranks"
            )
        if size == 1:
            return weight.to(self.device).contiguous()
        shape = list(weight.shape)
        shape[dim] //= size
        out = weight.new_empty(shape, device=self.device)
        loader = mamba_v2_sharded_weight_loader([(w, 0, 0) for w in widths], size, rank)
        loader(out.movedim(dim, 0), weight.movedim(dim, 0))
        return out

    def check_complete(self) -> None:
        if self.pending:
            raise ValueError(
                f"Unexpected DSpine2 checkpoint weights: {sorted(self.pending)}"
            )


class Qwen4DSpine2DraftModel(nn.Module):
    """Draft-only model for `tencent/Qwen4-35B-A3B-DSpine2-b8`."""

    speculator_config_class = DSpine2SpeculatorConfig
    hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={"model.": ""})

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.prefix = prefix
        assert vllm_config.speculative_config is not None
        self.draft_model_config = vllm_config.speculative_config.draft_model_config
        assert self.draft_model_config is not None
        self.hf_config = self.draft_model_config.hf_config
        self.block_size = self.speculator_config_class.block_size
        self.num_proposals = self.block_size - 1
        self.hidden_size = self.hf_config.hidden_size
        self.vocab_size = self.hf_config.vocab_size
        self.eps = float(getattr(self.hf_config, "rms_norm_eps", 1e-6))
        self.rope_theta = float(getattr(self.hf_config, "rope_theta", 10_000_000.0))
        self._raw_state: dict[str, torch.Tensor] = {}
        self._packed = False

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        raw: dict[str, torch.Tensor] = {}
        for name, tensor in self.hf_to_vllm_mapper.apply(weights):
            if name in raw:
                raise ValueError(f"Duplicate DSpine2 checkpoint weight: {name}")
            raw[name] = tensor.detach()
        self._raw_state = raw
        return set(raw)

    def _validate_codebook(self, raw: dict[str, torch.Tensor]) -> None:
        core_ids = raw["bridge.core_ids"]
        # The latest checkpoint replaces the cluster/router codebook with a
        # minimal top-M spine. It retains only the 8K core vocabulary.
        if "bridge.cluster_token_ids" not in raw.pending:
            if core_ids.dtype != torch.int64 or core_ids.shape != (8192,):
                raise ValueError("DSpine2 bridge.core_ids must be int64[8192].")
            if (core_ids < 0).any() or (core_ids >= self.vocab_size).any():
                raise ValueError("DSpine2 core token ID outside target vocabulary.")
            if torch.unique(core_ids).numel() != 8192:
                raise ValueError(
                    "DSpine2 bridge.core_ids must contain 8192 unique IDs."
                )
            return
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
        for name in ("bridge.centroids_raw", "bridge.centroids_unit"):
            if raw[name].shape != (1024, self.hidden_size):
                raise ValueError(f"DSpine2 {name} has an invalid shape.")
            if not torch.isfinite(raw[name]).all():
                raise ValueError(f"DSpine2 {name} contains non-finite values.")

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
        if 16 % tp_size:
            raise ValueError(
                "DSpine2 requires TP size to divide 16 QSA/GDN K heads and "
                f"32 GDN V heads, got {tp_size}."
            )
        expected = (self.vocab_size, self.hidden_size)
        for name, weight in (("embedding", embed_weight), ("lm_head", lm_head_weight)):
            if weight.shape != expected:
                raise ValueError(
                    f"Target {name} expected {expected}, got {tuple(weight.shape)}."
                )
        if not self._raw_state:
            raise RuntimeError("DSpine2 draft weights were not loaded.")
        raw = _DraftWeights(self._raw_state, device, tp_size, tp_rank)
        self.new_schema = "bridge.cluster_token_ids" not in self._raw_state
        shard = raw.shard
        self._validate_codebook(raw)

        def bf16(name: str) -> torch.Tensor:
            return raw[name].to(torch.bfloat16).contiguous()

        def packed(prefix: str, *projections: str) -> torch.Tensor:
            return torch.cat([bf16(f"{prefix}.{proj}.weight") for proj in projections])

        self.tp_size = tp_size
        self.local_q_heads = self.local_k_heads = 16 // tp_size
        self.local_kv_heads = max(1, 2 // tp_size)
        self.group_size = self.local_q_heads // self.local_kv_heads
        self.local_v_heads = 32 // tp_size

        self.embed_w = embed_weight.to(device, torch.bfloat16).contiguous()
        self.lm_head_w = lm_head_weight.to(device, torch.bfloat16).contiguous()

        core_ids = raw["bridge.core_ids"]
        self.emb_core = self.embed_w.index_select(0, core_ids)
        self.lm_head_core = self.lm_head_w.index_select(0, core_ids)
        self.new_schema = "bridge.cluster_token_ids" not in self._raw_state
        self.cluster_token_ids = (
            raw["bridge.cluster_token_ids"] if not self.new_schema else None
        )
        self.cluster_is_novel = (
            raw["bridge.cluster_is_novel"].bool() if not self.new_schema else None
        )

        def scaled(name: str, scale: torch.Tensor) -> torch.Tensor:
            return (raw[name].float() * scale.float()).bfloat16().contiguous()

        self.aux_norm_w5 = torch.stack(
            [bf16(f"aux_fusion.norms.{i}.weight") for i in range(5)]
        )
        self.aux_down_w = bf16("aux_fusion.down.weight")
        self.aux_up_w = bf16("aux_fusion.up.weight")
        self.mtp_ew = bf16("mtp_slot0.enorm.weight")
        self.mtp_hw = bf16("mtp_slot0.hnorm.weight")
        self.mtp_eh_w = scaled(
            "mtp_slot0.eh_proj.weight", raw["mtp_slot0.gate"][:, None]
        )
        self.si_ew = bf16("slot_init.enorm.weight")
        self.si_hw = bf16("slot_init.hnorm.weight")
        self.si_down_w = bf16("slot_init.down.weight")
        self.si_up = bf16("slot_init.up")
        self.si_embed = bf16("slot_init.slot_embed")
        self.ctx_proj_w = bf16("context_proj.weight")
        self.ctx_norm_w = bf16("context_norm.weight")
        probs_5x6 = F.softmax(raw["layer_fusion_weights"].float(), dim=-1)
        self.probs_5x6_t = probs_5x6.t().to(torch.bfloat16).contiguous()
        self.w_ctx_inject_5_t = torch.stack(
            [
                scaled(
                    f"layers.{i}.ctx_inject_proj.weight",
                    raw[f"layers.{i}.ctx_inject_gate"][:, None],
                ).t()
                for i in range(5)
            ]
        )
        frequencies = torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64
        self.rope_inv_freq = 1.0 / (self.rope_theta**frequencies)

        self.layers: list[dict[str, Any]] = []
        for li in range(5):
            p = f"layers.{li}"
            qp = f"{p}.qsa_reader"
            wq = shard(f"{qp}.q_proj.weight")
            wk = shard(f"{qp}.k_proj.weight", kv=True)
            wv = shard(f"{qp}.v_proj.weight", kv=True)
            q_scale = shard(f"{qp}.q_scale").view(self.local_q_heads, 256)

            gdn: dict[str, Any] | None = None
            mode = self.speculator_config_class.gdn_modes[li]
            target_lid = self.speculator_config_class.gdn_layer_map[li]
            if mode != "none" and target_lid is not None:
                gp = f"{p}.gdn_reader"
                cp = f"{p}.clsm_gate"
                gq = shard(f"{gp}.q_proj.weight")
                gz = shard(f"{gp}.in_proj_z.weight")
                conv_q = shard(f"{gp}.conv_q_weight").bfloat16()
                if self.new_schema:
                    gdn = {
                        "mode": mode,
                        "target_lid": target_lid,
                        "static_gate": True,
                        "w_q": gq,
                        "norm_w": bf16(f"{gp}.norm.weight"),
                        "out_proj": (
                            shard(f"{gp}.out_proj.weight", dim=1)
                            * bf16(f"{cp}.base_scale").float()[:, None]
                        ).to(torch.bfloat16),
                    }
                else:
                    gdn = {
                        "mode": mode,
                        "target_lid": target_lid,
                        "w_q": gq,
                        "norm_w": bf16(f"{gp}.norm.weight"),
                        "out_proj": shard(f"{gp}.out_proj.weight", dim=1),
                        "gate_base_scale": raw[f"{cp}.base_scale"].float(),
                        "gate_h_down_w": bf16(f"{cp}.h_down.weight"),
                        "gate_s_down_w": shard(
                            f"{cp}.s_down.weight", dim=1, widths=(16, 16)
                        ).float(),
                        "gate_s_down_b": raw[f"{cp}.s_down.bias"].float(),
                        "gate_up_w": bf16(f"{cp}.gate_up.weight"),
                    }
                if mode == "readonly":
                    gdn["w_z"] = gz
                    gdn["conv_w"] = conv_q
                else:
                    # K and V have 16 and 32 heads respectively, each 128 wide.
                    widths = (16 * 128, 32 * 128)
                    gkv = shard(f"{gp}.kv_proj.weight", widths=widths)
                    ga = shard(f"{gp}.in_proj_a.weight")
                    gb = shard(f"{gp}.in_proj_b.weight")
                    gdn["w_kvzab"] = torch.cat((gkv, gz, ga, gb))
                    gdn["w_qkv_bnd"] = torch.cat((gq, gkv))
                    ckv = shard(f"{gp}.conv_kv_weight", widths=widths)
                    gdn["conv_w"] = torch.cat((conv_q, ckv.bfloat16()))
                    gdn["dt_bias"] = shard(f"{gp}.dt_bias").float()
                    gdn["A_log"] = shard(f"{gp}.A_log").float()

            self.layers.append(
                {
                    "qsa_lid": self.speculator_config_class.qsa_layers[li],
                    "in_norm_w": bf16(f"{p}.input_layernorm.weight"),
                    "post_norm_w": bf16(f"{p}.post_attention_layernorm.weight"),
                    # FP32 bases keep the DFlash2 tensor fallback in FP32.
                    "attn_conv_base": bf16(f"{p}.attn_conv.base_kernel").float(),
                    "attn_conv_proj": bf16(f"{p}.attn_conv.kernel_projection.weight"),
                    "mlp_conv_base": bf16(f"{p}.mlp_conv.base_kernel").float(),
                    "mlp_conv_proj": bf16(f"{p}.mlp_conv.kernel_projection.weight"),
                    "qsa_w_qkv": torch.cat((wq, wk, wv)),
                    "qsa_o_proj": shard(f"{qp}.o_proj.weight", dim=1),
                    "qsa_q_norm_1p": 1 + raw[f"{qp}.q_norm.weight"].float(),
                    "qsa_k_norm_1p": 1 + raw[f"{qp}.k_norm.weight"].float(),
                    "qsa_q_scale_1p": 1 + q_scale.float(),
                    "qsa_sink": shard(f"{qp}.sink_logits").float(),
                    "qsa_oadapt_down": bf16(f"{qp}.o_adapt_down.weight"),
                    "qsa_oadapt_up": bf16(f"{qp}.o_adapt_up.weight"),
                    "gdn": gdn,
                    "mlp_w_gu": packed(f"{p}.mlp", "gate_proj", "up_proj"),
                    "mlp_down": bf16(f"{p}.mlp.down_proj.weight"),
                }
            )
        self.final_norm_w = bf16("norm.weight")

        positions = torch.arange(self.num_proposals, device=device)
        dist = (positions[:, None] - positions).clamp_min(0).float()

        def alibi(heads: int) -> torch.Tensor:
            slopes = [-0.25 * 2 ** (i / (heads - 1)) for i in range(heads)]
            return (
                torch.tensor(slopes, device=device, dtype=torch.float32)[:, None, None]
                * dist
            )

        self.qsp_alibi = alibi(8)

        def scaled_hop(proj: str, scales: str, hop: int) -> torch.Tensor:
            return scaled(f"bridge.{proj}.{hop}.weight", raw[f"bridge.{scales}"][hop])

        self.qsp_hops: list[dict[str, Any]] = []
        cfg_dspine = getattr(self.hf_config, "dspine2_config", {}) or {}
        self.qsp_hop_layers = tuple(
            cfg_dspine.get("qsp_hop_layers", [0, 1, 2, 3])
        )
        if self.new_schema:
            shared_q = bf16("bridge.pfx_q.weight")
            shared_kv = torch.cat(
                (bf16("bridge.pfx_k.weight"), bf16("bridge.pfx_v.weight")), dim=0
            )
            for hop in range(len(self.qsp_hop_layers)):
                read_up = (
                    (
                        raw[f"bridge.read_up.{hop}.weight"].float()
                        * raw["bridge.read_res_scales"][hop].float()
                    )
                    .bfloat16()
                    .contiguous()
                )
                self.qsp_hops.append(
                    {
                        "read_norm_w": bf16(f"bridge.read_norms.{hop}.weight"),
                        "w_read_gd": torch.cat(
                            (
                                bf16(f"bridge.read_gate.{hop}.weight"),
                                bf16(f"bridge.read_down.{hop}.weight"),
                            )
                        ),
                        "read_up_w": read_up,
                        "beta": 0.5
                        + 11.5 * torch.sigmoid(raw["bridge.raw_inv_temp"][hop].float()),
                        "emb_norm_w": bf16(f"bridge.emb_norms.{hop}.weight"),
                        "state_norm_w": bf16(f"bridge.state_norms.{hop}.weight"),
                        "w_q_spine": shared_q,
                        "w_kv_spine": shared_kv,
                        "write_proj": bf16(f"bridge.write_projs.{hop}.weight"),
                        "write_scale": raw["bridge.write_scales"][hop].float(),
                    }
                )
        else:
            for hop in range(4):
                # Each hop combines shared projections with hop-specific weights.
                rgd = packed("bridge", f"read_gate.{hop}", f"read_down.{hop}")
                hn = packed("bridge", "pfx_q", "gate_q", f"ctx_mods.{hop}")
                en = packed(
                    "bridge",
                    "pfx_k",
                    "pfx_v",
                    "adj_v",
                    "gate_e",
                    f"steer_e_projs.{hop}",
                )
                beta = 0.5 + 11.5 * raw["bridge.raw_inv_temp"][hop].float().sigmoid()
                self.qsp_hops.append(
                    {
                        "read_norm_w": bf16(f"bridge.read_norms.{hop}.weight"),
                        "w_read_gd": rgd,
                        "read_up_w": scaled_hop("read_up", "read_res_scales", hop),
                        "router_w": bf16(f"bridge.cluster_routers.{hop}.weight"),
                        "beta": beta,
                        "emb_norm_w": bf16(f"bridge.emb_norms.{hop}.weight"),
                        "state_norm_w": bf16(f"bridge.state_norms.{hop}.weight"),
                        "w_hn_all": hn,
                        "w_en_all": en,
                        "gate_bias": raw["bridge.gate_biases"][hop]
                        .float()
                        .contiguous(),
                        "rec_bias": raw["bridge.rec_gate_biases"][max(0, hop - 1)]
                        .float()
                        .contiguous(),
                        "write_proj": bf16(f"bridge.write_projs.{hop}.weight"),
                        "write_scale": raw["bridge.write_scales"][hop].float(),
                        "steer_out": scaled_hop("steer_out_projs", "steer_scales", hop),
                    }
                )
        self.innov_norm_w = (
            bf16("bridge.innov_norm.weight") if not self.new_schema else None
        )
        self.spine_norm_w = (
            bf16("bridge.spine_norm.weight") if not self.new_schema else None
        )
        self.innov_down_w = (
            bf16("bridge.innov_down.weight") if not self.new_schema else None
        )
        self.innov_up_w = (
            bf16("bridge.innov_up.weight") if not self.new_schema else None
        )

        self.tail_hn_w = bf16("tail_corrector.h_norm.weight")
        self.tail_en_w = bf16("tail_corrector.embed_norm.weight")
        self.tail_ln_w = (
            bf16("tail_corrector.lm_norm.weight") if not self.new_schema else None
        )
        self.tail_w_gu = packed("tail_corrector", "gate_proj", "up_proj")
        self.tail_down_w = bf16("tail_corrector.down_proj.weight")
        self.tail_pfx_norm_w = (
            bf16("tail_corrector.pfx_norm.weight") if not self.new_schema else None
        )
        self.tail_w_qkv = (
            packed("tail_corrector", "pfx_q", "pfx_k", "pfx_v")
            if not self.new_schema
            else None
        )
        self.tail_pfx_o_w = (
            bf16("tail_corrector.pfx_o.weight") if not self.new_schema else None
        )
        self.tail_alibi = alibi(16) if not self.new_schema else None

        raw.check_complete()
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

        w_qkv = lp["qsa_w_qkv"]
        if q_steer is None:
            q_src, kv_src = F.linear(hn_conv, w_qkv).split((q_cols, kv_cols), dim=-1)
        else:
            w_q, w_kv = w_qkv.split((q_cols, kv_cols))
            q_src = F.linear(hn_conv + q_steer, w_q)
            kv_src = F.linear(hn_conv + 0.5 * q_steer, w_kv)

        q_raw = q_src.reshape(n_rows, n_qh, 512)
        q_vec_raw = q_raw[..., :256].float()
        gate = q_raw[..., 256:].to(torch.bfloat16)
        # Projection rows are [K0, K1, ..., V0, V1, ...].
        k_vec_raw, v_blk = kv_src.reshape(n_rows, 2, n_kvh, 256).unbind(1)

        q_norm = _rmsnorm(q_vec_raw, lp["qsa_q_norm_1p"], self.eps).to(torch.bfloat16)
        k_norm = _rmsnorm(k_vec_raw, lp["qsa_k_norm_1p"], self.eps).to(torch.bfloat16)

        positions = (
            anc_pos[:, None] + torch.arange(bsz, device=anc_pos.device)
        ).reshape(n_rows)
        # QSA rotates only the first 64 channels of each 256-wide head.
        angles = positions.float()[:, None] * self.rope_inv_freq
        cos, sin = angles.cos(), angles.sin()
        for states in (q_norm, k_norm):
            states[..., :64] = ApplyRotaryEmb.forward_static(
                states[..., :64], cos, sin, enable_fp32_compute=True
            )
        q = (q_norm.float() * lp["qsa_q_scale_1p"][None]).to(torch.bfloat16)
        q = q.reshape(c, bsz, n_kvh, g_per_kv, 256).float()
        k_blk = k_norm.reshape(c, bsz, n_kvh, 256).float()
        v_blk = v_blk.reshape(c, bsz, n_kvh, 256).float()
        gate = gate.reshape(c, bsz, n_qh, 256)

        qsa_lid = lp["qsa_lid"]
        sel_positions = qsa_sel_positions[qsa_lid]
        sel_counts = qsa_sel_counts[qsa_lid]
        k_hist, v_hist = qsa_kv_reader(qsa_lid, sel_positions, sel_counts)
        k_hist, v_hist = k_hist.float(), v_hist.float()
        columns = torch.arange(k_hist.shape[1], device=q.device)
        padding = columns >= sel_counts[:, None, None, None, None]
        sink = lp["qsa_sink"].float()

        def attend(
            query: torch.Tensor,
            keys: torch.Tensor,
            values: torch.Tensor,
            mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            scores = torch.einsum("cshgd,ckhd->cshgk", query, keys) * 0.0625
            if mask is not None:
                scores.masked_fill_(mask, -torch.inf)
            lse = scores.logsumexp(-1)
            # A fully masked prefix has zero mass and no softmax distribution.
            probs = scores.softmax(-1).masked_fill_(lse.isneginf()[..., None], 0)
            output = torch.einsum("cshgk,ckhd->cshgd", probs, values)
            return output.flatten(2, 3), lse.flatten(2, 3)

        history, pre = attend(q, k_hist, v_hist, padding)
        causal = torch.arange(bsz, device=q.device).view(1, 1, 1, 1, bsz) > (
            torch.arange(bsz, device=q.device).view(1, bsz, 1, 1, 1)
        )
        local, block = attend(q, k_blk, v_blk, causal)
        kv = torch.logaddexp(pre, block)
        total = torch.logaddexp(kv, sink)
        mixed = (pre - total).exp()[..., None] * history + (block - total).exp()[
            ..., None
        ] * local
        out = (mixed * gate.float().sigmoid()).bfloat16()
        ao = F.linear(out.flatten(2), lp["qsa_o_proj"])
        stats = torch.cat(((sink - kv).sigmoid(), (0.1 * kv).tanh()), dim=-1)
        return ao, stats.flatten(0, 1)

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
        c, bsz, _ = hn_conv.shape
        n_hk = self.local_k_heads
        n_hv = self.local_v_heads
        k_dim = n_hk * 128
        v_dim = n_hv * 128
        mode = gd["mode"]

        q_in = hn_conv if q_steer is None else hn_conv + q_steer
        q = F.linear(q_in, gd["w_q"])
        k = v = decay = beta = None
        if mode == "readonly":
            z = F.linear(hn_conv, gd["w_z"])
        else:
            kv, z, a, b = F.linear(hn_conv, gd["w_kvzab"]).split(
                (k_dim + v_dim, v_dim, n_hv, n_hv), dim=-1
            )
            q = torch.cat((q, kv), dim=-1)
            decay = -gd["A_log"].exp() * F.softplus(a.float() + gd["dt_bias"])
            beta = b.float().sigmoid()

        # Convolve all projected channels once, before sharing each Q/K head
        # between two V heads. The three boundary rows are read-only.
        projected = _gdn_conv(q, qkv_bnd, bnd_valid, gd["conv_w"])
        q = _normalize_head(projected[..., :k_dim].unflatten(-1, (n_hk, 128)))
        if mode != "readonly":
            k = _normalize_head(
                projected[..., k_dim : 2 * k_dim].unflatten(-1, (n_hk, 128))
            )
            v = projected[..., 2 * k_dim :].unflatten(-1, (n_hv, 128))
        z = z.unflatten(-1, (n_hv, 128))

        # Batch all V heads on the leading head dimension. Each Q/K head is
        # shared by two V heads, matching the checkpoint's grouping.
        q_vec = q.repeat_interleave(2, dim=2).permute(0, 2, 1, 3).contiguous()
        state = None
        r_q = torch.zeros_like(q_vec)
        if ssm_pool is not None:
            safe_slot = state_slot.clamp_min(0).long()
            state = ssm_pool[safe_slot].float()
            state_valid = valid_prev & (state_slot > 0)
            state = torch.where(state_valid[:, None, None, None], state, 0.0)
            r_q = torch.einsum("chsk,chvk->chsv", q_vec, state)

        scale = 128.0**-0.5
        if mode == "readonly":
            o_s = r_q * scale
        else:
            assert k is not None and v is not None
            assert decay is not None and beta is not None
            k_vec = k.repeat_interleave(2, dim=2).permute(0, 2, 1, 3).contiguous()
            v_vec = v.permute(0, 2, 1, 3).contiguous()
            decay_h = decay.permute(0, 2, 1)
            beta_s = beta.permute(0, 2, 1)
            r_k = (
                torch.einsum("chsk,chvk->chsv", k_vec, state)
                if state is not None
                else torch.zeros_like(k_vec)
            )
            cg = decay_h.cumsum(dim=2)
            exp_cg = torch.exp(cg)
            eye = torch.eye(bsz, device=hn_conv.device, dtype=torch.float32).view(
                1, 1, bsz, bsz
            )
            pd = (cg[:, :, :, None] - cg[:, :, None, :]).exp().tril(-1)
            kkT = torch.einsum("chik,chjk->chij", k_vec, k_vec)
            qkT = torch.einsum("chik,chjk->chij", q_vec * scale, k_vec)
            L_mat = kkT * beta_s[:, :, :, None] * pd
            L2 = L_mat @ L_mat
            L4 = L2 @ L2
            inv_ut = (eye - L_mat) @ (eye + L2) @ (eye + L4)
            rhs = (v_vec - r_k * exp_cg[:, :, :, None]) * beta_s[:, :, :, None]
            delta = inv_ut @ rhs
            qk_mat = qkT * (pd + eye)
            intra = qk_mat @ delta
            o_s = (r_q * scale) * exp_cg[:, :, :, None] + intra

        z_h = z.permute(0, 2, 1, 3)
        out = RMSNormGated.forward_static(
            o_s,
            z_h,
            gd["norm_w"],
            self.eps,
            torch.bfloat16,
            activation="sigmoid",
        )
        return F.linear(out.permute(0, 2, 1, 3).flatten(-2), gd["out_proj"])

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
        sender = hq_n.reshape(n_snd, hidden)
        h_q = sender + _mlp(sender, hv["w_read_gd"], hv["read_up_w"])

        core = F.linear(h_q, self.lm_head_core)
        clusters = F.linear(h_q, hv["router_w"]).topk(2).indices
        ids = self.cluster_token_ids[clusters].flatten(1).clamp_min(0).long()
        novel = self.cluster_is_novel[clusters].flatten(1)
        dynamic = _candidate_logits(h_q[:, None], self.lm_head_w, ids).squeeze(1)
        dynamic.masked_fill_(~novel, -1.0e9)

        logits = torch.cat((core.float(), dynamic), dim=-1) * hv["beta"]
        probs = logits.softmax(-1).bfloat16().float()
        p_core, p_dyn = probs.split((core.size(-1), ids.size(-1)), dim=-1)
        pred = p_core @ self.emb_core.float()
        pred += torch.einsum("nk,nkh->nh", p_dyn, self.embed_w[ids].float())
        e_in = torch.cat(
            (raw_e_a[:, None], pred.view(c, snd, hidden).bfloat16()), dim=1
        )

        en_all = F.linear(_rmsnorm(e_in, hv["emb_norm_w"], self.eps), hv["w_en_all"])
        hn_all = F.linear(_rmsnorm(h, hv["state_norm_w"], self.eps), hv["w_hn_all"])

        q, gate_q, context = hn_all.float().chunk(3, dim=-1)
        k, v, adjacent, gate_e, steer = en_all.chunk(5, dim=-1)
        q = q.view(c, bsz, 8, 64)
        k = k.float().view_as(q)
        v = v.float().view_as(q)

        # Keep Tencent's online softmax order, batching all queries that
        # can see each successive key. No future key enters the accumulator.
        agg = torch.zeros_like(q)
        maximum = q.new_full((c, bsz, 8), -1.0e30)
        denom = torch.zeros_like(maximum)
        for j in range(bsz):
            score = (q[:, j:] * k[:, j : j + 1]).sum(-1) * 0.125
            score += self.qsp_alibi[:, j:, j].T
            prev = maximum[:, j:]
            new = torch.maximum(prev, score)
            scale, prob = (prev - new).exp(), (score - new).exp()
            agg[:, j:] = (
                agg[:, j:] * scale[..., None] + prob[..., None] * v[:, j : j + 1]
            )
            denom[:, j:] = denom[:, j:] * scale + prob
            maximum[:, j:] = new
        prefix = (agg / denom[..., None]).flatten(-2)
        gate = torch.sigmoid(gate_q + gate_e.float() + hv["gate_bias"])
        u_next = gate * (prefix + adjacent.float())
        if hop > 0:
            assert u_prev is not None
            u_next = hv["rec_bias"].sigmoid() * u_prev + u_next
        u_mod = (u_next * (1.0 + context.tanh())).bfloat16()
        steer_in = torch.cat((steer, u_next.bfloat16()), dim=-1)
        wproj = F.linear(u_mod, hv["write_proj"])
        rms = AdjacentCausalInjection.rms(h, min_variance=1e-30)
        h_wb = (h.float() + rms * hv["write_scale"] * wproj.float()).to(torch.bfloat16)
        q_steer = F.linear(steer_in, hv["steer_out"])
        return h_wb, e_in, u_next, q_steer

    def _qsp_hop_minimal(
        self,
        hop: int,
        h: torch.Tensor,
        raw_e_a: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        """Reference PyTorch form of the new two-hop top-M QSP spine."""
        hv = self.qsp_hops[hop]
        c, bsz, hidden = h.shape
        sender = _rmsnorm(h[:, :-1], hv["read_norm_w"], self.eps)
        read = sender + _mlp(sender, hv["w_read_gd"], hv["read_up_w"])
        logits = F.linear(read.reshape(-1, hidden), self.lm_head_core)
        top = logits.topk(self.speculator_config_class.qsp_top_m, dim=-1).indices
        vals = logits.gather(1, top).float()
        weights = torch.exp(
            (vals - vals.max(dim=-1, keepdim=True).values) * hv["beta"]
        )
        probs = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        probs = probs.bfloat16().float()
        pred = (
            torch.einsum("nm,nmh->nh", probs, self.emb_core[top].float())
            .to(torch.bfloat16)
            .view(c, bsz - 1, hidden)
        )
        e_in = torch.cat((raw_e_a[:, None], pred), dim=1)
        q = F.linear(_rmsnorm(h, hv["state_norm_w"], self.eps), hv["w_q_spine"])
        kv = F.linear(_rmsnorm(e_in, hv["emb_norm_w"], self.eps), hv["w_kv_spine"])
        q = q.view(c, bsz, 8, 64).float().transpose(1, 2)
        k, v = kv.chunk(2, dim=-1)
        k = k.view(c, bsz, 8, 64).float().transpose(1, 2)
        v = v.view(c, bsz, 8, 64).float().transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) * (64.0**-0.5)
        scores = scores + self.qsp_alibi[None]
        causal = torch.ones(bsz, bsz, device=h.device, dtype=torch.bool).tril()
        u = torch.softmax(scores.masked_fill(~causal, -torch.inf), dim=-1)
        u = torch.matmul(u, v).transpose(1, 2).reshape(c, bsz, 512)
        delta = F.linear(u.to(torch.bfloat16), hv["write_proj"])
        rms = AdjacentCausalInjection.rms(h, min_variance=1e-30)
        return (
            (h.float() + rms * hv["write_scale"] * delta.float()).to(torch.bfloat16),
            e_in,
            u,
            None,
        )

    def _candidate_scores(
        self, x: torch.Tensor, cids: torch.Tensor
    ) -> torch.Tensor:
        if not x.is_cuda or x.shape[-1] != 2048:
            return _candidate_logits(x[:, None], self.lm_head_w, cids).squeeze(1)
        rows, k_cand = cids.shape
        scores = torch.empty(
            (rows, k_cand), device=x.device, dtype=torch.float32
        )
        block_k = 8
        _candidate_dot_bf16_kernel[(rows, triton.cdiv(k_cand, block_k))](
            x,
            self.lm_head_w,
            cids,
            scores,
            k_cand,
            x.stride(0),
            cids.stride(0),
            scores.stride(0),
            DIM=2048,
            BLOCK_K=block_k,
            BLOCK_D=256,
            num_warps=4,
        )
        return scores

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
        h_mtp = torch.where(valid_prev[:, None], h_mtp, 0.0)
        h_si = torch.where(valid_prev[:, None], h_si, 0.0)
        mtp_delta = F.linear(torch.cat((mtp_e, h_mtp), dim=-1), self.mtp_eh_w)
        si_lat = F.silu(
            F.linear(torch.cat((si_e, h_si), dim=-1), self.si_down_w).float()
        ).to(torch.bfloat16)
        tail_delta = (
            torch.bmm(si_lat.view(c, 6, 512).transpose(0, 1), self.si_up)
            .transpose(0, 1)
            .contiguous()
        )

        anc_rms = AdjacentCausalInjection.rms(raw_e_a, min_variance=1e-6)
        taps6 = torch.cat((aux_prev, h_prev[:, None]), dim=1)
        taps6 = taps6 * valid_prev[:, None, None]
        base_ctx = F.linear(taps6.reshape(c, 6 * hidden), self.ctx_proj_w)
        res_ctx_5 = torch.matmul(taps6.permute(0, 2, 1), self.probs_5x6_t).permute(
            2, 0, 1
        )
        raw_ctx_5 = (base_ctx.unsqueeze(0) + res_ctx_5).contiguous().view(5 * c, hidden)
        ctx5_n = _rmsnorm(raw_ctx_5, self.ctx_norm_w, eps).view(5, c, hidden)
        all_ctx_deltas = torch.bmm(ctx5_n, self.w_ctx_inject_5_t)

        anchor = torch.where(valid_prev[:, None], raw_e_a + mtp_delta, raw_e_a)
        slot_emb = self.si_embed.float()
        slots = torch.where(
            valid_prev[:, None, None], slot_emb + tail_delta.float(), slot_emb
        )
        tail = (anc_rms[:, None] * slots).bfloat16()
        h = torch.cat((anchor[:, None], tail), dim=1)

        q_steer = u_spine = e_in_last = None
        for li, lp in enumerate(self.layers):
            h = torch.where(
                valid_prev[:, None, None], h + all_ctx_deltas[li, :, None], h
            )
            hn = _rmsnorm(h, lp["in_norm_w"], eps)
            ak = F.linear(hn, lp["attn_conv_proj"])
            hn_conv = _sublayer_conv(hn, ak, lp["attn_conv_base"], 0)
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
                if gd.get("static_gate", False):
                    if self.tp_size > 1:
                        merged = tensor_model_parallel_all_reduce(
                            torch.cat(
                                (
                                    ao.view(n_rows, hidden).float(),
                                    go.view(n_rows, hidden).float(),
                                ),
                                dim=1,
                            )
                        )
                        ao, go = merged.split((hidden, hidden), dim=1)
                        ao = ao.bfloat16().view(c, bsz, hidden)
                        go = go.bfloat16().view(c, bsz, hidden)
                    ao = (ao + go).to(torch.bfloat16)
                else:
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
                F.silu(F.linear(ao, lp["qsa_oadapt_down"])), lp["qsa_oadapt_up"]
            )
            if gd is not None and not gd.get("static_gate", False):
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

            h = h + _sublayer_conv(ao, ak, lp["attn_conv_base"], 1)
            hn = _rmsnorm(h, lp["post_norm_w"], eps)
            mk = F.linear(hn, lp["mlp_conv_proj"])
            hn_conv = _sublayer_conv(hn, mk, lp["mlp_conv_base"], 0)
            mo = _mlp(hn_conv, lp["mlp_w_gu"], lp["mlp_down"])
            h = h + _sublayer_conv(mo, mk, lp["mlp_conv_base"], 1)
            if self.new_schema:
                if li in self.qsp_hop_layers:
                    h, e_in_last, u_spine, q_steer = self._qsp_hop_minimal(
                        self.qsp_hop_layers.index(li), h, raw_e_a
                    )
            elif li < len(self.qsp_hops):
                h, e_in_last, u_spine, q_steer = self._qsp_hop(li, h, raw_e_a, u_spine)

        h_raw = _rmsnorm(h, self.final_norm_w, eps)
        p1_logits = F.linear(h_raw.reshape(n_rows, hidden), self.lm_head_w)
        k = self.speculator_config_class.pass1_topk
        p1_cand_ids = self._fast_vocab_topk(p1_logits, k).view(c, bsz, k)

        # Greedy CausalTailCorrector walk.
        cur_tok = anc_tok.long()
        out_toks = torch.empty((c, bsz), device=anc_tok.device, dtype=torch.int64)
        if self.new_schema:
            assert e_in_last is not None
            hn_pre = _rmsnorm(h_raw, self.tail_hn_w, eps)
            for s in range(bsz):
                e = self.embed_w[cur_tok]
                en = _rmsnorm(e, self.tail_en_w, eps)
                cat = torch.cat((hn_pre[:, s], en), dim=-1)
                delta = _mlp(cat, self.tail_w_gu, self.tail_down_w)
                x = (h_raw[:, s] + delta).bfloat16()
                cids = p1_cand_ids[:, s].long()
                scores = self._candidate_scores(x, cids)
                cur_tok = cids.gather(1, scores.argmax(-1, keepdim=True)).squeeze(1)
                out_toks[:, s] = cur_tok
            return out_toks, p1_cand_ids
        # The legacy checkpoint runs four QSP hops before the tail.
        assert e_in_last is not None and u_spine is not None
        k_tail = torch.empty(
            (c, 16, bsz, 128), device=anc_tok.device, dtype=torch.float32
        )
        v_tail = torch.empty_like(k_tail)
        spine = _rmsnorm(u_spine.bfloat16(), self.spine_norm_w, eps)
        for s in range(bsz):
            e, w = self.embed_w[cur_tok], self.lm_head_w[cur_tok]
            diff = _rmsnorm(e - e_in_last[:, s], self.innov_norm_w, eps)
            innov = torch.cat((diff, spine[:, s]), dim=-1)
            in_lat = F.silu(F.linear(innov, self.innov_down_w).float()).bfloat16()
            h_base = h_raw[:, s] + F.linear(in_lat, self.innov_up_w)
            cat = torch.cat(
                (
                    _rmsnorm(h_base, self.tail_hn_w, eps),
                    _rmsnorm(e, self.tail_en_w, eps),
                    _rmsnorm(w, self.tail_ln_w, eps),
                ),
                dim=-1,
            )

            m = h_base + _mlp(cat, self.tail_w_gu, self.tail_down_w)
            mn = _rmsnorm(m, self.tail_pfx_norm_w, eps)
            qkv = F.linear(mn, self.tail_w_qkv).view(c, 3, 16, 128).float()
            q_t, k_t, v_t = qkv.unbind(1)
            k_tail[:, :, s] = k_t
            v_tail[:, :, s] = v_t
            scores = torch.einsum("chd,chjd->chj", q_t, k_tail[:, :, : s + 1]) * (
                128.0**-0.5
            )
            probs = (scores + self.tail_alibi[:, s, : s + 1]).softmax(-1)
            ao_t = (
                torch.einsum("chj,chjd->chd", probs, v_tail[:, :, : s + 1])
                .flatten(1)
                .bfloat16()
            )
            x = m + F.linear(ao_t, self.tail_pfx_o_w)
            cids = p1_cand_ids[:, s].long()
            scores = _candidate_logits(x[:, None], self.lm_head_w, cids)
            cur_tok = cids.gather(1, scores.argmax(-1)).squeeze(1)
            out_toks[:, s] = cur_tok

        return out_toks, p1_cand_ids

    @staticmethod
    def _fast_vocab_topk(logits: torch.Tensor, k_cand: int) -> torch.Tensor:
        """Tencent's interleaved shortlist, with stable ties inside each tile."""
        rows, vocab = logits.shape
        tile = 1024
        tiles = (vocab + tile - 1) // tile
        keep = 6 if k_cand <= 512 else 8 if k_cand <= 1024 else 12
        if k_cand > tiles * keep or not logits.is_cuda:
            return Qwen4DSpine2DraftModel._fast_vocab_topk_torch(
                logits, k_cand, tile, tiles, keep
            )
        stage_v = torch.empty(
            (rows, tiles * keep), device=logits.device, dtype=torch.float32
        )
        stage_i = torch.empty(
            (rows, tiles * keep), device=logits.device, dtype=torch.int32
        )
        _vocab_tile_topk_kernel[(rows, tiles)](
            logits,
            stage_v,
            stage_i,
            vocab,
            logits.stride(0),
            N_TILES=tiles,
            BLOCK_V=tile,
            TOP_T=keep,
            num_warps=4,
        )
        selected = stage_v.topk(k_cand, dim=-1).indices
        return stage_i.gather(1, selected)

    @staticmethod
    def _fast_vocab_topk_torch(
        logits: torch.Tensor,
        k_cand: int,
        tile: int,
        tiles: int,
        keep: int,
    ) -> torch.Tensor:
        rows, vocab = logits.shape
        if k_cand > tiles * keep:
            return logits.topk(k_cand).indices.int()
        out = logits.new_empty((rows, k_cand), dtype=torch.int32)
        for chunk, result in zip(logits.split(16), out.split(16)):
            padded = F.pad(chunk.float(), (0, tiles * tile - vocab), value=-torch.inf)
            blocks = (
                padded.unflatten(1, (tile // 4, tiles, 4)).transpose(1, 2).flatten(2)
            )
            values, lanes = blocks.sort(dim=-1, descending=True, stable=True)
            selected = values[..., :keep].flatten(1).topk(k_cand).indices
            lane = lanes[..., :keep].flatten(1).gather(1, selected)
            ids = (lane // 4 * tiles + selected // keep) * 4 + lane % 4
            result.copy_(ids)
        return out
