# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The launches of one decoder layer: vLLM's modules and tensors in, the kernels'
arguments out (`Launcher`), and `qsa_core`, vLLM's QSA attention up to o_proj's
input.

`Launcher` holds what every launch of a rank shares: scratch, the two barrier slots
they alternate, fold counters, health words, the exchange's mailboxes, and the step
epoch in its tags (a CUDA graph captures the bump)."""

from typing import Any

import torch

from vllm.models.qwen4_exp.amd.specialized_decode.wide import layer as K
from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L
from vllm.models.qwen4_exp.amd.specialized_decode.wide.abi import health_words
from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.grid import (
    FOLD_BASE,
    SLOT_WORDS,
    sync_words,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime import DecodeConfig
from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime.guards import (
    experts_rip,
    gdn_states,
    mxfp4_shuffled,
    router_gate,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import exchange
from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import qsa as qsa_


def _hc_args(hc, prefix: str) -> dict:
    return {
        f"{prefix}_norm": hc.hc_norm.weight,
        f"{prefix}_di": hc.input_mix_weight_down_block_inject.weight,
        f"{prefix}_up": hc.input_mix_weight_up.weight,
    }


def _unused() -> dict:
    """Every ABI argument as 0, the base of a layer's argument set."""
    return dict.fromkeys(K.ABI.names, 0)


class Launcher:
    """Per-rank launch state and the launches of every layer of a step. `health` and
    `epoch`: another launcher's of the same executor, whose steps then count as one."""

    def __init__(
        self,
        model,
        config: DecodeConfig,
        tp: int,
        rank: int,
        group,
        dev,
        health: torch.Tensor | None = None,
        epoch: torch.Tensor | None = None,
    ):
        from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime.peer import (
            PeerBuffer,
        )

        self.model, self.name, self.tp, self.rank = model, config.model, tp, rank
        widths = config.widths
        self.shard = L.shard(tp, config.model)
        # zeroed: the MoE's split-unit marks are compared against step tags
        self.scratch = torch.zeros(
            K.scratch_bytes(self.shard, widths), dtype=torch.uint8, device=dev
        )
        self.x = torch.empty(
            max(widths), self.shard.HIDDEN, dtype=torch.bfloat16, device=dev
        )
        # qsa_front's projections of x: qkv_proj's and index_qk_proj's outputs
        self.qkv = torch.empty(
            max(widths), self.shard.QKV, dtype=torch.bfloat16, device=dev
        )
        self.ixqk = torch.empty(max(widths), qsa_.IX, dtype=torch.bfloat16, device=dev)
        self.sync = torch.zeros(sync_words(), dtype=torch.int32, device=dev)
        if health is None or epoch is None:
            health = torch.zeros(health_words(L.BLOCKS), dtype=torch.int32, device=dev)
            epoch = torch.zeros(4, dtype=torch.int32, device=dev)
        self.health, self.epoch = health, epoch
        # collective: every TP rank builds its executor at the same point
        self.peers = PeerBuffer(
            exchange.mailbox_bytes(self.shard), group, rank, tp, dev
        )
        peer_bytes = self.peers.bytes
        assert peer_bytes is not None
        peer_bytes.zero_()
        self.peer_table = torch.zeros(4, dtype=torch.int64, device=dev)
        self.peer_table[:tp] = self.peers.addresses
        base = self.sync.data_ptr()
        self.slots = (base, base + 4 * SLOT_WORDS)
        self.folds = base + 4 * FOLD_BASE
        self.rip = experts_rip(next(ly.mlp for ly in model.layers))
        self.args = [self._static_args(ly) for ly in model.layers]
        self.launches = sum(
            2 if ly.layer_type != "linear_attention" else 1 for ly in model.layers
        )
        if self.launches % 2:
            raise ValueError(
                f"{self.launches} launches a step: the barrier slots need an even count"
            )

    # the arguments every step of a layer shares (weights; caches at bind)
    def _static_args(self, layer) -> dict:
        a = _unused()
        mlp = layer.mlp
        ex = mlp.experts.routed_experts
        a |= _hc_args(layer.attn_hyper_connection, "a")
        a |= _hc_args(layer.mlp_hyper_connection, "m")
        a |= {
            "scratch": self.scratch,
            "w_gate": router_gate(mlp),
            "w13": ex.w13_weight,
            "w13s": ex.w13_weight_scale,
            "w2": ex.w2_weight,
            "w2s": ex.w2_weight_scale,
            "peers": self.peer_table,
            "rank": self.rank,
            "epoch": self.epoch,
            "layer": layer.layer_idx,
            "folds": self.folds,
            "health": self.health,
        }
        if layer.layer_type == "linear_attention":
            g = layer.linear_attn
            a |= {
                "w_qkvz": g.in_proj_qkvz.weight,
                "w_ba": g.in_proj_ba.weight,
                "w_conv": g.conv1d.weight,
                "a_log": g.A_log,
                "dt_bias": g.dt_bias,
                "gdn_norm": g.norm.weight,
                "w_out": g.out_proj.weight,
            }
            if not self.shard.BF16_GDN:
                a |= {
                    "w_qkvz_s": g.in_proj_qkvz.weight_scale,
                    "w_out_s": g.out_proj.weight_scale,
                }
        else:
            attn = layer.self_attn
            a |= {
                "w_out": attn.o_proj.weight,
                "w_qkv": attn.qkv_proj.weight,
                "w_ix": attn.indexer.index_qk_proj.weight,
                "qkv_out": self.qkv,
                "ix_out": self.ixqk,
            }
        return a

    def bind_caches(self) -> None:
        """The GDN states vLLM just bound, into every GDN layer's arguments: by
        address, since a tensor here would keep the profiling KV cache alive."""
        for layer, a in zip(self.model.layers, self.args):
            if layer.layer_type == "linear_attention":
                conv_state, rstate = gdn_states(layer.linear_attn)
                a |= {
                    "conv_state": conv_state.data_ptr(),
                    "conv_stride": conv_state.stride(0),
                    "ssm": rstate.data_ptr(),
                    "ssm_stride": rstate.stride(0),
                }

    def keys(self, layer, rows: int, stats: bool) -> list:
        """The builds a layer's launches use at `rows` (`stats`: its input
        state came from vLLM)."""
        common: dict[str, Any] = dict(
            tokens=rows,
            tp=self.tp,
            rip=self.rip,
            hc_eps=layer.attn_hyper_connection.config.rms_norm_eps,
            model=self.name,
        )
        if layer.layer_type == "linear_attention":
            g = layer.linear_attn
            return [
                K.LayerBuild(
                    kind="gdn",
                    stats=stats,
                    # None, so False, for bf16 projections
                    qkvz_shuffled=bool(mxfp4_shuffled(g.in_proj_qkvz)),
                    out_shuffled=bool(mxfp4_shuffled(g.out_proj)),
                    gdn_eps=g.norm.eps,
                    **common,
                )
            ]
        return [
            K.LayerBuild(kind="qsa_front", stats=stats, **common),
            K.LayerBuild(kind="qsa_back", **common),
        ]

    def launch(self, key, i: int, seq: int, dynamic: dict) -> int:
        """Launch `key` for layer `i` as the step's launch `seq` (which
        picks its barrier slot); returns the next `seq`."""
        a = self.args[i] | dynamic
        a["sync"] = self.slots[seq % 2]
        a["sync_next"] = self.slots[(seq + 1) % 2]
        K.run(key, a)
        return seq + 1


def qsa_core(attn, x, qkv, ixqk, positions) -> tuple[torch.Tensor, torch.Tensor]:
    """`Qwen4ExpQSAAttention.attend_gated` with qsa_front's projections, `qkv` =
    `attn.qkv_proj(x)` and `ixqk` = `attn.indexer.index_qk_proj(x)` ->
    (attention output, gate), both [rows, heads * head_dim]."""
    n = x.shape[0]
    out = qkv.new_empty(n, attn.num_heads, attn.head_dim)
    gate = torch.empty_like(out)
    attn._run_qsa(
        x, positions, None, None, None, out, qkv=qkv, gate=gate, index_qk=ixqk
    )
    return out.view(n, -1), gate.view(n, -1)
