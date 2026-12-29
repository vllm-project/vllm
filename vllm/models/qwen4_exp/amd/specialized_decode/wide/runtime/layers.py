# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The launches of one decoder layer: vLLM's modules and tensors in, the
kernels' arguments out (`Launcher`), and `qsa_core`, vLLM's QSA attention
up to o_proj's input.

`Launcher` holds the per-rank state every launch reads: the scratch every
width shares (launches of a step run in order), the block-input buffer, the
two barrier slots the launches of a step alternate (`wide.common.grid`), the
fold counters, the step epoch (bumped once a step; a CUDA graph captures the
bump, and the TP exchange tags carry it), the health words and the peer
mailboxes of the TP exchange."""

from typing import Any

import torch

from vllm.model_executor.layers.utils import warmup_rocm_skinny_gemm_workspaces
from vllm.models.qwen4_exp.amd.specialized_decode.wide import layer as K
from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L
from vllm.models.qwen4_exp.amd.specialized_decode.wide.abi import (
    PEER_HEAD,
    health_words,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.grid import (
    FOLD_BASE,
    SLOT_WORDS,
    sync_words,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime.guards import (
    experts_rip,
    gdn_states,
    mxfp4_shuffled,
    router_gate,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import exchange
from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import qsa as qsa_

# Profiling: set True in the worker before the model is built (for example on
# import of a ``--worker-extension-cls`` module) to build every launch with
# ``LayerBuild.trace``: CTA 0 stamps the clock at each of its phase ends into
# ``Launcher.trace`` ([layers, layer.TRACE_WORDS] int64, s_memrealtime ticks at
# 100 MHz; the phase names are ``layer.phase_names(key)``). Off: no stamps are
# compiled.
TRACE = False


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
    """Per-rank launch state and the launches of every layer of a step."""

    def __init__(self, model, widths, tp: int, rank: int, group, dev):
        from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime.peer import (
            PeerBuffer,
        )

        self.model, self.widths, self.tp, self.rank = model, widths, tp, rank
        self.shard = L.shard(tp)
        # zeroed: the MoE's split-unit marks are compared against step tags
        self.scratch = torch.zeros(
            K.scratch_bytes(self.shard, widths), dtype=torch.uint8, device=dev
        )
        self.x = torch.empty(max(widths), L.HIDDEN, dtype=torch.bfloat16, device=dev)
        # qsa_front's projections of x: qkv_proj's and index_qk_proj's outputs
        self.qkv = torch.empty(
            max(widths), self.shard.QKV, dtype=torch.bfloat16, device=dev
        )
        self.ixqk = torch.empty(max(widths), qsa_.IX, dtype=torch.bfloat16, device=dev)
        # vLLM's skinny GEMMs create their workspace pool on first use, which
        # must not be inside a graph capture; the decode steps no longer run
        # one eagerly before the stock graphs are captured
        warmup_rocm_skinny_gemm_workspaces(dev)
        self.sync = torch.zeros(sync_words(), dtype=torch.int32, device=dev)
        self.health = torch.zeros(health_words(L.BLOCKS), dtype=torch.int32, device=dev)
        self.epoch = torch.zeros(4, dtype=torch.int32, device=dev)
        # collective: every TP rank builds its executor at the same point
        self.peers = PeerBuffer(
            PEER_HEAD + exchange.mailbox_bytes(tp), group, rank, tp, dev
        )
        peer_bytes = self.peers.bytes
        assert peer_bytes is not None
        peer_bytes.zero_()
        self.peer_table = torch.zeros(4, dtype=torch.int64, device=dev)
        self.peer_table[:tp] = self.peers.addresses + PEER_HEAD
        self.alarm = int(self.peers.addresses[0].item()) + 4 * rank
        self.flags = peer_bytes[: 4 * tp].view(torch.int32)
        base = self.sync.data_ptr()
        self.slots = (base, base + 4 * SLOT_WORDS)
        self.folds = base + 4 * FOLD_BASE
        self.rip = experts_rip(next(ly.mlp for ly in model.layers))
        self.traced = TRACE
        self.trace = torch.zeros(
            len(model.layers) * K.TRACE_WORDS, dtype=torch.int64, device=dev
        )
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
            "alarm": self.alarm,
            "trace": self.trace if self.traced else 0,
        }
        if layer.layer_type == "linear_attention":
            g = layer.linear_attn
            a |= {
                "w_qkvz": g.in_proj_qkvz.weight,
                "w_qkvz_s": g.in_proj_qkvz.weight_scale,
                "w_ba": g.in_proj_ba.weight,
                "w_conv": g.conv1d.weight,
                "a_log": g.A_log,
                "dt_bias": g.dt_bias,
                "gdn_norm": g.norm.weight,
                "w_out": g.out_proj.weight,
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
            trace=self.traced,
        )
        if layer.layer_type == "linear_attention":
            g = layer.linear_attn
            return [
                K.LayerBuild(
                    kind="gdn",
                    stats=stats,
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
