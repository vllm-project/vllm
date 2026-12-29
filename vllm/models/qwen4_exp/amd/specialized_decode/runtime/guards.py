# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The refusals that need the loaded model (`model_reasons`: the module
variants and every weight's dtype and layout as the kernels read it in place)
and the GDN states vLLM binds (`cache_reasons`), each listing every reason;
and `FailStop`, which stops the engine once an in-kernel wait gave up."""

import torch

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L
from vllm.models.qwen4_exp.amd.specialized_decode.wide.abi import (
    FAILED,
    decode_records,
    describe_records,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import qsa

FP4 = (torch.uint8, torch.float4_e2m1fn_x2)


def mxfp4_shuffled(linear) -> bool | None:
    """An online-MXFP4 linear on AITER's FP4 GEMMs: True with its weight and
    scales shuffled for the ASM FP4 GEMM, False row-major with transposed
    scales for the Triton FP4 GEMM (AITER picks per shape); None otherwise."""
    from vllm.model_executor.kernels.linear.mxfp4.aiter import AiterMxfp4LinearKernel
    from vllm.model_executor.layers.quantization.online.mxfp4 import (
        Mxfp4OnlineLinearMethod,
    )

    qm = linear.quant_method
    if not (
        isinstance(qm, Mxfp4OnlineLinearMethod)
        and isinstance(qm.kernel, AiterMxfp4LinearKernel)
    ):
        return None
    return bool(qm.kernel.use_asm_gemm)


def fp4_scale_shape(rows: int, k: int, shuffled: bool) -> tuple[int, int]:
    cols = k // 32
    return (rows, (cols + 7) // 8 * 8) if shuffled else (cols, rows)


def _fp4_reasons(name: str, linear, rows: int, k: int) -> list[str]:
    shuffled = mxfp4_shuffled(linear)
    if shuffled is None:
        return [f"{name} not online MXFP4 on AITER's FP4 GEMMs"]
    w, ws = linear.weight, linear.weight_scale
    if tuple(w.shape) != (rows, k // 2) or w.dtype not in FP4 or not w.is_contiguous():
        return [f"{name} {tuple(w.shape)} {w.dtype}"]
    if (
        tuple(ws.shape) != fp4_scale_shape(rows, k, shuffled)
        or ws.element_size() != 1
        or not ws.is_contiguous()
    ):
        return [f"{name} scales {tuple(ws.shape)} {ws.dtype}"]
    return []


def gdn_states(attn) -> tuple[torch.Tensor, torch.Tensor]:
    """A GDN layer's (conv state [slots, 3, CONV_DIM], recurrent state [slots,
    NV, DV, DK]) as vLLM binds them (slot strides as they come)."""
    conv_state, rstate = attn.kv_cache
    return conv_state, rstate


def router_gate(mlp) -> torch.Tensor:
    """The router gate with the shared expert's gate as its last row, [E + 1,
    HIDDEN] bf16: the MoE runner's own fused copy (the stock fused shared
    expert path routes with it), made here if it does not exist yet."""
    runner = mlp.experts
    if getattr(runner, "_fse_fuse_gate", False):
        if runner._combined_gate_weight is None:
            # The loader fuses it (process_weights_after_loading, vllm#64692);
            # before #64692 the runner fused it on first use.
            fuse = getattr(runner, "process_weights_after_loading", None)
            (fuse or runner._maybe_fuse_gate_weights)()
        return runner._combined_gate_weight
    return torch.cat([mlp.gate.weight, mlp.shared_expert_gate.weight], 0).contiguous()


def experts_rip(mlp) -> int:
    return mlp.experts.routed_experts.w13_weight.shape[1] // 2


def _compact(idx: list[int]) -> str:
    """[0, 1, 2, 5] -> '0-2, 5'."""
    runs: list[list[int]] = []
    for i in idx:
        if runs and i == runs[-1][1] + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    return ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs)


def _bf16_reasons(name: str, linear, rows: int, k: int) -> list[str]:
    w = linear.weight
    if tuple(w.shape) != (rows, k) or w.dtype != torch.bfloat16:
        return [f"{name} {tuple(w.shape)} {w.dtype}, not bf16 ({rows}, {k})"]
    return [] if w.is_contiguous() else [f"{name} not contiguous"]


def _layer_reasons(layer, sh, one: bool) -> list[str]:
    """`one`: for `wide.one`, which reads bf16 GDN projections and takes the
    shared expert from its own module, both MXFP4 in the other kernels."""
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
    from vllm.models.qwen4_exp.amd.model import Qwen4ExpSparseMoeBlock
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAAttention

    out = []
    bf = torch.bfloat16
    mlp = layer.mlp
    dense: dict[str, torch.Tensor] = {}
    if not isinstance(mlp, Qwen4ExpSparseMoeBlock):
        out.append("a dense MLP")
    elif one and mlp.shared_expert is None:
        out.append("the shared expert fused")
    elif not one and not mlp.is_fused_shared_expert_enabled:
        out.append("the shared expert not fused")
    else:
        experts = sh.EXPERTS if one else sh.E_ALL
        ex = mlp.experts.routed_experts
        backend = getattr(ex.quant_method, "mxfp4_backend", None)
        rip = ex.w13_weight.shape[1] // 2
        if backend is not Mxfp4MoeBackend.AITER_MXFP4_MXFP4:
            out.append(f"routed experts on {backend}, not AITER_MXFP4_MXFP4")
        elif not getattr(ex.w13_weight, "is_shuffled", False):
            out.append("routed experts not shuffled")
        elif rip % 128 or rip < sh.RI:
            out.append(f"expert intermediate padded to {rip}")
        elif tuple(ex.w13_weight.shape) != (experts, 2 * rip, sh.HIDDEN // 2):
            out.append(f"w13 {tuple(ex.w13_weight.shape)}")
        elif tuple(ex.w2_weight.shape) != (experts, sh.HIDDEN, rip // 2):
            out.append(f"w2 {tuple(ex.w2_weight.shape)}")
        elif tuple(ex.w13_weight_scale.shape[1:]) != (
            2 * rip,
            (sh.HIDDEN // 32 + 7) // 8 * 8,
        ):
            out.append(f"w13 scales {tuple(ex.w13_weight_scale.shape)}")
        elif tuple(ex.w2_weight_scale.shape[1:]) != (
            sh.HIDDEN,
            (rip // 32 + 7) // 8 * 8,
        ):
            out.append(f"w2 scales {tuple(ex.w2_weight_scale.shape)}")
        dense |= {
            "gate": mlp.gate.weight,
            "shared_expert_gate": mlp.shared_expert_gate.weight,
        }
        if one:
            for name, linear, rows, k in (
                ("gate_up_proj", mlp.shared_expert.gate_up_proj, 2 * rip, sh.HIDDEN),
                ("down_proj", mlp.shared_expert.down_proj, sh.HIDDEN, rip),
            ):
                out += _bf16_reasons(f"shared_expert.{name}", linear, rows, k)
    for name in ("attn_hyper_connection", "mlp_hyper_connection"):
        hc = getattr(layer, name)
        if not hc.use_combine or hc.pad_size != sh.DOWN_ROWS - sh.LOWRANK - L.HC:
            out.append(f"{name} variant")
            continue
        dense[f"{name}.hc_norm"] = hc.hc_norm.weight
        dense[f"{name}.down"] = hc.input_mix_weight_down_block_inject.weight
        dense[f"{name}.up"] = hc.input_mix_weight_up.weight
    if layer.layer_type == "linear_attention":
        a = layer.linear_attn
        if not (
            hasattr(a, "in_proj_qkvz")
            and not a.disable_tp_for_ba_proj
            and a.qkvz_layout == "flat"
            and a.activation == "silu"
            and a.beta_scale == 1.0
            and a.conv1d.bias is None
            and a.norm.activation == "sigmoid"
            and a.norm.group_size is None
            and a.norm.norm_before_gate
        ):
            out.append("GDN layer variant")
        else:
            why = _bf16_reasons if one else _fp4_reasons
            out += why("in_proj_qkvz", a.in_proj_qkvz, sh.QKVZ, sh.HIDDEN)
            out += why("out_proj", a.out_proj, sh.HIDDEN, sh.VALUE_DIM)
            dense |= {
                "in_proj_ba": a.in_proj_ba.weight,
                "conv1d": a.conv1d.weight,
                "dt_bias": a.dt_bias,
                "norm": a.norm.weight,
            }
            if a.A_log.dtype != torch.float32:
                out.append("A_log not fp32")
    else:
        a = layer.self_attn
        if not isinstance(a, Qwen4ExpQSAAttention):
            out.append("attention without the QSA indexer")
        elif a.num_heads * a.head_dim != sh.QSA_CORE:
            out.append(f"attention width {a.num_heads * a.head_dim}")
        elif not a.attn_output_gate or not a.use_fused_qsa_prepare:
            out.append("attention without the fused prepare and output gate")
        dense["o_proj"] = a.o_proj.weight
        # qsa_front projects x through both in place, [rows, HIDDEN] row-major
        for name, linear, rows in (
            ("qkv_proj", a.qkv_proj, sh.QKV),
            ("index_qk_proj", a.indexer.index_qk_proj, qsa.IX),
        ):
            w = linear.weight
            bias = getattr(linear, "bias", None) is not None
            if tuple(w.shape) != (rows, sh.HIDDEN) or bias:
                out.append(f"{name} {tuple(w.shape)}{' with bias' if bias else ''}")
            dense[name] = w
    out += [f"{name} {w.dtype}, not bf16" for name, w in dense.items() if w.dtype != bf]
    out += [
        f"{name} not contiguous" for name, w in dense.items() if not w.is_contiguous()
    ]
    return out


def model_reasons(model, tp: int, name: str = L.FLASH_NEXT) -> list[str]:
    """Every reason the kernels cannot serve the loaded `Qwen4ExpModel`, `name`
    in `L.MODELS`."""
    if tp not in L.TPS:
        return [f"TP {tp}"]
    sh = L.shard(tp, name)
    reasons = []
    if model.start_layer != 0 or model.end_layer != len(model.layers):
        reasons.append("partial layers")
    mixer = model.hyper_connection_mixer
    if mixer is None or mixer.use_combine:
        reasons.append("no final HC mixer")
    gdn = [ly for ly in model.layers if ly.layer_type == "linear_attention"]
    if not gdn:
        reasons.append("no GDN layer")
    rips = {experts_rip(ly.mlp) for ly in model.layers if hasattr(ly.mlp, "experts")}
    if len(rips) > 1:
        reasons.append(f"experts padded differently by layer: {sorted(rips)}")
    by_reason: dict[str, list[int]] = {}
    for layer in model.layers:
        for why in _layer_reasons(layer, sh, name == L.QWEN4_35B):
            by_reason.setdefault(why, []).append(layer.layer_idx)
    reasons += [f"{why} (layers {_compact(idx)})" for why, idx in by_reason.items()]
    return reasons


def cache_reasons(model, tp: int, name: str = L.FLASH_NEXT) -> list[str]:
    """Every reason the kernels cannot update the GDN states vLLM bound."""
    sh = L.shard(tp, name)
    by_reason: dict[str, list[int]] = {}
    if is_conv_state_dim_first():
        return ["conv states stored dim-first"]
    for layer in model.layers:
        if layer.layer_type != "linear_attention":
            continue
        conv_state, rstate = gdn_states(layer.linear_attn)
        why = []
        if (
            conv_state.dtype != torch.bfloat16
            or tuple(conv_state.shape[1:]) != (L.CONV_TAPS - 1, sh.CONV_DIM)
            or tuple(conv_state.stride()[1:]) != (sh.CONV_DIM, 1)
        ):
            why.append(
                f"conv state {conv_state.dtype} {tuple(conv_state.shape[1:])} "
                f"{tuple(conv_state.stride()[1:])}, needs bf16 dense "
                f"({L.CONV_TAPS - 1}, {sh.CONV_DIM})"
            )
        if (
            rstate.dtype != torch.float32
            or tuple(rstate.shape[1:]) != (sh.NV, L.GDN_DV, L.GDN_DK)
            or not rstate[0].is_contiguous()
        ):
            why.append(
                f"recurrent state {rstate.dtype} {tuple(rstate.shape[1:])}, needs "
                f"dense fp32 ({sh.NV}, {L.GDN_DV}, {L.GDN_DK})"
            )
        for w in why:
            by_reason.setdefault(w, []).append(layer.layer_idx)
    return [f"{why} (layers {_compact(idx)})" for why, idx in by_reason.items()]


class FailStop:
    """Stops every TP rank at the same step once any of them gave up an in-kernel
    wait (its health word FAILED, `wide.abi`). Each step queues a D2H copy of
    this rank's word and keeps the newest copy that has landed, without blocking;
    every CHECK_EVERY steps the ranks agree on those over the TP CPU group and all
    raise together. A rank that raised alone would leave the others in the next
    collective for ever. A failure is seen within about CHECK_EVERY steps; the
    error names the waits this rank's CTAs gave up on (`wide.abi` records).
    `name`: the decode's, for the error."""

    CHECK_EVERY = 16

    def __init__(self, name: str, health: torch.Tensor, rank: int, world: int, group):
        self.name = name
        self.health, self.failed = health, health[FAILED : FAILED + 1]
        self.rank, self.world, self.group = rank, world, group
        self.host = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self.copied: torch.cuda.Event | None = None
        self.seen = False
        self.steps = 0

    def after_step(self) -> None:
        """Once per step on every TP rank (compute_logits, itself collective)."""
        if torch.cuda.is_current_stream_capturing():
            return
        if self.copied is None or self.copied.query():
            if self.copied is not None:
                self.seen |= bool(self.host[0])
            self.host.copy_(self.failed, non_blocking=True)
            self.copied = torch.cuda.Event()
            self.copied.record()
        self.steps += 1
        if self.steps % self.CHECK_EVERY:
            return
        votes = torch.zeros(self.world, dtype=torch.int32)
        votes[self.rank] = int(self.seen)
        torch.distributed.all_reduce(votes, group=self.group)
        if votes.any():
            ranks = [r for r, v in enumerate(votes.tolist()) if v]
            records = decode_records(self.health.tolist()) if self.seen else []
            where = (
                f" (rank {self.rank}: {describe_records(records)})" if records else ""
            )
            raise RuntimeError(
                f"{self.name}: TP ranks {ranks} gave up an in-kernel wait{where}; "
                "stopping the engine (without --monokernel, vLLM's decode runs)"
            )
