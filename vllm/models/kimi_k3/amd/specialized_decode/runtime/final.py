# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional K3.1 DSA 91 K2 plus DSA 92 scored projection at C1."""

import os
from dataclasses import replace
from typing import Any, NamedTuple

import torch

from vllm.logger import init_logger

from . import tiled

logger = init_logger(__name__)


class TerminalRegs(NamedTuple):
    """Private BF16 view of one K2 row. Both rows must be ready before capture."""

    base: Any
    key: Any
    rank: int
    slot: int
    device: torch.device
    tiles: dict

    def redirect(self, runner, key, row):
        from ..mono import run

        at = run.ROW_FIELDS.index
        if (
            key is not self.base
            or runner.rank != self.rank
            or runner.scratch.device != self.device
            or len(row) != run.ROW_WORDS
            or row[at("slot")] != self.slot
            or row[at("skip_k1")] != 1
            or row[at("bw")]
            or self.tiles.keys() != tiled._K2_SHAPES.keys() | {"w_up"}
        ):
            raise RuntimeError("Terminal BF16 entry changed")
        result = row.copy()
        for name, (src, dst) in self.tiles.items():
            if row[at(name)] != src.check(self.device):
                raise RuntimeError(f"Terminal BF16 {name} source changed")
            result[at(name)] = dst.check(self.device)
        return self.key, result


class FinalJoin(NamedTuple):
    owner: Any
    consumer: Any
    key: Any
    exit_scratch: torch.Tensor
    regs: TerminalRegs | None = None


def _candidate(runner, by, aux):
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.mono.abi import PEER_HEAD
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import pull
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.dsa import DsaM1Layer
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import _k2_key
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.runs import (
        KdaRun,
        _can_share,
    )

    head, first, last = by.get(88), by.get(91), by.get(92)
    if not (
        sorted(aux) == [76, 80, 84, 88, 92]
        and isinstance(head, KdaRun)
        and head.exit_key is not None
        and run.use_exit_regs(head.exit_key)
        and head.exit_layer is first
        and head.exit_key.share_off == runner.share_off
        and head.owner.k1s is not None
        and type(runner.pull) is pull.PullRows
        and runner.pull.fused
        and runner.peers.bytes.numel()
        >= PEER_HEAD
        + runner.share_off
        + (len(dsa_pre.SHARE_LAYERS) + 1) * dsa_pre.SHARE_BYTES
        and all(
            type(op) is DsaM1Layer
            and op.runner is runner
            and op.next_run is None
            and op.chunks == [(0, 8, i)]
            and op.layer.layer_idx == i
            and not op.layer.is_block_write_layer
            and op.pair_iq
            and op.score_ctas == 256
            and pull.supports(op, runner)
            for i, op in ((91, first), (92, last))
        )
        and last.tiled_pre is not None
        and _can_share(
            92, last.tiled_pre.get("w_qkv"), runner.scratch.device, final=True
        )
    ):
        return None
    pre = last._pre_key(True, score=True)
    # K31_NF12_MOE, K31_NF12_O and K31_K1_NF12 belong to the regular groups: reset
    # them on a valid group key first, since replace() validates (k1_nf12 needs the
    # k1_palette the final key drops).
    base = head.exit_key
    if (
        getattr(base, "sq9009", 0)
        or getattr(base, "nf_o", 0)
        or getattr(base, "k1_nf12", 0)
    ):
        base = replace(base, sq9009=0, nf_o=0, k1_nf12=0)
    key = replace(
        base,
        final_join=True,
        exit_pre=pre.iw_scale,
        snapshot=0,
        k2tile=0,
        k2_regs=0,
        o_panel=0,
        up_tiled=0,
        kda_overlap=0,
        ar_ahead=0,
        # This one-row launch reads DSA 91's original weight descriptors.
        # The preceding group's packed scales belong to layers 87–90.
        ug_scale=0,
        w2_scale=0,
        final_sync=0,
        route_grid=0,
        k1_signs=0,
        k1_relay=0,
        k1_palette=0,
        ln_owner=0,
        router_x=0,
        ln_go=0,
        bf16_lse=0,
        moment_pace=0,
        ar_gram=0,
        seam9031=0,
        route_fast=0,
        kda_fast=0,
        kda_fastsig=0,
        dsa_merge=0,
        dsa_early_l=0,
        # the group sweep reads the first 270 KB of the code object, the final /
        # terminal images are 170-250 KB (reads past the code object fault): they never
        # inherit K31_CODE_PREWARM from the DSA 87 group key; K31_CODE_PREWARM_TAIL
        # sizes its own sweep from this launch's compiled code object
        # (``_swept``)
        code_prewarm=0,
        exit_score_fast=0,
        index_nt=0,
        writer_feats=0,
        writer_move=0,
        writer_gh=0,
        w2_group=0,
        premix_at=0,
    )
    entry = _k2_key(first.layer, runner, 8, False, True, first.key, uv_bf16=True)
    if (
        key.nblocks != 8
        or key.bw
        or pre.iw_scale <= 0
        or run.exit_build(key) != pre
        or run.entry_key(key) != replace(entry, m1b_off=0, reduce=False, dsa_pull=True)
        or head.owner.k1s.nbytes < run.k1s_bytes(key)
        or head.exit_scratch.nbytes < dsa_pre.scratch_bytes(pre)
    ):
        return None
    return FinalJoin(head.owner, last, key, head.exit_scratch)


class TerminalJoin(NamedTuple):
    """DSA 92 owns a private descriptor and reuses the previous launch's scratch."""

    owner: Any
    key: Any
    regs: TerminalRegs | None = None

    def launch(self, op, call, core, prefix, bank, m1b, attn):
        from vllm.models.kimi_k3.amd.specialized_decode.levers import context_cat
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import _k2

        # The call owns both score tensors until this stream consumes them.
        call.finish(attn, inline=True)
        runner = op.runner
        out = torch.empty_like(prefix)
        entry = _k2(
            op.layer,
            runner,
            core,
            prefix,
            bank,
            m1b_in=m1b,
            dsa=op.key,
            dsa_in=attn,
            defer_final=True,
            join_key=self.key,
            terminal_out=out,
        )
        table = self.owner.tables.take()
        with context_cat.overlap(call, terminal=True) as slots:
            key = self.key
            rows = [entry.row]
            if self.regs is not None:
                key, rows[0] = self.regs.redirect(runner, key, rows[0])
            if slots is not None:
                key, slots = slots.terminal(self, key)
                assert len(slots) == 3
                rows.append([*slots, *([0] * (run.ROW_WORDS - 3))])
            self.owner.tables.defer(table, rows)
            run.run_launch(
                key,
                table=table,
                nlayers=1,
                k1s=self.owner.k1s,
                **runner.launch_args(),
                **runner.peer_args(),
            )
        return out


def _terminal(final):
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import _k2_key

    last, scratch = final.consumer, final.owner.k1s
    runner = last.runner
    key = replace(
        final.key,
        final_join=False,
        terminal=True,
        exit_pre=0.0,
        exit_regs=0,
        share_off=0,
        code_prewarm=0,  # its own code object: ``_swept``
        # the final key's exit score-stage options have no exit here
        exit_score_fast=0,
        index_nt=0,
    )
    entry = _k2_key(last.layer, runner, 8, False, True, last.key, uv_bf16=True)
    if (
        not run.can_terminal(key)
        or getattr(runner, "k2_tl", None) is not None
        or run.entry_key(key) != replace(entry, m1b_off=0, reduce=False, dsa_pull=True)
        or scratch.dtype != torch.uint8
        or scratch.device != runner.scratch.device
        or not scratch.is_contiguous()
        or scratch.data_ptr() % 256
        or scratch.nbytes < run.k1s_bytes(key)
    ):
        return None
    return TerminalJoin(final.owner, key)


def stage_row(mlp, rank, device):
    weights = {
        "w_gate": mlp.gate.weight,
        "w_ld": mlp.routed_expert_down_proj.weight,
        "w_sgu": mlp.shared_experts.gate_up_proj.weight,
    }
    row = {k: tiled._k2_weight(k, w, rank, device) for k, w in weights.items()}
    shard = tiled._up_shard(
        mlp.routed_expert_up_proj.weight,
        rank,
        getattr(mlp.routed_output_transform, "row_sharded", False),
    )
    src = tiled._K2Ref.retain(shard, tiled._UP_SHAPE, device)
    dst = tiled._K2Ref.retain(tiled.pack(shard), tiled._UP_SHAPE, device)
    row["w_up"] = src, dst
    return row


def _prepare_regs(runner, by, plans):
    from ..mono import run
    from .runs import compile_run

    device = runner.scratch.device
    if (
        runner.world != 8
        or runner.dcp != 1
        or runner.num_spec != 7
        or not 0 <= runner.rank < 8
        or device.type != "cuda"
        or torch.cuda.is_current_stream_capturing()
        or os.getenv("COMPILE_ONLY") == "1"
        or plans[0].owner is not plans[1].owner
        or plans[0].consumer is not by[92]
    ):
        raise ValueError("Expected the TP8 final pair before capture")
    staged = []
    for slot, plan in enumerate(plans, 91):
        op = by[slot]
        if (
            op.runner is not runner
            or op.layer.layer_idx != slot
            or plan.regs is not None
            or plan.key.terminal_regs
            or plan.key.terminal != (slot == 92)
        ):
            raise ValueError("Terminal BF16 plan changed")
        key = replace(plan.key, terminal_regs=1)
        compile_run(run, key)
        tiles = stage_row(op.layer.mlp, runner.rank, device)
        staged.append(TerminalRegs(plan.key, key, runner.rank, slot, device, tiles))
    torch.cuda.current_stream(device).synchronize()
    return staged


def _configure_regs(runner, by, cpu):
    from .peer import tp_agree

    if not tp_agree(os.getenv("K31_TERMINAL_REGS") == "1", cpu):
        return
    final, terminal = by[91].final_join, by[92].terminal_join
    staged = None
    try:
        staged = _prepare_regs(runner, by, (final, terminal))
    except Exception as exc:
        logger.warning("K31_TERMINAL_REGS unavailable on this rank (%s)", exc)
    if tp_agree(staged is not None, cpu):
        assert staged is not None
        final.owner.tables.keep.extend(
            dst.tensor for plan in staged for _, dst in plan.tiles.values()
        )
        by[91].final_join = final._replace(regs=staged[0])
        by[92].terminal_join = terminal._replace(regs=staged[1])
        logger.info("K31_TERMINAL_REGS enabled on DSA 91 and 92")


def _swept(key, cpu):
    """K31_CODE_PREWARM_TAIL=1: ``key`` (compiled) that also sweeps its own code
    object into L2 (RunBuild.code_prewarm, wave 7 of every CTA at the launch start), N
    windows fitted to its compiled size with the tail margin and every variant derived
    from it checked by ``run.prewarm_guard``; all ranks or none, the unswept key
    otherwise. Bit-exact.
    """
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.runs import (
        compile_run,
        prewarmed_key,
    )

    # the flag comes from the launch environment every rank shares: flag off costs no
    # collective (the admission tests' scripted agreement sequences stay unchanged),
    # flag on agrees once before and once after the trial
    if os.getenv("K31_CODE_PREWARM_TAIL") != "1" or not tp_agree(True, cpu):
        return key
    trial = None
    try:
        trial = prewarmed_key(run, key, compile_run, run.CODE_PREWARM_TAIL_MARGIN)
    except Exception as exc:
        logger.warning("K31_CODE_PREWARM_TAIL unavailable (%s)", exc)
    if tp_agree(trial is not None and trial.code_prewarm > 0, cpu):
        assert trial is not None
        logger.info(
            "K31_CODE_PREWARM_TAIL: %d windows on the %s launch",
            trial.code_prewarm,
            "terminal" if trial.terminal else "final",
        )
        return trial
    return key


def _tail_request():
    """The optional tail trial fields (all default off, independent):
    K31_TAIL_HINTS=1 (seam9031 layout hint, bit 8: the spin's cold
    timeout record out of line), K31_FINAL_EXIT_SCORE=1 (the
    DSA 91 final join's DSA 92 score exit on the K31_EXIT_SCORE_FAST schedule) and
    K31_FINAL_INDEX_NT=1 (with it: streaming index-K loads, K31_INDEX_NT)."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    opts = {}
    if run.tail_hint_bits():
        opts["seam9031"] = run.tail_hint_bits()
    if os.getenv("K31_FINAL_EXIT_SCORE") == "1":
        opts["exit_score_fast"] = 1
        if os.getenv("K31_FINAL_INDEX_NT") == "1":
            opts["index_nt"] = 1
    return opts


def _tail_final(final, cpu):
    """The final join with the optional tail fields, or ``final`` itself when
    any rank cannot compile them (the ordinary join is the fallback)."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.runs import compile_run

    opts = _tail_request()
    if (
        not opts
    ):  # the flags are server env: identical on all eight ranks, no vote when off
        return final
    tailed = None
    try:
        key = replace(final.key, **opts)
        compile_run(run, key)
        tailed = final._replace(key=key)
    except Exception as exc:
        logger.warning(
            "K31_TAIL_* / K31_FINAL_EXIT_SCORE unavailable on DSA 91 (%s)", exc
        )
    if tp_agree(tailed is not None, cpu):
        assert tailed is not None
        logger.info(
            "K31_TAIL_* / K31_FINAL_EXIT_SCORE enabled on the DSA 91 final join: %s",
            opts,
        )
        return tailed
    return final


def configure_final(runner, by, cpu, aux):
    """Only after successful admission of the preceding shared TP8 exit."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.runs import compile_run

    if not tp_agree(os.getenv("K31_FINAL_JOIN") == "1", cpu):
        return
    try:
        final = _candidate(runner, by, aux)
        if final is not None:
            compile_run(run, final.key)
    except Exception as exc:
        logger.warning("K31_FINAL_JOIN setup failed (%s)", exc)
        final = None
    if tp_agree(final is not None, cpu):
        assert final is not None
        # the optional tail fields first, then the sweep sized from the
        # compiled code object of THAT key
        final = _tail_final(final, cpu)
        final = final._replace(key=_swept(final.key, cpu))
        by[91].final_join = final
        logger.info("K31_FINAL_JOIN compiled DSA 91 through DSA 92 scoring")
        if not tp_agree(os.getenv("K31_TERMINAL_PAIR4") == "1", cpu):
            return
        try:
            terminal = _terminal(final)
            if terminal is not None:
                compile_run(run, terminal.key)
        except Exception as exc:
            logger.warning("K31_TERMINAL_PAIR4 setup failed (%s)", exc)
            terminal = None
            if final.key.seam9031:
                # retry without the layout hints
                try:
                    plain = final._replace(key=replace(final.key, seam9031=0))
                    terminal = _terminal(plain)
                    if terminal is not None:
                        compile_run(run, terminal.key)
                except Exception as exc2:
                    logger.warning("K31_TERMINAL_PAIR4 retry failed (%s)", exc2)
                    terminal = None
        if tp_agree(terminal is not None, cpu):
            assert terminal is not None
            terminal = terminal._replace(key=_swept(terminal.key, cpu))
            by[92].terminal_join = terminal
            logger.info("K31_TERMINAL_PAIR4 compiled DSA 92 selector and K2")
            assert terminal is not None
            if cpu is not None:
                _configure_regs(runner, by, cpu)


class FinalPending:
    """Retain both entry and snapshot owners until DSA 92 has allocated
    its outputs. Consume the deferred selector exactly once, even when the
    next step needs the original K2 and separate projection.
    """

    def __init__(self, producer, call, core, prefix, bank, m1b, attn):
        self.head = producer.final_join
        self.consumer = self.head.consumer
        self.producer = producer
        self.call = call
        self.inputs = (core, prefix, bank)
        self.m1b = m1b
        self.attn = attn
        self.snapshots: tuple[torch.Tensor, ...] = ()
        # D1a validates its delta argument. The joined build instead
        # consumes FINAL inside the launch and writes snapshot five.
        self.out = torch.empty_like(prefix)

    def with_context(self, model, step, outputs, prefix, dest, prior):
        if (
            len(prior) != 4
            or self.inputs[1] is not prefix
            or step.kernels.get(92) is not self.consumer
        ):
            raise RuntimeError("Kimi final DSA consumer changed during capture")
        self.snapshots = (*prior, dest)
        self.context = model, step, outputs
        return self

    def _consume(self, inline):
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import _k2

        self.call.finish(self.attn, inline=inline)
        return _k2(
            self.producer.layer,
            self.producer.runner,
            *self.inputs,
            m1b_in=self.m1b,
            dsa=self.producer.key,
            dsa_in=self.attn,
            defer_final=inline,
            join_key=self.head.key if inline else None,
        )

    def materialize(self):
        delta = self._consume(False)
        torch.add(self.inputs[1], delta, out=self.snapshots[-1])
        return delta

    def emit(self, pre, fields):
        from vllm.models.kimi_k3.amd.specialized_decode.levers import context_cat
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre

        owner, consumer, key, scratch, regs = self.head
        runner = consumer.runner
        params = dict(zip(dsa_pre.EXIT_FIELDS, fields, strict=True))
        _, prefix, bank = self.inputs
        model, step, outputs = self.context
        if (
            pre != run.exit_build(key)
            or params["layer"] != 92
            or params["score_row"] != runner.rank
            or params["scratch"] != scratch.data_ptr()
            or params["w_qkv"] != consumer.tiled_pre["w_qkv"].data_ptr()
            or key.share_off != runner.share_off
            or params["prefix"] != prefix.data_ptr()
            or params["blocks"] != bank.data_ptr()
            or params["blk_sm"] != bank.stride(0)
            or params["blk_sr"] != bank.stride(1)
            or not context_cat._layout(
                prefix,
                self.out,
                bank,
                model.output_attn_res_norm.weight,
                model.output_attn_res_proj.weight.squeeze(0),
                outputs[0] if outputs is not None else torch.empty_like(prefix),
                self.snapshots,
            )
        ):
            raise RuntimeError("Kimi final DSA layout changed during capture")
        entry = self._consume(True)
        if entry.row[run.ROW_FIELDS.index("slot")] != 91:
            raise RuntimeError("Kimi final DSA requires the layer 91 entry")
        packed = prefix.new_empty((8, 35840))
        row = fields + [0] * (run.ROW_WORDS - len(fields))
        snap = [x.data_ptr() for x in (*self.snapshots, packed)]
        table = owner.tables.take()
        first = entry.row
        if regs is not None:
            key, first = regs.redirect(runner, key, first)
        # FC overlap is optional and local. A declined branch cannot change
        # the TP launch order or the contents of any of the five outputs.
        ctx = context_cat._active.get()
        if (
            outputs is not None
            and ctx is not None
            and ctx.middle is not None
            and self.snapshots[4] is outputs[1][4]
        ):
            armed = ctx.middle.arm(
                model,
                step,
                outputs,
                prefix,
                self.out,
                bank,
                self.snapshots[:4],
                packed=packed,
            )
            if armed and ctx.middle.bf16 is not None:
                key, more = ctx.middle.bf16.begin(self.head, key, packed)
                snap.extend(more)
        owner.tables.defer(
            table, [first, row, snap + [0] * (run.ROW_WORDS - len(snap))]
        )
        run.run_launch(
            key,
            table=table,
            nlayers=1,
            k1s=owner.k1s,
            **runner.launch_args(),
            **runner.peer_args(),
        )
