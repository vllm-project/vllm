# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``VLLM_K31_BEAT_SIDECTX``: the DFlash-family drafter's context work on a side
stream, overlapped with the target's logits / sampling / rejection (ROCm, c1).

A c1 decode step at TP8 runs, after the target's 92 layers: the final norm,
the lm_head and its gather, the rejection chain (~160 us of small launches),
then the drafter's FULL graph, which starts with the context work: the fc
(``combine_hidden_states`` of the target's aux hidden states) and the
context K/V store (projection, K norm, RoPE, one cache write a layer), ~90 us.
The context work needs only the target's aux hidden states and positions,
so here it runs on a side stream right after the target forward is queued,
and the drafter's FULL graph (captured without it) waits for it.

The context rows include the verify's rejected suffix: they are written at
their positions here, where vLLM writes no K/V for them, and the drafter's
own query rows (the bonus row and the next ones, at those same positions)
overwrite them in the same draft step before any read. Every value the
drafter reads is the stock one (same fc, same K/V ops); the fc's all-gather
runs on its own low-latency all-gather (``ops/ll_allreduce``, data movement
only), so it never races the main stream's gathers.

Only a pure one-request verify step of ``num_speculative_tokens + 1`` rows that
replays the drafter's FULL graph takes it; any other step, or a replay whose
side work did not run, does the context work in front of the replay (stock
order). Under decode_backend=latency_specialized only."""

import functools
import os
from collections.abc import Callable

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.specialized_decode.levers import SIDECTX, lever_on

from . import query_ticket

logger = init_logger(__name__)

_MARK = "__sd_sidectx__"
# VLLM_K31_SIDECTX_VERIFY=1: each side step also checks, on the main stream,
# the side fc rows against the stock combine and the valid context rows'
# positions / slots against prepare_dflash_inputs' (logged every 256 steps).
_VERIFY = os.getenv("VLLM_K31_SIDECTX_VERIFY", "0") == "1"


def install() -> None:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

    for owner, name, make in (
        (GPUModelRunner, "execute_model", _wrap_execute_model),
        (DFlashSpeculator, "set_attn", _wrap_set_attn),
        (DFlashSpeculator, "_prepare_graph_forward", _wrap_prepare_graph_forward),
        (DFlashSpeculator, "_prepare_graph_replay", _wrap_prepare_graph_replay),
    ):
        stock = owner.__dict__.get(name)
        if stock is not None and not getattr(stock, _MARK, False):
            wrapped = make(stock)
            setattr(wrapped, _MARK, True)
            setattr(owner, name, wrapped)


class _Side:
    """Per-speculator side-stream state: the stream, the done event, scratch
    outputs for the context positions / slots, the side all-gather."""

    def __init__(self, spec, device):
        from vllm.models.kimi_k3.amd.ops import ll_allreduce

        self.stream = torch.cuda.Stream(device=device)
        self.done = torch.cuda.Event()
        self.pending = None
        self.mailbox = None
        self.ready_stream = None
        self.publisher: Callable[..., bool] | None = None
        self.ready = False
        self.ag = ll_allreduce.get_side_ag()
        ib = spec.input_buffers
        # prepare_dflash_inputs' outputs, scratch (only the context ones read).
        self.ib = type(
            "ScratchInputs",
            (),
            {
                "input_ids": torch.empty_like(ib.input_ids),
                "positions": torch.empty_like(ib.positions),
                "is_padding": torch.empty_like(ib.is_padding),
                "query_start_loc": torch.empty_like(ib.query_start_loc),
                "seq_lens": torch.empty_like(ib.seq_lens),
            },
        )()
        self.qslots = torch.empty_like(spec.block_tables.slot_mappings[0])
        self.ctx_pos = torch.empty_like(spec.context_positions)
        self.ctx_slots = torch.empty_like(spec._context_slot_mappings)
        self.kslots = torch.empty_like(spec._kernel_context_slot_mappings)
        self.s_idx = torch.empty_like(spec.sample_indices)
        self.s_pos = torch.empty_like(spec.sample_pos)
        self.s_map = torch.empty_like(spec.sample_idx_mapping)
        self.temp = torch.empty_like(spec.temperature)
        self.seeds = torch.empty_like(spec.seeds)
        self.zeros = torch.zeros(spec.max_num_reqs, dtype=torch.int32, device=device)
        self.ones = torch.ones(spec.max_num_reqs, dtype=torch.int32, device=device)


def _side(spec):
    return getattr(spec, "_sd_side", None)


def why_not_spec(spec) -> str | None:
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

    if not isinstance(spec, DFlashSpeculator):
        return "not a DFlash-family speculator"
    if getattr(spec, "_aux_staging", None) is None:
        return "no staged aux hidden states (FULL graph context step)"
    if spec.pcp_manager is not None or spec.dcp_size != 1:
        return "context parallel"
    model = getattr(spec, "model", None)
    if model is None or not getattr(model.model, "use_aux_hidden_state", False):
        return "no aux hidden states"
    from vllm.models.kimi_k3.amd.ops import ll_allreduce

    if ll_allreduce.get_side_ag() is None:
        return "no side all-gather"
    return None


def setup(spec, device) -> None:
    why = why_not_spec(spec)
    if why is not None:
        logger.info("Drafter context side stream off: %s", why)
        return
    side = _Side(spec, device)
    spec._sd_side = side
    if getattr(side.ag, "context_tiles", None) is not None and not _VERIFY:
        from vllm.models.kimi_k3.amd.specialized_decode.levers import (
            context_publish,
        )

        side.publisher = context_publish.prepare(spec, side)
    logger.info("Drafter context side stream on (fc + context K/V overlap the "
                "target's sampling)")  # fmt: skip


def _fc(spec, x: torch.Tensor) -> torch.Tensor:
    """``combine_hidden_states`` with the fc's gather on the side all-gather."""
    from vllm.models.kimi_k3.amd.specialized_decode.levers.tpgather import (
        TPShardedFC,
    )

    fc = spec.model.model.fc
    if isinstance(fc, TPShardedFC):
        local = fc.quant_method.apply(fc, x)
        out = _side(spec).ag.gather_last(local)
        if out is not None:
            return out
    return spec.model.combine_hidden_states(x)


def _context_stream(runner, side, main):
    # Only reuse the prep stream after this very target step rejoined main.
    # Its combine and target replay are already queued there. The context
    # work waits for both, and main joins the store before recording
    # the ready event that lets the next input preparation begin.
    prep = getattr(runner, "_sd_prep", None)
    if (
        os.getenv("K31_SHARED_PREP_STREAM") == "1"
        and prep
        and prep.rejoin
        and getattr(prep, "on_main", False)
        and not prep.active
        and prep.kept is runner.execute_model_state
        and prep.kept.num_spec_tokens_to_schedule == 7
        and runner.speculator.max_num_reqs == 1
        and runner.speculator.dp_size == 1
        and runner.speculator.num_query_per_req == 7
        and runner.speculator.num_speculative_steps == 7
        and prep.forward == main
        and prep.stream != main
    ):
        logger.info_once("K31_SHARED_PREP_STREAM reuses the idle input prep stream")
        return prep.stream
    return side.stream


def _c1_failstop(runner, ib, main, stream):
    """The C1 inline-head replay this prep stream may follow early, and its
    FailStop monitor (None: not this step)."""
    from vllm.models.kimi_k3.amd.specialized_decode.levers import target_head
    from vllm.models.kimi_k3.amd.specialized_decode.levers.runner import IDENTITY
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.guards import FailStop

    prep = getattr(runner, "_sd_prep", None)
    head = target_head.for_batch(runner.cudagraph_manager, ib)
    if not (
        head is not None
        and head.context is not None
        and head.model is runner.model
        and head.linear is getattr(runner.model_state, "language_model", None)
        and stream is getattr(prep, "stream", None)
        and stream is not None
        and stream != main
        and main == torch.cuda.current_stream()
        and stream.device == main.device
        and runner.max_num_reqs == 1
        and runner.batch_sharder is None
        and runner.speculative_config is not None
        and runner.speculative_config.use_dspark()
        and getattr(ib, IDENTITY, False)
        and ib.num_reqs == ib.num_reqs_after_padding == 1
        and ib.num_tokens == ib.num_tokens_after_padding == 8
        and ib.num_draft_tokens == 7
        and not ib.has_prefill
        and not ib.has_structured_output_reqs
    ):
        return None
    decode = getattr(head.linear, "specialized_decode", None)
    monitor = getattr(decode, "failstop", None)
    if (
        type(monitor) is not FailStop
        or monitor.world != 8
        or monitor.failed.device != main.device
    ):
        return None
    return head, monitor


def _wait_for_target(runner, ib, main, stream):
    """Share only a new health-copy event ordered after this target replay.

    K31_CTX_EARLY=1: wait only for the target graph's in-graph READY event
    (the local DSpark FC and the auxiliary rows are final there) and return
    the FailStop monitor, whose health sample the caller then stages on this
    stream after the context store, never on main."""
    if os.getenv("K31_CTX_EARLY") == "1" and getattr(ib, "_sd_head_token", None):
        found = _c1_failstop(runner, ib, main, stream)
        event = getattr(found[0], "ctx_event", None) if found is not None else None
        if event is not None:
            stream.wait_event(event)
            logger.info_once("K31_CTX_EARLY released DSpark context at target READY")
            return found[1]
    if os.getenv("K31_HEALTH_EVENT") == "1" and getattr(ib, "_sd_head_token", None):
        from vllm.models.kimi_k3.amd.specialized_decode.levers import target_head
        from vllm.models.kimi_k3.amd.specialized_decode.levers.runner import IDENTITY
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.guards import FailStop

        # _context_stream selects the prep stream only for this rejoined
        # one-request replay. The dedicated context stream keeps its wait.
        prep = getattr(runner, "_sd_prep", None)
        head = target_head.for_batch(runner.cudagraph_manager, ib)
        if (
            head is not None
            and head.context is not None
            and head.model is runner.model
            and head.linear is getattr(runner.model_state, "language_model", None)
            and stream is getattr(prep, "stream", None)
            and stream is not None
            and stream != main
            and main == torch.cuda.current_stream()
            and stream.device == main.device
            and runner.max_num_reqs == 1
            and runner.batch_sharder is None
            and runner.speculative_config is not None
            and runner.speculative_config.use_dspark()
            and getattr(ib, IDENTITY, False)
            and ib.num_reqs == ib.num_reqs_after_padding == 1
            and ib.num_tokens == ib.num_tokens_after_padding == 8
            and ib.num_draft_tokens == 7
            and not ib.has_prefill
            and not ib.has_structured_output_reqs
        ):
            decode = getattr(head.linear, "specialized_decode", None)
            monitor = getattr(decode, "failstop", None)
            if (
                type(monitor) is FailStop
                and monitor.world == 8
                and monitor.failed.device == main.device
            ):
                event = monitor.stage_health_sample()
                if event is not None:
                    stream.wait_event(event)
                    logger.info_once("K31_HEALTH_EVENT shared the target health fence")
                    return None
    stream.wait_stream(main)
    return None


def launch(runner) -> None:
    """After the target forward is queued: the drafter's context work for this
    step on the side stream (or nothing; ``_prepare_graph_replay`` then does
    it in stock order)."""
    spec = runner.speculator
    side = _side(spec) if spec is not None else None
    if side is None:
        return
    side.ready = False
    st = runner.execute_model_state
    if st is None or st.aux_hidden_states is None:
        return
    ib = st.input_batch
    n = ib.num_tokens
    if ib.num_reqs != 1 or n != spec._num_graph_context_tokens(1):
        return
    if int(ib.num_scheduled_tokens[0]) != n:
        return
    main = torch.cuda.current_stream()
    stream = _context_stream(runner, side, main)
    ticket = query_ticket.offer(runner, side, ib, main, stream)
    early_health = _wait_for_target(runner, ib, main, stream)
    with torch.cuda.stream(stream):
        projected = None
        published = False
        if n == 8 and getattr(ib, "_sd_head_token", None) is not None:
            from vllm.models.kimi_k3.amd.specialized_decode.levers import context_fc

            publisher = getattr(side, "publisher", None)
            prep = getattr(runner, "_sd_prep", None)
            if (
                publisher is not None
                and stream is getattr(prep, "stream", None)
                and stream is not side.stream
                and stream != main
            ):
                local = context_fc.local(runner, st)
                if local is not None:
                    published = publisher(runner, st, side, local)
            if not published:
                projected = context_fc.consume(runner, st, side)
        if not published and projected is None:
            torch.cat(
                [h[:n] for h in st.aux_hidden_states],
                dim=-1,
                out=spec._aux_staging[:n],
            )
            projected = _fc(spec, spec._aux_staging[:n])
        if not published:
            spec.hidden_states[:n].copy_(projected)
        from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
            prepare_dflash_inputs,
        )

        bt = spec.block_tables
        slots = []
        for i, gid in enumerate(spec.draft_kv_cache_group_ids):
            if not published:
                # The context rows' positions and slots, every row valid.
                prepare_dflash_inputs(
                    side.ib,
                    side.qslots,
                    side.ctx_pos,
                    side.ctx_slots[i],
                    side.s_idx,
                    side.s_pos,
                    side.s_map,
                    side.temp,
                    side.seeds,
                    ib,
                    side.ones,
                    side.zeros,
                    # Only context outputs are consumed. Do not read the live
                    # last-token buffer that main may concurrently update.
                    side.zeros
                    if n == 8
                    and spec.max_num_reqs == 1
                    and os.getenv("K31_VERIFY_QUERY") == "1"
                    else runner.req_states.last_sampled_tokens,
                    runner.req_states.next_prefill_tokens,
                    runner.sampler.sampling_states.temperature.gpu,
                    runner.sampler.sampling_states.seeds.gpu,
                    bt.input_block_tables[gid],
                    bt.block_sizes[gid],
                    bt.cp_rank,
                    spec.dcp_size,
                    bt.cp_interleave,
                    spec.parallel_drafting_token_id,
                    spec.num_query_per_req,
                    spec.num_speculative_steps,
                    spec.max_num_reqs,
                    spec.max_num_tokens,
                    spec.max_model_len,
                    spec.sample_from_anchor,
                    1,
                )
            s = side.ctx_slots[i][:n]
            for group in spec.attn_groups[gid]:
                if group.kernel_slot_mapping is not None:
                    s = group.map_to_kernel_slot_mapping(s, out=side.kslots[i][:n])
                    break
            slots.append(s)
        if spec._layer_group_idx is not None:
            ctx_slots = [slots[g] for g in spec._layer_group_idx]
        else:
            ctx_slots = slots[0]
        positions = side.ctx_pos[:n]
        if ticket is not None:
            positions._sd_ctx_offer = ticket
        spec.model.precompute_and_store_context_kv(
            spec.hidden_states[:n], positions, ctx_slots
        )
        if early_health is not None:
            # This stream ran ahead of the vocabulary head: sample the health
            # word here, after the store, and keep its copy off main.
            # after_step then finds the sample staged.
            early_health.stage_health_sample_off_main()
        if ticket is not None and ticket.released:
            # Defer the record until a late decline. Only replay reads done.
            side.pending = ticket
        else:
            side.done.record(stream)
    side.ready_stream = stream
    side.ready = True


def _wrap_set_attn(stock):
    @functools.wraps(stock)
    def set_attn(self, *args, **kwargs):
        out = stock(self, *args, **kwargs)
        if lever_on(SIDECTX) and _side(self) is None:
            setup(self, self.device)
        return out

    return set_attn


def _wrap_execute_model(stock):
    @functools.wraps(stock)
    def execute_model(self, *args, **kwargs):
        # An aborted proposal might not have reached prepare_graph_replay.
        prev = _side(self.speculator) if self.speculator is not None else None
        if prev is not None and getattr(prev, "pending", None) is not None:
            query_ticket.join(prev)
            prev.ready = False
        out = stock(self, *args, **kwargs)
        # (scheduler_output, intermediate_tensors, dummy_run, ...)
        dummy = kwargs.get("dummy_run", args[2] if len(args) > 2 else False)
        side = _side(self.speculator) if self.speculator is not None else None
        if side is not None:
            side.ready = False
            if lever_on(SIDECTX) and not dummy:
                launch(self)
        return out

    return execute_model


def _wrap_prepare_graph_forward(stock):
    @functools.wraps(stock)
    def _prepare_graph_forward(self, num_reqs, attn_metadata):
        if _side(self) is None or not lever_on(SIDECTX):
            return stock(self, num_reqs, attn_metadata)
        # Captured without the context work (the side stream or the replay's
        # stock-order fallback does it).
        self.prepare_context_anchor(
            num_reqs, self.target_input_buffers.query_start_loc, self._num_rejected
        )
        if attn_metadata is not None and self.supports_decode_metadata_update:
            self._update_draft_decode_metadata(attn_metadata, num_reqs)

    return _prepare_graph_forward


def _wrap_prepare_graph_replay(stock):
    @functools.wraps(stock)
    def _prepare_graph_replay(
        self,
        input_batch,
        num_graph_reqs,
        last_hidden_states,
        aux_hidden_states,
        num_rejected,
        dummy_run,
    ):
        side = _side(self)
        if side is None or not lever_on(SIDECTX):
            if getattr(side, "pending", None) is not None:
                query_ticket.join(side)
                side.ready = False
            return stock(
                self,
                input_batch,
                num_graph_reqs,
                last_hidden_states,
                aux_hidden_states,
                num_rejected,
                dummy_run,
            )
        n = input_batch.num_tokens
        num_context = self._num_graph_context_tokens(num_graph_reqs)
        if side.ready and not dummy_run and n == num_context:
            side.ready = False
            event = getattr(num_rejected, "_sd_query_release", None)
            if getattr(side, "pending", None) is not None:
                can_reuse = (
                    self._num_rejected is None and not _VERIFY and num_graph_reqs == 1
                )
                query_ticket.join(
                    side, input_batch, num_rejected, event if can_reuse else None
                )
            else:
                torch.cuda.current_stream().wait_event(side.done)
            if event is not None:
                del num_rejected._sd_query_release
                if self._num_rejected is None and not _VERIFY:
                    num_rejected._sd_prep_release = (event, side.ready_stream)
            if self._num_rejected is not None:
                num_reqs = input_batch.num_reqs
                self._num_rejected[:num_reqs].copy_(num_rejected[:num_reqs])
            if _VERIFY:
                _verify(self, side, n, aux_hidden_states, num_rejected)
            return None
        if getattr(side, "pending", None) is not None:
            query_ticket.join(side)
        side.ready = False
        # Stock order: the stock staging and fallbacks, then the context work
        # the captured graph leaves out.
        stock(
            self,
            input_batch,
            num_graph_reqs,
            last_hidden_states,
            aux_hidden_states,
            num_rejected,
            dummy_run,
        )
        rows = min(n, num_context)
        if rows:
            self.hidden_states[:rows].copy_(
                self.model.combine_hidden_states(self._aux_staging[:rows])
            )
            self._precompute_context_kv(0, rows, dummy_run)
        return None

    return _prepare_graph_replay


def _verify(spec, side, n, aux_hidden_states, num_rejected) -> None:
    acc = getattr(side, "_vacc", None)
    if acc is None:
        acc = side._vacc = torch.zeros(4, dtype=torch.int64, device=spec.device)
        side._vsteps = 0
    ref = spec.model.combine_hidden_states(
        torch.cat([h[:n] for h in aux_hidden_states], dim=-1)
    )
    valid = n - num_rejected[0].to(torch.int64)
    rows = torch.arange(n, device=spec.device) < valid
    acc[0] += (ref.view(torch.int16) != spec.hidden_states[:n].view(torch.int16)).sum()
    acc[1] += ((spec.context_positions[:n] != side.ctx_pos[:n]) & rows).sum()
    acc[2] += (
        (spec._context_slot_mappings[:, :n] != side.ctx_slots[:, :n]) & rows[None, :]
    ).sum()
    acc[3] += valid
    side._vsteps += 1
    if side._vsteps % 256 == 0:
        h, p, sl, v = acc.tolist()
        logger.info(
            "SIDECTX verify: %d steps, %d valid context rows, mismatches: fc %d, "
            "positions %d, slots %d",
            side._vsteps, v, h, p, sl,
        )  # fmt: skip
