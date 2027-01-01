# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``VLLM_K31_BEAT_SIDEPREP``: the next target step's input prep overlapped with
the drafter (ROCm, c1).

A c1 step ends with the drafter's FULL graph (~0.7 ms of small launches); the
next ``execute_model`` then runs ~27 small prep launches (H2D copies,
positions, block tables, slot mappings, Mamba align, KDA / DSA metadata,
~140 us) before the target replay. The host queues them while the drafter
still runs, so here ``execute_model`` runs on a side stream that waits only
for the drafter's inputs (an event recorded just before the drafter replay),
and the target replay waits for the drafter (an event recorded when
``execute_model`` starts).

What the running drafter reads that the prep writes is kept apart:
- the drafter's block-table rows (``input_block_tables`` of its KV groups):
  the prep gathers them into staging rows, copied in after the drafter;
- the drafter's slot-mapping rows: the prep's slot mappings cover only the
  target's groups (the drafter's groups are the trailing ones; the target
  forward does not read them);
- ``combine_sampled_and_draft_tokens`` (input ids from this step's drafts,
  logits indices) launches right before the target replay, after the drafter.
With K31_VERIFY_IDS=1, the delayed C1 combine can also produce the verifier's
IDs. Any step that is not a one-request FULL replay waits for the drafter
before its prep (stock order). Under decode_backend=latency_specialized only."""

import functools
import os

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.specialized_decode.levers import (
    SIDECTX,
    SIDEPREP,
    lever_on,
)

logger = init_logger(__name__)

_MARK = "__sd_sideprep__"
# VLLM_K31_SIDEPREP_PROBE=1: when the host reaches execute_model, relative to the
# drafter's end (an event on an idle stream vs the drafter-done event), logged
# every 256 steps: > 0 = the host was early (overlap possible).
_PROBE = os.getenv("VLLM_K31_SIDEPREP_PROBE", "0") == "1"


def _prep_stream(runner):
    """Use the other HIP priority pool to avoid sharing a busy forward queue."""
    dev = runner.device
    if (
        os.getenv("K31_PREP_PRIORITY") == "1"
        and os.getenv("K31_DRAFT_REJOIN") == "1"
        and os.getenv("K31_SHARED_PREP_STREAM") == "1"
        and runner.speculator.max_num_reqs == 1
        and runner.speculator.dp_size == 1
        and runner.speculator.num_query_per_req == 7
        and runner.speculator.num_speculative_steps == 7
    ):
        # Distinct PyTorch streams at the same priority can serialize on
        # one hardware queue. Keep the same event edges and tensor owners.
        main = torch.cuda.current_stream(device=dev)
        desired = -1 if main.priority == 0 else 0
        try:
            stream = torch.cuda.Stream(device=dev, priority=desired)
        except RuntimeError:
            logger.warning("K31_PREP_PRIORITY unavailable, using normal prep stream")
        else:
            logger.info(
                "K31_PREP_PRIORITY=1 forward priority %d, prep priority %d",
                main.priority,
                stream.priority,
            )
            return stream
    return torch.cuda.Stream(device=dev)


def _output_priority(runner, prep) -> None:
    """Choose the output-copy stream once before the first real execution.

    Keep its own stream and all AsyncOutput events. A separate logical
    stream at the default priority can share the forward HIP queue.
    """
    if (
        os.getenv("K31_OUTPUT_COPY_PRIORITY") != "1"
        or os.getenv("K31_PREP_PRIORITY") != "1"
        or os.getenv("K31_SHARED_PREP_STREAM") != "1"
        or not prep.rejoin
        or not lever_on(SIDECTX)
        or not torch.version.hip
        or getattr(runner.speculator, "_sd_side", None) is None
        or runner.batch_sharder is not None
        or runner.adaptive_verification is not None
        or runner.parallel_config.data_parallel_size != 1
        or runner.parallel_config.tensor_parallel_size != 8
        or runner.parallel_config.pipeline_parallel_size != 1
        or runner.dcp_size != 1
        or runner.max_num_reqs != 1
        or runner.speculator.max_num_reqs != 1
        or runner.speculator.dp_size != 1
        or runner.speculator.num_query_per_req != 7
        or runner.speculator.num_speculative_steps != 7
        or runner.speculative_config is None
        or not runner.speculative_config.use_dspark()
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    main = torch.cuda.current_stream(device=runner.device)
    old = runner.output_copy_stream
    priority = prep.stream.priority
    if (
        vars(runner).get("main_stream", main) != main
        or priority == main.priority
        or old.priority != main.priority
        or old.device != main.device
        or prep.stream.device != main.device
    ):
        return
    try:
        stream = torch.cuda.Stream(device=runner.device, priority=priority)
    except RuntimeError:
        logger.warning("K31_OUTPUT_COPY_PRIORITY unavailable, keeping output stream")
        return
    if (
        stream.priority != priority
        or stream.device != main.device
        or stream in (main, old, prep.stream, runner.speculator._sd_side.stream)
    ):
        return
    # Order even a previous warmup copy before the handover. This stream
    # stays owned by the runner for all requests, including prefill.
    stream.wait_stream(old)
    runner.output_copy_stream = stream
    logger.info(
        "K31_OUTPUT_COPY_PRIORITY=1 forward priority %d, output priority %d",
        main.priority,
        priority,
    )


def can_share_query_event(runner, batch, *, preparing=None) -> bool:
    """A single C1 verification with the actual context work on the prep stream."""
    from vllm.models.kimi_k3.amd.specialized_decode.levers import sidectx
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    p = _prep_of(runner)
    spec = runner.speculator
    side = getattr(spec, "_sd_side", None)
    if (
        p is None
        or p.stream is None
        or not p.rejoin
        or not p.on_main
        or p.active
        or p.have_ready
        or p.kept is None
        or p.kept.input_batch is not batch
        or p.kept.num_spec_tokens_to_schedule != 7
        or type(spec) is not DSparkSpeculator
        or spec._num_rejected is not None
        or not getattr(runner.model_state, "_align_mode", False)
        or runner.model_state.recoverssm is not None
        or (spec.supports_mm_inputs and runner.model_state.supports_mm_inputs)
        or spec.acceptance_estimator is not None
        or spec.draft_logits is None
        or spec.draft_logits.row_mapping is not None
        or len(spec.draft_kv_cache_group_ids) != 1
        or spec.block_tables is not p.bt
        or spec.max_num_reqs != 1
        or spec.num_query_per_req != 7
        or spec.num_speculative_steps != 7
        or not spec.sample_from_anchor
        or side is None
        or (
            (not side.ready or getattr(side, "ready_stream", None) is not p.stream)
            if preparing is None
            else preparing is not p.stream
        )
        or sidectx._VERIFY
        or not lever_on(SIDECTX)
        or not lever_on(SIDEPREP)
        or os.getenv("K31_DFLASH_PAD") != "1"
        or not torch.version.hip
        or torch.cuda.is_current_stream_capturing()
        or runner.max_num_reqs != 1
        or runner.parallel_config.tensor_parallel_size != 8
        or runner.dp_size != 1
        or runner.dcp_size != 1
        or runner.pp_handler is not None
        or runner.pcp_manager is not None
        or runner.adaptive_verification is not None
        or runner.batch_sharder is not None
        or runner.check_ep_fault
        or runner.aux_output_connector is not None
    ):
        return False
    main = runner.main_stream
    out = runner.output_copy_stream
    return (
        torch.cuda.current_stream() == main == p.forward
        and out not in (main, p.stream)
        and main != p.stream
        and main.device == out.device == p.stream.device
        and out.priority == p.stream.priority < main.priority
    )


def _take_release(p, batch, rejected):
    # Only a successful query reuse followed by the context handoff can
    # reach this point with a release. Consume before checking late fallbacks.
    release = getattr(rejected, "_sd_prep_release", None)
    if release is None:
        return None
    del rejected._sd_prep_release
    event, stream = release
    if (
        stream is p.stream
        and p.kept is not None
        and p.kept.input_batch is batch
        and p.forward == torch.cuda.current_stream()
        and not torch.cuda.is_current_stream_capturing()
    ):
        return event, stream, p.forward
    return None


class _Prep:
    def __init__(self, runner):
        bt = runner.block_tables
        spec = runner.speculator
        dev = runner.device
        self.stream = _prep_stream(runner)
        self.ready = torch.cuda.Event()  # drafter inputs consumed (before replay)
        self.done = torch.cuda.Event()  # drafter (and its eager tail) done
        self.have_ready = False
        self.output_release = None
        self.ready_reqs = ()
        self.active = False
        self.serial = False
        self.rejoin = os.getenv("K31_DRAFT_REJOIN", "0") == "1"
        self.forward = None
        self.on_main = False
        self.pending = None
        self.bt = bt
        draft = list(spec.draft_kv_cache_group_ids)
        g = bt.num_kv_cache_groups
        self.ok = sorted(draft) == list(range(g - len(draft), g)) and len(draft) < g
        self.gt = g - len(draft)
        self.draft = draft
        self.staging = [torch.zeros_like(bt.input_block_tables[i]) for i in draft]
        ptrs = [t.data_ptr() for t in bt.input_block_tables]
        for i, gid in enumerate(draft):
            ptrs[gid] = self.staging[i].data_ptr()
        self.gather_ptrs = torch.tensor(ptrs, dtype=torch.uint64, device=dev)
        self.staged = False
        # the last side step's execute_model_state (``_wrap_execute_model``)
        self.kept = None


def _get(runner):
    p = getattr(runner, "_sd_prep", None)
    if p is None:
        spec = getattr(runner, "speculator", None)
        if spec is None or not hasattr(spec, "draft_kv_cache_group_ids"):
            return None
        if getattr(runner, "pcp_manager", None) is not None or runner.dcp_size != 1:
            runner._sd_prep = False
            return None
        if (
            getattr(runner, "uses_inputs_embeds", False)
            or getattr(runner, "fast_prefill", None) is not None
        ):
            # execute_model reads input_ids (embedding lookup / fast-prefill
            # copies) before the target replay, but the deferred combine only
            # writes them right before it: the stale ids would be embedded.
            logger.info(
                "Side-stream prep off: inputs_embeds / fast prefill read input "
                "ids before the target replay (use --language-model-only)"
            )
            runner._sd_prep = False
            return None
        p = _Prep(runner)
        if not p.ok:
            logger.info("Side-stream prep off: drafter KV groups are not the last ones")
            runner._sd_prep = False
            return None
        _output_priority(runner, p)
        runner._sd_prep = p
        _patch_block_tables(runner.block_tables, p)
        if p.rejoin:
            logger.info("K31_DRAFT_REJOIN enabled for full C1 graph replay")
        logger.info(
            "Side-stream prep on: target prep overlaps the drafter (%d target, %d "
            "drafter KV groups)", p.gt, len(p.draft),
        )  # fmt: skip
    return p or None


_RUNNER = None  # the runner whose speculator records the drafter events


def install_late() -> None:
    """After sidectx (its replay wrapper waits for the side context work)."""
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

    method = "_prepare_graph_replay"
    stock = DFlashSpeculator.__dict__.get(method)
    if stock is not None and not getattr(stock, _MARK, False):
        wrapped = _wrap_prepare_graph_replay(stock)
        setattr(wrapped, _MARK, True)
        setattr(DFlashSpeculator, method, wrapped)


def install() -> None:
    """Before sidectx (its execute_model wrapper must be the outer one)."""
    import vllm.v1.worker.gpu.model_runner as mr
    from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    for owner, name, make in (
        (GPUModelRunner, "execute_model", _wrap_execute_model),
        (GPUModelRunner, "prepare_inputs", _wrap_prepare_inputs),
        (ModelCudaGraphManager, "run_fullgraph", _wrap_run_fullgraph),
    ):
        stock = owner.__dict__.get(name)
        if stock is not None and not getattr(stock, _MARK, False):
            wrapped = make(stock)
            setattr(wrapped, _MARK, True)
            setattr(owner, name, wrapped)
    if os.getenv("K31_QUERY_EVENT") == "1":
        sample = GPUModelRunner.sample_tokens
        if not getattr(sample, _MARK, False):
            wrapped = _wrap_query_step(sample)
            setattr(wrapped, _MARK, True)
            GPUModelRunner.sample_tokens = wrapped  # type: ignore[method-assign]
    if not getattr(mr.combine_sampled_and_draft_tokens, _MARK, False):
        mr.combine_sampled_and_draft_tokens = _wrap_combine(
            mr.combine_sampled_and_draft_tokens
        )


def _prep_of(runner):
    p = getattr(runner, "_sd_prep", None)
    return p if p else None


def _drop_release(p):
    if getattr(p, "output_release", None) is not None:
        p.output_release = None
        p.have_ready = False


def _wrap_query_step(stock):
    @functools.wraps(stock)
    def sample_tokens(self, *args, **kwargs):
        try:
            return stock(self, *args, **kwargs)
        except BaseException:
            # A draft graph can fail after _prepare_graph_replay.
            _drop_release(_prep_of(self))
            raise

    return sample_tokens


def _wrap_execute_model(stock):
    @functools.wraps(stock)
    def execute_model(self, *args, **kwargs):
        global _RUNNER
        dummy = kwargs.get("dummy_run", args[2] if len(args) > 2 else False)
        if not lever_on(SIDEPREP) or dummy or self.speculator is None:
            _drop_release(_prep_of(self))
            return stock(self, *args, **kwargs)
        _RUNNER = self
        p = _get(self)
        if p is None or not p.have_ready:
            return stock(self, *args, **kwargs)
        p.have_ready = False
        release = getattr(p, "output_release", None)
        p.output_release = None
        so = kwargs.get("scheduler_output", args[0] if args else None)
        if not _pure_decode(so, self.speculator, p.ready_reqs):
            # A new / finished / resumed request, a prefill chunk, a batch
            # change: its request-state, block and KV-cache updates must not
            # run beside the drafter. Stock order.
            return stock(self, *args, **kwargs)
        main = torch.cuda.current_stream()
        if release is not None and (release[1] is not p.stream or release[2] != main):
            # The shared wait relies on context being ordered on this
            # specific prep stream. A changed stream uses serial prep.
            return stock(self, *args, **kwargs)
        if _PROBE:
            _probe(p)
        p.forward = main if p.rejoin else None
        p.on_main = False
        if not p.rejoin:
            p.done.record(main)
        p.stream.wait_event(p.ready if release is None else release[0])
        p.active, p.serial, p.pending, p.staged = True, False, None, False
        try:
            with torch.cuda.stream(p.stream):
                out = stock(self, *args, **kwargs)
                _flush(p)  # no replay ran (never for a FULL step)
        finally:
            p.active = False
        if not p.on_main:
            main.wait_stream(p.stream)
        # The step's tensors were allocated on the side stream and main reads
        # them after this returns (sample_tokens, the drafter's scatter), but
        # the next side prep waits only for the drafter's inputs: freed when
        # the runner drops them, the caching allocator could hand their blocks
        # to that prep while main still reads them. Held here until the next
        # side step ends, they are freed only behind a prep that waited for a
        # drafter queued after all of this step's main work.
        p.kept = getattr(self, "execute_model_state", None)
        if p.staged:
            # The drafter has finished (main waited): its rows of this step.
            for i, gid in enumerate(p.draft):
                p.bt.input_block_tables[gid][: p.rows].copy_(p.staging[i][: p.rows])
        return out

    return execute_model


def _pure_decode(so, spec, ready_reqs) -> bool:
    """The next step is the same single request's pure verify step (its
    num_speculative_tokens drafts + 1), nothing added, finished or resumed."""
    if so is None:
        return False
    n = spec.num_speculative_steps + 1
    if so.scheduled_new_reqs or so.finished_req_ids or so.preempted_req_ids:
        return False
    if getattr(so.scheduled_cached_reqs, "resumed_req_ids", None):
        return False
    if so.scheduled_encoder_inputs or so.kv_connector_metadata is not None:
        return False
    if len(so.num_scheduled_tokens) != 1 or so.total_num_scheduled_tokens != n:
        return False
    (rid,) = so.num_scheduled_tokens
    if (rid,) != ready_reqs:
        return False
    return len(so.scheduled_spec_decode_tokens.get(rid, ())) == n - 1


def _flush(p) -> None:
    """The work that must follow the drafter: wait for it, then the deferred
    combine launch."""
    if p.serial:
        return
    if p.forward is not None:
        p.done.record(p.forward)
    torch.cuda.current_stream().wait_event(p.done)
    p.serial = True
    if p.pending is not None:
        launch, p.pending = p.pending, None
        launch()


def _wrap_prepare_inputs(stock):
    @functools.wraps(stock)
    def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, *a, **k):
        p = _prep_of(self)
        if p is not None and p.active:
            from vllm.config.compilation import CUDAGraphMode

            if (
                batch_desc.cg_mode != CUDAGraphMode.FULL
                or len(batch_req_state.req_ids) != 1
            ):
                _flush(p)  # stock order for anything else
        return stock(self, scheduler_output, batch_req_state, batch_desc, *a, **k)

    return prepare_inputs


def _bound_eager(manager, desc):
    """The K31_EAGER_EMBED step start that precedes this replay, or None."""
    bound = getattr(manager, "_sd_eager_embed", None)
    if bound is None or manager.graphs.get(desc) is not bound[1]:
        return None
    return bound[0]


def _wrap_run_fullgraph(stock):
    @functools.wraps(stock)
    def run_fullgraph(self, desc):
        eager = _bound_eager(self, desc)
        try:
            return _run_fullgraph(stock, self, desc, eager)
        finally:
            if eager is not None:
                eager.done = False

    return run_fullgraph


def _run_fullgraph(stock, self, desc, eager):
    r = _RUNNER
    p = _prep_of(r) if r is not None else None
    if eager is not None:
        # The verify-ID combine below may carry this step's embedding.
        eager.done = False
        eager.armed = True
    if p is not None and p.active:
        if (
            p.forward is not None
            and not p.serial
            and p.pending is not None
            and r is not None
            and self is r.cudagraph_manager
            and torch.cuda.current_stream() == p.stream
        ):
            # The prep is typically already finished when main reaches
            # this wait. Keep combine, replay and all dependent work on
            # main. The surrounding execute_model stream context restores
            # its entry stream even if replay raises. Nothing else uses
            # the prep stream until the next draft's ready event.
            if not _prep_retired(p):
                poll = _rejoin_poll(p)
                if poll is None:
                    p.forward.wait_stream(p.stream)
                else:
                    # K31_REJOIN_POLL: the verify-ID combine below waits
                    # for this generation (or restores the stock wait).
                    f, generation = poll
                    f.publish(generation)
                    p.rejoin_poll = poll
            torch.cuda.set_stream(p.forward)
            p.serial = p.on_main = True
            launch, p.pending = p.pending, None
            try:
                launch()
            finally:
                if getattr(p, "rejoin_poll", None) is not None:
                    # Not consumed: keep main's stock order.
                    p.rejoin_poll = None
                    p.forward.wait_stream(p.stream)
        else:
            _flush(p)
    if eager is not None:
        eager.armed = False
        if not eager.done:
            # Same stream, right before the replay that lacks it.
            eager.launch()
    return stock(self, desc)


def _wrap_combine(stock):
    @functools.wraps(stock)
    def combine_sampled_and_draft_tokens(
        input_ids,
        idx_mapping,
        last_sampled_tokens,
        query_start_loc,
        seq_lens,
        prefill_len,
        draft_tokens,
        cu_num_logits,
        num_logits,
        num_new_sampled_tokens=1,
    ):
        r = _RUNNER
        p = _prep_of(r) if r is not None else None
        if p is None or not p.active or p.serial:
            return stock(
                input_ids, idx_mapping, last_sampled_tokens, query_start_loc,
                seq_lens, prefill_len, draft_tokens, cu_num_logits, num_logits,
                num_new_sampled_tokens,
            )  # fmt: skip
        from vllm.triton_utils import triton
        from vllm.v1.worker.gpu.input_batch import (
            _combine_sampled_and_draft_tokens_kernel,
        )

        assert num_new_sampled_tokens in (0, 1)
        num_reqs = idx_mapping.shape[0]
        steps = draft_tokens.shape[-1]
        logits_indices = torch.empty(
            num_logits, dtype=torch.int64, device=input_ids.device
        )

        if (
            os.getenv("K31_VERIFY_IDS", "0") == "1"
            and p.rejoin
            and num_reqs == 1
            and r is not None
        ):
            from vllm.models.kimi_k3.amd.specialized_decode.levers import verify_ids

            fused = verify_ids.prepare(
                r,
                input_ids,
                last_sampled_tokens,
                draft_tokens,
                seq_lens,
                prefill_len,
                logits_indices,
                steps,
                num_logits,
                num_new_sampled_tokens,
            )
            if fused is not None:
                p.pending = fused
                return logits_indices

        def launch():
            _combine_sampled_and_draft_tokens_kernel[(num_reqs,)](
                input_ids,
                idx_mapping,
                last_sampled_tokens,
                query_start_loc,
                seq_lens,
                prefill_len,
                draft_tokens,
                draft_tokens.stride(0),
                cu_num_logits,
                logits_indices,
                NUM_NEW_SAMPLED_TOKENS=num_new_sampled_tokens,
                BLOCK_SIZE=triton.next_power_of_2(steps + num_new_sampled_tokens),
            )

        p.pending = launch
        return logits_indices

    return combine_sampled_and_draft_tokens


def _patch_block_tables(bt, p) -> None:
    from vllm.v1.worker.gpu import block_table as btm

    stock_gather = bt.gather_block_tables
    stock_slots = bt.compute_slot_mappings

    def gather_block_tables(idx_mapping, num_reqs_padded, out=None, out_ptrs=None,
                            num_computed_tokens=None):  # fmt: skip
        if not p.active or p.serial or out is not None:
            return stock_gather(
                idx_mapping, num_reqs_padded, out=out, out_ptrs=out_ptrs,
                num_computed_tokens=num_computed_tokens,
            )  # fmt: skip
        outs = list(bt.input_block_tables)
        for i, gid in enumerate(p.draft):
            outs[gid] = p.staging[i]
        p.staged = True
        # Stock clears rows a larger batch left (rows past num_reqs) too.
        rows = max(num_reqs_padded, bt._num_dirty_rows)
        bt._num_dirty_rows = idx_mapping.shape[0]
        p.rows = rows
        got = stock_gather(
            idx_mapping, rows, out=tuple(outs), out_ptrs=p.gather_ptrs,
            num_computed_tokens=num_computed_tokens,
        )  # fmt: skip
        return tuple(t[:num_reqs_padded] for t in got)

    def compute_slot_mappings(idx_mapping, query_start_loc, positions,
                              num_tokens_padded, out=None):  # fmt: skip
        if not p.active or p.serial or out is not None:
            return stock_slots(
                idx_mapping, query_start_loc, positions, num_tokens_padded, out=out
            )
        # The target's groups only (the leading ones): the drafter's rows,
        # which the running drafter reads, stay as they are.
        sm = bt.slot_mappings
        btm._compute_slot_mappings_kernel[(p.gt, idx_mapping.shape[0] + 1)](
            sm.shape[1],
            idx_mapping,
            query_start_loc,
            positions,
            bt.block_table_ptrs,
            bt.block_table_strides,
            bt.block_sizes_tensor,
            bt.slot_mapping_enabled,
            bt.dcp_sharded,
            sm,
            sm.stride(0),
            bt.cp_rank,
            CP_SIZE=bt.cp_size,
            CP_INTERLEAVE=bt.cp_interleave,
            PAD_ID=btm.PAD_SLOT_ID,
            TRITON_BLOCK_SIZE=1024,
        )
        return sm[:, :num_tokens_padded]

    bt.gather_block_tables = gather_block_tables
    bt.compute_slot_mappings = compute_slot_mappings


def _rejoin_poll(p):
    """K31_REJOIN_POLL: (flag, generation) for a combine that joins the prep
    stream in-kernel, or None. Only the one-request verify-ID combine with the
    eager embedding (levers.verify_ids) consumes it."""
    from vllm.models.kimi_k3.amd.specialized_decode.levers import rejoin_poll

    if (
        not rejoin_poll.enabled()
        or os.getenv("K31_VERIFY_IDS") != "1"
        or os.getenv("K31_VERIFY_TABLE") != "1"
        or os.getenv("K31_EAGER_EMBED") != "1"
        or torch.cuda.is_current_stream_capturing()
        or torch.cuda.current_stream() != p.stream
    ):
        return None
    f = rejoin_poll.flag_for(p.stream.device)
    return None if f is None else (f, f.next())


def _prep_retired(p) -> bool:
    """K31_GLUE=1: when the host finds every operation queued on the prep
    stream already complete (hipStreamQuery), main needs no wait for it: all
    of its kernels and copies retired, with their release fences, before any
    later main operation is submitted. A fresh event recorded here would still
    be pending at submission and cost main a barrier packet (~4.5 us on
    MI355X); a pending prep keeps the ordinary wait."""
    if os.getenv("K31_GLUE") != "1" or torch.cuda.is_current_stream_capturing():
        return False
    if not p.stream.query():
        return False
    logger.info_once("K31_GLUE skipped the retired prep stream's rejoin wait")
    return True


def _wrap_prepare_graph_replay(stock):
    @functools.wraps(stock)
    def _prepare_graph_replay(self, *args, **kwargs):
        out = stock(self, *args, **kwargs)
        r = _RUNNER
        p = _prep_of(r) if r is not None else None
        if (
            p is not None
            and r is not None
            and lever_on(SIDEPREP)
            and r.speculator is self
        ):
            # Everything the drafter replay reads from the target's buffers has
            # been read by the eager work queued so far (SIDECTX's side work is
            # waited for in there too): the next prep may start from here.
            batch = kwargs.get("input_batch", args[0] if args else None)
            dummy = kwargs.get("dummy_run", args[5] if len(args) > 5 else False)
            ids = tuple(getattr(batch, "req_ids", ()) or ())
            if not dummy and len(ids) == 1:
                rejected = args[4] if len(args) > 4 else kwargs.get("num_rejected")
                p.output_release = _take_release(p, batch, rejected)
                if p.output_release is None:
                    p.ready.record(torch.cuda.current_stream())
                else:
                    logger.info_once("K31_QUERY_EVENT shared the C1 output release")
                p.have_ready = True
                p.ready_reqs = ids
            else:
                p.have_ready = False
        return out

    return _prepare_graph_replay


def _probe(p) -> None:
    if not hasattr(p, "_pr"):
        p._pr = {"idle": torch.cuda.Stream(device=p.staging[0].device), "q": [],
                 "lead": [], "n": 0}  # fmt: skip
    pr = p._pr
    # Finished pairs from earlier steps (both events long done by now).
    while pr["q"] and pr["q"][0][1].query():
        a, b = pr["q"].pop(0)
        pr["lead"].append(a.elapsed_time(b) * 1000.0)  # us host-arrival -> drafter end
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record(pr["idle"])  # completes ~when the host issues it (idle stream)
    b.record(torch.cuda.current_stream())  # completes when the drafter is done
    pr["q"].append((a, b))
    pr["n"] += 1
    if pr["n"] % 256 == 0 and pr["lead"]:
        v = sorted(pr["lead"])
        logger.info(
            "SIDEPREP probe: host reaches execute_model %.0f us before the drafter "
            "ends (median of %d; p10 %.0f, p90 %.0f)",
            v[len(v) // 2], len(v), v[len(v) // 10], v[9 * len(v) // 10],
        )  # fmt: skip
        pr["lead"].clear()
