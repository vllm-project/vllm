# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Use the verifier inputs prepared by Kimi's delayed C1 combine."""

import os

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    RejectionSampler,
    get_max_chunk_logits,
)

logger = init_logger(__name__)


@triton.jit
def _combine_verify_ids(ids, last, drafts, lens, prefill, indices, samples):
    row = tl.arange(0, 8)
    seq_len = tl.load(lens)
    prefix = tl.load(prefill)
    first = tl.load(ids)
    anchor = tl.load(last).to(tl.int32)
    draft = tl.load(drafts + row - 1, mask=row > 0, other=0).to(tl.int32)
    proposed = tl.where(row == 0, anchor, draft)
    # The target replay expects the prompt tail unchanged, as in
    # _combine_sampled_and_draft_tokens_kernel. The verifier receives -1
    # for every placeholder past the first input, as in gather_draft_sampled.
    valid = seq_len - 8 >= prefix
    update = tl.where(row == 0, valid, seq_len > prefix)
    tl.store(ids + row, proposed, mask=update)
    tl.store(indices + row, row)
    held = tl.where(row == 0, first, -1)
    tl.store(samples + row, tl.where(valid, proposed, held))


@triton.jit
def _combine_verify_ids_commit(
    ids,
    last,
    drafts,
    lens,
    prefill,
    indices,
    samples,
    src,
    dst,
    size,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid == 0:
        _combine_verify_ids(ids, last, drafts, lens, prefill, indices, samples)
    else:
        off = (pid - 1) * BLOCK + tl.arange(0, BLOCK)
        valid = off < size
        words = tl.load(src + off, mask=valid, other=0)
        tl.store(dst + off, words, mask=valid)


@triton.jit(debug=True)
def _combine_verify_ids_embed(
    ids,
    last,
    drafts,
    lens,
    prefill,
    indices,
    samples,
    src,
    dst,
    size,
    ncommit,
    table,
    hidden,
    epoch,
    projection,
    panel,
    receipts,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    COMMIT: tl.constexpr,
    NWORDS: tl.constexpr,
):
    """K31_EAGER_EMBED=1: _combine_verify_ids_commit followed, in the same
    launch, by the FULL target graph's first kernel (embedding._embed_begin):
    program e of the embedding takes the same token as the stock path, the
    ID the combine stores for its row (or the unchanged ID), never reading
    another program's output."""
    pid = tl.program_id(0)
    if pid == 0:
        _combine_verify_ids(ids, last, drafts, lens, prefill, indices, samples)
    elif pid <= ncommit:
        if COMMIT:
            off = (pid - 1) * BLOCK + tl.arange(0, BLOCK)
            inside = off < size
            words = tl.load(src + off, mask=inside, other=0)
            tl.store(dst + off, words, mask=inside)
    else:
        e = pid - 1 - ncommit
        if e == 0:
            tl.store(epoch, (tl.load(epoch).to(tl.int64) + 1).to(tl.int32))
        row = e // (7168 // BLOCK)
        # _combine_verify_ids for this row only.
        seq_len = tl.load(lens)
        prefix = tl.load(prefill)
        if row == 0:
            update = seq_len - 8 >= prefix
            proposed = tl.load(last).to(tl.int32)
        else:
            update = seq_len > prefix
            proposed = tl.load(drafts + row - 1).to(tl.int32)
        token = tl.where(update, proposed, tl.load(ids + row))
        # embedding._embed_begin's body as program e.
        valid = (token >= 0) & (token < N)
        tl.device_assert(valid, "Kimi C1 embedding index outside vocabulary")
        token = tl.where(valid, token, 0)
        lane = tl.arange(0, BLOCK)
        if receipts is not None:
            tl.static_assert(NWORDS % BLOCK == 0 and NWORDS <= 8 * 7168)
            if e < NWORDS // BLOCK:
                tl.store(receipts + e * BLOCK + lane, 0)
        col = e % (7168 // BLOCK) * BLOCK + lane
        vector = tl.load(table + token * 7168 + col)
        tl.store(hidden + e * BLOCK + lane, vector)
        if projection is not None:
            projected = tl.load(
                projection + token * 6288 + col, mask=col < 6288, other=0
            )
            tl.store(panel + row * 6288 + col, projected, mask=col < 6288)


def _launch_with_embed(
    runner, ids, last, drafts, lens, prefix, indices, samples, plan, poll=None
):
    """The combine (+ table commit) carrying the FULL target replay's step
    start, when run_fullgraph armed it for this replay. False: not carried.
    ``poll`` (K31_REJOIN_POLL): the prep stream's (flag, generation); the
    launch then carries main's join with the prep stream as well."""
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import embedding

    if not embedding.eager_enabled():
        return False
    manager = getattr(runner, "cudagraph_manager", None)
    bound = getattr(manager, "_sd_eager_embed", None)
    eager = bound[0] if bound is not None else None
    if (
        eager is None
        or not eager.armed
        or eager.done
        or eager.ids.data_ptr() != ids.data_ptr()
        or eager.ids.dtype != ids.dtype
        or eager.dst.device != ids.device
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    block = 256
    if plan is not None:
        _, src, dst = plan
        ncommit = triton.cdiv(dst.numel(), block)
        size = dst.numel()
    else:
        src = dst = ids
        ncommit = size = 0
    if poll is not None:
        from vllm.models.kimi_k3.amd.specialized_decode.levers import rejoin_poll

        rejoin_poll.launch(
            poll, ids, last, drafts, lens, prefix, indices, samples, src, dst,
            size, ncommit, eager, runner.req_states.num_computed_tokens.gpu, block,
            plan is not None,
        )  # fmt: skip
        eager.done = True
        logger.info_once("K31_REJOIN_POLL joined the prep stream in the combine")
        return True
    _combine_verify_ids_embed[(1 + ncommit + eager.grid,)](
        ids, last, drafts, lens, prefix, indices, samples, src, dst, size, ncommit,
        eager.table, eager.dst, eager.epoch, eager.projection, eager.out,
        eager.receipts, N=eager.table.shape[0], BLOCK=block,
        COMMIT=plan is not None, NWORDS=eager.nwords, num_warps=1,
    )  # fmt: skip
    eager.done = True
    logger.info_once("K31_EAGER_EMBED carried the target step start in the combine")
    return True


def _commit_plan(runner, ids):
    """Only after the FULL replay path has joined prep back to main."""
    from vllm.models.kimi_k3.amd.specialized_decode.levers import (
        DRAFTMETA,
        preparation_on,
    )

    p = getattr(runner, "_sd_prep", None)
    if (
        not p
        or not p.active
        or p.pending is not None
        or not preparation_on(DRAFTMETA)
        or not p.rejoin
        or not p.serial
        or not p.on_main
        or not p.staged
        or p.rows != 1
        or len(p.draft) != 1
        or len(p.staging) != 1
        or p.bt is not runner.block_tables
        or p.draft[0] != p.gt
        or p.draft != runner.speculator.draft_kv_cache_group_ids
        or p.gt + 1 != len(p.bt.input_block_tables)
        or p.forward != torch.cuda.current_stream()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    src = p.staging[0]
    dst = p.bt.input_block_tables[p.gt]
    if (
        src.shape != dst.shape
        or dst.ndim != 2
        or dst.shape[0] != 1
        or not 0 < dst.numel() <= 262144
        or src.dtype != torch.int32
        or dst.dtype != torch.int32
        or not src.is_contiguous()
        or not dst.is_contiguous()
        or src.device != ids.device
        or dst.device != ids.device
        or not src.is_cuda
        or abs(src.data_ptr() - dst.data_ptr()) < dst.numel() * 4
    ):
        return None
    return p, src, dst


def prepare(runner, ids, last, drafts, lens, prefix, indices, steps, num_logits, nnew):
    # Only called during same-request C1 pure decode on sideprep's full graph.
    # This fixes query_start_loc and cu_num_logits to [0, 8] and the single
    # request slot to zero. prepare_pos_seq_lens therefore wrote
    # positions[i] == seq_len - 8 + i. Every expanded local index equals i.
    if (
        num_logits != 8
        or steps != 7
        or nnew != 1
        or runner.max_num_reqs != 1
        or runner.decode_query_len != 8
        or runner.pcp_manager is not None
        or runner.batch_sharder is not None
        or runner.adaptive_verification is not None
        or runner.fast_prefill is not None
        or ids.numel() < 8
        or ids.dtype != torch.int32
        or not ids.is_contiguous()
        or last.numel() != 1
        or drafts.shape != (1, 7)
        or not drafts.is_contiguous()
        or lens.numel() != 1
        or prefix.numel() != 1
    ):
        return None
    # The exact indices tensor lives with the input batch through sampling.
    # A different batch or an operation replacing this tensor loses the marker.
    samples = ids.new_empty(8)
    indices._sd_verify_ids = samples

    def launch():
        # K31_REJOIN_POLL: sideprep published the prep stream's generation
        # instead of making main wait. Single use: every other launch below
        # restores the stock wait first.
        p = getattr(runner, "_sd_prep", None)
        poll = getattr(p, "rejoin_poll", None) if p else None
        if poll is not None:
            p.rejoin_poll = None  # type: ignore[union-attr]
        if os.getenv("K31_VERIFY_TABLE") == "1":
            plan = _commit_plan(runner, ids)
            if _launch_with_embed(
                runner, ids, last, drafts, lens, prefix, indices, samples, plan, poll
            ):
                if plan is not None:
                    plan[0].staged = False
                return
        if poll is not None:
            torch.cuda.current_stream().wait_stream(p.stream)  # type: ignore[union-attr]
            if plan is not None:
                # Main has finished the previous draft and waited on prep's
                # gather. The FULL target uses only the other cache groups.
                # Both table tensors persist through every dependent graph.
                p, src, dst = plan
                block = 256
                _combine_verify_ids_commit[(1 + triton.cdiv(dst.numel(), block),)](
                    ids,
                    last,
                    drafts,
                    lens,
                    prefix,
                    indices,
                    samples,
                    src,
                    dst,
                    dst.numel(),
                    BLOCK=block,
                    num_warps=1,
                )
                p.staged = False
                logger.info_once("K31_VERIFY_TABLE copied the draft block table")
                return
        _combine_verify_ids[(1,)](
            ids, last, drafts, lens, prefix, indices, samples, num_warps=1
        )

    return launch


def _counts_enabled(verify):
    # The synthetic and real rejection paths both end in insert_resampled.
    return (
        os.getenv("K31_VERIFY_COUNTS") == "1"
        and type(verify) is RejectionSampler
        and verify.num_speculative_steps == 7
        and not verify.enable_adaptive_verification
        and verify.watermark_key is None
        and verify.fly_window_size == 0
        and not verify.use_block_verification
        and type(verify.sampler) is Sampler
        and verify.sampler.trace_replay_state is None
    )


def _count_metadata(verify, logits, batch, cache):
    if not logits.is_cuda or not _counts_enabled(verify):
        return None
    sampler = verify.sampler
    lens = batch.seq_lens
    prefill = sampler.req_states.prefill_len.gpu
    expanded = batch.expanded_idx_mapping
    starts = batch.cu_num_logits
    if (
        lens.shape != (1,)
        or lens.dtype != torch.int32
        or prefill.shape != (1,)
        or prefill.dtype != torch.int32
        or starts.shape != (2,)
        or starts.dtype != torch.int32
        or not starts.is_contiguous()
        or expanded.shape != (8,)
        or expanded.dtype != torch.int64
        or not expanded.is_contiguous()
    ):
        return None
    if os.getenv("K31_VERIFY_WARMUP") == "1":
        # Match the warmed signature, including aligned pointer specialization.
        key = (
            min(logits.shape[1], cache.values.shape[-1]),
            sampler.use_fp64_gumbel,
            logits.device,
        )
        if (
            getattr(verify, "_sd_counts_warm", None) != key
            or starts.data_ptr() % 16
            or expanded.data_ptr() % 16
            or lens.data_ptr() % 16
            or prefill.data_ptr() % 16
            or sampler.sampling_states.temperature.gpu.data_ptr() % 16
        ):
            return None
    return lens, prefill, lens.new_empty(1)


def _fused_args(verify, logits, batch, cache, samples, counts):
    """The positional operands of ``rejection_sample``, as
    RejectionSampler._verify passes them for this chunk."""
    sampler = verify.sampler
    return (
        logits,
        cache,
        samples,
        batch.cu_num_logits,
        batch.positions,
        batch.idx_mapping,
        batch.expanded_idx_mapping,
        batch.expanded_local_pos,
        sampler.sampling_states.temperature.gpu,
        sampler.sampling_states.seeds.gpu,
        verify.num_speculative_steps,
        verify.synthetic_conditional_rates,
    )


def _fused_verify(verify, logits, batch, cache, samples, counts):
    """K31_FUSED_VERIFY=2: RejectionSampler._verify for this one-request C1
    chunk with rejection_sample as one launch (fused_verify). None keeps the
    stock _verify."""
    from vllm.models.kimi_k3.amd.specialized_decode.levers import fused_verify
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
        rejection_sample,
    )

    sampler = verify.sampler
    vocab = logits.shape[-1]
    if cache is not None:
        vocab = min(vocab, cache.values.size(-1))
    if (
        not fused_verify.enabled()
        or not logits.is_cuda
        or verify.use_block_verification
        or verify.fly_window_size != 0
        or verify.watermark_key is not None
        or sampler.trace_replay_state is not None
        or logits.ndim != 2
        or samples.shape != (8,)
        or batch.idx_mapping.shape != (1,)
        or batch.cu_num_logits.shape != (2,)
        or batch.expanded_idx_mapping.shape != (8,)
        or batch.expanded_local_pos.shape != (8,)
        or not fused_verify.supported(
            logits.shape[0],
            verify.num_speculative_steps,
            vocab,
            sampler.use_fp64_gumbel,
        )
    ):
        return None
    # The rest of RejectionSampler._verify, from apply_sampling_params on.
    processed = sampler.apply_sampling_params(
        logits,
        batch.expanded_idx_mapping,
        batch.idx_mapping,
        batch.idx_mapping_np,
        batch.positions,
        samples,
        batch.expanded_local_pos,
        batch.seq_lens_cpu_upper_bound.numpy(),
    )
    args = _fused_args(verify, processed, batch, cache, samples, counts)
    if (
        processed.ndim == 2
        and processed.stride(-1) == 1
        and (
            os.getenv("K31_VERIFY_WARMUP") != "1"
            or fused_verify.is_warm(args, count_metadata=counts)
        )
    ):
        out = fused_verify.run(args, counts)
        logger.info_once("K31_FUSED_VERIFY verified C1 drafts in one launch")
        return out
    # Never compile in the measured path: the stock launches are warm.
    (
        target_logits,
        draft_logits,
        draft_sampled,
        cu_num_logits,
        positions,
        idx_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        seeds,
        num_steps,
        rates,
    ) = args
    return rejection_sample(
        target_logits,
        draft_logits,
        draft_sampled,
        cu_num_logits,
        positions,
        idx_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        seeds,
        num_steps,
        rates,
        use_fp64=False,
        count_metadata=counts,
    )


def sample(verify, logits, batch, cache, samples):
    """One whole verification chunk, with the standard sampler and counts."""
    if (
        type(verify) is not RejectionSampler
        or verify.num_speculative_steps != 7
        or verify.enable_adaptive_verification
        or verify.watermark_key is not None
        or verify.fly_window_size != 0
        or type(cache) is not DraftLogitsCache
        or cache.row_mapping is not None
        or batch.num_reqs != 1
        or batch.num_reqs_after_padding != 1
        or batch.num_tokens != 8
        or batch.num_tokens_after_padding != 8
        or batch.num_draft_tokens != 7
        or batch.has_structured_output_reqs
        or batch.has_prefill
        or batch.pcp is not None
        or batch.idx_mapping_np.shape != (1,)
        or batch.idx_mapping_np[0] != 0
        or batch.cu_num_logits_np.shape != (2,)
        or batch.cu_num_logits_np[0] != 0
        or batch.cu_num_logits_np[1] != 8
        or logits.shape[0] != 8
        or get_max_chunk_logits(logits.shape[1]) < 8
        or batch.positions.shape != (8,)
        or batch.positions.dtype != torch.int64
        or not batch.positions.is_contiguous()
    ):
        return None
    sampler = verify.sampler
    if (
        type(sampler) is not Sampler
        or sampler.return_sampling_mask
        or sampler.compute_nans
        or sampler.trace_replay_state is not None
        or len(sampler.logits_processors) != 3
        or sampler.sampling_states.num_logprobs[0] != NO_LOGPROBS
    ):
        return None
    # Keep all processors, mask and RNG logic in _verify. The sole chunk
    # starts at row zero. Its cu_num_logits is already relative to that row.
    counts = _count_metadata(verify, logits, batch, cache)
    from vllm.models.kimi_k3.amd.specialized_decode.levers import dist_verify

    fused = None
    if dist_verify.active():
        # K31_DIST_VERIFY: the rank's shard, or the gathered full logits.
        fused = dist_verify.verify(verify, logits, batch, cache, samples, counts)
        if fused is None:
            dist_verify.gather_full(logits, cache)
    if fused is None:
        fused = _fused_verify(verify, logits, batch, cache, samples, counts)
    if fused is not None:
        sampled, count = fused
    else:
        _, sampled, count = verify._verify(
            logits,
            cache,
            samples,
            batch.positions,
            batch.cu_num_logits,
            batch.idx_mapping,
            batch.idx_mapping_np,
            batch.expanded_idx_mapping,
            batch.expanded_local_pos,
            batch.seq_lens_cpu_upper_bound.numpy(),
            samples,
            count_metadata=counts,
        )
    if counts is not None:
        rejected = counts[2]
        logger.info_once("K31_VERIFY_COUNTS finalized counts during resample insertion")
    else:
        count, rejected = get_num_sampled_and_rejected(
            count,
            batch.seq_lens,
            batch.cu_num_logits,
            batch.idx_mapping,
            sampler.req_states.prefill_len.gpu,
        )
    logger.info_once("K31_VERIFY_IDS reused the combined C1 IDs in verification")
    return SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=count,
        num_rejected=rejected,
    )


@torch.inference_mode()
def warmup(runner) -> None:
    """Compile the delayed C1 launches without executing or marking a step."""
    from types import SimpleNamespace

    import numpy as np

    from vllm.models.kimi_k3.amd.specialized_decode.levers import (
        DRAFTMETA,
        EAGERPREP,
        SIDEPREP,
        lever_on,
        post_verify,
    )

    p = getattr(runner, "_sd_prep", None)
    if (
        not p
        or not p.rejoin
        or p.active
        or p.bt is not runner.block_tables
        or len(p.staging) != 1
        or p.draft != [p.gt]
        or p.draft != runner.speculator.draft_kv_cache_group_ids
        or p.gt + 1 != len(p.bt.input_block_tables)
        or not all(lever_on(flag) for flag in (SIDEPREP, DRAFTMETA, EAGERPREP))
        or runner.max_num_reqs != 1
        or runner.decode_query_len != 8
        or torch.cuda.is_current_stream_capturing()
    ):
        return

    src, dst = p.staging[0], p.bt.input_block_tables[p.gt]
    ib, req = runner.input_buffers, runner.req_states
    ids = ib.input_ids[:8]
    if (
        src.shape != dst.shape
        or not 0 < dst.numel() <= 262144
        or dst.dtype != torch.int32
        or src.dtype != dst.dtype
        or not src.is_contiguous()
        or not dst.is_contiguous()
        or ids.dtype != torch.int32
        or req.draft_tokens.shape != (1, 7)
    ):
        return
    # Match the transient tensors from sideprep and rejection_sample. All
    # persistent pointers, strides, query settings and Mamba layout are real.
    idx = ids.new_empty(1, dtype=torch.int64)
    sampled = ids.new_empty((1, 8), dtype=torch.int64)
    count = ids.new_empty(1)
    starts, lens = ib.query_start_loc[:2], ib.seq_lens[:1]
    batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=8,
        idx_mapping=idx,
        idx_mapping_np=np.zeros(1, dtype=np.intp),
        positions=ib.positions[:8],
        query_start_loc=starts,
        seq_lens=lens,
    )
    if not post_verify.try_update(
        runner, idx, sampled, count, ids.new_empty(1), starts, lens, batch, warmup=True
    ):
        return
    _combine_verify_ids_commit.warmup(
        ids,
        req.last_sampled_tokens,
        req.draft_tokens,
        lens,
        req.prefill_len.gpu,
        ids.new_empty(8, dtype=torch.int64),
        ids.new_empty(8),
        src,
        dst,
        dst.numel(),
        BLOCK=256,
        grid=(1 + triton.cdiv(dst.numel(), 256),),
        num_warps=1,
    )
    logger.info_once("K31_VERIFY_WARMUP compiled table commit and DSpark query")
    from vllm.models.kimi_k3.amd.specialized_decode.levers import rejoin_poll

    # K31_REJOIN_POLL: allocate (uncached, synchronizing) and compile the
    # publish before any measured step.
    rejoin_poll.flag_for(ids.device)

    verify = getattr(runner, "rejection_sampler", None)
    if (
        verify is not None
        and _counts_enabled(verify)
        and verify.sampler is runner.sampler
    ):
        _warmup_counts(verify, runner.vocab_size, sampled, count, starts, lens)
    if verify is not None and verify.sampler is runner.sampler:
        _warmup_fused(runner, verify, ids, starts, lens)


def _warmup_fused(runner, verify, ids, starts, lens):
    """Compile K31_FUSED_VERIFY's launch for the C1 operands (aligned like the
    per-step tensors) without running it."""
    from types import SimpleNamespace

    from vllm.models.kimi_k3.amd.specialized_decode.levers import fused_verify

    spec = getattr(runner, "speculator", None)
    cache = getattr(spec, "draft_logits", None)
    if (
        not fused_verify.enabled()
        or type(verify) is not RejectionSampler
        or verify.use_block_verification
        or verify.fly_window_size != 0
        or verify.watermark_key is not None
        or verify.num_speculative_steps != 7
        or (cache is not None and type(cache) is not DraftLogitsCache)
    ):
        return
    sampler = verify.sampler
    dev = ids.device
    vocab = runner.vocab_size
    logits = torch.empty((8, vocab), dtype=runner.model_config.dtype, device=dev)
    batch = SimpleNamespace(
        cu_num_logits=starts.new_empty(2),
        positions=runner.input_buffers.positions[:8],
        idx_mapping=ids.new_empty(1, dtype=torch.int64),
        expanded_idx_mapping=ids.new_empty(8, dtype=torch.int64),
        expanded_local_pos=ids.new_empty(8, dtype=torch.int32),
    )
    counts = None
    if _counts_enabled(verify):
        counts = (lens, sampler.req_states.prefill_len.gpu, lens.new_empty(1))
    vocab = vocab if cache is None else min(vocab, cache.values.size(-1))
    if not fused_verify.supported(8, 7, vocab, sampler.use_fp64_gumbel):
        return
    args = _fused_args(verify, logits, batch, cache, ids.new_empty(8), counts)
    try:
        fused_verify.run(args, counts, warmup=True)
    except Exception:
        logger.warning("K31_FUSED_VERIFY warmup failed", exc_info=True)
        return
    logger.info_once("K31_VERIFY_WARMUP compiled the fused C1 verification")
    from vllm.models.kimi_k3.amd.specialized_decode.levers import dist_verify

    if dist_verify.active() and cache is not None:
        try:
            dist_verify.warm(verify, logits, cache, ids.new_empty(8), batch, counts)
        except Exception:
            logger.warning("K31_DIST_VERIFY warmup failed", exc_info=True)
            return
        logger.info_once("K31_VERIFY_WARMUP compiled the shard verification")


def _warmup_counts(verify, vocab_size, sampled, count, starts, lens):
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
        RESAMPLE_BLOCK_SIZE,
        _insert_resampled_kernel,
    )

    sampler = verify.sampler
    fp64 = sampler.use_fp64_gumbel
    blocks = triton.cdiv(vocab_size, RESAMPLE_BLOCK_SIZE)
    argmax = sampled.new_empty((1, blocks))
    maxima = count.new_empty(
        (1, blocks), dtype=torch.float64 if fp64 else torch.float32
    )
    _insert_resampled_kernel.warmup(
        sampled,
        sampled.stride(0),
        count,
        argmax,
        argmax.stride(0),
        maxima,
        maxima.stride(0),
        blocks,
        starts,
        sampled.new_empty(8),
        sampler.sampling_states.temperature.gpu,
        PADDED_RESAMPLE_NUM_BLOCKS=triton.next_power_of_2(blocks),
        seq_lens_ptr=lens,
        prefill_len_ptr=sampler.req_states.prefill_len.gpu,
        num_rejected_ptr=count.new_empty(1),
        grid=(1,),
    )
    verify._sd_counts_warm = (vocab_size, fp64, sampled.device)
    logger.info_once("K31_VERIFY_WARMUP compiled fused resample counts")
