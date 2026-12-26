# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep full draft publication, dispatch before target gather."""

import numpy as np
import torch


def _mode(rs):
    if rs.synthetic_conditional_rates is not None:
        return "synthetic"
    return "block" if rs.use_block_verification else "standard"


def allowed(r, b, grammar):
    s = r.sampler
    rs = r.rejection_sampler
    if (
        s is None
        or rs is None
        or grammar is not None
        or r.masked_token_ids is not None
        or r.batch_sharder is not None
        or r.pcp_manager is not None
        or r.use_pp
        or r.dp_size not in (4, 6, 8)
        or r.dcp_size != 8
        or r.vocab_size != 163840
        or rs.num_speculative_steps not in (5, 7)
        or (r.dp_size == 8 and rs.num_speculative_steps != 7)
        or rs.watermark_key is not None
        or rs.enable_adaptive_verification
        or rs.fly_window_size
        or (rs.use_block_verification and rs.synthetic_conditional_rates is not None)
        or s.use_fp64_gumbel
        or s.return_sampling_mask
        or s.compute_nans
        or s.trace_replay_state is not None
        or s.sampling_states.draft_temperature is not s.sampling_states.temperature
    ):
        return False
    n, k = b.num_reqs, rs.num_speculative_steps
    if (
        not 1 <= n <= 64
        or b.num_draft_tokens != n * k
        or len(b.logits_indices) != n * (k + 1)
        or not np.array_equal(b.cu_num_logits_np, np.arange(n + 1) * (k + 1))
        or len(b.idx_mapping) != n
        or len(b.idx_mapping_np) != n
    ):
        return False
    idx = b.idx_mapping_np
    return (
        not np.any(s.needs_logits_processing[idx])
        and not np.any(s.may_mask_logits[idx])
        and s.get_logprobs_dims(idx) is None
        and bool(np.all(s.sampling_states.temperature.np[idx] == 1.0))
    )


WIDTHS = (8, 11, 12, 13, 14, 15, 16)


def _graph_widths(cap, k, rows):
    # Only compact caches were validated at B8 and B11.
    return tuple(
        n for n in WIDTHS if n <= cap and (n >= 12 or cap <= 16) and n * (k + 1) in rows
    )


def compatible(r):
    s = r.sampler
    rs = r.rejection_sampler
    if (
        s is None
        or rs is None
        or rs.num_speculative_steps not in (5, 7)
        or r.masked_token_ids is not None
        or r._drs is not None
        or rs.watermark_key is not None
        or rs.enable_adaptive_verification
        or rs.fly_window_size
        or s.use_fp64_gumbel
        or s.return_sampling_mask
        or s.compute_nans
        or s.trace_replay_state is not None
        or s.sampling_states.draft_temperature is not s.sampling_states.temperature
    ):
        return False
    rates = rs.synthetic_conditional_rates
    return rates is None or (
        not rs.use_block_verification and rates.shape == (rs.num_speculative_steps,)
    )


def prepare(r):
    widths = WIDTHS
    from vllm.distributed import get_tp_group
    from vllm.models.kimi_k3.nvidia.specialized_decode.logits_shapes import (
        compact_seats,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import lmhead_tp4
    from vllm.triton_utils import triton

    from .pair import PeerVerifier
    from .replay import VerifyGraph

    r._k31_peer_verifier = None
    from vllm.v1.worker.gpu import drs

    if drs.DUMP is not None or not compatible(r):
        return
    if (
        not widths
        or r.dp_size not in (4, 6, 8)
        or r.dcp_size != 8
        or r.use_pp
        or r.pcp_manager is not None
        or r.batch_sharder is not None
        or r.vocab_size != 163840
        or r.speculator is None
        or r.sampler is None
        or r.rejection_sampler is None
        or lmhead_tp4.active() is not None
        or r.parallel_config.tensor_parallel_size != 8
        or not r.parallel_config.enable_expert_parallel
        or r.lora_config is not None
    ):
        return
    writer = getattr(r.speculator, "_markov_publisher", None)
    if r.dp_size != 6 and writer is not None:
        widths = writer.widths
    if writer is None or not set(widths).issubset(writer.widths):
        return
    cache = r.speculator.draft_logits
    if cache is None or cache.values is not writer.values:
        return
    k = r.rejection_sampler.num_speculative_steps
    lm = getattr(r.model, "language_model", r.model)
    lp = getattr(lm, "logits_processor", None)
    if (
        cache is None
        or cache.row_mapping is not None
        or k not in (5, 7)
        or not hasattr(lp, "head_gather")
        or lp.org_vocab_size != 163840
        or lp.soft_cap is not None
        or lp.scale != 1.0
        or lp.logits_as_input
        or not hasattr(lm, "needs_norm_in_logits")
        or lm.lm_head.tp_size != 8
        or r.model_config.dtype != torch.bfloat16
    ):
        return
    full = cache.values
    cap = len(r.sampler.sampling_states.seeds.np)
    if (
        full.dtype != torch.bfloat16
        or full.shape != (cap, k, 163840)
        or not full.is_contiguous()
        or len(r.sampler.sampling_states.temperature.np) != cap
    ):
        return
    if r.dp_size == 6:
        widths = _graph_widths(cap, k, lp.head_gather.rows)
    elif cap in compact_seats(r.dp_size, k) and cap == max(writer.widths, default=0):
        widths = tuple(n for n in widths if n * (k + 1) in lp.head_gather.rows)
    else:
        return
    if not widths or cap > 4096:
        return
    group = get_tp_group()
    if group.world_size != 8 or group.rank_in_group != lm.lm_head.tp_rank:
        raise RuntimeError("TP group and vocabulary partition disagree")
    max_reqs = max(16, triton.next_power_of_2(max(widths)))
    ver = PeerVerifier(group.device_group, cap, k, full.device, full, max_reqs)
    stream = r.cudagraph_manager.capture_stream
    stream.wait_stream(torch.cuda.current_stream())
    graphs = {
        (n, mode): VerifyGraph(ver, n, cap, stream, mode)
        for n in sorted(widths)
        for mode in ("standard", "block", "synthetic")
    }
    torch.cuda.current_stream().wait_stream(stream)
    r._k31_peer_verifier = (graphs, full, lm, k)
    owner_widths = tuple(n for n in widths if n in (13, 15))
    if k == 7 and cap <= 16 and graphs and owner_widths:
        from .owner import Owners

        writer.owner = Owners(writer, owner_widths)
        r.speculator._k31_owners = writer.owner


def sample(r, hidden, b, grammar):
    from vllm.v1.worker.gpu import drs
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
        SamplerOutput,
        gather_draft_sampled,
        get_num_sampled_and_rejected,
    )

    rec = getattr(r, "_k31_peer_verifier", None)
    if rec is None or drs.DUMP is not None or torch.cuda.is_current_stream_capturing():
        return
    graphs, full, lm, k = rec
    rs = r.rejection_sampler
    if rs is None:
        return
    # A padded capture can serve a smaller logical batch. Reject graph
    # misses before scanning per-request metadata on the host.
    graph = graphs.get((b.num_reqs, _mode(rs)))
    if graph is None or not allowed(r, b, grammar):
        return
    s = r.sampler
    cache = r.speculator.draft_logits
    seeds = s.sampling_states.seeds.gpu
    rates = rs.synthetic_conditional_rates
    if (
        rs.num_speculative_steps != k
        or cache is None
        or cache.values is not full
        or cache.row_mapping is not None
        or seeds.shape != (len(full),)
        or (rates is not None and rates.shape != (k,))
        or hidden.dtype != torch.bfloat16
    ):
        return
    hs = hidden[b.logits_indices]
    if lm.needs_norm_in_logits:
        hs = lm.model.norm(hs, None)
    head = lm.logits_processor(lm.lm_head, hs, skip_gather=True)
    if r._early_ctx_pending is not None:
        r._early_ctx_fire()
    prefill = s.req_states.prefill_len.gpu
    ids, pos = gather_draft_sampled(
        b.input_ids,
        b.positions,
        b.logits_indices,
        b.expanded_idx_mapping,
        b.expanded_local_pos,
        prefill,
    )
    tokens, count = graph.run(head, ids, pos, b.idx_mapping, seeds, rates)
    count, rejected = get_num_sampled_and_rejected(
        count, b.seq_lens, b.cu_num_logits, b.idx_mapping, prefill
    )
    out = SamplerOutput(
        sampled_token_ids=tokens,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=count,
        num_rejected=rejected,
        sampling_mask_tensors=None,
    )
    return out, count, rejected
