# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark Markov sampling for Ergo.

Use one CUDA launch for eligible TP8 batches. Otherwise use the sharded
Triton steps with MarkovSelect or K3's replicated sampler.
"""

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.linears import (
    WARP_ROWS,
    DraftGemm,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.markov import (
    _DRAFT_NOISE_SALT,
    NOISE_BLOCK,
    NOISE_ROWS,
    RB,
    SCATTER_BLOCK,
    SHARD_VB,
    VT,
    _fused,
    _loop_rest,
    _markov_cache_scatter_kernel,
    _markov_noise_shard_kernel,
    _markov_shard_step_kernel,
    why_not,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.symm import peer_rendezvous
from vllm.triton_utils import triton

from .comm import PAIR_SENT, ROWS_CAP, LamportRows, compile_markov_select

logger = init_logger(__name__)


def prepare(spec, model):
    """Prepare the shared head and sampler before profiling or graph capture."""
    k = spec.num_speculative_steps
    # Each request needs a full query block, including the anchor.
    limit = min(spec.max_num_reqs, spec.max_num_tokens // spec.num_query_per_req)
    head, lp = model.lm_head, model.logits_processor
    gemm = None
    if (
        type(head.quant_method).__name__ == "UnquantizedEmbeddingMethod"
        and head.weight.dtype == torch.bfloat16
        and head.weight.dim() == 2
        and lp.head_dtype in (None, torch.bfloat16)
        and not lp.logits_as_input
    ):
        gemm = DraftGemm(head.weight)
        for m in range(k, min(WARP_ROWS, limit * k) + 1, k):
            gemm.prepare(m)
    model._draft_lm_head_gemm = (head.weight, gemm)
    # Top-k also needs the LM head, but bypasses the dense Markov kernels.
    if spec._draft_topk is not None or why_not(spec, model, 1) is not None:
        return
    sharded = _build_sharded(spec, model)
    model._sharded_markov = sharded

    # The single-launch sampler is ahead-of-time CUDA. For the Triton
    # fallbacks, exercise each specialization with inert request indices.
    start = 1
    if sharded is not None and sharded.sampler is not None:
        start = MarkovSampler.MAX_REQUESTS + 1
    seen = set()
    for n in range(start, limit + 1):
        shard = sharded is not None and sharded.serves(spec, n, k)
        # Triton specializes integer arguments on equality to 1 and alignment.
        key = (shard, n * k <= NOISE_ROWS, n == 1, n % 16 == 0)
        if key not in seen:
            seen.add(key)
            sample_sequential(spec, model, n, spec.hidden_states)
    if seen:
        spec.draft_tokens.zero_()


def sample_sequential(spec, model, num_reqs: int, head_hidden: torch.Tensor) -> bool:
    """`DSparkSpeculator._sample_sequential` with the fused launches. Returns
    False, having done nothing, when this step takes vLLM's loop."""
    why = why_not(spec, model, num_reqs)
    if why is not None:
        logger.info_once("DSpark fused Markov sampling off: %s", why)
        return False
    n_spec = spec.num_speculative_steps
    num_sample = num_reqs * n_spec
    head = model.model.markov_head
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    sharded = model._sharded_markov
    if sharded is not None and sharded.serves(spec, num_reqs, n_spec):
        sample_hidden = head_hidden[spec.sample_indices[:num_sample]]
        local = sharded.local_logits(model, sample_hidden)
        if local.shape[-1] == sharded.vs:
            if sharded.sampler is not None:
                sharded.sampler.run(spec, local, w1, w2)
                return True
            noise = sharded.fork_noise(spec, num_reqs, n_spec)
            if noise is not None:
                sharded.join()
            sharded.run(spec, num_reqs, local, w1, w2, noise)
            return True
        sharded.disable(f"lm_head shard width {local.shape[-1]}")
    fused = _fused(spec, w1, w2, head_hidden.device)
    noise = None
    if fused.noise_rows(num_reqs, n_spec):
        noise = fused.fork_noise(spec, num_reqs, n_spec)
    sample_hidden = head_hidden[spec.sample_indices[:num_sample]]
    base_logits = model.compute_draft_logits(sample_hidden)
    if noise is not None:
        fused.join()
    cache = spec.draft_logits.values
    vocab = base_logits.shape[-1]
    if (
        base_logits.dtype not in (torch.bfloat16, torch.float32)
        or base_logits.dtype != cache.dtype
        or base_logits.stride(-1) != 1
        or w2.shape[0] != vocab
        or cache.shape[-1] < vocab
    ):
        logger.info_once(
            "DSpark fused Markov sampling off: %s base logits, %s cache",
            base_logits.dtype,
            cache.dtype,
        )
        return _loop_rest(spec, model, num_reqs, base_logits)
    fused.run(spec, num_reqs, base_logits.view(num_reqs, n_spec, vocab), w1, w2, noise)
    return True


class ShardedMarkov:
    """The vocabulary-sharded fused Markov steps of one speculator over the
    drafter's TP mailboxes (`comm.DrafterComm`)."""

    def __init__(self, comm, vocab, spec, w1):
        device = w1.device
        self.comm, self.tp, self.rank = comm, comm.tp, comm.rank
        self.vocab, self.vs = vocab, vocab // comm.tp
        self.voff = self.rank * self.vs
        self.device = device
        self.off = False
        self.sampler = MarkovSampler.build(self, spec, w1)
        if self.sampler is not None:
            # Beyond its limit, the steps also exceed the logits mailbox.
            assert self.sampler.MAX_REQUESTS * spec.num_speculative_steps >= ROWS_CAP
            return
        # More, smaller programs over the 1 / TP range (64 entries each: the launch
        # sweep's fastest; the per-entry math and the first-max order do not change).
        self.vb = SHARD_VB
        self.nb = triton.cdiv(self.vs, self.vb)
        # Requests per call (the per-request scratch) and sampled rows (R * k: the
        # logits gather's mailbox rows).
        self.max_rows = min(spec.max_num_reqs, ROWS_CAP)
        self.select = compile_markov_select(
            self.tp, self.nb, self.max_rows, spec.num_speculative_steps, device
        )
        rows = self.max_rows
        self.out_max = torch.empty(rows, self.nb, dtype=torch.float32, device=device)
        self.out_arg = torch.empty(rows, self.nb, dtype=torch.int64, device=device)
        self.prev = torch.zeros(rows, dtype=torch.int64, device=device)
        self.boxes = [
            LamportRows(comm.group, device, (ROWS_CAP, 4 * self.tp), PAIR_SENT)
            for _ in range(2)
        ]
        self.noise = None
        self.stream = None
        torch.accelerator.synchronize(device)
        torch.distributed.barrier(group=comm.group)

    def serves(self, spec, num_reqs, n_spec):
        if self.off:
            return False
        if self.sampler is not None:
            return 1 <= num_reqs <= self.sampler.MAX_REQUESTS
        rows = num_reqs * n_spec
        cache = spec.draft_logits.values
        return (
            1 <= num_reqs <= self.max_rows
            and rows <= ROWS_CAP
            and cache.dtype == self.comm.logits_dtype
            and cache.shape[-1] >= self.vocab
        )

    def fork_noise(self, spec, num_reqs, n_spec):
        """This rank's range of the step noise on a side stream (`fork_noise`),
        or None when the steps hash it (more than `NOISE_ROWS` sampled rows)."""
        if not 1 <= num_reqs * n_spec <= NOISE_ROWS:
            return None
        if self.noise is None:
            self.noise = torch.empty(
                NOISE_ROWS * self.vs, dtype=torch.float32, device=self.device
            )
            self.stream = torch.cuda.Stream(device=self.device)
        assert self.stream is not None
        main = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(main)
        noise = self.noise[: num_reqs * n_spec * self.vs].view(
            num_reqs, n_spec, self.vs
        )
        idx_map = spec.sample_idx_mapping[: num_reqs * n_spec].view(num_reqs, n_spec)
        sample_pos = spec.sample_pos[: num_reqs * n_spec].view(num_reqs, n_spec)
        with torch.cuda.stream(self.stream):
            grid = (triton.cdiv(self.vs, NOISE_BLOCK), num_reqs * n_spec)
            _markov_noise_shard_kernel[grid](
                noise,
                noise.stride(0),
                noise.stride(1),
                idx_map,
                idx_map.stride(0),
                sample_pos,
                sample_pos.stride(0),
                spec.seeds,
                self.vs,
                self.voff,
                K=n_spec,
                BLOCK=NOISE_BLOCK,
                SALT=_DRAFT_NOISE_SALT,
                num_warps=4,
            )
        return noise

    def join(self):
        torch.cuda.current_stream(self.device).wait_stream(self.stream)

    def local_logits(self, model, hidden):
        """The lm_head shard's base logits [M, V / TP] (`draft_logits` without its
        vocabulary gather)."""
        weight, gemm = model._draft_lm_head_gemm
        if weight is not model.lm_head.weight:
            gemm = None
        x = hidden.contiguous()
        if gemm is not None:
            out = torch.empty(x.shape[0], gemm.n, dtype=x.dtype, device=x.device)
            gemm.run(x, out)
            return out
        return model.logits_processor._apply_head(model.lm_head, x, None)

    def disable(self, reason):
        logger.info_once("DSpark Markov sampling stays replicated: %s", reason)
        self.off = True

    def run(self, spec, num_reqs, local, w1, w2, noise):
        n_spec = local.shape[0] // num_reqs
        vs = self.vs
        base = local.view(num_reqs, n_spec, vs)
        final = torch.empty_like(local)
        out = final.view(num_reqs, n_spec, vs)
        if noise is None:
            noise_t, ns = self.prev, (0, 0)
        else:
            noise_t, ns = noise, (noise.stride(0), noise.stride(1))
        w2s = w2[self.voff : self.voff + vs]
        idx_map = spec.sample_idx_mapping[: num_reqs * n_spec].view(num_reqs, n_spec)
        sample_pos = spec.sample_pos[: num_reqs * n_spec].view(num_reqs, n_spec)
        tokens = spec.draft_tokens
        grid = (triton.cdiv(num_reqs, RB), self.nb)
        for step in range(n_spec):
            _markov_shard_step_kernel[grid](
                self.prev,
                spec.input_buffers.input_ids,
                spec._anchor_idx,
                w1,
                w2s,
                base[:, step],
                base.stride(0),
                out,
                out.stride(0),
                out.stride(1),
                idx_map,
                idx_map.stride(0),
                sample_pos,
                sample_pos.stride(0),
                spec.temperature,
                spec.seeds,
                self.out_max,
                self.out_arg,
                noise_t,
                *ns,
                num_reqs,
                vs,
                self.nb,
                self.voff,
                STEP=step,
                RANK=w2.shape[1],
                VB=self.vb,
                VT=VT,
                RB=RB,
                SALT=_DRAFT_NOISE_SALT,
                NOISE=noise is not None,
                num_warps=4,
                num_stages=2,
            )
            box, mc = self.boxes[step % 2].view()
            self.select(
                self.out_max,
                self.out_arg,
                box,
                mc,
                self.rank,
                self.prev[:num_reqs],
                tokens[:num_reqs],
                step,
            )
        full = self.comm.gather_logits(final)
        cache = spec.draft_logits.values
        _markov_cache_scatter_kernel[
            (num_reqs * n_spec, triton.cdiv(self.vocab, SCATTER_BLOCK))
        ](
            full,
            full.stride(0),
            cache,
            cache.stride(0),
            cache.stride(1),
            spec.draft_logits.row_mapping,
            idx_map,
            idx_map.stride(0),
            self.vocab,
            K=n_spec,
            BLOCK=SCATTER_BLOCK,
            num_warps=4,
        )


class MarkovSampler:
    """All draft steps and requests in one launch (csrc/ergo/draft_sampler.cu).
    Each rank stores its logits straight into the draft logits cache of the rank
    that verifies the request (`DraftLogitsCache`)."""

    # The kernel's sizes.
    TP, STEPS, VOCAB_SHARD, MARKOV_RANK = 8, 8, 32768, 256
    CLUSTERS = 32
    # Crossover with batch-sharded sampling at TP8 on GB300 and B300, by the time of
    # the slowest GPU.
    MAX_REQUESTS = 48

    @classmethod
    def build(cls, sharded, spec, w1):
        """Collective. None for shapes the kernel doesn't serve."""
        comm, cache = sharded.comm, spec.draft_logits
        n_spec = spec.num_speculative_steps
        if (
            (comm.tp, n_spec) != (cls.TP, cls.STEPS)
            or (sharded.vs, w1.shape[1]) != (cls.VOCAB_SHARD, cls.MARKOV_RANK)
            or comm.logits_dtype != torch.float32
            or cache.values.dtype != torch.float32
            or cache.values.shape[1:] != (n_spec, sharded.vocab)
            or cache.row_mapping is None  # else every rank verifies
            or not hasattr(torch.ops._C, "ergo_draft_sampler")
        ):
            return None
        logger.info_once(
            "DSpark Markov sampling: one launch for up to %d requests",
            cls.MAX_REQUESTS,
        )
        return cls(sharded, cache, n_spec)

    def __init__(self, sharded, cache, n_spec):
        import torch.distributed._symmetric_memory as symm_mem

        comm, device = sharded.comm, sharded.device
        self.rank, self.vs = comm.rank, sharded.vs
        # Peers store into the cache.
        values = symm_mem.empty(cache.values.shape, dtype=torch.float32, device=device)
        cache.values = values.copy_(cache.values)
        self.cache_handle = peer_rendezvous(values, comm.group)
        # Per request slot, and on the GPU so that graph replays count too.
        self.calls = torch.zeros(self.MAX_REQUESTS, dtype=torch.int64, device=device)
        # One 64-bit word (two int32) per request, step, rank and cluster.
        shape = (self.MAX_REQUESTS, n_spec, comm.tp, 2 * self.CLUSTERS)
        self.box = LamportRows(comm.group, device, shape, 0)
        torch.accelerator.synchronize(device)
        torch.distributed.barrier(group=comm.group)

    def run(self, spec, base, w1, w2):
        box, multicast = self.box.view()
        torch.ops._C.ergo_draft_sampler(
            spec.input_buffers.input_ids,
            w1,
            w2[self.rank * self.vs :][: self.vs],
            base,
            self.cache_handle.buffer_ptrs,
            spec.sample_idx_mapping,
            spec.sample_pos,
            spec.temperature,
            spec.seeds,
            self.calls,
            box.view(torch.int64),
            multicast,
            spec.draft_tokens,
            self.rank,
            spec.num_query_per_req,
        )


def _build_sharded(spec, model):
    """The speculator's ShardedMarkov, or None when the sampling stays replicated:
    no drafter mailboxes (TP 1, no multicast), a head other than a plain BF16
    vocab-parallel one (BF16 or FP32 logits), a padded or uneven vocabulary, or
    FP64 Gumbel keys."""
    comm = getattr(model, "_drafter_comm", None)
    if comm is None:
        logger.info_once(
            "DSpark Markov sampling stays replicated: no drafter mailboxes"
        )
        return None
    markov = model.model.markov_head
    vocab = markov.markov_w2.weight.shape[0]
    lp, head = model.logits_processor, model.lm_head
    checks = (
        ("no logits mailbox", comm.logits is None),
        ("TP 1", comm.tp <= 1),
        ("FP64 Gumbel keys", bool(spec.use_fp64_gumbel)),
        ("uneven vocabulary", vocab % comm.tp != 0),
        ("vocab shard", vocab // comm.tp != comm.vocab_shard),
        ("padded vocabulary", lp.org_vocab_size != vocab),
        ("lm_head TP", getattr(head, "tp_size", 1) != comm.tp),
        ("logits as input", bool(lp.logits_as_input)),
        (
            "head dtype",
            (getattr(lp, "head_dtype", None) or torch.bfloat16) != comm.logits_dtype,
        ),
        ("head weight dtype", head.weight.dtype != torch.bfloat16),
    )
    for reason, failed in checks:
        if failed:
            logger.info_once("DSpark Markov sampling stays replicated: %s", reason)
            return None
    sharded = ShardedMarkov(comm, vocab, spec, markov.markov_w1.weight)
    logger.info_once(
        "DSpark Markov sampling sharded over %d ranks (%d tokens each)",
        comm.tp,
        sharded.vs,
    )
    return sharded
