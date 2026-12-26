# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route `ergo_draft_markov_sharded` with an FP32 draft head (TP8), installed
as the draft model's `sample_sequential` and run by
`DSparkSpeculator._sample_sequential`, against the stock replicated loop
(`gumbel_sample` over the whole vocabulary, FP32 bias from the full
`markov_w2` GEMM) on the same inputs.

- The chain samples exactly: its drafted tokens are what `gumbel_sample` draws
  from the biased logits the chain cached for each step.
- Those cached logits match a float64 reference (head and bias GEMMs) as
  closely as the stock loop's full FP32 GEMMs do (the shard GEMMs round their
  columns differently, by about one ulp).
- Its drafts are the stock loop's but for rare rounding flips.
- With a batch-sharded cache (batch-sharded sampling) each rank caches the
  call's full rows of the requests it verifies, bit for bit, and writes no
  other row; its drafts are the replicated cache's but for rare rounding flips.
- When a rank stays away, the others' health check raises.
"""

import pytest
import torch
import torch.nn as nn

from vllm.platforms import current_platform

from ...distributed.eplb_utils import distributed_run, set_env_vars_and_device
from ...utils import multi_gpu_test

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="Ergo amd_kernels route (ROCm)"
)

WORLD = 8
VOCAB, RANK_DIM, NSPEC, HIDDEN = 262144, 256, 6, 1024
MAX_ROWS = 8
ROWS = (1, 2, 3, 4, 8)
ITERS = 6
# batch-sharded layout: several cache rows per rank, ragged batches
SHARDED_MAX_ROWS = 24
SHARDED_ROWS = (1, 3, 9, 17, 24)


class _MarkovHead(nn.Module):
    def __init__(self, w1: torch.Tensor, w2: torch.Tensor) -> None:
        super().__init__()
        self.markov_w1 = nn.Embedding(VOCAB, RANK_DIM, _weight=w1)
        self.markov_w2 = nn.Embedding(VOCAB, RANK_DIM, _weight=w2)


class _DraftModel(nn.Module):
    """The parts of an Ergo DSpark draft the chain reads: the Markov head, the
    vocab-parallel lm_head and its FP32 local logits."""

    def __init__(self, w1, w2, lm) -> None:
        from vllm.model_executor.layers.logits_processor import LogitsProcessor
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead,
        )

        super().__init__()
        self.model = nn.Module()
        self.model.markov_head = _MarkovHead(w1, w2)
        self.lm_head = ParallelLMHead(VOCAB, HIDDEN, params_dtype=torch.bfloat16)
        shard = self.lm_head.weight.shape[0]
        rank = torch.distributed.get_rank()
        self.lm_head.weight = nn.Parameter(
            lm[rank * shard : (rank + 1) * shard].clone(), requires_grad=False
        )
        self.logits_processor = LogitsProcessor(VOCAB)

    def compute_draft_logits_local(self, hidden: torch.Tensor) -> torch.Tensor:
        # an FP32 head: BF16 GEMM accumulated into FP32 logits
        return torch.mm(hidden, self.lm_head.weight.t(), out_dtype=torch.float32)


def _speculator(model, device, sharded: bool = False, max_rows: int = MAX_ROWS):
    """A DSparkSpeculator in the state `_sample_sequential` reads, as
    `tests/models/test_muse_spark_rocm_fused_markov_sampling.py` builds it."""
    from vllm.v1.worker.gpu.input_batch import InputBuffers
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    tokens = max_rows * NSPEC
    s = DSparkSpeculator.__new__(DSparkSpeculator)
    s.model = model
    s.num_speculative_steps = NSPEC
    s.max_num_reqs = max_rows
    s._draft_topk = None
    s.use_confidence_head = False
    s.acceptance_estimator = None
    s.draft_watermarker = None
    s._fuse_markov_bias = True
    s._d2t_scatter_index = None
    s.use_fp64_gumbel = False
    s.sample_from_anchor = True
    s.shared_head_dtype = None
    s.draft_logits = DraftLogitsCache(
        max_rows,
        NSPEC,
        VOCAB,
        dtype=torch.float32,
        fill=0.0,
        device=device,
        sharded=sharded,
    )
    s.draft_tokens = torch.zeros(max_rows, NSPEC, dtype=torch.int64, device=device)
    s.sample_indices = torch.arange(tokens, device=device)
    s.sample_idx_mapping = torch.zeros(tokens, dtype=torch.int64, device=device)
    s.sample_pos = torch.zeros(tokens, dtype=torch.int64, device=device)
    s.temperature = torch.ones(max_rows, device=device)
    s.seeds = torch.zeros(max_rows, dtype=torch.int64, device=device)
    s.input_buffers = InputBuffers(max_rows, tokens, device)
    s._anchor_idx = torch.arange(max_rows, device=device) * NSPEC
    return s


def _compiled_variants() -> set:
    from vllm.models.ergo.amd import akr_markov_fp32 as route

    kernels = (route._chain_kernel, route._round_kernel, route._combine_kernel)
    return {
        (kernel.fn.__name__, key)
        for kernel in (*kernels, route._cache_copy_kernel, route._pull_kernel)
        for caches in kernel.device_caches.values()
        for key in caches[0]
    }


def fp32_sharded_markov_matches_the_stock_loop(
    env: dict[str, str], world_size: int
) -> None:
    set_env_vars_and_device(env)
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import ensure_model_parallel_initialized
    from vllm.models.ergo.amd.akr_markov_fp32 import Fp32ShardedMarkov
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    with set_current_vllm_config(VllmConfig()):
        ensure_model_parallel_initialized(world_size, 1)
        device = torch.device("cuda", torch.accelerator.current_device_index())
        gen = torch.Generator(device=device).manual_seed(1234)
        w1, w2, lm = (
            (torch.randn(VOCAB, k, device=device, generator=gen) * 0.05).bfloat16()
            for k in (RANK_DIM, RANK_DIM, HIDDEN)
        )
        model = _DraftModel(w1, w2, lm)
        spec = _speculator(model, device)
        # a server with fewer rows than the chain takes warms up within them
        Fp32ShardedMarkov(model, NSPEC, 1, VOCAB // WORLD).warm_up()
        chain = Fp32ShardedMarkov(model, NSPEC, MAX_ROWS, VOCAB // WORLD)
        chain.warm_up()
        assert chain.chain_programs  # rows up to CHAIN_ROWS take the one launch
        warmed = _compiled_variants()
        model.sample_sequential = chain
        lm64, w2_64 = lm.double(), w2.double()
        # the stock loop keys each step's draw by its cache column
        scratch = torch.empty_like(spec.draft_logits.values)
        cols = torch.arange(NSPEC, dtype=torch.int32, device=device)
        temps = torch.tensor([1.0, 0.7, 1.3, 1.0, 0.5, 1.0, 2.0, 0.9], device=device)
        drafts = diverged = 0
        for it in range(ITERS):
            for rows in ROWS:
                n = rows * NSPEC
                hidden = torch.randn(n, HIDDEN, device=device, generator=gen).bfloat16()
                idx = torch.arange(rows, device=device, dtype=torch.int32)
                spec.sample_idx_mapping[:n] = idx.repeat_interleave(NSPEC)
                if rows > 1 and it % 2:
                    spec.sample_idx_mapping[NSPEC : 2 * NSPEC] = -1  # a padded row
                spec.sample_pos[:n] = torch.randint(
                    10, 10**6, (n,), device=device, generator=gen
                )
                spec.temperature[:rows] = temps[:rows]
                spec.seeds[:rows] = torch.randint(
                    0, 2**62, (rows,), device=device, generator=gen
                )
                ids = spec.input_buffers.input_ids
                ids.copy_(
                    torch.randint(0, VOCAB, ids.shape, device=device, generator=gen)
                )
                spec.draft_logits.values.zero_()
                DSparkSpeculator._sample_sequential(spec, rows, hidden)
                assert chain.serves  # the chain, not the stock loop, drafted
                torch.accelerator.synchronize()
                tokens = spec.draft_tokens[:rows].clone()
                cached = spec.draft_logits.values[:rows].clone()

                imap = spec.sample_idx_mapping[:n].view(rows, NSPEC)
                pos = spec.sample_pos[:n].view(rows, NSPEC)
                valid = imap[:, 0] >= 0
                base = torch.mm(hidden, lm.t(), out_dtype=torch.float32)
                base = base.view(rows, NSPEC, VOCAB)
                base64 = (hidden.double() @ lm64.t()).view(rows, NSPEC, VOCAB)
                anchor = spec.input_buffers.input_ids[spec._anchor_idx[:rows]].long()
                prev_chain = torch.cat([anchor[:, None], tokens[:, :-1]], dim=1)
                prev_stock = anchor
                stock = torch.zeros_like(tokens)
                for i in range(NSPEC):
                    # 1. exact sampling: the chain's token is the draw from the
                    #    logits it cached for this step
                    drawn = gumbel_sample(
                        cached[:, i].contiguous(), imap[:, i], spec.temperature,
                        spec.seeds, pos[:, i] - 1, apply_temperature=True,
                        is_drafting=True, logits_cache=scratch,
                        logits_cache_col=cols[i],
                    )  # fmt: skip
                    assert torch.equal(drawn[valid], tokens[valid, i]), (it, rows, i)
                    # 2. cached logits vs float64, no further off than the full
                    #    FP32 GEMM the stock loop uses
                    emb = w1[prev_chain[:, i]]
                    ref64 = base64[:, i] + emb.double() @ w2_64.t()
                    full32 = base[:, i] + torch.mm(emb, w2.t(), out_dtype=torch.float32)
                    err_chain = (cached[:, i].double() - ref64)[valid].abs().max()
                    err_full = (full32.double() - ref64)[valid].abs().max()
                    ulp = ref64[valid].abs().max() * 2.0**-23
                    assert err_chain <= 2 * err_full + 2 * ulp, (
                        it, rows, i, err_chain.item(), err_full.item(),
                    )  # fmt: skip
                    # 3. the stock replicated loop
                    bias = torch.mm(w1[prev_stock], w2.t(), out_dtype=torch.float32)
                    stock[:, i] = gumbel_sample(
                        base[:, i].contiguous(), imap[:, i], spec.temperature,
                        spec.seeds, pos[:, i] - 1, apply_temperature=True,
                        is_drafting=True, logits_cache=scratch,
                        logits_cache_col=cols[i], bias=bias,
                    )  # fmt: skip
                    prev_stock = stock[:, i]
                drafts += int(valid.sum())
                diverged += int((tokens != stock)[valid].any(dim=1).sum())
        assert int(chain.health.item()) == 0
        # a rank that compiles in a step keeps its peers polling
        assert _compiled_variants() == warmed
        # rounding flips are rare: the drafts are the stock loop's in practice
        assert diverged <= max(1, drafts // 50), (diverged, drafts)
        if int(env["RANK"]) == 0:
            print(f"fp32 sharded Markov: {drafts} drafts, {diverged} diverged")


def fp32_sharded_markov_writes_the_batch_sharded_cache(
    env: dict[str, str], world_size: int
) -> None:
    set_env_vars_and_device(env)
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import tensor_model_parallel_all_gather
    from vllm.distributed.parallel_state import (
        ensure_model_parallel_initialized,
        get_tp_group,
    )
    from vllm.models.ergo.amd.akr_markov_fp32 import Fp32ShardedMarkov
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    with set_current_vllm_config(VllmConfig()):
        ensure_model_parallel_initialized(world_size, 1)
        device = torch.device("cuda", torch.accelerator.current_device_index())
        gen = torch.Generator(device=device).manual_seed(4321)
        w1, w2, lm = (
            (torch.randn(VOCAB, k, device=device, generator=gen) * 0.05).bfloat16()
            for k in (RANK_DIM, RANK_DIM, HIDDEN)
        )
        model = _DraftModel(w1, w2, lm)
        replicated = _speculator(model, device, max_rows=SHARDED_MAX_ROWS)
        sharded = _speculator(model, device, True, SHARDED_MAX_ROWS)
        for name in ("sample_idx_mapping", "sample_pos", "temperature", "seeds"):
            setattr(sharded, name, getattr(replicated, name))
        sharded.input_buffers = replicated.input_buffers
        chain = Fp32ShardedMarkov(
            model, NSPEC, SHARDED_MAX_ROWS, VOCAB // WORLD, batch_sharded=True
        )
        chain.warm_up()
        warmed = _compiled_variants()
        model.sample_sequential = chain
        cache = sharded.draft_logits
        rank = get_tp_group().rank_in_group
        # request slots in a shuffled order (the same on every rank)
        perm = torch.randperm(
            SHARDED_MAX_ROWS, generator=torch.Generator().manual_seed(7)
        ).to(device)
        drafts = diverged = 0
        for rows in SHARDED_ROWS:
            n = rows * NSPEC
            hidden = torch.randn(n, HIDDEN, device=device, generator=gen).bfloat16()
            slots = perm[:rows]
            replicated.sample_idx_mapping[:n] = slots.repeat_interleave(NSPEC)
            if rows > 1:
                replicated.sample_idx_mapping[NSPEC : 2 * NSPEC] = -1  # a padded row
            replicated.sample_pos[:n] = torch.randint(
                10, 10**6, (n,), device=device, generator=gen
            )
            replicated.seeds[slots] = torch.randint(
                0, 2**62, (rows,), device=device, generator=gen
            )
            ids = replicated.input_buffers.input_ids
            ids.copy_(torch.randint(0, VOCAB, ids.shape, device=device, generator=gen))
            cache.assign(slots.int(), slots.cpu().numpy())
            # the batch-sharded speculator first: the chain's eligibility is
            # decided at its first call
            cache.values.zero_()
            DSparkSpeculator._sample_sequential(sharded, rows, hidden)
            assert chain.serves  # the chain, not the stock loop, drafted
            # this call's logits of every row, gathered from the ranks' shards
            full = tensor_model_parallel_all_gather(
                chain.cache_local[:rows].reshape(rows * NSPEC, -1), dim=-1
            ).view(rows, NSPEC, VOCAB)
            tokens = sharded.draft_tokens[:rows].clone()
            replicated.draft_logits.values.zero_()
            DSparkSpeculator._sample_sequential(replicated, rows, hidden)
            torch.accelerator.synchronize()
            valid = replicated.sample_idx_mapping[:n:NSPEC] >= 0
            drafts += int(valid.sum())
            stock = replicated.draft_tokens[:rows]
            diverged += int((tokens != stock)[valid].any(dim=1).sum())
            # the batch positions this rank verifies (`shard_owner`)
            written = set()
            for pos in range(rank, rows, world_size):
                row = int(cache.row_mapping[int(slots[pos])])
                if valid[pos]:  # the padded row stays empty
                    assert torch.equal(cache.values[row], full[pos]), (rows, pos)
                    written.add(row)
            others = [r for r in range(cache.values.shape[0]) if r not in written]
            assert not cache.values[others].any(), rows
        assert int(chain.health.item()) == 0
        assert _compiled_variants() == warmed
        # rounding flips are rare: the drafts are the replicated cache's in practice
        assert diverged <= max(1, drafts // 50), (diverged, drafts)


def fp32_sharded_markov_reports_a_missing_rank(
    env: dict[str, str], world_size: int
) -> None:
    set_env_vars_and_device(env)
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import ensure_model_parallel_initialized
    from vllm.models.ergo.amd import akr_markov_fp32 as route
    from vllm.triton_utils import tl

    # Read when the kernels compile, below.
    route.POLL_LIMIT = tl.constexpr(1 << 12)
    # The gather after the steps would wait for the missing rank too.
    route.tensor_model_parallel_all_gather = lambda x, dim: x.repeat(1, world_size)
    with set_current_vllm_config(VllmConfig()):
        ensure_model_parallel_initialized(world_size, 1)
        device = torch.device("cuda", torch.accelerator.current_device_index())
        w1, w2, lm = (
            torch.zeros(VOCAB, k, dtype=torch.bfloat16, device=device)
            for k in (RANK_DIM, RANK_DIM, HIDDEN)
        )
        model = _DraftModel(w1, w2, lm)
        spec = _speculator(model, device)
        for rows in (1, MAX_ROWS):  # the one launch, the per-step kernels
            chain = route.Fp32ShardedMarkov(model, NSPEC, MAX_ROWS, VOCAB // WORLD)
            chain.warm_up()
            missing = int(env["RANK"]) == 0
            if not missing:
                hidden = torch.zeros(
                    rows * NSPEC, HIDDEN, dtype=torch.bfloat16, device=device
                )
                assert chain(spec, rows, hidden)
            torch.accelerator.synchronize()
            if missing:
                chain.poll_health()
            else:
                with pytest.raises(RuntimeError, match="timed out at draft step 0"):
                    chain.poll_health()
            # The ranks read each other's mailboxes until here.
            torch.distributed.barrier()


def _require_route():
    if not current_platform.is_rocm() or current_platform.device_count() < WORLD:
        pytest.skip(f"needs {WORLD} ROCm GPUs")
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("amd_kernels routes run on gfx950")
    pytest.importorskip("amd_kernels.common.rank8_comm")


@multi_gpu_test(num_gpus=WORLD)
def test_fp32_sharded_markov_matches_the_stock_loop(monkeypatch):
    _require_route()
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    distributed_run(fp32_sharded_markov_matches_the_stock_loop, WORLD)


@multi_gpu_test(num_gpus=WORLD)
def test_fp32_sharded_markov_writes_the_batch_sharded_cache(monkeypatch):
    _require_route()
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    distributed_run(fp32_sharded_markov_writes_the_batch_sharded_cache, WORLD)


@multi_gpu_test(num_gpus=WORLD)
def test_fp32_sharded_markov_reports_a_missing_rank(monkeypatch):
    _require_route()
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    distributed_run(fp32_sharded_markov_reports_a_missing_rank, WORLD)
