# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route `ergo_draft_markov_sharded` with an FP32 draft head (TP8): the Markov
chain on vocabulary shards against the stock replicated loop
(`gumbel_sample` over the whole vocabulary, FP32 bias from the full
`markov_w2` GEMM) on the same inputs.

- The chain samples exactly: its drafted tokens are what `gumbel_sample` draws
  from the biased logits the chain cached for each step.
- Those cached logits match a float64 reference (head and bias GEMMs) as
  closely as the stock loop's full FP32 GEMMs do (the shard GEMMs round their
  columns differently, by about one ulp).
- Its drafts equal the stock loop's, except where the two loops' logits differ
  by that rounding at the step where the drafts diverge.
"""

import types

import pytest
import torch

from vllm.platforms import current_platform

from ...distributed.eplb_utils import distributed_run, set_env_vars_and_device
from ...utils import multi_gpu_test

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="Ergo amd_kernels route (ROCm)"
)

WORLD = 8
VOCAB, RANK_DIM, NSPEC, HIDDEN = 262144, 256, 6, 1024
MAX_ROWS = 8
ROWS = (1, 2, 4, 8)
ITERS = 6


def _spec_and_model(device, gen):
    """The speculator / draft-model attributes the chain reads, at Ergo's
    shapes with random weights."""
    rank = torch.distributed.get_rank()
    shard = VOCAB // WORLD
    w1 = (torch.randn(VOCAB, RANK_DIM, device=device, generator=gen) * 0.05).bfloat16()
    w2 = (torch.randn(VOCAB, RANK_DIM, device=device, generator=gen) * 0.05).bfloat16()
    lm = (torch.randn(VOCAB, HIDDEN, device=device, generator=gen) * 0.05).bfloat16()
    lm_local = lm[rank * shard : (rank + 1) * shard]
    head = types.SimpleNamespace(
        markov_w1=types.SimpleNamespace(weight=w1),
        markov_w2=types.SimpleNamespace(weight=w2),
    )
    model = types.SimpleNamespace(
        model=types.SimpleNamespace(markov_head=head),
        logits_processor=types.SimpleNamespace(org_vocab_size=VOCAB),
        compute_draft_logits_local=lambda h: torch.mm(
            h, lm_local.t(), out_dtype=torch.float32
        ),
    )
    tokens = MAX_ROWS * NSPEC
    spec = types.SimpleNamespace(
        num_speculative_steps=NSPEC,
        max_num_reqs=MAX_ROWS,
        draft_logits=types.SimpleNamespace(
            values=torch.zeros(MAX_ROWS, NSPEC, VOCAB, device=device),
            row_mapping=None,
        ),
        draft_tokens=torch.zeros(MAX_ROWS, NSPEC, dtype=torch.int64, device=device),
        sample_indices=torch.arange(tokens, device=device),
        sample_idx_mapping=torch.zeros(tokens, dtype=torch.int64, device=device),
        sample_pos=torch.zeros(tokens, dtype=torch.int64, device=device),
        temperature=torch.ones(MAX_ROWS, device=device),
        seeds=torch.zeros(MAX_ROWS, dtype=torch.int64, device=device),
        input_buffers=types.SimpleNamespace(
            input_ids=torch.zeros(tokens, dtype=torch.int32, device=device)
        ),
        _anchor_idx=torch.arange(MAX_ROWS, device=device) * NSPEC,
    )
    return spec, model, w1, w2, lm


def fp32_sharded_markov_matches_the_stock_loop(
    env: dict[str, str], world_size: int
) -> None:
    set_env_vars_and_device(env)
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import ensure_model_parallel_initialized
    from vllm.models.ergo.amd.akr_markov_fp32 import Fp32ShardedMarkov
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    with set_current_vllm_config(VllmConfig()):
        ensure_model_parallel_initialized(world_size, 1)
        device = torch.device("cuda", torch.accelerator.current_device_index())
        gen = torch.Generator(device=device).manual_seed(1234)
        spec, model, w1, w2, lm = _spec_and_model(device, gen)
        chain = Fp32ShardedMarkov(model, NSPEC, MAX_ROWS, VOCAB // WORLD)
        chain.serves = True  # the speculator's static checks are not under test
        chain.warm_up()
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
                assert chain(spec, rows, hidden)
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
                for r in torch.nonzero(valid).flatten().tolist():
                    drafts += 1
                    differ = (tokens[r] != stock[r]).nonzero()
                    if len(differ):
                        diverged += 1
                        # only where the two loops' inputs at the first
                        # divergent step differ by the GEMM rounding
                        i = int(differ[0])
                        emb = w1[prev_chain[r, i]][None]
                        full32 = (
                            base[r, i]
                            + torch.mm(emb, w2.t(), out_dtype=torch.float32)[0]
                        )
                        assert not torch.equal(full32, cached[r, i]), (it, rows, r, i)
        assert int(chain.health.item()) == 0
        # rounding flips are rare: the drafts are the stock loop's in practice
        assert diverged <= max(1, drafts // 50), (diverged, drafts)
        if int(env["RANK"]) == 0:
            print(f"fp32 sharded Markov: {drafts} drafts, {diverged} diverged")


@multi_gpu_test(num_gpus=WORLD)
def test_fp32_sharded_markov_matches_the_stock_loop(monkeypatch):
    if not current_platform.is_rocm() or current_platform.device_count() < WORLD:
        pytest.skip(f"needs {WORLD} ROCm GPUs")
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("amd_kernels routes run on gfx950")
    pytest.importorskip("amd_kernels.common.rank8_comm")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    distributed_run(fp32_sharded_markov_matches_the_stock_loop, WORLD)
