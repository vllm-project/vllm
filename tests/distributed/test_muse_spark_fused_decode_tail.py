# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark fused verify under --monokernel on TP8: the stock verify's
tokens and counts, and a fail-stop of the live ranks when a peer is dead."""

import ctypes
import time

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform

from ..utils import multi_gpu_test
from .eplb_utils import distributed_run, set_env_vars_and_device

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="Muse Spark ROCm model path"
)

WORLD = 8
VOCAB = 202048
NUM_SPEC = 7
MAX_NUM_REQS = 8
# Request state rows of the batch's requests; the second has five drafts.
IDX = [5, 0, 7, 2]
SYNTH_RATES = [0.75, 0.72, 0.70, 0.68, 0.65, 0.62, 0.60]
VERIFY_TIMEOUT_CODE = 40  # fl_fail.h


def _init(env: dict[str, str]):
    """The fused layers' failure words (dword 0 of a peer buffer a rank), given
    to the decode tail as at attach."""
    set_env_vars_and_device(env)
    from vllm.distributed.parallel_state import get_world_group
    from vllm.models.muse_spark.amd.mono.peer import PeerBuffer
    from vllm.models.muse_spark.amd.ops import fused_decode_tail

    group = get_world_group()
    fail_words = PeerBuffer(65536, group.device_group)
    fused_decode_tail.enable(
        torch.accelerator.current_device_index(), fail_words.pointers, group.rank
    )
    return group, fail_words


def _batch(seed: int, device: torch.device):
    """Four decode requests of 1 + 7 rows over the full vocabulary, the same on
    every rank. A fifth of the drafts are random tokens (top-k rejects them),
    the others are among the target row's top 8."""
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

    g = torch.Generator(device=device).manual_seed(seed)
    rows = NUM_SPEC + 1
    n = len(IDX) * rows
    raw = (torch.randn(n, VOCAB, generator=g, device=device) * 64).to(torch.bfloat16)
    idx = torch.tensor(IDX, device=device)
    draft = DraftLogitsCache(
        MAX_NUM_REQS, NUM_SPEC, VOCAB, dtype=torch.bfloat16, fill=0.0, device=device
    )
    # Sharper than the soft-capped target: the accepts are probabilistic.
    draft.values[idx] = (
        (raw.float() * 0.046875)
        .to(torch.bfloat16)
        .view(len(IDX), rows, VOCAB)[:, :NUM_SPEC]
    )
    pick = raw.topk(8, dim=-1).indices.gather(
        1, torch.randint(8, (n, 1), generator=g, device=device)
    )[:, 0]
    rand = torch.randint(VOCAB, (n,), generator=g, device=device)
    drafts = torch.rand(n, generator=g, device=device) < 0.2
    input_ids = torch.where(drafts, rand, pick).roll(1).to(torch.int32)
    local_pos = torch.arange(rows, device=device)
    positions = (200 + 37 * torch.arange(len(IDX), device=device)[:, None]).add(
        local_pos
    )
    req_draft_tokens = torch.full(
        (MAX_NUM_REQS, NUM_SPEC), -1, dtype=torch.int32, device=device
    )
    req_draft_tokens[idx] = input_ids.view(len(IDX), rows)[:, 1:]
    req_draft_tokens[IDX[1], 5:] = -1
    inputs = dict(
        input_ids=input_ids,
        cu_num_logits=torch.arange(0, n + 1, rows, dtype=torch.int32, device=device),
        positions=positions.flatten(),
        idx_mapping=idx,
        expanded_idx_mapping=idx.repeat_interleave(rows),
        expanded_local_pos=local_pos.repeat(len(IDX)).to(torch.int32),
        logits_indices=torch.arange(n, device=device),
        seq_lens=(positions[:, -1] + 1).to(torch.int32),
        prefill_len=torch.full((MAX_NUM_REQS,), 50, dtype=torch.int32, device=device),
    )
    return raw, draft, req_draft_tokens, inputs


def _sampling_states(seed: int):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.sample.states import SamplingStates

    states = SamplingStates(MAX_NUM_REQS, VOCAB)
    for i in IDX:
        states.add_request(
            i, SamplingParams(temperature=1.0, top_k=64, seed=1000 * seed + i)
        )
    states.apply_staged_writes()
    return states


def _stock_verify(raw, soft_cap, draft, inputs, states, synth_rates, block, draft_t):
    """The stock sampler's verify: soft cap, sampling parameters,
    `rejection_sample`, `get_num_sampled_and_rejected`."""
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
        rejection_sample,
    )

    i = inputs
    idx_np = np.array(IDX)
    draft_sampled, pos = gather_draft_sampled(
        i["input_ids"],
        i["positions"],
        i["logits_indices"],
        i["expanded_idx_mapping"],
        i["expanded_local_pos"],
        i["prefill_len"],
    )
    logits = soft_cap(raw.float())
    states.apply_temperature(logits, i["expanded_idx_mapping"], idx_np)
    states.apply_min_p(logits, i["expanded_idx_mapping"], idx_np)
    logits = states.apply_top_k_top_p(logits, i["expanded_idx_mapping"], idx_np)
    sampled, num_sampled = rejection_sample(
        logits,
        draft,
        draft_sampled,
        i["cu_num_logits"],
        pos,
        i["idx_mapping"],
        i["expanded_idx_mapping"],
        i["expanded_local_pos"],
        states.temperature.gpu,
        states.seeds.gpu,
        NUM_SPEC,
        synth_rates,
        use_block_verification=block,
        skip_masked_vocab_blocks=True,
        draft_temperature=draft_t,
    )
    num_sampled, num_rejected = get_num_sampled_and_rejected(
        num_sampled,
        i["seq_lens"],
        i["cu_num_logits"],
        i["idx_mapping"],
        i["prefill_len"],
    )
    return sampled, num_sampled, num_rejected


def _fused_verify(group, raw, soft_cap, draft, req_draft, inputs, states, **kw):
    """The fused verify on this rank's vocabulary shard (sharded) or on the
    full rows."""
    from vllm.models.muse_spark.amd.ops.fused_decode_tail import (
        fused_rejection_sample,
    )

    vocab_shard = None
    if kw.pop("sharded"):
        shard = VOCAB // WORLD
        start = group.rank * shard
        raw = raw[:, start : start + shard].contiguous()
        vocab_shard = (group.device_group, start, start + shard)
    return fused_rejection_sample(
        raw,
        soft_cap,
        draft,
        **inputs,
        temperature=states.temperature.gpu,
        seeds=states.seeds.gpu,
        top_k=states.top_k.gpu,
        num_spec=NUM_SPEC,
        vocab_shard=vocab_shard,
        req_draft_tokens=req_draft,
        **kw,
    )


# Rejection method, draft logits, vocabulary sharded over the peers.
MODES = {
    "real": ("probabilistic", True, True),
    "block": ("block", True, True),
    "synth": ("synthetic", True, True),
    "synth_nodl": ("synthetic", False, True),
    "synth_ns": ("synthetic", True, False),
}


def fused_verify_matches_stock(env: dict[str, str], world_size: int) -> None:
    from vllm.models.muse_spark.common.layers import MulTanhSoftCap

    group, _ = _init(env)
    device = torch.device("cuda", torch.accelerator.current_device_index())
    soft_cap = MulTanhSoftCap(0.03125, 30.0)
    synth = torch.tensor(SYNTH_RATES, dtype=torch.float32, device=device)
    failures, num_sampled_seen = [], set()
    for seed in range(4):
        raw, draft, req_draft, inputs = _batch(seed, device)
        states = _sampling_states(seed)
        # Draft temperature: the temperature itself (the scale unset), or a
        # scaled one.
        scaled = torch.full((MAX_NUM_REQS,), 0.5, device=device)
        for draft_t in (states.draft_temperature.gpu, scaled):
            for mode, (method, has_draft, sharded) in MODES.items():
                rates = synth if method == "synthetic" else None
                block = method == "block"
                dl = draft if has_draft else None
                ref = _stock_verify(
                    raw, soft_cap, dl, inputs, states, rates, block, draft_t
                )
                out = _fused_verify(
                    group,
                    raw,
                    soft_cap,
                    dl,
                    req_draft,
                    inputs,
                    states,
                    draft_temperature=draft_t,
                    synth_rates=rates,
                    use_block_verification=block,
                    sharded=sharded,
                )
                num_sampled = ref[1].tolist()
                num_sampled_seen.update(num_sampled)
                same = torch.equal(out.num_sampled, ref[1]) and torch.equal(
                    out.num_rejected, ref[2]
                )
                for r, k in enumerate(num_sampled):
                    same &= torch.equal(out.sampled_token_ids[r, :k], ref[0][r, :k])
                if not same:
                    failures.append((seed, mode, draft_t is not scaled))
    # The runner's count over the request state's drafts.
    num_drafted = (req_draft[inputs["idx_mapping"]] != -1).sum(dim=-1)
    num_verified = torch.minimum(inputs["cu_num_logits"].diff() - 1, num_drafted)
    assert out.num_drafted_and_verified is not None
    assert torch.equal(out.num_drafted_and_verified[0], num_drafted)
    assert torch.equal(out.num_drafted_and_verified[1], num_verified)
    assert not failures, f"rank {group.rank}: (seed, mode, same temperature) {failures}"
    # The data accepts some drafts and rejects others.
    assert len(num_sampled_seen) > 2, num_sampled_seen


def dead_peer_stops_live_ranks(env: dict[str, str], world_size: int) -> None:
    from vllm.models.muse_spark.common.layers import MulTanhSoftCap

    dead = 3
    group, fail_words = _init(env)
    device = torch.device("cuda", torch.accelerator.current_device_index())
    raw, draft, req_draft, inputs = _batch(0, device)
    states = _sampling_states(0)

    def step() -> float:
        start = time.perf_counter()
        _fused_verify(
            group,
            raw,
            MulTanhSoftCap(0.03125, 30.0),
            draft,
            req_draft,
            inputs,
            states,
            draft_temperature=states.draft_temperature.gpu,
            synth_rates=None,
            use_block_verification=True,
            sharded=True,
        )
        torch.accelerator.synchronize()
        return time.perf_counter() - start

    # A normal step first: every rank maps the peers' buffers.
    step()
    torch.distributed.barrier(group.cpu_group)
    # The first step waits out one bounded wait; the next sees the word at once.
    walls = [step(), step()] if group.rank != dead else []
    torch.distributed.barrier(group.cpu_group)
    word = torch.zeros(1, dtype=torch.int32)
    fail_words.lib.cudaMemcpy(
        ctypes.c_void_p(word.data_ptr()),
        ctypes.c_void_p(fail_words.pointers[group.rank]),
        4,
    )
    results: list = [None] * world_size
    torch.distributed.all_gather_object(
        results, (walls, int(word)), group=group.cpu_group
    )
    for rank, (rank_walls, rank_word) in enumerate(results):
        # code << 8 | the rank that timed out + 1, on every rank
        assert rank_word >> 8 == VERIFY_TIMEOUT_CODE, (rank, hex(rank_word))
        assert (rank_word & 0xFF) - 1 not in (-1, dead), (rank, hex(rank_word))
        if rank != dead:
            assert rank_walls[0] <= 3.0 and rank_walls[1] <= 0.5, (rank, rank_walls)


@multi_gpu_test(num_gpus=WORLD)
@pytest.mark.parametrize(
    "check", [fused_verify_matches_stock, dead_peer_stops_live_ranks]
)
def test_muse_spark_fused_decode_tail(check) -> None:
    """The fused verify samples, rejects and counts as the stock verify does
    (bit for bit, sharded and not); with a dead peer the live ranks stop within
    one bounded wait and record why on every rank."""
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("the fused decode tail runs on gfx950")
    distributed_run(check, WORLD)
