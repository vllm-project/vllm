# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the V2 GPU-accelerated n-gram speculator.

These tests target the Triton proposer in
`vllm.v1.worker.gpu.spec_decode.ngram.speculator`. When multiple n-gram
matches of the same length exist, the GPU kernel picks the right-most (most
recent) match inside the active context.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm.config import (
    ModelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.ngram.speculator import NgramGPUSpeculator
from vllm.v1.worker.gpu.states import RequestState

if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip(
        "CUDA required for NgramGPUSpeculator tests",
        allow_module_level=True,
    )

DEVICE = torch.device(current_platform.device_type)


def _make_vllm_config(
    min_n: int,
    max_n: int,
    k: int,
    max_num_seqs: int = 8,
    max_model_len: int = 64,
    method: str = "ngram_gpu",
) -> VllmConfig:
    model_config = ModelConfig(
        model="facebook/opt-125m",
        max_model_len=max_model_len,
        enforce_eager=True,
    )
    scheduler_config = SchedulerConfig.default_factory(
        max_num_seqs=max_num_seqs,
        max_model_len=max_model_len,
    )
    speculative_config = SpeculativeConfig(
        method=method,
        prompt_lookup_min=min_n,
        prompt_lookup_max=max_n,
        num_speculative_tokens=k,
    )
    return VllmConfig(
        model_config=model_config,
        scheduler_config=scheduler_config,
        speculative_config=speculative_config,
    )


def _make_request_state(cfg: VllmConfig) -> RequestState:
    assert cfg.speculative_config is not None
    return RequestState(
        max_num_reqs=cfg.scheduler_config.max_num_seqs,
        max_model_len=cfg.model_config.max_model_len,
        max_num_batched_tokens=cfg.scheduler_config.max_num_batched_tokens,
        num_speculative_steps=cfg.speculative_config.num_speculative_tokens,
        vocab_size=cfg.model_config.get_vocab_size(),
        device=DEVICE,
        use_dense_all_token_ids=True,
    )


def _make_speculator(
    min_n: int,
    max_n: int,
    k: int,
    max_num_seqs: int = 8,
    max_model_len: int = 32,
) -> NgramGPUSpeculator:
    cfg = _make_vllm_config(
        min_n=min_n,
        max_n=max_n,
        k=k,
        max_num_seqs=max_num_seqs,
        max_model_len=max_model_len,
    )
    return NgramGPUSpeculator(cfg, DEVICE, _make_request_state(cfg))


def _propose(
    spec: NgramGPUSpeculator,
    rows: list[list[int]],
    seq_lens: list[int] | None = None,
    num_sampled: list[int] | None = None,
    last_sampled: list[int] | None = None,
    slots: list[int] | None = None,
    seq_lens_cpu_upper_bound: list[int] | None = None,
) -> list[list[int]]:
    """Place each batch row at a request slot and run propose().

    Returns the drafts as python lists in batch order.
    """
    B = len(rows)
    if seq_lens is None:
        seq_lens = [len(r) for r in rows]
    if num_sampled is None:
        num_sampled = [1] * B
    if last_sampled is None:
        last_sampled = [0] * B
    if slots is None:
        slots = list(range(B))

    max_num_reqs = spec.max_num_reqs
    all_token_ids = spec.req_states.all_token_ids.gpu
    total_len = spec.req_states.total_len.gpu
    all_token_ids.zero_()
    total_len.zero_()
    last_sampled_t = torch.zeros((max_num_reqs, 1), dtype=torch.int64, device=DEVICE)
    for row, slot, seq_len, last in zip(rows, slots, seq_lens, last_sampled):
        if row:
            all_token_ids[slot, : len(row)] = torch.tensor(
                row, dtype=torch.int32, device=DEVICE
            )
        total_len[slot] = seq_len
        last_sampled_t[slot, 0] = last

    idx_mapping = torch.tensor(slots, dtype=torch.int64, device=DEVICE)
    if seq_lens_cpu_upper_bound is not None:
        input_batch = SimpleNamespace(
            num_reqs=B,
            idx_mapping=idx_mapping,
            seq_lens_cpu_upper_bound=torch.tensor(
                seq_lens_cpu_upper_bound, dtype=torch.int32
            ),
        )
    else:
        input_batch = SimpleNamespace(num_reqs=B, idx_mapping=idx_mapping)

    drafts = spec.propose(
        input_batch=input_batch,
        attn_metadata=None,
        slot_mappings=None,
        last_hidden_states=torch.empty(0, device=DEVICE),
        aux_hidden_states=None,
        num_sampled=torch.tensor(num_sampled, dtype=torch.int32, device=DEVICE),
        num_rejected=torch.zeros(B, dtype=torch.int32, device=DEVICE),
        last_sampled=last_sampled_t,
        next_prefill_tokens=torch.zeros(B, dtype=torch.int32, device=DEVICE),
        temperature=torch.zeros(B, dtype=torch.float32, device=DEVICE),
        seeds=torch.zeros(B, dtype=torch.int64, device=DEVICE),
        dp_sync_state=None,
    )
    return drafts.cpu().tolist()


@pytest.mark.parametrize("max_model_len", [32, 300])
def test_no_match_clears_previous_proposal(max_model_len):
    spec = _make_speculator(min_n=2, max_n=2, k=2, max_model_len=max_model_len)
    row = [0] * (max_model_len - 5) + [1, 2, 3, 1, 2]
    assert _propose(spec, [row]) == [[3, 1]]
    drafts = _propose(spec, [[1, 2, 3, 4, 5]], last_sampled=[42])
    assert drafts == [[42, 42]]


def test_no_4gram_match_only():
    """No 4-gram match in [1,2,3,4,1,2,3] → 0 valid drafts."""
    spec = _make_speculator(min_n=4, max_n=4, k=2)
    drafts = _propose(spec, [[1, 2, 3, 4, 1, 2, 3]], last_sampled=[7])
    assert drafts == [[7, 7]]


def test_falls_back_to_3gram_when_4gram_missing():
    """No 4-gram match but a 3-gram match exists → propose [4, 1]."""
    spec = _make_speculator(min_n=3, max_n=4, k=2)
    drafts = _propose(spec, [[1, 2, 3, 4, 1, 2, 3]])
    assert drafts == [[4, 1]]


def test_prefers_longer_ngram():
    """Prefer a 4-gram match over a more recent 3-gram match."""
    spec = _make_speculator(min_n=3, max_n=4, k=2)
    drafts = _propose(spec, [[1, 2, 3, 4, 50, 51, 2, 3, 4, 60, 61, 1, 2, 3, 4]])
    assert drafts == [[50, 51]]


def test_picks_longest_match_among_2_3_4_grams():
    """Prefer a 3-gram match over a more recent 2-gram match."""
    spec = _make_speculator(min_n=2, max_n=4, k=2)
    drafts = _propose(spec, [[2, 3, 4, 50, 51, 3, 4, 60, 61, 1, 2, 3, 4]])
    assert drafts == [[50, 51]]


@pytest.mark.parametrize("max_model_len", [32, 128, 257, 1025])
def test_picks_rightmost_when_multiple_matches(max_model_len):
    """Pick the last valid match across blocks, ignoring trailing tokens."""
    spec = _make_speculator(min_n=3, max_n=3, k=2, max_model_len=max_model_len)
    padding = [0] * (spec.block_l - 5) if spec.n_blocks > 1 else []
    row = [1, 2, 3, 100] + padding + [1, 2, 3, 200, 1, 2, 3, 300, 1, 2, 3]
    drafts = _propose(spec, [row + [1, 2, 3, 999, 1, 2, 3]], seq_lens=[len(row)])
    assert drafts == [[300, 1]]


def test_short_context_yields_zero_valid():
    """The only length-2 window overlaps the suffix itself → no match."""
    spec = _make_speculator(min_n=2, max_n=2, k=2)
    drafts = _propose(spec, [[5, 6]], last_sampled=[99])
    assert drafts == [[99, 99]]


def test_zero_sampled_disables_proposal():
    """num_sampled==0 disables proposals for that request regardless of match."""
    spec = _make_speculator(min_n=2, max_n=2, k=2)
    drafts = _propose(spec, [[1, 2, 3, 1, 2]], num_sampled=[0], last_sampled=[77])
    assert drafts == [[77, 77]]


def test_tail_falls_back_when_few_tokens_after_match():
    """Fewer than k tokens after the match → the tail falls back.

    Tokens: [1, 2, 1, 2] (seq_len=4). Suffix (1, 2) matches at position 0
    (the match at position 2 is the suffix itself and is excluded). With
    k=3, only 2 slots map to tokens inside the context.
    """
    spec = _make_speculator(min_n=2, max_n=2, k=3)
    drafts = _propose(spec, [[1, 2, 1, 2]], last_sampled=[55])
    assert drafts == [[1, 2, 55]]


def test_multibatch_mixed():
    """Mixed batch: row 0 matches, row 1 has no match."""
    spec = _make_speculator(min_n=2, max_n=2, k=2)
    drafts = _propose(
        spec,
        [[1, 2, 3, 1, 2], [4, 5, 6]],
        last_sampled=[10, 20],
    )
    assert drafts[0] == [3, 1]
    assert drafts[1] == [20, 20]


def test_multibatch_independent_choice_of_n():
    """Each row independently picks its longest matched n."""
    spec = _make_speculator(min_n=2, max_n=3, k=2)
    drafts = _propose(
        spec,
        [
            [9, 1, 2, 3, 8, 1, 2, 3],  # 3-gram (1,2,3) at idx 1 → [8, 1]
            [7, 1, 2, 9, 1, 2],  # 2-gram (1,2) at idx 1 → [9, 1]
        ],
    )
    assert drafts[0] == [8, 1]
    assert drafts[1] == [9, 1]


def test_min_n_eq_1():
    """min_n=max_n=1 — single-token n-grams always match if context > 1."""
    spec = _make_speculator(min_n=1, max_n=1, k=2)
    drafts = _propose(spec, [[1, 2, 3, 4, 1]])
    assert drafts == [[2, 3]]


def test_noncontiguous_idx_mapping():
    """propose() reads token rows in place via idx_mapping (non-contiguous)."""
    spec = _make_speculator(min_n=2, max_n=2, k=2)
    drafts = _propose(
        spec,
        [[7, 8, 9, 7, 8], [1, 2, 3, 1, 2]],
        slots=[3, 0],
    )
    assert drafts == [[9, 7], [3, 1]]


def test_construction_validates_speculative_config():
    spec = _make_speculator(min_n=2, max_n=3, k=2)
    assert spec.min_n == 2
    assert spec.max_n == 3
    assert spec.num_speculative_steps == 2
    # No-op hooks must not raise.
    spec.init_cudagraph_manager(None)
    spec.capture()


def _reference_ngram(
    row: list[int], min_n: int, max_n: int, k: int, last_tok: int
) -> list[int]:
    seq_len = len(row)
    for n in range(min(max_n, seq_len - 1), min_n - 1, -1):
        suffix = row[seq_len - n :]
        for pos in range(seq_len - n - 1, -1, -1):
            if row[pos : pos + n] == suffix:
                start = pos + n
                avail = row[start : start + k]
                return avail + [last_tok] * (k - len(avail))
    return [last_tok] * k


@pytest.mark.parametrize("min_n,max_n", [(1, 5), (2, 8), (3, 10)])
def test_matches_reference_across_block_boundaries_and_worst_case(min_n, max_n):
    """Right-to-left scan with early exit matches exact reference across
    block boundaries, dense/all-equal worst-case rows, and bounded grids."""
    spec = _make_speculator(min_n=min_n, max_n=max_n, k=4, max_model_len=2048)
    g = torch.Generator().manual_seed(min_n * 31 + max_n)
    # Small alphabet creates frequent partial matches that exercise early-exit
    # continuation; all-ones exercises worst-case full MAX_N scan; block_l
    # boundary lengths verify matches straddling adjacent blocks.
    rows = [
        torch.randint(0, 6, (spec.block_l + 3,), generator=g).tolist(),
        torch.randint(0, 6, (spec.block_l * 2 + 1,), generator=g).tolist(),
        [1] * (spec.block_l + 17),
        torch.randint(0, 1000, (spec.block_l * 3 - 1,), generator=g).tolist(),
    ]
    last_toks = [11, 22, 33, 44]
    # Simulate post_update where total_len == seq_lens_cpu_upper_bound + 1.
    seq_lens_ub = [len(r) - 1 for r in rows]
    expected = [
        _reference_ngram(r, min_n, max_n, 4, lt) for r, lt in zip(rows, last_toks)
    ]
    actual = _propose(
        spec, rows, last_sampled=last_toks, seq_lens_cpu_upper_bound=seq_lens_ub
    )
    assert actual == expected


def test_large_context_multi_reduce_block_and_dynamic_grid_boundary(
    monkeypatch: pytest.MonkeyPatch,
):
    """n_blocks > REDUCE_BLOCK (256) and exact block_l boundary with
    seq_lens_cpu_upper_bound == total_len - 1 must find rightmost matches."""
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    # max_model_len=70000 -> block_l=256, n_blocks=274 > reduce_block=256.
    spec = _make_speculator(min_n=2, max_n=5, k=3, max_num_seqs=2, max_model_len=70000)
    assert spec.n_blocks > spec.reduce_block

    # Row 0: match ends at end_pos = 256 (first lane of block 1) with
    # total_len = 259, seq_lens_cpu_upper_bound = 258 (active_blocks = 2).
    row_short = [0] * 255 + [7, 8, 7, 8]
    # Row 1: spans > 256 blocks (len = 65909) with match past block 256.
    row_long = [1] * 65900 + [4, 5, 6, 77, 88, 99, 4, 5, 6]
    rows = [row_short, row_long]
    seq_lens_ub = [len(r) - 1 for r in rows]
    expected = [_reference_ngram(r, 2, 5, 3, 12) for r in rows]
    actual = _propose(
        spec, rows, last_sampled=[12, 12], seq_lens_cpu_upper_bound=seq_lens_ub
    )
    assert actual == expected

    # Verify zero GPU-CPU syncs on steady-state propose() with dynamic grid.
    if current_platform.is_cuda():
        torch.accelerator.synchronize()
        idx_mapping = torch.tensor([0, 1], dtype=torch.int64, device=DEVICE)
        input_batch = SimpleNamespace(
            num_reqs=2,
            idx_mapping=idx_mapping,
            seq_lens_cpu_upper_bound=torch.tensor(seq_lens_ub, dtype=torch.int32),
        )
        num_sampled = torch.tensor([1, 1], dtype=torch.int32, device=DEVICE)
        num_rejected = torch.zeros(2, dtype=torch.int32, device=DEVICE)
        last_sampled = torch.full((2, 1), 12, dtype=torch.int64, device=DEVICE)
        next_prefill = torch.zeros(2, dtype=torch.int32, device=DEVICE)
        temp = torch.zeros(2, dtype=torch.float32, device=DEVICE)
        seeds = torch.zeros(2, dtype=torch.int64, device=DEVICE)
        empty = torch.empty(0, device=DEVICE)
        torch.cuda.set_sync_debug_mode("error")
        try:
            drafts = spec.propose(
                input_batch=input_batch,
                attn_metadata=None,
                slot_mappings=None,
                last_hidden_states=empty,
                aux_hidden_states=None,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                last_sampled=last_sampled,
                next_prefill_tokens=next_prefill,
                temperature=temp,
                seeds=seeds,
                dp_sync_state=None,
            )
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.accelerator.synchronize()
        assert drafts.cpu().tolist() == expected
