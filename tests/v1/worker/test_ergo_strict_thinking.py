# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.models.ergo.strict_thinking import (
    ErgoStrictThinkingLogitsProcessor,
    apply_strict_thinking,
)
from vllm.tokenizers.ergo import REASONING_END, REASONING_START, ErgoTokenizer
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcRequestState,
)


def _ref_apply_strict_thinking(
    logits: torch.Tensor,
    all_token_ids: torch.Tensor,
    idx_mapping: torch.Tensor,
    total_len: torch.Tensor,
    prompt_len: torch.Tensor,
    scanned: torch.Tensor,
    closed: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    input_ids: torch.Tensor,
    pos: torch.Tensor,
    end_id: int,
    excluded_ids: torch.Tensor,
) -> None:
    for slot_t in idx_mapping.tolist():
        end = int(total_len[slot_t].item())
        start = int(scanned[slot_t].item())
        if (
            not bool(closed[slot_t].item())
            and start < end
            and (all_token_ids[slot_t, start:end] == end_id).any()
        ):
            closed[slot_t] = True
        scanned[slot_t] = end

    c = closed[expanded_idx_mapping]
    p = prompt_len[expanded_idx_mapping]
    draft_end = ((input_ids == end_id) & (expanded_local_pos > 0)).to(torch.int32)
    seen = draft_end.cumsum(0)
    rows = torch.arange(logits.shape[0], device=logits.device)
    thinking = ~c & (seen == seen[rows - expanded_local_pos])
    empty = thinking & (pos + 1 == p)
    logits[:, excluded_ids] = logits[:, excluded_ids].masked_fill(
        thinking[:, None], float("-inf")
    )
    logits[:, end_id] = logits[:, end_id].masked_fill(empty, float("-inf"))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("num_excluded", [1, 64, 513])
@pytest.mark.parametrize("slice_offset", [0, 1])
def test_apply_strict_thinking_matches_reference(
    dtype: torch.dtype, num_excluded: int, slice_offset: int
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(42)
    vocab_size = 2048
    end_id = 7
    rows_per_req = [9, 1, 5, 9, 2, 9, 3, 9, 4, 9, 6, 9]
    num_reqs = len(rows_per_req)
    max_reqs = 32
    max_len = 512

    excluded_ids = torch.arange(0, num_excluded + 1, device=device, dtype=torch.int64)
    excluded_ids = excluded_ids[excluded_ids != end_id][:num_excluded].contiguous()

    all_token_ids = torch.randint(
        10,
        vocab_size,
        (max_reqs, max_len),
        device=device,
        dtype=torch.int32,
        generator=g,
    )
    prompt_len = torch.randint(
        5, 40, (max_reqs,), device=device, dtype=torch.int32, generator=g
    )
    total_len = prompt_len + torch.randint(
        0, 200, (max_reqs,), device=device, dtype=torch.int32, generator=g
    )
    scanned = torch.minimum(
        total_len,
        torch.maximum(
            prompt_len,
            total_len
            - torch.randint(
                0, 180, (max_reqs,), device=device, dtype=torch.int32, generator=g
            ),
        ),
    )
    closed = torch.zeros(max_reqs, device=device, dtype=torch.bool)
    idx_mapping = torch.randperm(max_reqs, device=device, generator=g)[:num_reqs].to(
        torch.int32
    )

    exp_idx_list: list[int] = []
    exp_lp_list: list[int] = []
    input_ids_list: list[int] = []
    pos_list: list[int] = []

    for r_i, n_r in enumerate(rows_per_req):
        slot = int(idx_mapping[r_i].item())
        mode = r_i % 6
        if mode == 0:
            # Empty thinking block at local_pos=0.
            closed[slot] = False
            total_len[slot] = prompt_len[slot]
            scanned[slot] = prompt_len[slot]
        elif mode == 1:
            # Deterministic second-tile hit: end_id at scanned + 128.
            closed[slot] = False
            prompt_len[slot] = 10
            scanned[slot] = 20
            total_len[slot] = 160
            all_token_ids[slot, 20 + 128] = end_id
        elif mode == 2:
            closed[slot] = True
        elif mode == 5:
            # Marker strictly before scanned must not close an open request.
            closed[slot] = False
            prompt_len[slot] = 10
            scanned[slot] = 20
            total_len[slot] = 35
            all_token_ids[slot, 19] = end_id
        else:
            closed[slot] = False

        base_pos = int(total_len[slot].item()) - 1
        for lp in range(n_r):
            exp_idx_list.append(slot)
            exp_lp_list.append(lp)
            pos_list.append(base_pos + lp)
            tok = 42
            if mode == 3 and lp == max(1, n_r // 2) and n_r > 1:
                # Draft token closes the block mid-speculation.
                tok = end_id
            elif mode == 4 and lp == 0:
                # local_pos=0 holds committed token; must not trigger draft close.
                tok = end_id
            input_ids_list.append(tok)

    num_rows = len(exp_idx_list)
    pad = slice_offset
    exp_idx = torch.tensor([0] * pad + exp_idx_list, device=device, dtype=torch.int32)[
        pad:
    ]
    exp_lp = torch.tensor([0] * pad + exp_lp_list, device=device, dtype=torch.int32)[
        pad:
    ]
    input_ids = torch.tensor(
        [0] * pad + input_ids_list, device=device, dtype=torch.int32
    )[pad:]
    pos = torch.tensor([0] * pad + pos_list, device=device, dtype=torch.int64)[pad:]

    logits_ref = torch.randn(
        (num_rows, vocab_size), device=device, dtype=dtype, generator=g
    )
    logits_fused = logits_ref.clone()
    scanned_ref, closed_ref = scanned.clone(), closed.clone()
    scanned_fused, closed_fused = scanned.clone(), closed.clone()

    _ref_apply_strict_thinking(
        logits_ref,
        all_token_ids,
        idx_mapping,
        total_len,
        prompt_len,
        scanned_ref,
        closed_ref,
        exp_idx,
        exp_lp,
        input_ids,
        pos,
        end_id,
        excluded_ids,
    )
    apply_strict_thinking(
        logits_fused,
        all_token_ids,
        total_len,
        prompt_len,
        scanned_fused,
        closed_fused,
        exp_idx,
        exp_lp,
        input_ids,
        pos,
        end_id,
        excluded_ids,
    )

    assert torch.equal(logits_ref, logits_fused)
    assert torch.equal(closed_ref, closed_fused)
    assert torch.equal(scanned_ref, scanned_fused)


def test_apply_strict_thinking_empty_batch():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    device = torch.device("cuda")
    logits = torch.empty((0, 128), device=device, dtype=torch.float32)
    z = torch.empty((0,), device=device, dtype=torch.int32)
    apply_strict_thinking(
        logits,
        torch.zeros((4, 16), device=device, dtype=torch.int32),
        torch.zeros((4,), device=device, dtype=torch.int32),
        torch.zeros((4,), device=device, dtype=torch.int32),
        torch.zeros((4,), device=device, dtype=torch.int32),
        torch.zeros((4,), device=device, dtype=torch.bool),
        z,
        z,
        z,
        z.to(torch.int64),
        7,
        torch.tensor([1, 2], device=device, dtype=torch.int64),
    )


def _make_fake_processor(monkeypatch, device: torch.device, vocab_size: int = 128):
    start_id, end_id = 5, 7
    fake_tok = ErgoTokenizer.__new__(ErgoTokenizer)
    fake_tok.control_ids = {REASONING_START: start_id, REASONING_END: end_id}
    fake_tok._special_ids = [1, 2, 5, 7, 9]

    monkeypatch.setattr(
        "vllm.tokenizers.cached_tokenizer_from_config", lambda _mc: fake_tok
    )

    max_reqs, max_len = 8, 64
    all_ids = torch.full((max_reqs, max_len), 42, device=device, dtype=torch.int32)
    prompt_np = np.zeros(max_reqs, dtype=np.int32)
    prefill_np = np.zeros(max_reqs, dtype=np.int32)
    prompt_gpu = torch.zeros(max_reqs, device=device, dtype=torch.int32)
    total_gpu = torch.zeros(max_reqs, device=device, dtype=torch.int32)

    req_states = LogitsProcRequestState(
        device=device,
        max_num_reqs=max_reqs,
        vocab_size=vocab_size,
        all_token_ids=SimpleNamespace(gpu=all_ids),
        prompt_len=SimpleNamespace(np=prompt_np, gpu=prompt_gpu),
        prefill_len=SimpleNamespace(np=prefill_np),
        total_len=SimpleNamespace(gpu=total_gpu),
    )
    vllm_config = SimpleNamespace(model_config=SimpleNamespace())
    proc = ErgoStrictThinkingLogitsProcessor(vllm_config, req_states)
    return proc, req_states, start_id, end_id


def test_processor_rejects_out_of_range_special_ids(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    with pytest.raises(ValueError, match="within \\[0, 8\\)"):
        _make_fake_processor(monkeypatch, torch.device("cuda"), vocab_size=8)


def test_processor_lifecycle_resume_recycle_and_shard_migration(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    device = torch.device("cuda")
    proc, st, start_id, end_id = _make_fake_processor(monkeypatch, device)
    slot = 2

    # 1. Resumed request whose partial output already contains end_id -> closed.
    st.all_token_ids.gpu[slot, :6] = torch.tensor(
        [10, 11, start_id, 20, end_id, 21], device=device, dtype=torch.int32
    )
    st.prompt_len.np[slot] = 3
    st.prompt_len.gpu[slot] = 3
    st.prefill_len.np[slot] = 6
    st.total_len.gpu[slot] = 6
    proc.add_request(slot, sampling_params=None)
    proc.apply_staged_writes()

    logits = torch.zeros((1, 128), device=device, dtype=torch.float32)
    ctx = LogitsContext(
        expanded_idx_mapping=torch.tensor([slot], device=device, dtype=torch.int32),
        idx_mapping=torch.tensor([slot], device=device, dtype=torch.int32),
        idx_mapping_np=np.array([slot], dtype=np.int32),
        expanded_local_pos=torch.tensor([0], device=device, dtype=torch.int32),
        input_ids=torch.tensor([21], device=device, dtype=torch.int32),
        pos=torch.tensor([5], device=device, dtype=torch.int64),
        seq_lens_upper_bound_np=np.array([6], dtype=np.int32),
    )
    proc.apply(logits, ctx)
    assert torch.isfinite(logits).all()

    # 2. Recycle slot for a fresh open request (prompt ends with start_id).
    st.all_token_ids.gpu[slot, :4] = torch.tensor(
        [10, 11, 12, start_id], device=device, dtype=torch.int32
    )
    st.prompt_len.np[slot] = 4
    st.prompt_len.gpu[slot] = 4
    st.prefill_len.np[slot] = 4
    st.total_len.gpu[slot] = 4
    proc.add_request(slot, sampling_params=None)
    proc.apply_staged_writes()

    logits.zero_()
    ctx = LogitsContext(
        expanded_idx_mapping=torch.tensor([slot], device=device, dtype=torch.int32),
        idx_mapping=torch.tensor([slot], device=device, dtype=torch.int32),
        idx_mapping_np=np.array([slot], dtype=np.int32),
        expanded_local_pos=torch.tensor([0], device=device, dtype=torch.int32),
        input_ids=torch.tensor([start_id], device=device, dtype=torch.int32),
        pos=torch.tensor([3], device=device, dtype=torch.int64),
        seq_lens_upper_bound_np=np.array([4], dtype=np.int32),
    )
    proc.apply(logits, ctx)
    # Empty thinking block: both excluded_ids and end_id are masked.
    assert torch.isneginf(logits[0, proc.excluded_ids]).all()
    assert torch.isneginf(logits[0, end_id])

    # 3. Shard migration: slot advances elsewhere and commits end_id while absent,
    #    then returns to this rank -> row 0 must already be unmasked.
    st.all_token_ids.gpu[slot, 4:8] = torch.tensor(
        [30, 31, end_id, 32], device=device, dtype=torch.int32
    )
    st.total_len.gpu[slot] = 8
    logits.zero_()
    ctx = LogitsContext(
        expanded_idx_mapping=torch.tensor([slot], device=device, dtype=torch.int32),
        idx_mapping=torch.tensor([slot], device=device, dtype=torch.int32),
        idx_mapping_np=np.array([slot], dtype=np.int32),
        expanded_local_pos=torch.tensor([0], device=device, dtype=torch.int32),
        input_ids=torch.tensor([32], device=device, dtype=torch.int32),
        pos=torch.tensor([7], device=device, dtype=torch.int64),
        seq_lens_upper_bound_np=np.array([8], dtype=np.int32),
    )
    proc.apply(logits, ctx)
    assert torch.isfinite(logits).all()
