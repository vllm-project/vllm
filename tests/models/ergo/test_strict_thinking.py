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
from vllm.platforms import current_platform
from vllm.tokenizers.ergo import REASONING_END, REASONING_START, ErgoTokenizer
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcRequestState,
)

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="CUDA, ROCm or XPU required",
)
DEVICE = current_platform.device_type


def _ref_strict_thinking(
    logits,
    all_token_ids,
    idx_mapping,
    total_len,
    prompt_len,
    scanned,
    closed,
    exp_idx,
    exp_lp,
    input_ids,
    pos,
    end_id,
    excluded_ids,
):
    for s in idx_mapping.tolist():
        start, end = int(scanned[s]), int(total_len[s])
        if not bool(closed[s]) and start < end:
            closed[s] = bool((all_token_ids[s, start:end] == end_id).any())
        scanned[s] = end
    draft_end = ((input_ids == end_id) & (exp_lp > 0)).to(torch.int32)
    seen = draft_end.cumsum(0)
    rows = torch.arange(logits.shape[0], device=logits.device)
    thinking = ~closed[exp_idx] & (seen == seen[rows - exp_lp])
    empty = thinking & (pos + 1 == prompt_len[exp_idx])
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
    dev = torch.device(DEVICE)
    g = torch.Generator(device=dev).manual_seed(42)
    vocab, end_id, max_reqs, max_len = 2048, 7, 32, 512
    rows_per_req = [9, 1, 5, 9, 2, 9, 3, 9, 4, 9, 6, 9]

    excl = torch.arange(num_excluded + 1, device=dev)
    excluded_ids = excl[excl != end_id][:num_excluded].contiguous()
    all_ids = torch.randint(
        10, vocab, (max_reqs, max_len), device=dev, dtype=torch.int32, generator=g
    )
    p_len = torch.full((max_reqs,), 10, device=dev, dtype=torch.int32)
    t_len = torch.full((max_reqs,), 40, device=dev, dtype=torch.int32)
    scanned = torch.full((max_reqs,), 20, device=dev, dtype=torch.int32)
    closed = torch.zeros(max_reqs, device=dev, dtype=torch.bool)
    idx_map = torch.randperm(max_reqs, device=dev, generator=g)[: len(rows_per_req)].to(
        torch.int32
    )

    e_idx, e_lp, i_ids, pos_l = [], [], [], []
    for i, n_r in enumerate(rows_per_req):
        s, mode = int(idx_map[i]), i % 6
        if mode == 0:  # empty thinking block at local_pos=0
            t_len[s] = scanned[s] = p_len[s]
        elif mode == 1:  # second-tile committed close (scanned + 128)
            t_len[s] = 160
            all_ids[s, 20 + 128] = end_id
        elif mode == 2:  # already closed
            closed[s] = True
        elif mode == 5:  # marker before scanned must not close
            all_ids[s, 19] = end_id

        base_pos = int(t_len[s]) - 1
        for lp in range(n_r):
            e_idx.append(s)
            e_lp.append(lp)
            pos_l.append(base_pos + lp)
            tok = (
                end_id
                if (mode == 3 and lp == max(1, n_r // 2) and n_r > 1)
                or (mode == 4 and lp == 0)
                else 42
            )
            i_ids.append(tok)

    pad = slice_offset

    def t32(xs: list[int]) -> torch.Tensor:
        return torch.tensor([0] * pad + xs, device=dev, dtype=torch.int32)[pad:]

    exp_idx, exp_lp, input_ids = t32(e_idx), t32(e_lp), t32(i_ids)
    pos = torch.tensor([0] * pad + pos_l, device=dev, dtype=torch.int64)[pad:]

    ref_logits = torch.randn((len(e_idx), vocab), device=dev, dtype=dtype, generator=g)
    got_logits = ref_logits.clone()
    ref_sc, ref_cl = scanned.clone(), closed.clone()
    got_sc, got_cl = scanned.clone(), closed.clone()

    _ref_strict_thinking(
        ref_logits,
        all_ids,
        idx_map,
        t_len,
        p_len,
        ref_sc,
        ref_cl,
        exp_idx,
        exp_lp,
        input_ids,
        pos,
        end_id,
        excluded_ids,
    )
    apply_strict_thinking(
        got_logits,
        all_ids,
        t_len,
        p_len,
        got_sc,
        got_cl,
        exp_idx,
        exp_lp,
        input_ids,
        pos,
        end_id,
        excluded_ids,
    )

    assert torch.equal(ref_logits, got_logits)
    assert torch.equal(ref_cl, got_cl)
    assert torch.equal(ref_sc, got_sc)


def test_apply_strict_thinking_empty_batch():
    dev = torch.device(DEVICE)
    z32 = torch.empty((0,), device=dev, dtype=torch.int32)
    z4 = torch.zeros((4,), device=dev, dtype=torch.int32)
    apply_strict_thinking(
        torch.empty((0, 128), device=dev),
        torch.zeros((4, 16), device=dev, dtype=torch.int32),
        z4,
        z4,
        z4,
        torch.zeros((4,), device=dev, dtype=torch.bool),
        z32,
        z32,
        z32,
        z32.to(torch.int64),
        7,
        torch.tensor([1, 2], device=dev),
    )


def _make_processor(monkeypatch, dev: torch.device, vocab_size: int = 128):
    tok = ErgoTokenizer.__new__(ErgoTokenizer)
    tok.control_ids = {REASONING_START: 5, REASONING_END: 7}
    tok._special_ids = [1, 2, 5, 7, 9]
    monkeypatch.setattr("vllm.tokenizers.cached_tokenizer_from_config", lambda _: tok)

    st = LogitsProcRequestState(
        device=dev,
        max_num_reqs=8,
        vocab_size=vocab_size,
        all_token_ids=SimpleNamespace(
            gpu=torch.full((8, 64), 42, device=dev, dtype=torch.int32)
        ),
        prompt_len=SimpleNamespace(
            np=np.zeros(8, np.int32), gpu=torch.zeros(8, device=dev, dtype=torch.int32)
        ),
        prefill_len=SimpleNamespace(np=np.zeros(8, np.int32)),
        total_len=SimpleNamespace(gpu=torch.zeros(8, device=dev, dtype=torch.int32)),
    )
    return ErgoStrictThinkingLogitsProcessor(
        SimpleNamespace(model_config=SimpleNamespace()), st
    ), st


def test_processor_rejects_out_of_range_special_ids(monkeypatch):
    with pytest.raises(ValueError, match="within \\[0, 8\\)"):
        _make_processor(monkeypatch, torch.device(DEVICE), vocab_size=8)


def test_processor_lifecycle(monkeypatch):
    dev = torch.device(DEVICE)
    proc, st = _make_processor(monkeypatch, dev)
    slot, start_id, end_id = 2, 5, 7

    def run_step(tok_id: int, length: int) -> torch.Tensor:
        logits = torch.zeros((1, 128), device=dev)
        ctx = LogitsContext(
            expanded_idx_mapping=torch.tensor([slot], device=dev, dtype=torch.int32),
            idx_mapping=torch.tensor([slot], device=dev, dtype=torch.int32),
            idx_mapping_np=np.array([slot], dtype=np.int32),
            expanded_local_pos=torch.tensor([0], device=dev, dtype=torch.int32),
            input_ids=torch.tensor([tok_id], device=dev, dtype=torch.int32),
            pos=torch.tensor([length - 1], device=dev, dtype=torch.int64),
            seq_lens_upper_bound_np=np.array([length], dtype=np.int32),
        )
        return proc.apply(logits, ctx)

    # 1. Resumed request with end_id already in output -> closed.
    st.all_token_ids.gpu[slot, :6] = torch.tensor(
        [10, 11, start_id, 20, end_id, 21], device=dev, dtype=torch.int32
    )
    st.prompt_len.np[slot] = st.prompt_len.gpu[slot] = 3
    st.prefill_len.np[slot] = st.total_len.gpu[slot] = 6
    proc.add_request(slot, None)
    proc.apply_staged_writes()
    assert torch.isfinite(run_step(21, 6)).all()

    # 2. Recycle slot for fresh open request -> empty block masks excluded_ids + end_id.
    st.all_token_ids.gpu[slot, :4] = torch.tensor(
        [10, 11, 12, start_id], device=dev, dtype=torch.int32
    )
    st.prompt_len.np[slot] = st.prompt_len.gpu[slot] = 4
    st.prefill_len.np[slot] = st.total_len.gpu[slot] = 4
    proc.add_request(slot, None)
    proc.apply_staged_writes()
    out = run_step(start_id, 4)
    assert torch.isneginf(out[0, proc.excluded_ids]).all() and torch.isneginf(
        out[0, end_id]
    )

    # 3. End token committed between this rank's samples -> unmasked on return.
    st.all_token_ids.gpu[slot, 4:8] = torch.tensor(
        [30, 31, end_id, 32], device=dev, dtype=torch.int32
    )
    st.total_len.gpu[slot] = 8
    assert torch.isfinite(run_step(32, 8)).all()
