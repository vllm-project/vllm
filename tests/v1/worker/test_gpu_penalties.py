# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import Counter

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip("CUDA required for MRV2 penalties tests", allow_module_level=True)

import vllm.utils.gpu_sync_debug as gsd
import vllm.v1.worker.gpu.sample.penalties as penalties_mod
from tests.utils import create_new_process_for_each_test
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.input_batch import post_update
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcRequestState,
)
from vllm.v1.worker.gpu.sample.penalties import PenaltiesState
from vllm.v1.worker.gpu.states import RequestState

DEVICE = torch.device(current_platform.device_type)
VOCAB_SIZE = 256


def _sp(r: float = 1.0, f: float = 0.0, p: float = 0.0) -> SamplingParams:
    return SamplingParams(repetition_penalty=r, frequency_penalty=f, presence_penalty=p)


def _ref(logits: torch.Tensor, prompt: list[int], out: list[int], sp: SamplingParams):
    rep = float(np.float32(sp.repetition_penalty))
    freq = float(np.float32(sp.frequency_penalty))
    pres = float(np.float32(sp.presence_penalty))
    if rep != 1.0:
        for t in set(prompt + out):
            logits[t] = logits[t] / rep if logits[t] > 0 else logits[t] * rep
    if freq != 0.0 or pres != 0.0:
        for t, c in Counter(out).items():
            logits[t] -= freq * c + pres


def _make_state(
    max_reqs: int = 8,
    max_len: int = 128,
    vocab: int = VOCAB_SIZE,
    use_dense: bool = False,
) -> tuple[RequestState, PenaltiesState]:
    rs = RequestState(
        max_reqs,
        max_len,
        max_reqs * 4,
        4,
        vocab,
        device=DEVICE,
        use_dense_all_token_ids=use_dense,
    )
    return rs, PenaltiesState(None, LogitsProcRequestState.from_request_state(rs))


def _t(x, dt: torch.dtype) -> torch.Tensor:
    return (
        x if isinstance(x, torch.Tensor) else torch.tensor(x, dtype=dt, device=DEVICE)
    )


def _ctx(idx, exp_idx, exp_pos, inp, ub, idx_np=None) -> LogitsContext:
    et = _t(exp_idx, torch.int64)
    return LogitsContext(
        expanded_idx_mapping=et,
        idx_mapping=_t(idx, torch.int64),
        idx_mapping_np=(
            idx_np if idx_np is not None else np.array(idx, dtype=np.int32)
        ),
        expanded_local_pos=_t(exp_pos, torch.int32),
        input_ids=_t(inp, torch.int32),
        pos=torch.zeros(et.shape[0], dtype=torch.int32, device=DEVICE),
        seq_lens_upper_bound_np=np.array(ub, dtype=np.int32),
    )


def test_v2_penalties_vram_noop_and_fp32_rounding():
    """output_bin_counts is None (bounded persistent VRAM) and float64->float32
    rounding matches across add_request, compaction, and _penalties_kernel."""
    torch.accelerator.synchronize()
    m0 = torch.accelerator.memory_allocated()
    rs, state = _make_state(max_reqs=64, vocab=8192)
    torch.accelerator.synchronize()
    assert state.output_bin_counts is None
    assert torch.accelerator.memory_allocated() - m0 < 1024 * 1024

    for i in range(4):
        rs.add_request(f"r{i}", 3, [1, 2, 3, 4, 5], 5, max_tokens=16)
    rs.apply_staged_writes()
    r = [rs.req_id_to_index[f"r{i}"] for i in range(4)]

    # All-noop (incl. 1.0 + 1e-10 rounding to 1.0 in fp32) leaves logits untouched.
    assert not state.add_request(r[0], _sp())
    assert not state.add_request(r[1], _sp(1.0 + 1e-10))
    state.apply_staged_writes()
    base = torch.linspace(-2.0, 2.0, 8192, device=DEVICE)
    noop = base.repeat(2, 1)
    state.apply(noop, _ctx(r[:2], r[:2], [0, 0], [5, 5], [5, 5]))
    assert torch.equal(noop.cpu(), base.cpu().repeat(2, 1))

    # Mixed [rounded-noop, tiny-active, -0.0 noop, negative/sub-1 active].
    params = [_sp(1.0 + 1e-10), _sp(f=1e-4), _sp(p=-0.0), _sp(0.9, -0.1)]
    flags = [state.add_request(r[i], params[i]) for i in range(4)]
    assert flags == [False, True, False, True]
    state.apply_staged_writes()
    for k in (1, 2):
        logits = base.repeat(4 * k, 1)
        exp = logits.cpu().clone()
        for i, sp in enumerate(params):
            for p in range(k):
                _ref(exp[i * k + p], [1, 2, 3], [4, 5] + ([6] if p else []), sp)
        eidx = [x for x in r for _ in range(k)]
        inp = ([5, 6] if k == 2 else [5]) * 4
        state.apply(logits, _ctx(r, eidx, list(range(k)) * 4, inp, [4 + k] * 4))
        torch.testing.assert_close(logits.cpu(), exp, atol=1e-5, rtol=1e-5)

    # Reusing an active slot with rounded-to-noop clears penalties.
    assert not state.add_request(r[1], _sp(1.0 + 1e-10))
    state.apply_staged_writes()
    logits, exp = base.repeat(4, 1), base.cpu().repeat(4, 1)
    _ref(exp[3], [1, 2, 3], [4, 5], params[3])
    state.apply(logits, _ctx(r, r, [0] * 4, [5] * 4, [5] * 4))
    torch.testing.assert_close(logits.cpu(), exp, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("use_spec", "is_mixed"),
    [
        pytest.param(False, False, id="all_active"),
        pytest.param(False, True, id="mixed_non_spec"),
        pytest.param(True, False, id="all_active_spec"),
        pytest.param(True, True, id="mixed_spec"),
    ],
)
@pytest.mark.parametrize("budget_kind", ["sub_row", "four_rows", "over_active"])
def test_v2_penalties_scratch_budget_and_multi_chunk_parity(
    monkeypatch: pytest.MonkeyPatch, use_spec: bool, is_mixed: bool, budget_kind: str
):
    """Enforces _MAX_SCRATCH_BYTES (>= 1 row), storage reuse, prefill-only chunk
    skipping, and parity across all 4 modes, non-aligned vocab (257), preemption
    (ub < prefill_len), and conservative CPU bounds."""
    vocab, num_active = 257, 10
    row_bytes = vocab * 4
    budget = {
        "sub_row": row_bytes // 2,
        "four_rows": row_bytes * 4,
        "over_active": row_bytes * (num_active + 4),
    }[budget_kind]
    exp_rows = max(1, min(num_active, budget // row_bytes))
    monkeypatch.setattr(penalties_mod, "_MAX_SCRATCH_BYTES", budget)

    inactive_pos = {0, 4, 8, 12} if is_mixed else set()
    total_reqs = num_active + len(inactive_pos)
    rs, state = _make_state(max_reqs=total_reqs + 2, vocab=vocab)

    rng, edge = np.random.default_rng(0), [0, 31, 32, vocab - 1]
    meta, idx_map, exp_idx, exp_pos, inp_ids, ubs = [], [], [], [], [], []
    act, act_has_out, pf_i = 0, [], -1
    for i in range(total_reqs):
        prompt = edge + rng.integers(0, vocab, size=2).tolist()
        is_act = i not in inactive_pos
        pf_only = is_act and 4 <= act < 8
        if pf_only and pf_i < 0:
            pf_i = i
        out = [] if pf_only else edge + rng.integers(0, vocab, size=1 + i % 7).tolist()
        is_preempt = is_act and act == 1
        rs.add_request(
            f"r{i}", 6, prompt + out, 2 if is_preempt else 6 + len(out), max_tokens=32
        )
        ridx = rs.req_id_to_index[f"r{i}"]
        if is_act:
            act += 1
            sp = (
                _sp(0.8, -0.2, -0.1)
                if act == 9
                else _sp(1.0 + 0.1 * (i % 4), 0.2 * (1 + i % 3), 0.15 * ((i + 1) % 3))
            )
            act_has_out.append(not pf_only)
        else:
            sp = _sp()
        state.add_request(ridx, sp)
        nrows = (1 + i % 3) if (use_spec and not pf_only) else 1
        meta.append((prompt, out, sp, nrows))
        idx_map.append(ridx)
        exp_idx.extend([ridx] * nrows)
        exp_pos.extend(range(nrows))
        inp_ids.extend((i * 7 + p) % vocab for p in range(nrows))
        ubs.append(3 if is_preempt else 6 + len(out) + nrows - 1)

    assert act == num_active and (len(exp_idx) > len(idx_map)) == use_spec
    rs.apply_staged_writes()
    state.apply_staged_writes()

    real_bc, captured = penalties_mod.bincount_output, []

    def spy_bc(*a, **kw):
        sc = a[4]
        rec = (sc.dtype, tuple(sc.shape), sc.nbytes, sc.data_ptr())
        captured.append((rec, kw.get("req_offset", 0), kw.get("num_reqs")))
        return real_bc(*a, **kw)

    monkeypatch.setattr(penalties_mod, "bincount_output", spy_bc)
    pf_ridx, pf_prompt, pf_sp = idx_map[pf_i], meta[pf_i][0], meta[pf_i][2]
    state.apply(
        torch.ones((1, vocab), device=DEVICE), _ctx([pf_ridx], [pf_ridx], [0], [0], [6])
    )
    assert captured == []

    gen = torch.Generator(device=DEVICE).manual_seed(42)
    logits = torch.randn((len(exp_idx), vocab), device=DEVICE, generator=gen)
    exp = logits.cpu().clone()
    row = 0
    for prompt, out, sp, nrows in meta:
        for p in range(nrows):
            _ref(
                exp[row],
                prompt,
                out + (inp_ids[row - p + 1 : row + 1] if p else []),
                sp,
            )
            row += 1
    state.apply(logits, _ctx(idx_map, exp_idx, exp_pos, inp_ids, ubs + [0, 0]))

    want_slices = [
        (s, min(exp_rows, num_active - s))
        for s in range(0, num_active, exp_rows)
        if any(act_has_out[s : s + exp_rows])
    ]
    assert [(off, n) for _, off, n in captured] == want_slices
    assert len({rec[3] for rec, _, _ in captured}) == 1
    for (dt, shape, nb, _), _, _ in captured:
        assert dt == torch.int32 and shape == (exp_rows, vocab)
        assert nb <= max(budget, row_bytes)
    torch.testing.assert_close(logits.cpu(), exp, atol=1e-5, rtol=1e-5)

    cons = torch.linspace(-1.0, 1.0, vocab, device=DEVICE).unsqueeze(0)
    cons_exp = cons.cpu().clone()
    _ref(cons_exp[0], pf_prompt, [], pf_sp)
    state.apply(cons, _ctx([pf_ridx], [pf_ridx], [0], [0], [14]))
    torch.testing.assert_close(cons.cpu(), cons_exp, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("use_spec", [False, True])
def test_v2_penalties_tile_and_output_block_boundaries(use_spec: bool):
    """BLOCK_SIZE=1024 compaction tiles (2049 reqs, rotated empty tiles) and
    output-block boundary via post_update (1023->1025, stale tokens, spec reject)."""
    vocab, num_reqs, k = 32, 2049, (2 if use_spec else 1)
    rs, state = _make_state(max_reqs=num_reqs + 8, max_len=16, vocab=vocab)
    sp = _sp(1.25, 0.2, 0.1)
    ridxs = []
    for i in range(num_reqs):
        toks = [i % vocab, (i + 1) % vocab, (i + 2) % vocab]
        rs.add_request(f"r{i}", 2, toks, 3, max_tokens=8)
        ridxs.append(rs.req_id_to_index[f"r{i}"])
    perm = np.random.default_rng(7).permutation(num_reqs).tolist()
    batch, active_pos = [ridxs[p] for p in perm], {0, 511, 1023, 2048}
    for pos, ridx in enumerate(batch):
        state.add_request(ridx, sp if pos in active_pos else _sp())
    rs.apply_staged_writes()
    state.apply_staged_writes()

    for shift in (0, 1024):
        order = [(p - shift) % num_reqs for p in range(num_reqs)]
        ordered = [batch[p] for p in order]
        eidx = [r for r in ordered for _ in range(k)]
        epos = [p for _ in ordered for p in range(k)]
        inp = [(r + p) % vocab for r in ordered for p in range(k)]
        logits = torch.ones((len(eidx), vocab), device=DEVICE)
        state.apply(logits, _ctx(ordered, eidx, epos, inp, [2 + k] * num_reqs))
        exp = torch.ones((len(eidx), vocab))
        for bi, opos in enumerate(order):
            if opos in active_pos:
                oi = perm[opos]
                for p in range(k):
                    row = bi * k + p
                    out = [(oi + 2) % vocab] + ([inp[row]] if p else [])
                    _ref(exp[row], [oi % vocab, (oi + 1) % vocab], out, sp)
        torch.testing.assert_close(logits.cpu(), exp, atol=1e-5, rtol=1e-5)

    # Output BLOCK_SIZE=1024 via post_update (UVA & dense) + stale token + spec reject.
    rs, state = _make_state(max_reqs=4, max_len=2200, use_dense=use_spec)
    prompt, init_out = [1, 2, 3], [42] * 1022 + [7]
    rs.add_request("r0", 3, prompt + init_out, 1026, max_tokens=2048)
    rs.apply_staged_writes()
    r0 = rs.req_id_to_index["r0"]
    rs.all_token_ids.gpu[r0, 1026:1042] = 99
    sp2 = _sp(1.25, 0.01, 0.2)
    state.add_request(r0, sp2)
    state.apply_staged_writes()
    post_update(
        _t([r0], torch.int64),
        rs.num_computed_tokens.gpu,
        rs.last_sampled_tokens,
        state.output_bin_counts,
        _t([[42, 42, 88, 89]], torch.int64),
        _t([2], torch.int32),
        _t([2], torch.int32),
        _t([0, 4], torch.int32),
        rs.all_token_ids.gpu,
        rs.total_len.gpu,
    )
    logits = torch.linspace(-2.0, 2.0, VOCAB_SIZE, device=DEVICE).unsqueeze(0)
    exp = logits.cpu().clone()
    _ref(exp[0], prompt, init_out + [42, 42], sp2)
    state.apply(logits, _ctx([r0], [r0], [0], [42], [1044]))
    torch.testing.assert_close(logits.cpu(), exp, atol=1e-4, rtol=1e-4)


def test_v2_penalties_slot_reuse_and_skip_prompt_scan():
    """Frequency/presence-only requests skip prompt_bin_mask scans and ignore
    stale bits; subsequent repetition_penalty occupants clear old bits."""
    rs, state = _make_state(max_reqs=4)
    rs.add_request("r1", 2, [11, 12, 13], 3, max_tokens=16)
    rs.apply_staged_writes()
    slot = rs.req_id_to_index["r1"]
    state.add_request(slot, _sp(2.0))
    state.apply_staged_writes()
    mask_r1 = state.prompt_bin_mask[slot].clone()

    rs.remove_request("r1")
    rs.add_request("r2", 2, [21, 22, 23, 23], 4, max_tokens=16)
    rs.apply_staged_writes()
    fp = _sp(f=0.4, p=0.2)
    assert state.add_request(slot, fp)
    state.apply_staged_writes()
    assert torch.equal(state.prompt_bin_mask[slot], mask_r1)

    logits = torch.linspace(-2.0, 2.0, VOCAB_SIZE, device=DEVICE).repeat(3, 1)
    exp = logits.cpu().clone()
    for row, drafts in enumerate(([], [7], [7, 9])):
        _ref(exp[row], [21, 22], [23, 23] + drafts, fp)
    state.apply(logits, _ctx([slot], [slot] * 3, [0, 1, 2], [23, 7, 9], [6, 0]))
    torch.testing.assert_close(logits.cpu(), exp, atol=1e-5, rtol=1e-5)

    rs.remove_request("r2")
    rs.add_request("r3", 2, [31, 32, 33], 3, max_tokens=16)
    rs.apply_staged_writes()
    rep = _sp(1.5)
    state.add_request(slot, rep)
    state.apply_staged_writes()
    logits3 = torch.ones((1, VOCAB_SIZE), device=DEVICE)
    exp3 = torch.ones((1, VOCAB_SIZE))
    _ref(exp3[0], [31, 32], [33], rep)
    state.apply(logits3, _ctx([slot], [slot], [0], [33], [3]))
    torch.testing.assert_close(logits3.cpu(), exp3, atol=1e-5, rtol=1e-5)


@create_new_process_for_each_test("spawn")
def _run_no_sync_and_no_runtime_jit() -> None:
    from vllm.utils import jit_monitor

    penalties_mod._MAX_SCRATCH_BYTES = VOCAB_SIZE * 4 * 4
    rs, state = _make_state(max_reqs=17)
    sp = _sp(1.2, 0.2, 0.1)
    act, inact = [], []
    for i in range(15):
        rs.add_request(f"r{i}", 4, [1, 2, 3, 4, 5, 6], 6, max_tokens=32)
        idx = rs.req_id_to_index[f"r{i}"]
        state.add_request(idx, sp if i < 11 else _sp())
        (act if i < 11 else inact).append(idx)
    rs.apply_staged_writes()
    state.apply_staged_writes()

    # Warm up all-active non-spec + spec decode (mirroring warmup.py).
    w2 = act[:2]
    state.apply(
        torch.ones((2, VOCAB_SIZE), device=DEVICE), _ctx(w2, w2, [0, 0], [6, 6], [6, 6])
    )
    state.apply(
        torch.ones((4, VOCAB_SIZE), device=DEVICE),
        _ctx(w2, [w2[0], w2[0], w2[1], w2[1]], [0, 1, 0, 1], [6] * 4, [7, 7]),
    )
    torch.accelerator.synchronize()

    # Req 0 has 3 rows, rest 2 -> [3:] starts at pos 0 and breaks 16B alignment.
    mixed = inact[:2] + act + inact[2:]
    n, rows_per = len(mixed), [3] + [2] * (len(mixed) - 1)
    se_l = [idx for idx, k in zip(mixed, rows_per) for _ in range(k)]
    sp_l = [p for k in rows_per for p in range(k)]
    si_l = [(7 + r) % VOCAB_SIZE for r in range(len(se_l))]
    idx_b = _t(mixed, torch.int64)
    inp_b = torch.full((n,), 6, dtype=torch.int32, device=DEVICE)
    pos_b = torch.zeros(n, dtype=torch.int32, device=DEVICE)
    se, sp_t, si_t = _t(se_l, torch.int64), _t(sp_l, torch.int32), _t(si_l, torch.int32)
    assert idx_b[1:].data_ptr() % 16 != 0 and se[3:].data_ptr() % 16 != 0
    assert sp_l[3] == 0

    m_np = np.array(mixed[1:], dtype=np.int32)
    l_m = torch.ones((n - 1, VOCAB_SIZE), device=DEVICE)
    l_s = torch.ones((len(se_l) - 3, VOCAB_SIZE), device=DEVICE)
    c_m = _ctx(idx_b[1:], idx_b[1:], pos_b[1:], inp_b[1:], [6] * (n - 1), m_np)
    c_s = _ctx(idx_b[1:], se[3:], sp_t[3:], si_t[3:], [7] * (n - 1), m_np)
    torch.accelerator.synchronize()

    jit_monitor.activate(mode="error", verbose=True)
    if current_platform.is_cuda():
        gsd._SYNC_CHECK_MODE = "error"
        gsd.enable_gpu_sync_check()
    checked = gsd.with_gpu_sync_check(state.apply)
    checked(l_m, c_m)
    checked(l_s, c_s)
    if current_platform.is_cuda():
        torch.cuda.set_sync_debug_mode("default")
    torch.accelerator.synchronize()

    act_set = set(act)
    for out_t, e_l, p_l, i_l in (
        (l_m, mixed[1:], [0] * (n - 1), [6] * (n - 1)),
        (l_s, se_l[3:], sp_l[3:], si_l[3:]),
    ):
        exp = torch.ones((len(e_l), VOCAB_SIZE))
        for r, (idx, p) in enumerate(zip(e_l, p_l)):
            if idx in act_set:
                _ref(
                    exp[r],
                    [1, 2, 3, 4],
                    [5, 6] + (i_l[r - p + 1 : r + 1] if p else []),
                    sp,
                )
        torch.testing.assert_close(out_t.cpu(), exp, atol=1e-5, rtol=1e-5)


def test_v2_penalties_no_gpu_sync_and_no_runtime_jit(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    """Warmup covers mixed non-spec, multi-chunk spec-decode, and unaligned
    request-aligned slices with zero GPU-CPU syncs and zero runtime JIT."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    _run_no_sync_and_no_runtime_jit()
