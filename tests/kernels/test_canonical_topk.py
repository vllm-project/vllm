# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""canonicalize_topk_ turns any valid top-k (any tie choice, any order) into the
same result: candidates above the k-th score plus the lowest-index ties, ascending."""

import pytest
import torch

from vllm.model_executor.layers.canonical_topk import _ordered_key, canonicalize_topk_

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

DEVICE = torch.device("cuda")


def _reference(logits: torch.Tensor, row_ends: torch.Tensor, k: int) -> torch.Tensor:
    """Canonical top-k on CPU: rank by (key desc, index asc), keep k, sort ascending."""
    out = torch.full((logits.shape[0], k), -1, dtype=torch.int32)
    keys = _ordered_key(logits.cpu())
    for r in range(logits.shape[0]):
        n = int(row_ends[r])
        cols = torch.arange(n)
        order = sorted(cols.tolist(), key=lambda c: (-int(keys[r, c]), c))
        keep = sorted(order[: min(k, n)])
        out[r, : len(keep)] = torch.tensor(keep, dtype=torch.int32)
    return out


def _scrambled_topk(
    logits: torch.Tensor, row_ends: torch.Tensor, k: int, gen: torch.Generator
) -> torch.Tensor:
    """A valid top-k that resolves ties at the k-th score at random, in random
    order, with empty slots scattered (as an atomic radix top-k may produce)."""
    out = torch.full((logits.shape[0], k), -1, dtype=torch.int32)
    keys = _ordered_key(logits.cpu())
    for r in range(logits.shape[0]):
        n = int(row_ends[r])
        if n == 0:
            continue
        rk = keys[r, :n]
        m = min(k, n)
        kth = torch.sort(rk, descending=True).values[m - 1]
        above = torch.nonzero(rk > kth).flatten()
        tied = torch.nonzero(rk == kth).flatten()
        tied = tied[torch.randperm(len(tied), generator=gen)][: m - len(above)]
        chosen = torch.cat([above, tied])
        chosen = chosen[torch.randperm(len(chosen), generator=gen)]
        slots = torch.randperm(k, generator=gen)[: len(chosen)]
        out[r, slots] = chosen.to(torch.int32)
    return out


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("levels", [4, 64, None])
@pytest.mark.parametrize("cols, k", [(3000, 128), (5000, 2048), (700, 1024)])
def test_canonical_topk_matches_reference(dtype, levels, cols, k):
    gen = torch.Generator().manual_seed(cols + k + (levels or 0))
    rows = 6
    logits = torch.randn(rows, cols, generator=gen)
    if levels is not None:
        # Few distinct scores: many ties at the k-th one.
        logits = torch.round(logits * levels / 4) / levels
    logits = logits.to(dtype)
    # Mixed row lengths, including a short row (fewer than k candidates) and an
    # empty one.
    row_ends = torch.tensor(
        [cols, cols - 1, cols // 2, min(k, cols) // 3, 0, cols], dtype=torch.int32
    )
    expected = _reference(logits, row_ends, k)
    for _ in range(3):
        indices = _scrambled_topk(logits, row_ends, k, gen).to(DEVICE)
        canonicalize_topk_(logits.to(DEVICE), indices, row_ends.to(DEVICE))
        torch.testing.assert_close(indices.cpu(), expected, rtol=0, atol=0)


def test_signed_zero_and_nan_rank_by_value():
    # -0.0 ties with +0.0 and NaN ranks above +inf, as in torch.topk.
    logits = torch.tensor(
        [[0.0, -0.0, float("nan"), 1.0, -0.0, 0.0, float("inf")]], dtype=torch.float32
    )
    row_ends = torch.tensor([7], dtype=torch.int32)
    # Top-4 = NaN, +inf, 1.0, then one zero of either sign (the lowest index, 0).
    for picked in ([5, 2, 6, 3], [1, 2, 6, 3], [3, 4, 2, 6]):
        out = torch.tensor([picked], dtype=torch.int32, device=DEVICE)
        canonicalize_topk_(logits.to(DEVICE), out, row_ends.to(DEVICE))
        torch.testing.assert_close(
            out.cpu(), torch.tensor([[0, 2, 3, 6]], dtype=torch.int32), rtol=0, atol=0
        )


def test_torch_topk_with_signed_zeros_keeps_the_maximum():
    # torch.topk treats -0.0 and +0.0 as equal, so its top-k may keep negative
    # zeros over positive ones; the single positive score must survive.
    k = 2048
    logits = torch.cat(
        [torch.zeros(2048), torch.full((2047,), -0.0), torch.tensor([1.0])]
    ).unsqueeze(0)
    row_ends = torch.tensor([logits.shape[1]], dtype=torch.int32)
    picked = logits.topk(k, dim=-1).indices.to(torch.int32).to(DEVICE)
    canonicalize_topk_(logits.to(DEVICE), picked, row_ends.to(DEVICE))
    expected = torch.cat([torch.arange(k - 1), torch.tensor([logits.shape[1] - 1])])
    torch.testing.assert_close(
        picked.cpu(), expected.to(torch.int32).unsqueeze(0), rtol=0, atol=0
    )


def test_garbage_indices_stay_in_row():
    # A top-k kernel fed uninitialized scores (NaN-heavy) has left float bit
    # patterns, out-of-row and duplicate indices in its output: no read may
    # leave the row, and every slot must come out a column in the row or -1.
    gen = torch.Generator().manual_seed(0)
    rows, cols, k = 4, 4095, 512
    logits = torch.randn(rows, cols, generator=gen)
    logits[:2, ::3] = float("nan")
    logits[3, 3], logits[3, 6] = 10.0, 9.0
    row_ends = torch.tensor([cols, cols, cols - 100, 7], dtype=torch.int32)
    junk = torch.randn(rows, k, generator=gen).to(torch.bfloat16).float()
    indices = junk.view(torch.int32).clone()  # bf16-exact floats read as int32
    indices[1] = 0  # all duplicates
    indices[2, :10] = torch.arange(cols - 105, cols - 95, dtype=torch.int32)
    indices[3, :3] = torch.tensor([3, 6, 7], dtype=torch.int32)
    out = indices.to(DEVICE)
    row_ends_d = row_ends.to(DEVICE)
    canonicalize_topk_(logits.to(DEVICE), out, row_ends_d)
    torch.accelerator.synchronize()
    out = out.cpu()
    assert ((out == -1) | ((out >= 0) & (out < row_ends[:, None]))).all()
    for r in range(rows):
        kept = out[r][out[r] >= 0]
        assert len(kept.unique()) == len(kept)
        assert (kept[1:] > kept[:-1]).all()
    # Row 3 keeps its only in-row indices, 3 and 6 (7 is past row_end).
    assert out[3, :2].tolist() == [3, 6] and (out[3, 2:] == -1).all()


@pytest.mark.parametrize("backend", ["persistent", "cooperative", "per_row", "torch"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sparse_indexer_topk_is_canonical(
    monkeypatch: pytest.MonkeyPatch, workspace_init, backend, dtype
):
    """With VLLM_DETERMINISTIC_SPARSE_TOPK every decode top-k backend returns the
    canonical result, whatever its own tie choice and order."""
    import vllm.envs as envs
    from vllm.model_executor.layers.indexer_topk import get_indexer_topk

    monkeypatch.setattr(envs, "VLLM_DETERMINISTIC_SPARSE_TOPK", True, raising=False)
    get_indexer_topk.cache_clear()
    gen = torch.Generator().manual_seed(7)
    rows, cols, k = 4, 8192, 2048
    # Few distinct scores, so many candidates tie with the k-th one.
    logits = (torch.round(torch.randn(rows, cols, generator=gen) * 4) / 4).to(dtype)
    seq_lens = torch.tensor([8192, 5000, 3001, 2100], dtype=torch.int32)
    expected = _reference(logits, seq_lens, k)
    indices = torch.full((rows, k), -1, dtype=torch.int32, device=DEVICE)
    selector = get_indexer_topk(backend)
    logits_dev = logits.to(DEVICE)
    try:
        # Only the availability check may skip; kernel errors must fail.
        try:
            selector.resolve_backend(logits_dev, k, rows)
        except RuntimeError as e:  # backend not available on this device
            pytest.skip(str(e))
        # As the indexer does: FP32 logits unless this backend takes BF16 here.
        if not selector.takes_bf16_logits(logits_dev, k, rows):
            logits_dev = logits_dev.float()
        selector(logits_dev, seq_lens.to(DEVICE), 1, indices, k, cols)
    finally:
        get_indexer_topk.cache_clear()
    torch.testing.assert_close(indices.cpu(), expected, rtol=0, atol=0)


def test_determinism_disables_fused_mqa_topk(monkeypatch: pytest.MonkeyPatch):
    """The fused prefill kernel keeps no scores to canonicalize: the shared
    eligibility rule (planner and every indexer) turns it off under the flag."""
    import vllm.envs as envs
    from vllm.model_executor.kernels.attention.dsa import fused_mqa_topk as fused

    monkeypatch.setattr(envs, "VLLM_USE_FUSED_MQA_TOPK", True, raising=False)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False, raising=False)
    monkeypatch.setattr(envs, "VLLM_DETERMINISTIC_SPARSE_TOPK", False, raising=False)
    monkeypatch.setattr(fused, "fused_mqa_topk_available", lambda: True)
    eligible = dict(
        query_shape=(fused.FUSED_MQA_TOPK_HEADS, fused.FUSED_MQA_TOPK_HEAD_DIM),
        topk=max(fused.FUSED_MQA_TOPK_TOPKS),
        fp4_cache=False,
        full_context=True,
    )
    assert fused.use_fused_mqa_topk(**eligible)
    monkeypatch.setattr(envs, "VLLM_DETERMINISTIC_SPARSE_TOPK", True, raising=False)
    assert not fused.use_fused_mqa_topk(**eligible)


def test_require_turns_the_canonical_topk_on(monkeypatch: pytest.MonkeyPatch):
    """A feature that needs ranks to agree (a TP replication switch) turns the
    canonical top-k on without the env var, and every reader sees it."""
    import vllm.envs as envs
    from vllm.model_executor.kernels.attention.dsa import fused_mqa_topk as fused
    from vllm.model_executor.layers import canonical_topk

    monkeypatch.setattr(envs, "VLLM_DETERMINISTIC_SPARSE_TOPK", False, raising=False)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False, raising=False)
    monkeypatch.setattr(envs, "VLLM_USE_FUSED_MQA_TOPK", True, raising=False)
    monkeypatch.setattr(fused, "fused_mqa_topk_available", lambda: True)
    monkeypatch.setattr(canonical_topk, "_required_by", set())
    eligible = dict(
        query_shape=(fused.FUSED_MQA_TOPK_HEADS, fused.FUSED_MQA_TOPK_HEAD_DIM),
        topk=max(fused.FUSED_MQA_TOPK_TOPKS),
        fp4_cache=False,
        full_context=True,
    )
    assert not canonical_topk.deterministic_sparse_topk()
    assert fused.use_fused_mqa_topk(**eligible)
    canonical_topk.require_deterministic_sparse_topk("a replication switch")
    assert canonical_topk.deterministic_sparse_topk()
    assert not fused.use_fused_mqa_topk(**eligible)


def test_offsets_past_int32():
    """Rows past element 2**31 of the logits (#67044 review: illegal memory
    access with 32-bit row offsets), at the shape that hit it."""
    rows, cols, k = 16400, 131072, 8
    if torch.accelerator.get_memory_info()[0] < rows * cols * 2 + (1 << 30):
        pytest.skip("not enough free GPU memory")
    logits = torch.zeros(rows, cols, dtype=torch.bfloat16, device=DEVICE)
    picked = torch.tensor([5, 7, 100, 4096, 70000, cols - 1, 11, 13], device=DEVICE)
    logits[:, picked] = 1.0
    row_ends = torch.full((rows,), cols, dtype=torch.int32, device=DEVICE)
    indices = picked.flip(0).to(torch.int32).expand(rows, k).contiguous()
    canonicalize_topk_(logits, indices, row_ends)
    expect = picked.sort().values.to(torch.int32).expand(rows, k)
    assert torch.equal(indices, expect)
