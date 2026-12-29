# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm.multimodal.video_prune.vidcom2 import (
    _ALPHAS,
    _LOW_VAR_CHANNEL_RATIO,
    _SOFTMAX_TEMPERATURE,
    _reconcile_budget,
    compute_retained_tokens_count,
    compute_retention_mask,
)


def _fake_video_embeds(
    num_frames: int,
    rows: int,
    cols: int,
    hidden: int = 64,
    seed: int = 0,
) -> torch.Tensor:
    """Deterministic fake ViT output with a distinct mean per frame."""
    g = torch.Generator().manual_seed(seed)
    frames = []
    for f in range(num_frames):
        base = torch.randn(hidden, generator=g) * (0.1 + 0.05 * f)
        frames.append(
            base[None, :].expand(rows * cols, hidden)
            + 0.01 * torch.randn(rows * cols, hidden, generator=g)
        )
    return torch.cat(frames, dim=0)


def _reference_retention_mask(
    video_embeds: torch.Tensor,
    video_size_thw: tuple[int, int, int],
    spatial_merge_size: int,
    q: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference implementation matching the original host-loop + nonzero logic.

    Returns (mask, ks, similarity) so tests can assert exact drift direction
    (under-budget, exact-budget, over-budget) and exact score boundaries.
    """
    T, H, W = map(int, video_size_thw)
    tpf = (H // spatial_merge_size) * (W // spatial_merge_size)
    device = video_embeds.device
    target = compute_retained_tokens_count(tokens_per_frame=tpf, num_frames=T, q=q)

    variances = video_embeds.var(dim=0, unbiased=False)
    k_ch = max(1, int(video_embeds.size(-1) * _LOW_VAR_CHANNEL_RATIO))
    _, low_var_idx = torch.topk(variances, k=k_ch, largest=False)
    sel = video_embeds.index_select(-1, low_var_idx)

    frames = F.normalize(sel.view(T, tpf, k_ch), dim=-1)
    vc = frames.mean(dim=(0, 1), keepdim=True)
    fc = frames.mean(dim=1, keepdim=True)

    def _gauss(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        d2 = ((x - c) ** 2).sum(dim=-1)
        return sum(torch.exp(-d2 / (2.0 * a)) for a in _ALPHAS)

    v_score = _gauss(frames, vc)
    f_score = _gauss(frames, fc)
    sim = v_score + f_score

    frame_scores = -v_score.mean(dim=-1)
    probs = F.softmax((frame_scores - frame_scores.max()) / _SOFTMAX_TEMPERATURE, dim=0)
    scales = ((1.0 - q) * (1.0 + probs - probs.mean())).clamp(max=1.0)
    ks = (scales * tpf).round().long().clamp(min=1, max=tpf)

    budgets = ks.tolist()
    mask_2d = torch.zeros(T, tpf, dtype=torch.bool, device=device)
    for i, k_i in enumerate(budgets):
        _, idx = torch.topk(sim[i], k=k_i, largest=False, sorted=False)
        mask_2d[i].scatter_(0, idx, True)

    flat_mask = mask_2d.view(-1)
    flat_sim = sim.view(-1)
    current = sum(budgets)
    if current > target:
        drop_n = current - target
        retained_idx = flat_mask.nonzero(as_tuple=False).squeeze(-1)
        _, worst = torch.topk(
            flat_sim[retained_idx], k=drop_n, largest=True, sorted=False
        )
        flat_mask[retained_idx[worst]] = False
    elif current < target:
        add_n = target - current
        avail_idx = (~flat_mask).nonzero(as_tuple=False).squeeze(-1)
        if avail_idx.numel() > 0:
            add_n = min(add_n, avail_idx.numel())
            _, best = torch.topk(
                flat_sim[avail_idx], k=add_n, largest=False, sorted=False
            )
            flat_mask[avail_idx[best]] = True

    return flat_mask, ks, sim


@pytest.mark.parametrize("q", [0.25, 0.5, 0.75, 0.9])
@pytest.mark.parametrize("num_frames", [1, 4, 16])
def test_mask_shape_and_dtype(q: float, num_frames: int) -> None:
    merge = 2
    rows, cols = 6, 8
    embeds = _fake_video_embeds(num_frames, rows, cols)
    mask = compute_retention_mask(
        embeds,
        (num_frames, rows * merge, cols * merge),
        spatial_merge_size=merge,
        q=q,
    )
    assert mask.dtype == torch.bool
    assert mask.shape == (num_frames * rows * cols,)


def test_retained_count_floors_at_one_token_per_frame() -> None:
    """The global minimum is one token per frame (not a full first frame)."""
    assert (
        compute_retained_tokens_count(tokens_per_frame=48, num_frames=4, q=0.999) == 4
    )
    assert (
        compute_retained_tokens_count(tokens_per_frame=48, num_frames=4, q=0.0)
        == 48 * 4
    )


def test_mask_avoids_explicit_host_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retention mask computation must avoid sync-prone tensor methods."""

    def reject(name: str):
        def _fail(tensor: torch.Tensor, *args, **kwargs) -> None:
            raise AssertionError(
                f"unexpected {name}() call from shape {tuple(tensor.shape)}"
            )

        return _fail

    monkeypatch.setattr(torch.Tensor, "item", reject("item"))
    monkeypatch.setattr(torch.Tensor, "tolist", reject("tolist"))
    monkeypatch.setattr(torch.Tensor, "nonzero", reject("nonzero"))
    embeds = _fake_video_embeds(num_frames=8, rows=6, cols=8)

    mask = compute_retention_mask(embeds, (8, 12, 16), spatial_merge_size=2, q=0.5)

    assert mask.dtype == torch.bool
    assert mask.shape == (8 * 6 * 8,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_mask_zero_cuda_syncs() -> None:
    """CUDA sync debug mode reports no syncs during compute_retention_mask."""
    embeds = _fake_video_embeds(num_frames=16, rows=8, cols=8).to(
        device="cuda", dtype=torch.float32
    )
    previous_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        mask = compute_retention_mask(embeds, (16, 16, 16), spatial_merge_size=2, q=0.5)
    finally:
        torch.cuda.set_sync_debug_mode(previous_mode)
    assert mask.device.type == "cuda"
    assert mask.shape == (16 * 64,)


@pytest.mark.parametrize("q", [0.0, 0.25, 0.5, 0.75, 0.9, 0.999])
@pytest.mark.parametrize("num_frames", [1, 4, 8, 16])
def test_mask_matches_reference_across_budgets(q: float, num_frames: int) -> None:
    """Vectorized selection matches the reference across exact/over/under drift."""
    merge = 2
    rows, cols = 6, 8
    embeds = _fake_video_embeds(num_frames, rows, cols, hidden=64, seed=num_frames + 7)
    ref_mask, _, _ = _reference_retention_mask(
        embeds, (num_frames, rows * merge, cols * merge), merge, q
    )
    actual_mask = compute_retention_mask(
        embeds, (num_frames, rows * merge, cols * merge), merge, q
    )
    assert torch.equal(actual_mask, ref_mask)


def test_mask_reconciles_over_and_under_budget_drift() -> None:
    """Explicitly exercise both over-budget (sum(ks) > target) and
    under-budget (sum(ks) < target) reconciliation directions."""
    merge = 2
    rows, cols = 5, 5  # tpf=25
    seen_over = False
    seen_under = False
    seen_exact = False

    for seed in range(20):
        for q in (0.13, 0.37, 0.63, 0.87, 0.95):
            embeds = _fake_video_embeds(7, rows, cols, hidden=64, seed=seed)
            ref_mask, ks, _ = _reference_retention_mask(
                embeds, (7, rows * merge, cols * merge), merge, q
            )
            actual_mask = compute_retention_mask(
                embeds, (7, rows * merge, cols * merge), merge, q
            )
            assert torch.equal(actual_mask, ref_mask)

            target = compute_retained_tokens_count(rows * cols, 7, q)
            cur = int(ks.sum().item())
            if cur > target:
                seen_over = True
            elif cur < target:
                seen_under = True
            else:
                seen_exact = True
            if seen_over and seen_under and seen_exact:
                break
        if seen_over and seen_under and seen_exact:
            break

    assert seen_over, "failed to exercise over-budget drift case"
    assert seen_under, "failed to exercise under-budget drift case"
    assert seen_exact, "failed to exercise exact-budget case"


@pytest.mark.parametrize("reverse", [False, True])
def test_reconciliation_preserves_distinct_scores_under_budget(reverse: bool) -> None:
    """Production `_reconcile_budget` must preserve exact ordering of adjacent
    reachable fp32 scores under budget in both candidate orders (no offset ties)."""
    lower = 2.0
    higher = 2.0 + 2.0**-22
    assert lower < higher
    candidates = [higher, lower] if reverse else [lower, higher]

    flat_sim = torch.tensor([1.5, *candidates, 4.0], dtype=torch.float32)
    flat_mask = torch.tensor([True, False, False, False], dtype=torch.bool)
    ks = torch.tensor([1], dtype=torch.long)

    actual = _reconcile_budget(flat_sim, flat_mask, ks, target_retained=2)
    expected = torch.tensor([True, not reverse, reverse, False], dtype=torch.bool)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("q", [0.0, 0.5, 0.99])
def test_full_retention_fast_path_single_token_per_frame(q: float) -> None:
    """When tokens_per_frame == 1, min-1-per-frame retains all tokens."""
    embeds = _fake_video_embeds(num_frames=4, rows=1, cols=1, hidden=32)
    mask = compute_retention_mask(embeds, (4, 2, 2), spatial_merge_size=2, q=q)
    assert mask.dtype == torch.bool
    assert mask.shape == (4,)
    assert mask.all()


@pytest.mark.parametrize("q", [0.25, 0.5, 0.75, 0.9])
@pytest.mark.parametrize("num_frames", [1, 4, 16])
def test_total_retained_matches_target(q: float, num_frames: int) -> None:
    """Mask total must equal the placeholder-sizing helper."""
    merge = 2
    rows, cols = 6, 8
    tpf = rows * cols
    embeds = _fake_video_embeds(num_frames, rows, cols)
    mask = compute_retention_mask(
        embeds,
        (num_frames, rows * merge, cols * merge),
        spatial_merge_size=merge,
        q=q,
    )
    expected = compute_retained_tokens_count(
        tokens_per_frame=tpf, num_frames=num_frames, q=q
    )
    assert int(mask.sum().item()) == expected


def test_per_frame_min_one_when_budget_allows() -> None:
    """No frame is fully dropped when the budget allows."""
    merge = 2
    rows, cols = 6, 8
    num_frames = 8
    embeds = _fake_video_embeds(num_frames, rows, cols)
    mask = compute_retention_mask(
        embeds,
        (num_frames, rows * merge, cols * merge),
        spatial_merge_size=merge,
        q=0.25,
    )
    per_frame = mask.view(num_frames, rows * cols).sum(dim=1)
    assert (per_frame >= 1).all(), f"zero-token frame detected: {per_frame.tolist()}"


def test_dynamic_per_frame_budget() -> None:
    """A distinctive frame gets more retained tokens than bland ones."""
    merge = 2
    rows, cols = 6, 8
    tpf = rows * cols
    hidden = 64
    torch.manual_seed(0)
    bland = 0.01 * torch.randn(tpf, hidden)
    frames = [torch.randn(tpf, hidden) * 1.0]
    for _ in range(7):
        frames.append(bland + 0.001 * torch.randn(tpf, hidden))
    embeds = torch.cat(frames, dim=0)
    mask = compute_retention_mask(
        embeds,
        (8, rows * merge, cols * merge),
        spatial_merge_size=merge,
        q=0.5,
    )
    per_frame = mask.view(8, tpf).sum(dim=1)
    assert per_frame[0].item() > per_frame[1:].float().mean().item()


def test_empty_input_safe() -> None:
    embeds = torch.zeros(0, 32)
    mask = compute_retention_mask(embeds, (0, 0, 0), spatial_merge_size=2, q=0.25)
    assert mask.numel() == 0


@pytest.mark.parametrize("q", [0.0, 0.25, 0.5, 0.75])
def test_first_frame_not_privileged(q: float) -> None:
    """A bland first frame is not force-retained (unlike EVS)."""
    merge = 2
    rows, cols = 6, 8
    tpf = rows * cols
    torch.manual_seed(1)
    bland = 0.01 * torch.randn(tpf, 64)
    frames = [bland]
    for f in range(7):
        frames.append(torch.randn(tpf, 64) * (1.0 + 0.1 * f))
    embeds = torch.cat(frames, dim=0)
    mask = compute_retention_mask(
        embeds,
        (8, rows * merge, cols * merge),
        spatial_merge_size=merge,
        q=q,
    )
    per_frame = mask.view(8, tpf).sum(dim=1)
    assert per_frame[0].item() <= tpf
    if q > 0.0:
        assert per_frame[0].item() < int(mask.sum().item())
