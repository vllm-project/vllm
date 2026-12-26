# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.multimodal.video_prune.vidcom2 import (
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


def test_mask_reads_frame_budgets_once(monkeypatch: pytest.MonkeyPatch) -> None:
    original_tolist = torch.Tensor.tolist
    transfers: list[tuple[int, ...]] = []

    def reject_item(tensor: torch.Tensor) -> None:
        raise AssertionError(f"unexpected scalar read from shape {tuple(tensor.shape)}")

    def record_tolist(tensor: torch.Tensor) -> list[int]:
        transfers.append(tuple(tensor.shape))
        return original_tolist(tensor)

    monkeypatch.setattr(torch.Tensor, "item", reject_item)
    monkeypatch.setattr(torch.Tensor, "tolist", record_tolist)
    embeds = _fake_video_embeds(num_frames=4, rows=6, cols=8)

    mask = compute_retention_mask(embeds, (4, 12, 16), spatial_merge_size=2, q=0.95)

    assert transfers == [(4,)]
    assert mask.shape == (4 * 6 * 8,)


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


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_per_frame_min_one_when_budget_allows(dtype: torch.dtype) -> None:
    """The distinctive last frame gets two slots before the budget is trimmed."""
    frames = torch.ones(4, 4, 64, dtype=dtype)
    frames[-1].neg_()
    mask = compute_retention_mask(
        frames.flatten(0, 1), (4, 2, 2), spatial_merge_size=1, q=0.75
    )
    assert mask.sum().item() == 4
    assert mask.view(4, 4).sum(dim=1).tolist() == [1, 1, 1, 1]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "grid,q,counts,indices",
    [
        pytest.param((4, 2, 2), 0.75, [1, 1, 1, 1], [3, 7, 9, 13], id="trim"),
        pytest.param(
            (4, 2, 2), 0.63, [1, 1, 1, 2], [3, 7, 9, 13, 15], id="trim-with-spare"
        ),
        pytest.param((1, 1, 3), 0.5, [1], [0], id="single-frame"),
        pytest.param(
            (4, 2, 2), 0.625, [1, 1, 1, 3], [3, 7, 9, 13, 14, 15], id="exact-budget"
        ),
    ],
)
def test_mask_preserves_selection_order(
    dtype: torch.dtype,
    grid: tuple[int, int, int],
    q: float,
    counts: list[int],
    indices: list[int],
) -> None:
    # These directions give distinct similarities even in BF16.
    angles = torch.tensor(
        [38, 21, 3, 73, -25, -49, 40, -70, 50, -43, 46, 54, 179, 242, 132, 108],
        dtype=torch.float32,
    ).deg2rad()
    directions = torch.stack((angles.cos(), angles.sin()), dim=1)
    # The two high-variance channels are excluded by the scorer.
    embeds = torch.cat((directions, 32 * directions), dim=1).to(dtype)
    frames, rows, cols = grid
    embeds = embeds[-frames * rows * cols :]

    mask = compute_retention_mask(embeds, grid, spatial_merge_size=1, q=q)

    assert mask.view(frames, rows * cols).sum(dim=1).tolist() == counts
    assert mask.nonzero().flatten().tolist() == indices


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
