# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.models.muse_glimmer import MuseGlimmerVisionEncoder


@pytest.mark.parametrize(
    ("grid_height", "grid_width"), [(32, 32), (8, 8), (16, 40), (40, 16), (6, 64)]
)
def test_pos_emb_matches_trainer_reference(grid_height: int, grid_width: int) -> None:
    """The trainer samples its position grid with height and width swapped,
    which only shows on images that aren't square."""
    table = torch.randn(32, 32, 8)
    encoder = SimpleNamespace(
        pos_emb_height=32,
        pos_emb_width=32,
        positional_embedding_vlm=table.reshape(-1, 8),
    )
    actual = MuseGlimmerVisionEncoder._get_pos_emb(
        encoder, grid_height, grid_width, torch.device("cpu")
    )

    pos_h = (torch.arange(grid_height) + 0.5) / grid_height * 2 - 1
    pos_w = (torch.arange(grid_width) + 0.5) / grid_width * 2 - 1
    grid = torch.stack(torch.meshgrid(pos_h, pos_w, indexing="xy"), dim=-1)[None]
    expected = F.grid_sample(
        table.permute(2, 0, 1)[None], grid, mode="bilinear", align_corners=False
    )[0].reshape(8, -1)
    torch.testing.assert_close(actual, expected.T, atol=1e-4, rtol=1e-4)
