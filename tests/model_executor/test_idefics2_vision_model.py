# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
from transformers import Idefics2VisionConfig

from vllm.model_executor.models.idefics2_vision_model import Idefics2VisionEmbeddings

pytestmark = pytest.mark.skip_global_cleanup


@pytest.mark.parametrize(("h", "w"), [(27, 27), (13, 27), (27, 5)])
def test_position_ids_are_exact(default_vllm_config, h: int, w: int):
    """Patch `i` of `n` on an axis gets position `floor(i * side / n)`."""
    side = 27  # SmolVLM2-2.2B: 384 // 14
    config = Idefics2VisionConfig(hidden_size=1, image_size=side, patch_size=1)
    embeddings = Idefics2VisionEmbeddings(config)

    position_ids = embeddings.get_position_ids(torch.ones(1, h, w, dtype=torch.bool))

    rows, cols = torch.arange(h) * side // h, torch.arange(w) * side // w
    assert torch.equal(position_ids[0], (rows[:, None] * side + cols).flatten())
