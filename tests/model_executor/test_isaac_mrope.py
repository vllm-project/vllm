# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
from PIL import Image

from tests.config_utils import create_test_vllm_config
from vllm.config import ModelConfig, set_current_vllm_config
from vllm.model_executor.models.isaac import IsaacForConditionalGeneration
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec


def test_each_image_advances_text_by_one_position(dist_init):
    """Match the checkpoint, whose image spans one time step of any height and width.

    Image rows and columns start at 0, so they can exceed the time position. Text
    between two images must not continue from them.
    """
    text = {
        "num_hidden_layers": 1,
        "hidden_size": 64,
        "intermediate_size": 64,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 32,
    }
    vision = {
        "num_hidden_layers": 1,
        "hidden_size": 32,
        "intermediate_size": 32,
        "num_attention_heads": 2,
    }
    model_config = ModelConfig(
        "PerceptronAI/Isaac-0.2-2B-Preview",
        hf_overrides={**text, "text_config": text, "vision_config": vision},
    )
    vllm_config = create_test_vllm_config(model_config=model_config)
    with set_current_vllm_config(vllm_config):
        model = IsaacForConditionalGeneration(vllm_config=vllm_config)

    processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    image = Image.new("RGB", (256, 256))
    inputs = processor(
        processor.info.get_tokenizer().encode("a<image>b<image>c"),
        mm_items=processor.info.parse_mm_data({"image": [image, image]}),
    )
    features = [
        MultiModalFeatureSpec(
            data=data, modality="image", identifier=str(i), mm_position=position
        )
        for i, (data, position) in enumerate(
            zip(inputs["mm_kwargs"]["image"], inputs["mm_placeholders"]["image"])
        )
    ]
    positions, delta = model.get_mrope_input_positions(
        inputs["prompt_token_ids"], features
    )

    # One token of text around each image of 8 x 8 tokens.
    time = torch.tensor([0] + [1] * 64 + [2] + [3] * 64 + [4])
    expected = time.repeat(3, 1)
    grid = torch.cartesian_prod(torch.arange(8), torch.arange(8)).T
    expected[1:, 1:65] = expected[1:, 66:130] = grid
    torch.testing.assert_close(positions, expected, rtol=0, atol=0)
    # Decoding continues after the largest coordinate, here row and column 7.
    assert delta == 8 - 131
