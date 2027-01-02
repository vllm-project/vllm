# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the OmniEVIE-4B multimodal embedding model."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from vllm import PoolingParams


@pytest.fixture(scope="module")
def omnievie_model(vllm_runner):
    with vllm_runner(
        "tencent/OmniEVIE-4B",
        runner="pooling",
        max_model_len=2048,
        max_num_seqs=4,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 1, "video": 1},
    ) as vllm_model:
        yield vllm_model.llm


def test_omnievie_token_embeddings_use_normalized_prefix(omnievie_model) -> None:
    """Text, image, and video embeddings use the same prefix projection."""
    image = Image.new("RGB", (256, 256), "red")
    frames = np.stack([np.asarray(image)] * 4)
    video_metadata = {
        "fps": 1.0,
        "duration": 4.0,
        "total_num_frames": 4,
        "frames_indices": list(range(4)),
        "video_backend": "opencv",
        "do_sample_frames": False,
    }
    prompts = [
        "A red square." + "<|endoftext|>" * 10,
        {
            "prompt": "<|vision_start|><|image_pad|><|vision_end|>",
            "multi_modal_data": {"image": image},
        },
        {
            "prompt": "<|video_pad|>",
            "multi_modal_data": {"video": (frames, video_metadata)},
        },
    ]
    for prompt in prompts:
        # Encode the requests separately so both run with the same batch shape.
        # Rows of one batch are not guaranteed to round identically, and the
        # scheduler may or may not put both requests in the same step.
        (full,) = omnievie_model.encode([prompt], pooling_task="token_embed")
        (prefix,) = omnievie_model.encode(
            [prompt],
            pooling_task="token_embed",
            pooling_params=PoolingParams(dimensions=64),
        )
        assert full.outputs.data.shape == (len(full.prompt_token_ids), 2048)
        norms = full.outputs.data.float().norm(dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms))
        torch.testing.assert_close(
            prefix.outputs.data.float(),
            F.normalize(full.outputs.data.float()[:, :64], dim=-1),
            atol=1e-3,
            rtol=1e-3,
        )


def test_omnievie_token_embedding_attends_to_suffix(omnievie_model) -> None:
    outputs = omnievie_model.encode(
        ["The capital is Paris.", "The capital is Tokyo."],
        pooling_task="token_embed",
    )
    first, second = outputs
    assert first.prompt_token_ids[0] == second.prompt_token_ids[0]
    assert not torch.allclose(first.outputs.data[0], second.outputs.data[0])


@pytest.mark.core_model
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_omnievie_vision_matches_reference_in_mixed_batches(dist_init, dtype) -> None:
    """Interpolation and rotary precision must survive mixed image/video batches."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.models.omnievie import OmniEVIEVisionEncoder
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    torch.manual_seed(0)
    config = Qwen3_5VisionConfig(
        depth=3,
        hidden_size=128,
        intermediate_size=256,
        num_heads=2,
        out_hidden_size=128,
        patch_size=2,
        temporal_patch_size=2,
        spatial_merge_size=2,
        num_position_embeddings=64,
        attn_implementation="sdpa",
    )
    device = current_platform.device_type
    model_config = ModelConfig(
        model="tencent/OmniEVIE-4B", runner="pooling", dtype=dtype, max_model_len=4096
    )
    assert (
        model_config.get_multimodal_config().mm_encoder_attn_backend
        == AttentionBackendEnum.TORCH_SDPA
    )
    with (
        set_current_vllm_config(VllmConfig(model_config=model_config)),
        set_default_torch_dtype(dtype),
    ):
        reference = Qwen3_5VisionModel(config).eval().to(device)
        encoder = OmniEVIEVisionEncoder(config).eval().to(device)
    encoder.load_weights(reference.state_dict().items())
    grids = torch.tensor([[1, 4, 6], [2, 6, 4], [1, 2, 2]])
    sizes = grids.prod(-1).tolist()
    pixels = torch.randn(sum(sizes), 3 * 2 * 2 * 2, device=device, dtype=dtype)
    chunks = pixels.split(sizes)

    expected_outputs = []
    single_outputs = []
    for chunk, grid in zip(chunks, grids, strict=True):
        expected_outputs.append(reference(chunk, grid[None].to(device)).pooler_output)
        single_outputs.append(encoder(chunk, grid[None]))

    actual = encoder(pixels, grids)
    expected = torch.cat(expected_outputs)
    singles = torch.cat(single_outputs)
    tolerance = 1e-6 if dtype == torch.float32 else 0.0
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(actual, singles, atol=0, rtol=0)

    single_meta = encoder.prepare_encoder_metadata([[1, 4, 6]])
    assert single_meta["cu_seqlens"] is None

    video_meta = encoder.prepare_encoder_metadata([[3, 4, 6]])
    assert video_meta["cu_seqlens"] is not None
    assert video_meta["cu_seqlens"].device.type == "cpu"
    assert video_meta["cu_seqlens"].dtype == torch.int32
    assert video_meta["cu_seqlens"].tolist() == [0, 24, 48, 72]
    for key in ("pos_embeds", "rotary_pos_emb_cos", "rotary_pos_emb_sin"):
        torch.testing.assert_close(
            video_meta[key], single_meta[key].repeat(3, 1), atol=0, rtol=0
        )


@pytest.mark.core_model
@pytest.mark.parametrize(
    ("model_options", "error"),
    [
        ({"mm_encoder_attn_backend": "TRITON_ATTN"}, "mm_encoder_attn_backend"),
        ({"mm_encoder_attn_dtype": "fp8"}, "mm_encoder_attn_dtype"),
    ],
)
def test_omnievie_rejects_unsupported_vision_attention_options(
    model_options, error
) -> None:
    from vllm.config import ModelConfig

    with pytest.raises(ValueError, match=error):
        ModelConfig(model="tencent/OmniEVIE-4B", runner="pooling", **model_options)


@pytest.mark.core_model
def test_omnievie_rejects_vision_cudagraph() -> None:
    from vllm.config import (
        CompilationConfig,
        ModelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.model_executor.models.omnievie import OmniEVIEVisionEncoder

    model_config = ModelConfig(model="tencent/OmniEVIE-4B", runner="pooling")
    config = VllmConfig(
        model_config=model_config,
        compilation_config=CompilationConfig(cudagraph_mm_encoder=True),
    )
    with (
        set_current_vllm_config(config),
        pytest.raises(ValueError, match="cudagraph_mm_encoder"),
    ):
        OmniEVIEVisionEncoder(model_config.hf_config.vision_config)
