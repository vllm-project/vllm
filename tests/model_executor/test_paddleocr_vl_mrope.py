# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass, field

import pytest
import torch
from transformers import PaddleOCRVLConfig, SiglipVisionConfig

from tests.config_utils import create_test_vllm_config
from vllm.model_executor.model_loader.reload.meta import CopyCounter
from vllm.model_executor.model_loader.utils import initialize_model
from vllm.model_executor.models.paddleocr_vl import (
    PaddleOCRModelState,
    PaddleOCRVLForConditionalGeneration,
    SiglipVisionTransformer,
)
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

pytestmark = pytest.mark.skip_global_cleanup


@pytest.fixture(autouse=True, scope="module")
def _force_cpu_default_device():
    original = torch.get_default_device()
    torch.set_default_device("cpu")
    yield
    torch.set_default_device(original)


@dataclass(slots=True)
class DummyVisionConfig:
    spatial_merge_size: int = 2
    patch_size: int = 14


@dataclass(slots=True)
class DummyConfig:
    image_token_id: int = 151655
    video_token_id: int = 151654
    vision_start_token_id: int = 151652
    vision_end_token_id: int = 151653
    vision_config: DummyVisionConfig = field(default_factory=DummyVisionConfig)


def make_model(config: DummyConfig) -> PaddleOCRVLForConditionalGeneration:
    model = object.__new__(
        PaddleOCRVLForConditionalGeneration  # type: ignore[type-abstract]  # protocol attrs unset
    )
    model.config = config
    return model


def make_mm_feature(
    *,
    offset: int,
    length: int,
    image_grid_thw: tuple[int, int, int],
) -> MultiModalFeatureSpec:
    return MultiModalFeatureSpec(
        data=MultiModalKwargsItem(
            {
                "image_grid_thw": MultiModalFieldElem(
                    data=torch.tensor(image_grid_thw),
                    field=None,
                ),
            }
        ),
        modality="image",
        identifier="DUMMY",
        mm_position=PlaceholderRange(offset=offset, length=length),
    )


def test_get_mrope_input_positions_text_only():
    model = make_model(DummyConfig())
    input_tokens = [11, 12, 13, 14, 15]
    positions, delta = model.get_mrope_input_positions(
        input_tokens=input_tokens,
        mm_features=[],
    )
    expected = torch.tensor(
        [
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3, 4],
        ]
    )
    assert torch.equal(positions, expected)
    assert delta == 0


def test_get_mrope_input_positions_single_image():
    model = make_model(DummyConfig())
    spatial_merge_size = model.config.vision_config.spatial_merge_size

    t, h, w = 1, 2, 2
    num_image_tokens = t * h * w

    input_tokens = (
        [10]
        + [model.config.vision_start_token_id]
        + [model.config.image_token_id] * num_image_tokens
        + [model.config.vision_end_token_id]
        + [30, 31]
    )

    mm_features = [
        make_mm_feature(
            offset=2,  # 1 (text) + 1 (vision_start)
            length=num_image_tokens,
            image_grid_thw=(t, h * spatial_merge_size, w * spatial_merge_size),
        )
    ]

    positions, delta = model.get_mrope_input_positions(
        input_tokens=input_tokens,
        mm_features=mm_features,
    )

    expected = torch.tensor(
        [
            [0, 1, 2, 2, 2, 2, 4, 5, 6],
            [0, 1, 2, 2, 3, 3, 4, 5, 6],
            [0, 1, 2, 3, 2, 3, 4, 5, 6],
        ]
    )

    assert torch.equal(positions, expected)
    expected_delta = (positions.max().item() + 1) - len(input_tokens)
    assert delta == expected_delta


def test_get_mrope_input_positions_multiple_images():
    model = make_model(DummyConfig())
    spatial_merge_size = model.config.vision_config.spatial_merge_size

    t1, h1, w1 = 1, 2, 2
    num1 = t1 * h1 * w1

    t2, h2, w2 = 1, 1, 3
    num2 = t2 * h2 * w2

    input_tokens = (
        [10]
        + [model.config.vision_start_token_id]
        + [model.config.image_token_id] * num1
        + [model.config.vision_end_token_id]
        + [20, 21]
        + [model.config.vision_start_token_id]
        + [model.config.image_token_id] * num2
        + [model.config.vision_end_token_id]
        + [30]
    )

    mm_features = [
        make_mm_feature(
            offset=2,
            length=num1,
            image_grid_thw=(t1, h1 * spatial_merge_size, w1 * spatial_merge_size),
        ),
        make_mm_feature(
            offset=2 + num1 + 1 + 2 + 1,
            length=num2,
            image_grid_thw=(t2, h2 * spatial_merge_size, w2 * spatial_merge_size),
        ),
    ]

    positions, delta = model.get_mrope_input_positions(
        input_tokens=input_tokens,
        mm_features=mm_features,
    )

    assert positions.shape == (3, 15)
    assert not torch.equal(positions[:, 2:6], torch.arange(4).expand(3, 4) + 2)
    assert not torch.equal(positions[:, 10:13], torch.arange(3).expand(3, 3) + 10)


def test_get_mrope_input_positions_image_at_start():
    model = make_model(DummyConfig())
    spatial_merge_size = model.config.vision_config.spatial_merge_size

    t, h, w = 1, 2, 2
    num_tokens = t * h * w

    input_tokens = (
        [model.config.vision_start_token_id]
        + [model.config.image_token_id] * num_tokens
        + [model.config.vision_end_token_id]
        + [10, 11]
    )

    mm_features = [
        make_mm_feature(
            offset=1,  # start token at index 0
            length=num_tokens,
            image_grid_thw=(t, h * spatial_merge_size, w * spatial_merge_size),
        )
    ]

    positions, delta = model.get_mrope_input_positions(
        input_tokens=input_tokens,
        mm_features=mm_features,
    )

    expected = torch.tensor(
        [
            [0, 1, 1, 1, 1, 3, 4, 5],
            [0, 1, 1, 2, 2, 3, 4, 5],
            [0, 1, 2, 1, 2, 3, 4, 5],
        ]
    )

    assert torch.equal(positions, expected)


@torch.no_grad()
def test_paddleocr_vision_rope(default_vllm_config, dist_init):
    """Compare packed images with the out-of-place RoPE path before attention."""
    torch.manual_seed(831)
    config = SiglipVisionConfig(hidden_size=864, num_hidden_layers=1)
    with torch.device(current_platform.device_type):
        vision = SiglipVisionTransformer(config)
        encoder = vision.encoder
        hidden = torch.randn(1, 16, config.hidden_size)
    for param in encoder.parameters():
        param.uniform_(-0.03, 0.03)
    for module in encoder.modules():
        if getattr(module, "quant_method", None) is not None:
            module.quant_method.process_weights_after_loading(module)

    inputs = []
    attn = encoder.layers[0].self_attn.attn
    attn.register_forward_pre_hook(lambda m, a, kw: inputs.append(kw), with_kwargs=True)
    metadata = vision.prepare_encoder_metadata([(1, 2, 4), (1, 4, 2)])

    def run_encoder():
        encoder(
            hidden,
            cu_seqlens=metadata["cu_seqlens"],
            rotary_pos_emb=metadata["rotary_pos_emb"],
            max_seqlen=metadata["max_seqlen"],
        )

    with torch.enable_grad():
        run_encoder()
    run_encoder()
    ref, actual = inputs
    assert torch.equal(actual["value"], ref["value"])
    for key in ("query", "key"):
        torch.testing.assert_close(actual[key], ref[key], atol=2e-7, rtol=2e-7)
        if current_platform.is_cuda():
            assert actual[key].stride(1) == 3 * config.hidden_size


@pytest.mark.parametrize("case", ["decode", "hook", "prefill", "multi_token"])
@torch.inference_mode()
def test_paddleocr_decode_embeddings(dist_init, case):
    config = create_test_vllm_config(
        PaddleOCRVLConfig(
            architectures=["PaddleOCRVLForConditionalGeneration"],
            text_config=dict(vocab_size=64, hidden_size=64, num_hidden_layers=0),
            vision_config=dict(hidden_size=64, num_hidden_layers=0),
        ),
        model_config_kwargs={"dtype": "bfloat16", "enforce_eager": True},
    )
    device = torch.device("cpu")
    model = initialize_model(config).bfloat16()
    state = PaddleOCRModelState(config, model, EncoderCache(), device)
    layer = model.get_language_model().model.get_input_embeddings()
    layer.weight[:64].copy_(torch.arange(64).view(-1, 1))
    out = state.encoder_runner.inputs_embeds.fill_(-1)
    n = 2 if case == "multi_token" else 1
    buffers = InputBuffers(1, 4, device)
    batch = InputBatch.make_dummy(
        1, 4, buffers, uniform_token_count=n, is_prefill=case == "prefill"
    )
    batch.is_padding[:n] = False
    batch.input_ids[:n] = torch.tensor([63, 0])[:n]
    batch.input_ids[n:] = -1
    if case == "hook":
        layer.register_forward_hook(lambda m, args, x: x + 1)
    if case == "prefill":
        image = make_mm_feature(offset=0, length=1, image_grid_thw=(1, 2, 2))
        state.encoder_cache.add_request(batch.req_ids[0], [image])
        expected = torch.full_like(out[:1], 9)
        state.encoder_cache.encoder_outputs[image.identifier] = expected
    else:
        expected = model.embed_input_ids(batch.input_ids[:n])

    with CopyCounter() as counter:
        result = state.prepare_inputs_embeds({}, batch, None)
    assert (counter.copied_numel == 0) == (case == "decode")
    assert result.data_ptr() == out.data_ptr() and result.shape == out[:4].shape
    assert torch.equal(result[:n], expected)
    assert torch.all(out[n:] == -1)
