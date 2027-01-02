# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import (
    CLIPImageProcessor,
    CLIPVisionConfig,
    LlamaConfig,
    LlavaConfig,
    PixtralVisionConfig,
    SiglipVisionConfig,
)

from vllm.config import (
    CompilationConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.models.llava import LlavaForConditionalGeneration
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

pytestmark = [pytest.mark.core_model, pytest.mark.usefixtures("dist_init")]


def _model(
    path,
    vision_type,
    strategy,
    *,
    device_normalize=False,
    budgets=None,
    device="cpu",
    max_num_batched_tokens=16,
):
    dtype = torch.float32 if device == "cpu" else torch.float16
    LlavaConfig(
        architectures=["LlavaForConditionalGeneration"],
        vision_config=vision_type(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            image_size=32,
            patch_size=8,
            hidden_act="silu",
        ),
        text_config=LlamaConfig(
            architectures=["LlamaForCausalLM"],
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=2,
            vocab_size=256,
        ),
        vision_feature_layer=-1,
        vision_feature_select_strategy=strategy,
        projector_hidden_act="relu",
        image_token_index=255,
    ).save_pretrained(path)
    CLIPImageProcessor().save_pretrained(path)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(path), dtype=dtype, mm_device_do_normalize=device_normalize
        ),
        scheduler_config=SchedulerConfig.default_factory(
            max_num_batched_tokens=max_num_batched_tokens, max_num_seqs=1
        ),
        compilation_config=CompilationConfig(
            encoder_cudagraph_token_budgets=budgets or [],
            encoder_cudagraph_max_vision_items_per_batch=2 if budgets else 0,
        ),
    )
    with (
        set_current_vllm_config(config),
        set_default_torch_dtype(dtype),
        torch.device(device),
    ):
        model = LlavaForConditionalGeneration(vllm_config=config)
    return model, config


def test_pixtral_stays_eager(tmp_path):
    model, config = _model(tmp_path, PixtralVisionConfig, "full")
    manager = EncoderCudaGraphManager(config, torch.device("cpu"), torch.float32, model)
    assert not manager.supports_modality("image")
    assert manager.get_num_graphs_to_capture() == 0


def test_chunked_prefill_budget_fits_one_image(tmp_path):
    model, config = _model(tmp_path, CLIPVisionConfig, "full")
    assert model.get_encoder_cudagraph_budget_range(config) == (17, 17)


@pytest.mark.parametrize(
    "budgets,expected", [(None, [17, 34, 51]), ([17, 51], [17, 51]), ([16], [16])]
)
def test_llava_encoder_capture_budgets(tmp_path, budgets, expected):
    model, config = _model(
        tmp_path, CLIPVisionConfig, "full", budgets=budgets, max_num_batched_tokens=64
    )
    manager = EncoderCudaGraphManager(config, torch.device("cpu"), torch.float32, model)
    assert manager.path_token_budgets == {"default": expected}


@pytest.mark.parametrize(
    "vision_type,strategy,num_tokens,device_normalize",
    [
        (CLIPVisionConfig, "default", 16, False),
        (CLIPVisionConfig, "full", 17, True),
        (SiglipVisionConfig, "full", 16, True),
    ],
)
def test_llava_encoder_graph_input_contract(
    tmp_path, vision_type, strategy, num_tokens, device_normalize
):
    model, _ = _model(
        tmp_path, vision_type, strategy, device_normalize=device_normalize
    )
    pixels = torch.randn(3, 3, 32, 32)
    selected = model.select_encoder_cudagraph_items({"pixel_values": pixels}, [2, 0])
    torch.testing.assert_close(selected["pixel_values"], pixels[[2, 0]])
    assert [
        s.output_tokens for s in model.get_encoder_cudagraph_item_specs(selected)
    ] == [num_tokens, num_tokens]
    empty = model.select_encoder_cudagraph_items({"pixel_values": pixels}, [])
    assert empty["pixel_values"].shape == (0, 3, 32, 32)
    assert model.get_encoder_cudagraph_item_specs(empty) == []
    capture = model.prepare_encoder_cudagraph_capture_inputs(
        8 * num_tokens, 2, 0, torch.device("cpu"), torch.float32
    )
    # Large token budgets must not allocate more images than the batch cap.
    assert capture.values["pixel_values"].shape == (2, 3, 32, 32)
    assert capture.values["pixel_values"].dtype == (
        torch.uint8 if device_normalize else torch.float32
    )


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="Requires GPU")
@pytest.mark.parametrize(
    "vision_type,strategy,num_tokens,device_normalize",
    [
        (CLIPVisionConfig, "default", 16, False),
        (CLIPVisionConfig, "full", 17, True),
        (SiglipVisionConfig, "full", 16, True),
    ],
)
@pytest.mark.parametrize("fallback", [False, True])
@torch.inference_mode()
def test_llava_encoder_graph_matches_eager(
    tmp_path, vision_type, strategy, num_tokens, device_normalize, fallback
):
    torch.manual_seed(0)
    model, config = _model(
        tmp_path,
        vision_type,
        strategy,
        device_normalize=device_normalize,
        budgets=[num_tokens - 1] if fallback else None,
        device="cuda",
        max_num_batched_tokens=2 * num_tokens,
    )
    model.eval()
    # vLLM layers allocate empty weights; initialize explicitly before comparing.
    for name, parameter in model.named_parameters():
        if "norm" in name and name.endswith("weight"):
            parameter.fill_(1)
        else:
            parameter.normal_(std=0.02)
    manager = EncoderCudaGraphManager(
        config, torch.device("cuda"), torch.float16, model
    )
    manager.capture(graph_pool=current_platform.graph_pool_handle())
    retained: list[tuple[torch.Tensor, torch.Tensor]] = []
    for batch in (1, 3, 2, 1):
        if device_normalize:
            pixels = torch.randint(
                0, 256, (batch, 3, 32, 32), device="cuda", dtype=torch.uint8
            )
        else:
            pixels = torch.randn(batch, 3, 32, 32, device="cuda", dtype=torch.float16)
        expected = model.embed_multimodal(pixel_values=pixels)
        actual = manager.execute({"pixel_values": pixels})
        assert len(actual) == batch
        for output, eager in zip(actual, expected):
            assert output.shape == (num_tokens, 64)
            torch.testing.assert_close(output, eager, rtol=1e-3, atol=1e-3)
        for output, snapshot in retained:
            torch.testing.assert_close(output, snapshot, rtol=0, atol=0)
        retained.extend((output, output.clone()) for output in actual)
    assert manager.graph_hits == (0 if fallback else 4)
    assert manager.graph_misses == (7 if fallback else 3)
