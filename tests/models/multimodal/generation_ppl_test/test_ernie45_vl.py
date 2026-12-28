# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.models.utils import GenerateModelInfo
from tests.utils import large_gpu_mark
from vllm.model_executor.models import ernie45_vl_moe
from vllm.model_executor.models.ernie45_vl_moe import split_tokens_by_modality

from .ppl_utils import vqa_ppl_test

TEXT, PATCH, IMAGE_START, IMAGE_END = 5, 100295, 101304, 101305
DELIMITER_IDS = torch.tensor([PATCH, IMAGE_START, IMAGE_END, 101306, 101307])

# hf_ppl comes from the BF16 HF remote-code model on the inputs vLLM processes.
# <|IMAGE_START|> (101304) and <|IMAGE_END|> (101305) are image layout tokens.
MODELS = [
    pytest.param(
        GenerateModelInfo(
            "baidu/ERNIE-4.5-VL-28B-A3B-PT",
            trust_remote_code=True,
            # Image expansion takes some prompts past 4096 tokens.
            max_model_len=8192,
            image_token_id=100295,
            ignore_token_ids=[101304, 101305],
            image_placeholder=(
                "Picture 1:<|IMAGE_START|><|image@placeholder|><|IMAGE_END|>"
            ),
            hf_ppl=9.17718508303891,
        ),
        # ~58 GiB of bf16 weights must fit in the harness's 0.7 memory budget
        marks=[large_gpu_mark(min_gb=120)],
    ),
]


@pytest.mark.parametrize("model_info", MODELS)
@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_ppl(
    hf_runner,
    vllm_runner,
    model_info: GenerateModelInfo,
    mm_device_do_normalize: bool,
):
    vqa_ppl_test(
        hf_runner,
        vllm_runner,
        model_info,
        vllm_extra_kwargs={"mm_device_do_normalize": mm_device_do_normalize},
    )


@pytest.mark.parametrize("model_info", MODELS)
@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_ppl_cg(
    hf_runner,
    vllm_runner,
    model_info: GenerateModelInfo,
    mm_device_do_normalize: bool,
):
    vqa_ppl_test(
        hf_runner,
        vllm_runner,
        model_info,
        vllm_extra_kwargs={
            "mm_device_do_normalize": mm_device_do_normalize,
            "compilation_config": {"cudagraph_mm_encoder": True},
        },
    )


def test_delimiters_at_split_request_edges_route_to_vision(monkeypatch):
    """The scheduler can split a request right next to its patches."""
    # Pinning opens the device in the pytest process, and engines forked
    # afterwards by the next tests in this directory then fail to start.
    monkeypatch.setattr(ernie45_vl_moe, "is_pin_memory_available", lambda: False)
    requests = [
        # The encoder budget deferred this request's patches.
        [TEXT, TEXT, IMAGE_START],
        # The previous chunk ended on this request's last patch.
        [IMAGE_END, TEXT, IMAGE_START, PATCH, PATCH, PATCH, IMAGE_END, TEXT],
    ]
    input_ids = torch.tensor([token for request in requests for token in request])
    query_start_loc = torch.tensor([0, 3, 11])
    num_tokens = input_ids.numel() + 2

    indices = split_tokens_by_modality(
        input_ids == PATCH, input_ids, num_tokens, DELIMITER_IDS, query_start_loc
    )

    assert indices is not None
    routed = torch.zeros(num_tokens, dtype=torch.bool)
    routed[indices.vision[: indices.num_patches]] = True
    routed[indices.boundary[indices.boundary_is_vision.view(-1)]] = True
    expected = torch.zeros(num_tokens, dtype=torch.bool)
    expected[: input_ids.numel()] = torch.isin(input_ids, DELIMITER_IDS)
    assert torch.equal(routed, expected)


def test_later_pipeline_stages_rebuild_the_same_expert_batches(monkeypatch):
    """Expert batches of different sizes can round differently on some GPUs."""
    monkeypatch.setattr(ernie45_vl_moe, "is_pin_memory_available", lambda: False)
    # Two requests, with patches next to delimiters and next to text tokens.
    input_ids = torch.tensor(
        [TEXT, IMAGE_START, PATCH, PATCH, IMAGE_END, TEXT, TEXT, PATCH, TEXT]
    )
    num_tokens = input_ids.numel() + 2
    first_stage = split_tokens_by_modality(
        input_ids == PATCH,
        input_ids,
        num_tokens,
        DELIMITER_IDS,
        torch.tensor([0, 6, input_ids.numel()]),
    )
    assert first_stage is not None

    mask = ernie45_vl_moe._visual_token_mask(first_stage, torch.empty(num_tokens, 1))
    later_stage = ernie45_vl_moe._split_tokens_by_mask(mask)

    assert later_stage is not None
    assert later_stage.num_patches == first_stage.num_patches
    for field in ("text", "vision", "boundary", "boundary_is_vision"):
        assert torch.equal(getattr(later_stage, field), getattr(first_stage, field))
