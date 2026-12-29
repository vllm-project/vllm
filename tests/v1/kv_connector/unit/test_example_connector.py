# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from pathlib import Path
from typing import NamedTuple

import pytest
from PIL import Image

from vllm import LLM, SamplingParams
from vllm.assets.image import ImageAsset
from vllm.config import AttentionConfig, KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.example_connector import (
    ExampleConnector,
    ReqMeta,
)
from vllm.inputs import TextPrompt
from vllm.multimodal.utils import encode_image_url
from vllm.platforms import current_platform

MODEL_NAME = "RedHatAI/Qwen2.5-VL-3B-Instruct-quantized.w8a8"

SAMPLING_PARAMS = SamplingParams(temperature=0.0, top_k=1, max_tokens=128)

TEXT_PROMPTS = [
    "What's in the image(s)? Around 30 words. What's special in 2nd image?",
    "The future of AI is",
]


class InputCase(NamedTuple):
    text: str
    img: list[Image]
    expected_len: int
    info: str


def _check_path_len(path):
    """Return the latest length in path."""
    return len(list(path.iterdir()))


def _list_path(path):
    """Return the list of foldername (hashes generated) under the path."""
    return list(path.iterdir())


def run_test(
    tmp_path,
    processor,
    llm: LLM,
    question: str,
    image_urls: list[Image],
    expected_len: int,
    info: str,
):
    """One individual test to process the prompt and output base on 1 set of input
    Then check if the length in the storage path matches the expected length
    `info` introduces details or purpose of the individual test
    """
    print(f"***info: {info}***")
    print(f"**Expected storage path length after llm generate: {expected_len}**")
    process_prompt(processor, llm, question, image_urls)

    print(f"Path matched expected length: {_check_path_len(tmp_path)}")
    print(f"Hashes under the storage path: {_list_path(tmp_path)}")

    assert _check_path_len(tmp_path) == expected_len, (
        f"Expect storage path length {expected_len} ;",
        f"but end up {_check_path_len(tmp_path)} instead. ",
        f"Info: {info}",
    )


def process_prompt(processor, llm: LLM, question: str, image_urls: list[Image]):
    """Form the prompt based on the text and image input, then llm generate output."""
    placeholders = [
        {
            "type": "image_url",
            "image_url": {"url": encode_image_url(image_pil)},
        }
        for image_pil in image_urls
    ]

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": [
                *placeholders,
                {"type": "text", "text": question},
            ],
        },
    ]

    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    prompt_input: TextPrompt = {"prompt": prompt}
    if image_urls:
        prompt_input["multi_modal_data"] = {"image": image_urls}

    outputs = llm.generate(prompt_input, sampling_params=SAMPLING_PARAMS)

    print("-" * 50)
    print("Output:")
    for o in outputs:
        generated_text = o.outputs[0].text
        print(generated_text)
        print("-" * 50)


@pytest.mark.parametrize(
    "attn_backend",
    (
        ["FLASH_ATTN", "TRITON_ATTN"]
        if current_platform.is_cuda()
        else ["TRITON_ATTN"]
        if current_platform.is_rocm() or current_platform.is_xpu()
        else []
    ),
)
def test_shared_storage_connector_hashes(tmp_path, attn_backend):
    """Tests that ExampleConnector saves KV to the storage locations
    with proper hashes; that are unique for inputs with identical text but
    different images (same size), or same multiple images but different orders.
    """
    # Using tmp_path as the storage path to store KV
    print(f"KV storage path at: {str(tmp_path)}")

    # don't put this import at the top level
    # it will call torch.accelerator.device_count()
    from transformers import AutoProcessor

    # Create processor to handle the chat prompt
    processor = AutoProcessor.from_pretrained(MODEL_NAME)

    # Prepare images for the tests
    # Resize to the same size to check hashes correctness
    image_1 = ImageAsset("stop_sign").pil_image.resize((1280, 720))
    image_2 = ImageAsset("cherry_blossom").pil_image.resize((1280, 720))

    # Make sure that they are not the same picture
    assert image_1 != image_2, "The images should not be identical"

    # Create the LLM instance
    llm = LLM(
        model=MODEL_NAME,
        max_model_len=8192,
        max_num_seqs=1,
        gpu_memory_utilization=0.4,
        attention_config=AttentionConfig(backend=attn_backend),
        block_size=16,
        enforce_eager=True,
        kv_transfer_config=KVTransferConfig(
            kv_connector="ExampleConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"shared_storage_path": str(tmp_path)},
        ),
        limit_mm_per_prompt={"image": 2},
    )

    # Prepare the input cases
    input_cases = [
        InputCase(
            text=TEXT_PROMPTS[0],
            img=[image_1],
            expected_len=1,
            info="image_1 single input the first time.",
        ),
        InputCase(
            text=TEXT_PROMPTS[0],
            img=[image_2],
            expected_len=2,
            info=(
                "image_2 single input the first time. "
                "It is in same pixel size with image_1, yet it "
                "should be able to form a new unique hash."
            ),
        ),
        InputCase(
            text=TEXT_PROMPTS[0],
            img=[image_1],
            expected_len=2,
            info=(
                "image_1 single input the 2nd time. "
                "It should not form another new hash."
            ),
        ),
        InputCase(
            text=TEXT_PROMPTS[0],
            img=[image_2],
            expected_len=2,
            info=(
                "image_2 single input the 2nd time. "
                "It should not form another new hash."
            ),
        ),
        InputCase(
            text=TEXT_PROMPTS[0],
            img=[image_1, image_2],
            expected_len=3,
            info="image_1 with image_2 input the first time.",
        ),
        InputCase(
            text=TEXT_PROMPTS[0],
            img=[image_2, image_1],
            expected_len=4,
            info="The image order is swapped. Should form new hash.",
        ),
        InputCase(
            text=TEXT_PROMPTS[0],
            img=[image_1, image_2],
            expected_len=4,
            info=(
                "[image_1, image_2] input the 2nd time. "
                "It should not form another new hash."
            ),
        ),
        InputCase(
            text=TEXT_PROMPTS[0],
            img=[image_2, image_1],
            expected_len=4,
            info=(
                "[image_2, image_1] input the 2nd time. "
                "It should not form another new hash."
            ),
        ),
        InputCase(
            text=TEXT_PROMPTS[0],
            img=[],
            expected_len=5,
            info="Pure text input test as a case-control",
        ),
        InputCase(
            text=TEXT_PROMPTS[0],
            img=[],
            expected_len=5,
            info="Identical pure text input as a case-control",
        ),
        InputCase(
            text=TEXT_PROMPTS[1],
            img=[],
            expected_len=6,
            info="Another pure text input as a case-control",
        ),
    ]

    # Run tests
    for case_id, (text, img, expected_len, info) in enumerate(input_cases):
        print("\n", "=" * 25, f"Below running input case: {case_id}", "=" * 25)
        run_test(tmp_path, processor, llm, text, img, expected_len, info)

    print("All tests passed successfully!")


@pytest.mark.cpu_test
@pytest.mark.parametrize("num_stored_tokens", [40, 48])
@pytest.mark.parametrize("lookahead", [0, 1, 2])
def test_hit_key_covers_lookahead_tokens(tmp_path, num_stored_tokens, lookahead):
    """A hit also needs the L tokens after the cached prefix to match, which the
    draft KV of that prefix depends on; a load reads the stored key."""
    block_size = 16
    connector = object.__new__(ExampleConnector)
    connector._block_size = block_size
    connector._num_hash_lookahead_tokens = lookahead
    connector._storage_path = str(tmp_path)

    stored = list(range(num_stored_tokens))
    store = ReqMeta.make_meta(stored, [0, 1, 2], block_size, True, [], lookahead)
    connector._generate_foldername_debug(store.token_ids, [], create_folder=True)

    # The cached prompt plus one generated token loads under the stored key.
    extension = stored + [-1]
    assert connector._found_match_for_prompt(extension, [])
    load = ReqMeta.make_meta(extension, [0, 1, 2], block_size, False, [], lookahead)
    assert load.token_ids.tolist() == store.token_ids.tolist()
    assert len(load.slot_mapping) == len(store.slot_mapping)

    # A prompt diverging right after the cached prefix hits only without lookahead.
    num_cached = len(store.slot_mapping)
    diverged = [*stored[:num_cached], -2, *stored[num_cached + 1 :], -1]
    assert connector._found_match_for_prompt(diverged, []) == (lookahead == 0)


def _make_load_recovery_connector(tmp_path, monkeypatch, async_load: bool = True):
    example_dir = (
        Path(__file__).resolve().parents[4]
        / "examples/disaggregated/kv_load_failure_recovery_offline"
    )
    monkeypatch.syspath_prepend(str(example_dir))
    from load_recovery_example_connector import LoadRecoveryExampleConnector

    from tests.config_utils import create_test_vllm_config
    from vllm.config import CacheConfig, DeviceConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.v1.kv_cache_interface import KVCacheConfig

    vllm_config = create_test_vllm_config(
        cache_config=CacheConfig(block_size=16),
        device_config=DeviceConfig("cpu"),
        kv_transfer_config=KVTransferConfig(
            kv_connector="LoadRecoveryExampleConnector",
            kv_connector_module_path="load_recovery_example_connector",
            kv_role="kv_both",
            kv_load_failure_policy="recompute",
            kv_connector_extra_config={
                "shared_storage_path": str(tmp_path),
                "async_load": async_load,
            },
        ),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=16, kv_cache_tensors=[], kv_cache_groups=[]
    )
    return LoadRecoveryExampleConnector(
        vllm_config=vllm_config,
        role=KVConnectorRole.WORKER,
        kv_cache_config=kv_cache_config,
    )


@pytest.mark.cpu_test
def test_load_recovery_async_start_load_kv_injects_kv(tmp_path, monkeypatch):
    """Async loads with attn_metadata=None must still inject KV into layers."""
    import torch

    from vllm.forward_context import ForwardContext

    connector = _make_load_recovery_connector(tmp_path, monkeypatch, async_load=True)
    from load_recovery_example_connector import LoadRecoveryExampleConnectorMetadata

    block_size = 16

    # Save KV for two requests (the first load is dropped to simulate failure).
    src_kv = torch.arange(1, 1 + 4 * 2 * block_size * 4, dtype=torch.float32).reshape(
        4, 2, block_size, 4
    )
    store_meta = LoadRecoveryExampleConnectorMetadata()
    tokens_a = list(range(10, 10 + block_size + 1))
    tokens_b = list(range(100, 100 + block_size + 1))
    store_meta.add_request(
        tokens_a,
        [0],
        block_size,
        is_store=True,
        mm_hashes=[],
        num_hash_lookahead_tokens=0,
    )
    store_meta.add_request(
        tokens_b,
        [1],
        block_size,
        is_store=True,
        mm_hashes=[],
        num_hash_lookahead_tokens=0,
    )
    connector.bind_connector_metadata(store_meta)
    connector.save_kv_layer("layer_0", src_kv, attn_metadata={})
    connector.clear_connector_metadata()

    # Load both requests asynchronously when forward_context.attn_metadata is None.
    dst_kv = torch.zeros_like(src_kv)
    layer = torch.nn.Module()
    layer.kv_cache = dst_kv
    forward_context = ForwardContext(
        no_compile_layers={"layer_0": layer},
        attn_metadata=None,
        slot_mapping={},
    )

    load_meta = LoadRecoveryExampleConnectorMetadata()
    load_meta.add_request(
        tokens_a + [-1],
        [2],
        block_size,
        is_store=False,
        mm_hashes=[],
        num_hash_lookahead_tokens=0,
    )
    load_meta.add_request(
        tokens_b + [-1],
        [3],
        block_size,
        is_store=False,
        mm_hashes=[],
        num_hash_lookahead_tokens=0,
    )
    connector.bind_connector_metadata(load_meta)
    connector.start_load_kv(forward_context)

    assert torch.equal(dst_kv[3], src_kv[1])


@pytest.mark.cpu_test
def test_load_recovery_get_block_ids_with_load_errors_returns_set(
    tmp_path, monkeypatch
):
    """get_block_ids_with_load_errors must return an empty set when no load fails."""
    connector = _make_load_recovery_connector(tmp_path, monkeypatch, async_load=True)
    from load_recovery_example_connector import LoadRecoveryExampleConnectorMetadata

    assert connector.get_block_ids_with_load_errors() == set()

    connector.bind_connector_metadata(LoadRecoveryExampleConnectorMetadata())
    assert connector.get_block_ids_with_load_errors() == set()

    connector.clear_connector_metadata()
    assert connector.get_block_ids_with_load_errors() == set()


@pytest.mark.cpu_test
def test_load_recovery_async_build_connector_meta_preserves_mm_hashes(
    tmp_path, monkeypatch
):
    """Async build_connector_meta must forward mm_features identifiers as mm_hashes."""
    from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

    connector = _make_load_recovery_connector(tmp_path, monkeypatch, async_load=True)
    request = Request(
        request_id="req-mm-1",
        prompt_token_ids=list(range(17)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        mm_features=[
            MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier="img-hash-123",
                mm_position=PlaceholderRange(offset=0, length=1),
            )
        ],
    )
    blocks = KVCacheBlocks(([KVCacheBlock(0)],))
    connector.update_state_after_alloc(request, blocks, num_external_tokens=16)
    meta = connector.build_connector_meta(SchedulerOutput.make_empty())

    assert len(meta.requests) == 1
    assert meta.requests[0].mm_hashes == ["img-hash-123"]
