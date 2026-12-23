# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from array import array
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch
from PIL import Image

from vllm import LLM, SamplingParams
from vllm.assets.image import ImageAsset
from vllm.config import AttentionConfig, KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.example_connector import (
    ExampleConnector,
    ReqMeta,
)
from vllm.inputs import TextPrompt
from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadata
from vllm.multimodal.utils import encode_image_url
from vllm.platforms import current_platform
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.request import Request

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


def _make_example_connector(
    storage_path: str, block_size: int = 16, lookahead: int = 0
) -> ExampleConnector:
    connector = object.__new__(ExampleConnector)
    connector._block_size = block_size
    connector._num_hash_lookahead_tokens = lookahead
    connector._storage_path = storage_path
    connector._requests_need_load = {}
    connector._requests_external_tokens = {}
    connector._connector_metadata = None
    return connector


def _store_external_kv(
    connector: ExampleConnector,
    prompt_tokens: list[int],
    num_blocks: int,
    block_size: int,
    use_mla: bool,
) -> torch.Tensor:
    num_heads = 1 if use_mla else 2
    head_dim = 4
    producer_cache = torch.zeros(
        (num_blocks, num_heads, block_size, head_dim), dtype=torch.float32
    )
    # Prefix blocks use negative sentinel values so any overwrite is obvious.
    for blk_idx in range(num_blocks):
        fill = -99.0 if blk_idx < 2 else 100.0 + float(blk_idx)
        producer_cache[blk_idx].fill_(fill)

    req = Request(
        request_id="store-req",
        prompt_token_ids=prompt_tokens,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
    )
    sched_out = SchedulerOutput.make_empty()
    sched_out.scheduled_new_reqs = [
        NewRequestData.from_request(
            req, (array("i", range(num_blocks)),), list(prompt_tokens)
        )
    ]
    meta = connector.build_connector_meta(sched_out)
    connector.bind_connector_metadata(meta)
    attn_meta = object.__new__(MLACommonMetadata) if use_mla else SimpleNamespace()
    connector.save_kv_layer("layer0", producer_cache, attn_meta)
    connector.clear_connector_metadata()
    return producer_cache


@pytest.mark.cpu_test
@pytest.mark.parametrize("use_mla", [False, True])
@pytest.mark.parametrize("lookahead", [0, 1])
def test_partial_local_hit_skips_shared_prefix_blocks(
    tmp_path, use_mla: bool, lookahead: int
):
    block_size = 16
    num_cached_blocks = 6
    num_heads = 1 if use_mla else 2
    head_dim = 4
    connector = _make_example_connector(str(tmp_path), block_size, lookahead)

    stored_prompt = list(range(num_cached_blocks * block_size + max(1, lookahead)))
    producer_cache = _store_external_kv(
        connector, stored_prompt, num_cached_blocks, block_size, use_mla
    )

    # Consumer prompt mimics cached prompt + 1 newly generated token.
    load_prompt = stored_prompt + [-1]
    req = Request(
        request_id="load-req",
        prompt_token_ids=load_prompt,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
    )
    local_tokens = 32  # 2 shared read-only local prefix blocks
    num_ext, load_async = connector.get_num_new_matched_tokens(req, local_tokens)
    assert num_ext == 64
    assert not load_async

    connector.update_state_after_alloc(req, None, num_ext)
    req.num_computed_tokens = local_tokens + num_ext

    # Non-contiguous block allocation: [5, 2] are shared local blocks,
    # [10, 11, 12, 13] hold the externally loaded suffix, [14] is tail.
    block_ids = [5, 2, 10, 11, 12, 13, 14]
    sched_out = SchedulerOutput.make_empty()
    sched_out.scheduled_new_reqs = [
        NewRequestData.from_request(req, (array("i", block_ids),), list(load_prompt))
    ]
    meta = connector.build_connector_meta(sched_out)
    assert len(meta.requests) == 1
    req_meta = meta.requests[0]
    assert req_meta.skip_tokens == local_tokens
    expected_slots = torch.tensor(
        [b * block_size + o for b in [10, 11, 12, 13] for o in range(block_size)]
    )
    assert torch.equal(req_meta.slot_mapping, expected_slots)

    consumer_cache = torch.zeros((16, num_heads, block_size, head_dim))
    consumer_cache[5].fill_(7.0)
    consumer_cache[2].fill_(7.0)
    attn_meta = object.__new__(MLACommonMetadata) if use_mla else SimpleNamespace()
    fwd_ctx = SimpleNamespace(
        attn_metadata={"layer0": attn_meta},
        no_compile_layers={"layer0": SimpleNamespace(kv_cache=consumer_cache)},
    )
    connector.bind_connector_metadata(meta)
    connector.start_load_kv(fwd_ctx)
    connector.clear_connector_metadata()

    # Shared local prefix blocks must remain intact (never overwritten with -99.0).
    assert torch.equal(consumer_cache[5], torch.full_like(consumer_cache[5], 7.0))
    assert torch.equal(consumer_cache[2], torch.full_like(consumer_cache[2], 7.0))
    # Newly allocated suffix blocks must receive external blocks 2..5.
    assert torch.equal(consumer_cache[[10, 11, 12, 13]], producer_cache[2:6])
    # Tail block must remain untouched.
    assert torch.equal(consumer_cache[14], torch.zeros_like(consumer_cache[14]))


@pytest.mark.cpu_test
def test_partial_local_hit_with_capped_external_tokens(tmp_path):
    block_size = 16
    num_cached_blocks = 6
    connector = _make_example_connector(str(tmp_path), block_size, lookahead=0)
    stored_prompt = list(range(num_cached_blocks * block_size + 1))
    producer_cache = _store_external_kv(
        connector, stored_prompt, num_cached_blocks, block_size, use_mla=False
    )

    load_prompt = stored_prompt + [-1]
    req = Request(
        request_id="capped-req",
        prompt_token_ids=load_prompt,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
    )
    local_tokens = 32
    num_ext, _ = connector.get_num_new_matched_tokens(req, local_tokens)
    assert num_ext == 64

    # Simulate cap_external_hit capping external load to 32 tokens.
    capped_ext = 32
    connector.update_state_after_alloc(req, None, capped_ext)
    req.num_computed_tokens = local_tokens + capped_ext

    block_ids = [5, 2, 10, 11, 12, 13, 14]
    sched_out = SchedulerOutput.make_empty()
    sched_out.scheduled_new_reqs = [
        NewRequestData.from_request(req, (array("i", block_ids),), list(load_prompt))
    ]
    meta = connector.build_connector_meta(sched_out)
    assert meta.requests[0].skip_tokens == local_tokens
    assert len(meta.requests[0].slot_mapping) == capped_ext

    consumer_cache = torch.zeros((16, 2, block_size, 4))
    consumer_cache[5].fill_(7.0)
    consumer_cache[2].fill_(7.0)
    fwd_ctx = SimpleNamespace(
        attn_metadata={"layer0": SimpleNamespace()},
        no_compile_layers={"layer0": SimpleNamespace(kv_cache=consumer_cache)},
    )
    connector.bind_connector_metadata(meta)
    connector.start_load_kv(fwd_ctx)

    assert torch.equal(consumer_cache[5], torch.full_like(consumer_cache[5], 7.0))
    assert torch.equal(consumer_cache[2], torch.full_like(consumer_cache[2], 7.0))
    assert torch.equal(consumer_cache[[10, 11]], producer_cache[2:4])
    assert torch.equal(consumer_cache[12], torch.zeros_like(consumer_cache[12]))


@pytest.mark.cpu_test
def test_full_external_hit_loads_from_zero(tmp_path):
    block_size = 16
    num_cached_blocks = 4
    connector = _make_example_connector(str(tmp_path), block_size, lookahead=0)
    stored_prompt = list(range(num_cached_blocks * block_size + 1))
    producer_cache = _store_external_kv(
        connector, stored_prompt, num_cached_blocks, block_size, use_mla=False
    )

    load_prompt = stored_prompt + [-1]
    req = Request(
        request_id="full-load-req",
        prompt_token_ids=load_prompt,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
    )
    num_ext, _ = connector.get_num_new_matched_tokens(req, 0)
    assert num_ext == 64

    connector.update_state_after_alloc(req, None, num_ext)
    req.num_computed_tokens = num_ext
    block_ids = [10, 11, 12, 13, 14]
    sched_out = SchedulerOutput.make_empty()
    sched_out.scheduled_new_reqs = [
        NewRequestData.from_request(req, (array("i", block_ids),), list(load_prompt))
    ]
    meta = connector.build_connector_meta(sched_out)
    assert meta.requests[0].skip_tokens == 0

    consumer_cache = torch.zeros((16, 2, block_size, 4))
    fwd_ctx = SimpleNamespace(
        attn_metadata={"layer0": SimpleNamespace()},
        no_compile_layers={"layer0": SimpleNamespace(kv_cache=consumer_cache)},
    )
    connector.bind_connector_metadata(meta)
    connector.start_load_kv(fwd_ctx)

    assert torch.equal(consumer_cache[[10, 11, 12, 13]], producer_cache[:4])
    assert torch.equal(consumer_cache[14], torch.zeros_like(consumer_cache[14]))
