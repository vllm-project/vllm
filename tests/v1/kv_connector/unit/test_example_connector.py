# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any, NamedTuple

import pytest
from PIL import Image

from vllm import LLM, SamplingParams
from vllm.assets.image import ImageAsset
from vllm.config import AttentionConfig, KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.example_connector import (
    ExampleConnector,
    ExampleConnectorMetadata,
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


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("kernel_block_size", "quant_page_padded"),
    [(48, 16384), (16, None)],
)
def test_example_connector_mixed_swa_block_sizes_roundtrip(
    tmp_path, kernel_block_size: int, quant_page_padded: int | None
) -> None:
    """Scheduler and an independent worker initially configured at block_size=64
    must both address the planned 48-token logical blocks (and split kernel-block
    views) identically across multiple blocks."""
    from types import SimpleNamespace

    import torch

    from vllm.config import CacheConfig, ModelConfig, VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
    from vllm.v1.core.kv_cache_planning import (
        get_global_kv_cache_groups,
        plan_kv_cache,
    )
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode
    from vllm.v1.kv_cache_layout import KVCacheLayout
    from vllm.v1.worker.utils import allocate_kv_cache

    def make_config() -> VllmConfig:
        cfg = VllmConfig(
            model_config=ModelConfig(max_model_len=512),
            cache_config=CacheConfig(block_size=64),
            kv_transfer_config=KVTransferConfig(
                kv_connector="ExampleConnector",
                kv_role="kv_both",
                kv_connector_extra_config={"shared_storage_path": str(tmp_path)},
            ),
        )
        cfg.cache_config.kv_cache_layout = "LBNHC"
        return cfg

    sched_vllm_config = make_config()
    worker_vllm_config = make_config()
    assert sched_vllm_config.scheduler_config.disable_hybrid_kv_cache_manager

    skipped = SlidingWindowManager.layer_config(
        AttentionSpec(
            block_size=32,
            num_kv_heads=2,
            head_size=64,
            dtype=torch.bfloat16,
        ),
        sliding_window=128,
    )
    quant = SlidingWindowManager.layer_config(
        TritonAttentionBackend.customize_spec(
            AttentionSpec(
                block_size=48,
                num_kv_heads=2,
                head_size=64,
                dtype=torch.int8,
                kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD,
                page_size_padded=quant_page_padded,
            )
        ),
        sliding_window=128,
    )
    layers = {"layer.0": skipped, "layer.1": quant}
    global_groups = get_global_kv_cache_groups(sched_vllm_config, [layers])
    scheduler_cfg, [worker_cfg] = plan_kv_cache(
        sched_vllm_config, [layers], [16 << 20], global_groups
    )
    assert scheduler_cfg.kv_cache_groups[0].block_size == 48
    # Simulate separate scheduler / worker configs before any EngineCore mutation.
    assert sched_vllm_config.cache_config.block_size == 64
    assert worker_vllm_config.cache_config.block_size == 64

    sched_connector = ExampleConnector(
        sched_vllm_config, KVConnectorRole.SCHEDULER, scheduler_cfg
    )
    worker_connector = ExampleConnector(
        worker_vllm_config, KVConnectorRole.WORKER, worker_cfg
    )
    assert sched_connector._block_size == 48
    assert worker_connector._block_size == 48

    views = allocate_kv_cache(
        worker_cfg,
        torch.device("cpu"),
        KVCacheLayout.LBNHC,
        kernel_block_sizes=[kernel_block_size],
    )
    assert set(views) == {"layer.0", "layer.1"}
    worker_connector.register_kv_caches(views)
    ratio = 48 // kernel_block_size
    for idx, tensor in enumerate(views.values(), start=1):
        assert tensor.shape[2] == kernel_block_size
        pattern = (torch.arange(tensor.numel(), dtype=torch.int64) + idx * 17) % 113 + 1
        tensor.copy_(pattern.reshape(tensor.shape).to(tensor.dtype))

    saved_blocks = {
        name: tensor[1 * ratio : 3 * ratio].clone() for name, tensor in views.items()
    }

    # 100 prompt tokens -> 96 cached tokens across blocks 1 and 2 (slots 48..143).
    prompt_tokens = list(range(10, 110))
    store_sched_out: Any = SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="req-store",
                prompt_token_ids=prompt_tokens,
                mm_features=[],
                block_ids=([1, 2, 3],),
            )
        ]
    )
    store_meta = sched_connector.build_connector_meta(store_sched_out)
    assert isinstance(store_meta, ExampleConnectorMetadata)
    assert store_meta.requests[0].slot_mapping.tolist() == list(range(48, 144))

    worker_connector.bind_connector_metadata(store_meta)
    for name, tensor in views.items():
        worker_connector.save_kv_layer(name, tensor, SimpleNamespace())
    worker_connector.clear_connector_metadata()

    import safetensors.torch

    saved_dirs = list(tmp_path.iterdir())
    assert len(saved_dirs) == 1
    saved_0 = safetensors.torch.load_file(str(saved_dirs[0] / "layer.0.safetensors"))[
        "kv_cache"
    ]
    saved_1 = safetensors.torch.load_file(str(saved_dirs[0] / "layer.1.safetensors"))[
        "kv_cache"
    ]
    assert (saved_0.dtype, tuple(saved_0.shape)) == (torch.bfloat16, (96, 2, 128))
    assert (saved_1.dtype, tuple(saved_1.shape)) == (torch.int8, (96, 2, 136))

    # Load into distinct destination blocks [4, 5, 6] after zeroing the cache.
    for tensor in views.values():
        tensor.zero_()

    load_prompt = [*prompt_tokens, 999]
    load_req: Any = SimpleNamespace(
        request_id="req-load",
        prompt_token_ids=load_prompt,
        mm_features=[],
    )
    matched, is_async = sched_connector.get_num_new_matched_tokens(
        load_req, num_computed_tokens=0
    )
    assert (matched, is_async) == (96, False)
    sched_connector.update_state_after_alloc(load_req, None, matched)

    load_sched_out: Any = SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="req-load",
                prompt_token_ids=load_prompt,
                mm_features=[],
                block_ids=([4, 5, 6],),
            )
        ]
    )
    load_meta = sched_connector.build_connector_meta(load_sched_out)
    assert isinstance(load_meta, ExampleConnectorMetadata)
    assert load_meta.requests[0].slot_mapping.tolist() == list(range(4 * 48, 6 * 48))

    worker_connector.bind_connector_metadata(load_meta)
    forward_ctx: Any = SimpleNamespace(
        attn_metadata={name: SimpleNamespace() for name in views},
        no_compile_layers={
            name: SimpleNamespace(kv_cache=tensor) for name, tensor in views.items()
        },
    )
    worker_connector.start_load_kv(forward_ctx)
    worker_connector.clear_connector_metadata()

    for name, tensor in views.items():
        assert torch.equal(tensor[4 * ratio : 6 * ratio], saved_blocks[name])
        assert torch.count_nonzero(tensor[: 4 * ratio]) == 0
        assert torch.count_nonzero(tensor[6 * ratio : 7 * ratio]) == 0


@pytest.mark.cpu_test
def test_example_connector_rejects_unsupported_groups_dcp_and_view_mismatch(
    tmp_path,
) -> None:
    """ExampleConnector fails fast on multi-group, DCP-sharded, and mismatched
    view registrations (including exact-multiple mismatches like 64 vs 48->3x16)."""
    from types import SimpleNamespace

    import torch

    from vllm.config import CacheConfig, ModelConfig, VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.v1.core.kv_cache_planning import (
        get_global_kv_cache_groups,
        plan_kv_cache,
    )
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, KVCacheViews
    from vllm.v1.kv_cache_layout import KVCacheLayout
    from vllm.v1.worker.utils import allocate_kv_cache

    cfg = VllmConfig(
        model_config=ModelConfig(max_model_len=128),
        cache_config=CacheConfig(block_size=64, num_gpu_blocks_override=8),
        kv_transfer_config=KVTransferConfig(
            kv_connector="ExampleConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"shared_storage_path": str(tmp_path)},
        ),
    )
    cfg.cache_config.kv_cache_layout = "LBNHC"

    spec_64 = AttentionSpec(
        block_size=64, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    group_a = KVCacheGroup.from_layers(
        {"layer.0": FullAttentionManager.layer_config(spec_64)}
    )
    group_b = KVCacheGroup.from_layers(
        {"layer.1": SlidingWindowManager.layer_config(spec_64, sliding_window=128)}
    )

    multi_group_cfg: Any = SimpleNamespace(
        kv_cache_groups=[group_a, group_b],
        global_kv_cache_groups=(group_a, group_b),
    )
    with pytest.raises(ValueError, match="single KV cache group"):
        ExampleConnector(cfg, KVConnectorRole.WORKER, multi_group_cfg)

    dcp_vllm_cfg: Any = SimpleNamespace(
        kv_transfer_config=cfg.kv_transfer_config,
        cache_config=cfg.cache_config,
        parallel_config=SimpleNamespace(max_dcp_size=2),
        num_hash_lookahead_tokens=0,
    )
    single_sharded_cfg: Any = SimpleNamespace(
        kv_cache_groups=[group_a],
        global_kv_cache_groups=(group_a,),
    )
    with pytest.raises(ValueError, match="DCP-sharded"):
        ExampleConnector(dcp_vllm_cfg, KVConnectorRole.WORKER, single_sharded_cfg)

    layers = {"layer.0": SlidingWindowManager.layer_config(spec_64, sliding_window=128)}
    global_groups = get_global_kv_cache_groups(cfg, [layers])
    _, [worker_cfg] = plan_kv_cache(cfg, [layers], [4 << 20], global_groups)
    assert worker_cfg.num_blocks == 8
    connector = ExampleConnector(cfg, KVConnectorRole.WORKER, worker_cfg)
    assert connector._block_size == 64

    for valid_kernel_bs in (64, 32):
        valid_views = allocate_kv_cache(
            worker_cfg,
            torch.device("cpu"),
            KVCacheLayout.LBNHC,
            kernel_block_sizes=[valid_kernel_bs],
        )
        connector.register_kv_caches(valid_views)

    base_memory = valid_views.memory
    # Non-multiple kernel block size (64 % 48 != 0) hits the modulo check.
    bad_non_multiple = KVCacheViews(
        {"layer.0": torch.zeros((8, 2, 48, 128), dtype=torch.bfloat16)},
        base_memory,
        (48,),
    )
    with pytest.raises(ValueError, match="positive multiple of"):
        connector.register_kv_caches(bad_non_multiple)

    # Exact-multiple kernel block size (64 % 16 == 0) with 3x16=48 tokens/block
    # instead of 4x16=64 hits the total-block-capacity check.
    bad_exact_multiple = KVCacheViews(
        {"layer.0": torch.zeros((24, 2, 16, 128), dtype=torch.bfloat16)},
        base_memory,
        (16,),
    )
    with pytest.raises(ValueError, match="view shape"):
        connector.register_kv_caches(bad_exact_multiple)

    # Zero token dimension raises ValueError rather than ZeroDivisionError.
    bad_zero_tokens = KVCacheViews(
        {"layer.0": torch.zeros((8, 2, 0, 128), dtype=torch.bfloat16)},
        base_memory,
        (0,),
    )
    with pytest.raises(ValueError, match="positive multiple of"):
        connector.register_kv_caches(bad_zero_tokens)
