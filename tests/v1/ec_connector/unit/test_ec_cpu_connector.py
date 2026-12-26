# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""E2E test for the ECCPUConnector.

Verifies:
- Accuracy: outputs from EC CPU cache match fresh encoder computation.
- Latency: loading from EC CPU cache is faster than a cold encoder run.

Requires a CUDA or XPU GPU and the Qwen2-VL-2B-Instruct model.
"""

import time

import pytest
import torch
from PIL import Image
from tqdm import tqdm

from vllm import LLM, SamplingParams
from vllm.assets.image import ImageAsset
from vllm.config import ECTransferConfig
from vllm.multimodal.utils import encode_image_url
from vllm.platforms import current_platform
from vllm.utils.serial_utils import tensor2base64
from vllm.v1.metrics.reader import Counter

MODEL = "Qwen/Qwen2-VL-2B-Instruct"
EC_CPU_BYTES = 500 << 20  # 500 MiB
# Qwen2-VL uses 14 px patches and merges 2 x 2 patches per visual token.
ENCODER_CACHE_SIZE = 2048
PIXELS_PER_TOKEN = 28**2


def _build_image_prompt(image):
    """Build a Qwen2-VL prompt with a single image."""
    return {
        "prompt": (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n"
            "<|vision_start|><|image_pad|><|vision_end|>"
            "Describe this image briefly.<|im_end|>\n"
            "<|im_start|>assistant\n"
        ),
        "multi_modal_data": {"image": image},
    }


def _make_unique_image(base_image, iteration: int):
    """Create a unique image by modifying a pixel to change the mm_hash."""
    img = base_image.copy()
    img.putpixel((0, 0), (iteration % 256, iteration // 256 % 256, 0))
    return img


def _wait_for_ec_ready(llm: LLM) -> None:
    """Send a dummy request to force a scheduler step.

    When generate() returns, the save copy has been issued to the GPU but its
    completion event may fire on a later step, so the entry is not yet marked
    ready. This extra step lets the scheduler poll the worker's completion
    report and mark the entry ready.
    """
    llm.generate("hi", SamplingParams(max_tokens=1), use_tqdm=False)


def _evict_from_gpu(llm: LLM, size: tuple[int, int]) -> None:
    # reset_encoder_cache() invalidates both tiers. Two stop-sign-sized
    # images exceed the GPU budget, so a different image evicts the first.
    image = Image.new("RGB", size, "green")
    llm.generate(
        [_build_image_prompt(image)],
        SamplingParams(max_tokens=1, temperature=0),
        use_tqdm=False,
    )
    _wait_for_ec_ready(llm)


def _load_bytes(llm: LLM) -> int:
    [loaded] = [m for m in llm.get_metrics() if m.name == "vllm:ec_cpu_load_bytes"]
    assert isinstance(loaded, Counter)
    return loaded.value


def _latency_test(llm: LLM) -> None:
    """Verify EC CPU cache hit is faster than cold encoder computation."""
    if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
        pytest.skip("Latency test requires an accelerator (CUDA or XPU)")

    sampling_params = SamplingParams(max_tokens=1, temperature=0)
    base_image = ImageAsset("stop_sign").pil_image

    num_times_ec_better_than_cold = 0
    num_tests = 10
    total_cold_time = 0.0
    total_ec_hit_time = 0.0

    for i in tqdm(range(num_tests), desc="EC latency test"):
        # Use a unique image each iteration so the cold run is truly cold
        # (EC has never seen this mm_hash before).
        image = _make_unique_image(base_image, i)
        prompt = _build_image_prompt(image)

        # Cold run: encoder computes from scratch, saves to EC CPU.
        llm.llm_engine.reset_encoder_cache()
        start_time = time.time()
        llm.generate([prompt], sampling_params, use_tqdm=False)
        cold_time = time.time() - start_time
        total_cold_time += cold_time

        # Ensure EC entry is marked ready.
        _wait_for_ec_ready(llm)

        _evict_from_gpu(llm, image.size)
        before = _load_bytes(llm)

        # EC hit: scheduler loads from CPU mmap instead of re-encoding.
        start_time = time.time()
        llm.generate([prompt], sampling_params, use_tqdm=False)
        ec_hit_time = time.time() - start_time
        total_ec_hit_time += ec_hit_time
        _wait_for_ec_ready(llm)
        assert _load_bytes(llm) > before

        if ec_hit_time < cold_time:
            num_times_ec_better_than_cold += 1

    print("Average times:")
    print(f"    Cold: {total_cold_time * 1000 / num_tests:.2f}ms")
    print(f"    EC hit: {total_ec_hit_time * 1000 / num_tests:.2f}ms")

    assert num_times_ec_better_than_cold >= 0.8 * num_tests, (
        f"EC hit was faster only {num_times_ec_better_than_cold}/{num_tests} "
        f"times (expected >= 80%)"
    )


def _accuracy_test(llm: LLM) -> None:
    """Verify EC CPU cache produces correct outputs."""
    sampling_params = SamplingParams(max_tokens=8, temperature=0)
    image = ImageAsset("stop_sign").pil_image
    prompt = _build_image_prompt(image)

    # Seed: generate with fresh encoder to establish baseline output.
    llm.llm_engine.reset_encoder_cache()
    baseline = llm.generate([prompt], sampling_params, use_tqdm=False)
    baseline_text = baseline[0].outputs[0].text

    # Ensure EC entry is marked ready.
    _wait_for_ec_ready(llm)

    _evict_from_gpu(llm, image.size)
    before = _load_bytes(llm)

    # Generate multiple times from EC cache and check correctness.
    test_count = 20
    results = llm.generate([prompt] * test_count, sampling_params, use_tqdm=False)

    _wait_for_ec_ready(llm)
    assert _load_bytes(llm) > before
    success_count = sum(1 for r in results if r.outputs[0].text == baseline_text)
    assert success_count >= 0.5 * test_count, (
        f"Only {success_count}/{test_count} outputs matched baseline "
        f"(expected >= 50%). Baseline: {baseline_text!r}"
    )


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="Requires an accelerator (CUDA, ROCm or XPU)",
)
def test_ec_cpu_offloading() -> None:
    """Tests ECCPUConnector accuracy and latency with a VLM model."""
    ec_transfer_config = ECTransferConfig(
        ec_connector="ECCPUConnector",
        ec_role="ec_both",
        ec_connector_extra_config={"ec_cpu_bytes": EC_CPU_BYTES},
    )

    llm = LLM(
        model=MODEL,
        max_model_len=2048,
        enable_prefix_caching=False,
        disable_log_stats=False,
        limit_mm_per_prompt={"image": 1, "video": 0},
        encoder_cache_size=ENCODER_CACHE_SIZE,
        mm_processor_kwargs={
            "size": {
                "shortest_edge": 4 * PIXELS_PER_TOKEN,
                "longest_edge": ENCODER_CACHE_SIZE * PIXELS_PER_TOKEN,
            },
        },
        gpu_memory_utilization=0.5,
        enforce_eager=True,
        ec_transfer_config=ec_transfer_config,
    )

    try:
        _latency_test(llm)
        _accuracy_test(llm)
    finally:
        del llm


@pytest.mark.parametrize(
    "connector, video_limit", [("ECCPUConnector", 1), ("ECTieringConnector", 0)]
)
def test_embeds_of_unloaded_encoder_skip_ec_save(
    vllm_runner, connector: str, video_limit: int
) -> None:
    """A modality limited to 0 items still takes embeddings, which have no
    encoder output to save."""
    with vllm_runner(
        "Qwen/Qwen3-VL-2B-Instruct",
        load_format="dummy",
        hf_overrides={
            "text_config": {"num_hidden_layers": 2},
            "vision_config": {"depth": 1, "deepstack_visual_indexes": []},
        },
        max_model_len=1024,
        enforce_eager=True,
        disable_log_stats=False,
        limit_mm_per_prompt={"image": 0, "video": video_limit},
        ec_transfer_config=ECTransferConfig(
            ec_connector=connector,
            ec_role="ec_both",
            ec_connector_extra_config={"ec_cpu_bytes": EC_CPU_BYTES},
        ),
    ) as runner:
        llm = runner.llm
        vision_config = llm.model_config.hf_config.vision_config
        image = {
            "image_embeds": torch.zeros(4, vision_config.out_hidden_size),
            "image_grid_thw": torch.tensor([[1, 4, 4]]),
        }
        [result] = llm.generate(
            {
                "prompt": "<|vision_start|><|image_pad|><|vision_end|>",
                "multi_modal_data": {"image": image},
            },
            SamplingParams(temperature=0, max_tokens=4, ignore_eos=True),
            use_tqdm=False,
        )
        assert len(result.outputs[0].token_ids) == 4
        saved = [m for m in llm.get_metrics() if m.name == "vllm:ec_cpu_save_bytes"]
        assert sum(m.value for m in saved) == 0


@pytest.mark.parametrize("connector", ["ECCPUConnector", "ECTieringConnector"])
def test_mixed_prompt_embeds_skip_ec_save(vllm_runner, connector: str) -> None:
    """Only the image is saved, both on first use and on a GPU cache hit."""
    with vllm_runner(
        MODEL,
        enforce_eager=True,
        enable_prefix_caching=False,
        enable_prompt_embeds=True,
        disable_log_stats=False,
        gpu_memory_utilization=0.5,
        ec_transfer_config=ECTransferConfig(
            ec_connector=connector,
            ec_role="ec_both",
            ec_connector_extra_config={"ec_cpu_bytes": EC_CPU_BYTES},
        ),
    ) as runner:
        llm = runner.llm
        config = llm.model_config
        embeds = torch.zeros(3, config.get_hidden_size(), dtype=config.dtype)
        url = encode_image_url(Image.new("RGB", (224, 224), "red"))
        content = [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "prompt_embeds", "data": tensor2base64(embeds)},
        ]
        messages = [{"role": "user", "content": content}]
        params = SamplingParams(temperature=0, max_tokens=4)
        for _ in range(2):
            [result] = llm.chat(messages, params, use_tqdm=False)
            assert result.outputs[0].token_ids

        assert result.prompt_token_ids is not None
        image_tokens = result.prompt_token_ids.count(config.hf_config.image_token_id)
        assert image_tokens > 0
        [saved] = [m for m in llm.get_metrics() if m.name == "vllm:ec_cpu_save_bytes"]
        assert isinstance(saved, Counter)
        assert saved.value == image_tokens * embeds[0].nbytes
