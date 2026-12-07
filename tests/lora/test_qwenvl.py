# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass

import pytest
from PIL import Image, ImageDraw, ImageFont

import vllm
from tests.conftest import VllmRunner
from tests.utils import multi_gpu_test
from vllm.assets.image import ImageAsset
from vllm.lora.request import LoRARequest
from vllm.platforms import current_platform
from vllm.sampling_params import BeamSearchParams


@dataclass(slots=True)
class TestConfig:
    model_path: str
    lora_path: str
    max_num_seqs: int = 2
    max_loras: int = 2
    max_lora_rank: int = 32
    enable_tower_connector_lora: bool = False
    max_model_len: int = 8192
    gpu_memory_utilization: float = 0.85
    mm_processor_kwargs: dict[str, object] | None = None
    mm_processor_cache_gb: float = 4

    def __post_init__(self):
        if self.mm_processor_kwargs is None:
            self.mm_processor_kwargs = {
                "size": {
                    "shortest_edge": 28 * 28,
                    "longest_edge": 1280 * 28 * 28,
                }
            }


class Qwen2VLTester:
    """Test helper for Qwen2 VL models with LoRA."""

    PROMPT_TEMPLATE = (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>"
        "\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
        "What is in the image?<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    def __init__(self, config: TestConfig):
        self.config = config
        self._runner = VllmRunner(
            model_name=config.model_path,
            max_num_seqs=config.max_num_seqs,
            enable_lora=True,
            max_loras=config.max_loras,
            max_lora_rank=config.max_lora_rank,
            enable_tower_connector_lora=config.enable_tower_connector_lora,
            gpu_memory_utilization=config.gpu_memory_utilization,
            mm_processor_kwargs=config.mm_processor_kwargs,
            mm_processor_cache_gb=config.mm_processor_cache_gb,
            max_model_len=config.max_model_len,
        )

    @property
    def llm(self) -> vllm.LLM:
        return self._runner.get_llm()

    def __enter__(self) -> "Qwen2VLTester":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self._runner.__exit__(exc_type, exc_value, traceback)

    def run_test(
        self,
        images: list[ImageAsset],
        expected_outputs: list[str],
        lora_id: int | None = None,
        lora_name: str | None = None,
        temperature: float = 0,
        max_tokens: int = 5,
    ):
        sampling_params = vllm.SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
        )
        inputs = [
            {
                "prompt": self.PROMPT_TEMPLATE,
                "multi_modal_data": {"image": asset.pil_image},
            }
            for asset in images
        ]

        lora_request = LoRARequest(
            lora_name if lora_name else str(lora_id), lora_id, self.config.lora_path
        )
        outputs = self.llm.generate(inputs, sampling_params, lora_request=lora_request)
        generated_texts = [output.outputs[0].text.strip() for output in outputs]
        # Validate outputs
        for generated, expected in zip(generated_texts, expected_outputs):
            assert expected.startswith(generated), (
                f"Generated text {generated} doesn't match expected pattern {expected}"
            )

    def run_beam_search_test(
        self,
        images: list[ImageAsset],
        expected_outputs: list[list[str]],
        lora_id: int | None = None,
        temperature: float = 0,
        beam_width: int = 2,
        max_tokens: int = 5,
    ):
        beam_search_params = BeamSearchParams(
            beam_width=beam_width, max_tokens=max_tokens, temperature=temperature
        )

        inputs = [
            {
                "prompt": self.PROMPT_TEMPLATE,
                "multi_modal_data": {"image": asset.pil_image},
            }
            for asset in images
        ]

        lora_request = LoRARequest(str(lora_id), lora_id, self.config.lora_path)
        outputs = self.llm.beam_search(
            inputs, beam_search_params, lora_request=lora_request
        )

        for output_obj, expected_texts in zip(outputs, expected_outputs):
            output_texts = [seq.text for seq in output_obj.sequences]

            for output_text, expected_text in zip(output_texts, expected_texts):
                # NOTE beam search .text contains the whole text including inputs
                assert output_text is not None
                assert output_text.endswith(expected_text), (
                    f"Generated {output_text} does not match expected {expected_text}"
                )


TEST_IMAGES = [
    ImageAsset("stop_sign"),
    ImageAsset("cherry_blossom"),
]

EXPECTED_OUTPUTS = [
    "A red stop sign stands prominently in the foreground, with a traditional Chinese gate and a black SUV in the background, illustrating a blend of modern and cultural elements.",  # noqa: E501
    "A majestic skyscraper stands tall, partially obscured by a vibrant canopy of cherry blossoms, against a clear blue sky.",  # noqa: E501
]

EXPECTED_OUTPUTS_LANGUAGE = [
    (
        "A stop sign is shown in an Asian city, with buildings and a car in the "
        "background."
    ),
    "The Tokyo Skytree can be seen behind the pink blossoms of the cherry trees.",
]

EXPECTED_OUTPUTS_VISION = [
    "A stop sign in front of oriental buildings.",
    "A tree with pink flowers in front of it and a blue sky behind the flowers.",
]

EXPECTED_OUTPUTS_VISION_NO_CONNECTOR = [
    "A stop sign is located on the street of a Chinese neighborhood.",
    "A closeup shot of the Tokyo Skytree with pink flowers in the foreground.",
]

EXPECTED_BEAM_SEARCH_OUTPUTS = [
    [
        "A majestic skyscraper stands",
        "A majestic tower stands tall",
    ],
]

QWEN2VL_MODEL_PATH = "Qwen/Qwen2-VL-2B-Instruct"
QWEN25VL_MODEL_PATH = "Qwen/Qwen2.5-VL-3B-Instruct"
QWEN3VL_MODEL_PATH = "Qwen/Qwen3-VL-4B-Instruct"


def _enable_deterministic_lora_shrink(monkeypatch: pytest.MonkeyPatch) -> None:
    # These tests assert exact greedy outputs. Force the Triton LoRA shrink
    # kernel to use SPLIT_K=1 so it stores the complete reduction directly
    # instead of accumulating split-K partial results with atomic_add. This
    # targets reduction determinism, not full batch invariance.
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    # The kernel configuration reads VLLM_BATCH_INVARIANT at import time.
    # Spawn the engine process so it observes this setting even if the LoRA
    # Triton utilities were already imported during test collection.
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


def test_qwen2vl_lora(qwen2vl_lora_files):
    """Test Qwen 2.0 VL model with LoRA."""
    config = TestConfig(model_path=QWEN2VL_MODEL_PATH, lora_path=qwen2vl_lora_files)
    with Qwen2VLTester(config) as tester:
        # Test with different LoRA IDs
        for lora_id in [1, 2]:
            tester.run_test(
                TEST_IMAGES, expected_outputs=EXPECTED_OUTPUTS, lora_id=lora_id
            )


def test_qwen2vl_lora_beam_search(qwen2vl_lora_files):
    """Test Qwen 2.0 VL model with LoRA through beam search."""
    config = TestConfig(model_path=QWEN2VL_MODEL_PATH, lora_path=qwen2vl_lora_files)
    with Qwen2VLTester(config) as tester:
        # Test with different LoRA IDs
        for lora_id in [1, 2]:
            # NOTE currently, we only test cherry blossom since stop sign
            # output is slightly different for v1; - the root cause is likely
            # independent of the intent of this test, which is to ensure beam
            # search passes through lora through correctly.
            tester.run_beam_search_test(
                [ImageAsset("cherry_blossom")],
                expected_outputs=EXPECTED_BEAM_SEARCH_OUTPUTS,
                lora_id=lora_id,
            )


@pytest.mark.skipif(
    current_platform.is_cuda_alike(), reason="Skipping to avoid redundant model tests"
)
def test_qwen25vl_lora(qwen25vl_lora_files):
    """Test Qwen 2.5 VL model with LoRA."""
    config = TestConfig(model_path=QWEN25VL_MODEL_PATH, lora_path=qwen25vl_lora_files)
    with Qwen2VLTester(config) as tester:
        # Test with different LoRA IDs
        for lora_id in [1, 2]:
            tester.run_test(
                TEST_IMAGES, expected_outputs=EXPECTED_OUTPUTS, lora_id=lora_id
            )


@pytest.mark.skipif(
    current_platform.is_cuda_alike(), reason="Skipping to avoid redundant model tests"
)
def test_qwen25vl_vision_lora(qwen25vl_vision_lora_files):
    config = TestConfig(
        model_path=QWEN25VL_MODEL_PATH,
        lora_path=qwen25vl_vision_lora_files,
        # Currently, tower_connector_lora is incompatible with
        # the multi-modal processor cache.
        # TODO: Remove this restriction
        mm_processor_cache_gb=0,
        enable_tower_connector_lora=True,
    )
    with Qwen2VLTester(config) as tester:
        for lora_id in [1, 2]:
            tester.run_test(
                TEST_IMAGES,
                expected_outputs=EXPECTED_OUTPUTS,
                lora_id=lora_id,
            )


def test_qwen3vl_vision_lora(
    qwen3vl_vision_lora_files,
    monkeypatch: pytest.MonkeyPatch,
):
    _enable_deterministic_lora_shrink(monkeypatch)

    config = TestConfig(
        model_path=QWEN3VL_MODEL_PATH,
        lora_path=qwen3vl_vision_lora_files,
        # Currently, tower_connector_lora is incompatible with
        # the multi-modal processor cache.
        # TODO: Remove this restriction
        mm_processor_cache_gb=0,
        enable_tower_connector_lora=True,
    )
    with Qwen2VLTester(config) as tester:
        for lora_id in [1, 2]:
            tester.run_test(
                TEST_IMAGES,
                expected_outputs=EXPECTED_OUTPUTS,
                lora_id=lora_id,
            )


@multi_gpu_test(num_gpus=2)
def test_qwen3vl_image_dp_mixed_lora(
    qwen3vl_vision_lora_files, monkeypatch: pytest.MonkeyPatch
):
    """Each rank of a DP-sharded encoder maps its local items to their LoRAs."""
    _enable_deterministic_lora_shrink(monkeypatch)
    images = []
    # Distinct sizes so the load balancer places the LoRA image on another rank.
    for size, word, color in (
        (320, "SMALL", "lightblue"),
        (560, "LARGE", "gold"),
        (448, "MID", "lightgreen"),
    ):
        image = Image.new("RGB", (size, size), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((size // 8, size // 8, size * 7 // 8, size * 7 // 8), fill=color)
        draw.text(
            (size // 5, size // 3),
            word,
            font=ImageFont.load_default(size=52),
            fill="black",
        )
        images.append(image)

    prompt = Qwen2VLTester.PROMPT_TEMPLATE.replace(
        "What is in the image?", "Describe this image in one phrase."
    )
    adapter = LoRARequest("qwen-vision", 1, qwen3vl_vision_lora_files)
    adapters = [None, adapter, None]
    with VllmRunner(
        QWEN3VL_MODEL_PATH,
        tensor_parallel_size=2,
        mm_encoder_tp_mode="data",
        limit_mm_per_prompt={"image": 1, "video": 0},
        enable_lora=True,
        enable_tower_connector_lora=True,
        fully_sharded_loras=True,
        max_loras=2,
        max_lora_rank=32,
        max_model_len=2048,
        max_num_seqs=3,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.3,
        enable_prefix_caching=False,
        mm_processor_cache_gb=0,
        enforce_eager=True,
        enable_flashinfer_autotune=False,
    ) as runner:
        config = runner.llm.llm_engine.model_config.get_multimodal_config()
        assert config.mm_encoder_tp_mode == "data"

        def generate(images, lora_requests):
            return runner.generate_greedy_logprobs(
                [prompt] * len(images),
                4,
                20,
                images=images,
                lora_request=lora_requests,
                use_tqdm=False,
            )

        mixed = generate(images, adapters)
        references = [
            generate([image], [request])[0]
            for image, request in zip(images, adapters, strict=True)
        ]
        [base] = generate([images[1]], [None])

    # The adapter changes the output, so a misrouted mapping would be visible.
    assert base[0] != references[1][0]
    for output, reference in zip(mixed, references, strict=True):
        assert output[:2] == reference[:2]
        assert [{t: lp.logprob for t, lp in step.items()} for step in output[2]] == [
            {t: lp.logprob for t, lp in step.items()} for step in reference[2]
        ]


def test_qwen2vl_multiple_lora_types(
    qwen2vl_language_lora_files,
    qwen2vl_vision_tower_connector_lora_files,
    qwen2vl_vision_tower_lora_files,
    monkeypatch: pytest.MonkeyPatch,
):
    """Test multiple LoRA adapter types (language, vision tower + connector,
    vision tower only) using the same LLM instance to verify mm_encoder_cache
    behavior with different LoRA requests.

    By reusing the same LLM instance across different LoRA requests, we ensure that
    the multimodal encoder cache correctly manages state transitions between
    language-only and vision-enabled LoRA adapters.
    """
    _enable_deterministic_lora_shrink(monkeypatch)

    config = TestConfig(
        model_path=QWEN2VL_MODEL_PATH,
        # We'll override the lora_path for each specific test, but need to provide
        # an initial path for initialization
        lora_path=qwen2vl_language_lora_files,
        # Currently, tower_connector_lora is incompatible with
        # the multi-modal processor cache.
        # TODO: Remove this restriction
        mm_processor_cache_gb=0,
        enable_tower_connector_lora=True,
    )
    with Qwen2VLTester(config) as tester:
        # Test 1: Language-only LoRA adapter
        tester.config.lora_path = qwen2vl_language_lora_files
        for lora_id in [1, 2]:
            tester.run_test(
                TEST_IMAGES,
                expected_outputs=EXPECTED_OUTPUTS_LANGUAGE,
                lora_id=lora_id,
                lora_name="language_only",
            )

        # Test 2: Vision tower + connector LoRA adapter
        tester.config.lora_path = qwen2vl_vision_tower_connector_lora_files
        for lora_id in [3, 4]:
            tester.run_test(
                TEST_IMAGES,
                expected_outputs=EXPECTED_OUTPUTS_VISION,
                lora_id=lora_id,
                lora_name="vision_tower_connector",
            )

        # Test 3: Vision tower only LoRA adapter (no connector)
        tester.config.lora_path = qwen2vl_vision_tower_lora_files
        for lora_id in [5, 6]:
            tester.run_test(
                TEST_IMAGES,
                expected_outputs=EXPECTED_OUTPUTS_VISION_NO_CONNECTOR,
                lora_id=lora_id,
                lora_name="vision_tower",
            )
