# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4 / V4.1 VL processing helpers."""

import copy
import io
import json
import threading
from typing import cast

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import DeepseekV4Config

from tests.models.utils import build_model_context
from vllm.config import VllmConfig
from vllm.distributed.ec_transfer.ec_connector.utils import (
    PlaceholderMetadataResolver,
    collect_ec_item_metadata,
)
from vllm.models.deepseek_v4.common.mm_preprocess import (
    IMAGE_PLACEHOLDER as V4_IMAGE_PLACEHOLDER,
)
from vllm.models.deepseek_v4.common.mm_preprocess import (
    DeepseekV4VLProcessingInfo,
    DeepseekV4VLProcessor,
    build_image_block_pad_free,
)
from vllm.models.deepseek_v4.common.vision import DeepseekV4ViT
from vllm.models.deepseek_v41.common.mm_preprocess import (
    IMAGE_PLACEHOLDER as V41_IMAGE_PLACEHOLDER,
)
from vllm.models.deepseek_v41.common.mm_preprocess import (
    DeepseekV4VLProcessor as V41Processor,
)
from vllm.models.deepseek_v41.common.mm_preprocess import (
    image_token_types,
    num_image_tokens,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.platforms import current_platform
from vllm.renderers.deepseek_v4 import DeepseekV41Renderer
from vllm.renderers.inputs import DecoderOnlyDictPrompt
from vllm.renderers.params import ChatParams
from vllm.tokenizers.deepseek_v41 import get_deepseek_v41_tokenizer
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

# Vision fields of deepseek-ai/DeepSeek-V4-Flash-Vision-Exp
VISION_CONFIG = dict(
    vision_n_layers=24,
    vision_dim=1024,
    vision_n_heads=16,
    vision_inter_dim=2816,
    vision_patch_size=14,
    vision_rope_theta=10000.0,
    vision_downsample_ratio=3,
    vision_max_n_token=384,
    vision_min_pixels=147456,
    vision_max_wh_ratio=8,
)


class _ConfigCtx:
    def __init__(self, config: DeepseekV4Config) -> None:
        self._config = config

    def get_hf_config(self, *args, **kwargs):
        return self._config


def _feature_counts(
    processor: DeepseekV4VLProcessor, width: int, height: int
) -> tuple[int, int]:
    out = processor(images=[Image.new("RGB", (width, height))])
    n_llm_h, n_llm_w = out["llm_grid"][0].tolist()
    types, _ = build_image_block_pad_free(n_llm_h, n_llm_w)
    return len(types), out["patches"].shape[0]


def test_get_image_size_with_most_features_beats_wide_real_image():
    """Dummy size must maximize tokens/patches within the budget (#59271).

    A square under-counts because each aligner row pays an IMAGE_NEW_LINE.
    """
    config = DeepseekV4Config(**VISION_CONFIG)
    info = DeepseekV4VLProcessingInfo(_ConfigCtx(config))
    processor = DeepseekV4VLProcessor(config)

    dummy = info.get_image_size_with_most_features()
    dummy_features = _feature_counts(processor, dummy.width, dummy.height)
    wide_features = _feature_counts(processor, 1932, 336)

    assert dummy == (1932, 336)
    assert wide_features <= dummy_features


def test_get_image_size_with_most_features_respects_max_wh_ratio():
    config = DeepseekV4Config(**VISION_CONFIG)
    info = DeepseekV4VLProcessingInfo(_ConfigCtx(config))
    dummy = info.get_image_size_with_most_features()
    assert dummy.width / dummy.height <= config.vision_max_wh_ratio


@pytest.mark.parametrize("sizes", [[(224, 224)], [(336, 560), (840, 224), (336, 560)]])
def test_v41_image_metadata_only_roundtrip(sizes, monkeypatch):
    """EC metadata preserves image spans without running image preprocessing."""
    ctx = build_model_context(
        "deepseek-ai/DeepSeek-V4.1-Flash",
        limit_mm_per_prompt={"image": len(sizes)},
    )
    mm_config = ctx.model_config.multimodal_config
    mm_config.enable_mm_embeds = True
    mm_config.allow_missing_mm_embeddings = True
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    images = [Image.new("RGB", size) for size in sizes]
    prompt = processor.dummy_inputs.get_dummy_text({"image": len(images)})
    raw = processor(
        prompt,
        mm_items=processor.info.parse_mm_data({"image": images}),
        hf_processor_mm_kwargs={},
    )
    features = [
        MultiModalFeatureSpec(
            data=item,
            modality="image",
            identifier=raw["mm_hashes"]["image"][index],
            mm_position=position,
        )
        for index, (item, position) in enumerate(
            zip(raw["mm_kwargs"]["image"], raw["mm_placeholders"]["image"])
        )
    ]
    published = collect_ec_item_metadata(
        features, PlaceholderMetadataResolver(ctx.model_config)
    )
    metadata = json.loads(
        json.dumps([published[feature.identifier]["metadata"] for feature in features])
    )
    assert all(set(item) == {"llm_grid"} for item in metadata)
    renderer = DeepseekV41Renderer.__new__(DeepseekV41Renderer)
    renderer.model_config = ctx.model_config
    renderer.mm_processor = processor
    renderer.tokenizer = get_deepseek_v41_tokenizer(processor.info.get_tokenizer())
    _, rendered = renderer.render_messages(
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_embeds", "image_embeds": item, "uuid": str(i)}
                    for i, item in enumerate(metadata)
                ],
            }
        ],
        ChatParams(chat_template_kwargs={"thinking": False, "tokenize": False}),
    )
    prompt_data = cast(DecoderOnlyDictPrompt, rendered)
    assert prompt_data["multi_modal_uuids"]["image"] == [
        str(i) for i in range(len(sizes))
    ]
    mm_data = prompt_data["multi_modal_data"]
    assert mm_data is not None
    image_data = mm_data["image"]
    assert isinstance(image_data, dict)

    def unexpected_preprocessing(*args, **kwargs):
        pytest.fail("The EC consumer must not preprocess images")

    monkeypatch.setattr(processor, "_call_hf_processor", unexpected_preprocessing)
    remote = processor(
        prompt,
        mm_items=processor.info.parse_mm_data({"image": image_data}),
        hf_processor_mm_kwargs={},
    )
    assert remote["prompt_token_ids"] == raw["prompt_token_ids"]
    assert remote["mm_placeholders"] == raw["mm_placeholders"]
    remote_data = remote["mm_kwargs"].get_data()
    assert set(remote_data) == {"llm_grid"}
    assert torch.equal(remote_data["llm_grid"], raw["mm_kwargs"].get_data()["llm_grid"])

    mm_config.allow_missing_mm_embeddings = False
    ordinary_processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    with pytest.raises(ValueError, match="should contain the fields"):
        ordinary_processor.info.parse_mm_data({"image": image_data})

    from vllm.models.deepseek_v41 import DeepseekV41ForCausalLM

    assert DeepseekV41ForCausalLM.get_placeholder_str(
        "image_embeds", 0
    ) == DeepseekV41ForCausalLM.get_placeholder_str("image", 0)
    lengths = [position.length for position in raw["mm_placeholders"]["image"]]
    embeddings = torch.randn(sum(lengths), ctx.model_config.hf_config.hidden_size)
    supplied = ordinary_processor(
        prompt,
        mm_items=ordinary_processor.info.parse_mm_data(
            {"image": {**image_data, "image_embeds": embeddings}}
        ),
        hf_processor_mm_kwargs={},
    )
    model = DeepseekV41ForCausalLM.__new__(
        DeepseekV41ForCausalLM  # type: ignore[type-abstract]
    )
    outputs = model.embed_multimodal(**supplied["mm_kwargs"].get_data())
    assert supplied["prompt_token_ids"] == raw["prompt_token_ids"]
    assert [len(output) for output in outputs] == lengths
    assert torch.equal(torch.cat(outputs), embeddings)


def test_v41_renderer_keeps_metadata_when_image_order_is_unchanged():
    """Unchanged image order must not require parsing or rebuilding metadata."""
    renderer = DeepseekV41Renderer.__new__(DeepseekV41Renderer)
    image_data = {"llm_grid": torch.tensor([[2, 3], [3, 2]])}
    image_uuids = ["first", "second"]
    prompt = cast(
        DecoderOnlyDictPrompt,
        renderer._build_prompt(
            ("prompt", [0, 1]), {"image": image_data}, {"image": image_uuids}
        ),
    )
    mm_data = prompt["multi_modal_data"]
    assert mm_data is not None
    assert mm_data["image"] is image_data
    assert prompt["multi_modal_uuids"]["image"] is image_uuids


@pytest.mark.parametrize(
    "image_order", [[2, 1, 0], [0, 2]], ids=["reversed", "dropped"]
)
@pytest.mark.parametrize(
    "with_embeddings", [False, True], ids=["metadata", "embeddings"]
)
def test_v41_renderer_keeps_reordered_image_data_aligned(image_order, with_embeddings):
    """Reordering images must keep their grids, UUIDs and embedding slices aligned."""
    ctx = build_model_context(
        "deepseek-ai/DeepSeek-V4.1-Flash", limit_mm_per_prompt={"image": 3}
    )
    config = VllmConfig(model_config=ctx.model_config)
    mm_config = ctx.model_config.multimodal_config
    assert mm_config is not None
    mm_config.enable_mm_embeds = True
    mm_config.allow_missing_mm_embeddings = not with_embeddings
    renderer = DeepseekV41Renderer(
        config, get_deepseek_v41_tokenizer(ctx.get_tokenizer())
    )
    try:
        grids = torch.tensor([[2, 3], [3, 2], [1, 4]])
        image_data = {"llm_grid": grids}
        lengths = [num_image_tokens(h, w) for h, w in grids.tolist()]
        embeddings = torch.arange(
            sum(lengths) * ctx.model_config.hf_config.hidden_size, dtype=torch.float32
        ).reshape(sum(lengths), -1)
        if with_embeddings:
            image_data["image_embeds"] = embeddings
        uuids = ["first", "second", "third"]
        prompt = cast(
            DecoderOnlyDictPrompt,
            renderer._build_prompt(
                ("prompt", image_order), {"image": image_data}, {"image": uuids}
            ),
        )
        mm_data = prompt["multi_modal_data"]
        assert mm_data is not None
        reordered = mm_data["image"]
        assert isinstance(reordered, dict)
        assert set(reordered) == set(image_data)
        assert torch.equal(reordered["llm_grid"], grids[image_order])
        assert prompt["multi_modal_uuids"]["image"] == [uuids[i] for i in image_order]
        if with_embeddings:
            slices = embeddings.split(lengths)
            assert torch.equal(
                reordered["image_embeds"], torch.cat([slices[i] for i in image_order])
            )
    finally:
        renderer.shutdown()


@pytest.mark.usefixtures("dist_init")
@pytest.mark.parametrize(
    ("model_id", "placeholder"),
    [
        pytest.param(
            "deepseek-ai/DeepSeek-V4-Flash-Vision-Exp",
            V4_IMAGE_PLACEHOLDER,
            marks=pytest.mark.skipif(
                not (current_platform.is_cuda() or current_platform.is_rocm()),
                reason="DeepSeek-V4 vision is only supported on CUDA/ROCm",
            ),
        ),
        ("deepseek-ai/DeepSeek-V4.1-Flash", V41_IMAGE_PLACEHOLDER),
    ],
)
def test_mm_device_do_normalize(model_id: str, placeholder: str):
    """On-device normalization must match the CPU processor output.

    Uses the ViT's own `enable_mm_device_normalize` since DeepSeek-V4 has
    no HF image processor config for `build_mm_input_norm` to read.
    """
    device = current_platform.device_type
    ctx = build_model_context(model_id, limit_mm_per_prompt={"image": 2})
    mm_config = ctx.model_config.multimodal_config
    assert mm_config.mm_device_do_normalize

    mm_config.mm_device_do_normalize = False
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    rng = np.random.default_rng(0)
    images = [
        Image.fromarray(rng.integers(0, 256, (310, 470, 3), dtype=np.uint8)),
        Image.fromarray(rng.integers(0, 256, (480, 320, 3), dtype=np.uint8)),
    ]
    prompt = placeholder * len(images)
    mm_items = processor.info.parse_mm_data({"image": images})

    normalized_inputs = processor(prompt, mm_items=mm_items)
    normalized = normalized_inputs["mm_kwargs"].get_data()["patches"]
    assert isinstance(normalized, torch.Tensor)

    mm_config.mm_device_do_normalize = True
    raw_inputs = processor(prompt, mm_items=mm_items)
    raw = raw_inputs["mm_kwargs"].get_data()["patches"]
    assert isinstance(raw, torch.Tensor)
    assert raw.dtype == torch.uint8

    vision_config = copy.deepcopy(ctx.model_config.hf_config)
    vision_config.vision_n_layers = 0
    vision = DeepseekV4ViT(vision_config)
    vision.enable_mm_device_normalize()
    input_norm = vision.patch_embed.input_norm.to(device)

    output = input_norm(raw.flatten(1).to(device), normalized.dtype)
    torch.testing.assert_close(
        output, normalized.flatten(1).to(device), rtol=1.6e-2, atol=1e-5
    )


class TestDeepseekV41ParallelImagePreprocess:
    """DeepSeek-V4.1 parallel per-image preprocessing must match serial output."""

    THREADS_ENV = "VLLM_MEDIA_LOADING_THREAD_COUNT"
    POOL_THREAD_PREFIX = "dsv41-image-preprocess"
    IMAGE_SIZES = [
        (1700, 1890),  # downscaled
        (2480, 3508),
        (3508, 2480),
        (4000, 1000),
        (23, 2600),  # upscaled, narrow
        (1218, 1344),  # patch-grid aligned
        (1024, 768),
        (800, 600),
        (640, 480),
        (300, 200),  # upscaled
        (97, 131),
        (1, 1),
    ]

    @classmethod
    def _processor(cls, normalize: bool = False) -> V41Processor:
        return V41Processor(
            DeepseekV41Config(), do_rescale=normalize, do_normalize=normalize
        )

    @classmethod
    def _noise_images(cls) -> list[Image.Image]:
        rng = np.random.default_rng(0)
        return [
            Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
            for w, h in cls.IMAGE_SIZES
        ]

    @staticmethod
    def _serial_output(
        processor: V41Processor, images: list
    ) -> dict[str, torch.Tensor]:
        patches_list, vit_grid, llm_grid, types_list = [], [], [], []
        for image in images:
            patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = processor.image_processor(
                image,
                do_rescale=processor.do_rescale,
                do_normalize=processor.do_normalize,
            )
            patches_list.append(patches)
            vit_grid.append((n_vit_h, n_vit_w))
            llm_grid.append((n_llm_h, n_llm_w))
            types_list.append(image_token_types(n_llm_h, n_llm_w))
        return {
            "patches": torch.cat(patches_list),
            "vit_grid": torch.tensor(vit_grid, dtype=torch.int64),
            "llm_grid": torch.tensor(llm_grid, dtype=torch.int64),
            "types": torch.cat(types_list),
        }

    @staticmethod
    def _assert_same_output(actual, expected: dict[str, torch.Tensor]) -> None:
        assert set(actual.keys()) == set(expected)
        for name, tensor in expected.items():
            assert actual[name].dtype == tensor.dtype, name
            assert torch.equal(actual[name], tensor), name

    @staticmethod
    def _record_threads(processor: V41Processor) -> list[str]:
        thread_names: list[str] = []
        orig = processor.image_processor

        def wrapped(image, **kwargs):
            thread_names.append(threading.current_thread().name)
            return orig(image, **kwargs)

        processor.image_processor = wrapped  # type: ignore[assignment]
        return thread_names

    @pytest.mark.parametrize("normalize", [False, True], ids=["uint8", "bf16"])
    def test_pool_output_equals_serial_output(
        self, monkeypatch: pytest.MonkeyPatch, normalize: bool
    ):
        monkeypatch.delenv(self.THREADS_ENV, raising=False)
        processor = self._processor(normalize)
        images = self._noise_images()
        expected = self._serial_output(processor, images)
        thread_names = self._record_threads(processor)

        actual = processor(images=images)

        self._assert_same_output(actual, expected)
        assert len(thread_names) == len(images)
        assert all(name.startswith(self.POOL_THREAD_PREFIX) for name in thread_names)

    def test_serial_fallback_for_one_thread_or_single_image(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        caller = threading.current_thread().name
        images = self._noise_images()

        monkeypatch.setenv(self.THREADS_ENV, "1")
        proc_serial = self._processor()
        expected = self._serial_output(proc_serial, images)
        names_serial = self._record_threads(proc_serial)
        self._assert_same_output(proc_serial(images=images), expected)
        assert names_serial == [caller] * len(images)

        monkeypatch.delenv(self.THREADS_ENV, raising=False)
        proc_one = self._processor()
        expected_one = self._serial_output(proc_one, images[:1])
        names_one = self._record_threads(proc_one)
        self._assert_same_output(proc_one(images=images[:1]), expected_one)
        assert names_one == [caller]

    def test_lazy_shared_pil_and_numpy_inputs(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv(self.THREADS_ENV, raising=False)
        processor = self._processor()

        buf = io.BytesIO()
        self._noise_images()[5].save(buf, "PNG")
        expected_pil = self._serial_output(
            processor, [Image.open(io.BytesIO(buf.getvalue()))] * 8
        )
        lazy = Image.open(io.BytesIO(buf.getvalue()))
        self._assert_same_output(processor(images=[lazy] * 8), expected_pil)

        rng = np.random.default_rng(1)
        arrays = [rng.integers(0, 256, (240, 320, 3), dtype=np.uint8) for _ in range(4)]
        expected_np = self._serial_output(processor, arrays)
        self._assert_same_output(processor(images=arrays), expected_np)

    @pytest.mark.parametrize("num_threads", ["1", "8"], ids=["serial", "pool"])
    def test_broken_image_raises_and_leaves_pool_usable(
        self, monkeypatch: pytest.MonkeyPatch, num_threads: str
    ):
        monkeypatch.setenv(self.THREADS_ENV, num_threads)
        processor = self._processor()

        buf = io.BytesIO()
        Image.new("RGB", (640, 480), (9, 9, 9)).save(buf, "PNG")
        truncated = Image.open(io.BytesIO(buf.getvalue()[: len(buf.getvalue()) // 2]))
        images = self._noise_images()[6:10]
        images.insert(2, truncated)
        with pytest.raises(OSError):
            processor(images=images)

        unconvertible = Image.new("La", (300, 200))
        images2 = self._noise_images()[6:10]
        images2.insert(2, unconvertible)
        with pytest.raises(ValueError):
            processor(images=images2)

        good = self._noise_images()[6:10]
        self._assert_same_output(
            processor(images=good), self._serial_output(processor, good)
        )
