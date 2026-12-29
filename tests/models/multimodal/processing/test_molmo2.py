# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import deepcopy
from types import SimpleNamespace
from typing import Any, cast

import httpx
import numpy as np
import pytest
import torch
from PIL import Image

import vllm.model_executor.layers.linear as linear_mod
import vllm.model_executor.models.molmo2 as molmo2_mod
import vllm.model_executor.parameter as param_mod
from tests.utils import RemoteLaunchRenderServer
from vllm import envs
from vllm.config.multimodal import MultiModalDummyOptions, VideoDummyOptions
from vllm.exceptions import VLLMValidationError
from vllm.model_executor.models.molmo2 import (
    ImagePoolingAttention,
    Molmo2DummyInputsBuilder,
    Molmo2ForConditionalGeneration,
    Molmo2VisionBackbone,
    build_flat_image_bool_length,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.multimodal.utils import encode_image_url

from ...utils import build_model_context

pytestmark = pytest.mark.skip_global_cleanup


def test_build_flat_image_bool_length_matches_molmoweb_processor_tokens():
    hf_config = SimpleNamespace(
        image_patch_id=151938,
        low_res_image_start_token_id=151940,
        image_start_token_id=151936,
        image_col_id=151939,
        image_end_token_id=151937,
    )
    image_grids = torch.tensor([[14, 14, 14, 23]], dtype=torch.long)

    image_tokens, num_image_tokens = build_flat_image_bool_length(
        image_grids,
        hf_config,
        image_use_col_tokens=True,
        use_single_crop_col_tokens=None,
        use_single_crop_start_token=False,
    )

    assert num_image_tokens.tolist() == [550]
    assert len(image_tokens) == 550
    assert image_tokens[0].item() == hf_config.image_start_token_id
    assert (image_tokens == hf_config.image_col_id).sum().item() == 28


def test_build_flat_image_bool_length_respects_disabled_col_tokens():
    hf_config = SimpleNamespace(
        image_patch_id=151938,
        low_res_image_start_token_id=151940,
        image_start_token_id=151936,
        image_col_id=151939,
        image_end_token_id=151937,
    )
    image_grids = torch.tensor([[2, 3, 5, 7]], dtype=torch.long)

    image_tokens, num_image_tokens = build_flat_image_bool_length(
        image_grids,
        hf_config,
        image_use_col_tokens=False,
        use_single_crop_col_tokens=False,
        use_single_crop_start_token=True,
    )

    assert num_image_tokens.tolist() == [45]
    assert len(image_tokens) == 45
    assert image_tokens[0].item() == hf_config.low_res_image_start_token_id
    assert (image_tokens == hf_config.image_col_id).sum().item() == 0


@pytest.mark.parametrize(
    ("num_frames_override", "expected_frames"),
    [(1, 2), (2, 2), (3, 3)],
)
def test_dummy_video_num_frames_override_honors_min_of_two(
    num_frames_override, expected_frames
):
    """A `num_frames` override below 2 must be ignored (the model needs at
    least 2 frames), matching the "cannot be less than 2, will be ignored"
    warning."""
    builder = object.__new__(Molmo2DummyInputsBuilder)
    builder.info = SimpleNamespace(
        get_hf_processor=lambda: SimpleNamespace(
            video_processor=SimpleNamespace(size={"width": 64, "height": 64})
        ),
        get_num_frames_with_most_features=lambda seq_len, num_videos: 16,
        get_image_size_with_most_features=lambda: (64, 64),
    )

    data = builder.get_dummy_mm_data(
        seq_len=128,
        mm_counts={"image": 0, "video": 1},
        mm_options=MultiModalDummyOptions(
            video=VideoDummyOptions(num_frames=num_frames_override)
        ),
    )

    videos = data["video"]
    assert isinstance(videos, list)
    video, _metadata = videos[0]
    assert video.shape[0] == expected_frames


@pytest.mark.parametrize("masked_average", [False, True])
def test_vision_pooling_means_preserve_batch_indices_and_drop_invalid_groups(
    masked_average,
):
    """Isolate pooling preparation from the vision encoder and learned layers."""
    image_features = (
        torch.tensor([2, 4, 6, 8, 10, 20, 30, 40]).float().reshape(2, 2, 2, 1)
    )
    token_pooling = torch.tensor(
        [
            [[0, 3, 3, -1], [-1, -1, -1, -1]],
            [[0, 2, 2, -1], [1, 3, 2, 0]],
        ],
        dtype=torch.int32,
    )
    expected_query = torch.tensor(
        [6 if masked_average else 4.5, 0, 70 / 3 if masked_average else 17.5, 25]
    ).reshape(4, 1, 1)

    def pool(query, to_pool, *, attn_mask):
        expected_patches = (
            torch.tensor(
                [[2, 8, 8, 0], [0, 0, 0, 0], [10, 30, 30, 0], [20, 40, 30, 10]]
            )
            .float()
            .unsqueeze(-1)
        )
        torch.testing.assert_close(to_pool, expected_patches)
        torch.testing.assert_close(query, expected_query)
        if masked_average:
            torch.testing.assert_close(
                attn_mask, (token_pooling >= 0).reshape(4, 1, 1, 4)
            )
        else:
            assert attn_mask is None
        return query

    backbone = SimpleNamespace(
        device=image_features.device,
        dtype=image_features.dtype,
        adapter_config=SimpleNamespace(pooling_attention_mask=masked_average),
        encode_image=lambda images: images,
        image_pooling_2d=pool,
        image_projector=torch.nn.Identity(),
    )
    actual = Molmo2VisionBackbone.forward(backbone, image_features, token_pooling)
    torch.testing.assert_close(actual, expected_query[[0, 2, 3], 0])


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("max_crops", [1, 2])
@pytest.mark.parametrize("prompt_as_tokens", [False, True])
def test_crop_kwargs_match_processed_image_tokens(max_crops, prompt_as_tokens):
    """Crop counts and placeholders follow the actual processor output."""
    images = [Image.new("RGB", (1600, 1200)), Image.new("RGB", (400, 300))]
    kwargs = {"max_crops": max_crops}
    results = []
    for on_engine in (False, True):
        ctx = build_model_context(
            "allenai/Molmo2-8B",
            mm_processor_kwargs=kwargs if on_engine else None,
            limit_mm_per_prompt={"image": 2},
            mm_processor_cache_gb=0.01,
        )
        processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
        prompt = processor.dummy_inputs.get_dummy_text({"image": 2})
        if prompt_as_tokens:
            prompt = ctx.get_tokenizer().encode(prompt)
        for _ in range(2):
            result = processor(
                prompt,
                mm_items=processor.info.parse_mm_data({"image": images}),
                hf_processor_mm_kwargs={} if on_engine else kwargs,
            )
            for placeholder, item in zip(
                result["mm_placeholders"]["image"], result["mm_kwargs"]["image"]
            ):
                assert item is not None
                image_tokens = item["image_tokens"].data
                pixels = item["pixel_values"].data
                assert isinstance(image_tokens, torch.Tensor)
                assert isinstance(pixels, torch.Tensor)
                expected = image_tokens.tolist()
                assert placeholder.length == len(expected)
                start = placeholder.offset
                assert (
                    result["prompt_token_ids"][start : start + len(expected)]
                    == expected
                )
                assert pixels.shape[0] <= max_crops + 1
        results.append(result["prompt_token_ids"])
    assert results[0] == results[1]


@pytest.mark.usefixtures("default_vllm_config")
def test_molmo2_rejects_cumulative_image_crops_before_processing(monkeypatch):
    ctx = build_model_context(
        "allenai/Molmo2-8B",
        limit_mm_per_prompt={"image": 2},
        mm_processor_cache_gb=0,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    images = [Image.new("RGB", (400, 400), color) for color in ("red", "blue")]
    kwargs = {"max_crops": 4}

    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_PREPROCESSING_BYTES", 25_000_000)
    prompt = processor.dummy_inputs.get_dummy_text({"image": 2})
    with pytest.raises(VLLMValidationError, match="Image preprocessing exceeds"):
        processor(
            prompt,
            mm_items=processor.info.parse_mm_data({"image": images}),
            hf_processor_mm_kwargs=kwargs,
        )

    one_image = processor(
        processor.dummy_inputs.get_dummy_text({"image": 1}),
        mm_items=processor.info.parse_mm_data({"image": images[:1]}),
        hf_processor_mm_kwargs=kwargs,
    )
    assert len(one_image["mm_kwargs"]["image"]) == 1


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("layout", ["chw", "rgba"])
def test_molmo2_image_budget_preserves_array_processing(monkeypatch, layout):
    ctx = build_model_context(
        "allenai/Molmo2-8B",
        limit_mm_per_prompt={"image": 1},
        mm_processor_cache_gb=0,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    image = (
        torch.from_numpy(np.array(Image.new("RGB", (64, 80)))).permute(2, 0, 1)
        if layout == "chw"
        else np.array(Image.new("RGBA", (64, 80)))
    )
    prompt = processor.dummy_inputs.get_dummy_text({"image": 1})
    items = processor.info.parse_mm_data({"image": [image]})

    def process_image(limit: int):
        monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_PREPROCESSING_BYTES", limit)
        return processor(prompt, mm_items=items)

    budget = 100_000_000
    try:
        expected = process_image(0)
    except ValueError as exc:
        assert isinstance(exc.__cause__, ValueError)
        with pytest.raises(ValueError, match="Failed to apply") as exc_info:
            process_image(budget)
        assert isinstance(exc_info.value.__cause__, ValueError)
        assert str(exc_info.value.__cause__) == str(exc.__cause__)
    else:
        actual = process_image(budget)
        assert actual["prompt_token_ids"] == expected["prompt_token_ids"]
        (expected_image,) = expected["mm_kwargs"]["image"]
        (actual_image,) = actual["mm_kwargs"]["image"]
        assert expected_image is not None and actual_image is not None
        expected_pixels = expected_image["pixel_values"].data
        actual_pixels = actual_image["pixel_values"].data
        assert isinstance(expected_pixels, torch.Tensor)
        assert isinstance(actual_pixels, torch.Tensor)
        torch.testing.assert_close(actual_pixels, expected_pixels, rtol=0, atol=0)


def test_molmo2_render_validates_image_preprocessing():
    model = "allenai/Molmo2-8B"
    content = [
        {
            "type": "image_url",
            "image_url": {"url": encode_image_url(Image.new("RGB", (400, 400), color))},
        }
        for color in ("red", "blue")
    ]
    with RemoteLaunchRenderServer(
        model,
        [
            "--host",
            "127.0.0.1",
            "--dtype",
            "float32",
            "--max-model-len",
            "4096",
            "--mm-processor-cache-gb",
            "0",
            "--trust-remote-code",
            "--trust-request-mm-kwargs",
        ],
        env_dict={"VLLM_MAX_MEDIA_PREPROCESSING_BYTES": "25000000"},
    ) as server:
        url = server.url_for("v1/chat/completions/render")
        malformed = httpx.post(
            url,
            json={
                "model": model,
                "messages": [{"role": "user", "content": content[:1]}],
                "mm_processor_kwargs": {"images_kwargs": {"size": {"height": 378}}},
            },
            timeout=120,
        )
        assert malformed.status_code == 400, malformed.text[:512]
        assert "size must contain 'height' and 'width' keys" in malformed.text

        for images, status in ((content, 400), (content[:1], 200)):
            response = httpx.post(
                url,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": images}],
                },
                timeout=120,
            )
            assert response.status_code == status, response.text[:512]
            if status == 400:
                assert "Image preprocessing exceeds" in response.text


@pytest.mark.parametrize(
    "kwargs", [{}, {"num_frames": 4}, {"max_fps": 1}, {"do_sample_frames": False}]
)
@pytest.mark.parametrize("kwargs_on_init", [False, True])
@pytest.mark.parametrize("token_prompt", [False, True])
def test_video_placeholders_follow_processor_sampling(
    kwargs,
    kwargs_on_init,
    token_prompt,
):
    """Use the sampled video tokens, including timestamps, on cache misses and hits."""
    ctx = build_model_context(
        "allenai/Molmo2-8B",
        limit_mm_per_prompt={"video": 1},
        mm_processor_cache_gb=1,
        mm_processor_kwargs=kwargs if kwargs_on_init else None,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    frames = np.zeros((12, 224, 320, 3), dtype=np.uint8)
    metadata = {
        "fps": 4.0,
        "duration": 3.0,
        "total_num_frames": 12,
        "frames_indices": list(range(12)),
        "video_backend": "opencv",
        "do_sample_frames": True,
    }
    prompt = "<|video|>"
    hf_processor = processor.info.get_hf_processor()
    reference = hf_processor(
        text=prompt,
        videos=[frames],
        video_metadata=[{k: v for k, v in metadata.items() if k != "do_sample_frames"}],
        return_tensors="pt",
        **({"do_sample_frames": True} | kwargs),
    )
    expected_ids = reference["input_ids"][0].tolist()
    if token_prompt:
        prompt = [expected_ids[0]] + ctx.tokenizer.encode(
            prompt, add_special_tokens=False
        )
    cache = MultiModalProcessorOnlyCache(ctx.model_config)
    for _ in range(2):
        processed = processor(
            prompt,
            mm_items=processor.info.parse_mm_data(
                {"video": [(frames, deepcopy(metadata))]}
            ),
            hf_processor_mm_kwargs={} if kwargs_on_init else kwargs,
            cache=cache,
        )
        data = processed["mm_kwargs"].get_data()
        num_video_tokens = data["num_video_tokens"]
        assert isinstance(num_video_tokens, torch.Tensor)
        assert processed["mm_placeholders"]["video"][0].get_num_embeds() == int(
            num_video_tokens.sum()
        )
        assert processed["prompt_token_ids"] == expected_ids


@pytest.mark.parametrize("modality", ["image", "video"])
def test_embed_multimodal_adds_patch_features_to_token_embeddings(
    modality: str,
) -> None:
    """Molmo2 adds vision patch features onto the learned patch token embedding."""

    class _StubLanguageModel(torch.nn.Module):
        def __init__(self, embed: torch.nn.Embedding) -> None:
            super().__init__()
            self.embed = embed

        def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.embed(input_ids)

        def forward(self, *args: object, **kwargs: object) -> torch.Tensor:
            raise NotImplementedError

    class _StubVisionBackbone(torch.nn.Module):
        def __init__(self, features: torch.Tensor) -> None:
            super().__init__()
            self.features = features

        def forward(
            self, images: torch.Tensor, token_pooling: torch.Tensor
        ) -> torch.Tensor:
            return self.features

    img_patch_id = 1
    embed = torch.nn.Embedding(4, 3)
    with torch.no_grad():
        embed.weight.copy_(
            torch.tensor(
                [
                    [1.0, 2.0, 3.0],
                    [0.5, -1.5, 2.5],
                    [4.0, 5.0, 6.0],
                    [7.0, 8.0, 9.0],
                ]
            )
        )
    orig_weight = embed.weight.detach().clone()

    patch_features = torch.tensor(
        [
            [10.0, 20.0, 30.0],
            [-1.0, -2.0, -3.0],
            [0.25, 0.5, 0.75],
        ]
    )

    model: Molmo2ForConditionalGeneration = object.__new__(
        cast(Any, Molmo2ForConditionalGeneration)
    )
    torch.nn.Module.__init__(model)
    model.img_patch_id = img_patch_id
    model.model = _StubLanguageModel(embed)
    model.vision_backbone = _StubVisionBackbone(patch_features)

    tokens_list = [
        torch.tensor([0, img_patch_id, 2, img_patch_id], dtype=torch.long),
        torch.tensor([0, img_patch_id, 3], dtype=torch.long),
    ]
    all_tokens = torch.cat(tokens_list, dim=0)
    num_tokens = torch.tensor([len(t) for t in tokens_list], dtype=torch.long)
    num_pooled_patches = torch.tensor([2, 1], dtype=torch.long)
    num_patches = torch.tensor([2, 1], dtype=torch.long)
    token_pooling = torch.zeros((3, 1), dtype=torch.int32)
    pixels = torch.zeros((2, 1, 1))

    if modality == "image":
        kwargs: dict[str, object] = {
            "pixel_values": pixels,
            "image_token_pooling": token_pooling,
            "image_num_pooled_patches": num_pooled_patches,
            "image_num_patches": num_patches,
            "image_tokens": all_tokens,
            "num_image_tokens": num_tokens,
        }
    else:
        kwargs = {
            "pixel_values_videos": pixels,
            "video_token_pooling": token_pooling,
            "video_num_pooled_patches": num_pooled_patches,
            "video_num_patches": num_patches,
            "video_tokens": all_tokens,
            "num_video_tokens": num_tokens,
        }

    result = model.embed_multimodal(**kwargs)
    assert result is not None
    assert len(result) == 2

    expected_patches = patch_features.split(num_pooled_patches.tolist(), dim=0)
    for out_i, tokens_i, patch_feats_i in zip(result, tokens_list, expected_patches):
        is_patch = tokens_i == img_patch_id
        torch.testing.assert_close(
            out_i[is_patch], embed(tokens_i[is_patch]) + patch_feats_i
        )
        torch.testing.assert_close(out_i[~is_patch], embed(tokens_i[~is_patch]))

    torch.testing.assert_close(embed.weight, orig_weight)


def _patch_tp_env(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    tp_rank: int,
) -> None:
    for mod in (linear_mod, molmo2_mod, param_mod):
        monkeypatch.setattr(
            mod, "get_tensor_model_parallel_world_size", lambda: tp_size
        )
        monkeypatch.setattr(mod, "get_tensor_model_parallel_rank", lambda: tp_rank)
    monkeypatch.setattr(linear_mod, "tensor_model_parallel_all_reduce", lambda x: x)


def _load_pooling_weights(
    attn: ImagePoolingAttention,
    weights: dict[str, torch.Tensor],
) -> None:
    from vllm.model_executor.models.utils import AutoWeightsLoader

    loaded = AutoWeightsLoader(attn).load_weights(
        weights.items(), mapper=Molmo2VisionBackbone.hf_to_vllm_mapper
    )
    assert loaded == set(dict(attn.named_parameters()))


@pytest.mark.parametrize(
    ("num_heads", "num_kv_heads", "tp_size", "head_dim", "use_bias"),
    [
        # Bug #78769: tp_size > num_kv_heads (full replication, num_kv_heads=1)
        (2, 1, 2, 32, False),
        (4, 1, 2, 16, True),
        # Partial KV replication: 2 KV heads replicated across 4 TP ranks
        (4, 2, 4, 16, True),
        # Control cases: tp_size <= num_kv_heads
        (4, 2, 2, 16, True),
        (4, 4, 2, 16, True),
    ],
)
def test_image_pooling_attention_tp_kv_replication(
    monkeypatch: pytest.MonkeyPatch,
    num_heads: int,
    num_kv_heads: int,
    tp_size: int,
    head_dim: int,
    use_bias: bool,
) -> None:
    """ImagePoolingAttention replicates KV heads when tp_size > num_kv_heads."""
    gen = torch.Generator().manual_seed(0)
    input_dim = 64
    hidden_size = num_heads * head_dim
    kv_total_dim = num_kv_heads * head_dim

    full_weights: dict[str, torch.Tensor] = {
        "q_proj.weight": torch.randn(hidden_size, input_dim, generator=gen),
        "k_proj.weight": torch.randn(kv_total_dim, input_dim, generator=gen),
        "v_proj.weight": torch.randn(kv_total_dim, input_dim, generator=gen),
        "o_proj.weight": torch.randn(hidden_size, hidden_size, generator=gen),
    }
    if use_bias:
        full_weights.update(
            {
                "q_proj.bias": torch.randn(hidden_size, generator=gen),
                "k_proj.bias": torch.randn(kv_total_dim, generator=gen),
                "v_proj.bias": torch.randn(kv_total_dim, generator=gen),
                "o_proj.bias": torch.randn(hidden_size, generator=gen),
            }
        )

    xq = torch.randn(2, 1, input_dim, generator=gen)
    xkv = torch.randn(2, 4, input_dim, generator=gen)
    attn_mask = torch.tensor(
        [[[[True, True, True, False]]], [[[True, True, False, False]]]]
    )

    _patch_tp_env(monkeypatch, tp_size=1, tp_rank=0)
    ref_attn = ImagePoolingAttention(
        input_dim=input_dim,
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        use_bias=use_bias,
        use_pytorch_sdpa=True,
    )
    _load_pooling_weights(ref_attn, full_weights)
    with torch.no_grad():
        expected = ref_attn(xq, xkv, attn_mask=attn_mask)

    partial_outputs = []
    for rank in range(tp_size):
        _patch_tp_env(monkeypatch, tp_size=tp_size, tp_rank=rank)
        tp_attn = ImagePoolingAttention(
            input_dim=input_dim,
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            use_bias=use_bias,
            use_pytorch_sdpa=True,
        )
        _load_pooling_weights(tp_attn, full_weights)
        with torch.no_grad():
            partial_outputs.append(tp_attn(xq, xkv, attn_mask=attn_mask))
        assert tp_attn.num_kv_heads == max(1, num_kv_heads // tp_size)
        assert tp_attn.kv_size == tp_attn.num_kv_heads * head_dim
        assert tp_attn.merged_kv.weight.shape == (2 * tp_attn.kv_size, input_dim)

    assembled = torch.stack(partial_outputs, dim=0).sum(dim=0)
    torch.testing.assert_close(assembled, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("num_heads", "num_kv_heads", "tp_size"),
    [
        (6, 2, 3),
        (6, 4, 3),
    ],
)
def test_image_pooling_attention_rejects_indivisible_kv_heads(
    monkeypatch: pytest.MonkeyPatch,
    num_heads: int,
    num_kv_heads: int,
    tp_size: int,
) -> None:
    """Divisibility assertions between tp_size and num_kv_heads stay enforced."""
    _patch_tp_env(monkeypatch, tp_size=tp_size, tp_rank=0)
    head_dim = 16
    with pytest.raises(AssertionError):
        ImagePoolingAttention(
            input_dim=32,
            hidden_size=num_heads * head_dim,
            num_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            use_bias=False,
            use_pytorch_sdpa=True,
        )


def test_image_pooling_attention_kv_weight_loader_v2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`weight_loader_v2` replicates KV heads via `param.tp_rank`/`param.tp_size`."""
    from vllm.model_executor.parameter import ModelWeightParameter

    gen = torch.Generator().manual_seed(42)
    input_dim = 32
    head_dim = 16
    num_heads = 4
    num_kv_heads = 2
    tp_size = 4

    k_weight = torch.randn(num_kv_heads * head_dim, input_dim, generator=gen)
    v_weight = torch.randn(num_kv_heads * head_dim, input_dim, generator=gen)

    for rank in range(tp_size):
        _patch_tp_env(monkeypatch, tp_size=tp_size, tp_rank=rank)
        attn = ImagePoolingAttention(
            input_dim=input_dim,
            hidden_size=num_heads * head_dim,
            num_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            use_bias=False,
            use_pytorch_sdpa=True,
        )
        merged_kv = attn.merged_kv
        param = ModelWeightParameter(
            data=torch.empty(2 * head_dim, input_dim),
            input_dim=1,
            output_dim=0,
            weight_loader=merged_kv.weight_loader_v2,
        )
        merged_kv.register_parameter("weight", param)
        merged_kv.update_param_tp_status()

        merged_kv.weight_loader_v2(param, k_weight, 0)
        merged_kv.weight_loader_v2(param, v_weight, 1)

        kv_head_idx = rank // (tp_size // num_kv_heads)
        start = kv_head_idx * head_dim
        end = start + head_dim
        torch.testing.assert_close(param.data[:head_dim], k_weight[start:end])
        torch.testing.assert_close(param.data[head_dim:], v_weight[start:end])
