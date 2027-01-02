# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import partial

import pytest
import torch
from transformers import CLIPModel

from vllm.platforms import current_platform

from ....conftest import IMAGE_ASSETS, HfRunner, VllmRunner
from ...utils import check_embeddings_close

MODEL = "openai/clip-vit-base-patch32"
IMAGE_SIZE = 224
PROJECTION_DIM = 512

HF_TEXT_PROMPTS = [
    "a photo of a stop sign",
    "a photo of a cherry blossom",
]

HF_IMAGE_PROMPTS = IMAGE_ASSETS.prompts(
    {
        "stop_sign": "",
        "cherry_blossom": "",
    }
)


def _clip_compilation_config(
    token_budgets: list[int],
    max_items: int,
) -> dict:
    # Isolate the encoder CUDA graph: no torch.compile and no decoder graph.
    return {
        "mode": 0,
        "cudagraph_mode": 0,
        "cudagraph_mm_encoder": True,
        "encoder_cudagraph_token_budgets": token_budgets,
        "encoder_cudagraph_max_vision_items_per_batch": max_items,
    }


def _read_clip_encoder_stats(worker):
    runner = worker.model_runner
    manager = runner.model_state.encoder_runner.cudagraph_manager
    assert manager is not None and manager.is_captured()
    config = manager.config
    return {
        "stats": manager.get_cumulative_stats(),
        "token_budgets": list(manager.token_budgets),
        "max_batch_size": manager.max_batch_size,
        "modalities": list(config.modalities),
        "buffer_keys": list(config.buffer_keys),
        "out_hidden_size": config.out_hidden_size,
        "num_graphs": manager.get_num_graphs_to_capture(),
        "supports_image": manager.supports_modality("image"),
        "supports_video": manager.supports_modality("video"),
    }


def _make_clip_pixel_values(
    batch_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    mm_device_do_normalize: bool,
    seed: int,
) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    shape = (batch_size, 3, IMAGE_SIZE, IMAGE_SIZE)
    if mm_device_do_normalize:
        return torch.randint(
            0, 256, shape, generator=gen, device=device, dtype=torch.uint8
        )
    return torch.randn(shape, generator=gen, device=device, dtype=dtype)


def _check_clip_replay(
    worker,
    *,
    mm_device_do_normalize: bool,
    cases: list[dict],
    token_budgets: list[int],
    max_batch_size: int,
) -> dict:
    """Drive the real encoder graph manager and compare with eager CLIP."""
    runner = worker.model_runner
    model = runner.model
    device = runner.device
    dtype = runner.dtype
    manager = runner.model_state.encoder_runner.cudagraph_manager
    assert manager is not None and manager.is_captured()
    assert list(manager.token_budgets) == token_budgets
    assert manager.max_batch_size == max_batch_size
    # Every image is one token: LAST pooling selects the CLS token.
    assert manager.config.out_hidden_size == PROJECTION_DIM

    assert manager.supports_batch("image", {"pixel_values": torch.empty(0)})
    assert not manager.supports_batch("image", {"image_embeds": torch.empty(0)})
    assert not manager.supports_batch("video", {"pixel_values": torch.empty(0)})

    max_error = 0.0
    retained: list[tuple[torch.Tensor, torch.Tensor]] = []
    stats: list[dict] = []
    seed_outputs: dict[int, torch.Tensor] = {}
    with torch.inference_mode():
        for case in cases:
            pixel_values = _make_clip_pixel_values(
                case["batch"],
                device=device,
                dtype=dtype,
                mm_device_do_normalize=mm_device_do_normalize,
                seed=case["seed"],
            )
            kwargs = {"pixel_values": pixel_values}
            before = manager.get_cumulative_stats()
            actual = manager.execute(kwargs)
            after = manager.get_cumulative_stats()
            assert after["graph_hits"] - before["graph_hits"] == case["hits"], (
                case,
                after,
            )
            assert after["graph_misses"] - before["graph_misses"] == case["misses"], (
                case,
                after,
            )

            reference = model.embed_multimodal(**kwargs)
            assert reference.shape == (case["batch"], 1, PROJECTION_DIM)
            assert len(actual) == case["batch"]
            for out, ref in zip(actual, reference, strict=True):
                assert out.shape == (1, PROJECTION_DIM)
                assert out.dtype == dtype
                assert out.is_floating_point() and torch.isfinite(out).all()
                assert ref.abs().max() > 0
                error = (out - ref).abs().max().item()
                max_error = max(max_error, error)
                torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-3)

            # Replays into shared buffers must not mutate returned outputs.
            for out, snapshot in retained:
                torch.testing.assert_close(out, snapshot, rtol=0, atol=0)
            retained.extend((out, out.clone()) for out in actual)
            if "repeat_of" in case:
                base = seed_outputs[case["repeat_of"]]
                for out, prev in zip(actual, base, strict=True):
                    if case["same_values"]:
                        torch.testing.assert_close(out, prev, rtol=0, atol=0)
                    else:
                        assert not torch.allclose(out, prev, atol=1e-2)
            seed_outputs[case["seed"]] = [out.clone() for out in actual]
            stats.append(after)

        # Precomputed embeddings bypass the encoder graph entirely.
        assert len(model.embed_multimodal()) == 0
    return {"max_abs_error": max_error, "stats": stats}


@pytest.mark.core_model
@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="Requires CUDA graphs")
@pytest.mark.parametrize(
    ("token_budgets", "max_batch_size"),
    [
        pytest.param([4], 4, id="budget_4_items_4"),
        pytest.param([1], 1, id="budget_1_items_1"),
    ],
)
@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_clip_encoder_cudagraph_replay(
    vllm_runner: type[VllmRunner],
    monkeypatch: pytest.MonkeyPatch,
    token_budgets: list[int],
    max_batch_size: int,
    mm_device_do_normalize: bool,
) -> None:
    """Encoder graph replay matches eager CLIP, handles budget/item overflow
    eagerly, isolates outputs across replays, and copies fresh pixel data."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    if max_batch_size == 4:
        cases = [
            {"batch": 1, "seed": 11, "hits": 1, "misses": 0},
            {"batch": 2, "seed": 23, "hits": 2, "misses": 0},
            # Same bucket, different pixels: replay must copy fresh inputs.
            {"batch": 2, "seed": 37, "hits": 2, "misses": 0},
            {"batch": 4, "seed": 41, "hits": 4, "misses": 0},
            # 5 images exceed max_batch_size and the token budget.
            {"batch": 5, "seed": 53, "hits": 0, "misses": 5},
            # Recovery after the eager fallback.
            {"batch": 1, "seed": 67, "hits": 1, "misses": 0},
        ]
    else:
        cases = [
            {"batch": 1, "seed": 11, "hits": 1, "misses": 0},
            # 2 images exceed the single-token budget.
            {"batch": 2, "seed": 23, "hits": 0, "misses": 2},
            # Fresh pixels in the same bucket after the eager fallback.
            {
                "batch": 1,
                "seed": 37,
                "hits": 1,
                "misses": 0,
                "repeat_of": 11,
                "same_values": False,
            },
        ]

    with vllm_runner(
        MODEL,
        runner="pooling",
        dtype="float",
        enforce_eager=False,
        max_model_len=77,
        mm_device_do_normalize=mm_device_do_normalize,
        compilation_config=_clip_compilation_config(token_budgets, max_batch_size),
    ) as vllm_model:
        results = vllm_model.llm.collective_rpc(
            partial(
                _check_clip_replay,
                mm_device_do_normalize=mm_device_do_normalize,
                cases=cases,
                token_budgets=token_budgets,
                max_batch_size=max_batch_size,
            )
        )
    for result in results:
        assert result["max_abs_error"] <= 1e-3


def _embed_clip_sequence(
    model: VllmRunner,
    images: list,
) -> dict[str, list[list[float]]]:
    image_a, image_b = images
    outputs: dict[str, list[list[float]]] = {}
    # 1. Image-only request (A).
    outputs["image_a"] = model.embed([HF_IMAGE_PROMPTS[0]], images=[image_a])
    # 2. Same request mixing text and image must fail and leave the encoder
    #    usable for the following requests.
    with pytest.raises(ValueError, match="not both"):
        model.embed([HF_TEXT_PROMPTS[0]], images=[image_a])
    # 3. Text-only request.
    outputs["text"] = model.embed([HF_TEXT_PROMPTS[0]])
    # 4. Different image (B).
    outputs["image_b"] = model.embed([HF_IMAGE_PROMPTS[1]], images=[image_b])
    # 5. Mixed text+image batch: text row keeps the text encoder path.
    outputs["mixed"] = model.embed(
        [HF_TEXT_PROMPTS[0], HF_IMAGE_PROMPTS[0]],
        images=[None, image_a],
    )
    # 6. Two images in one batch.
    outputs["pair"] = model.embed(
        [HF_IMAGE_PROMPTS[0], HF_IMAGE_PROMPTS[1]],
        images=[image_a, image_b],
    )
    # 7. Image A again, after a multi-image replay.
    outputs["image_a_again"] = model.embed([HF_IMAGE_PROMPTS[0]], images=[image_a])
    return outputs


def _assert_embeddings_close(
    embeddings_0: list[list[float]],
    embeddings_1: list[list[float]],
    *,
    name_0: str,
    name_1: str,
    tol: float,
) -> None:
    check_embeddings_close(
        embeddings_0_lst=embeddings_0,
        embeddings_1_lst=embeddings_1,
        name_0=name_0,
        name_1=name_1,
        tol=tol,
    )


@pytest.mark.core_model
@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="Requires CUDA graphs")
@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_clip_encoder_cudagraph_matches_eager_and_hf(
    hf_runner: type[HfRunner],
    vllm_runner: type[VllmRunner],
    image_assets,
    monkeypatch: pytest.MonkeyPatch,
    mm_device_do_normalize: bool,
) -> None:
    """Real CLIP requests hit the captured encoder graph; results match eager
    vLLM and the Hugging Face reference across text, image, and mixed batches."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    images = [asset.pil_image for asset in image_assets]
    token_budgets, max_items = [4], 4

    graph_kwargs = dict(
        dtype="float",
        enforce_eager=False,
        max_model_len=77,
        mm_device_do_normalize=mm_device_do_normalize,
        compilation_config=_clip_compilation_config(token_budgets, max_items),
    )

    with vllm_runner(MODEL, runner="pooling", **graph_kwargs) as graph_model:
        graph_outputs = _embed_clip_sequence(graph_model, images)
        results = graph_model.llm.collective_rpc(_read_clip_encoder_stats)

    # Only the two unique images (A and B) run the encoder: later requests reuse
    # their cached encoder outputs. Both replays hit the graph, none fell back.
    for result in results:
        stats = result["stats"]
        assert result["token_budgets"] == token_budgets
        assert result["max_batch_size"] == max_items
        assert result["modalities"] == ["image"]
        assert result["buffer_keys"] == ["pixel_values"]
        assert result["out_hidden_size"] == PROJECTION_DIM
        assert result["num_graphs"] == 1
        assert stats["num_budgets"] == 1
        assert stats["graph_hits"] == 2, stats
        assert stats["graph_misses"] == 0, stats
        assert result["supports_image"] and not result["supports_video"]

    eager_kwargs = dict(graph_kwargs)
    eager_kwargs["enforce_eager"] = True
    eager_kwargs["compilation_config"] = None
    with vllm_runner(MODEL, runner="pooling", **eager_kwargs) as eager_model:
        eager_outputs = _embed_clip_sequence(eager_model, images)

    for key in graph_outputs:
        _assert_embeddings_close(
            eager_outputs[key],
            graph_outputs[key],
            name_0="eager",
            name_1="encoder_cudagraph",
            tol=1e-4,
        )

    # Hugging Face reference for the image and text embeddings.
    with hf_runner(MODEL, dtype="float", auto_cls=CLIPModel) as hf_model:
        hf_text = hf_model.get_inputs([HF_TEXT_PROMPTS[0]])
        text_features = hf_model.model.get_text_features(
            **{
                k: v
                for k, v in hf_model.wrap_device(hf_text[0]).items()
                if k in ("input_ids", "attention_mask")
            }
        )
        if not isinstance(text_features, torch.Tensor):
            text_features = text_features.pooler_output
        hf_text_embedding = text_features.squeeze(0).tolist()

        hf_image_embeddings = []
        for prompt, image in (
            (HF_IMAGE_PROMPTS[0], images[0]),
            (HF_IMAGE_PROMPTS[1], images[1]),
        ):
            hf_inputs = hf_model.get_inputs([prompt], images=[image])
            image_features = hf_model.model.get_image_features(
                pixel_values=hf_model.wrap_device(hf_inputs[0]).pixel_values
            )
            if not isinstance(image_features, torch.Tensor):
                image_features = image_features.pooler_output
            hf_image_embeddings.append(image_features.squeeze(0).tolist())

    _assert_embeddings_close(
        [hf_text_embedding], graph_outputs["text"], name_0="hf", name_1="vllm", tol=1e-3
    )
    _assert_embeddings_close(
        [hf_image_embeddings[0]],
        graph_outputs["image_a"],
        name_0="hf",
        name_1="vllm",
        tol=1e-3,
    )
    _assert_embeddings_close(
        [hf_image_embeddings[1]],
        graph_outputs["image_b"],
        name_0="hf",
        name_1="vllm",
        tol=1e-3,
    )
    # Mixed batch text row matches the standalone text embedding.
    _assert_embeddings_close(
        [graph_outputs["text"][0]],
        [graph_outputs["mixed"][0]],
        name_0="text",
        name_1="mixed_text",
        tol=1e-5,
    )
    _assert_embeddings_close(
        [graph_outputs["image_a"][0]],
        [graph_outputs["mixed"][1]],
        name_0="image_a",
        name_1="mixed_image",
        tol=1e-5,
    )
    # Pair batch keeps request order and matches single-image results.
    _assert_embeddings_close(
        [graph_outputs["image_a"][0], graph_outputs["image_b"][0]],
        graph_outputs["pair"],
        name_0="single",
        name_1="pair",
        tol=1e-5,
    )
    _assert_embeddings_close(
        [graph_outputs["image_a"][0]],
        graph_outputs["image_a_again"],
        name_0="image_a",
        name_1="image_a_again",
        tol=1e-5,
    )
