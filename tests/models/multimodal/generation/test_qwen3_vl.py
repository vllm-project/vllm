# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
import math

import pytest
import regex as re
import torch
from PIL import Image

from vllm import SamplingParams
from vllm.multimodal.utils import encode_image_url
from vllm.outputs import CompletionOutput
from vllm.platforms import current_platform
from vllm.utils.serial_utils import tensor2base64

from .vlm_utils.builders import sample_frames_with_video_metadata

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
# The processor wraps every frame in <|vision_start|>...<|vision_end|> itself. The
# chat template's outer pair is left out: with it, the cache-miss path is itself
# wrong under pruning (#62937, fixed by #62959), and this test would compare against it.
VIDEO_PLACEHOLDER = "<|video_pad|>"
# Unlike video, Qwen3-VL image processing replaces only <|image_pad|> and
# does not inject <|vision_start|> / <|vision_end|> itself.
IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"

# Shared text after the video, several KV blocks long, so that a repeated request
# reuses the cache past the end of the video and the video is not encoded again.
TEXT_AFTER_VIDEO = (
    "You are reviewing a short home video. Look at the people, the objects they "
    "hold, where they are, what they do from the first frame to the last, and "
    "how the scene changes over time. Use plain words, name only what is "
    "visible, do not guess at things outside the frame, and keep the answer to "
    "a single short sentence that a child could understand. "
) * 3

# The cache hit prefills only the text after the cached blocks and the miss the
# whole prompt, so their logprobs differ at bf16 resolution and a near-tie can flip
# a greedy token. Wrong positions after the video move them by several nats instead.
# Measured with FLASH_ATTN and TRITON_ATTN on an RTX PRO 6000 at 16 and 24 frames:
# up to 0.62 with correct positions, at least 6.9 for a pruned video with the
# positions on main. check_logprobs_close passes on main here: each diverging token
# stays in the other side's top-5.
MAX_LOGPROB_GAP = 2.0
# Calibrated on NVIDIA L4 for single-image RATE runs: up to 0.25 with
# correct positions (prefix cache and chunked prefill), 1.74 when post-image
# M-RoPE positions are shifted by 50.
MAX_IMAGE_LOGPROB_GAP = 1.0


def qwen3_vl_chat_template(*query: str) -> str:
    return f"<|im_start|>user\n{''.join(query)}<|im_end|>\n<|im_start|>assistant\n"


@pytest.mark.core_model
@pytest.mark.parametrize("model_id", [MODEL, "CohereLabs/North-Micro-Vision-Instruct"])
def test_deepstack_image_with_prompt_embeds(vllm_runner, monkeypatch, model_id):
    """Replacing text with its embeddings must preserve the DeepStack output."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    with vllm_runner(
        model_id,
        enable_prompt_embeds=True,
        enable_prefix_caching=False,
        enforce_eager=True,
    ) as runner:
        llm = runner.llm
        text = "What color is the image? Answer with one word."
        ids = llm.get_tokenizer().encode(text, add_special_tokens=False)

        def embed(model):
            tokens = torch.tensor(ids, device=next(model.parameters()).device)
            return model.language_model.embed_input_ids(tokens).cpu()

        (embeds,) = llm.apply_model(embed)
        url = encode_image_url(Image.new("RGB", (224, 224), "red"))
        image = {"type": "image_url", "image_url": {"url": url}}
        params = SamplingParams(temperature=0, max_tokens=8)

        def generate(part):
            messages = [{"role": "user", "content": [image, part]}]
            return llm.chat(messages, params, use_tqdm=False)[0].outputs[0].token_ids

        expected = generate({"type": "text", "text": text})
        actual = generate({"type": "prompt_embeds", "data": tensor2base64(embeds)})
        assert actual == expected


def max_logprob_gap(miss: CompletionOutput, hit: CompletionOutput) -> float:
    """Largest logprob difference of a top-k token between the miss and the hit,
    over the steps whose context is still the same (up to and including the first
    differing token). A token listed on one side only counts with a lower bound:
    its logprob there minus the lowest logprob listed on the other side. A
    differing token outside the other side's top-k makes the gap unbounded.
    """
    assert miss.logprobs is not None and hit.logprobs is not None
    gap = 0.0
    for tok_miss, tok_hit, lp_miss, lp_hit in zip(
        miss.token_ids, hit.token_ids, miss.logprobs, hit.logprobs
    ):
        assert lp_miss is not None and lp_hit is not None
        a = {t: lp.logprob for t, lp in lp_miss.items()}
        b = {t: lp.logprob for t, lp in lp_hit.items()}
        for x, y in ((a, b), (b, a)):
            floor = min(y.values())
            gaps = (abs(v - y[t]) if t in y else v - floor for t, v in x.items())
            gap = max([gap, *gaps])
        if tok_miss != tok_hit:
            if tok_hit not in a or tok_miss not in b:
                return math.inf
            break
    return gap


@pytest.mark.core_model
@pytest.mark.skipif(
    current_platform.is_cpu(), reason="Video pruning is not tested on CPU"
)
@pytest.mark.parametrize(
    "vision_pruning_method,vision_pruning_rate",
    [("evs", 0.0), ("evs", 0.5), ("vidcom2", 0.5)],
    ids=["unpruned", "evs-0.5", "vidcom2-0.5"],
)
def test_qwen3_vl_pruned_video_prefix_cache_hit(
    vllm_runner, video_assets, vision_pruning_method: str, vision_pruning_rate: float
) -> None:
    """A prompt whose whole video is a prefix cache hit must score like the cache
    miss: the positions of the text after a pruned video do not depend on whether
    the video was encoded in this request.
    """
    video = sample_frames_with_video_metadata(
        (video_assets[0].np_ndarrays, video_assets[0].metadata), 16
    )
    prompt = qwen3_vl_chat_template(
        VIDEO_PLACEHOLDER,
        TEXT_AFTER_VIDEO,
        "Describe the video in one sentence.",
    )
    params = SamplingParams(temperature=0.0, max_tokens=32, logprobs=5)

    with vllm_runner(
        MODEL,
        runner="generate",
        dtype="bfloat16",
        max_model_len=8192,
        limit_mm_per_prompt={"video": 1},
        vision_pruning_rate=vision_pruning_rate,
        vision_pruning_method=vision_pruning_method,
        enable_prefix_caching=True,
    ) as vllm_model:
        inputs = vllm_model.get_inputs([prompt], videos=[video])
        outputs = [vllm_model.llm.generate(inputs, params)[0] for _ in range(2)]
        vision_end = vllm_model.llm.get_tokenizer().convert_tokens_to_ids(
            "<|vision_end|>"
        )

    # The second request must reuse the cache past the end of the video, which
    # ends at the last <|vision_end|> (one per frame).
    ids = outputs[1].prompt_token_ids
    video_end = len(ids) - 1 - ids[::-1].index(vision_end)
    assert outputs[0].num_cached_tokens == 0
    assert outputs[1].num_cached_tokens > video_end

    miss, hit = (o.outputs[0] for o in outputs)
    gap = max_logprob_gap(miss, hit)
    assert gap < MAX_LOGPROB_GAP, (
        f"logprob gap {gap:.3f} between cache miss and cache hit\n"
        f"cache_miss:\t{miss.text!r}\ncache_hit:\t{hit.text!r}"
    )


def _image_runner(vllm_runner, *, enforce_eager=False, **kwargs):
    return vllm_runner(
        MODEL,
        dtype="bfloat16",
        max_model_len=4096,
        limit_mm_per_prompt={"image": 1, "video": 0},
        enable_prefix_caching=False,
        enforce_eager=enforce_eager,
        disable_log_stats=False,
        cudagraph_metrics=not enforce_eager,
        **kwargs,
    )


@pytest.mark.core_model
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Decode graphs require CUDA or ROCm"
)
def test_qwen3_vl_full_decode_graph_matches_eager(
    vllm_runner, image_assets, monkeypatch, caplog_vllm
):
    """FULL decode must not reuse image features from a captured mixed prefill."""
    # Admit both requests before scheduling the mixed prefill.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")
    # Shorter prefills come first. Row 1 holds the first image patch.
    image_prompt = "<|vision_start|><|image_pad|><|vision_end|>Describe this image."
    image = image_assets[0].pil_image.resize((224, 224))
    text_prompt = (
        "The quick brown fox jumps over the lazy dog.\n" * 10
        + "The quick brown fox jumps over the lazy"
    )
    params = SamplingParams(temperature=0.0, min_tokens=4, max_tokens=12, logprobs=5)

    with _image_runner(vllm_runner, enforce_eager=True, max_num_seqs=2) as model:
        config = model.llm.llm_engine.vllm_config.compilation_config
        assert not config.cudagraph_mode.has_full_cudagraphs()
        # Run text first so the reference never sees image features.
        eager_text = model.llm.generate(text_prompt, params)[0].outputs[0]
        image_inputs = model.get_inputs([image_prompt], images=[image])
        eager_image = model.llm.generate(image_inputs, params)[0].outputs[0]

    prefill_size = 256
    caplog_vllm.set_level(logging.INFO, logger="vllm.v1.metrics.loggers")
    with _image_runner(
        vllm_runner,
        max_num_seqs=2,
        compilation_config={
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "prefill_cudagraph_capture_token_sizes": [prefill_size],
            "decode_cudagraph_capture_request_sizes": [1, 2],
        },
    ) as model:
        engine = model.llm.llm_engine
        config = engine.vllm_config.compilation_config
        assert config.use_breakable_cudagraph
        assert config.cudagraph_mode.has_full_cudagraphs()
        caplog_vllm.set_level(logging.DEBUG, logger="vllm.compilation.cuda_graph")
        caplog_vllm.clear()
        inputs = model.get_inputs([image_prompt, text_prompt], images=[image, None])
        image_result, text_result = model.llm.generate(inputs, params)
        engine.do_log_stats()
        image_ids = image_result.prompt_token_ids
        text_ids = text_result.prompt_token_ids
        assert image_ids is not None and text_ids is not None
        assert len(image_ids) < len(text_ids)
        assert len(image_ids) + len(text_ids) <= prefill_size
        assert image_ids[1] == model.llm.get_tokenizer().convert_tokens_to_ids(
            "<|image_pad|>"
        )
        assert re.search(
            r"(?m)^\|\s+PIECEWISE\s+\|\s+prefill\s+\|\s+1\s+\|", caplog_vllm.text
        ), "Expected one mixed prefill in a breakable graph"
        assert re.search(
            r"(?m)^\|\s+2\s+\|\s+2\s+\|\s+0\s+\|\s+FULL\s+\|\s+decode\s+\|",
            caplog_vllm.text,
        ), "Expected a full decode graph replay with both requests"

    # The first token comes from prefill. Match it so we compare decode on row 1.
    replay_text = text_result.outputs[0]
    assert eager_text.token_ids[0] == replay_text.token_ids[0]
    for output in (eager_text, replay_text):
        assert output.logprobs is not None and len(output.logprobs) >= 2
    assert max_logprob_gap(eager_text, replay_text) < MAX_LOGPROB_GAP
    assert max_logprob_gap(eager_image, image_result.outputs[0]) < MAX_LOGPROB_GAP


@pytest.mark.core_model
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Breakable graphs require CUDA or ROCm"
)
def test_qwen3_vl_image_step_in_breakable_cudagraph_does_not_leak(
    vllm_runner, image_assets, monkeypatch, caplog_vllm
) -> None:
    """Image replay must match eager generation and preserve the next text request."""
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")
    text_prompt = qwen3_vl_chat_template("Name the three primary colors.")
    image_prompt = qwen3_vl_chat_template(
        "<|vision_start|><|image_pad|><|vision_end|>", "What is in the image?"
    )
    # Keep the image prefill within the 128-token graph.
    image = image_assets[0].pil_image.resize((224, 224))
    params = SamplingParams(temperature=0.0, max_tokens=16, logprobs=5)

    with _image_runner(vllm_runner, enforce_eager=True) as model:
        image_inputs = model.get_inputs([image_prompt], images=[image])
        eager_image = model.llm.generate(image_inputs, params)[0].outputs[0]

    caplog_vllm.set_level(logging.INFO, logger="vllm.v1.metrics.loggers")
    with _image_runner(
        vllm_runner,
        compilation_config={
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "prefill_cudagraph_capture_token_sizes": [128],
            "decode_cudagraph_capture_request_sizes": [4],
        },
    ) as model:
        engine = model.llm.llm_engine
        assert engine.vllm_config.compilation_config.use_breakable_cudagraph
        before = model.llm.generate(text_prompt, params)[0].outputs[0]
        engine.do_log_stats()
        caplog_vllm.clear()
        image_inputs = model.get_inputs([image_prompt], images=[image])
        replay_image = model.llm.generate(image_inputs, params)[0].outputs[0]
        engine.do_log_stats()
        assert re.search(
            r"(?m)^\|\s+PIECEWISE\s+\|\s+prefill\s+\|", caplog_vllm.text
        ), "Expected the image prefill to replay a breakable graph"
        after = model.llm.generate(text_prompt, params)[0].outputs[0]

    assert max_logprob_gap(eager_image, replay_image) < MAX_LOGPROB_GAP
    assert before.token_ids == after.token_ids
    assert max_logprob_gap(before, after) < MAX_LOGPROB_GAP


@torch.inference_mode()
def _embed_dummy_video(worker) -> torch.Tensor:
    from vllm.multimodal import MULTIMODAL_REGISTRY
    from vllm.multimodal.encoder_budget import MultiModalBudget
    from vllm.multimodal.utils import group_and_batch_mm_kwargs

    runner = worker.model_runner
    budget = MultiModalBudget(
        worker.vllm_config, MULTIMODAL_REGISTRY, enable_cache=False
    )
    items = budget.get_dummy_encoder_profile_inputs("video", 1)
    _, _, mm_kwargs = next(group_and_batch_mm_kwargs(items, device=runner.device))
    (embedding,) = runner.get_model().embed_multimodal(**mm_kwargs)
    return embedding.float().cpu()


@pytest.mark.core_model
@pytest.mark.parametrize(
    "model_id",
    [
        pytest.param(MODEL, id="qwen3-vl"),
        pytest.param("Qwen/Qwen3.5-0.8B", id="qwen3-5"),
    ],
)
def test_encoder_only_matches_full_model_for_pruned_video(
    vllm_runner, monkeypatch, model_id
):
    """Pruned video outputs include the embeddings of timestamp and vision
    marker tokens, so an encoder-only instance must still produce them."""
    # collective_rpc sends a function, which needs the pickle fallback.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    embeddings = []
    for mm_encoder_only in (False, True):
        with vllm_runner(
            model_id,
            mm_encoder_only=mm_encoder_only,
            vision_pruning_rate=0.5,
            max_model_len=4096,
            limit_mm_per_prompt={"image": 0, "video": 1},
        ) as model:
            (embedding,) = model.llm.collective_rpc(_embed_dummy_video)
            embeddings.append(embedding)

    full, encoder_only = embeddings
    torch.testing.assert_close(encoder_only, full)


@torch.inference_mode()
def _embed_dummy_image(worker) -> torch.Tensor:
    from vllm.multimodal import MULTIMODAL_REGISTRY
    from vllm.multimodal.encoder_budget import MultiModalBudget
    from vllm.multimodal.utils import group_and_batch_mm_kwargs

    runner = worker.model_runner
    budget = MultiModalBudget(
        worker.vllm_config, MULTIMODAL_REGISTRY, enable_cache=False
    )
    items = budget.get_dummy_encoder_profile_inputs("image", 1)
    _, _, mm_kwargs = next(group_and_batch_mm_kwargs(items, device=runner.device))
    (embedding,) = runner.get_model().embed_multimodal(**mm_kwargs)
    return embedding.float().cpu()


@pytest.mark.core_model
@pytest.mark.skipif(
    current_platform.is_cpu(), reason="Image pruning is not tested on CPU"
)
def test_qwen3_vl_pruned_image_token_count(
    vllm_runner, image_assets, monkeypatch
) -> None:
    """RATE image pruning shrinks both image placeholder tokens and ViT
    embeddings to `max(1, int(n * (1 - q)))`, while rate 0 leaves them unchanged.
    """
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    image = image_assets[0].pil_image
    prompt = qwen3_vl_chat_template(
        IMAGE_PLACEHOLDER, "Describe the image in one sentence."
    )
    params = SamplingParams(temperature=0.0, max_tokens=1)

    counts: dict[str, tuple[int, int]] = {}
    configs: list[tuple[str, dict]] = [
        ("unpruned", {}),
        (
            "rate-0.0",
            {"vision_pruning_rate": 0.0, "vision_pruning_method": "rate"},
        ),
        (
            "rate-0.5",
            {"vision_pruning_rate": 0.5, "vision_pruning_method": "rate"},
        ),
    ]
    for label, pruning_kwargs in configs:
        with vllm_runner(
            MODEL,
            runner="generate",
            dtype="bfloat16",
            max_model_len=8192,
            limit_mm_per_prompt={"image": 1},
            **pruning_kwargs,
        ) as vllm_model:
            inputs = vllm_model.get_inputs([prompt], images=[image])
            (output,) = vllm_model.llm.generate(inputs, params)
            tokenizer = vllm_model.llm.get_tokenizer()
            image_pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
            vision_start = tokenizer.convert_tokens_to_ids("<|vision_start|>")
            vision_end = tokenizer.convert_tokens_to_ids("<|vision_end|>")
            ids = output.prompt_token_ids
            first_img = ids.index(image_pad)
            last_img = len(ids) - 1 - ids[::-1].index(image_pad)
            assert ids[first_img - 1] == vision_start
            assert ids[last_img + 1] == vision_end
            (dummy_embed,) = vllm_model.llm.collective_rpc(_embed_dummy_image)
            counts[label] = (ids.count(image_pad), dummy_embed.shape[0])

    n_prompt, n_embed = counts["unpruned"]
    assert n_prompt > 1
    assert n_embed > 1
    assert counts["rate-0.0"] == (n_prompt, n_embed)
    assert counts["rate-0.5"] == (
        max(1, int(n_prompt * 0.5)),
        max(1, int(n_embed * 0.5)),
    )


@pytest.mark.core_model
@pytest.mark.skipif(
    current_platform.is_cpu(), reason="Image pruning is not tested on CPU"
)
@pytest.mark.parametrize(
    "vision_pruning_method,vision_pruning_rate",
    [("rate", 0.0), ("rate", 0.5), ("rate", 0.75)],
    ids=["rate-0.0", "rate-0.5", "rate-0.75"],
)
def test_qwen3_vl_pruned_image_prefix_cache_hit(
    vllm_runner,
    image_assets,
    vision_pruning_method: str,
    vision_pruning_rate: float,
) -> None:
    """A prompt whose pruned image is a prefix cache hit must score like the
    cache miss: text positions after the image cannot depend on whether the
    image was encoded in this request.
    """
    image = image_assets[0].pil_image
    prompt = qwen3_vl_chat_template(
        IMAGE_PLACEHOLDER,
        TEXT_AFTER_VIDEO,
        "Describe the image in one sentence.",
    )
    params = SamplingParams(temperature=0.0, max_tokens=32, logprobs=5)

    with vllm_runner(
        MODEL,
        runner="generate",
        dtype="bfloat16",
        max_model_len=8192,
        limit_mm_per_prompt={"image": 1},
        vision_pruning_rate=vision_pruning_rate,
        vision_pruning_method=vision_pruning_method,
        enable_prefix_caching=True,
    ) as vllm_model:
        inputs = vllm_model.get_inputs([prompt], images=[image])
        outputs = [vllm_model.llm.generate(inputs, params)[0] for _ in range(2)]
        tokenizer = vllm_model.llm.get_tokenizer()
        image_pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        vision_start = tokenizer.convert_tokens_to_ids("<|vision_start|>")
        vision_end = tokenizer.convert_tokens_to_ids("<|vision_end|>")

    ids = outputs[1].prompt_token_ids
    first_img = ids.index(image_pad)
    image_end = len(ids) - 1 - ids[::-1].index(vision_end)
    assert ids[first_img - 1] == vision_start
    assert ids[image_end - 1] == image_pad
    assert outputs[0].num_cached_tokens == 0
    assert outputs[1].num_cached_tokens > image_end

    miss, hit = (o.outputs[0] for o in outputs)
    gap = max_logprob_gap(miss, hit)
    assert gap < MAX_IMAGE_LOGPROB_GAP, (
        f"logprob gap {gap:.3f} between cache miss and cache hit\n"
        f"cache_miss:\t{miss.text!r}\ncache_hit:\t{hit.text!r}"
    )


@pytest.mark.core_model
@pytest.mark.skipif(
    current_platform.is_cpu(), reason="Image pruning is not tested on CPU"
)
@pytest.mark.parametrize(
    "boundary",
    ["first_placeholder", "last_placeholder"],
)
def test_qwen3_vl_pruned_image_chunked_prefill(
    vllm_runner, image_assets, boundary: str
) -> None:
    """Chunked prefill split across a pruned image, including chunk boundaries
    on the first and last image placeholder, must match an unchunked run.
    """
    image = image_assets[0].pil_image.resize((1024, 1024))
    params = SamplingParams(temperature=0.0, max_tokens=32, logprobs=5)

    # A 1024x1024 image produces 1024 unpruned tokens (512 after rate=0.5).
    # For `first_placeholder`, pad text before `<|vision_start|>` so the first
    # `<|image_pad|>` lands at index 128 (`max_num_batched_tokens=128`), which
    # splits on the first placeholder, across the middle, and on `<|vision_end|>`.
    # For `last_placeholder`, index 515 is the last `<|image_pad|>` and starts
    # chunk 2 directly (`max_num_batched_tokens=515`).
    if boundary == "first_placeholder":
        prefix = " the" * 124
        max_num_batched_tokens = 128
    else:
        prefix = ""
        max_num_batched_tokens = 515

    prompt = qwen3_vl_chat_template(
        prefix, IMAGE_PLACEHOLDER, "Describe the image in one sentence."
    )

    with vllm_runner(
        MODEL,
        runner="generate",
        dtype="bfloat16",
        max_model_len=2048,
        max_num_batched_tokens=2048,
        limit_mm_per_prompt={"image": 1},
        vision_pruning_rate=0.5,
        vision_pruning_method="rate",
        enable_prefix_caching=False,
    ) as unchunked_model:
        inputs = unchunked_model.get_inputs([prompt], images=[image])
        (unchunked_out,) = unchunked_model.llm.generate(inputs, params)
        image_pad = unchunked_model.llm.get_tokenizer().convert_tokens_to_ids(
            "<|image_pad|>"
        )

    ids = unchunked_out.prompt_token_ids
    first_img = ids.index(image_pad)
    last_img = len(ids) - 1 - ids[::-1].index(image_pad)
    assert ids.count(image_pad) == 512
    if boundary == "first_placeholder":
        assert first_img == max_num_batched_tokens
    else:
        assert last_img == max_num_batched_tokens

    with vllm_runner(
        MODEL,
        runner="generate",
        dtype="bfloat16",
        max_model_len=2048,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=2,
        limit_mm_per_prompt={"image": 1},
        vision_pruning_rate=0.5,
        vision_pruning_method="rate",
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
    ) as chunked_model:
        inputs = chunked_model.get_inputs([prompt], images=[image])
        (chunked_out,) = chunked_model.llm.generate(inputs, params)

    gap = max_logprob_gap(unchunked_out.outputs[0], chunked_out.outputs[0])
    assert gap < MAX_IMAGE_LOGPROB_GAP, (
        f"logprob gap {gap:.3f} between unchunked and chunked ({boundary})\n"
        f"unchunked:\t{unchunked_out.outputs[0].text!r}\n"
        f"chunked:\t{chunked_out.outputs[0].text!r}"
    )


@pytest.mark.core_model
@pytest.mark.skipif(
    current_platform.is_cpu(), reason="Vision pruning is not tested on CPU"
)
def test_qwen3_vl_image_and_video_pruning_isolation(
    vllm_runner, image_assets, video_assets
) -> None:
    """With image and video in one request, `rate` prunes only the image and
    `evs` prunes only the video; both produce finite logprobs.
    """
    image = image_assets[0].pil_image
    video = sample_frames_with_video_metadata(
        (video_assets[0].np_ndarrays, video_assets[0].metadata), 8
    )
    prompt = qwen3_vl_chat_template(
        IMAGE_PLACEHOLDER,
        VIDEO_PLACEHOLDER,
        "Describe both the image and the video in one sentence.",
    )
    params = SamplingParams(temperature=0.0, max_tokens=16, logprobs=5)

    results: dict[str, tuple[int, int]] = {}
    configs: list[tuple[str, dict]] = [
        ("unpruned", {}),
        ("rate", {"vision_pruning_rate": 0.5, "vision_pruning_method": "rate"}),
        ("evs", {"vision_pruning_rate": 0.5, "vision_pruning_method": "evs"}),
    ]
    for label, pruning_kwargs in configs:
        with vllm_runner(
            MODEL,
            runner="generate",
            dtype="bfloat16",
            max_model_len=8192,
            limit_mm_per_prompt={"image": 1, "video": 1},
            enable_prefix_caching=False,
            **pruning_kwargs,
        ) as vllm_model:
            inputs = vllm_model.get_inputs([prompt], images=[image], videos=[video])
            (output,) = vllm_model.llm.generate(inputs, params)
            tokenizer = vllm_model.llm.get_tokenizer()
            image_pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
            video_pad = tokenizer.convert_tokens_to_ids("<|video_pad|>")
            comp = output.outputs[0]
            assert comp.logprobs is not None and len(comp.logprobs) > 0
            for step in comp.logprobs:
                assert step is not None
                assert all(math.isfinite(lp.logprob) for lp in step.values())
            results[label] = (
                output.prompt_token_ids.count(image_pad),
                output.prompt_token_ids.count(video_pad),
            )

    base_img, base_vid = results["unpruned"]
    rate_img, rate_vid = results["rate"]
    evs_img, evs_vid = results["evs"]

    assert rate_img == max(1, int(base_img * 0.5))
    assert rate_vid == base_vid
    assert evs_img == base_img
    assert evs_vid < base_vid
