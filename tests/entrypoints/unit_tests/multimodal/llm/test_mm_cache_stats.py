# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
from uuid import uuid4

import pytest
import regex as re
from PIL import Image

from tests.entrypoints.unit_tests.multimodal.conftest import TEST_IMAGE_ASSETS
from vllm import LLM, SamplingParams
from vllm.multimodal.cache import ShmObjectStoreSenderCache
from vllm.multimodal.utils import encode_image_url
from vllm.renderers.chat_utils import ChatCompletionMessageParam
from vllm.v1.metrics import loggers as stat_loggers
from vllm.v1.metrics.reader import Counter, Metric


def _make_messages(image_url: str) -> list[ChatCompletionMessageParam]:
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": image_url},
                },
            ],
        }
    ]


def _get_counter_value(metrics: list[Metric], name: str):
    metric = next(m for m in metrics if m.name == name)
    assert isinstance(metric, Counter)
    return metric.value


def _get_mm_cache_stats(metrics: list[Metric]):
    mm_cache_queries = _get_counter_value(metrics, "vllm:mm_cache_queries")
    mm_cache_hits = _get_counter_value(metrics, "vllm:mm_cache_hits")

    return mm_cache_queries, mm_cache_hits


def _get_mm_cache_log(llm: LLM, caplog_vllm: pytest.LogCaptureFixture) -> float:
    caplog_vllm.clear()
    with caplog_vllm.at_level(logging.INFO, logger=stat_loggers.__name__):
        llm.llm_engine.do_log_stats()

    assert len(caplog_vllm.records) == 1
    msg = caplog_vllm.records[0].getMessage()

    assert "MM cache hit rate" in msg
    match = re.search(r"MM cache hit rate: ([0-9.]+)%", msg)
    assert match is not None
    return float(match.group(1))


@pytest.mark.parametrize("image_urls", [TEST_IMAGE_ASSETS[:2]], indirect=True)
@pytest.mark.parametrize("mm_processor_cache_type", ["lru", "shm"])
def test_mm_cache_stats(
    num_gpus_available,
    image_urls,
    mm_processor_cache_type,
    caplog_vllm,
    vllm_runner,
):
    with vllm_runner(
        "llava-hf/llava-1.5-7b-hf",
        max_model_len=4096,
        max_num_seqs=5,
        enforce_eager=True,
        mm_processor_cache_type=mm_processor_cache_type,
        disable_log_stats=False,
        limit_mm_per_prompt={"image": 2},
    ) as runner:
        runner.llm.chat(_make_messages(image_urls[0]))
        assert _get_mm_cache_stats(runner.llm.get_metrics()) == (1, 0)
        assert _get_mm_cache_log(runner.llm, caplog_vllm) == pytest.approx(0.0)

        runner.llm.chat(_make_messages(image_urls[1]))
        assert _get_mm_cache_stats(runner.llm.get_metrics()) == (2, 0)
        assert _get_mm_cache_log(runner.llm, caplog_vllm) == pytest.approx(0.0)

        runner.llm.chat(_make_messages(image_urls[0]))
        assert _get_mm_cache_stats(runner.llm.get_metrics()) == (3, 1)
        assert _get_mm_cache_log(runner.llm, caplog_vllm) == pytest.approx(33.3)

        # NOTE: This only resets hit rate stats in CachingMetrics
        # The raw queries and hits counts remain unaffected
        runner.llm.reset_mm_cache()

        runner.llm.chat(_make_messages(image_urls[0]))
        assert _get_mm_cache_stats(runner.llm.get_metrics()) == (4, 1)
        assert _get_mm_cache_log(runner.llm, caplog_vllm) == pytest.approx(0.0)

        runner.llm.chat(_make_messages(image_urls[1]))
        assert _get_mm_cache_stats(runner.llm.get_metrics()) == (5, 1)
        assert _get_mm_cache_log(runner.llm, caplog_vllm) == pytest.approx(0.0)


def _color_messages(color: str) -> list[ChatCompletionMessageParam]:
    image_url = encode_image_url(Image.new("RGB", (64, 64), color))
    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {
                    "type": "text",
                    "text": "What color is this image? Answer in one word.",
                },
            ],
        }
    ]


@pytest.fixture
def small_shm_llm(monkeypatch, vllm_runner):
    # Step the real scheduler manually so only child 0 reads before pressure.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    with vllm_runner(
        "HuggingFaceTB/SmolVLM-256M-Instruct",
        revision="d039ab0d4b9311b617e8ffec1d06c8464364aeb3",
        dtype="float32",
        max_num_seqs=1,
        async_scheduling=False,
        enforce_eager=True,
        enable_prefix_caching=False,
        disable_log_stats=False,
        limit_mm_per_prompt={"image": 1},
        mm_processor_kwargs={"do_image_splitting": False},
        mm_device_do_normalize=False,
        mm_processor_cache_type="shm",
        mm_processor_cache_gb=6 / 1024,
        mm_shm_cache_max_object_size_mb=6,
        mm_shm_cache_buffer_name=f"vllm_test_{uuid4().hex[:20]}",
    ) as runner:
        try:
            yield runner.llm
        finally:
            runner.llm.llm_engine.renderer.shutdown()


def test_shm_cache_parallel_sampling(small_shm_llm):
    llm = small_shm_llm
    engine = llm.llm_engine
    cache = engine.renderer.mm_processor_cache
    assert isinstance(cache, ShmObjectStoreSenderCache)
    storage = cache._shm_cache
    allowed_colors = llm.get_tokenizer().encode(" red blue", add_special_tokens=False)
    assert len(allowed_colors) == 2
    single = SamplingParams(
        temperature=0, max_tokens=1, allowed_token_ids=allowed_colors
    )
    red = _color_messages("red")
    blue = _color_messages("blue")
    assert llm.chat(red, single, use_tqdm=False)[0].outputs[0].text.strip() == "red"
    (red_hash,) = storage.key_index

    parallel = SamplingParams(
        n=2, max_tokens=1, top_k=1, seed=0, allowed_token_ids=allowed_colors
    )
    llm.enqueue_chat(red, parallel, use_tqdm=False)
    assert engine.get_num_unfinished_requests() == 2
    assert engine.step() == []
    assert engine.get_num_unfinished_requests() == 1
    assert _get_mm_cache_stats(llm.get_metrics()) == (2, 1)

    llm.enqueue_chat(blue, single, use_tqdm=False)
    assert set(storage.key_index) == {red_hash}

    parent, pressure = llm.wait_for_completion(use_tqdm=False)
    assert parent.finished
    assert [
        (out.index, out.finish_reason, out.text.strip()) for out in parent.outputs
    ] == [(0, "length", "red"), (1, "length", "red")]
    assert pressure.finished
    assert pressure.outputs[0].text.strip() == "blue"
    assert _get_mm_cache_stats(llm.get_metrics()) == (3, 1)

    reused = llm.chat(blue, single, use_tqdm=False)[0]
    assert reused.outputs[0].text.strip() == "blue"
    assert storage.key_index and not storage.is_cached(red_hash)
    storage.free_unused()
    assert not storage.key_index


@pytest.mark.parametrize(
    "steps", [0, 2, 3], ids=["both-waiting", "waiting", "dispatched"]
)
def test_shm_cache_abort_parallel_child(small_shm_llm, steps):
    llm = small_shm_llm
    engine = llm.llm_engine
    cache = engine.renderer.mm_processor_cache
    assert isinstance(cache, ShmObjectStoreSenderCache)
    storage = cache._shm_cache
    red = _color_messages("red")
    blue = _color_messages("blue")
    allowed_colors = llm.get_tokenizer().encode(" red blue", add_special_tokens=False)
    assert len(allowed_colors) == 2
    single = SamplingParams(
        temperature=0, max_tokens=1, allowed_token_ids=allowed_colors
    )
    parallel = SamplingParams(n=2, max_tokens=2, top_k=1, seed=0, ignore_eos=True)

    (parent_id,) = llm.enqueue_chat(red, parallel, use_tqdm=False)
    (red_hash,) = storage.key_index
    # Child 0 takes two steps to finish. Child 1 first reads on step three.
    for _ in range(steps):
        assert engine.step() == []
    assert engine.get_num_unfinished_requests() == (1 if steps else 2)

    # A distinct request still has a read outstanding when the parent is aborted.
    llm.enqueue_chat(red, single, use_tqdm=False)
    engine.abort_request([parent_id], internal=True)
    assert engine.get_num_unfinished_requests() == 1
    llm.enqueue_chat(blue, single, use_tqdm=False)
    assert set(storage.key_index) == {red_hash}
    follower, pressure = llm.wait_for_completion(use_tqdm=False)
    assert follower.finished and follower.outputs[0].text.strip() == "red"
    assert pressure.finished and pressure.outputs[0].text.strip() == "blue"

    llm.enqueue_chat(blue, single, use_tqdm=False)
    assert storage.key_index and not storage.is_cached(red_hash)
    (replacement,) = llm.wait_for_completion(use_tqdm=False)
    assert replacement.finished and replacement.outputs[0].text.strip() == "blue"


def test_shm_cache_reclaims_waiting_child_on_scheduler_error(small_shm_llm):
    llm = small_shm_llm
    engine = llm.llm_engine
    cache = engine.renderer.mm_processor_cache
    assert isinstance(cache, ShmObjectStoreSenderCache)
    storage = cache._shm_cache
    parallel = SamplingParams(n=2, max_tokens=2, top_k=1, seed=0, ignore_eos=True)

    red = _color_messages("red")
    llm.enqueue_chat(red, parallel, use_tqdm=False)
    assert engine.step() == []
    # Child 0 has read the image. Fail child 1 before its first dispatch.
    scheduler = engine.engine_core.engine_core.scheduler
    waiting = scheduler.waiting.peek_request()
    scheduler.encoder_cache_mismatch_reqs.add(waiting.request_id)
    llm.enqueue_chat(red, SamplingParams(temperature=0, max_tokens=1), use_tqdm=False)
    (parent,) = engine.step()
    assert [out.finish_reason for out in parent.outputs] == ["length", "error"]

    # The independent request still needs the image.
    storage.free_unused()
    assert storage.key_index
    (follower,) = llm.wait_for_completion(use_tqdm=False)
    assert follower.outputs[0].finish_reason == "length"
    storage.free_unused()
    assert not storage.key_index
