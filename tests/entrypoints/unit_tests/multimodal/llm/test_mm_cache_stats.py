# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging

import numpy as np
import pytest
import regex as re
from PIL import Image

from tests.entrypoints.unit_tests.multimodal.conftest import TEST_IMAGE_ASSETS
from vllm import LLM, SamplingParams
from vllm.config import ModelConfig
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache.base import MultiModalCache
from vllm.renderers.chat_utils import ChatCompletionMessageParam
from vllm.utils.mem_constants import GiB_bytes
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


def test_mm_cache_p0_p1_stay_mirrored(vllm_runner):
    """P1 must hold every item that P0 sends without data."""
    model = "Qwen/Qwen2-VL-2B-Instruct"
    media = {
        "image": Image.new("RGB", (56, 56)),
        "video": np.zeros((2, 56, 56, 3), dtype=np.uint8),
    }
    placeholders = {
        "image": "<|vision_start|><|image_pad|><|vision_end|>",
        "video": "<|vision_start|><|video_pad|><|vision_end|>",
    }
    processor = MULTIMODAL_REGISTRY.create_processor(ModelConfig(model))
    processed = processor(
        "".join(placeholders.values()),
        mm_items=processor.info.parse_mm_data({m: [x] for m, x in media.items()}),
    )
    sizes = {
        MultiModalCache.get_item_size(item)
        for items in processed["mm_kwargs"].values()
        for item in items
    }
    assert len(sizes) == 1, sizes
    item_size = sizes.pop()

    def prompt(keys: str):
        modalities = ["video" if key == "c" else "image" for key in keys]
        mm_uuids: dict[str, list[str]] = {}
        for key, modality in zip(keys, modalities):
            mm_uuids.setdefault(modality, []).append(key)
        return {
            "prompt": "".join(placeholders[m] for m in modalities),
            "multi_modal_data": {m: [media[m]] * len(u) for m, u in mm_uuids.items()},
            "multi_modal_uuids": mm_uuids,
        }

    # Requests of keyed items (c is a video) and the P0 cache hits they make.
    sequences = [
        # Modality order (d, a, c), prompt order (d, c, a) and key order
        # (a, c, d) each leave a different item cached after "b" and "e".
        (["dca", "b", "e", "dca"], 1),
        # Inserting the miss a must not evict the hit b before b is read.
        (["bcd", "abcd"], 3),
    ]
    queries = hits = 0
    with vllm_runner(
        model,
        enforce_eager=True,
        disable_log_stats=False,
        # The cache holds three items.
        mm_processor_cache_gb=3.5 * item_size / GiB_bytes,
    ) as runner:
        for requests, num_hits in sequences:
            runner.llm.reset_mm_cache()
            for keys in requests:
                (output,) = runner.llm.generate(
                    prompt(keys), SamplingParams(max_tokens=1)
                )
                assert output.outputs[0].finish_reason in ("length", "stop"), keys
            # P0 sent these hits without data, so the requests read them from P1.
            queries += sum(map(len, requests))
            hits += num_hits
            assert _get_mm_cache_stats(runner.llm.get_metrics()) == (queries, hits)
