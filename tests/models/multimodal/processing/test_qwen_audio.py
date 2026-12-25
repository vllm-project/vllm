# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prompt-wide audio feature extraction budgets."""

import multiprocessing as mp

import numpy as np
import pytest

from vllm import envs
from vllm.config import ModelConfig, VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import (
    LruKeyReplicatedSenderCache,
    MultiModalProcessorOnlyCache,
    ShmObjectStoreReceiverCache,
    ShmObjectStoreSenderCache,
)
from vllm.utils.mem_constants import GiB_bytes, MiB_bytes

_QWEN2 = "Qwen/Qwen2-Audio-7B-Instruct"
_ASR = "Qwen/Qwen3-ASR-0.6B"
_BUDGET = "VLLM_MAX_MEDIA_PREPROCESSING_BYTES"


@pytest.fixture(autouse=True)
def use_environment_budget(monkeypatch):
    # Other tests may have replaced the lazy environment lookup with a value.
    monkeypatch.delitem(vars(envs), _BUDGET, raising=False)
    monkeypatch.delenv(_BUDGET, raising=False)


@pytest.mark.parametrize("model", [_ASR, _ASR + "-hf"])
def test_asr_budget_allows_short_clips_by_default(model):
    config = ModelConfig(model, dtype="float32")
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    audios = [np.zeros(16000, dtype=np.float32)] * 200
    inputs = processor(
        processor.dummy_inputs.get_dummy_text({"audio": len(audios)}),
        mm_items=processor.info.parse_mm_data({"audio": audios}),
    )
    assert config.get_multimodal_config().get_limit_per_prompt("audio") == 999
    assert len(inputs["mm_kwargs"]["audio"]) == len(audios)


@pytest.mark.parametrize(
    "model,samples,options,limit,frames",
    [
        (_QWEN2, 16_000, {"max_length": np.int64(32_000)}, 2_000_000, 200),
        (
            _QWEN2,
            480_000,
            {"max_length": 320_000, "pad_to_multiple_of": 320_000, "truncation": False},
            25_000_000,
            3000,
        ),
        (_ASR, 16_000, {"max_length": 560_000}, 1_000_000, 100),
        (_ASR, 16_000, {"padding": "max_length"}, 20_000_000, 3000),
        (
            _ASR,
            16_000,
            {"padding": "max_length", "max_length": np.int64(32_000)},
            2_000_000,
            200,
        ),
        (_ASR + "-hf", 16_001, {}, 900_000, 100),
    ],
)
def test_budget_uses_effective_padding(
    monkeypatch, model, samples, options, limit, frames
):
    monkeypatch.setenv(_BUDGET, str(limit))
    config = ModelConfig(model, dtype="float32")
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    inputs = processor(
        processor.dummy_inputs.get_dummy_text({"audio": 1}),
        mm_items=processor.info.parse_mm_data({"audio": np.zeros(samples, np.float32)}),
        hf_processor_mm_kwargs={"audio_kwargs": options},
    )
    assert inputs["mm_kwargs"].get_data()["feature_attention_mask"].shape == (1, frames)


@pytest.mark.parametrize(
    "model,options,limit",
    [
        (_QWEN2, {"max_length": 560_000}, 20_000_000),
        (_QWEN2, {"common_kwargs": {"max_length": 560_000}}, 20_000_000),
        (
            _ASR,
            {"common_kwargs": {"padding": "max_length", "max_length": 560_000}},
            20_000_000,
        ),
        (
            _ASR,
            {"audio_kwargs": {"padding": "max_length", "max_length": 560_000}},
            20_000_000,
        ),
        # Peak log-Mel scaling precedes padding 2950 frames to 3000.
        (
            _ASR + "-hf",
            {"audio_kwargs": {"padding": "max_length", "max_length": 472_000}},
            17_000_000,
        ),
    ],
)
def test_budget_counts_configured_padding(monkeypatch, model, options, limit):
    monkeypatch.setenv(_BUDGET, str(limit))
    config = ModelConfig(model, dtype="float32", mm_processor_kwargs=options)
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    with pytest.raises(VLLMValidationError, match="preprocessing exceeds"):
        processor(
            processor.dummy_inputs.get_dummy_text({"audio": 1}),
            mm_items=processor.info.parse_mm_data(
                {"audio": np.zeros(16000, np.float32)}
            ),
        )


@pytest.mark.parametrize("model", [_QWEN2, _ASR])
@pytest.mark.parametrize("key,value", [("max_length", -1), ("pad_to_multiple_of", 0)])
def test_budget_rejects_invalid_padding(model, key, value):
    processor = MULTIMODAL_REGISTRY.create_processor(ModelConfig(model))
    with pytest.raises(VLLMValidationError, match=key):
        processor(
            processor.dummy_inputs.get_dummy_text({"audio": 1}),
            mm_items=processor.info.parse_mm_data(
                {"audio": np.zeros(16_001, np.float32)}
            ),
            hf_processor_mm_kwargs={
                "audio_kwargs": {
                    "padding": "max_length",
                    "truncation": True,
                    key: value,
                }
            },
        )


@pytest.mark.parametrize(
    "samples,count,limit",
    [
        (1600, 1, 100_000),  # Mel filter bank and Hann window
        (16_000, 10, 2_500_000),  # Retained sample-sized attention masks
    ],
)
def test_asr_budget_counts_extractor_buffers(monkeypatch, samples, count, limit):
    monkeypatch.setenv(_BUDGET, str(limit))
    processor = MULTIMODAL_REGISTRY.create_processor(ModelConfig(_ASR, dtype="float32"))
    audios = [np.zeros(samples, np.float32)] * count
    with pytest.raises(VLLMValidationError, match="preprocessing exceeds"):
        processor(
            processor.dummy_inputs.get_dummy_text({"audio": count}),
            mm_items=processor.info.parse_mm_data({"audio": audios}),
        )


def test_asr_common_window_overrides_ignored_flat_option(monkeypatch):
    monkeypatch.setenv(_BUDGET, "900000")
    processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(_ASR + "-hf", dtype="float32")
    )
    with pytest.raises(VLLMValidationError, match="preprocessing exceeds"):
        processor(
            processor.dummy_inputs.get_dummy_text({"audio": 1}),
            mm_items=processor.info.parse_mm_data(
                {"audio": np.zeros(16000, np.float32)}
            ),
            hf_processor_mm_kwargs={
                "common_kwargs": {"n_window": 1000},
                "n_window": 25,
            },
        )


def test_asr_common_padding_does_not_change_defaults(monkeypatch):
    monkeypatch.setenv(_BUDGET, "1000000")
    processor = MULTIMODAL_REGISTRY.create_processor(ModelConfig(_ASR, dtype="float32"))
    prompt = processor.dummy_inputs.get_dummy_text({"audio": 1})
    items = processor.info.parse_mm_data({"audio": np.zeros(16000, np.float32)})
    with pytest.raises(VLLMValidationError, match="preprocessing exceeds"):
        processor(
            prompt,
            mm_items=items,
            hf_processor_mm_kwargs={"common_kwargs": {"padding": "max_length"}},
        )
    processor(
        prompt,
        mm_items=items,
        hf_processor_mm_kwargs={
            "common_kwargs": {"padding": "max_length"},
            "audio_kwargs": {"max_length": 16000},
        },
    )
    inputs = processor(prompt, mm_items=items)
    assert inputs["mm_kwargs"].get_data()["feature_attention_mask"].shape == (1, 100)


def test_qwen2_budget_counts_untruncated_audio(monkeypatch):
    monkeypatch.setenv(_BUDGET, "25000000")
    processor = MULTIMODAL_REGISTRY.create_processor(ModelConfig(_QWEN2))
    prompt = processor.dummy_inputs.get_dummy_text({"audio": 1})
    items = processor.info.parse_mm_data({"audio": np.zeros(60 * 16000, np.float32)})
    inputs = processor(prompt, mm_items=items)
    assert inputs["mm_kwargs"].get_data()["input_features"].shape[-1] == 3000
    with pytest.raises(VLLMValidationError, match="Qwen2-Audio preprocessing exceeds"):
        processor(
            prompt,
            mm_items=items,
            hf_processor_mm_kwargs={"audio_kwargs": {"truncation": False}},
        )


@pytest.mark.parametrize(
    "model,samples,limit,lower_limit",
    [(_QWEN2, 480_000, 21_000_000, 19_000_000), (_ASR, 16_000, 1_000_000, 500_000)],
)
@pytest.mark.parametrize(
    "cache_cls", [MultiModalProcessorOnlyCache, LruKeyReplicatedSenderCache]
)
def test_budget_counts_cached_clips(
    monkeypatch, model, samples, limit, lower_limit, cache_cls
):
    monkeypatch.setenv(_BUDGET, str(limit))
    config = ModelConfig(model, dtype="float32")
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    cache = cache_cls(config)
    prompt = processor.dummy_inputs.get_dummy_text({"audio": 1})
    items = processor.info.parse_mm_data({"audio": np.zeros(samples, np.float32)})
    uuids = {"audio": ["clip"]}
    inputs = processor(prompt, mm_items=items, mm_uuid_items=uuids, cache=cache)
    assert cache.is_cached(inputs["mm_hashes"]["audio"]) == [True]
    cached = processor.info.parse_mm_data({"audio": [None]})
    reused = processor(prompt, mm_items=cached, mm_uuid_items=uuids, cache=cache)
    assert reused["prompt_token_ids"] == inputs["prompt_token_ids"]

    # A zero-length estimate fits, but the cached clip does not.
    monkeypatch.setenv(_BUDGET, str(lower_limit))
    for data in (items, cached):
        with pytest.raises(VLLMValidationError, match="preprocessing exceeds"):
            processor(prompt, mm_items=data, mm_uuid_items=uuids, cache=cache)


def test_audio_budget_tracks_shm_eviction(monkeypatch):
    # Each Qwen2 feature tensor occupies about 1.5 MiB.
    config = ModelConfig(
        _QWEN2,
        dtype="float32",
        mm_processor_cache_type="shm",
        mm_shm_cache_max_object_size_mb=2,
        mm_processor_cache_gb=2 * MiB_bytes / GiB_bytes,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    prompt = processor.dummy_inputs.get_dummy_text({"audio": 1})
    vllm_config = VllmConfig(model_config=config)
    sender = ShmObjectStoreSenderCache(vllm_config)
    receiver = ShmObjectStoreReceiverCache(vllm_config, mp.Lock())

    def process(uuid, audio):
        inputs = processor(
            prompt,
            mm_items=processor.info.parse_mm_data({"audio": [audio]}),
            mm_uuid_items={"audio": [uuid]},
            cache=sender,
        )
        key = inputs["mm_hashes"]["audio"][0]
        receiver.get_and_update_item(inputs["mm_kwargs"]["audio"][0], key)
        return key

    try:
        audio = np.zeros(480_000, np.float32)
        key = process("a", audio)
        assert process("a", None) == key
        monkeypatch.setenv(_BUDGET, "19000000")
        with pytest.raises(VLLMValidationError, match="preprocessing exceeds"):
            process("a", None)
        process("b", audio[:16_000])
        assert not sender.is_cached_item(key)
        with pytest.raises(ValueError, match="Cache miss for audio at index 0"):
            process("a", None)
    finally:
        receiver._shm_cache.close()
        sender.close()


@pytest.mark.parametrize("model", [_QWEN2, _ASR])
@pytest.mark.parametrize("use_cache", [False, True])
def test_missing_audio_reports_all_indices(monkeypatch, model, use_cache):
    monkeypatch.setenv(_BUDGET, "1")
    config = ModelConfig(model)
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    with pytest.raises(ValueError, match="Cache miss for audio at index 0, 1"):
        processor(
            processor.dummy_inputs.get_dummy_text({"audio": 2}),
            mm_items=processor.info.parse_mm_data({"audio": [None, None]}),
            mm_uuid_items={"audio": ["a", "b"]},
            cache=MultiModalProcessorOnlyCache(config) if use_cache else None,
        )


@pytest.mark.parametrize("model", [_QWEN2, _ASR])
def test_budget_skips_empty_audio(monkeypatch, model):
    monkeypatch.setenv(_BUDGET, "1")
    config = ModelConfig(model)
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    inputs = processor(
        [1, 2],
        mm_items=processor.info.parse_mm_data({"audio": []}),
        cache=MultiModalProcessorOnlyCache(config),
    )
    assert inputs["prompt_token_ids"] == [1, 2]


@pytest.mark.parametrize("model", [_QWEN2, _ASR])
def test_budget_allows_profiling(monkeypatch, model):
    monkeypatch.setenv(_BUDGET, "1")
    processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model, dtype="float32")
    )
    inputs = processor.get_dummy_mm_inputs({"audio": 1})
    assert inputs["mm_kwargs"].get_data()["feature_attention_mask"].shape == (1, 3000)
