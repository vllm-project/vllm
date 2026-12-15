# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for two-stage multi-threaded offline rendering (`renderer_num_workers > 1`)."""

import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from vllm.config.multimodal import MultiModalConfig
from vllm.entrypoints.common.offline import OfflineInferenceMixin
from vllm.models.muse_spark.common.processor import (
    MuseSparkOmniMultiModalProcessor,
    MuseSparkOmniProcessingInfo,
    PreprocessConfig,
)
from vllm.multimodal.cache import (
    LruKeyReplicatedReceiverCache,
    LruKeyReplicatedSenderCache,
    MultiModalProcessorOnlyCache,
)
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalKwargsItems,
)
from vllm.multimodal.registry import MultiModalTimingRegistry
from vllm.renderers.base import BaseRenderer, _SwappableExecutor
from vllm.renderers.params import ChatParams, TokenizeParams
from vllm.sampling_params import SamplingParams
from vllm.tokenizers.hf import ThreadSafeHFTokenizerMixin
from vllm.utils.counter import AtomicCounter, Counter
from vllm.utils.jit_monitor import numba_workqueue_threading_layer
from vllm.utils.mem_constants import GiB_bytes
from vllm.utils.torch_utils import set_default_torch_num_threads


class _BaseMockTokenizer:
    """Deterministic whitespace tokenizer supporting Muse Spark image tokens."""

    _VOCAB = {
        "<|image_start|>": 100,
        "<|image_end|>": 101,
        "<|patch|>": 102,
    }

    def __init__(self, *, assert_main_thread: bool = False) -> None:
        self._assert_main_thread = assert_main_thread
        self.all_special_ids = [100, 101, 102]
        self.is_fast = False
        self.max_chars_per_token = 16

    def _check_thread(self) -> None:
        if self._assert_main_thread:
            assert threading.current_thread() is threading.main_thread(), (
                "Non-thread-safe tokenizer was called off the main thread"
            )

    def get_vocab(self) -> dict[str, int]:
        return self._VOCAB

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        del add_special_tokens
        self._check_thread()
        if text in self._VOCAB:
            return [self._VOCAB[text]]
        ids: list[int] = []
        for tok in text.split():
            if tok in self._VOCAB:
                ids.append(self._VOCAB[tok])
            else:
                ids.append(200 + (sum(ord(c) for c in tok) % 500))
        return ids

    def decode(self, token_ids: list[int], **kwargs: Any) -> str:
        del kwargs
        self._check_thread()
        rev = {v: k for k, v in self._VOCAB.items()}
        return " ".join(rev.get(tid, f"t{tid}") for tid in token_ids)

    def __call__(self, text: str, **kwargs: Any) -> dict[str, list[int]]:
        del kwargs
        return {"input_ids": self.encode(text)}


class _ThreadSafeMockTokenizer(_BaseMockTokenizer, ThreadSafeHFTokenizerMixin):
    """Tokenizer that advertises thread safety via `ThreadSafeHFTokenizerMixin`."""

    def __init__(self) -> None:
        super().__init__(assert_main_thread=False)
        self.is_fast = True
        self.thread_ids: set[int] = set()
        self._lock = threading.Lock()

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        with self._lock:
            self.thread_ids.add(threading.get_ident())
        return super().encode(text, add_special_tokens=add_special_tokens)


class _TestRenderer(BaseRenderer[Any]):
    """Lightweight BaseRenderer backed by MuseSparkOmniMultiModalProcessor."""

    def __init__(
        self,
        *,
        num_workers: int,
        tokenizer: Any,
        cache_gb: float = 0.25,
        enable_prefix_caching: bool = True,
        processor_cls: type[MuseSparkOmniMultiModalProcessor] = (
            MuseSparkOmniMultiModalProcessor
        ),
    ) -> None:
        mm_config = MultiModalConfig(
            mm_processor_cache_gb=cache_gb,
            enable_mm_embeds=False,
        )
        model_config = SimpleNamespace(
            model="test/muse-spark",
            revision=None,
            max_model_len=4096,
            encoder_config={},
            multimodal_config=mm_config,
            renderer_num_workers=num_workers,
            enable_prompt_embeds=False,
            is_encoder_decoder=False,
            is_multimodal_model=True,
            supports_multimodal_inputs=True,
            runner_type="generate",
            get_multimodal_config=lambda: mm_config,
            get_inputs_embeds_size=lambda: None,
        )
        vllm_config = SimpleNamespace(
            model_config=model_config,
            cache_config=SimpleNamespace(enable_prefix_caching=enable_prefix_caching),
            parallel_config=SimpleNamespace(_api_process_rank=0),
            observability_config=None,
        )
        self.config = vllm_config  # type: ignore[assignment]
        self.model_config = model_config  # type: ignore[assignment]
        self.api_process_rank = 0
        self.tokenizer = tokenizer
        self.chat_template_config = None
        self._executor = _SwappableExecutor(max_workers=num_workers)
        self._mm_executor = ThreadPoolExecutor(max_workers=1)
        self._mm_req_counter = AtomicCounter()
        self._mm_timing_registry = MultiModalTimingRegistry(None)
        self._pending_mm_cache_invalidations = set()
        self._mm_cache_invalidation_lock = threading.Lock()
        self._mm_cache_stats = None

        if cache_gb > 0:
            self._mm_processor_cache = LruKeyReplicatedSenderCache(model_config)  # type: ignore[arg-type]
            self._mm_processor_only_cache = MultiModalProcessorOnlyCache(model_config)  # type: ignore[arg-type]
        else:
            self._mm_processor_cache = None
            self._mm_processor_only_cache = None

        info = MuseSparkOmniProcessingInfo.__new__(MuseSparkOmniProcessingInfo)
        info.__dict__["processor_config"] = {}
        info.__dict__["preprocess_config"] = PreprocessConfig()
        info.ctx = SimpleNamespace(
            model_config=model_config,
            tokenizer=tokenizer,
            get_mm_config=lambda: mm_config,
            get_tokenizer=lambda: tokenizer,
        )
        info.get_supported_mm_limits = lambda: {"image": None, "video": None}
        processor = processor_cls.__new__(processor_cls)
        processor.info = info
        self.mm_processor = processor

    def render_messages(
        self,
        messages: list[Any],
        params: ChatParams,
    ) -> tuple[list[Any], Any]:
        del params
        text = messages[0]["content"]
        mm_data = messages[0].get("mm_data")
        prompt: dict[str, Any] = {"prompt": text}
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        return messages, prompt

    def close(self) -> None:
        self._executor.shutdown(wait=True)
        self._mm_executor.shutdown(wait=True)


def _make_images(count: int, seed: int = 0) -> list[Image.Image]:
    rng = np.random.default_rng(seed)
    images: list[Image.Image] = []
    for i in range(count):
        h = 64 + (i % 4) * 16
        w = 80 + (i % 3) * 16
        if i % 3 == 0:
            arr = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
            images.append(Image.fromarray(arr, "RGBA"))
        else:
            arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
            images.append(Image.fromarray(arr, "RGB"))
    return images


def _assert_engine_inputs_equal(
    actual: list[dict[str, Any]],
    expected: list[dict[str, Any]],
) -> None:
    assert len(actual) == len(expected)
    for act, exp in zip(actual, expected):
        assert act["type"] == exp["type"]
        assert act["prompt_token_ids"] == exp["prompt_token_ids"]
        assert act.get("prompt") == exp.get("prompt")
        if exp["type"] == "multimodal":
            assert act["mm_hashes"] == exp["mm_hashes"]
            assert act["mm_placeholders"] == exp["mm_placeholders"]
            act_kw = act["mm_kwargs"]
            exp_kw = exp["mm_kwargs"]
            assert isinstance(act_kw, MultiModalKwargsItems)
            assert isinstance(exp_kw, MultiModalKwargsItems)
            assert act_kw.keys() == exp_kw.keys()
            for mod in exp_kw:
                assert len(act_kw[mod]) == len(exp_kw[mod])
                for act_item, exp_item in zip(act_kw[mod], exp_kw[mod]):
                    if exp_item is None:
                        assert act_item is None
                        continue
                    assert act_item is not None
                    assert act_item.keys() == exp_item.keys()
                    for k in exp_item:
                        assert act_item[k].field == exp_item[k].field
                        if isinstance(exp_item[k].data, torch.Tensor):
                            assert torch.equal(act_item[k].data, exp_item[k].data)
                        else:
                            assert act_item[k].data == exp_item[k].data


def _simulate_p1_receiver(
    receiver: LruKeyReplicatedReceiverCache,
    engine_inputs: list[dict[str, Any]],
) -> None:
    """Replay P0 outputs into P1 receiver cache to verify P0/P1 order parity."""
    for eng_in in engine_inputs:
        if eng_in["type"] != "multimodal" or eng_in.get("skip_mm_cache"):
            continue
        features: list[MultiModalFeatureSpec] = []
        for mod, hashes in eng_in["mm_hashes"].items():
            for idx, h in enumerate(hashes):
                features.append(
                    MultiModalFeatureSpec(
                        data=eng_in["mm_kwargs"][mod][idx],
                        modality=mod,
                        identifier=h,
                        mm_position=eng_in["mm_placeholders"][mod][idx],
                        mm_hash=h,
                    )
                )
        resolved = receiver.get_and_update_features(features)
        assert all(f.data is not None for f in resolved)


def test_parallel_render_matches_serial_multimodal_and_text() -> None:
    images = _make_images(10, seed=7)
    prompts: list[dict[str, Any]] = []
    for i, img in enumerate(images):
        if i % 3 == 1:
            prompts.append({"prompt": f"plain text prompt number {i}"})
        else:
            prompts.append(
                {
                    "prompt": f"describe <|patch|> item {i}",
                    "multi_modal_data": {"image": img},
                }
            )

    r1 = _TestRenderer(num_workers=1, tokenizer=_ThreadSafeMockTokenizer())
    r4 = _TestRenderer(num_workers=4, tokenizer=_ThreadSafeMockTokenizer())
    try:
        # Exercise OfflineInferenceMixin._add_completion_requests end-to-end.
        def _run_offline(renderer: _TestRenderer) -> tuple[list[str], list[Any]]:
            recorded: list[tuple[str, Any]] = []

            class _FakeEngine:
                vllm_config = SimpleNamespace(lora_config=None)

                def add_request(self, request_id, prompt, params, **kwargs):
                    del params, kwargs
                    recorded.append((request_id, prompt))
                    return request_id

                def abort_request(self, request_ids, internal=False):
                    del request_ids, internal

            mixin = OfflineInferenceMixin.__new__(OfflineInferenceMixin)
            mixin.renderer = renderer
            mixin.model_config = renderer.model_config
            mixin.llm_engine = _FakeEngine()  # type: ignore[assignment]
            mixin.request_counter = Counter()
            req_ids = mixin._add_completion_requests(
                prompts, SamplingParams(max_tokens=4), use_tqdm=False
            )
            return req_ids, [p for _, p in recorded]

        ids_1, out_1 = _run_offline(r1)
        ids_4, out_4 = _run_offline(r4)

        assert ids_1 == ids_4 == [str(i) for i in range(len(prompts))]
        _assert_engine_inputs_equal(out_4, out_1)
    finally:
        r1.close()
        r4.close()


def test_parallel_render_cache_dedup_cross_batch_lru_and_skip_mm_cache() -> None:
    imgs = _make_images(6, seed=11)
    # Batch 1 repeats imgs[0] and imgs[1] across multiple prompts.
    batch1 = [
        {"prompt": f"q {i} <|patch|>", "multi_modal_data": {"image": img}}
        for i, img in enumerate(
            [imgs[0], imgs[1], imgs[0], imgs[2], imgs[1], imgs[3], imgs[0]]
        )
    ]
    # Batch 2 mixes hits from batch 1 with fresh images.
    batch2 = [
        {"prompt": f"q2 {i} <|patch|>", "multi_modal_data": {"image": img}}
        for i, img in enumerate([imgs[2], imgs[4], imgs[0], imgs[5], imgs[4]])
    ]

    preprocess_calls = 0
    call_lock = threading.Lock()

    class _CountingProcessor(MuseSparkOmniMultiModalProcessor):
        def _apply_hf_processor_main(self, mm_items, hf_kwargs):
            nonlocal preprocess_calls
            if "image" in mm_items:
                with call_lock:
                    preprocess_calls += len(mm_items["image"])
            return super()._apply_hf_processor_main(mm_items, hf_kwargs)

    r1 = _TestRenderer(num_workers=1, tokenizer=_ThreadSafeMockTokenizer())
    r4 = _TestRenderer(
        num_workers=4,
        tokenizer=_ThreadSafeMockTokenizer(),
        processor_cls=_CountingProcessor,
    )
    receiver_1 = LruKeyReplicatedReceiverCache(r1.model_config)  # type: ignore[arg-type]
    receiver_4 = LruKeyReplicatedReceiverCache(r4.model_config)  # type: ignore[arg-type]
    try:
        out1_b1 = list(r1.iter_render_cmpl(batch1))
        out4_b1 = list(r4.iter_render_cmpl(batch1))
        _assert_engine_inputs_equal(out4_b1, out1_b1)
        _simulate_p1_receiver(receiver_1, out1_b1)
        _simulate_p1_receiver(receiver_4, out4_b1)
        # In-batch dedup should avoid computing all 7 images (only 4 unique).
        assert preprocess_calls <= 5

        calls_after_b1 = preprocess_calls
        out1_b2 = list(r1.iter_render_cmpl(batch2))
        out4_b2 = list(r4.iter_render_cmpl(batch2))
        _assert_engine_inputs_equal(out4_b2, out1_b2)
        _simulate_p1_receiver(receiver_1, out1_b2)
        _simulate_p1_receiver(receiver_4, out4_b2)
        # imgs[0] and imgs[2] were cached from batch 1; only 4 and 5 are new.
        assert preprocess_calls - calls_after_b1 <= 3

        # skip_mm_cache=True must mark outputs and leave _mm_processor_cache untouched.
        fresh_imgs = _make_images(3, seed=99)
        skip_batch = [
            {"prompt": f"skip {i} <|patch|>", "multi_modal_data": {"image": img}}
            for i, img in enumerate(fresh_imgs)
        ]
        skip_out = list(r4.iter_render_cmpl(skip_batch, skip_mm_cache=True))
        assert all(item.get("skip_mm_cache") is True for item in skip_out)
        assert r4._mm_processor_cache is not None
        for item in skip_out:
            for h in item["mm_hashes"]["image"]:
                assert not r4._mm_processor_cache.is_cached_item(h)
    finally:
        r1.close()
        r4.close()


def test_parallel_render_tiny_lru_eviction_preserves_p0_p1_order() -> None:
    """Tiny LRU evictions mid-batch must match serial P0/P1 order exactly."""
    imgs = _make_images(8, seed=21)
    # Revisit imgs[0] after enough items to force LRU eviction inside the window.
    seq = [imgs[0], imgs[1], imgs[2], imgs[3], imgs[0], imgs[4], imgs[1], imgs[5]]
    prompts = [
        {"prompt": f"tiny {i} <|patch|>", "multi_modal_data": {"image": img}}
        for i, img in enumerate(seq)
    ]
    # ~120 KiB holds ~2 images at 96x128 fp32, forcing mid-window evictions.
    tiny_gb = (120 * 1024) / GiB_bytes
    r1 = _TestRenderer(
        num_workers=1, tokenizer=_ThreadSafeMockTokenizer(), cache_gb=tiny_gb
    )
    r4 = _TestRenderer(
        num_workers=4, tokenizer=_ThreadSafeMockTokenizer(), cache_gb=tiny_gb
    )
    receiver_1 = LruKeyReplicatedReceiverCache(r1.model_config)  # type: ignore[arg-type]
    receiver_4 = LruKeyReplicatedReceiverCache(r4.model_config)  # type: ignore[arg-type]
    try:
        out_1 = list(r1.iter_render_cmpl(prompts))
        out_4 = list(r4.iter_render_cmpl(prompts))
        _assert_engine_inputs_equal(out_4, out_1)
        _simulate_p1_receiver(receiver_1, out_1)
        _simulate_p1_receiver(receiver_4, out_4)
    finally:
        r1.close()
        r4.close()


def test_non_thread_safe_tokenizer_falls_back_to_main_thread() -> None:
    imgs = _make_images(6, seed=31)
    prompts = [
        {"prompt": f"slow tok {i} <|patch|>", "multi_modal_data": {"image": img}}
        for i, img in enumerate(imgs)
    ]
    worker_threads: set[int] = set()
    lock = threading.Lock()

    class _TrackingProcessor(MuseSparkOmniMultiModalProcessor):
        def _apply_hf_processor_main(self, mm_items, hf_kwargs):
            with lock:
                worker_threads.add(threading.get_ident())
            return super()._apply_hf_processor_main(mm_items, hf_kwargs)

    r1 = _TestRenderer(
        num_workers=1, tokenizer=_BaseMockTokenizer(assert_main_thread=True)
    )
    r4 = _TestRenderer(
        num_workers=4,
        tokenizer=_BaseMockTokenizer(assert_main_thread=True),
        processor_cls=_TrackingProcessor,
    )
    try:
        out_1 = list(r1.iter_render_cmpl(prompts))
        out_4 = list(r4.iter_render_cmpl(prompts))
        _assert_engine_inputs_equal(out_4, out_1)
        # MM preprocessing still ran off the main thread.
        assert any(tid != threading.main_thread().ident for tid in worker_threads)
    finally:
        r1.close()
        r4.close()


def test_worker_exception_propagates_and_restores_torch_num_threads() -> None:
    imgs = _make_images(8, seed=41)
    prompts = [
        {"prompt": f"err {i} <|patch|>", "multi_modal_data": {"image": img}}
        for i, img in enumerate(imgs)
    ]
    fail_on_call = 3
    seen = 0
    seen_lock = threading.Lock()

    class _FailingProcessor(MuseSparkOmniMultiModalProcessor):
        def _apply_hf_processor_main(self, mm_items, hf_kwargs):
            nonlocal seen
            with seen_lock:
                seen += 1
                idx = seen
            if idx == fail_on_call:
                raise RuntimeError("injected preprocess failure")
            return super()._apply_hf_processor_main(mm_items, hf_kwargs)

    orig_threads = torch.get_num_threads()
    target_threads = 2 if orig_threads == 1 else orig_threads
    torch.set_num_threads(target_threads)
    r4 = _TestRenderer(
        num_workers=4,
        tokenizer=_ThreadSafeMockTokenizer(),
        processor_cls=_FailingProcessor,
    )
    try:
        with pytest.raises(RuntimeError, match="injected preprocess failure"):
            list(r4.iter_render_cmpl(prompts))
        assert torch.get_num_threads() == target_threads
    finally:
        r4.close()
        torch.set_num_threads(orig_threads)


def test_set_default_torch_num_threads_concurrent_and_exception_safe() -> None:
    orig_threads = torch.get_num_threads()
    baseline = 2 if orig_threads == 1 else orig_threads
    torch.set_num_threads(baseline)
    barrier = threading.Barrier(4, timeout=5.0)
    errors: list[Exception] = []

    def _worker(should_fail: bool) -> None:
        try:
            with set_default_torch_num_threads(1):
                assert torch.get_num_threads() == 1
                barrier.wait()
                if should_fail:
                    raise ValueError("thread error")
        except ValueError:
            pass
        except Exception as exc:
            errors.append(exc)

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_worker, i == 0) for i in range(4)]
            for fut in futs:
                fut.result()
        assert not errors
        assert torch.get_num_threads() == baseline
    finally:
        torch.set_num_threads(orig_threads)


def test_parallel_render_without_mm_cache() -> None:
    """When both MM cache and prefix cache are off, parallel matches serial."""
    imgs = _make_images(10, seed=55)
    prompts = [
        {"prompt": f"nocache {i} <|patch|>", "multi_modal_data": {"image": img}}
        for i, img in enumerate(imgs)
    ]
    r1 = _TestRenderer(
        num_workers=1,
        tokenizer=_ThreadSafeMockTokenizer(),
        cache_gb=0.0,
        enable_prefix_caching=False,
    )
    r4 = _TestRenderer(
        num_workers=4,
        tokenizer=_ThreadSafeMockTokenizer(),
        cache_gb=0.0,
        enable_prefix_caching=False,
    )
    try:
        out_1 = list(r1.iter_render_cmpl(prompts))
        out_4 = list(r4.iter_render_cmpl(prompts))
        _assert_engine_inputs_equal(out_4, out_1)
    finally:
        r1.close()
        r4.close()


def test_parallel_render_concurrency_and_bounded_sliding_window() -> None:
    imgs = _make_images(48, seed=51)
    prompts = [
        {"prompt": f"stress {i} <|patch|>", "multi_modal_data": {"image": img}}
        for i, img in enumerate(imgs)
    ]
    barrier = threading.Barrier(4, timeout=5.0)
    active = 0
    max_active = 0
    started = 0
    yielded = 0
    max_in_flight = 0
    state_lock = threading.Lock()

    class _BarrierProcessor(MuseSparkOmniMultiModalProcessor):
        def _apply_hf_processor_main(self, mm_items, hf_kwargs):
            nonlocal active, max_active, started, max_in_flight
            with state_lock:
                started += 1
                my_idx = started
                active += 1
                max_active = max(max_active, active)
                max_in_flight = max(max_in_flight, started - yielded)
            try:
                if my_idx <= 4:
                    # Proves 4 worker threads truly execute concurrently.
                    barrier.wait()
                return super()._apply_hf_processor_main(mm_items, hf_kwargs)
            finally:
                with state_lock:
                    active -= 1

    r1 = _TestRenderer(num_workers=1, tokenizer=_ThreadSafeMockTokenizer())
    r4 = _TestRenderer(
        num_workers=4,
        tokenizer=_ThreadSafeMockTokenizer(),
        processor_cls=_BarrierProcessor,
    )
    r8 = _TestRenderer(num_workers=8, tokenizer=_ThreadSafeMockTokenizer())
    try:
        out_1 = list(r1.iter_render_cmpl(prompts))
        out_4: list[dict[str, Any]] = []
        for item in r4.iter_render_cmpl(prompts):
            out_4.append(item)
            with state_lock:
                yielded += 1
        out_8 = list(r8.iter_render_cmpl(prompts))
        _assert_engine_inputs_equal(out_4, out_1)
        _assert_engine_inputs_equal(out_8, out_1)
        assert max_active == 4
        # Bounded sliding window caps in-flight prompts to 2 * workers (+1 as next
        # prompt is submitted right before the popped item is yielded).
        assert max_in_flight <= 4 * 2 + 1
    finally:
        r1.close()
        r4.close()
        r8.close()


def test_numba_workqueue_threading_layer_serializes_and_releases_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_numba = SimpleNamespace(config=SimpleNamespace(THREADING_LAYER="default"))
    monkeypatch.setitem(sys.modules, "numba", fake_numba)
    monkeypatch.delenv("NUMBA_THREADING_LAYER", raising=False)

    active = 0
    max_active = 0
    lock = threading.Lock()

    def _enter(should_raise: bool) -> None:
        nonlocal active, max_active
        with numba_workqueue_threading_layer():
            assert os.environ.get("NUMBA_THREADING_LAYER") == "workqueue"
            assert fake_numba.config.THREADING_LAYER == "workqueue"
            with lock:
                active += 1
                max_active = max(max_active, active)
            try:
                time.sleep(0.01)
                if should_raise:
                    raise RuntimeError("inside numba")
            finally:
                with lock:
                    active -= 1

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_enter, i == 0) for i in range(6)]
        with pytest.raises(RuntimeError, match="inside numba"):
            futs[0].result()
        for fut in futs[1:]:
            fut.result()

    assert max_active == 1
    assert "NUMBA_THREADING_LAYER" not in os.environ
    assert fake_numba.config.THREADING_LAYER == "default"


def test_parallel_render_chat_matches_serial() -> None:
    imgs = _make_images(6, seed=61)
    conversations = [
        [{"role": "user", "content": f"chat {i} <|patch|>", "mm_data": {"image": img}}]
        for i, img in enumerate(imgs)
    ]
    chat_params = ChatParams()
    tok_params = TokenizeParams(max_total_tokens=4096)

    for tok_factory in (
        _ThreadSafeMockTokenizer,
        lambda: _BaseMockTokenizer(assert_main_thread=True),
    ):
        r1 = _TestRenderer(num_workers=1, tokenizer=tok_factory())
        r4 = _TestRenderer(num_workers=4, tokenizer=tok_factory())
        try:
            out_1 = list(r1.iter_render_chat(conversations, chat_params, tok_params))
            out_4 = list(r4.iter_render_chat(conversations, chat_params, tok_params))
            _assert_engine_inputs_equal(out_4, out_1)
        finally:
            r1.close()
            r4.close()
