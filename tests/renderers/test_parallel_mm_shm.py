# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import multiprocessing
import os
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import patch

import numpy as np
import torch

from vllm.config.multimodal import MultiModalConfig
from vllm.config.observability import ObservabilityConfig
from vllm.multimodal.cache import (
    LruKeyReplicatedSenderCache,
    MultiModalProcessorOnlyCache,
    ShmObjectStoreReceiverCache,
    ShmObjectStoreSenderCache,
)
from vllm.multimodal.inputs import (
    MultiModalFieldElem,
    MultiModalKwargsItem,
    MultiModalSharedField,
)
from vllm.renderers import base as renderer_base
from vllm.renderers.hf import HfRenderer
from vllm.utils.jit_monitor import numba_workqueue_threading_layer
from vllm.utils.torch_utils import set_default_torch_num_threads


@dataclass(slots=True)
class _MockHFConfig:
    model_type: str = "any"


@dataclass(slots=True)
class _MockModelConfig:
    multimodal_config: MultiModalConfig
    renderer_num_workers: int = 2
    runner_type: str = "generate"
    model: str = "openai-community/gpt2"
    tokenizer: str = "openai-community/gpt2"
    trust_remote_code: bool = False
    tokenizer_revision: Any = None
    tokenizer_mode: str = "auto"
    hf_config: _MockHFConfig = field(default_factory=_MockHFConfig)
    encoder_config: dict[str, Any] | None = None
    enable_prompt_embeds: bool = False
    skip_tokenizer_init: bool = False
    is_encoder_decoder: bool = False
    is_multimodal_model: bool = True
    supports_multimodal_inputs: bool = True
    hidden_size: int = 768
    dtype: torch.dtype = torch.float32

    def get_multimodal_config(self) -> MultiModalConfig:
        return self.multimodal_config

    def get_hidden_size(self) -> int:
        return self.hidden_size


@dataclass(slots=True)
class _MockParallelConfig:
    _api_process_rank: int = 0
    _api_process_count: int = 1
    data_parallel_size: int = 1
    data_parallel_external_lb: bool = False
    world_size: int = 1


@dataclass(slots=True)
class _MockVllmConfig:
    model_config: _MockModelConfig
    parallel_config: _MockParallelConfig = field(default_factory=_MockParallelConfig)
    observability_config: ObservabilityConfig = field(
        default_factory=ObservabilityConfig
    )
    ec_transfer_config: Any = None


@dataclass(slots=True)
class _DummyTokenizer:
    truncation_side: str = "left"
    max_chars_per_token: int = 1
    is_fast: bool = False


class _DummyProcessorInfo:
    def parse_mm_data(self, mm_data: Any) -> dict[str, Any]:
        return {}


class _DummyProcessor:
    def __init__(self, on_apply) -> None:
        self.info = _DummyProcessorInfo()
        self._on_apply = on_apply

    def apply(self, inputs: Any, timing_ctx: Any = None) -> dict[str, Any]:
        return self._on_apply(inputs)


def _make_vllm_config(
    *,
    cache_type: str = "shm",
    renderer_num_workers: int = 2,
    cache_gb: float = 2 / 1024,
    max_object_size_mb: int = 1,
    shm_name: str | None = None,
) -> _MockVllmConfig:
    mm_kwargs: dict[str, Any] = {
        "mm_processor_cache_type": cache_type,
        "mm_processor_cache_gb": cache_gb,
    }
    if cache_type == "shm":
        mm_kwargs["mm_shm_cache_max_object_size_mb"] = max_object_size_mb
        mm_kwargs["mm_shm_cache_buffer_name"] = (
            shm_name or f"vllm_test_mm_{uuid.uuid4().hex[:8]}"
        )
    mm_config = MultiModalConfig(**mm_kwargs)
    return _MockVllmConfig(
        model_config=_MockModelConfig(
            multimodal_config=mm_config,
            renderer_num_workers=renderer_num_workers,
        )
    )


def _dummy_mm_item(num_bytes: int, fill: int = 1) -> MultiModalKwargsItem:
    return MultiModalKwargsItem(
        {
            "pixel_values": MultiModalFieldElem(
                data=torch.full((num_bytes,), fill, dtype=torch.uint8),
                field=MultiModalSharedField(batch_size=1),
            )
        }
    )


def test_shm_sender_cache_enables_parallel_mm_processing(monkeypatch):
    barrier = threading.Barrier(2, timeout=5)
    processor = _DummyProcessor(
        lambda inputs: (barrier.wait(), {"prompt_token_ids": [1]})[1]
    )
    monkeypatch.setattr(
        renderer_base.mm_registry,
        "create_processor",
        lambda *args, **kwargs: processor,
    )

    renderer = HfRenderer(
        _make_vllm_config(cache_type="shm", renderer_num_workers=2),
        tokenizer=_DummyTokenizer(),
    )
    try:
        assert isinstance(renderer.mm_processor_cache, ShmObjectStoreSenderCache)
        assert renderer._mm_executor._max_workers == 2

        async def _run():
            return await asyncio.gather(
                renderer._process_multimodal_async("p1", {}, None, None, None),
                renderer._process_multimodal_async("p2", {}, None, None, None),
            )

        results = asyncio.run(_run())
        assert results == [{"prompt_token_ids": [1]}, {"prompt_token_ids": [1]}]
    finally:
        renderer.shutdown()


def test_lru_sender_cache_keeps_single_mm_worker(monkeypatch):
    processor = _DummyProcessor(lambda inputs: {"prompt_token_ids": [1]})
    monkeypatch.setattr(
        renderer_base.mm_registry,
        "create_processor",
        lambda *args, **kwargs: processor,
    )

    renderer = HfRenderer(
        _make_vllm_config(cache_type="lru", renderer_num_workers=2),
        tokenizer=_DummyTokenizer(),
    )
    try:
        assert isinstance(renderer.mm_processor_cache, LruKeyReplicatedSenderCache)
        assert renderer._mm_executor._max_workers == 1
    finally:
        renderer.shutdown()


def test_clear_mm_cache_waits_for_inflight_and_blocks_new_mm_processing(monkeypatch):
    events: list[str] = []
    req1_entered = threading.Event()
    release_req1 = threading.Event()
    clear_entered = threading.Event()
    release_clear = threading.Event()
    req2_entered = threading.Event()

    def on_apply(inputs: Any) -> dict[str, Any]:
        if inputs.prompt == "p1":
            events.append("req1_start")
            req1_entered.set()
            assert release_req1.wait(timeout=5)
            events.append("req1_end")
        else:
            events.append("req2_start")
            req2_entered.set()
            events.append("req2_end")
        return {"prompt_token_ids": [1]}

    processor = _DummyProcessor(on_apply)
    monkeypatch.setattr(
        renderer_base.mm_registry,
        "create_processor",
        lambda *args, **kwargs: processor,
    )

    renderer = HfRenderer(
        _make_vllm_config(cache_type="shm", renderer_num_workers=3),
        tokenizer=_DummyTokenizer(),
    )
    try:
        cache = renderer.mm_processor_cache
        assert cache is not None
        orig_clear = cache.clear_cache

        def tracked_clear() -> None:
            events.append("clear_start")
            clear_entered.set()
            assert release_clear.wait(timeout=5)
            orig_clear()
            events.append("clear_end")

        monkeypatch.setattr(cache, "clear_cache", tracked_clear)

        async def _run():
            req1 = renderer._process_multimodal_async("p1", {}, None, None, None)
            assert await asyncio.to_thread(req1_entered.wait, 5)

            clear_task = renderer._clear_mm_cache_async()
            assert not await asyncio.to_thread(clear_entered.wait, 0.05)

            release_req1.set()
            await req1
            assert await asyncio.to_thread(clear_entered.wait, 5)

            req2 = renderer._process_multimodal_async("p2", {}, None, None, None)
            assert not await asyncio.to_thread(req2_entered.wait, 0.05)

            release_clear.set()
            await asyncio.gather(clear_task, req2)

        asyncio.run(_run())
        assert events == [
            "req1_start",
            "req1_end",
            "clear_start",
            "clear_end",
            "req2_start",
            "req2_end",
        ]
    finally:
        release_req1.set()
        release_clear.set()
        renderer.shutdown()


def test_shm_sender_cache_pin_prevents_concurrent_toctou_eviction():
    shm_name = f"vllm_test_pin_{uuid.uuid4().hex[:8]}"
    vllm_config = _make_vllm_config(
        cache_type="shm",
        cache_gb=2 / 1024,
        max_object_size_mb=1,
        shm_name=shm_name,
    )
    sender = ShmObjectStoreSenderCache(vllm_config)
    receiver = ShmObjectStoreReceiverCache(
        vllm_config, shared_worker_lock=multiprocessing.Lock()
    )
    try:
        target_item = _dummy_mm_item(512 * 1024, fill=7)
        handle_item, _ = sender.get_and_update_item((target_item, ()), "target")
        # Simulate engine-core reading the item so it becomes eligible for eviction.
        receiver.get_and_update_item(handle_item, "target")

        pinned = threading.Event()
        pressure_done = threading.Event()
        errors: list[BaseException] = []
        result_holder: list[Any] = []

        def worker_a() -> None:
            try:
                assert sender.pin_cached_item("target")
                pinned.set()
                assert pressure_done.wait(timeout=5)
                out_item, _ = sender.get_and_update_item(None, "target")
                result_holder.append(out_item)
            except BaseException as exc:
                errors.append(exc)
            finally:
                sender.release_sender_touches()

        t_a = threading.Thread(target=worker_a)
        t_a.start()
        try:
            assert pinned.wait(timeout=5)
            # Apply ring-buffer eviction pressure from another thread.
            for idx in range(5):
                filler_item = _dummy_mm_item(512 * 1024, fill=idx)
                filler_handle, _ = sender.get_and_update_item(
                    (filler_item, ()), f"filler-{idx}"
                )
                receiver.get_and_update_item(filler_handle, f"filler-{idx}")
        finally:
            pressure_done.set()
            t_a.join(timeout=5)

        assert errors == []
        assert len(result_holder) == 1
        fetched = receiver.get_and_update_item(result_holder[0], "target")
        assert torch.equal(
            fetched["pixel_values"].data, target_item["pixel_values"].data
        )
    finally:
        receiver._shm_cache.close()
        sender.close()


def test_processor_only_cache_pin_survives_concurrent_eviction():
    # Small enough to hold one ~1 MiB item but evict it when a second arrives.
    vllm_config = _make_vllm_config(
        cache_type="lru",
        cache_gb=1.5 / 1024,
    )
    cache = MultiModalProcessorOnlyCache(vllm_config.model_config)
    item_a = _dummy_mm_item(1024 * 1024, fill=3)
    item_b = _dummy_mm_item(1024 * 1024, fill=9)
    cache.get_and_update_item((item_a, ()), "k1")

    pinned = threading.Event()
    evicted = threading.Event()
    errors: list[BaseException] = []

    def worker_a() -> None:
        try:
            assert cache.pin_cached_item("k1")
            pinned.set()
            assert evicted.wait(timeout=5)
            cached = cache.get_cached_item("k1")
            assert cached is not None
            assert torch.equal(
                cached[0]["pixel_values"].data, item_a["pixel_values"].data
            )
            merged, _ = cache.get_and_update_item(None, "k1")
            assert merged is not None
            assert torch.equal(merged["pixel_values"].data, item_a["pixel_values"].data)
        except BaseException as exc:
            errors.append(exc)
        finally:
            cache.release_sender_touches()

    t_a = threading.Thread(target=worker_a)
    t_a.start()
    try:
        assert pinned.wait(timeout=5)
        cache.get_and_update_item((item_b, ()), "k2")
        assert not cache.is_cached_item("k1")
    finally:
        evicted.set()
        t_a.join(timeout=5)

    assert errors == []
    assert cache.get_cached_item("k1") is None


def test_set_default_torch_num_threads_concurrent_and_nested():
    original = torch.get_num_threads()
    baseline = 2 if original <= 1 else original
    torch.set_num_threads(baseline)
    try:
        target_outer = 3 if baseline == 2 else 2
        with set_default_torch_num_threads(target_outer):
            assert torch.get_num_threads() == target_outer
            with set_default_torch_num_threads(1):
                assert torch.get_num_threads() == 1
            assert torch.get_num_threads() == target_outer
        assert torch.get_num_threads() == baseline

        t1_entered = threading.Event()
        t2_entered = threading.Event()
        t1_exited = threading.Event()
        errors: list[BaseException] = []

        def worker_1() -> None:
            try:
                with set_default_torch_num_threads(1):
                    t1_entered.set()
                    assert t2_entered.wait(timeout=5)
                t1_exited.set()
            except BaseException as exc:
                errors.append(exc)

        def worker_2() -> None:
            try:
                assert t1_entered.wait(timeout=5)
                with set_default_torch_num_threads(1):
                    t2_entered.set()
                    assert t1_exited.wait(timeout=5)
                    # Still inside worker_2's context: must not restore early.
                    assert torch.get_num_threads() == 1
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=worker_1)
        t2 = threading.Thread(target=worker_2)
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)

        assert not t1.is_alive()
        assert not t2.is_alive()
        assert errors == []
        assert torch.get_num_threads() == baseline

        # A concurrent wider cap (e.g. OMP_NUM_THREADS > 1) must not raise
        # num_threads above an active narrower cap (e.g. audio resampler = 1).
        narrow_entered = threading.Event()
        wide_entered = threading.Event()
        narrow_checked = threading.Event()
        cap_errors: list[BaseException] = []

        def worker_narrow() -> None:
            try:
                with set_default_torch_num_threads(1):
                    narrow_entered.set()
                    assert wide_entered.wait(timeout=5)
                    assert torch.get_num_threads() == 1
                    narrow_checked.set()
            except BaseException as exc:
                cap_errors.append(exc)
            finally:
                narrow_entered.set()
                narrow_checked.set()

        def worker_wide() -> None:
            try:
                assert narrow_entered.wait(timeout=5)
                with set_default_torch_num_threads(target_outer):
                    assert torch.get_num_threads() == 1
                    wide_entered.set()
                    assert narrow_checked.wait(timeout=5)
            except BaseException as exc:
                cap_errors.append(exc)
            finally:
                wide_entered.set()

        t_narrow = threading.Thread(target=worker_narrow)
        t_wide = threading.Thread(target=worker_wide)
        t_narrow.start()
        t_wide.start()
        t_narrow.join(timeout=5)
        t_wide.join(timeout=5)

        assert not t_narrow.is_alive()
        assert not t_wide.is_alive()
        assert cap_errors == []
        assert torch.get_num_threads() == baseline

        # Verify the process-wide default (observed by newly spawned threads),
        # not just the main thread's OpenMP ICV, was restored to baseline.
        observed: list[int] = []
        t3 = threading.Thread(target=lambda: observed.append(torch.get_num_threads()))
        t3.start()
        t3.join(timeout=5)
        assert observed == [baseline]
    finally:
        torch.set_num_threads(original)


def test_numba_workqueue_threading_layer_serializes_concurrent_threads():
    import numba

    prev_env = os.environ.get("NUMBA_THREADING_LAYER")
    prev_cfg = numba.config.THREADING_LAYER

    t1_entered = threading.Event()
    t2_entered = threading.Event()
    active = 0
    max_active = 0
    count_lock = threading.Lock()
    errors: list[BaseException] = []

    def worker(is_first: bool) -> None:
        nonlocal active, max_active
        try:
            if not is_first:
                assert t1_entered.wait(timeout=5)
            with numba_workqueue_threading_layer():
                with count_lock:
                    active += 1
                    max_active = max(max_active, active)
                try:
                    assert os.environ.get("NUMBA_THREADING_LAYER") == "workqueue"
                    assert numba.config.THREADING_LAYER == "workqueue"
                    if is_first:
                        t1_entered.set()
                        # On unserialized code, worker 2 enters during this wait.
                        t2_entered.wait(timeout=0.05)
                    else:
                        t2_entered.set()
                finally:
                    with count_lock:
                        active -= 1
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=(True,))
    t2 = threading.Thread(target=worker, args=(False,))
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert errors == []
    assert max_active == 1
    assert os.environ.get("NUMBA_THREADING_LAYER") == prev_env
    assert prev_cfg == numba.config.THREADING_LAYER


def test_audio_resampler_torchaudio_concurrent_preserves_mkldnn():
    from vllm.multimodal import audio as mm_audio

    original = torch.backends.mkldnn.enabled
    resampler = mm_audio.AudioResampler(target_sr=16000, method="torchaudio")
    waveform = np.sin(np.linspace(0, 10, 4410, dtype=np.float32))

    t1_inside = threading.Event()
    t2_calling = threading.Event()
    t2_inside = threading.Event()
    t1_exited = threading.Event()
    active = 0
    max_active = 0
    state_lock = threading.Lock()
    errors: list[BaseException] = []
    outputs: list[np.ndarray] = []
    real_get = mm_audio._get_torchaudio_resampler

    def synced_get(orig_sr: int, target_sr: int):
        real_resampler = real_get(orig_sr, target_sr)

        def wrapped(tensor: torch.Tensor) -> torch.Tensor:
            nonlocal active, max_active
            with state_lock:
                active += 1
                max_active = max(max_active, active)
                is_first = not t1_inside.is_set()
            try:
                assert torch.backends.mkldnn.enabled is False
                if is_first:
                    t1_inside.set()
                    assert t2_calling.wait(timeout=5)
                    # If unguarded, worker_2 enters here and overlaps.
                    t2_inside.wait(timeout=0.05)
                else:
                    t2_inside.set()
                    if not t1_exited.is_set():
                        assert t1_exited.wait(timeout=5)
                assert torch.backends.mkldnn.enabled is False
                return real_resampler(tensor)
            finally:
                with state_lock:
                    active -= 1

        return wrapped

    def worker_1() -> None:
        try:
            outputs.append(resampler.resample(waveform, orig_sr=44100))
        except BaseException as exc:
            errors.append(exc)
        finally:
            t1_inside.set()
            t1_exited.set()

    def worker_2() -> None:
        try:
            assert t1_inside.wait(timeout=5)
            t2_calling.set()
            outputs.append(resampler.resample(waveform, orig_sr=44100))
        except BaseException as exc:
            errors.append(exc)
        finally:
            t2_calling.set()
            t2_inside.set()

    try:
        torch.backends.mkldnn.enabled = True
        with patch.object(
            mm_audio, "_get_torchaudio_resampler", side_effect=synced_get
        ):
            t1 = threading.Thread(target=worker_1)
            t2 = threading.Thread(target=worker_2)
            t1.start()
            t2.start()
            t1.join(timeout=5)
            t2.join(timeout=5)

        assert not t1.is_alive()
        assert not t2.is_alive()
        assert errors == []
        assert max_active == 1
        assert len(outputs) == 2
        np.testing.assert_allclose(outputs[0], outputs[1])
        assert torch.backends.mkldnn.enabled is True
    finally:
        torch.backends.mkldnn.enabled = original
