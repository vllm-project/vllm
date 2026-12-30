# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import multiprocessing
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    CLIPImageProcessor,
    LlavaConfig,
    LlavaProcessor,
    TokenizersBackend,
)

from tests.config_utils import create_test_vllm_config
from vllm.config import VllmConfig
from vllm.multimodal.cache import (
    LruKeyReplicatedSenderCache,
    MultiModalCountingCache,
    MultiModalProcessorOnlyCache,
    ShmObjectStoreReceiverCache,
    ShmObjectStoreSenderCache,
)
from vllm.multimodal.inputs import (
    MultiModalFieldElem,
    MultiModalKwargsItem,
    MultiModalSharedField,
)
from vllm.renderers.hf import HfRenderer
from vllm.tokenizers.hf import get_cached_tokenizer
from vllm.utils.jit_monitor import numba_workqueue_threading_layer
from vllm.utils.torch_utils import set_default_torch_num_threads


def _make_vllm_config(
    *,
    cache_type: str = "shm",
    renderer_num_workers: int = 2,
    cache_gb: float = 2 / 1024,
    max_object_size_mb: int = 1,
    shm_name: str | None = None,
) -> VllmConfig:
    mm_kwargs: dict[str, Any] = {
        "mm_processor_cache_type": cache_type,
        "mm_processor_cache_gb": cache_gb,
    }
    if cache_type == "shm":
        mm_kwargs["mm_shm_cache_max_object_size_mb"] = max_object_size_mb
        mm_kwargs["mm_shm_cache_buffer_name"] = (
            shm_name or f"vllm_test_mm_{uuid.uuid4().hex[:8]}"
        )
    return create_test_vllm_config(
        LlavaConfig(
            architectures=["LlavaForConditionalGeneration"],
            vision_config={"image_size": 32, "patch_size": 16},
            image_token_index=3,
        ),
        model_config_kwargs={
            "renderer_num_workers": renderer_num_workers,
            "max_model_len": 128,
            "dtype": "float32",
            "enforce_eager": True,
            **mm_kwargs,
        },
    )


@pytest.fixture
def renderer(request):
    config = _make_vllm_config(cache_type=getattr(request, "param", "shm"))
    tokenizer = TokenizersBackend(
        tokenizer_object=Tokenizer(
            WordLevel({"<unk>": 0, "<s>": 1, "</s>": 2, "<image>": 3}, "<unk>")
        ),
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        additional_special_tokens=["<image>"],
    )
    LlavaProcessor(
        image_processor=CLIPImageProcessor(
            size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}
        ),
        tokenizer=tokenizer,
        patch_size=16,
        num_additional_image_tokens=1,
        vision_feature_select_strategy="default",
    ).save_pretrained(config.model_config.model)
    renderer = HfRenderer(config, tokenizer=get_cached_tokenizer(tokenizer))
    try:
        yield renderer
    finally:
        renderer.shutdown()


@pytest.fixture
def worker_profile():
    # Coordinate real calls without replacing processor or cache methods.
    previous = threading.getprofile()
    try:
        yield threading.setprofile
    finally:
        threading.setprofile(previous)


@pytest.fixture
def image_prompts():
    return [
        {
            "prompt_token_ids": [index, 3],
            "multi_modal_data": {"image": Image.new("RGB", (32, 32), color)},
        }
        for index, color in enumerate(("red", "blue"), start=1)
    ]


def _dummy_mm_item(num_bytes: int, fill: int = 1) -> MultiModalKwargsItem:
    return MultiModalKwargsItem(
        {
            "pixel_values": MultiModalFieldElem(
                data=torch.full((num_bytes,), fill, dtype=torch.uint8),
                field=MultiModalSharedField(batch_size=1),
            )
        }
    )


def test_shm_sender_cache_enables_parallel_mm_processing(
    renderer, worker_profile, image_prompts
):
    barrier = threading.Barrier(2, timeout=5)
    workers: set[int] = set()
    expected = renderer.render_cmpl(image_prompts, skip_mm_cache=True)
    apply_code = renderer.mm_processor._apply_hf_processor_main.__code__

    def profile(frame, event, arg):
        if event == "call" and frame.f_code == apply_code:
            workers.add(threading.get_ident())
            barrier.wait()

    worker_profile(profile)
    assert isinstance(renderer.mm_processor_cache, ShmObjectStoreSenderCache)
    receiver = ShmObjectStoreReceiverCache(renderer.config, multiprocessing.Lock())
    try:
        results = asyncio.run(renderer.render_cmpl_async(image_prompts))
        assert len(workers) == 2
        for result, reference in zip(results, expected):
            assert result["prompt_token_ids"] == reference["prompt_token_ids"]
            assert result["mm_placeholders"] == reference["mm_placeholders"]
            key = result["mm_hashes"]["image"][0]
            assert "address" in result["mm_kwargs"]["image"][0]
            pixels = receiver.get_and_update_item(result["mm_kwargs"]["image"][0], key)
            assert torch.equal(
                pixels["pixel_values"].data,
                reference["mm_kwargs"]["image"][0]["pixel_values"].data,
            )
    finally:
        receiver._shm_cache.close()


@pytest.mark.parametrize("renderer", ["lru"], indirect=True)
def test_lru_sender_cache_keeps_single_mm_worker(
    renderer, worker_profile, image_prompts
):
    workers: list[int] = []
    second_entered = threading.Event()
    apply_code = renderer.mm_processor.apply.__code__

    def profile(frame, event, arg):
        if event == "call" and frame.f_code == apply_code:
            workers.append(threading.get_ident())
            if len(workers) == 1:
                assert not second_entered.wait(timeout=0.05)
            else:
                second_entered.set()

    worker_profile(profile)
    assert isinstance(renderer.mm_processor_cache, LruKeyReplicatedSenderCache)
    results = asyncio.run(renderer.render_cmpl_async(image_prompts))
    assert len(workers) == 2
    assert workers[0] == workers[1]
    assert [result["prompt_token_ids"] for result in results] == [
        [1, 3, 3, 3, 3],
        [2, 3, 3, 3, 3],
    ]


def test_clear_mm_cache_waits_for_inflight_and_blocks_new_mm_processing(
    renderer, worker_profile, image_prompts
):
    events: list[str] = []
    req1_entered = threading.Event()
    release_req1 = threading.Event()
    clear_entered = threading.Event()
    release_clear = threading.Event()
    req2_entered = threading.Event()
    apply_code = renderer.mm_processor.apply.__code__
    clear_code = renderer.mm_processor_cache.clear_cache.__code__

    def profile(frame, event, arg):
        if frame.f_code == apply_code:
            index = frame.f_locals["inputs"].prompt[0]
            if event == "call":
                events.append(f"req{index}_start")
                if index == 1:
                    req1_entered.set()
                    assert release_req1.wait(timeout=5)
                else:
                    req2_entered.set()
            elif event == "return":
                events.append(f"req{index}_end")
        elif frame.f_code == clear_code:
            if event == "call":
                events.append("clear_start")
                clear_entered.set()
                assert release_clear.wait(timeout=5)
            elif event == "return":
                events.append("clear_end")

    worker_profile(profile)
    try:

        async def _run():
            req1 = asyncio.create_task(renderer.render_cmpl_async(image_prompts[:1]))
            assert await asyncio.to_thread(req1_entered.wait, 5)

            clear_task = asyncio.create_task(renderer.clear_mm_cache_async())
            assert not await asyncio.to_thread(clear_entered.wait, 0.05)

            release_req1.set()
            await req1
            assert await asyncio.to_thread(clear_entered.wait, 5)

            req2 = asyncio.create_task(renderer.render_cmpl_async(image_prompts[1:]))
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


def test_counting_cache_pin_prevents_concurrent_eviction():
    """Other workers may evict an item from either cache while it is counted."""
    config = _make_vllm_config(cache_gb=1.5 / 1024)
    sender = ShmObjectStoreSenderCache(config)
    receiver = ShmObjectStoreReceiverCache(
        config, shared_worker_lock=multiprocessing.Lock()
    )
    processor_only = MultiModalProcessorOnlyCache(config.model_config)
    counting = MultiModalCountingCache(sender, processor_only)

    def add_items(name: str) -> None:
        for idx in range(5):
            item = _dummy_mm_item(512 * 1024), ()
            handle, _ = sender.get_and_update_item(item, f"{name}-{idx}")
            # An item can be evicted once the engine core has read it.
            receiver.get_and_update_item(handle, f"{name}-{idx}")
            processor_only.get_and_update_item(item, f"{name}-{idx}")

    try:
        sent, counted = [Mock()], [Mock()]
        handle, _ = sender.get_and_update_item((_dummy_mm_item(1024), sent), "sent")
        receiver.get_and_update_item(handle, "sent")
        counted_item = _dummy_mm_item(1024), counted
        processor_only.get_and_update_item(counted_item, "counted")

        assert counting.pin_cached(["sent", "counted"]) == [True, True]
        with ThreadPoolExecutor(max_workers=1) as other_worker:
            other_worker.submit(add_items, "pinned").result()
        assert counting.get_and_update_item(None, "sent") == (None, sent)
        assert counting.get_and_update_item(None, "counted") == counted_item

        counting.release_sender_touches()
        add_items("released")
        assert counting.is_cached(["sent", "counted"]) == [False, False]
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


@pytest.mark.parametrize("targets", [(1, 1), (4, 1), (1, 4)])
@pytest.mark.parametrize("first_to_exit", [0, 1])
def test_set_default_torch_num_threads_restores_reused_workers(
    targets: tuple[int, int], first_to_exit: int
):
    """Each overlapping OpenMP worker keeps its own target and restores its state."""
    original = torch.get_num_threads()
    ready = threading.Barrier(2, timeout=5)
    entered = [threading.Event(), threading.Event()]
    first_exited = threading.Event()

    def worker(index: int) -> tuple[int, int, int]:
        # Initialize both workers before either changes PyTorch's default for
        # newly initialized threads. Give them distinct OpenMP baselines.
        torch.get_num_threads()
        torch.set_num_threads(2 + index)
        ready.wait()
        try:
            if index == 1:
                assert entered[0].wait(timeout=5)
            with set_default_torch_num_threads(targets[index]):
                entered[index].set()
                assert entered[1 - index].wait(timeout=5)
                if index != first_to_exit:
                    assert first_exited.wait(timeout=5)
                inside = torch.get_num_threads()
            return threading.get_ident(), inside, torch.get_num_threads()
        finally:
            entered[index].set()
            if index == first_to_exit:
                first_exited.set()

    try:
        with (
            ThreadPoolExecutor(max_workers=1) as pool_a,
            ThreadPoolExecutor(max_workers=1) as pool_b,
        ):
            futures = [pool_a.submit(worker, 0), pool_b.submit(worker, 1)]
            results = [future.result(timeout=10) for future in futures]
            reused = [
                pool.submit(
                    lambda: (threading.get_ident(), torch.get_num_threads())
                ).result(timeout=5)
                for pool in (pool_a, pool_b)
            ]
        for index, (thread_id, inside, restored) in enumerate(results):
            assert inside == targets[index]
            assert restored == 2 + index
            assert reused[index] == (thread_id, 2 + index)
    finally:
        torch.set_num_threads(original)


def test_set_default_torch_num_threads_nested_exception_restores_worker():
    original = torch.get_num_threads()
    with set_default_torch_num_threads(1):
        assert torch.get_num_threads() == 1
        with (
            pytest.raises(RuntimeError, match="body failed"),
            set_default_torch_num_threads(4),
        ):
            assert torch.get_num_threads() == 4
            raise RuntimeError("body failed")
        assert torch.get_num_threads() == 1
        with (
            pytest.raises(RuntimeError, match="positive"),
            set_default_torch_num_threads(0),
        ):
            pytest.fail("Invalid thread count should fail on entry")
        assert torch.get_num_threads() == 1
    assert torch.get_num_threads() == original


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

    if not torch.backends.mkldnn.is_available():
        pytest.skip("oneDNN / mkldnn not available")

    original = torch.backends.mkldnn.enabled
    resampler = mm_audio.AudioResampler(target_sr=16000, method="torchaudio")
    waveform = np.sin(np.linspace(0, 10, 4410, dtype=np.float32))

    barrier = threading.Barrier(2, timeout=5)
    errors: list[BaseException] = []
    outputs: list[np.ndarray] = []
    real_resampler = mm_audio._get_torchaudio_resampler(44100, 16000)

    def check_mkldnn(_module, _inputs) -> None:
        assert torch.backends.mkldnn.enabled is True
        barrier.wait()
        assert torch.backends.mkldnn.enabled is True

    def worker() -> None:
        try:
            outputs.append(resampler.resample(waveform, orig_sr=44100))
            assert torch.backends.mkldnn.enabled is True
        except BaseException as exc:
            errors.append(exc)

    handle = real_resampler.register_forward_pre_hook(check_mkldnn)
    try:
        torch.backends.mkldnn.enabled = True
        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=worker)
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)

        assert not t1.is_alive()
        assert not t2.is_alive()
        assert errors == []
        assert len(outputs) == 2
        np.testing.assert_allclose(outputs[0], outputs[1])
        assert torch.backends.mkldnn.enabled is True
    finally:
        handle.remove()
        torch.backends.mkldnn.enabled = original
