# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import threading

import numpy as np
import pytest
import torch

from vllm.assets.image import ImageAsset
from vllm.config import ModelConfig, ParallelConfig, VllmConfig
from vllm.multimodal.audio import resample_audio_torchaudio
from vllm.multimodal.utils import encode_image_url
from vllm.renderers.chat_utils import ChatCompletionMessageParam
from vllm.renderers.hf import HfRenderer
from vllm.renderers.params import ChatParams
from vllm.tokenizers.registry import cached_tokenizer_from_config
from vllm.utils import torch_utils
from vllm.utils.torch_utils import (
    OMP_NUM_THREADS_SET_BY_VLLM,
    set_default_torch_num_threads,
)

pytestmark = pytest.mark.cpu_test


def _build_mm_renderer(api_process_count: int = 1) -> HfRenderer:
    model_config = ModelConfig(
        model="Qwen/Qwen2.5-VL-3B-Instruct",
        max_model_len=128,
        mm_processor_cache_gb=0.0,
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        parallel_config=ParallelConfig(_api_process_count=api_process_count),
    )
    return HfRenderer(
        vllm_config,
        cached_tokenizer_from_config(model_config),
    )


def _image_messages() -> list[ChatCompletionMessageParam]:
    image_url = encode_image_url(ImageAsset("cherry_blossom").pil_image)
    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": "Describe the image."},
            ],
        }
    ]


def _assert_mm_outputs_match(multi_out, ref_out) -> None:
    assert multi_out["prompt_token_ids"] == ref_out["prompt_token_ids"]
    assert multi_out["mm_hashes"] == ref_out["mm_hashes"]
    multi_data = multi_out["mm_kwargs"].get_data()
    ref_data = ref_out["mm_kwargs"].get_data()
    assert multi_data.keys() == ref_data.keys()
    for key in multi_data:
        val_m, val_r = multi_data[key], ref_data[key]
        if isinstance(val_m, torch.Tensor):
            if val_m.is_floating_point():
                torch.testing.assert_close(val_m, val_r, rtol=0, atol=1e-6)
            else:
                assert torch.equal(val_m, val_r)
        else:
            assert val_m == val_r


def test_async_process_multimodal_uses_bounded_threads_and_preserves_sync_and_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Online `render_chat_async` applies the bounded thread budget on
    `_mm_executor` and restores it afterwards, matches `OMP_NUM_THREADS=1`
    outputs, and leaves sync `render_chat` and `warmup_mm` single-threaded."""
    original_threads = torch.get_num_threads()
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv(OMP_NUM_THREADS_SET_BY_VLLM, raising=False)
    monkeypatch.setattr(torch_utils, "available_cpu_count", lambda: 16)

    messages = _image_messages()

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        event_loop_tid = threading.get_ident()

        # 16 CPUs with 2 API processes -> min(16 // (2 * 2), 4) == 4 threads.
        renderer = _build_mm_renderer(api_process_count=2)
        try:
            observed: list[tuple[int, int]] = []
            mm_processor = renderer.get_mm_processor()
            orig_apply = mm_processor.apply

            def spy_apply(*args, **kwargs):
                observed.append((threading.get_ident(), torch.get_num_threads()))
                return orig_apply(*args, **kwargs)

            monkeypatch.setattr(mm_processor, "apply", spy_apply)

            # Initialize both main thread and `_mm_executor` worker thread to 1
            # so restoration holds on both global and thread-local torch builds.
            torch.set_num_threads(1)
            await loop.run_in_executor(renderer._mm_executor, torch.set_num_threads, 1)

            _, async_inputs = await renderer.render_chat_async([messages], ChatParams())
            assert len(observed) == 1
            worker_tid, worker_threads = observed[0]
            assert worker_tid != event_loop_tid
            assert worker_threads == 4
            assert torch.get_num_threads() == 1
            restored = await loop.run_in_executor(
                renderer._mm_executor, torch.get_num_threads
            )
            assert restored == 1

            # Offline sync rendering keeps existing `set_default_torch_num_threads()`
            # behavior (1 thread when OMP_NUM_THREADS is unset).
            observed.clear()
            renderer.render_chat([messages], ChatParams())
            assert [t for _, t in observed] == [1]
            assert torch.get_num_threads() == 1

            # Warmup stays single-threaded for fork safety.
            observed.clear()
            renderer.warmup_mm()
            assert [t for _, t in observed] == [1]
            assert torch.get_num_threads() == 1
        finally:
            renderer.shutdown()

        # Compare async multi-thread output against explicit OMP_NUM_THREADS=1.
        monkeypatch.setenv("OMP_NUM_THREADS", "1")
        ref_renderer = _build_mm_renderer(api_process_count=2)
        try:
            torch.set_num_threads(1)
            await loop.run_in_executor(
                ref_renderer._mm_executor, torch.set_num_threads, 1
            )
            _, ref_inputs = await ref_renderer.render_chat_async(
                [messages], ChatParams()
            )
        finally:
            ref_renderer.shutdown()

        _assert_mm_outputs_match(async_inputs[0], ref_inputs[0])

    try:
        asyncio.run(_run())
    finally:
        torch.set_num_threads(original_threads)


@pytest.mark.parametrize("exit_order", ["mm_first", "other_first"])
def test_async_process_multimodal_interleaved_with_audio_resampling(
    monkeypatch: pytest.MonkeyPatch, exit_order: str
) -> None:
    """Concurrent `render_chat_async` and audio resampling on another
    thread must not leak threads or corrupt
    outputs regardless of exit order, and subsequent requests must still work."""
    original_threads = torch.get_num_threads()
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv(OMP_NUM_THREADS_SET_BY_VLLM, raising=False)
    monkeypatch.setattr(torch_utils, "available_cpu_count", lambda: 16)

    messages = _image_messages()
    audio = np.linspace(-0.5, 0.5, 4800, dtype=np.float32)
    audio_ref = resample_audio_torchaudio(audio, orig_sr=48000, target_sr=16000)

    async def _run() -> None:
        loop = asyncio.get_running_loop()

        monkeypatch.setenv("OMP_NUM_THREADS", "1")
        ref_renderer = _build_mm_renderer(api_process_count=1)
        try:
            torch.set_num_threads(1)
            _, ref_inputs = await ref_renderer.render_chat_async(
                [messages], ChatParams()
            )
        finally:
            ref_renderer.shutdown()

        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
        renderer = _build_mm_renderer(api_process_count=1)
        try:
            mm_entered = threading.Event()
            other_entered = threading.Event()
            other_done = threading.Event()
            mm_done = threading.Event()
            observed_mm: list[int] = []
            observed_other: list[int] = []
            audio_outputs = []

            mm_processor = renderer.get_mm_processor()
            orig_apply = mm_processor.apply
            interleave_active = True

            def spy_apply(*args, **kwargs):
                observed_mm.append(torch.get_num_threads())
                if interleave_active:
                    mm_entered.set()
                    assert other_entered.wait(timeout=10)
                    if exit_order == "other_first":
                        assert other_done.wait(timeout=10)
                return orig_apply(*args, **kwargs)

            monkeypatch.setattr(mm_processor, "apply", spy_apply)

            def concurrent_single_thread_worker() -> None:
                assert mm_entered.wait(timeout=10)
                with set_default_torch_num_threads(1):
                    observed_other.append(torch.get_num_threads())
                    other_entered.set()
                    audio_outputs.append(
                        resample_audio_torchaudio(audio, orig_sr=48000, target_sr=16000)
                    )
                    if exit_order == "mm_first":
                        assert mm_done.wait(timeout=10)
                other_done.set()

            torch.set_num_threads(1)
            await loop.run_in_executor(renderer._mm_executor, torch.set_num_threads, 1)

            other_future = loop.run_in_executor(None, concurrent_single_thread_worker)
            try:
                _, interleaved_inputs = await renderer.render_chat_async(
                    [messages], ChatParams()
                )
            finally:
                mm_done.set()
                await asyncio.wait_for(other_future, timeout=15)

            assert observed_mm == [4]
            assert observed_other == [1]
            np.testing.assert_array_equal(audio_outputs[0], audio_ref)
            assert torch.get_num_threads() == 1
            _assert_mm_outputs_match(interleaved_inputs[0], ref_inputs[0])

            # Subsequent async request still applies 4 threads and restores to 1.
            interleave_active = False
            observed_mm.clear()
            _, followup_inputs = await renderer.render_chat_async(
                [messages], ChatParams()
            )
            assert observed_mm == [4]
            assert torch.get_num_threads() == 1
            restored = await loop.run_in_executor(
                renderer._mm_executor, torch.get_num_threads
            )
            assert restored == 1
            _assert_mm_outputs_match(followup_inputs[0], ref_inputs[0])
        finally:
            renderer.shutdown()

    try:
        asyncio.run(_run())
    finally:
        torch.set_num_threads(original_threads)
