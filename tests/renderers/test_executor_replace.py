# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import logging
from dataclasses import dataclass
from threading import Event
from typing import Any

import pytest
import torch

from vllm.exceptions import GenerationError
from vllm.renderers.base import _SwappableExecutor
from vllm.renderers.hf import HfRenderer
from vllm.renderers.params import TokenizeParams
from vllm.utils.async_utils import make_async

MODEL_NAME = "openai-community/gpt2"


@dataclass(slots=True)
class MockHFConfig:
    model_type: str = "any"


@dataclass(slots=True)
class MockModelConfig:
    runner_type = "generate"
    model: str = MODEL_NAME
    tokenizer: str = MODEL_NAME
    trust_remote_code: bool = False
    tokenizer_revision = None
    tokenizer_mode = "auto"
    hf_config = MockHFConfig()
    encoder_config: dict[str, Any] | None = None
    enable_prompt_embeds: bool = False
    skip_tokenizer_init: bool = False
    is_encoder_decoder: bool = False
    is_multimodal_model: bool = False
    supports_multimodal_inputs: bool = False
    renderer_num_workers: int = 1
    renderer_prefix_token_cache_tokens: int = 0
    hidden_size: int = 768
    dtype: torch.dtype = torch.float32

    def get_hidden_size(self) -> int:
        return self.hidden_size


@dataclass(slots=True)
class MockParallelConfig:
    _api_process_rank: int = 0


@dataclass(slots=True)
class MockVllmConfig:
    model_config: MockModelConfig
    parallel_config: MockParallelConfig


@dataclass(slots=True)
class DummyTokenizer:
    truncation_side: str = "left"
    max_chars_per_token: int = 1
    is_fast: bool = False

    def decode(self, tokens: list[int], **kwargs):
        return str(tokens)

    def encode(self, text: str, **kwargs):
        return list(range(len(text)))

    def __call__(self, text: str, **kwargs):
        return {"input_ids": self.encode(text, **kwargs)}


def _build_renderer() -> HfRenderer:
    return HfRenderer(
        MockVllmConfig(MockModelConfig(), parallel_config=MockParallelConfig()),
        tokenizer=DummyTokenizer(),
    )


def test_swappable_executor_keeps_make_async_wrappers_alive():
    pool = _SwappableExecutor(max_workers=1)
    async_add = make_async(lambda x: x + 1, executor=pool)

    async def _run():
        assert await async_add(1) == 2
        old_inner = pool._inner
        pool.replace_inner()

        with pytest.raises(RuntimeError, match="cannot schedule new futures"):
            old_inner.submit(lambda: None)

        assert await async_add(40) == 41

    try:
        asyncio.run(_run())
    finally:
        pool.shutdown(wait=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_cancelled", [False, True])
async def test_queued_timeout_logs_only_interrupted_batches(
    caller_cancelled, caplog_vllm
):
    release = Event()
    lock = asyncio.Lock()
    with _SwappableExecutor(max_workers=1) as pool:
        pool.submit(release.wait, 15)  # Keep the batch queued.
        try:
            batch = asyncio.create_task(pool.run_batch(lock, lambda: None))
            await asyncio.sleep(0)  # Give the batch one turn to submit.
            assert lock.locked()
            if caller_cancelled:
                batch.cancel()
            with caplog_vllm.at_level(logging.DEBUG, logger="vllm.renderers.base"):
                pool.replace_inner(queued_timeout=True)
            with pytest.raises(
                asyncio.CancelledError if caller_cancelled else GenerationError
            ):
                await batch
            if caller_cancelled:
                assert "Render pool replacement aborted" not in caplog_vllm.text
                assert "Render pool replaced" in caplog_vllm.text
            else:
                assert (
                    "Render pool replacement aborted 1 byte batch" in caplog_vllm.text
                )
        finally:
            release.set()


def test_replace_executor_does_not_break_tokenize_or_decode():
    renderer = _build_renderer()
    executor = renderer._executor
    old_inner = executor._inner

    async def _run():
        tokenized, _ = await renderer._tokenize_text_prompt_async(
            {"prompt": "ab"},
            TokenizeParams(max_total_tokens=100),
        )
        assert tokenized["prompt_token_ids"] == [0, 1]
        renderer._replace_executor()
        assert renderer._executor is executor
        assert executor._inner is not old_inner

        with pytest.raises(RuntimeError, match="cannot schedule new futures"):
            old_inner.submit(lambda: None)

        tokenized, _ = await renderer._tokenize_text_prompt_async(
            {"prompt": "abc"},
            TokenizeParams(max_total_tokens=100),
        )
        assert tokenized["prompt_token_ids"] == [0, 1, 2]
        assert await renderer._async_tokenizer_decode([1, 2]) == "[1, 2]"

    try:
        asyncio.run(_run())
    finally:
        renderer.shutdown()
