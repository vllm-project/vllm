# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for `LLM.reload_weights`: an in-place weight update that resets every
cache computed with the old weights."""

import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from tests.utils import create_new_process_for_each_test
from vllm import LLM, SamplingParams
from vllm.platforms import current_platform
from vllm.transformers_utils.repo_utils import hf_api

MODEL_NAME = "vllm/tiny-random-LlamaForCausalLM"

# Longer than one KV cache block on every platform, so that part is cached.
PROMPT = {"prompt_token_ids": [(i * 7919) % 31000 + 500 for i in range(300)]}
# Prompt rows from here on are scored; a request reads the cache before it.
SCORED_FROM = 256

ENGINE_KWARGS = dict(
    dtype="float32",
    enforce_eager=True,
    max_model_len=512,
    max_num_seqs=4,
    enable_prefix_caching=True,
    kv_cache_memory_bytes=64 * 2**20,
)


@dataclass
class Outputs:
    num_cached_tokens: int
    token_ids: list[int]
    logprobs: list[float]
    prompt_logprobs: list[float]
    scored_logprobs: list[float]


def _run(llm: LLM) -> Outputs:
    """Greedy decoding, prompt scoring, and prompt scoring that reads the
    prefix cache before SCORED_FROM, all of PROMPT."""
    params = [
        SamplingParams(temperature=0.0, max_tokens=4, logprobs=0),
        SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0),
        SamplingParams(
            temperature=0.0,
            max_tokens=1,
            prompt_logprobs=0,
            prompt_logprob_start=SCORED_FROM,
            skip_reading_prefix_cache=False,
        ),
    ]
    decoded, scored, scored_tail = llm.generate(
        [PROMPT] * len(params), params, use_tqdm=False
    )
    completion = decoded.outputs[0]
    assert completion.logprobs is not None
    prompt_ids = PROMPT["prompt_token_ids"]
    return Outputs(
        num_cached_tokens=decoded.num_cached_tokens,
        token_ids=list(completion.token_ids),
        logprobs=[
            completion.logprobs[i][t].logprob
            for i, t in enumerate(completion.token_ids)
        ],
        prompt_logprobs=[
            row[t].logprob
            for row, t in zip(scored.prompt_logprobs, prompt_ids)
            if row is not None
        ],
        scored_logprobs=[
            row[t].logprob
            for row, t in zip(scored_tail.prompt_logprobs, prompt_ids)
            if row is not None
        ],
    )


def _assert_same(actual: Outputs, expected: Outputs) -> None:
    assert actual.token_ids == expected.token_ids
    for name in ("logprobs", "prompt_logprobs", "scored_logprobs"):
        torch.testing.assert_close(
            torch.tensor(getattr(actual, name)),
            torch.tensor(getattr(expected, name)),
            rtol=0,
            atol=1e-5,
            msg=name,
        )


def _make_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    """Write a checkpoint of MODEL_NAME's architecture with other weights."""
    src = Path(hf_api().snapshot_download(MODEL_NAME))
    generator = torch.Generator().manual_seed(0)
    weights = {
        name: tensor.float() + 0.05 * torch.randn(tensor.shape, generator=generator)
        for name, tensor in load_file(src / "model.safetensors").items()
    }
    path.mkdir()
    for f in src.iterdir():
        if f.is_file() and f.suffix != ".safetensors":
            shutil.copy(f, path / f.name)
    save_file(weights, path / "model.safetensors")
    return weights


@create_new_process_for_each_test()
def test_reload_weights_serves_new_weights(vllm_runner, tmp_path, monkeypatch):
    """After a reload, the engine answers as an engine started from the new
    weights, including for a prompt it had cached under the old ones."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    new_path = tmp_path / "new"
    new_weights = _make_checkpoint(new_path)

    with vllm_runner(str(new_path), **ENGINE_KWARGS) as runner:
        expected_cold = _run(runner.llm)
        expected_warm = _run(runner.llm)
    assert expected_cold.num_cached_tokens == 0
    assert expected_warm.num_cached_tokens > 0

    with vllm_runner(MODEL_NAME, **ENGINE_KWARGS) as runner:
        llm = runner.llm
        _run(llm)
        old = _run(llm)
        assert old.num_cached_tokens > 0
        assert old.token_ids != expected_warm.token_ids

        llm.reload_weights(weights_iterator=iter(new_weights.items()))
        cold = _run(llm)
        warm = _run(llm)

    # The prompt cached under the old weights is computed again
    assert cold.num_cached_tokens == 0
    _assert_same(cold, expected_cold)
    assert warm.num_cached_tokens > 0
    _assert_same(warm, expected_warm)


def _invalidated_after_next_pull(weights: dict[str, torch.Tensor]):
    """Yield each tensor from a buffer that is zeroed when the next one is
    pulled, as a trainer that gathers one sharded parameter at a time does."""
    previous = None
    for name, tensor in weights.items():
        if previous is not None:
            previous.zero_()
        previous = tensor.clone()
        yield name, previous
    if previous is not None:
        previous.zero_()


@pytest.mark.parametrize(
    "reload_mode",
    [
        "layerwise",
        pytest.param(
            "direct",
            marks=pytest.mark.skipif(
                current_platform.is_cpu(),
                reason="CPU post-load processing replaces linear weight "
                "parameters, which direct reload refuses",
            ),
        ),
    ],
)
@create_new_process_for_each_test()
def test_reload_weights_copies_each_tensor_before_the_next_pull(
    reload_mode, vllm_runner, tmp_path, monkeypatch
):
    """A trainer may reuse a yielded tensor once it pulls the next one."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_RELOAD_MODE", reload_mode)
    new_path = tmp_path / "new"
    new_weights = _make_checkpoint(new_path)

    with vllm_runner(str(new_path), **ENGINE_KWARGS) as runner:
        expected = _run(runner.llm)

    with vllm_runner(MODEL_NAME, **ENGINE_KWARGS) as runner:
        llm = runner.llm
        llm.reload_weights(weights_iterator=_invalidated_after_next_pull(new_weights))
        _assert_same(_run(llm), expected)


@create_new_process_for_each_test()
def test_reload_weights_after_level2_sleep(vllm_runner, tmp_path, monkeypatch):
    """A colocated trainer's cycle: the weights are woken up and reloaded while
    the KV cache still sleeps."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    new_path = tmp_path / "new"
    new_weights = _make_checkpoint(new_path)
    kwargs = dict(
        ENGINE_KWARGS, enable_sleep_mode=current_platform.is_sleep_mode_available()
    )

    with vllm_runner(str(new_path), **kwargs) as runner:
        expected = _run(runner.llm)

    with vllm_runner(MODEL_NAME, **kwargs) as runner:
        llm = runner.llm
        _run(llm)
        llm.sleep(level=2)
        with pytest.raises(RuntimeError, match="asleep"):
            llm.reload_weights(weights_iterator=iter(new_weights.items()))
        llm.wake_up(tags=["weights"])
        llm.reload_weights(weights_iterator=iter(new_weights.items()))
        assert llm.wake_up(tags=["kv_cache"])
        _assert_same(_run(llm), expected)


@create_new_process_for_each_test()
def test_reload_weights_refuses_before_any_change(vllm_runner, tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    new_path = tmp_path / "new"
    _make_checkpoint(new_path)

    with vllm_runner(MODEL_NAME, **ENGINE_KWARGS) as runner:
        llm = runner.llm
        _run(llm)
        before = _run(llm)

        # The request's KV cache would mix the old and the new weights
        llm.llm_engine.add_request("unfinished", PROMPT, SamplingParams(max_tokens=1))
        with pytest.raises(RuntimeError, match="unfinished"):
            llm.reload_weights(weights_path=str(new_path))
        llm.llm_engine.abort_request(["unfinished"])

        # The refused call neither changed the weights nor dropped the cache
        after = _run(llm)
        assert after.num_cached_tokens == before.num_cached_tokens
        _assert_same(after, before)


@create_new_process_for_each_test()
def test_reload_weights_marks_failed_reload_incomplete(
    vllm_runner, tmp_path, monkeypatch
):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    new_path = tmp_path / "new"
    new_weights = _make_checkpoint(new_path)

    def interrupted_stream():
        yield from list(new_weights.items())[:3]
        raise ConnectionError("trainer went away")

    with vllm_runner(MODEL_NAME, **ENGINE_KWARGS) as runner:
        llm = runner.llm
        assert llm.collective_rpc("has_incomplete_weight_update") == [False]
        with pytest.raises(ConnectionError, match="trainer went away"):
            llm.reload_weights(weights_iterator=interrupted_stream())
        assert llm.collective_rpc("has_incomplete_weight_update") == [True]
        llm.reload_weights(weights_iterator=iter(new_weights.items()))
        assert llm.collective_rpc("has_incomplete_weight_update") == [False]


@create_new_process_for_each_test()
def test_reload_weights_with_engine_core_process(vllm_runner, tmp_path, monkeypatch):
    """With the engine core in its own process a path still reloads, while an
    iterator, which cannot be sent there, is refused."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    new_path = tmp_path / "new"
    new_weights = _make_checkpoint(new_path)

    with vllm_runner(MODEL_NAME, **ENGINE_KWARGS) as runner:
        llm = runner.llm
        old_cold = _run(llm)
        old_warm = _run(llm)

        with pytest.raises(ValueError, match="needs the worker in this process"):
            llm.reload_weights(weights_iterator=iter(new_weights.items()))
        _assert_same(_run(llm), old_warm)

        llm.reload_weights(weights_path=str(new_path))
        new = _run(llm)
        assert new.num_cached_tokens == 0
        assert new.token_ids != old_cold.token_ids

        llm.reload_weights(weights_path=hf_api().snapshot_download(MODEL_NAME))
        reloaded = _run(llm)
        assert reloaded.num_cached_tokens == 0
        _assert_same(reloaded, old_cold)
