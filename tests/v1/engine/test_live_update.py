# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import hashlib
import inspect
from dataclasses import replace
from pathlib import Path

import pytest

from tests.config_utils import create_test_model_config, create_test_vllm_config
from vllm.config import ParallelConfig
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.sampling_params import SamplingParams
from vllm.triton_utils import HAS_TRITON
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.live_update.coordinator import ConflictError, LiveUpdateCoordinator
from vllm.v1.live_update.plan import (
    WORKER_EXTENSION,
    CodeChange,
    CodePlan,
    _check_engine,
    _check_ranks,
    plan_code_change,
)
from vllm.v1.live_update.worker import LiveUpdateWorkerExtension, _check_loaded_source
from vllm.v1.worker import worker_base
from vllm.v1.worker.gpu.sample import min_p, sampler


class Worker(worker_base.WorkerBase, LiveUpdateWorkerExtension):
    pass


@pytest.fixture
def worker():
    config = create_test_vllm_config(
        model_config_kwargs={"enforce_eager": True},
        parallel_config=ParallelConfig(worker_extension_cls=WORKER_EXTENSION),
    )
    return Worker(config, local_rank=0, rank=0, distributed_init_method="env://")


def test_dry_run_checks_live_sampler_without_changing_it(worker):
    fn = sampler.Sampler.get_logprobs_dims
    original = fn.__code__
    base = Path(sampler.__file__).read_text()
    change = CodeChange(
        kind="python",
        target=f"{sampler.__name__}:Sampler.get_logprobs_dims",
        base=base,
        candidate=base.replace(
            "return num_logprobs, max_token_ids", "raise AssertionError"
        ),
    )
    assert change.compile(max_level="L0")[0] == "L0"
    reply = worker.inspect_code_binding(change.target, change.kind)
    assert reply == {"rank": 0, "base_hash": hashlib.sha256(base.encode()).hexdigest()}
    assert sampler.Sampler.get_logprobs_dims is fn
    assert fn.__code__ is original


def test_triton_requires_l1_and_cannot_be_declared_as_python(worker):
    base = Path(min_p.__file__).read_text()
    change = CodeChange(
        kind="triton",
        target=f"{min_p.__name__}:_min_p_kernel",
        base=base,
        candidate=base.replace("if min_p == 0.0:", "if min_p <= 0.0:"),
    )
    assert change.compile()[0] == "L1"
    with pytest.raises(ValueError, match="requires L1"):
        change.compile(max_level="L0")
    with pytest.raises(ValueError, match="undecorated"):
        replace(change, kind="python").compile()
    reply = worker.inspect_code_binding(change.target, change.kind)
    if HAS_TRITON:
        assert reply["base_hash"] == hashlib.sha256(base.encode()).hexdigest()
    else:
        assert "loaded Triton JIT function" in reply["error"]


def test_disk_and_triton_source_can_drift_independently():
    base = Path(min_p.__file__).read_text()
    kernel = min_p._min_p_kernel
    fn = getattr(kernel, "fn", kernel)
    jit_source = inspect.getsource(fn).removeprefix("@triton.jit\n")
    _check_loaded_source(base, fn, jit_source)
    with pytest.raises(ValueError, match="Loaded code differs"):
        _check_loaded_source(base.replace("min_p == 0.0", "min_p <= 0.0"), fn)
    with pytest.raises(ValueError, match="Loaded Triton source differs"):
        _check_loaded_source(
            base, fn, jit_source.replace("min_p == 0.0", "min_p <= 0.0")
        )


@pytest.mark.parametrize(
    "candidate",
    [
        "def f(x=1): return x  # comment",
        "def f(x=2): return x + 1",
        "def f(x, y): return x + y",
        "def f(x=1): return x + 1\nOTHER = 2",
        "def f(x=1): yield x",
        "def f(x=1): break",
        "def f(x=1): return x + 1\ndef f(x=1): return x",
        "@other\ndef f(x=1): return x + 1",
    ],
)
def test_only_function_body_changes_are_allowed(candidate):
    change = CodeChange(
        kind="python",
        target="vllm.v1.worker.example:f",
        base="def f(x=1): return x",
        candidate=candidate,
    )
    with pytest.raises(ValueError):
        change.compile()


def test_requires_opt_in():
    config = create_test_vllm_config(model_config_kwargs={"enforce_eager": True})
    with pytest.raises(ValueError, match="worker_extension_cls"):
        _check_engine(config)


def test_only_eager_execution_is_supported():
    config = create_test_vllm_config(
        parallel_config=ParallelConfig(worker_extension_cls=WORKER_EXTENSION),
    )
    with pytest.raises(ValueError, match="eager|L2"):
        _check_engine(config)


@pytest.mark.parametrize("ranks", [(0,), (0, 0), (0, 2), (False, 1), (0, 1, 1)])
def test_requires_exactly_one_reply_per_rank(ranks):
    replies = [{"rank": rank, "base_hash": "a"} for rank in ranks]
    with pytest.raises(ValueError, match="each rank"):
        _check_ranks(replies, 2, "a")


def test_one_stale_rank_refuses_the_plan():
    replies = [{"rank": 1, "base_hash": "b"}, {"rank": 0, "base_hash": "a"}]
    with pytest.raises(ValueError, match="Rank 1: Base hash mismatch"):
        _check_ranks(replies, 2, "a")


@pytest.mark.parametrize("ack", ["0:previous:commit", "0:trial:prepare"])
def test_wrong_transaction_or_phase_is_not_a_commit(ack):
    replies = [
        {"rank": 0, "ack": "0:trial:commit", "base_hash": "b"},
        {"rank": 1, "ack": ack, "base_hash": "b"},
    ]
    with pytest.raises(RuntimeError, match="Unexpected transaction or phase"):
        _check_ranks(replies, 2, "b", ack="0:trial:commit")


def test_prepare_commit_and_rollback_preserve_bound_methods(worker):
    method = worker.supports_draft_weight_updates
    fn = method.__func__
    original = fn.__code__
    base = Path(worker_base.__file__).read_text()
    source = inspect.getsource(fn)
    change = CodeChange(
        kind="python",
        target=f"{worker_base.__name__}:{fn.__qualname__}",
        base=base,
        candidate=base.replace(source, source.replace("return False", "return True")),
    )
    prepare = worker.prepare_code_change
    step = worker.update_code_binding
    args = ("trial", change.target, change.base_hash)
    assert "error" in prepare(*args, change.base_hash, change.candidate)
    assert fn.__code__ is original
    assert "error" not in prepare(*args, change.candidate_hash, change.candidate)
    assert fn.__code__ is original and not method()
    assert "error" in step("late", "commit")
    assert "error" not in step("trial", "verify")
    assert step("trial", "commit")["base_hash"] == change.candidate_hash
    assert method() and worker.supports_draft_weight_updates()
    assert step("trial", "rollback")["base_hash"] == change.base_hash
    assert not method() and fn.__code__ is original
    assert "error" not in step("trial", "verify")
    assert "error" not in step("trial", "finalize")


@pytest.mark.asyncio
async def test_plan_through_engine_rpc():
    async def generate(request_id: str) -> list[int]:
        params = SamplingParams(max_tokens=1, temperature=0, detokenize=False)
        async for out in engine.generate(
            prompt={"prompt_token_ids": [1, 2, 3]},
            sampling_params=params,
            request_id=request_id,
        ):
            if out.finished:
                return list(out.outputs[0].token_ids)
        raise AssertionError("No final output")

    base = Path(worker_base.__file__).read_text()
    change = CodeChange(
        kind="python",
        target=f"{worker_base.__name__}:WorkerWrapperBase.execute_model",
        base=base,
        candidate=base.replace(
            "return self.worker.execute_model(scheduler_output)", "raise AssertionError"
        ),
    )
    args = AsyncEngineArgs(
        model=create_test_model_config().model,
        load_format="dummy",
        skip_tokenizer_init=True,
        enforce_eager=True,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=8 * 1024**2,
        max_model_len=64,
        max_num_seqs=2,
        worker_extension_cls=WORKER_EXTENSION,
    )
    engine = AsyncLLM.from_engine_args(args)
    try:
        before = await generate("before")
        assert len(before) == 1
        missing = replace(
            change, target="vllm.v1.worker.not_loaded:WorkerWrapperBase.execute_model"
        )
        with pytest.raises(ValueError, match="Rank 0: Target module is not loaded"):
            await plan_code_change(engine, missing)
        stale = replace(change, base=base + "\n")
        with pytest.raises(ValueError, match="Base hash mismatch"):
            await plan_code_change(engine, stale)
        assert await plan_code_change(engine, change) == CodePlan(
            target=change.target,
            level="L0",
            base_hash=hashlib.sha256(base.encode()).hexdigest(),
            candidate_hash=hashlib.sha256(change.candidate.encode()).hexdigest(),
            ranks=(0,),
        )
        assert await generate("after") == before
        control = LiveUpdateCoordinator(engine)
        unused = CodeChange(
            kind="python",
            target=f"{worker_base.__name__}:WorkerBase.get_model_inspection",
            base=base,
            candidate=base.replace(
                "return format_model_inspection(self.get_model())",
                "raise AssertionError",
            ),
        )

        async def update(op):
            return await control.update(
                unused,
                expected_instance_id=control.instance_id,
                expected_revision=0,
                operation_id=op,
                dry_run=False,
            )

        await engine.pause_generation(mode="wait")
        with pytest.raises(ConflictError, match="already paused"):
            await update("paused")
        assert await engine.is_paused()
        await engine.resume_generation()

        started = asyncio.Event()

        async def waiting_request():
            started.set()
            async with control.admit():
                return await generate("queued")

        async with control.admit():
            request = asyncio.create_task(update("unused"))
            async with asyncio.timeout(15):
                while control.ready.is_set():
                    if request.done():
                        pytest.fail(f"Update did not drain: {request.result()}")
                    await asyncio.sleep(0)
            queued = asyncio.create_task(waiting_request())
            await started.wait()
            assert not queued.done()
            with pytest.raises(ConflictError):
                await update("concurrent")
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
        assert await asyncio.wait_for(queued, timeout=30) == before
        assert control.status()["last_result"]["outcome"] == "rejected"
        assert control.revision == 0
        assert not await engine.is_paused()
    finally:
        engine.shutdown()
