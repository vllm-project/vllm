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
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.live_update.coordinator import ConflictError, LiveUpdateCoordinator
from vllm.v1.live_update.plan import (
    WORKER_EXTENSION,
    CodeChange,
    CodePlan,
    _check_affected,
    _check_engine,
    _check_ranks,
    plan_code_change,
    version,
)
from vllm.v1.live_update.worker import LiveUpdateWorkerExtension, _check_loaded_source
from vllm.v1.worker import utils, worker_base
from vllm.v1.worker.gpu.sample import gumbel, min_p, sampler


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
    with pytest.raises(ValueError, match="Only Python"):
        replace(change, mode="structural").compile()
    with pytest.raises(ValueError, match="Incompatible"):
        replace(change, mode="structural", kind="python").compile()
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


def test_triton_wrappers_must_keep_their_signature_and_configuration():
    base = """\
@triton.autotune(configs=configs, key=["n"])
@triton.jit(do_not_specialize=["n"])
def kernel(x, n):
    return x + n
"""
    change = CodeChange(
        kind="triton",
        target="vllm.v1.worker.example:kernel",
        base=base,
        candidate=base.replace("x + n", "x - n"),
    )
    assert change.compile()[0] == "L1"
    for old, new in (("x, n", "x, n=1"), ('["n"]', '["x"]')):
        with pytest.raises(ValueError, match="Only the target body"):
            replace(change, candidate=change.candidate.replace(old, new)).compile()
    with pytest.raises(ValueError, match="top-level"):
        replace(
            change,
            base=base.replace("triton.autotune", "other"),
            candidate=change.candidate.replace("triton.autotune", "other"),
        ).compile()


def test_triton_plan_requires_the_same_callers_on_every_rank():
    target = "example:helper"
    first = {"rank": 0, "affected": [target, "example:kernel"]}
    for other in ({}, {"affected": [target]}, {"affected": ["example:kernel"]}):
        with pytest.raises(ValueError, match="dependencies differ"):
            _check_affected([first, {"rank": 1, **other}], target)


if HAS_TRITON:

    @triton.autotune(
        configs=[triton.Config({}, num_warps=w) for w in (1, 2)], key=["n"]
    )
    @triton.jit
    def _tuned_caller(out, n):
        x = tl.arange(0, 32)
        y = gumbel._murmur3_rotl32(x.to(tl.uint32), 1)
        tl.store(out + x, y, mask=x < n)


@pytest.mark.skipif(not HAS_TRITON, reason="Requires native Triton JIT")
def test_triton_helper_restores_compiled_callers_and_tuner(worker):
    import torch

    base = Path(gumbel.__file__).read_text()
    change = CodeChange(
        kind="triton",
        target=f"{gumbel.__name__}:_murmur3_rotl32",
        base=base,
        candidate=base.replace("(value << shift) | (value >> (32 - shift))", "value"),
    )
    out = torch.empty(17, device=current_platform.device_type, dtype=torch.int32)

    def run():
        _tuned_caller[(1,)](out, out.numel())
        return out.tolist()

    a = run()
    assert a == list(range(0, 34, 2))
    entry = _tuned_caller.fn
    caches = entry.device_caches
    tuner = _tuned_caller.cache
    timings = _tuned_caller.configs_timings
    best = _tuned_caller.best_config
    assert tuner
    unrelated = gumbel._gumbel_combine_kernel.device_caches
    plan = worker.inspect_code_binding(change.target, change.kind)
    affected = plan["affected"]
    assert f"{gumbel.__name__}:_gumbel_sample_kernel" in affected
    assert f"{__name__}:_tuned_caller" in affected
    assert entry.device_caches is caches and _tuned_caller.cache is tuner

    def transact(op, before, after, changes, expected):
        ready = worker.prepare_code_change(
            op, before, after, changes, change.kind, tuple(affected)
        )
        assert "error" not in ready
        step = worker.update_code_binding
        run()
        original = step(op, "verify")["launches"]
        assert step(op, "commit")["base_hash"] == after
        assert run() == expected
        current = step(op, "verify")["launches"]
        assert current[0]["hash"] != original[0]["hash"]
        assert step(op, "finalize")["base_hash"] == after

    changes = [(change.target, change.mode, change.candidate)]
    transact(
        "install", change.base_hash, change.candidate_hash, changes, list(range(17))
    )
    assert entry.device_caches is not caches and _tuned_caller.cache is not tuner
    assert _tuned_caller.configs_timings is not timings

    @triton.jit
    def late_caller(out, helper: tl.constexpr):
        x = tl.arange(0, 16)
        tl.store(out + x, helper(x.to(tl.uint32), 1))

    alias = gumbel._murmur3_rotl32
    late_caller[(1,)](out, alias)
    assert out.tolist()[:16] == list(range(16))
    assert late_caller.device_caches
    stale = worker.prepare_code_change(
        "stale",
        change.candidate_hash,
        change.base_hash,
        [],
        change.kind,
        tuple(affected),
    )
    assert "error" in stale
    affected = worker.inspect_code_binding(change.target, change.kind)["affected"]
    assert f"{__name__}:{late_caller.fn.__qualname__}" in affected
    transact("restore", change.candidate_hash, change.base_hash, [], a)
    assert entry.device_caches is caches and _tuned_caller.cache is tuner
    assert _tuned_caller.configs_timings is timings
    assert _tuned_caller.best_config is best
    assert gumbel._gumbel_combine_kernel.device_caches is unrelated
    assert not late_caller.device_caches
    late_caller[(1,)](out, alias)
    assert out.tolist()[:16] == a[:16]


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


@pytest.mark.parametrize(
    "signature",
    [
        "x, scale=1.0",
        "x, *, bias=0",
        "x, *args, bias=1, **kwargs",
        "x=2",
    ],
)
def test_structural_signature_accepts_old_calls(signature):
    change = CodeChange(
        kind="python",
        target="vllm.v1.worker.example:f",
        mode="structural",
        base="def f(x): return x",
        candidate=f"def f({signature}): return x",
    )
    assert change.compile("L0")[0] == "L0"
    with pytest.raises(ValueError):
        replace(change, mode="body").compile()


@pytest.mark.parametrize(
    "signature",
    [
        "x, scale",
        "x, scale=1, *, bias",
        "renamed, scale=1",
        "scale=1, x=1",
        "x, /, scale=1",
        "x, scale=compute()",
    ],
)
def test_structural_signature_refuses_incompatible_or_dynamic_defaults(signature):
    change = CodeChange(
        kind="python",
        target="vllm.v1.worker.example:f",
        mode="structural",
        base="def f(x, scale=1): return x",
        candidate=f"def f({signature}): return x + 1",
    )
    with pytest.raises(ValueError):
        change.compile()


@pytest.mark.parametrize(
    "addition",
    [
        "import math as torch",
        "from math import *",
        "from . import utils",
        "import _unloaded_dependency",
        "class Helper:\n    value = initialize()",
        "class Helper(WorkerBase): pass",
        "def helper(): pass\ndef helper(): pass",
        "raise RuntimeError",
    ],
)
def test_structural_preflight_refuses_unsafe_additions(worker, addition):
    fn = worker.supports_draft_weight_updates
    source = inspect.getsource(fn)
    base = Path(worker_base.__file__).read_text()
    candidate = base.replace(source, source.replace("return False", "return True"))
    result = worker.inspect_code_binding(
        f"{worker_base.__name__}:{fn.__qualname__}",
        "python",
        candidate + "\n" + addition + "\n",
    )
    assert "error" in result
    assert not fn() and not hasattr(worker_base, "Helper")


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
    args = ("trial", change.base_hash)
    changes = [(change.target, change.mode, change.candidate)]
    assert "error" in prepare(*args, change.base_hash, changes)
    assert fn.__code__ is original
    assert "error" not in prepare(*args, change.candidate_hash, changes)
    assert fn.__code__ is original and not method()
    assert "error" in step("late", "commit")
    assert "error" not in step("trial", "verify")
    assert step("trial", "commit")["base_hash"] == change.candidate_hash
    assert method() and worker.supports_draft_weight_updates()
    assert step("trial", "rollback")["base_hash"] == change.base_hash
    assert not method() and fn.__code__ is original
    assert "error" not in step("trial", "verify")
    assert "error" not in step("trial", "finalize")


def test_structural_update_restores_the_entire_call_chain(worker):
    saved = worker.supports_draft_weight_updates
    fn = saved.__func__
    state = fn.__code__, fn.__defaults__, fn.__kwdefaults__, fn.__doc__
    annotations = fn.__annotations__.copy()
    annotate = getattr(fn, "__annotate__", None)
    base = Path(worker_base.__file__).read_text()
    source = inspect.getsource(fn)
    caller = CodeChange(
        kind="python",
        mode="structural",
        target=f"{worker_base.__name__}:{fn.__qualname__}",
        base=base,
        candidate=base.replace(
            source,
            """\
    def supports_draft_weight_updates(self, scale: float = 2.0, *, bias=1) -> bool:
        return self._enabled(scale + bias)

    def _enabled(self, x):
        return __class__ is WorkerBase and _check({}, marker=_Helper().value(x))
""",
        )
        + """
from vllm.v1.worker.utils import raise_if_nan_logits as _check
from math import sqrt as _sqrt

class _Helper:
    def value(self, x):
        return _sqrt(x * x)
""",
    )
    base = Path(utils.__file__).read_text()
    callee = CodeChange(
        kind="python",
        mode="structural",
        target=f"{utils.__name__}:raise_if_nan_logits",
        base=base,
        candidate=base.replace(
            "num_nans_in_logits: Mapping[str, int]) -> None:",
            "num_nans_in_logits: Mapping[str, int], *, marker=None) -> None:\n"
            "    if marker is not None:\n        return marker == 3",
        ),
    )
    for c in (caller, callee):
        assert worker.inspect_code_binding(c.target, c.kind, c.candidate) == {
            "rank": 0,
            "base_hash": c.base_hash,
        }
    assert "_check" not in vars(worker_base) and not saved()
    before = version((caller.base_hash, callee.base_hash))
    after = version((caller.candidate_hash, callee.candidate_hash))
    candidates = [(c.target, c.mode, c.candidate) for c in (caller, callee)]
    prepare, step = worker.prepare_code_change, worker.update_code_binding
    assert "error" not in prepare("miss", before, after, candidates)
    assert not saved()
    assert "error" in step("miss", "verify")
    assert "error" not in step("miss", "abort")
    assert "error" not in prepare("apply", before, after, candidates)
    assert not saved()
    utils.raise_if_nan_logits({})
    assert "error" not in step("apply", "verify")
    assert step("apply", "commit")["base_hash"] == after
    assert saved() and not saved(3.0, bias=2)
    assert fn is worker.supports_draft_weight_updates.__func__
    assert fn.__defaults__ == (2.0,) and fn.__kwdefaults__ == {"bias": 1}
    assert fn.__annotations__["scale"] is float
    assert "error" not in step("apply", "verify")
    assert "error" not in step("apply", "finalize")

    # A missed callee during restoration must put the full candidate back.
    assert "error" not in prepare("miss-undo", after, before, [])
    assert saved()
    assert "error" not in step("miss-undo", "verify")
    assert step("miss-undo", "commit")["base_hash"] == before
    assert not saved()
    assert "error" in step("miss-undo", "verify")
    assert step("miss-undo", "rollback")["base_hash"] == after
    assert saved()
    assert "error" not in step("miss-undo", "verify")
    assert "error" not in step("miss-undo", "finalize")

    assert "error" not in prepare("undo", after, before, [])
    assert saved()
    assert "error" not in step("undo", "verify")
    assert step("undo", "commit")["base_hash"] == before
    assert not saved()
    utils.raise_if_nan_logits({})
    assert "error" not in step("undo", "verify")
    assert "error" not in step("undo", "finalize")
    assert fn.__annotations__ == annotations
    assert getattr(fn, "__annotate__", None) is annotate
    assert (fn.__code__, fn.__defaults__, fn.__kwdefaults__, fn.__doc__) == state
    assert not hasattr(worker, "_enabled")
    assert {"_check", "_sqrt", "_Helper"}.isdisjoint(vars(worker_base))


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
