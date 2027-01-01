# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the breakable cudagraph primitives."""

from __future__ import annotations

import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.platforms import current_platform

DEVICE_TYPE = current_platform.device_type
HAS_DEVICE_GRAPH = current_platform.is_cuda_alike() or current_platform.is_xpu()

if current_platform.is_xpu():
    from vllm.v1.worker.xpu_model_runner import _torch_cuda_wrapper

    # Route torch.cuda graph/stream APIs to torch.xpu, as XPUModelRunner does.
    with _torch_cuda_wrapper():
        pass


@pytest.fixture(autouse=True)
def _enable_breakable_cudagraph(monkeypatch: pytest.MonkeyPatch):
    """Enable breakable cudagraphs for this module's tests only.

    A per-test fixture suffices. monkeypatch restores the env so other
    test files running in the same pytest process are unaffected (a
    module-level os.environ assignment used to leak into
    test_cudagraph_dispatch.py and break it).
    """
    import vllm.envs as envs

    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")
    envs.disable_envs_cache()


@pytest.mark.parametrize("use_breakable", [False, True])
def test_piecewise_capture_rebuilds_metadata_only_for_breakable_graphs(use_breakable):
    from tests.config_utils import create_test_vllm_config
    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import (
        BatchExecutionDescriptor,
        CudaGraphManager,
    )

    config = create_test_vllm_config()
    config.compilation_config.use_breakable_cudagraph = use_breakable
    config.compilation_config.prefill_cudagraph_capture_token_sizes = [8]
    with patch("vllm.v1.worker.gpu.cudagraph_utils.get_pp_group"):
        manager = CudaGraphManager(
            config, torch.device("cpu"), CUDAGraphMode.PIECEWISE, {1: 8}
        )
    desc = BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 8, None)

    forward_calls = []

    def create_forward_fn(desc_arg):
        assert desc_arg == desc
        metadata = object()

        def forward_fn(cg_mode):
            forward_calls.append((cg_mode, metadata))

        return forward_fn

    capture_stream = object()
    with (
        patch.object(current_platform, "get_global_graph_pool", return_value=None),
        patch(
            "vllm.v1.worker.gpu.cudagraph_utils.graph_capture",
            return_value=nullcontext(SimpleNamespace(stream=capture_stream)),
        ),
        patch(
            "vllm.v1.worker.gpu.cudagraph_utils.is_global_first_rank",
            return_value=False,
        ),
    ):
        manager.capture(create_forward_fn)

    assert manager.capture_stream is capture_stream
    assert [mode for mode, _ in forward_calls] == [
        CUDAGraphMode.NONE,
        CUDAGraphMode.PIECEWISE,
    ]
    assert (forward_calls[0][1] is not forward_calls[1][1]) == use_breakable


@pytest.fixture(autouse=True)
def _reset_breakable_tls():
    """Defensively clear thread-local capture state between tests so a
    failure in one test can't leak "nested capture" errors into the next."""
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    BreakableCUDAGraphCapture._tls.active = None
    yield
    BreakableCUDAGraphCapture._tls.active = None


@pytest.fixture
def cuda_capture_stream():
    """A non-default CUDA stream suitable for cudagraph capture.

    `CUDAGraph.capture_begin` refuses to capture from the default
    stream, so all capture-using tests need to run under
    `torch.cuda.stream(...)` for a separate stream.
    """
    if not HAS_DEVICE_GRAPH:
        pytest.skip("CUDA or XPU graph required")
    from vllm.utils.torch_utils import _current_stream_tls

    prev_stream = getattr(_current_stream_tls, "value", None)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        yield stream
    torch.cuda.current_stream().wait_stream(stream)
    # Exiting torch.cuda.stream() records the default stream in vllm's
    # patched set_stream cache. A later CUDAGraphWrapper capture in the same
    # process would then run on the default stream, which cannot capture
    # (this broke test_cudagraph_dispatch.py when run in-process after this
    # file). Restore the pre-fixture value so this module leaves no trace.
    _current_stream_tls.value = prev_stream


# ---------------------------------------------------------------------------
# eager_break_during_capture: outside capture
# ---------------------------------------------------------------------------


def test_decorator_passthrough_outside_capture():
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture

    calls = []

    @eager_break_during_capture
    def f(x):
        calls.append(x)
        return x * 2

    assert f(3) == 6
    assert calls == [3]


@pytest.mark.parametrize("enabled", [False, True])
def test_decorator_passthrough_returns_fn_result(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
):
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture

    if not enabled:
        monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH")
    sentinel = object()

    @eager_break_during_capture
    def f():
        return sentinel

    assert f() is sentinel


def test_decorator_breaks_when_enabled_after_decoration(
    monkeypatch: pytest.MonkeyPatch,
):
    """VllmConfig can enable breakable cudagraphs after the decorated module
    was imported (e.g. on a cold model-info cache); the op must still break."""
    from vllm.compilation.breakable_cudagraph import (
        BreakableCUDAGraphCapture,
        eager_break_during_capture,
    )

    monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH")

    @eager_break_during_capture
    def op(x):
        return x + 1

    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")

    class _Capture:
        _capturing = True

        def __init__(self):
            self.eager = []

        def add_eager(self, fn):
            self.eager.append(fn)
            return fn()

    capture = _Capture()
    BreakableCUDAGraphCapture._tls.active = capture
    assert op(1) == 2
    assert len(capture.eager) == 1


def test_mla_pcp_gather_replays_with_step_split(monkeypatch, cuda_capture_stream):
    """The PCP cache-input gather depends on each step's decode/prefill split,
    so it replays eagerly with that step's metadata, filling fixed-size buffers
    padded with PAD_SLOT_ID so the cache write after it stays in the graph."""
    from types import SimpleNamespace

    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.model_executor.layers.attention import mla_attention
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID
    from vllm.v1.attention.ops import pcp as attention_pcp

    layer = object.__new__(mla_attention.MLAAttention)
    layer.layer_name = "layer"
    layer.use_pcp = True
    layer.pcp_shard_decode_requests = False
    step = {"metadata": SimpleNamespace(num_decode_tokens=2, pcp_partitioned=True)}
    monkeypatch.setattr(
        mla_attention,
        "get_attention_context",
        lambda _: (step["metadata"], None, None, None),
    )
    # Rank 1's rows are rank 0's plus 10; its copy of the decode is not written.
    pcp_group = SimpleNamespace(
        world_size=2, all_gather=lambda t, dim: torch.cat((t, t + 10), dim=dim)
    )
    monkeypatch.setattr(mla_attention, "get_pcp_group", lambda: pcp_group)
    monkeypatch.setattr(attention_pcp, "get_pcp_group", lambda: pcp_group)

    kv_c = torch.zeros(2, 1, device=DEVICE_TYPE)
    k_pe = torch.zeros(2, 1, 1, device=DEVICE_TYPE)
    slots = torch.tensor([100, 101, PAD_SLOT_ID, 103], device=DEVICE_TYPE)
    cache = torch.zeros(201, 1, device=DEVICE_TYPE)

    cap = BreakableCUDAGraphCapture()
    with cap:  # Captured on a decode-only step.
        out_kv_c, _, out_slots = layer._gather_pcp_cache_inputs(kv_c, k_pe, slots)
        rows = torch.where(out_slots >= 0, out_slots, cache.shape[0] - 1)
        cache.index_copy_(0, rows, out_kv_c)
    assert cap.num_eager_breaks == 1

    step["metadata"] = SimpleNamespace(num_decode_tokens=1, pcp_partitioned=True)
    kv_c.copy_(torch.tensor([[5.0], [6.0]]))
    cache.zero_()
    cap.replay()
    torch.accelerator.synchronize()
    assert cache[[100, 101, 103], 0].tolist() == [5.0, 6.0, 16.0]


def test_attention_op_breaks_when_imported_before_enable(tmp_path):
    """Importing the attention module before the flag is set must still yield
    the breakable wrapper (functools.wraps copies __name__/__wrapped__, so
    compare code objects)."""
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k != "VLLM_USE_BREAKABLE_CUDAGRAPH"}
    env["VLLM_CACHE_ROOT"] = str(tmp_path)
    code = (
        "import vllm.model_executor.layers.attention.attention as a\n"
        "import vllm.compilation.breakable_cudagraph as b\n"
        "c = a.unified_attention_with_output.__code__\n"
        "w = b.eager_break_during_capture(lambda: None).__code__\n"
        "assert (c.co_filename, c.co_name) == (w.co_filename, w.co_name), c\n"
    )
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


@pytest.mark.parametrize("enabled", [False, True])
def test_decorated_op_traces_without_graph_break(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
):
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture

    if not enabled:
        monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH")

    @eager_break_during_capture
    def op(x):
        return x * 2 + 1

    def f(x):
        return op(x).sin()

    torch._dynamo.reset()
    x = torch.randn(4)
    compiled = torch.compile(f, fullgraph=True, backend="eager")
    torch.testing.assert_close(compiled(x), f(x))


# ---------------------------------------------------------------------------
# BreakableCUDAGraphCapture: thread-local + nested rejection
# ---------------------------------------------------------------------------


def test_current_is_none_when_inactive():
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    assert BreakableCUDAGraphCapture.current() is None
    assert BreakableCUDAGraphCapture.is_active() is False


def test_thread_local_active_during_context(cuda_capture_stream):
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    cap = BreakableCUDAGraphCapture()
    with cap:
        assert BreakableCUDAGraphCapture.current() is cap
        assert BreakableCUDAGraphCapture.is_active() is True
    assert BreakableCUDAGraphCapture.current() is None


def test_nested_capture_raises(cuda_capture_stream):
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    outer = BreakableCUDAGraphCapture()
    inner = BreakableCUDAGraphCapture()
    with outer, pytest.raises(RuntimeError, match="Nested.*not supported"), inner:
        pass


def test_active_state_isolated_across_threads(cuda_capture_stream):
    """Verify the thread-local 'active capture' slot is per-thread.

    We don't run concurrent captures here -- CUDA only supports one
    in-flight capture per stream and we keep tests cheap. We just check
    that the worker thread sees its own slot as None while the main
    thread has a capture active.
    """
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    worker_view: dict[str, BreakableCUDAGraphCapture | None] = {}

    def worker():
        worker_view["state"] = BreakableCUDAGraphCapture.current()

    main_cap = BreakableCUDAGraphCapture()
    with main_cap:
        # Main thread has a live capture.
        assert BreakableCUDAGraphCapture.current() is main_cap
        t = threading.Thread(target=worker)
        t.start()
        t.join()

    # Worker thread saw None -- thread-local separation works.
    assert worker_view["state"] is None
    # Main thread's slot is cleared on exit.
    assert BreakableCUDAGraphCapture.current() is None


# ---------------------------------------------------------------------------
# Segment list construction
# ---------------------------------------------------------------------------


def test_capture_with_no_eager_break_records_one_graph(cuda_capture_stream):
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    x = torch.zeros(4, device=DEVICE_TYPE)
    cap = BreakableCUDAGraphCapture()
    with cap:
        x.add_(1.0)
    assert len(cap.segments) == 1
    assert cap.num_graphs == 1
    assert cap.num_eager_breaks == 0


def test_manager_reuses_plan_after_release(dist_init, cuda_capture_stream):
    """Both FULL and breakable graphs must replay without rerunning Python."""
    from tests.config_utils import create_test_vllm_config
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import BatchDescriptor, set_forward_context
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    config = create_test_vllm_config()
    config.compilation_config.prefill_cudagraph_capture_token_sizes = [4]
    config.compilation_config.decode_cudagraph_capture_request_sizes = [4]
    x = torch.zeros(4, device=DEVICE_TYPE)
    manager = CudaGraphManager(
        config, x.device, CUDAGraphMode.FULL_AND_PIECEWISE, {1: 4}
    )

    class Increment(torch.nn.Module):
        calls = 0

        def forward(self, x):
            self.calls += 1
            return x.add_(1)

    model = Increment()
    manager.init_breakable_cg_runner(model)
    runner = GPUModelRunner(config, x.device)
    runner.cudagraph_manager = manager
    runner.model_state = DefaultModelState(config, model, None, x.device)

    def forward(mode):
        if mode == CUDAGraphMode.PIECEWISE:
            with set_forward_context(
                None,
                config,
                cudagraph_runtime_mode=mode,
                batch_descriptor=BatchDescriptor(num_tokens=4),
            ):
                manager.run_pw_graph(model, {"x": x})
        else:
            model(x)

    plan = manager.prepare_capture()
    full = plan.match(3, 3, 1, 0)
    pw = plan.match(1, 3, None, 0)
    assert (full.cg_mode, pw.cg_mode) == (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE)
    for value in (3, 7):
        assert manager.dispatch(3, 3, 1, 0).cg_mode == CUDAGraphMode.NONE
        assert manager.dispatch(1, 3, None, 0).cg_mode == CUDAGraphMode.NONE
        manager.capture(lambda _: forward, stream=cuda_capture_stream)
        assert manager.dispatch(3, 3, 1, 0) == full
        assert manager.dispatch(1, 3, None, 0) == pw
        calls = model.calls
        x.fill_(value)
        manager.run_fullgraph(full)
        forward(pw.cg_mode)
        assert model.calls == calls
        assert x.tolist() == [value + 2] * 4
        runner.release_graphs()
        assert manager.plan is plan


def test_shutdown_allows_recapture_with_live_outputs(cuda_capture_stream):
    """A previous engine's graph outputs can outlive its graphs and shutdown."""
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.shutdown import free_before_shutdown

    vllm_config = VllmConfig()
    free_before_shutdown(vllm_config)
    x = torch.ones(4, device=DEVICE_TYPE)
    first = BreakableCUDAGraphCapture(pool=current_platform.get_global_graph_pool())
    with first:
        old_output = x + 1
    first.replay()
    torch.accelerator.synchronize()
    del first

    free_before_shutdown(vllm_config)
    torch.accelerator.empty_cache()

    second = BreakableCUDAGraphCapture(pool=current_platform.get_global_graph_pool())
    with second:
        new_output = x + 2
    x.fill_(3)
    second.replay()
    torch.accelerator.synchronize()
    assert torch.equal(old_output, torch.full_like(x, 2))
    assert torch.equal(new_output, torch.full_like(x, 5))


def test_add_eager_creates_alternating_graph_eager_graph(cuda_capture_stream):
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    x = torch.zeros(4, device=DEVICE_TYPE)
    counter = {"eager_calls": 0}

    def eager_step():
        counter["eager_calls"] += 1
        x.add_(10.0)

    cap = BreakableCUDAGraphCapture()
    with cap:
        x.add_(1.0)
        cap.add_eager(eager_step)
        x.add_(1.0)
        cap.add_eager(eager_step)
        x.add_(1.0)
    # 3 graph segments + 2 eager segments, interleaved as G E G E G.
    assert len(cap.segments) == 5
    assert cap.num_graphs == 3
    assert cap.num_eager_breaks == 2
    # Eager fn is stored as-is in the segment list, so we can confirm
    # the alternation pattern by identity check.
    assert cap.segments[1] is eager_step
    assert cap.segments[3] is eager_step
    assert counter["eager_calls"] == 2  # only the in-capture invocation


# ---------------------------------------------------------------------------
# Capture vs eager numerical equivalence
# ---------------------------------------------------------------------------


def test_capture_replay_matches_eager_simple(cuda_capture_stream):
    """Verify that replay reproduces the same end-state as a single eager
    forward, with an eager break in the middle.

    Note: during capture, the *captured* kernels are recorded but NOT
    executed (that's CUDA-graph semantics). Only the eager segments
    actually mutate state at capture time. So we check correctness after
    `replay()`, not after `with cap:` exits.
    """
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    x = torch.zeros(8, device=DEVICE_TYPE)
    log: list[str] = []

    def eager_break_op():
        x.mul_(2.0)
        log.append("eager")

    cap = BreakableCUDAGraphCapture()
    with cap:
        x.add_(1.0)  # recorded into graph[0]
        cap.add_eager(eager_break_op)  # runs eagerly: x *= 2
        x.add_(5.0)  # recorded into graph[1]

    # Capture-time: graph kernels were recorded only; eager segment ran
    # once on x == 0, leaving x == 0.
    torch.accelerator.synchronize()
    assert torch.equal(x, torch.zeros(8, device=DEVICE_TYPE))
    assert log == ["eager"]

    # Replay with a fresh input: 10 -> 11 -> 22 -> 27.
    x.fill_(10.0)
    cap.replay()
    torch.accelerator.synchronize()
    assert torch.equal(x, torch.full((8,), 27.0, device=DEVICE_TYPE))
    assert log == ["eager", "eager"]

    # Replay again with another input: 100 -> 101 -> 202 -> 207.
    x.fill_(100.0)
    cap.replay()
    torch.accelerator.synchronize()
    assert torch.equal(x, torch.full((8,), 207.0, device=DEVICE_TYPE))
    assert log == ["eager", "eager", "eager"]


def test_decorator_breaks_when_invoked_inside_capture(cuda_capture_stream):
    """Verify @eager_break_during_capture correctly routes through
    add_eager when inside a capture context, and runs straight through
    when there's no active capture."""
    from vllm.compilation.breakable_cudagraph import (
        BreakableCUDAGraphCapture,
        eager_break_during_capture,
    )

    @eager_break_during_capture
    def attention_like(t: torch.Tensor) -> None:
        # In-place double; stands in for "real" attention work.
        t.mul_(2.0)

    x = torch.zeros(4, device=DEVICE_TYPE)

    # Outside capture: decorator should just call through.
    x.fill_(3.0)
    attention_like(x)
    torch.accelerator.synchronize()
    assert torch.equal(x, torch.full((4,), 6.0, device=DEVICE_TYPE))

    # Inside capture: decorator should split the graph. Only the eager
    # segment actually mutates state during capture.
    x.fill_(0.0)
    cap = BreakableCUDAGraphCapture()
    with cap:
        x.add_(5.0)  # recorded
        attention_like(x)  # eager: x *= 2 (on x == 0, no-op)
        x.add_(1.0)  # recorded
    torch.accelerator.synchronize()
    assert torch.equal(x, torch.zeros(4, device=DEVICE_TYPE))
    # 2 graph segments + 1 eager segment, ordered G E G; the arithmetic
    # equivalence check below verifies the ordering.
    assert len(cap.segments) == 3
    assert cap.num_graphs == 2
    assert cap.num_eager_breaks == 1

    # Replay: 2 -> 7 -> 14 -> 15.
    x.fill_(2.0)
    cap.replay()
    torch.accelerator.synchronize()
    assert torch.equal(x, torch.full((4,), 15.0, device=DEVICE_TYPE))


@pytest.mark.parametrize("keyword", [False, True])
def test_quantized_activation_replay_does_not_retain_tensors(
    cuda_capture_stream, keyword
):
    """Release the producer tensors while preserving both buffers on replay."""
    import gc
    import weakref

    from vllm.compilation.breakable_cudagraph import (
        BreakableCUDAGraphCapture,
        eager_break_during_capture,
    )
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    @eager_break_during_capture
    def consume(x, data_out, scale_out):
        data_out.copy_(x.data)
        scale_out.copy_(x.scale)

    source = torch.ones((128, 128), device=DEVICE_TYPE, dtype=torch.bfloat16)
    data_out = source.to(torch.float8_e4m3fn)
    scale_out = source[:, ::32].to(torch.uint8)
    output = torch.empty_like(source)
    cap = BreakableCUDAGraphCapture()
    with cap:
        data = source.to(torch.float8_e4m3fn)
        scale = source[:, ::32].to(torch.uint8)
        activation = QuantizedActivation(
            data, scale, source.dtype, source.shape, kMxfp8Dynamic
        )
        data_ref, scale_ref = weakref.ref(data), weakref.ref(scale)
        if keyword:
            consume(x=activation, data_out=data_out, scale_out=scale_out)
        else:
            consume(activation, data_out, scale_out)
        output.copy_(data_out)

    del data, scale, activation
    gc.collect()
    assert data_ref() is None
    assert scale_ref() is None

    for value in (1, 2, 3):
        source.fill_(value)
        cap.replay()
        cuda_capture_stream.synchronize()
        torch.testing.assert_close(output, source, rtol=0, atol=0)
        torch.testing.assert_close(scale_out, source[:, ::32].to(torch.uint8))


def test_eager_attention_inside_multistream_overlap(cuda_capture_stream):
    """Handle an eager attention break inside a multi-stream overlap region."""
    from vllm.compilation.breakable_cudagraph import (
        BreakableCUDAGraphCapture,
        eager_break_during_capture,
    )
    from vllm.utils.multi_stream_utils import maybe_execute_in_parallel

    x = torch.zeros(1024, device=DEVICE_TYPE)
    output = torch.empty_like(x)
    aux_stream = torch.cuda.Stream()
    main_event = torch.cuda.Event()
    aux_event = torch.cuda.Event()

    @eager_break_during_capture
    def attention(query: torch.Tensor, out: torch.Tensor) -> None:
        torch.add(query, 3.0, out=out)

    def attention_frontend() -> torch.Tensor:
        query = x * 2.0
        attention_output = torch.empty_like(x)
        attention(query, attention_output)
        return attention_output

    cap = BreakableCUDAGraphCapture()
    with cap:
        attention_output, gate = maybe_execute_in_parallel(
            attention_frontend,
            lambda: x * 5.0,
            main_event,
            aux_event,
            aux_stream,
        )
        torch.add(attention_output, gate, out=output)

    assert cap.num_graphs == 2
    assert cap.num_eager_breaks == 1

    for value in (1.0, 7.0, 19.0):
        x.fill_(value)
        cap.replay()
        cuda_capture_stream.synchronize()
        torch.testing.assert_close(
            output,
            torch.full_like(output, value * 7.0 + 3.0),
        )


# ---------------------------------------------------------------------------
# Replay ordering
# ---------------------------------------------------------------------------


def test_replay_invokes_eager_segments_in_order(cuda_capture_stream):
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    log: list[str] = []
    x = torch.zeros(1, device=DEVICE_TYPE)

    def make_eager(name):
        def step():
            log.append(name)
            x.add_(1.0)

        return step

    cap = BreakableCUDAGraphCapture()
    with cap:
        x.add_(1.0)
        cap.add_eager(make_eager("A"))
        x.add_(1.0)
        cap.add_eager(make_eager("B"))
        x.add_(1.0)
        cap.add_eager(make_eager("C"))
        x.add_(1.0)

    # Capture-time invocation order
    assert log == ["A", "B", "C"]

    log.clear()
    cap.replay()
    torch.accelerator.synchronize()
    assert log == ["A", "B", "C"]


# ---------------------------------------------------------------------------
# Capture cleanup releases thread-local even if body raises
# ---------------------------------------------------------------------------


def test_exception_in_body_clears_active(cuda_capture_stream):
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    cap = BreakableCUDAGraphCapture()
    with pytest.raises(RuntimeError, match="boom"), cap:
        raise RuntimeError("boom")

    # active must be reset even after an exception inside the body
    assert BreakableCUDAGraphCapture.current() is None


# ---------------------------------------------------------------------------
# Nested decorated ops: inner op must not trigger a recursive eager break
# ---------------------------------------------------------------------------


def test_nested_decorated_op_runs_inline(cuda_capture_stream):
    """A decorated op invoked from inside another decorated op's eager
    body must execute inline -- starting a second eager break mid-flight
    corrupts the segment state and explodes `_begin_segment`'s assert.

    This mirrors the deepseek_v4_attention case where the outer attention
    op's impl internally dispatches sparse_attn_indexer (also decorated).
    """
    from vllm.compilation.breakable_cudagraph import (
        BreakableCUDAGraphCapture,
        eager_break_during_capture,
    )

    x = torch.zeros(4, device=DEVICE_TYPE)
    inner_calls = 0

    @eager_break_during_capture
    def inner_op(t: torch.Tensor) -> None:
        nonlocal inner_calls
        inner_calls += 1
        t.add_(1.0)

    @eager_break_during_capture
    def outer_op(t: torch.Tensor) -> None:
        # outer body calls another decorated op -- this is the case that
        # used to assert in _begin_segment.
        inner_op(t)
        t.add_(10.0)

    cap = BreakableCUDAGraphCapture()
    with cap:
        x.add_(2.0)  # recorded in graph[0]
        outer_op(x)  # one eager break, inner runs inline
        x.add_(100.0)  # recorded in graph[1]

    # Exactly one eager break (the outer); inner must NOT add a second.
    assert cap.num_graphs == 2
    assert cap.num_eager_breaks == 1
    assert inner_calls == 1  # only the capture-time invocation

    x.fill_(0.0)
    cap.replay()
    torch.accelerator.synchronize()
    # 0 -> +2 -> +1 (inner) -> +10 (outer) -> +100 = 113
    assert torch.equal(x, torch.full((4,), 113.0, device=DEVICE_TYPE))
    assert inner_calls == 2  # replay invokes the outer's lambda again


# ---------------------------------------------------------------------------
# BreakableCUDAGraphWrapper: runtime_mode dispatch gating
# ---------------------------------------------------------------------------


def test_target_release_preserves_draft_replay(dist_init, cuda_capture_stream):
    """Each manager releases its own graphs and picks up the new shared pool."""
    from tests.config_utils import create_test_vllm_config
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import BatchDescriptor, set_forward_context
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    config = create_test_vllm_config()
    config.compilation_config.prefill_cudagraph_capture_token_sizes = [4]
    pw = CUDAGraphMode.PIECEWISE
    desc = BatchDescriptor(num_tokens=4)
    x = torch.zeros(4, device=DEVICE_TYPE)
    target = CudaGraphManager(config, x.device, pw, {1: 4})
    draft = CudaGraphManager(config, x.device, pw, {1: 4})

    class Increment(torch.nn.Module):
        calls = 0

        def forward(self, x):
            self.calls += 1
            return x.add_(1)

    model = Increment()
    target.init_breakable_cg_runner(model)
    draft.init_breakable_cg_runner(model)
    runner = GPUModelRunner(config, x.device)
    runner.model_state = DefaultModelState(config, model, None, x.device)
    runner.cudagraph_manager = target

    def capture(manager):
        def forward(mode):
            with set_forward_context(
                None, config, cudagraph_runtime_mode=mode, batch_descriptor=desc
            ):
                manager.run_pw_graph(model, {"x": x})

        manager.capture(lambda _: forward, stream=cuda_capture_stream)
        graph = manager.breakable_cg_runner.entries[desc].capture
        assert graph.pool == current_platform.get_global_graph_pool()
        return forward

    for _ in range(2):
        pool = current_platform.get_global_graph_pool()
        run_target = capture(target)
        run_draft = capture(draft)
        calls = model.calls
        x.zero_()
        run_target(pw)
        assert x.tolist() == [1] * 4
        target.release_graphs()
        assert current_platform.get_global_graph_pool() == pool
        assert not target.breakable_cg_runner.entries
        assert desc in draft.breakable_cg_runner.entries
        run_draft(pw)
        assert model.calls == calls
        assert x.tolist() == [2] * 4

        draft.release_graphs()
        runner.release_graphs()
        assert current_platform.get_global_graph_pool() != pool


def _mock_vllm_config():
    config = MagicMock()
    config.parallel_config.data_parallel_size = 1
    config.parallel_config.use_sequence_parallel_moe = False
    config.parallel_config.is_moe_model = False
    return config


def test_wrapper_falls_through_on_runtime_mode_mismatch():
    """A PIECEWISE-scoped wrapper runs other modes eagerly, capturing
    nothing, so an outer CUDAGraphWrapper can own them."""
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import BatchDescriptor, set_forward_context

    calls = []

    def model(x):
        calls.append(x)
        return x + 1

    config = _mock_vllm_config()
    wrapper = BreakableCUDAGraphWrapper(
        model, config, runtime_mode=CUDAGraphMode.PIECEWISE
    )
    desc = BatchDescriptor(num_tokens=4)

    with set_forward_context(
        None,
        config,
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        batch_descriptor=desc,
    ):
        assert wrapper(1) == 2

    assert calls == [1]
    assert not wrapper.entries


def test_wrapper_captures_on_runtime_mode_match():
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import BatchDescriptor, set_forward_context

    calls = []

    def model(x):
        calls.append(x)
        return x + 1

    config = _mock_vllm_config()
    wrapper = BreakableCUDAGraphWrapper(
        model, config, runtime_mode=CUDAGraphMode.PIECEWISE
    )
    desc = BatchDescriptor(num_tokens=4)

    sentinel = object()
    with (
        patch.object(
            BreakableCUDAGraphWrapper, "_capture", return_value=sentinel
        ) as mock_capture,
        set_forward_context(
            None,
            config,
            cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
            batch_descriptor=desc,
        ),
    ):
        assert wrapper(1) is sentinel

    mock_capture.assert_called_once()
    assert calls == []
    assert desc in wrapper.entries


def test_wrapper_default_matches_any_non_none_mode():
    """runtime_mode=None matches any non-NONE mode (MRV2 relies on this)."""
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import BatchDescriptor, set_forward_context

    def model(x):
        return x + 1

    config = _mock_vllm_config()
    wrapper = BreakableCUDAGraphWrapper(model, config)
    desc = BatchDescriptor(num_tokens=4)

    sentinel = object()
    with (
        patch.object(
            BreakableCUDAGraphWrapper, "_capture", return_value=sentinel
        ) as mock_capture,
        set_forward_context(
            None,
            config,
            cudagraph_runtime_mode=CUDAGraphMode.FULL,
            batch_descriptor=desc,
        ),
    ):
        assert wrapper(1) is sentinel

    mock_capture.assert_called_once()
    assert desc in wrapper.entries


def test_unwrap_recurses_through_nested_wrappers():
    """unwrap() reaches the raw model through nested wrappers."""
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
    from vllm.compilation.cuda_graph import CUDAGraphWrapper
    from vllm.config import CUDAGraphMode

    def model(x):
        return x + 1

    config = _mock_vllm_config()
    inner = BreakableCUDAGraphWrapper(
        model, config, runtime_mode=CUDAGraphMode.PIECEWISE
    )
    outer = CUDAGraphWrapper(inner, config, runtime_mode=CUDAGraphMode.FULL)

    assert inner.unwrap() is model
    assert outer.unwrap() is model


# ---------------------------------------------------------------------------
# CUDA graph persistence hooks (--cuda-graph-persistence)
# ---------------------------------------------------------------------------


def test_eager_steps_are_recorded_as_values(monkeypatch):
    """A persistence backend reads what each eager step calls, with what."""
    from vllm.compilation.breakable_cudagraph import (
        BreakableCUDAGraphCapture,
        EagerStep,
        eager_break_during_capture,
    )

    def op(x, *, y):
        return x + y

    decorated = eager_break_during_capture(op)
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")

    class _Capture:
        _capturing = True

        def __init__(self):
            self.eager = []

        def add_eager(self, fn):
            self.eager.append(fn)
            return fn()

    capture = _Capture()
    monkeypatch.setattr(BreakableCUDAGraphCapture._tls, "active", capture)
    assert decorated(1, y=2) == 3
    (step,) = capture.eager
    assert isinstance(step, EagerStep)
    assert (step.fn, step.args, step.kwargs) == (op, (1,), {"y": 2})


def test_segment_graph_factory_and_from_segments(cuda_capture_stream):
    from vllm.compilation.breakable_cudagraph import (
        BreakableCUDAGraphCapture,
        EagerStep,
    )

    def double(t):
        t.mul_(2)

    built = []

    def factory():
        built.append(torch.cuda.CUDAGraph())
        return built[-1]

    x = torch.ones(4, device="cuda")
    with BreakableCUDAGraphCapture(graph_factory=factory) as capture:
        x.add_(1)
        capture.add_eager(EagerStep(double, (x,), {}))
        x.add_(1)
    assert len(built) == 2 and capture.num_graphs == 2

    restored = BreakableCUDAGraphCapture.from_segments(capture.segments)
    assert (restored.num_graphs, restored.num_eager_breaks) == (2, 1)
    x.fill_(1)
    restored.replay()
    torch.accelerator.synchronize()
    assert x.tolist() == [5.0] * 4  # (1 + 1) * 2 + 1


def test_wrapper_hands_its_capture_to_the_persistence_backend():
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import BatchDescriptor, set_forward_context
    from vllm.v1.worker.gpu import cudagraph_persistence

    def model(x):
        return x + 1

    calls = []

    class _Backend(cudagraph_persistence.CudaGraphPersistence):
        def capture_one_breakable(self, key, capture_fn, **kwargs):
            calls.append((key, kwargs))
            return "restored capture", "output"

    config = _mock_vllm_config()
    wrapper = BreakableCUDAGraphWrapper(
        model, config, runtime_mode=CUDAGraphMode.PIECEWISE
    )
    desc = BatchDescriptor(num_tokens=4)
    with (
        patch.object(
            cudagraph_persistence, "get_cuda_graph_persistence", return_value=_Backend()
        ),
        patch.object(BreakableCUDAGraphWrapper, "_run_capture") as native,
        patch(
            "vllm.compilation.breakable_cudagraph.weak_ref_tensors",
            side_effect=lambda o: o,
        ),
        set_forward_context(
            None,
            config,
            cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
            batch_descriptor=desc,
        ),
    ):
        assert wrapper(1) == "output"

    native.assert_not_called()
    assert wrapper.entries[desc].capture == "restored capture"
    (key, kwargs) = calls[0]
    assert key == desc and kwargs["model"] is model and kwargs["input_addresses"] == []


def test_nccl_collectives_are_eager_steps_when_asked(monkeypatch):
    """With eager collectives, a captured pynccl collective becomes an eager
    step naming its group (a restored graph cannot replay an NCCL kernel)."""
    from torch.distributed import ReduceOp

    from vllm.compilation.breakable_cudagraph import EagerStep
    from vllm.distributed.device_communicators import pynccl

    class _Capture:
        _capturing = True

        def __init__(self):
            self.eager = []

        def add_eager(self, fn):
            self.eager.append(fn)

    capture = _Capture()
    monkeypatch.setattr(
        pynccl.eager_collectives_capture, "active", capture, raising=False
    )
    monkeypatch.setattr(pynccl, "_group_name", lambda comm: "tp:0")
    monkeypatch.setattr("vllm.utils.torch_utils.weak_ref_tensor", lambda t: t)
    comm = object.__new__(pynccl.PyNcclCommunicator)
    comm.disabled, comm.device = False, torch.device("cpu")

    x = torch.ones(4)
    out = comm.all_reduce(x)
    (step,) = capture.eager
    assert isinstance(step, EagerStep) and step.fn is pynccl.pynccl_all_reduce_into
    assert step.args[0] is x and step.args[1] is out and step.args[2] == "tp:0"
    with pytest.raises(RuntimeError, match="non-default op or stream"):
        comm.all_reduce(x, op=ReduceOp.MAX)

    for name, sizes in (
        ("all_gather", ()),
        ("all_gatherv", ([1, 3],)),
        ("reduce_scatter", ()),
        ("reduce_scatterv", ([1, 3],)),
    ):
        capture.eager.clear()
        out = torch.empty(4)
        getattr(comm, name)(out, x, *sizes)
        (step,) = capture.eager
        assert step.fn is pynccl.pynccl_gather_scatter_into
        assert step.args[0] == name and step.args[1] is out and step.args[2] is x
        assert step.args[3:] == ("tp:0", *sizes)
    with pytest.raises(RuntimeError, match="non-default op or stream"):
        comm.reduce_scatter(torch.empty(4), x, op=ReduceOp.MAX)
