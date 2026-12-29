# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for https://github.com/vllm-project/vllm/issues/74787.

Importing the CUDA platform used to disable PyTorch's cuDNN SDPA backend for
the whole process. The workaround now only applies while a worker call runs,
through ``Platform.worker_call_context()``.
"""

import subprocess
import sys
from typing import Any

import pytest
import torch

from vllm.platforms.cpu import CpuPlatform
from vllm.platforms.cuda import CudaPlatform
from vllm.platforms.interface import Platform, UnspecifiedPlatform
from vllm.v1.executor.multiproc_executor import WorkerProc
from vllm.v1.executor.uniproc_executor import UniProcExecutor


def _cudnn_sdp_enabled() -> bool:
    return torch.backends.cuda.cudnn_sdp_enabled()


@pytest.fixture
def restore_cudnn_sdp():
    previous = _cudnn_sdp_enabled()
    try:
        yield
    finally:
        torch.backends.cuda.enable_cudnn_sdp(previous)


def _import_in_fresh_process(statements: str) -> str:
    # Fresh interpreter: the modules may already be imported in this process.
    code = "import torch\ntorch.backends.cuda.enable_cudnn_sdp(True)\n" + statements
    code += "print(torch.backends.cuda.cudnn_sdp_enabled())\n"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return result.stdout.strip().splitlines()[-1]


def test_cuda_platform_import_keeps_cudnn_sdp_enabled():
    assert _import_in_fresh_process("import vllm.platforms.cuda\n") == "True", (
        "Importing vllm.platforms.cuda disabled cuDNN SDPA for the process"
    )


def test_llm_import_keeps_cudnn_sdp_enabled():
    statements = "import vllm.platforms.cuda\nfrom vllm import LLM  # noqa: F401\n"
    assert _import_in_fresh_process(statements) == "True", (
        "Importing vllm.LLM disabled cuDNN SDPA for the process"
    )


@pytest.mark.usefixtures("restore_cudnn_sdp")
@pytest.mark.parametrize("enabled", [True, False])
def test_cuda_worker_call_context_scopes_and_restores(enabled: bool):
    torch.backends.cuda.enable_cudnn_sdp(enabled)
    with CudaPlatform.worker_call_context():
        assert not _cudnn_sdp_enabled()
    assert _cudnn_sdp_enabled() is enabled


@pytest.mark.usefixtures("restore_cudnn_sdp")
@pytest.mark.parametrize("enabled", [True, False])
def test_cuda_worker_call_context_restores_after_exception(enabled: bool):
    torch.backends.cuda.enable_cudnn_sdp(enabled)
    with (
        pytest.raises(RuntimeError, match="worker failed"),
        CudaPlatform.worker_call_context(),
    ):
        assert not _cudnn_sdp_enabled()
        raise RuntimeError("worker failed")
    assert _cudnn_sdp_enabled() is enabled


@pytest.mark.usefixtures("restore_cudnn_sdp")
def test_cuda_worker_call_context_nested():
    torch.backends.cuda.enable_cudnn_sdp(True)
    with CudaPlatform.worker_call_context():
        assert not _cudnn_sdp_enabled()
        with CudaPlatform.worker_call_context():
            assert not _cudnn_sdp_enabled()
        # Leaving the inner call must not re-enable cuDNN SDPA for the outer one.
        assert not _cudnn_sdp_enabled()
    assert _cudnn_sdp_enabled()


@pytest.mark.usefixtures("restore_cudnn_sdp")
@pytest.mark.parametrize("platform_cls", [Platform, UnspecifiedPlatform, CpuPlatform])
def test_non_cuda_worker_call_context_is_noop(platform_cls: type[Platform]):
    torch.backends.cuda.enable_cudnn_sdp(True)
    with platform_cls.worker_call_context():
        assert _cudnn_sdp_enabled()
    assert _cudnn_sdp_enabled()


class _RecordingWorker:
    """Stands in for a WorkerWrapperBase and records the cuDNN SDPA flag."""

    def __init__(self) -> None:
        self.seen: list[bool] = []
        self.fail = False

    def _record(self) -> bool:
        self.seen.append(_cudnn_sdp_enabled())
        if self.fail:
            raise RuntimeError("worker failed")
        return _cudnn_sdp_enabled()

    def __getattr__(self, name: str) -> Any:
        return self._record

    def init_worker(self, all_kwargs: list[dict[str, Any]]) -> None:
        self._record()

    def init_device(self) -> None:
        self._record()

    def load_model(self) -> None:
        self._record()


def _use_cuda_platform(monkeypatch: pytest.MonkeyPatch, module: Any) -> None:
    monkeypatch.setattr(module, "current_platform", CudaPlatform)


@pytest.mark.usefixtures("restore_cudnn_sdp")
def test_uniproc_executor_init_runs_in_worker_call_context(
    monkeypatch: pytest.MonkeyPatch,
):
    import vllm.v1.executor.uniproc_executor as uniproc

    _use_cuda_platform(monkeypatch, uniproc)
    monkeypatch.setattr(uniproc, "set_worker_net_device", lambda *a, **k: None)
    monkeypatch.setattr(
        CudaPlatform,
        "update_block_size_for_backend",
        classmethod(lambda cls, cfg: None),
    )
    worker = _RecordingWorker()
    monkeypatch.setattr(uniproc, "WorkerWrapperBase", lambda rpc_rank: worker)

    executor = UniProcExecutor.__new__(UniProcExecutor)
    executor.vllm_config = type(
        "Cfg", (), {"device_config": type("Dev", (), {"device": "cuda:0"})()}
    )()
    torch.backends.cuda.enable_cudnn_sdp(True)
    executor._init_executor()

    assert worker.seen == [False, False, False]
    assert _cudnn_sdp_enabled()
    assert executor.driver_worker is worker


@pytest.mark.usefixtures("restore_cudnn_sdp")
@pytest.mark.parametrize("non_block", [False, True])
def test_uniproc_collective_rpc_runs_in_worker_call_context(
    monkeypatch: pytest.MonkeyPatch, non_block: bool
):
    import vllm.v1.executor.uniproc_executor as uniproc

    _use_cuda_platform(monkeypatch, uniproc)
    worker = _RecordingWorker()
    executor = UniProcExecutor.__new__(UniProcExecutor)
    executor.driver_worker = worker  # type: ignore[assignment]

    torch.backends.cuda.enable_cudnn_sdp(True)
    result = executor.collective_rpc(
        lambda w: w._record(), non_block=non_block, single_value=True
    )
    if non_block:
        result = result.result()
    assert result is False
    assert worker.seen == [False]
    assert _cudnn_sdp_enabled()

    worker.fail = True
    with pytest.raises(RuntimeError, match="worker failed"):
        executor.collective_rpc("probe")
    assert worker.seen == [False, False]
    assert _cudnn_sdp_enabled()


@pytest.mark.usefixtures("restore_cudnn_sdp")
def test_worker_proc_rpc_runs_in_worker_call_context(monkeypatch: pytest.MonkeyPatch):
    import vllm.v1.executor.multiproc_executor as multiproc

    _use_cuda_platform(monkeypatch, multiproc)
    worker = _RecordingWorker()
    proc = WorkerProc.__new__(WorkerProc)
    proc.worker = worker  # type: ignore[assignment]
    proc.rank = 0
    outputs: list[Any] = []
    monkeypatch.setattr(
        proc, "handle_output", lambda output, call_id=0: outputs.append(output)
    )

    torch.backends.cuda.enable_cudnn_sdp(True)
    proc._execute_worker_rpc((1, "probe", (), {}, None))
    assert outputs == [False]
    assert _cudnn_sdp_enabled()

    worker.fail = True
    proc._execute_worker_rpc((2, "probe", (), {}, None))
    assert isinstance(outputs[1], RuntimeError)
    assert worker.seen == [False, False]
    assert _cudnn_sdp_enabled()
