# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for keep_graph and selective CUDA graph recapture."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
from transformers import OPTConfig

import vllm.compilation.cuda_graph as cuda_graph_mod
from vllm.config import (
    CacheConfig,
    CUDAGraphMode,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port
from vllm.v1.worker.gpu import cudagraph_utils as cudagraph_utils_mod
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
    ModelCudaGraphManager,
)

pytestmark = pytest.mark.cpu_test


class _FakeCudaGraphDriver:
    """Stand-in for the external CUDA graph driver API on CPU hosts."""

    created: list[_FakeCudaGraphDriver] = []
    reject_keep_graph: bool = False

    def __init__(self, keep_graph: bool = False) -> None:
        if keep_graph and self.reject_keep_graph:
            raise RuntimeError("keep_graph unsupported on this runtime")
        self.keep_graph = keep_graph
        self.instantiated = False
        self.replay_count = 0
        self.created.append(self)

    def instantiate(self) -> None:
        self.instantiated = True

    def replay(self) -> None:
        self.replay_count += 1


def _build_vllm_config(tmp_path: Path) -> VllmConfig:
    model_dir = tmp_path / "opt_model"
    model_dir.mkdir(exist_ok=True)
    if not (model_dir / "config.json").exists():
        OPTConfig(
            architectures=["OPTForCausalLM"],
            vocab_size=128,
            hidden_size=128,
            ffn_dim=256,
            num_hidden_layers=1,
            num_attention_heads=2,
            max_position_embeddings=256,
        ).save_pretrained(model_dir)
    model_config = ModelConfig(
        model=str(model_dir),
        dtype="bfloat16",
        seed=42,
        skip_tokenizer_init=True,
        max_model_len=128,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=8,
        max_num_batched_tokens=128,
        enable_chunked_prefill=True,
        policy="fcfs",
        async_scheduling=False,
        max_model_len=model_config.max_model_len,
        is_encoder_decoder=False,
    )
    return VllmConfig(
        model_config=model_config,
        scheduler_config=scheduler_config,
        cache_config=CacheConfig(block_size=16),
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
    )


@pytest.fixture(autouse=True)
def _clean_fake_driver():
    _FakeCudaGraphDriver.created.clear()
    _FakeCudaGraphDriver.reject_keep_graph = False
    yield
    _FakeCudaGraphDriver.created.clear()
    _FakeCudaGraphDriver.reject_keep_graph = False


def test_cudagraph_wrapper_keep_graph_instantiate_and_selective_reset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    @contextmanager
    def fake_graph_ctx(graph, pool=None, stream=None):
        yield

    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeCudaGraphDriver)
    monkeypatch.setattr(torch.cuda, "graph", fake_graph_ctx)
    monkeypatch.setattr(
        current_platform, "get_global_graph_pool", lambda: (0, 1), raising=False
    )
    monkeypatch.setattr(cuda_graph_mod, "current_stream", lambda: None)

    vllm_config = _build_vllm_config(tmp_path)
    wrapper = cuda_graph_mod.CUDAGraphWrapper(
        runnable=lambda x: 42,
        vllm_config=vllm_config,
        runtime_mode=CUDAGraphMode.FULL,
        cudagraph_options=cuda_graph_mod.CUDAGraphOptions(keep_graph=True),
    )

    desc_a = BatchDescriptor(num_tokens=4)
    desc_b = BatchDescriptor(num_tokens=8)
    x = torch.tensor([1.0])

    with set_forward_context(
        None,
        vllm_config,
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        batch_descriptor=desc_a,
    ):
        assert wrapper(x) == 42
    with set_forward_context(
        None,
        vllm_config,
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        batch_descriptor=desc_b,
    ):
        wrapper(x)

    assert len(_FakeCudaGraphDriver.created) == 2
    assert all(g.instantiated for g in _FakeCudaGraphDriver.created)
    assert set(wrapper.captured_descriptors()) == {desc_a, desc_b}

    # Replay desc_b increments replay_count cleanly.
    with set_forward_context(
        None,
        vllm_config,
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        batch_descriptor=desc_b,
    ):
        wrapper(x)
        wrapper(x)
    assert _FakeCudaGraphDriver.created[1].replay_count == 2

    # Default keep_graph=False does not call instantiate().
    default_wrapper = cuda_graph_mod.CUDAGraphWrapper(
        runnable=lambda x: 7,
        vllm_config=vllm_config,
        runtime_mode=CUDAGraphMode.FULL,
    )
    with set_forward_context(
        None,
        vllm_config,
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        batch_descriptor=desc_a,
    ):
        assert default_wrapper(x) == 7
    assert _FakeCudaGraphDriver.created[-1].keep_graph is False
    assert _FakeCudaGraphDriver.created[-1].instantiated is False

    # Fallback when keep_graph=True is rejected by runtime.
    _FakeCudaGraphDriver.reject_keep_graph = True
    fallback_graph, used_keep = cuda_graph_mod.create_cudagraph(True)
    assert used_keep is False
    assert fallback_graph.keep_graph is False


def test_mrv2_cudagraph_manager_selective_reset_recapture_and_dp_sync(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    @contextmanager
    def fake_graph_capture(_device, _stream=None):
        class _Ctx:
            stream = None

        yield _Ctx()

    @contextmanager
    def fake_graph_ctx(graph, pool=None, stream=None):
        yield

    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeCudaGraphDriver)
    monkeypatch.setattr(torch.cuda, "graph", fake_graph_ctx)
    monkeypatch.setattr(cudagraph_utils_mod, "graph_capture", fake_graph_capture)
    monkeypatch.setattr(
        current_platform, "get_global_graph_pool", lambda: (0, 1), raising=False
    )

    vllm_config = _build_vllm_config(tmp_path)
    vllm_config.compilation_config.max_cudagraph_capture_size = 4

    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{get_open_port()}",
            local_rank=0,
            backend="gloo",
        )
        ensure_model_parallel_initialized(1, 1)
    try:
        default_manager = CudaGraphManager(
            vllm_config,
            torch.device("cpu"),
            CUDAGraphMode.FULL_DECODE_ONLY,
            decode_query_lens={1: 4},
            decode_request_sizes=[1, 2],
        )
        assert default_manager.keep_graph is False

        manager = CudaGraphManager(
            vllm_config,
            torch.device("cpu"),
            CUDAGraphMode.FULL_DECODE_ONLY,
            decode_query_lens={1: 4},
            decode_request_sizes=[1, 2],
            keep_graph=True,
        )
        assert manager.keep_graph is True

        capture_calls: list[BatchExecutionDescriptor] = []

        def create_forward_fn(desc: BatchExecutionDescriptor, warmup: bool):
            if not warmup:
                capture_calls.append(desc)
            return lambda _mode: None

        manager.capture(create_forward_fn)
        assert len(_FakeCudaGraphDriver.created) == 2
        assert all(g.instantiated for g in _FakeCudaGraphDriver.created)

        desc_1 = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL, num_tokens=1, num_reqs=1, uniform_token_count=1
        )
        desc_2 = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL, num_tokens=2, num_reqs=2, uniform_token_count=1
        )
        assert manager.dispatch(1, 1, 1, 0) == desc_1

        # Replay desc_1 increments replay_count.
        manager.run_fullgraph(desc_1)
        assert manager.graphs[desc_1].replay_count == 1

        # Selective reset drops desc_1; dispatch promotes desc_2 while desc_1 is absent.
        assert manager.reset_graph(desc_1) is True
        assert manager.captured_descriptors() == (desc_2,)
        assert manager.dispatch(1, 1, 1, 0) == desc_2

        # Recapturing only desc_1 succeeds without releasing desc_2.
        capture_calls.clear()
        manager.capture(create_forward_fn, descriptors=[desc_1])
        assert capture_calls == [desc_1]
        assert manager.dispatch(1, 1, 1, 0) == desc_1

        # Drop both -> dispatch falls back to NONE cleanly.
        assert manager.reset_graph(desc_1) is True
        assert manager.reset_graph(desc_2) is True
        eager_desc = manager.dispatch(1, 1, 1, 0)
        assert eager_desc.cg_mode == CUDAGraphMode.NONE
    finally:
        cleanup_dist_env_and_memory()


def test_model_cudagraph_manager_forwards_keep_graph_and_descriptors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        current_platform, "get_global_graph_pool", lambda: (0, 1), raising=False
    )
    vllm_config = _build_vllm_config(tmp_path)
    vllm_config.compilation_config.max_cudagraph_capture_size = 4

    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{get_open_port()}",
            local_rank=0,
            backend="gloo",
        )
        ensure_model_parallel_initialized(1, 1)
    try:
        model_mgr = ModelCudaGraphManager(
            vllm_config,
            torch.device("cpu"),
            CUDAGraphMode.FULL_DECODE_ONLY,
            decode_query_lens={1: 4},
            keep_graph=True,
        )
        assert model_mgr.keep_graph is True

        recorded: dict[str, object] = {}

        def fake_super_capture(
            self, create_forward_fn, progress_bar_desc="Capturing CUDA graphs", **kwargs
        ):
            recorded["descriptors"] = kwargs.get("descriptors")

        monkeypatch.setattr(CudaGraphManager, "capture", fake_super_capture)
        target = [
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.FULL,
                num_tokens=1,
                num_reqs=1,
                uniform_token_count=1,
            )
        ]
        model_mgr.capture(
            model=torch.nn.Identity(),
            model_state=None,  # type: ignore[arg-type]
            input_buffers=None,  # type: ignore[arg-type]
            intermediate_tensors=None,
            block_tables=None,  # type: ignore[arg-type]
            attn_groups=[],
            kv_cache_config=None,  # type: ignore[arg-type]
            descriptors=target,
        )
        assert recorded["descriptors"] == target
    finally:
        cleanup_dist_env_and_memory()
