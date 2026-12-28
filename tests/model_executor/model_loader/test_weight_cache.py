# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end tests for the IPC weight cache loader.

A cold start (no weight cache daemon, so the loader falls back to disk) and
warm restarts (weights mapped from the daemon via CUDA IPC) must both serve
identical outputs.
"""

import gc
import json
import multiprocessing
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import psutil
import pytest
import regex as re
import torch

from tests.utils import (
    RemoteOpenAIServer,
    create_new_process_for_each_test,
    wait_for_gpu_memory_to_clear,
)
from vllm import SamplingParams
from vllm.assets.image import ImageAsset
from vllm.platforms import current_platform
from vllm.preload.artifact_store import artifact_key
from vllm.preload.warmup_cache.flashinfer_autotune import FlashInferWarmupCache
from vllm.utils.flashinfer import has_flashinfer
from vllm.utils.import_utils import has_mooncake
from vllm.utils.network_utils import get_open_port

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Weight cache IPC sharing requires CUDA or ROCm",
)


def _state_for_model(model, backend_name):
    from vllm.preload.ipc_backends import IPC_BACKENDS
    from vllm.preload.protocol import WeightCacheState
    from vllm.preload.utils import collect_tensors, export_model_attrs
    from vllm.preload.weight_seed.utils import build_manifest

    backend = IPC_BACKENDS[backend_name]()
    tensors, kinds, aliases = collect_tensors(model)
    manifest, source_storages = build_manifest(tensors, kinds)
    records = backend.materialize(source_storages)
    state = WeightCacheState(manifest, records, aliases, export_model_attrs(model))
    return state, backend


def _export_vmm_test_model(connection):
    from vllm.preload.ipc_backends import serial_utils

    with connection:
        model = torch.nn.Module()
        storage = torch.arange(48, dtype=torch.float32, device="cuda:0").reshape(6, 8)
        other = torch.arange(1024, dtype=torch.float32, device="cuda:0").reshape(32, 32)
        model.register_parameter("weight", torch.nn.Parameter(storage))
        model.register_parameter("tied", model.weight)
        model.register_buffer("transposed", storage.T)
        model.register_buffer("offset", storage[1:5, ::2])
        model.register_buffer("bytes_view", storage.view(torch.uint8))
        model.register_buffer("host_table", torch.arange(3))
        model.register_buffer("empty", torch.empty(0, device="cuda:0"))
        model.register_buffer("other", other)
        model.register_buffer("other_view", other[2:5, ::3])
        state, backend = _state_for_model(model, "vmm_ipc")
        entries = [backend.export_storage(record) for record in state.storages]
        serial_utils.send_msg(
            connection,
            {
                "storages": entries,
                "manifest": state.manifest,
                "aliases": state.aliases,
            },
        )


@create_new_process_for_each_test()
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="VMM backend requires CUDA or ROCm"
)
def test_vmm_weights_survive_producer_exit_and_preserve_views():
    """Packed FD imports share one owner while logical tensor views stay independent."""
    from vllm.preload.ipc_backends import serial_utils
    from vllm.preload.ipc_backends.base import rebuild_entries, record_bytes
    from vllm.preload.protocol import WeightCacheState
    from vllm.preload.utils import exported_weight_bytes
    from vllm.preload.weight_seed.utils import rebuild_tensors

    client, server = socket.socketpair()
    ctx = multiprocessing.get_context("spawn")
    process = ctx.Process(target=_export_vmm_test_model, args=(server,))
    process.start()
    server.close()
    try:
        with client:
            client.settimeout(180)
            payload = serial_utils.recv_msg(client)
        process.join(timeout=60)
        assert process.exitcode == 0
        entries = payload["storages"]
        records = rebuild_entries(entries, 0)
        state = WeightCacheState(payload["manifest"], records, payload["aliases"], {})
        weight_index = state.manifest["tensors"]["weight"]["storage"]
        other_index = state.manifest["tensors"]["other"]["storage"]
        weight_record = records[weight_index]
        other_record = records[other_index]
        assert weight_record.owner is other_record.owner
        assert entries[weight_index].fd is entries[other_index].fd
        assert other_record.byte_offset == 512
        assert exported_weight_bytes(records) == weight_record.storage.nbytes()
        buffers = [
            record_bytes(record, storage["nbytes"])
            for record, storage in zip(records, state.manifest["storages"], strict=True)
        ]
        views = rebuild_tensors(state.manifest, buffers)
        assert state.aliases == {"tied": "weight"}
        assert (
            len(
                {
                    views[name].untyped_storage().data_ptr()
                    for name in ("weight", "transposed", "offset", "bytes_view")
                }
            )
            == 1
        )
        assert views["offset"].storage_offset() == 8
        assert views["offset"].stride() == (8, 2)
        assert views["empty"].shape == (0,)
        del payload, state, records, entries, buffers
        del weight_record, other_record
        gc.collect()
        expected = torch.arange(48, dtype=torch.float32).reshape(6, 8)
        expected_other = torch.arange(1024, dtype=torch.float32).reshape(32, 32)
        assert torch.equal(views["weight"].cpu(), expected)
        assert torch.equal(views["transposed"].cpu(), expected.T)
        assert torch.equal(views["offset"].cpu(), expected[1:5, ::2])
        assert torch.equal(views["bytes_view"].cpu(), expected.view(torch.uint8))
        assert torch.equal(views["host_table"], torch.arange(3))
        assert torch.equal(views["other"].cpu(), expected_other)
        assert torch.equal(views["other_view"].cpu(), expected_other[2:5, ::3])
        views["offset"].fill_(17)
        assert torch.equal(views["weight"][1:5, ::2], views["offset"])
    finally:
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
        process.join(timeout=10)
        process.close()


@create_new_process_for_each_test()
@pytest.mark.distributed(num_gpus=2)
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="VMM backend requires CUDA or ROCm"
)
def test_vmm_peer_copy_preserves_views_and_current_device():
    """VMM sources can seed a different GPU without redirecting its stream sync."""
    from vllm.preload.ipc_backends import serial_utils
    from vllm.preload.weight_seed.core import get_mover
    from vllm.preload.weight_seed.peer_ipc import PeerIpcMover

    model = torch.nn.Module()
    model.register_buffer("weight", torch.arange(48, device="cuda:0").reshape(6, 8))
    model.register_buffer("view", model.weight[1:5, ::2])
    state, backend = _state_for_model(model, "vmm_ipc")
    source = PeerIpcMover(0, backend)
    client, server = socket.socketpair()
    with client, server:
        seed = source.prepare_seed(state.storages)
        serial_utils.send_msg(server, seed)
        seed = serial_utils.recv_msg(client)
    with torch.accelerator.device_index(1):
        copied = get_mover("peer_ipc").fill(
            state.manifest, seed, torch.device("cuda", 1)
        )
        assert torch.accelerator.current_device_index() == 1
        assert torch.equal(copied["weight"].cpu(), model.weight.cpu())
        assert torch.equal(copied["view"].cpu(), model.view.cpu())
        assert copied["weight"].untyped_storage().data_ptr() == (
            copied["view"].untyped_storage().data_ptr()
        )
        del seed
        gc.collect()
        assert torch.accelerator.current_device_index() == 1


class WeightCacheDaemon:
    """Context manager running the real weight cache daemon as a subprocess."""

    def __init__(
        self,
        model: str,
        tp_size: int,
        extra_args: list[str] | None = None,
        env_extra: dict[str, str] | None = None,
        log_file: str | None = None,
    ):
        # Short base path: Unix socket paths are limited to ~107 characters.
        self.socket_dir = tempfile.mkdtemp(prefix="vllm_ipc_")
        self.health_port = get_open_port()
        self._cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.cli.main",
            "preload",
            "--model",
            model,
            "--tensor-parallel-size",
            str(tp_size),
            "--weight-cache-socket-dir",
            self.socket_dir,
            "--enforce-eager",
            "--weight-cache-health-host",
            "127.0.0.1",
            "--weight-cache-health-port",
            str(self.health_port),
            *(extra_args or []),
        ]
        self._env_extra = env_extra
        self._log_file = log_file
        self._log_chunks: list[str] = []
        self._proc: subprocess.Popen | None = None

    def __enter__(self) -> "WeightCacheDaemon":
        env = {**os.environ, **self._env_extra} if self._env_extra is not None else None
        self._proc = subprocess.Popen(
            self._cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        threading.Thread(target=self._drain_output, daemon=True).start()
        return self

    def __exit__(self, *exc_info) -> None:
        self._stop()

    @property
    def logs(self) -> str:
        return "".join(self._log_chunks)

    def _drain_output(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        if self._log_file is None:
            for line in self._proc.stdout:
                self._log_chunks.append(line)
            return
        with open(self._log_file, "w") as out:
            for line in self._proc.stdout:
                self._log_chunks.append(line)
                out.write(line)
                out.flush()

    def check_health(self) -> None:
        url = f"http://127.0.0.1:{self.health_port}/health"
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                assert response.status == 200
        except urllib.error.HTTPError as error:
            raise AssertionError(
                f"Weight cache daemon is not ready: HTTP {error.code}"
            ) from error

    def wait_until_ready(self, timeout_s: float = 900) -> None:
        """Poll until READY (which covers the autotune tuners) or the preload
        process dies."""
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                self.check_health()
                return
            except (AssertionError, urllib.error.URLError):
                if time.monotonic() > deadline:
                    raise
                if self._proc is not None and self._proc.poll() is not None:
                    raise AssertionError(
                        f"vllm preload exited before ready: {self.logs}"
                    ) from None
                time.sleep(2)

    def wait_for_log(self, message: str, timeout_s: float = 60) -> None:
        deadline = time.monotonic() + timeout_s
        while message not in self.logs:
            if self._proc is not None and self._proc.poll() is not None:
                raise AssertionError(
                    f"vllm preload exited before logging {message!r}: {self.logs}"
                )
            if time.monotonic() > deadline:
                raise AssertionError(
                    f"Timed out waiting for {message!r} in daemon logs: {self.logs}"
                )
            time.sleep(0.1)

    def wait_for_exit(self, timeout_s: float = 300) -> int:
        assert self._proc is not None
        try:
            return self._proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            raise AssertionError(
                f"vllm preload did not exit within {timeout_s}s: {self.logs}"
            ) from None

    def _stop(self) -> None:
        assert self._proc is not None
        self._proc.terminate()
        try:
            self._proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        shutil.rmtree(self.socket_dir, ignore_errors=True)


@pytest.mark.parametrize(
    "backend",
    [
        "torch_ipc",
        pytest.param(
            "vmm_ipc",
            marks=pytest.mark.skipif(
                not current_platform.is_cuda_alike(),
                reason="VMM backend requires CUDA or ROCm",
            ),
        ),
    ],
)
def test_weight_cache_backend_llm_restart(vllm_runner, tmp_path, monkeypatch, backend):
    """Both backends load a real checkpoint without fallback and preserve logprobs."""
    from transformers import LlamaConfig, LlamaForCausalLM

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=64,
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=128,
                tie_word_embeddings=True,
            )
        )
        model.save_pretrained(tmp_path)
    del model
    sampling = SamplingParams(
        temperature=0, max_tokens=4, ignore_eos=True, detokenize=False, logprobs=4
    )
    kwargs = dict(
        skip_tokenizer_init=True,
        dtype="float16",
        enforce_eager=True,
        max_model_len=128,
        max_num_seqs=1,
        kv_cache_memory_bytes=8 << 20,
        gpu_memory_utilization=0.1,
        attention_config={"backend": "TRITON_ATTN"},
        compilation_config={"mode": 0},
    )
    with vllm_runner(str(tmp_path), **kwargs) as runner:
        baseline = runner.generate([[1, 2, 3]], sampling, return_logprobs=True)
    with WeightCacheDaemon(
        str(tmp_path),
        tp_size=1,
        extra_args=[
            "--weight-cache-backend",
            backend,
            "--skip-tokenizer-init",
            "--enable-flashinfer-autotune"
            if backend == "vmm_ipc"
            else "--disable-flashinfer-autotune",
            "--dtype",
            "float16",
            "--max-model-len",
            "128",
            "--attention-backend",
            "TRITON_ATTN",
            "--kernel-config",
            '{"enable_jit_warmup": false}',
        ],
    ) as daemon:
        daemon.wait_until_ready()
        extra_config = {"socket_dir": daemon.socket_dir, "fallback": False}
        with vllm_runner(
            str(tmp_path),
            load_format="ipc_cache",
            model_loader_extra_config=extra_config,
            **kwargs,
        ) as runner:
            assert (
                runner.generate([[1, 2, 3]], sampling, return_logprobs=True) == baseline
            )


def _check_ple_table(
    table_path: str, dp_shared_memory: bool, model: torch.nn.Module
) -> tuple[int, int]:
    from vllm.models.qwen4_exp.common.ngram_embedding import (
        Qwen4ExpPLESharedHostEmbedding,
    )
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    table = model.get_submodule(table_path)
    if dp_shared_memory:
        assert isinstance(table, Qwen4ExpPLESharedHostEmbedding)
    weight = table.weight
    assert weight.device.type == "cpu" and weight.is_pinned()
    assert table._uva_weight.is_cuda
    assert (
        table._uva_weight.data_ptr()
        == get_accelerator_view_from_cpu_tensor(weight).data_ptr()
    )
    ptr = weight.data_ptr()
    for entry in Path("/proc/self/maps").read_text().splitlines():
        start, end = (int(x, 16) for x in entry.split()[0].split("-"))
        if start <= ptr and ptr + weight.nbytes <= end:
            if dp_shared_memory:
                inode = int(entry.split()[4])
                assert inode != 0, f"Expected file-backed shared mapping: {entry}"
                return os.getpid(), inode
            assert "/memfd:vllm_weight_cache " in entry, (
                f"The PLE weight does not belong to a weight-cache memfd: {entry}"
            )
            return os.getpid(), 0
    raise AssertionError("Could not locate PLE weight mapping in /proc/self/maps")


@pytest.mark.parametrize(
    "dp_shared_memory",
    [
        pytest.param(
            False,
            id="private_pinned",
            marks=pytest.mark.distributed(num_gpus=1),
        ),
        pytest.param(
            True,
            id="dp_shared",
            marks=[
                pytest.mark.distributed(num_gpus=2),
                pytest.mark.skipif(
                    not current_platform.is_cuda(),
                    reason="Qwen4Exp DP-shared PLE is CUDA-only",
                ),
            ],
        ),
    ],
)
def test_ipc_cache_tiny_qwen4_exp_ple_restart(enable_pickle, dp_shared_memory):
    """Offloaded PLE tables match baseline outputs across preload restarts."""
    import asyncio
    from functools import partial

    from vllm.config import (
        AttentionConfig,
        CompilationConfig,
        EngramConfig,
        KernelConfig,
    )
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    model = "tiny-random/qwen3.8-flash-next"
    table_path = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding"
    dp_size = 2 if dp_shared_memory else 1
    engram_dict: dict[str, Any] = {
        "cpu_offload": True,
        "dp_shared_memory": dp_shared_memory,
        "use_thp": False,
        "disk_offload": False,
    }
    attention_dict: dict[str, Any] = {"indexer_kv_dtype": "bf16"}
    kernel_dict: dict[str, Any] = {
        "moe_backend": "triton",
        "sparse_indexer_topk_backend": "cooperative",
    }
    base_args = AsyncEngineArgs(
        model=model,
        data_parallel_size=dp_size,
        data_parallel_backend="mp",
        dtype="bfloat16",
        kv_cache_dtype="bfloat16",
        enforce_eager=True,
        max_model_len=128,
        max_num_seqs=2,
        max_num_batched_tokens=128,
        enable_chunked_prefill=True,
        enable_flashinfer_autotune=False,
        kv_cache_memory_bytes=64 << 20,
        gpu_memory_utilization=0.2,
        compilation_config=CompilationConfig(mode=0),
        engram_config=EngramConfig(**engram_dict),
        attention_config=AttentionConfig(**attention_dict),
        kernel_config=KernelConfig(**kernel_dict),
    )
    sampling = SamplingParams(
        temperature=0,
        max_tokens=4,
        ignore_eos=True,
        detokenize=False,
        logprobs=1,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    prompts = [[3, 4, 5], [6, 7, 8]] if dp_shared_memory else [[3, 4, 5]]

    async def run_engine(engine_args: AsyncEngineArgs, check_fn):
        engine = AsyncLLM.from_engine_args(engine_args)
        try:
            per_engine = await engine.engine_core.call_utility_all_async(
                "collective_rpc", "apply_model", None, (check_fn,), None
            )
            checked = [res for workers in per_engine for res in workers]

            async def generate_one(idx: int, prompt: list[int]):
                async for out in engine.generate(
                    prompt={"prompt_token_ids": prompt},
                    sampling_params=sampling,
                    request_id=f"req-{idx}",
                ):
                    completion = out.outputs[0]
                    return list(completion.token_ids), completion.logprobs
                raise AssertionError("No output produced")

            outputs = await asyncio.gather(
                *(generate_one(i, p) for i, p in enumerate(prompts))
            )
            return checked, outputs
        finally:
            engine.shutdown()

    check_offloaded = partial(_check_ple_table, table_path, dp_shared_memory)
    if dp_shared_memory:
        baseline_checked, baseline = asyncio.run(run_engine(base_args, check_offloaded))
        assert baseline_checked[0][1] == baseline_checked[1][1]
    else:
        baseline_checked, baseline = asyncio.run(
            run_engine(
                replace(base_args, engram_config=EngramConfig(cpu_offload=False)),
                lambda m: m.get_submodule(table_path).weight.device.type,
            )
        )
        assert baseline_checked == ["cuda"]
        assert len(baseline[0][0]) == 4

    daemon_args = [
        "--disable-flashinfer-autotune",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "bfloat16",
        "--max-model-len",
        "128",
        "--max-num-seqs",
        "2",
        "--max-num-batched-tokens",
        "128",
        "--enable-chunked-prefill",
        "--engram-config",
        json.dumps(engram_dict),
        "--attention-config",
        json.dumps(attention_dict),
        "--kernel-config",
        json.dumps(kernel_dict),
    ]
    if dp_size > 1:
        daemon_args.extend(["--data-parallel-size", str(dp_size)])

    with WeightCacheDaemon(model, tp_size=1, extra_args=daemon_args) as daemon:
        daemon.wait_until_ready()
        ipc_args = replace(
            base_args,
            load_format="ipc_cache",
            model_loader_extra_config={
                "socket_dir": daemon.socket_dir,
                "fallback": False,
            },
        )
        warm_inodes: list[int] = []
        for _ in range(2 if dp_shared_memory else 1):
            checked, warm = asyncio.run(run_engine(ipc_args, check_offloaded))
            assert warm == baseline
            if dp_shared_memory:
                (pid0, ino0), (pid1, ino1) = checked
                assert pid0 != pid1
                assert ino0 == ino1
                warm_inodes.append(ino0)
        if dp_shared_memory:
            assert warm_inodes[0] == warm_inodes[1]


@pytest.mark.distributed(num_gpus=2)
@pytest.mark.parametrize(
    "after_ready,stop_sibling",
    [(False, False), (True, False), (True, True)],
    ids=["startup", "serving", "unresponsive-sibling"],
)
def test_preload_rank_failure_stops_launcher_and_siblings(after_ready, stop_sibling):
    """A failed later rank must not leave preload waiting on an earlier rank."""
    children: list[psutil.Process] = []
    with WeightCacheDaemon(
        "facebook/opt-125m",
        tp_size=2,
        extra_args=["--disable-flashinfer-autotune"],
    ) as daemon:
        try:
            assert daemon._proc is not None
            parent = psutil.Process(daemon._proc.pid)
            deadline = time.monotonic() + 120
            while len(children) != 2:
                assert daemon._proc.poll() is None, "preload exited before spawning"
                children = []
                for child in parent.children():
                    try:
                        if "spawn_main" in " ".join(child.cmdline()):
                            children.append(child)
                    except psutil.NoSuchProcess:
                        # Short-lived children can exit before cmdline is read.
                        continue
                assert time.monotonic() < deadline, "daemon ranks did not spawn"
                time.sleep(0.1)
            if after_ready:
                daemon.wait_until_ready()
            if stop_sibling:
                # A stopped process cannot handle SIGTERM; cleanup must escalate.
                children[0].send_signal(signal.SIGSTOP)
            children[-1].send_signal(signal.SIGKILL)
            assert daemon._proc.wait(timeout=30) == 128 + signal.SIGKILL
            _, alive = psutil.wait_procs(children, timeout=10)
            assert not alive, "preload left sibling ranks running"
        finally:
            # Also clean up on the unfixed launcher, which waits indefinitely.
            for child in children:
                if child.is_running():
                    child.kill()
            psutil.wait_procs(children, timeout=10)


@dataclass(slots=True)
class ModelCase:
    model: str
    prompts: list[str]
    images: list | None = None
    llm_kwargs: dict[str, Any] = field(default_factory=dict)
    daemon_args: list[str] = field(default_factory=list)
    # Additionally assert the daemons tune in place before serving and write
    # the on-disk FlashInfer autotune cache, and the restart engine reuses it
    # (needs SM90+/FlashInfer).
    check_flashinfer_cache: bool = False


def generate(
    vllm_runner,
    case: ModelCase,
    socket_dir: str | None,
    fallback: bool,
):
    extra_config = (
        {} if socket_dir is None else {"socket_dir": socket_dir, "fallback": fallback}
    )
    with vllm_runner(
        case.model,
        load_format="auto" if socket_dir is None else "ipc_cache",
        model_loader_extra_config=extra_config,
        # Greedy outputs are compared across engine restarts; cap the batch
        # size so scheduling cannot change the results.
        max_num_seqs=1,
        **case.llm_kwargs,
    ) as llm:
        sampling_params = SamplingParams(temperature=0, max_tokens=16, ignore_eos=True)
        return llm.generate(case.prompts, sampling_params, images=case.images)


# Both hybrid-recurrent models need chunked prefill for their mamba-style
# cache mode.
QWEN_CASE = ModelCase(
    model="Qwen/Qwen3.5-0.8B",
    prompts=[
        "Hello, my name is",
        "The capital of France is",
    ],
    llm_kwargs=dict(
        gpu_memory_utilization=0.3,
        enforce_eager=True,
        enable_chunked_prefill=True,
    ),
)

# Online FP8 exercises the runtime weight transpose and kernel state that
# must survive mapping the daemon's processed tensors into a fresh engine.
FP8_CASE = ModelCase(
    model="facebook/opt-125m",
    prompts=["Hello, my name is", "The capital of France is"],
    llm_kwargs=dict(
        quantization="fp8_per_tensor",
        kernel_config={"linear_backend": "cutlass"},
        attention_config={"backend": "TRITON_ATTN"},
        dtype="bfloat16",
        gpu_memory_utilization=0.2,
        enforce_eager=True,
        max_model_len=512,
    ),
    daemon_args=[
        "--quantization",
        "fp8_per_tensor",
        "--dtype",
        "bfloat16",
        "--attention-backend",
        "TRITON_ATTN",
        "--kernel-config",
        '{"linear_backend": "cutlass"}',
    ],
)

# Kimi K3 adds the mxfp4-pack MoE path (post-load kernel setup runs in
# pre-processed mode) and a vision tower, exercised with an image request.
K3_CASE = ModelCase(
    model="tiny-random/kimi-k3",
    prompts=[
        "The capital of France is",
        "def quicksort(arr):",
        "<|kimi_image_placeholder|>What is shown in the image?",
    ],
    images=[None, None, ImageAsset("stop_sign").pil_image],
    llm_kwargs=dict(
        gpu_memory_utilization=0.3,
        enforce_eager=True,
        trust_remote_code=True,
        enable_chunked_prefill=True,
        # The image placeholder expands to >1k tokens for the stop_sign asset.
        max_model_len=4096,
    ),
    daemon_args=["--trust-remote-code"],
    # Kimi K3 has tunable FlashInfer ops (a dense model like Qwen2.5 tunes
    # nothing and upstream never writes the cache file for it).
    check_flashinfer_cache=True,
)


_DSV41_HF_OVERRIDES: dict[str, Any] = {
    "num_hidden_layers": 3,
    "compress_ratios": [0, 0, 2],
    "kv_source_layer_ids": [2],
    "index_source_layer_ids": [2],
    "candidate_source_layer_id": 2,
    "candidate_topk_blocks": 64,
    "engram_layer_ids": [1],
    "engram_vocab_size": 256,
    "engram_num_embeddings": [7806],
    "n_routed_experts": 16,
    "dspark_target_layer_ids": [0, 1, 2],
    "vision_n_layers": 1,
}

DSV41_CASE = ModelCase(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    prompts=[
        "Hello, my name is",
        "The capital of France is",
    ],
    llm_kwargs=dict(
        gpu_memory_utilization=0.3,
        enforce_eager=True,
        enable_chunked_prefill=True,
        max_model_len=1024,
        block_size=None,
        hf_overrides=_DSV41_HF_OVERRIDES,
    ),
    daemon_args=[
        "--load-format",
        "dummy",
        "--hf-overrides",
        json.dumps(_DSV41_HF_OVERRIDES),
    ],
)

# Qwen3.5-0.8B ships one MTP layer in the target checkpoint, so method="mtp"
# loads the draft from the same model. The daemon must cache it in its draft
# group for the warm runs (fallback=False) to succeed.
QWEN_MTP_CASE = ModelCase(
    model="Qwen/Qwen3.5-0.8B",
    prompts=[
        "Hello, my name is",
        "The capital of France is",
    ],
    llm_kwargs=dict(
        gpu_memory_utilization=0.3,
        enforce_eager=True,
        enable_chunked_prefill=True,
        speculative_config={"method": "mtp", "num_speculative_tokens": 1},
    ),
    daemon_args=[
        "--speculative-config",
        '{"method": "mtp", "num_speculative_tokens": 1}',
    ],
)

# The engine builds the draft as the only pipeline stage on the last PP rank;
# the warm runs map it only if the draft daemon builds and keys it that way.
QWEN_MTP_PP2_CASE = replace(
    QWEN_MTP_CASE,
    llm_kwargs={**QWEN_MTP_CASE.llm_kwargs, "pipeline_parallel_size": 2},
    daemon_args=[*QWEN_MTP_CASE.daemon_args, "--pipeline-parallel-size", "2"],
)


DSV2_EP_CASE = ModelCase(
    model="deepseek-ai/DeepSeek-V2-Lite-Chat",
    prompts=["The capital of France is"],
    llm_kwargs=dict(
        tensor_parallel_size=2,
        enable_expert_parallel=True,
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=1024,
    ),
    daemon_args=["--enable-expert-parallel", "--dtype", "bfloat16"],
)


@pytest.mark.parametrize(
    "case",
    [QWEN_CASE, K3_CASE, QWEN_MTP_CASE],
    ids=["qwen3.5", "kimi-k3", "qwen3.5-mtp"],
)
def test_ipc_cache_cold_start_and_warm_restart(
    vllm_runner, case: ModelCase, tmp_path, monkeypatch, capfd
):
    """Cold start falls back to disk; warm restarts load weights via CUDA IPC.

    All runs must produce outputs identical to a default-loader baseline. The
    warm runs disable the disk fallback, so they only pass if the weights
    really came from the daemon — for the MTP case, both the target's and the
    draft's daemon groups.

    Cases with `check_flashinfer_cache` additionally cover in-daemon
    autotune (default-on with `--enable-flashinfer-autotune`): each daemon
    tunes before binding its socket and must write the on-disk FlashInfer
    autotune cache, and the restart engine must load tactics from it instead
    of re-profiling. The daemon's cache file is keyed with the
    OPENAI_API_SERVER batch defaults while these engines run under LLM_CLASS,
    so they never hit the daemon's file by design; reuse is proven against
    the file the earlier in-process engines wrote.
    """
    if case is K3_CASE and not current_platform.is_device_capability_family(100):
        pytest.skip("Kimi K3 IPC weight cache requires an SM100 MXFP4 backend")
    if case.check_flashinfer_cache:
        from vllm.utils.flashinfer import has_flashinfer

        if not (has_flashinfer() and current_platform.has_device_capability(90)):
            pytest.skip("FlashInfer autotune requires FlashInfer and SM90+")
        # Isolate the on-disk autotune cache. The engines are in-process
        # (envs read lazily); the daemon subprocesses spawn later and
        # inherit it.
        monkeypatch.setenv("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path))
    run_cold_start_and_warm_restart(vllm_runner, case, tmp_path, capfd)


@pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.has_device_capability(89)),
    reason="Online FP8 CUTLASS weight cache requires SM89+",
)
@pytest.mark.parametrize("quantization", ["fp8_per_tensor", "fp8_per_channel"])
def test_ipc_cache_online_fp8(vllm_runner, quantization, tmp_path, monkeypatch):
    """Online FP8 weights are shared without requantizing on warm restarts."""
    _run_online_quantization(
        vllm_runner, quantization, "cutlass", tmp_path, monkeypatch
    )


@pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.has_device_capability(100)),
    reason="Block FP8/MXFP8 online weight cache requires SM100+",
)
@pytest.mark.parametrize(
    "quantization,linear_backend",
    [("fp8_per_block", "cutlass"), ("mxfp8", "flashinfer_cutlass")],
)
def test_ipc_cache_online_blackwell(
    vllm_runner, quantization, linear_backend, tmp_path, monkeypatch
):
    """Reuse packed block scales with the same backend on each restart."""
    _run_online_quantization(
        vllm_runner, quantization, linear_backend, tmp_path, monkeypatch
    )


def _run_online_quantization(
    vllm_runner, quantization, linear_backend, tmp_path, monkeypatch
):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    kernel_config = {"linear_backend": linear_backend}
    daemon_args = list(FP8_CASE.daemon_args)
    daemon_args[daemon_args.index("--quantization") + 1] = quantization
    daemon_args[daemon_args.index("--kernel-config") + 1] = json.dumps(kernel_config)
    case = ModelCase(
        model=FP8_CASE.model,
        prompts=FP8_CASE.prompts,
        llm_kwargs={
            **FP8_CASE.llm_kwargs,
            "quantization": quantization,
            "kernel_config": kernel_config,
        },
        daemon_args=daemon_args,
    )
    run_cold_start_and_warm_restart(vllm_runner, case, tmp_path)


MODELOPT_FP8_CASE = ModelCase(
    model="CedricHwang/qwen2.5-0.5b-modelopt-fp8-pc-pt",
    prompts=["The capital of France is", "Hello, my name is"],
    llm_kwargs=dict(
        revision="d9c87375a9b950b1c7965a1110ac6ca455929726",
        dtype="bfloat16",
        gpu_memory_utilization=0.2,
        enforce_eager=True,
        max_model_len=512,
        attention_config={"backend": "TRITON_ATTN"},
        kernel_config={"linear_backend": "cutlass"},
    ),
    daemon_args=[
        "--revision",
        "d9c87375a9b950b1c7965a1110ac6ca455929726",
        "--dtype",
        "bfloat16",
        "--attention-backend",
        "TRITON_ATTN",
        "--kernel-config",
        '{"linear_backend": "cutlass"}',
    ],
)


@pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.has_device_capability(89)),
    reason="ModelOpt FP8 CUTLASS weight cache requires SM89+",
)
def test_ipc_cache_modelopt_fp8(vllm_runner, tmp_path, monkeypatch):
    """Serialized ModelOpt FP8 tensors survive repeated IPC attachment."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    run_cold_start_and_warm_restart(vllm_runner, MODELOPT_FP8_CASE, tmp_path)


COMPRESSED_FP8_CASE = ModelCase(
    model="neuralmagic/Meta-Llama-3.1-8B-FP8",
    prompts=["The capital of France is", "Hello, my name is"],
    llm_kwargs=dict(
        dtype="bfloat16",
        gpu_memory_utilization=0.3,
        enforce_eager=True,
        max_model_len=512,
        attention_config={"backend": "TRITON_ATTN"},
        kernel_config={"linear_backend": "cutlass"},
    ),
    daemon_args=[
        "--dtype",
        "bfloat16",
        "--attention-backend",
        "TRITON_ATTN",
        "--kernel-config",
        '{"linear_backend": "cutlass"}',
    ],
)


@pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.has_device_capability(89)),
    reason="Compressed FP8 CUTLASS weight cache requires SM89+",
)
def test_ipc_cache_compressed_fp8(vllm_runner, tmp_path, monkeypatch):
    """Reuse serialized FP8 weights without transposing or scaling them again."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    run_cold_start_and_warm_restart(vllm_runner, COMPRESSED_FP8_CASE, tmp_path)


COMPRESSED_BLOCK_FP8_CASE = ModelCase(
    model="RedHatAI/Qwen3-0.6B-FP8-BLOCK",
    prompts=["The capital of France is", "Hello, my name is"],
    llm_kwargs=dict(
        dtype="bfloat16",
        revision="5def00c475640c0527e3a7067b1a26b94decefb5",
        gpu_memory_utilization=0.2,
        enforce_eager=True,
        max_model_len=512,
        attention_config={"backend": "TRITON_ATTN"},
        kernel_config={"linear_backend": "cutlass"},
    ),
    daemon_args=[
        "--revision",
        "5def00c475640c0527e3a7067b1a26b94decefb5",
        "--dtype",
        "bfloat16",
        "--attention-backend",
        "TRITON_ATTN",
        "--kernel-config",
        '{"linear_backend": "cutlass"}',
    ],
)


@pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.has_device_capability(90)),
    reason="Compressed-tensors block FP8 CUTLASS weight cache requires SM90+",
)
def test_ipc_cache_compressed_block_fp8(vllm_runner, tmp_path, monkeypatch):
    """Reuse serialized FP8 weights without transposing or scaling them again."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    run_cold_start_and_warm_restart(vllm_runner, COMPRESSED_BLOCK_FP8_CASE, tmp_path)


NVFP4_CASE = ModelCase(
    model="nvidia/Qwen3-30B-A3B-NVFP4",
    prompts=["The capital of France is", "Hello, my name is"],
    llm_kwargs=dict(
        dtype="bfloat16",
        gpu_memory_utilization=0.3,
        enforce_eager=True,
        max_model_len=512,
        attention_config={"backend": "TRITON_ATTN"},
        kernel_config={"moe_backend": "cutlass", "linear_backend": "cutlass"},
    ),
    daemon_args=[
        "--dtype",
        "bfloat16",
        "--attention-backend",
        "TRITON_ATTN",
        "--kernel-config",
        '{"moe_backend": "cutlass", "linear_backend": "cutlass"}',
    ],
)


@pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.has_device_capability(100)),
    reason="NVFP4 CUTLASS MoE requires SM100+",
)
def test_ipc_cache_nvfp4_cutlass(vllm_runner, tmp_path, monkeypatch):
    """Repeated IPC attachment must not fuse the shared MoE scales again."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    run_cold_start_and_warm_restart(vllm_runner, NVFP4_CASE, tmp_path)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Requires CUDA or ROCm"
)
def test_ipc_fallback_restores_memory_budget(vllm_runner, enable_pickle):
    """A reachable but incompatible daemon must not reduce the disk-load budget."""
    model = "Qwen/Qwen3-0.6B"
    budgets = []
    outputs = []
    with WeightCacheDaemon(
        model,
        tp_size=1,
        extra_args=["--dtype", "bfloat16", "--disable-flashinfer-autotune"],
    ) as daemon:
        daemon.wait_until_ready()
        for load_format in ("auto", "ipc_cache"):
            extra = (
                {"socket_dir": daemon.socket_dir, "fallback": True}
                if load_format == "ipc_cache"
                else {}
            )
            with vllm_runner(
                model,
                dtype="float16",
                load_format=load_format,
                model_loader_extra_config=extra,
                enforce_eager=True,
                gpu_memory_utilization=0.1,
                max_model_len=1024,
                max_num_batched_tokens=1024,
                max_num_seqs=1,
                kernel_config={"enable_flashinfer_autotune": False},
            ) as llm:
                budgets.append(
                    llm.collective_rpc(lambda worker: worker.requested_memory)[0]
                )
                outputs.append(
                    llm.generate_greedy(["The capital of France is"], max_tokens=8)
                )

    assert budgets[1] == budgets[0], "Disk fallback retained the external weight charge"
    assert outputs[1] == outputs[0]


def test_ipc_cache_rejects_daemon_without_vision_tower(vllm_runner):
    """A daemon started with `--language-model-only` exports no vision tower,
    so an engine serving images must load from disk instead."""
    case = replace(
        QWEN_CASE,
        prompts=[
            (
                "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
                "What is in this image?<|im_end|>\n<|im_start|>assistant\n"
            )
        ],
        images=[ImageAsset("stop_sign").pil_image],
        llm_kwargs={**QWEN_CASE.llm_kwargs, "max_model_len": 4096},
    )
    baseline_outputs = generate(vllm_runner, case, None, fallback=True)
    with WeightCacheDaemon(
        case.model, tp_size=1, extra_args=["--language-model-only"]
    ) as daemon:
        daemon.wait_until_ready()
        outputs = generate(vllm_runner, case, daemon.socket_dir, fallback=True)

    assert outputs == baseline_outputs
    assert "mismatch on fields: ['language_model_only']" in daemon.logs


@create_new_process_for_each_test()
@pytest.mark.distributed(num_gpus=2)
def test_ipc_cache_cold_start_and_warm_restart_tp2_ep(vllm_runner, tmp_path):
    """Same as above, with expert parallelism enabled at tp=2."""
    # No capfd: a CaptureFixture does not survive the cloudpickle into the
    # child, and this case never reaches the check_flashinfer_cache branch.
    run_cold_start_and_warm_restart(vllm_runner, DSV2_EP_CASE, tmp_path)


@create_new_process_for_each_test()
@pytest.mark.distributed(num_gpus=2)
def test_ipc_cache_cold_start_and_warm_restart_pp2_mtp(vllm_runner, tmp_path):
    """Same as above at pp=2, with an MTP draft model."""
    run_cold_start_and_warm_restart(vllm_runner, QWEN_MTP_PP2_CASE, tmp_path)


@create_new_process_for_each_test()
@pytest.mark.distributed(num_gpus=2)
def test_d2d_warmup_cache_seeding(vllm_runner, tmp_path):
    """A mirror daemon adopts the source's autotune cache over D2D, skips
    re-tuning, and serves outputs identical to the default-loader baseline."""
    if not current_platform.is_device_capability_family(100):
        pytest.skip("Kimi K3 IPC weight cache requires an SM100 MXFP4 backend")
    from vllm.utils.flashinfer import has_flashinfer

    if not (has_flashinfer() and current_platform.has_device_capability(90)):
        pytest.skip("FlashInfer autotune requires FlashInfer and SM90+")

    case = replace(
        K3_CASE,
        llm_kwargs={**K3_CASE.llm_kwargs, "tensor_parallel_size": 2},
    )
    baseline_outputs = generate(vllm_runner, case, None, fallback=True)
    assert all(text for _, texts in baseline_outputs for text in texts)

    token = "d2d-test-token"
    base_port = get_open_port()
    log_dir = os.environ.get("D2D_E2E_LOG_DIR")
    log_file = (
        (lambda name: os.path.join(log_dir, name)) if log_dir else lambda name: None
    )
    # The v1 per-rank cache path needs a multi-rank tuning group (v2 is gated
    # to single-rank), so both daemons run at tp=2.
    with WeightCacheDaemon(
        case.model,
        tp_size=2,
        extra_args=[
            *case.daemon_args,
            "--seed-listen-host",
            "127.0.0.1",
            "--seed-listen-port",
            str(base_port),
            "--seed-token",
            token,
        ],
        env_extra={"VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR": str(tmp_path / "source")},
        log_file=log_file("source.log"),
    ) as source:
        source.wait_until_ready()
        # The source had an empty cache dir, so it must have tuned in place.
        assert "Running FlashInfer autotune" in source.logs

        with WeightCacheDaemon(
            case.model,
            tp_size=2,
            extra_args=[
                *case.daemon_args,
                "--seed-source-host",
                "127.0.0.1",
                "--seed-source-port",
                str(base_port),
                "--seed-token",
                token,
            ],
            env_extra={"VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR": str(tmp_path / "mirror")},
            log_file=log_file("mirror.log"),
        ) as mirror:
            mirror.wait_until_ready()
            # The mirror adopted both ranks' tables and skipped the sweep.
            assert mirror.logs.count("Adopted remote flashinfer_autotune seed") == 2
            assert "Running FlashInfer autotune" not in mirror.logs
            mirror_tables = sorted(
                (tmp_path / "mirror").rglob("autotune_configs_dp0_rank*.json")
            )
            assert len(mirror_tables) == 2

            mirror_outputs = generate(
                vllm_runner, case, mirror.socket_dir, fallback=False
            )

    assert mirror_outputs == baseline_outputs


@create_new_process_for_each_test()
@pytest.mark.distributed(num_gpus=2)
def test_mooncake_warmup_cache_store_e2e(vllm_runner, tmp_path, monkeypatch):
    """Autotune tables published to a Mooncake store let a fresh daemon
    generation skip tuning with no source daemon online."""
    if not current_platform.is_cuda_alike():
        pytest.skip("Weight cache IPC sharing requires CUDA or ROCm")
    if not current_platform.is_device_capability_family(100):
        pytest.skip("Kimi K3 IPC weight cache requires an SM100 MXFP4 backend")
    if not (has_flashinfer() and current_platform.has_device_capability(90)):
        pytest.skip("FlashInfer autotune requires FlashInfer and SM90+")

    monkeypatch.setenv("VLLM_HOST_IP", "127.0.0.1")
    # tp=2 for the v1 per-rank path; small token budget keeps the sweep short.
    case = replace(
        K3_CASE,
        prompts=K3_CASE.prompts[:2],
        images=None,
        llm_kwargs={
            **K3_CASE.llm_kwargs,
            "tensor_parallel_size": 2,
            "max_model_len": 1024,
            "max_num_batched_tokens": 256,
        },
        daemon_args=[
            *K3_CASE.daemon_args,
            "--max-num-batched-tokens",
            "256",
            # Keep the daemon's config hash identical to the engine's.
            "--max-model-len",
            "1024",
            "--enforce-eager",
            "--max-num-seqs",
            "1",
        ],
    )
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # The baseline engine tunes from scratch in its own empty cache root.
    monkeypatch.setenv(
        "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path / "engine_baseline")
    )
    baseline_outputs = generate(vllm_runner, case, None, fallback=True)
    assert all(text for _, texts in baseline_outputs for text in texts)

    log_dir = os.environ.get("D2D_E2E_LOG_DIR")
    log_file = (
        (lambda name: os.path.join(log_dir, name)) if log_dir else lambda name: None
    )
    with MooncakeCluster(tmp_path, monkeypatch):
        with WeightCacheDaemon(
            case.model,
            tp_size=2,
            extra_args=[*case.daemon_args, "--warmup-cache-stores", "mooncake"],
            env_extra={"VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR": str(tmp_path / "gen1")},
            log_file=log_file("mooncake-gen1.log"),
        ) as gen1:
            gen1.wait_until_ready()
            # The store started empty, so the first generation tuned in place.
            assert "Running FlashInfer autotune" in gen1.logs
            published = "Published the FlashInfer autotune table"
            assert gen1.logs.count(published) == 2

        # gen1 is fully stopped: only the Mooncake store can serve the tables.
        with WeightCacheDaemon(
            case.model,
            tp_size=2,
            extra_args=[*case.daemon_args, "--warmup-cache-stores", "mooncake"],
            env_extra={"VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR": str(tmp_path / "gen2")},
            log_file=log_file("mooncake-gen2.log"),
        ) as gen2:
            gen2.wait_until_ready()
            adopted = "Adopted the FlashInfer autotune table from a shared store"
            assert gen2.logs.count(adopted) == 2
            assert "Running FlashInfer autotune" not in gen2.logs

            # The engine hits the daemon-written table: same root, same hash.
            monkeypatch.setenv(
                "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path / "gen2")
            )
            cache_files = set((tmp_path / "gen2").rglob("*.json"))
            gen2_outputs = generate(vllm_runner, case, gen2.socket_dir, fallback=False)
            assert set((tmp_path / "gen2").rglob("*.json")) == cache_files, (
                "gen2 engine re-tuned instead of hitting the daemon's cache"
            )

    assert gen2_outputs == baseline_outputs


def _cache_files(root: Path, pattern: str = "*") -> set[str]:
    return {str(p.relative_to(root)) for p in root.rglob(pattern) if p.is_file()}


@create_new_process_for_each_test()
@pytest.mark.distributed(num_gpus=2)
@pytest.mark.skipif(not current_platform.is_rocm(), reason="AITER requires ROCm")
@pytest.mark.skipif(
    not has_mooncake(), reason="The warmup cache store requires Mooncake"
)
def test_mooncake_compile_cache_store_e2e_rocm(vllm_runner, tmp_path, monkeypatch):
    """AITER kernels published to a Mooncake store let a fresh daemon
    generation skip compiling them with no source daemon online.

    The ROCm counterpart of `test_mooncake_warmup_cache_store_e2e`: ROCm has
    no FlashInfer autotune table, so the warmup artifact is the Triton cache
    the AITER GEMM warmup compiles into. The first generation uses GPU 0; the second
    generation and the engines use GPU 1.
    """
    from vllm._aiter_ops import rocm_aiter_ops

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    rocm_aiter_ops.refresh_env_variables()
    monkeypatch.setenv("VLLM_HOST_IP", "127.0.0.1")
    _wait_for_previous_engines()
    _set_visible_devices(monkeypatch, "1")

    kernel_config = {"enable_rocm_aiter_gemm_warmup": True}
    # A small token budget keeps the warmup short.
    case = replace(
        QWEN_CASE,
        llm_kwargs={
            **QWEN_CASE.llm_kwargs,
            "kernel_config": kernel_config,
            "max_model_len": 1024,
            "max_num_batched_tokens": 256,
        },
        daemon_args=[
            *QWEN_CASE.daemon_args,
            "--kernel-config",
            json.dumps(kernel_config),
            "--max-model-len",
            "1024",
            "--max-num-batched-tokens",
            "256",
            "--warmup-cache-stores",
            "mooncake",
        ],
    )
    # The baseline engine compiles from scratch in its own empty cache root.
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "engine_baseline"))
    baseline_outputs = generate(vllm_runner, case, None, fallback=True)
    assert all(text for _, texts in baseline_outputs for text in texts)

    log_dir = os.environ.get("D2D_E2E_LOG_DIR")
    log_file = (
        (lambda name: os.path.join(log_dir, name)) if log_dir else lambda name: None
    )
    gen1_cache, gen2_cache = tmp_path / "gen1", tmp_path / "gen2"
    # The compiled bundle is tens of MiB; the defaults fit JSON tables only.
    with MooncakeCluster(
        tmp_path, monkeypatch, local_buffer_size="512MB", segment_size="2GB"
    ):
        with WeightCacheDaemon(
            case.model,
            tp_size=1,
            extra_args=case.daemon_args,
            env_extra={**_visibility_env("0"), "TRITON_CACHE_DIR": str(gen1_cache)},
            log_file=log_file("mooncake-rocm-gen1.log"),
        ) as gen1:
            gen1.wait_until_ready()
            # The store started empty, so the first generation compiled in place.
            assert "Warmed up AITER GEMMs" in gen1.logs
            assert "Published the compile cache" in gen1.logs
            compiled = _cache_files(gen1_cache)
            assert compiled

        # gen1 is stopped and its root is gone, as on another host: only the
        # Mooncake store can serve the bundle.
        shutil.rmtree(gen1_cache)
        gen2_start = time.time()
        with WeightCacheDaemon(
            case.model,
            tp_size=1,
            extra_args=case.daemon_args,
            env_extra={**_visibility_env("1"), "TRITON_CACHE_DIR": str(gen2_cache)},
            log_file=log_file("mooncake-rocm-gen2.log"),
        ) as gen2:
            gen2.wait_until_ready()
            assert "Adopted the compile cache from a shared store" in gen2.logs
            # Installed kernels keep gen1's mtime; gen2 compiled none itself.
            assert _cache_files(gen2_cache) == compiled
            assert all(
                (gen2_cache / name).stat().st_mtime < gen2_start for name in compiled
            ), "gen2 recompiled instead of adopting the store's bundle"

            monkeypatch.setenv("TRITON_CACHE_DIR", str(gen2_cache))
            gen2_outputs = generate(vllm_runner, case, gen2.socket_dir, fallback=False)
            # A cold engine compiles every kernel the daemon shipped under the
            # same keys, and this engine wrote the rest into the adopted root.
            assert compiled <= _cache_files(tmp_path / "engine_baseline")
            assert _cache_files(gen2_cache) > compiled

    assert gen2_outputs == baseline_outputs


def run_cold_start_and_warm_restart(vllm_runner, case: ModelCase, tmp_path, capfd=None):
    # Baseline: plain disk loading with the default loader.
    baseline_outputs = generate(
        vllm_runner,
        case,
        None,
        fallback=True,
    )
    assert all(text for _, texts in baseline_outputs for text in texts)

    # Cold start: no daemon is serving, so the loader falls back to disk.
    with tempfile.TemporaryDirectory(prefix="vllm_ipc_empty_") as empty_socket_dir:
        cold_outputs = generate(vllm_runner, case, empty_socket_dir, fallback=True)

    if case.check_flashinfer_cache:
        # The baseline engine already wrote its own (LLM_CLASS-keyed) table.
        engine_cache_files = set(tmp_path.rglob("autotune_configs*.json"))

    with WeightCacheDaemon(
        case.model,
        tp_size=case.llm_kwargs.get("tensor_parallel_size", 1),
        extra_args=case.daemon_args,
    ) as d:
        d.wait_until_ready()
        if "speculative_config" in case.llm_kwargs:
            # Draft daemons serve only the GPUs of the last pipeline stage.
            num_draft_sockets = len(list(Path(d.socket_dir).glob("*_draft.sock")))
            assert num_draft_sockets == case.llm_kwargs.get("tensor_parallel_size", 1)
        warm_outputs = generate(vllm_runner, case, d.socket_dir, fallback=False)
        if case.check_flashinfer_cache:
            # Each daemon tunes before its ready report; exactly one new file
            # (their OPENAI_API_SERVER-keyed table) must appear.
            tuner_files = set(tmp_path.rglob("autotune_configs*.json"))
            tuner_files -= engine_cache_files
            assert len(tuner_files) == 1, (
                f"expected the tuner's tuned table, got {tuner_files}"
            )
        # Warm restart: a second engine lifetime against the same daemon.
        if case.check_flashinfer_cache:
            capfd.readouterr()  # drain: the assertion reads the increment
        restart_outputs = generate(vllm_runner, case, d.socket_dir, fallback=False)
        if case.check_flashinfer_cache:
            # The restart's EngineCore subprocess inherits pytest's fds; the
            # flashinfer autotuner logs "[Autotuner]: Loaded N configs from
            # <path>" (INFO, not once-deduplicated) on a disk cache hit.
            out = capfd.readouterr()
            m = re.search(
                r"\[Autotuner\]: Loaded (\d+) configs from", out.out + out.err
            )
            assert m and int(m.group(1)) > 0, (
                "restart engine did not load the on-disk autotune cache"
            )

    assert cold_outputs == baseline_outputs
    assert warm_outputs == baseline_outputs
    assert restart_outputs == baseline_outputs


def _parallel_config(*, tp=1, pp=1, dp=1, dp_local=1, dp_rank=0, nnodes=1, node_rank=0):
    from vllm.config import ParallelConfig

    return ParallelConfig(
        distributed_executor_backend="mp",
        tensor_parallel_size=tp,
        pipeline_parallel_size=pp,
        data_parallel_size=dp,
        data_parallel_size_local=dp_local,
        data_parallel_rank=dp_rank,
        nnodes=nnodes,
        node_rank=node_rank,
    )


@pytest.mark.parametrize(
    "placement,expected",
    [
        (dict(tp=8, nnodes=2, node_rank=1), range(4, 8)),
        (dict(dp=16, dp_local=4, dp_rank=8), range(8, 12)),
        (dict(tp=2, dp=4, dp_local=2, dp_rank=2), range(4, 8)),
        (dict(tp=8, dp=2, nnodes=2), range(8)),
        (dict(tp=8, dp=2, nnodes=2, node_rank=1), range(8, 16)),
        (dict(tp=8, dp=2, nnodes=4, node_rank=1), range(4, 8)),
        (dict(tp=8, dp=2, nnodes=4, node_rank=2), range(8, 12)),
        (dict(tp=4, dp=4, nnodes=2), range(8)),
        (dict(tp=2, pp=2), range(4)),
    ],
)
def test_daemon_places_tp_and_dp_ranks_on_local_gpus(placement, expected):
    from vllm.preload.daemon import plan_local_ranks

    assert plan_local_ranks(_parallel_config(**placement)) == expected


@pytest.mark.parametrize(
    "placement,message",
    [
        (dict(tp=3, nnodes=2), "evenly divide"),
        (dict(tp=2, dp=3, nnodes=4), "evenly divide"),
        (dict(dp=16, dp_local=4, dp_rank=13), "exceeds"),
    ],
)
def test_daemon_rejects_unmappable_parallelism(placement, message):
    from vllm.preload.daemon import plan_local_ranks

    with pytest.raises(ValueError, match=message):
        plan_local_ranks(_parallel_config(**placement))


def test_daemon_keys_dense_dp_ranks_like_the_engine():
    """The engine runs non-MoE DP ranks as independent DP=1 replicas, so the
    daemon must fingerprint them the same way or no engine can map them."""
    from types import SimpleNamespace

    from vllm.config import ParallelConfig
    from vllm.preload.utils import get_engine_dp_placement

    def daemon_config(is_moe: bool):
        return SimpleNamespace(
            model_config=SimpleNamespace(is_moe=is_moe),
            parallel_config=ParallelConfig(data_parallel_size=4),
        )

    dense_engine_rank = ParallelConfig(data_parallel_size=4, data_parallel_rank=3)
    dense_engine_rank.reconfigure_for_independent_dp_rank()
    assert get_engine_dp_placement(daemon_config(is_moe=False), dp_rank=3) == (
        dense_engine_rank.data_parallel_size,
        dense_engine_rank.data_parallel_rank,
    )
    # MoE ranks stay in one DP group and keep their placement.
    assert get_engine_dp_placement(daemon_config(is_moe=True), dp_rank=3) == (4, 3)


def test_daemon_sets_its_rank_like_engine_workers():
    """Each DP replica spans two nodes. Its local DP index starts at zero on each."""
    from vllm.config import ModelConfig, VllmConfig
    from vllm.preload.daemon import (
        WeightCacheDaemon,
        daemon_serves_model,
        plan_local_ranks,
    )

    parallel = _parallel_config(pp=4, dp=2, nnodes=4, node_rank=3)
    config = VllmConfig(
        model_config=ModelConfig(model=QWEN_CASE.model), parallel_config=parallel
    )
    ranks = plan_local_ranks(parallel)
    assert list(ranks) == [6, 7]
    for local_rank, global_rank in enumerate(ranks):
        server = WeightCacheDaemon(config, global_rank, local_rank, "unused")
        worker = server.vllm_config.parallel_config
        assert (worker.data_parallel_rank, worker.data_parallel_rank_local) == (1, 0)
        assert worker.rank == server.cache_key.pp_rank == 2 + local_rank
        assert server.serves_model
    assert [rank for rank in ranks if daemon_serves_model(True, rank, parallel)] == [7]


def test_weight_cache_key_distinguishes_dp_ranks():
    from dataclasses import replace

    from vllm.preload.protocol import WeightCacheKey

    key = WeightCacheKey(
        checkpoint="ckpt",
        model_arch="Arch",
        tp_size=1,
        tp_rank=0,
        dtype="bf16",
        quantization=None,
        quant_config_hash="h",
        rope_parameters_hash="initial",
        kv_cache_dtype="auto",
        kv_cache_dtype_skip_layers=(),
        revision=None,
        vllm_version="v",
        dp_size=16,
        dp_rank=3,
        pp_size=2,
        pp_rank=1,
    )
    assert key.mismatched_fields(replace(key, dp_rank=4)) == ["dp_rank"]
    assert key.mismatched_fields(replace(key, dp_size=8, dp_rank=3)) == ["dp_size"]
    assert key.mismatched_fields(replace(key, pp_rank=0)) == ["pp_rank"]
    assert key.mismatched_fields(replace(key, engram_dp_shared_memory=True)) == [
        "engram_dp_shared_memory"
    ]


@pytest.mark.parametrize("hf_quant_config", [None, {"quant_algo": "NVFP4"}])
def test_weight_cache_key_distinguishes_nvfp4_activation_override(
    tmp_path, hf_quant_config
):
    """Cache keys isolate activation modes and reject ambiguous legacy hashes."""
    import json
    from dataclasses import replace
    from types import SimpleNamespace

    import torch

    from vllm.config import CacheConfig
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.preload.protocol import WeightCacheKey
    from vllm.utils.hashing import safe_hash

    model_config = SimpleNamespace(
        model=str(tmp_path),
        dtype=torch.bfloat16,
        quantization="modelopt_fp4",
        quantization_config=None,
        revision=None,
        hf_text_config=SimpleNamespace(),
        multimodal_config=None,
        hf_config=SimpleNamespace(
            architectures=["NemotronHForCausalLM"],
            quantization_config=hf_quant_config,
        ),
    )
    static_key = WeightCacheKey.from_model_config(
        model_config, tp_size=1, tp_rank=0, cache_config=CacheConfig()
    )
    model_config.quantization_config = QuantizationConfigArgs(
        moe={"activation": "nvfp4_per_token"}
    )
    per_token_key = WeightCacheKey.from_model_config(
        model_config, tp_size=1, tp_rank=0, cache_config=CacheConfig()
    )
    assert static_key.mismatched_fields(per_token_key) == ["quant_config_hash"]

    legacy_hash = (
        ""
        if hf_quant_config is None
        else safe_hash(
            json.dumps(hf_quant_config, sort_keys=True).encode(),
            usedforsecurity=False,
        ).hexdigest()
    )
    assert static_key.mismatched_fields(
        replace(static_key, quant_config_hash=legacy_hash)
    ) == ["quant_config_hash"]


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("nested", [False, True], ids=["text", "multimodal"])
@pytest.mark.parametrize(
    "case",
    [
        ("yarn", 10000.0, 2.0, 512, 0, None),
        pytest.param(
            ("deepseek_yarn", 10000, 2, 512, 0, "rope_parameters_hash"),
            id="constructor-normalized",
        ),
        ("deepseek_yarn", 1000000, 2, 512, 0, "rope_parameters_hash"),
        ("deepseek_yarn", 10000, 4, 512, 0, "rope_parameters_hash"),
        ("deepseek_yarn", 10000, 2, 512, 1, "tp_rank"),
        ("yarn", 10000, 2, 1024, 0, "rope_parameters_hash"),
    ],
)
def test_ipc_rope_matching(
    tmp_path, monkeypatch, default_vllm_config, fallback, nested, case
):
    """Initial engine attachment requires an exact RoPE compatibility key."""
    import socket
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext

    import torch
    from transformers import DeepseekV2Config, Qwen3VLConfig

    from vllm.config import LoadConfig, ModelConfig
    from vllm.model_executor.model_loader import ipc_weight_cache_loader
    from vllm.preload import daemon
    from vllm.preload.protocol import CacheConfigMismatchError, WeightCacheKey

    rope_type, theta, factor, max_position, rank, mismatch = case
    rope = dict(rope_type="yarn", rope_theta=10000, factor=2)
    config = (
        Qwen3VLConfig(text_config={"rope_parameters": rope})
        if nested
        else DeepseekV2Config(rope_parameters=rope)
    )
    config.architectures = [
        "Qwen3VLForConditionalGeneration" if nested else "DeepseekV2ForCausalLM"
    ]
    config.save_pretrained(tmp_path)
    model_config = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        max_model_len=128,
    )
    model_config.hf_text_config.max_position_embeddings = 512
    server = object.__new__(daemon.WeightCacheDaemon)
    tp_size = 2 if rank else 1
    monkeypatch.setattr(default_vllm_config, "model_config", model_config)
    monkeypatch.setattr(default_vllm_config.parallel_config, "rank", rank)
    monkeypatch.setattr(
        default_vllm_config.parallel_config, "tensor_parallel_size", tp_size
    )
    server.cache_key = WeightCacheKey.from_model_config(
        model_config, tp_size, 0, cache_config=default_vllm_config.cache_config
    )
    model_config.hf_text_config.rope_parameters.update(
        rope_type=rope_type, rope_theta=theta, factor=factor
    )
    model_config.hf_text_config.max_position_embeddings = max_position
    server.model = torch.nn.Module()
    server.state, server.backend = _state_for_model(server.model, "torch_ipc")
    server.backend_name = "torch_ipc"
    server.role, server.global_rank = "target", 0
    for module in (daemon, ipc_weight_cache_loader):
        monkeypatch.setattr(module, "get_current_device_uuid", lambda: "test-device")
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    loader = ipc_weight_cache_loader.IpcWeightCacheLoader(
        LoadConfig(load_format="ipc_cache")
    )
    loader.fallback = fallback
    loader.state_timeout_s = 5
    client, connection = socket.socketpair()
    with client, connection, ThreadPoolExecutor(max_workers=1) as executor:
        client.settimeout(5)
        connection.settimeout(5)
        monkeypatch.setattr(loader, "_connect", lambda timeout: client)
        server_task = executor.submit(server._handle_connection, connection)
        try:
            with (
                pytest.raises(CacheConfigMismatchError, match=mismatch)
                if mismatch
                else nullcontext()
            ):
                loader._fetch_state(default_vllm_config, model_config)
        finally:
            server_task.result(timeout=5)


def _serve_one(handler):
    """Fake `IpcWeightCacheLoader._connect`: serve each request on a thread and
    close the accepted connection afterwards, like `serve_forever`.

    Returns the fake and the list of server threads it started.
    """
    import socket

    server_threads: list[threading.Thread] = []

    def connect(timeout: float) -> socket.socket:
        client, connection = socket.socketpair()

        def serve() -> None:
            with connection:
                handler(connection)

        server_thread = threading.Thread(target=serve, daemon=True)
        server_thread.start()
        server_threads.append(server_thread)
        return client

    return connect, server_threads


def test_ipc_loader_detects_daemon_exit(monkeypatch):
    """A zero-copy engine's watch connection closes exactly when the daemon
    that served it exits; watches of exited engines are pruned."""
    import socket

    from vllm.config import LoadConfig
    from vllm.model_executor.model_loader import ipc_weight_cache_loader
    from vllm.preload import daemon

    server = object.__new__(daemon.WeightCacheDaemon)
    server._watchers = []
    connect, server_threads = _serve_one(server._handle_connection)
    load_config = LoadConfig(
        load_format="ipc_cache",
        model_loader_extra_config={"socket_path": "/unused/daemon.sock"},
    )
    loaders = [
        ipc_weight_cache_loader.IpcWeightCacheLoader(load_config) for _ in range(2)
    ]
    threads = []
    for loader in loaders:
        monkeypatch.setattr(loader, "_connect", connect)
        thread = loader._watch_daemon()
        assert thread is not None
        threads.append(thread)
    for server_thread in server_threads:
        server_thread.join(timeout=5)
    # The second watch prunes nothing while the first engine is alive.
    assert len(server._watchers) == 2
    threads[0].join(timeout=0.2)
    assert threads[0].is_alive()

    # The daemon exiting closes its end of every watch connection.
    for watcher in server._watchers:
        watcher.close()
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()

    # A watcher whose engine has exited is pruned; a live one is kept.
    peers = [socket.socketpair() for _ in range(2)]
    server._watchers = [ours for ours, _ in peers]
    peers[0][1].close()
    server._prune_watchers()
    assert server._watchers == [peers[1][0]]
    for ours, theirs in peers:
        ours.close()
        theirs.close()


def test_daemon_capture_releases_registered_model_layers():
    """Global layer registries must not retain the daemon's original model."""
    import weakref

    from vllm.config import ModelConfig, VllmConfig
    from vllm.preload.daemon import WeightCacheDaemon
    from vllm.preload.ipc_backends.base import record_bytes

    config = VllmConfig(model_config=ModelConfig(model=QWEN_CASE.model))
    server = WeightCacheDaemon(config, 0, 0, "tcp://127.0.0.1:0")
    model = torch.nn.Module()
    model.register_parameter("weight", torch.nn.Parameter(torch.arange(4.0)))
    server.model = model
    config.compilation_config.static_forward_context["model"] = model
    model_ref = weakref.ref(model)

    server.capture_state()
    del model
    gc.collect()

    assert model_ref() is None
    assert not config.compilation_config.static_forward_context
    assert server.state is not None
    assert torch.equal(
        record_bytes(
            server.state.storages[0], server.state.manifest["storages"][0]["nbytes"]
        ).view(torch.float32),
        torch.arange(4.0),
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@create_new_process_for_each_test("spawn")
def test_daemon_releases_cublas_workspaces():
    """Startup cleanup releases cached GEMM scratch without freeing live tensors."""
    import os

    import torch

    from vllm.config import ModelConfig, VllmConfig
    from vllm.distributed import init_distributed_environment
    from vllm.preload.daemon import WeightCacheDaemon

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:2"
    os.environ["TORCH_CUBLAS_WORKSPACE_CACHE"] = "1"
    config = VllmConfig(model_config=ModelConfig(model=QWEN_CASE.model))
    address = f"tcp://127.0.0.1:{get_open_port()}"
    server = WeightCacheDaemon(config, 0, 0, address)
    torch.accelerator.set_device_index(0)
    init_distributed_environment(1, 0, address, 0, backend="nccl")
    torch._C._cuda_clearCublasWorkspaces()
    matrix = torch.ones(128, 128, device="cuda")
    result = torch.empty_like(matrix)
    before = torch.accelerator.memory_allocated()
    torch.mm(matrix, matrix, out=result)
    torch.accelerator.synchronize()
    assert torch.accelerator.memory_allocated() > before

    server.release_distributed()
    after = torch.accelerator.memory_allocated()
    torch._C._cuda_clearCublasWorkspaces()
    assert torch.accelerator.memory_allocated() == after, (
        "daemon retained BLAS workspaces"
    )
    torch.testing.assert_close(result, torch.full_like(result, 128), rtol=0, atol=0)


@pytest.mark.parametrize(
    "socket_path,fallback_bytes", [("target.sock", 8), ("draft.sock", 4)]
)
def test_external_weight_fallback_preserves_other_socket(socket_path, fallback_bytes):
    """Only the failed socket's charge is reported, at most once."""
    from vllm.preload.utils import (
        ExternalWeightCharges,
        record_external_weight_charge,
        record_external_weight_fallback,
    )

    accounting = ExternalWeightCharges()
    with accounting.track():
        record_external_weight_charge("target.sock", 8)
        record_external_weight_charge("draft.sock", 4)
        record_external_weight_fallback(socket_path)
        record_external_weight_fallback(socket_path)
        record_external_weight_fallback("uncharged.sock")
    assert accounting.current_bytes == 12 - fallback_bytes
    assert accounting.fallback_bytes == fallback_bytes


@pytest.mark.parametrize(
    "cache_dtype,skip_layers,mismatched_fields",
    [
        ("auto", ["1", "2"], ["kv_cache_dtype"]),
        ("fp8", ["1"], ["kv_cache_dtype_skip_layers"]),
        ("fp8", ["2", "1", "2"], []),
        (
            "nvfp4_swa_fp8",
            ["1", "2"],
            ["kv_cache_dtype", "sliding_window_cache_dtype"],
        ),
    ],
)
def test_ipc_cache_key_tracks_kv_quantization(
    tmp_path, monkeypatch, cache_dtype, skip_layers, mismatched_fields
):
    """Initial engine loads include KV cache settings in the compatibility key."""
    from types import SimpleNamespace

    import torch

    from vllm.config import (
        AttentionConfig,
        CacheConfig,
        KernelConfig,
        LoadConfig,
        ParallelConfig,
    )
    from vllm.model_executor.model_loader import ipc_weight_cache_loader
    from vllm.preload import daemon
    from vllm.preload.protocol import WeightCacheKey, WeightCacheState

    model_config = SimpleNamespace(
        model=str(tmp_path),
        dtype=torch.bfloat16,
        quantization="fp8",
        quantization_config=None,
        revision=None,
        hf_config=SimpleNamespace(architectures=["Qwen2ForCausalLM"]),
        hf_text_config=SimpleNamespace(),
        multimodal_config=None,
        is_moe=False,
    )
    config = SimpleNamespace(
        model_config=model_config,
        parallel_config=ParallelConfig(),
        speculative_config=None,
        cache_config=CacheConfig(
            cache_dtype="fp8", kv_cache_dtype_skip_layers=["1", "2"]
        ),
        engram_config=None,
        attention_config=AttentionConfig(),
        kernel_config=KernelConfig(),
    )
    server = daemon.WeightCacheDaemon(config, 0, 0, "unused")
    config.cache_config = CacheConfig(
        cache_dtype=cache_dtype, kv_cache_dtype_skip_layers=skip_layers
    )
    loader = ipc_weight_cache_loader.IpcWeightCacheLoader(
        LoadConfig(load_format="ipc_cache")
    )
    requested_keys: list[WeightCacheKey] = []

    def request_state(key):
        requested_keys.append(key)
        return WeightCacheState(
            storages=[],
            manifest={"storages": [], "tensors": {}},
            aliases={},
            attrs={},
        )

    monkeypatch.setattr(loader, "_request_state", request_state)
    monkeypatch.setattr(
        ipc_weight_cache_loader,
        "check_weight_cache_loader_support",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(loader, "_build_model", lambda *args: torch.nn.Module())
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    loader.load_model(config, model_config)
    assert len(requested_keys) == 1
    assert server.cache_key.mismatched_fields(requested_keys[0]) == mismatched_fields


@pytest.mark.parametrize(
    "engine_kernel_config,mismatched_fields",
    [
        ({"moe_backend": "flashinfer_cutlass"}, []),
        ({"moe_backend": "flashinfer_trtllm"}, ["moe_backend"]),
        (
            {"moe_backend": "flashinfer_cutlass", "linear_backend": "cutlass"},
            ["linear_backend"],
        ),
        (
            {
                "moe_backend": "flashinfer_cutlass",
                "linear_backend_per_quant": {"nvfp4_w4a16": "humming"},
            },
            ["linear_backend_per_quant"],
        ),
    ],
)
def test_ipc_cache_key_tracks_kernel_backends(
    tmp_path, monkeypatch, engine_kernel_config, mismatched_fields
):
    """Weights processed for one MoE or linear backend have that backend's
    layout, so an engine selecting a different backend must not reuse them."""
    from types import SimpleNamespace

    import torch

    from vllm.config import (
        AttentionConfig,
        CacheConfig,
        KernelConfig,
        LoadConfig,
        ParallelConfig,
    )
    from vllm.model_executor.model_loader import ipc_weight_cache_loader
    from vllm.preload import daemon
    from vllm.preload.protocol import WeightCacheKey, WeightCacheState

    model_config = SimpleNamespace(
        model=str(tmp_path),
        dtype=torch.bfloat16,
        quantization="modelopt_fp4",
        quantization_config=None,
        revision=None,
        hf_config=SimpleNamespace(architectures=["Qwen3MoeForCausalLM"]),
        hf_text_config=SimpleNamespace(),
        multimodal_config=None,
        is_moe=True,
    )
    config = SimpleNamespace(
        model_config=model_config,
        parallel_config=ParallelConfig(),
        speculative_config=None,
        cache_config=CacheConfig(),
        engram_config=None,
        attention_config=AttentionConfig(),
        kernel_config=KernelConfig(moe_backend="flashinfer_cutlass"),
    )
    server = daemon.WeightCacheDaemon(config, 0, 0, "unused")
    config.kernel_config = KernelConfig(**engine_kernel_config)
    monkeypatch.setattr(
        ipc_weight_cache_loader,
        "check_weight_cache_loader_support",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    requested_keys: list[WeightCacheKey] = []

    def request_state(key):
        requested_keys.append(key)
        return WeightCacheState(
            storages=[],
            manifest={"storages": [], "tensors": {}},
            aliases={},
            attrs={},
        )

    loader = ipc_weight_cache_loader.IpcWeightCacheLoader(
        LoadConfig(load_format="ipc_cache")
    )
    monkeypatch.setattr(loader, "_request_state", request_state)
    monkeypatch.setattr(loader, "_build_model", lambda *args: torch.nn.Module())
    loader.load_model(config, model_config)
    assert len(requested_keys) == 1
    assert server.cache_key.mismatched_fields(requested_keys[0]) == mismatched_fields


@pytest.mark.parametrize(
    "daemon_mm_kwargs,engine_mm_kwargs,mismatched_fields",
    [
        (
            {"limit_mm_per_prompt": {"image": 1}},
            {"limit_mm_per_prompt": {"image": 4}},
            [],
        ),
        (
            {"limit_mm_per_prompt": {"image": 0, "video": 0}},
            {"limit_mm_per_prompt": {"video": 0, "image": 0}},
            [],
        ),
        (
            {"limit_mm_per_prompt": {"image": 0, "video": 0}},
            {"limit_mm_per_prompt": {"image": 0}},
            ["mm_disabled_modalities"],
        ),
        ({"limit_mm_per_prompt": {"audio": 0}}, {}, ["mm_disabled_modalities"]),
        (
            {"limit_mm_per_prompt": {"audio": 0}},
            {"limit_mm_per_prompt": {"image": 0, "video": 0}},
            ["mm_disabled_modalities"],
        ),
        ({}, {"language_model_only": True}, ["language_model_only"]),
        ({}, {"mm_encoder_only": True}, ["mm_encoder_only"]),
    ],
)
def test_ipc_cache_key_tracks_skipped_mm_components(
    tmp_path, daemon_mm_kwargs, engine_mm_kwargs, mismatched_fields
):
    """Zero limits and the language- or encoder-only modes decide which model
    components the daemon builds and exports; nonzero limits do not. An omni
    model skips its vision and audio towers independently."""
    from transformers import Qwen3OmniMoeConfig

    from vllm.config import CacheConfig, ModelConfig
    from vllm.preload.protocol import WeightCacheKey

    config = Qwen3OmniMoeConfig()
    config.architectures = ["Qwen3OmniMoeForConditionalGeneration"]
    config.save_pretrained(tmp_path)

    def key(**mm_kwargs) -> WeightCacheKey:
        model_config = ModelConfig(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            max_model_len=128,
            **mm_kwargs,
        )
        return WeightCacheKey.from_model_config(
            model_config, tp_size=1, tp_rank=0, cache_config=CacheConfig()
        )

    daemon_key = key(**daemon_mm_kwargs)
    assert daemon_key.mismatched_fields(key(**engine_mm_kwargs)) == mismatched_fields


def _warmup_cache_request(config_hash: str = "a" * 64, **overrides) -> dict:
    request = {
        "kind": "flashinfer_autotune",
        "config_hash": config_hash,
        "dp_rank": 0,
        "rank": 0,
    }
    request.update(overrides)
    return request


def test_warmup_cache_request_validation_and_miss(tmp_path, monkeypatch):
    """The source validates the wire key before touching the filesystem."""
    monkeypatch.setenv("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path))
    from vllm.preload.transport import SeedTransport

    def handle(request):
        transport = SeedTransport([FlashInferWarmupCache()])
        return transport.handle_request(request)

    assert handle("not a dict")["status"] == "error"
    assert handle(_warmup_cache_request(kind="bogus"))["status"] == "error"
    # A request missing the kind entirely is rejected, not resolved.
    assert handle({"token": "t"})["status"] == "error"
    # A path traversal or malformed hash must never reach the filesystem.
    assert handle(_warmup_cache_request(config_hash="../x"))["status"] == "error"
    assert handle(_warmup_cache_request(config_hash="A" * 64))["status"] == "error"
    # A garbage rank just names a file that does not exist: a clean miss.
    assert handle(_warmup_cache_request(rank=-1))["status"] == "miss"
    # A well-formed request for a cache that does not exist is a clean miss.
    assert handle(_warmup_cache_request())["status"] == "miss"


def test_warmup_cache_metadata_gate():
    """Tables flashinfer would refuse to load are rejected before install."""
    pytest.importorskip("flashinfer")
    from flashinfer.autotuner.autotuner import _collect_metadata

    kind = FlashInferWarmupCache()
    filename = "autotune_configs_dp0_rank0.json"

    matching = {filename: {"_metadata": _collect_metadata(), "records": {}}}
    assert kind.validate_payload(matching) == matching

    # Pre-metadata flashinfer files are accepted, like load_configs does.
    legacy: dict[str, dict] = {filename: {"records": {}}}
    assert kind.validate_payload(legacy) == legacy

    foreign = {"_metadata": {**_collect_metadata(), "gpu": "Not A Real GPU"}}
    with pytest.raises(ValueError, match="environment mismatch"):
        kind.validate_payload({filename: foreign})
    with pytest.raises(ValueError, match="JSON object"):
        kind.validate_payload({filename: [1, 2]})
    with pytest.raises(ValueError, match="exactly one"):
        kind.validate_payload({filename: {}, "extra.json": {}})


def test_remote_warmup_cache_listener(tmp_path, monkeypatch):
    """Peers need the token, and only get warmup caches for their rank."""
    import json
    import socket

    monkeypatch.setenv("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path))
    from vllm.preload.protocol import recv_json, send_json
    from vllm.preload.transport import SeedConfig, SeedTransport

    config_hash = "b" * 64
    table = {"records": {"op": {"shape": 1}}}
    cache_dir = tmp_path / config_hash
    cache_dir.mkdir()
    (cache_dir / "autotune_configs_dp0_rank0.json").write_text(json.dumps(table))

    transport = SeedTransport(
        [FlashInferWarmupCache()],
        SeedConfig(listen=("127.0.0.1", 0), token="test-secret"),
    )
    address = transport.start_listener()
    assert address is not None
    try:
        cases = [
            (_warmup_cache_request(config_hash, token="wrong"), "error"),
            (
                _warmup_cache_request(config_hash, kind="weights", token="test-secret"),
                "error",
            ),
            (_warmup_cache_request(config_hash, token="test-secret"), "ok"),
            (_warmup_cache_request("f" * 64, token="test-secret"), "miss"),
        ]
        for request, expected in cases:
            with socket.create_connection(address, timeout=2.0) as peer:
                send_json(peer, request)
                response = recv_json(peer)
            assert response["status"] == expected
            if expected == "ok":
                assert response["payload"] == {"autotune_configs_dp0_rank0.json": table}
    finally:
        transport.close()


def test_transport_cuts_off_trickling_peer(monkeypatch):
    """A peer that never finishes its message cannot block the accept loop."""
    import socket
    import time

    import vllm.preload.transport as seed_mod
    from vllm.preload.protocol import recv_json, send_json
    from vllm.preload.transport import SeedConfig, SeedTransport

    monkeypatch.setattr(seed_mod, "_REMOTE_REQUEST_TIMEOUT_S", 0.5)
    transport = SeedTransport([], SeedConfig(listen=("127.0.0.1", 0), token="t"))
    address = transport.start_listener()
    assert address is not None
    try:
        with socket.create_connection(address) as idle:
            idle.sendall(b"\x00")  # a partial frame, then silence
            time.sleep(1.5)  # past the whole-message deadline
            with socket.create_connection(address, timeout=2.0) as peer:
                send_json(peer, {"cmd": "anything", "token": "t"})
                response = recv_json(peer)
            # The trickler was cut off and this peer got served (unknown
            # command, but the accept loop answered).
            assert response["status"] == "error"
    finally:
        transport.close()


def test_warmup_cache_install_writes_table(tmp_path, monkeypatch):
    """Install writes the fetched table to the rank's disk tier."""
    import json

    monkeypatch.setenv("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path))
    config_hash = "a" * 64
    kind = FlashInferWarmupCache()
    params = {"config_hash": config_hash, "dp_rank": 0, "rank": 0}
    monkeypatch.setattr(kind, "request_params", lambda _: params)

    table = {"records": {"op": {"shape": 1}}}
    kind.install(None, {"autotune_configs_dp0_rank0.json": table})
    target = tmp_path / config_hash / "autotune_configs_dp0_rank0.json"
    assert json.loads(target.read_text()) == table


def _wait_for_previous_engines() -> None:
    import torch

    wait_for_gpu_memory_to_clear(
        devices=list(range(torch.accelerator.device_count())),
        threshold_ratio=0.7,
        stable_duration_s=2.0,
        poll_interval_s=1.0,
    )


def _visibility_env(value: str) -> dict[str, str]:
    env = {current_platform.device_control_env_var: value}
    if current_platform.is_rocm():
        env["HIP_VISIBLE_DEVICES"] = value
    return env


def _set_visible_devices(monkeypatch, value: str) -> None:
    for name, env_value in _visibility_env(value).items():
        monkeypatch.setenv(name, env_value)


def _daemon_socket(daemon: WeightCacheDaemon, *, is_draft: bool = False) -> str:
    paths = sorted(
        os.path.join(daemon.socket_dir, name)
        for name in os.listdir(daemon.socket_dir)
        if name.endswith(".sock") and name.endswith("_draft.sock") == is_draft
    )
    assert len(paths) == 1
    return paths[0]


def _exercise_lease_shutdown(
    source: WeightCacheDaemon,
    source_address: str | tuple[str, int],
    backend,
    token: str | None = None,
) -> dict:
    """Graceful source shutdown waits for an active D2D copy acknowledgement."""
    import torch

    from vllm.preload.transport import SeedConfig, SeedTransport
    from vllm.preload.weight_seed.core import acknowledge_lease, get_mover

    transport = SeedTransport(
        seed_config=SeedConfig(source=source_address, token=token)
    )
    response = transport.request({"kind": "weights", "seed_backend": backend})
    assert response is not None and response["status"] == "ok", response
    payload = response["payload"]
    manifest = payload["manifest"]
    assert len(manifest["storages"]) > 1

    assert source._proc is not None
    source._proc.terminate()
    source.wait_for_log("waiting for 1 weight-cache copy acknowledgement(s)")
    assert source._proc.poll() is None, "source exited before the copy ack"

    mover = get_mover(backend)
    device = torch.device(
        current_platform.device_type, torch.accelerator.current_device_index()
    )
    tensors = mover.fill(manifest, payload["seed"], device)
    assert len(tensors) == len(manifest["tensors"])
    acknowledge_lease(transport)
    assert source.wait_for_exit(timeout_s=30) == 128 + signal.SIGTERM
    return payload


@create_new_process_for_each_test()
@pytest.mark.distributed(num_gpus=2)
def test_d2d_weight_seeding_same_host(vllm_runner, monkeypatch):
    case = QWEN_MTP_CASE
    """Seed target and draft shards over IPC despite different visible ordinals.

    The source sees only physical GPU 1 as ordinal 0. The mirror and the test
    process see both GPUs, so UUID resolution must reopen the source on local
    ordinal 1 while the mirror and engines use physical GPU 0. Graceful source
    shutdown waits for a second, manually driven mover copy and its Unix-socket
    ack; identical mirror outputs prove every target and draft storage was copied.
    """
    _set_visible_devices(monkeypatch, "0,1")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    _wait_for_previous_engines()

    baseline_outputs = generate(vllm_runner, case, None, fallback=True)
    assert all(text for _, texts in baseline_outputs for text in texts)

    source_env = {**_visibility_env("1"), "VLLM_BATCH_INVARIANT": "0"}
    mirror_env = {**_visibility_env("0,1"), "VLLM_BATCH_INVARIANT": "0"}
    with WeightCacheDaemon(
        case.model,
        tp_size=1,
        extra_args=case.daemon_args,
        env_extra=source_env,
    ) as source:
        source.wait_until_ready()
        source_sock = _daemon_socket(source)
        _daemon_socket(source, is_draft=True)

        with WeightCacheDaemon(
            case.model,
            tp_size=1,
            extra_args=[
                *case.daemon_args,
                "--dtype",
                "float16",
                "--weight-cache-seed",
                source_sock,
            ],
            env_extra=mirror_env,
        ) as rejected:
            assert rejected.wait_for_exit() != 0
            assert "'dtype'" in rejected.logs
            assert "refusing to mirror a different weight shard" in rejected.logs
            assert "Mirrored " not in rejected.logs

        with WeightCacheDaemon(
            case.model,
            tp_size=1,
            extra_args=[*case.daemon_args, "--weight-cache-seed", source_sock],
            env_extra=mirror_env,
        ) as mirror:
            mirror.wait_until_ready()
            _daemon_socket(mirror)
            _daemon_socket(mirror, is_draft=True)
            expected_copies = 2
            transfers = re.findall(
                r"Mirrored .* in (\d+) storage\(s\) over peer_ipc in ([\d.]+)s",
                mirror.logs,
            )
            assert len(transfers) == expected_copies, mirror.logs
            assert all(int(storages) > 1 for storages, _ in transfers)
            assert all(float(seconds) < 10.0 for _, seconds in transfers)

            payload = _exercise_lease_shutdown(source, source_sock, "peer_ipc")
            assert payload["seed"]["source_device_index"] == 0
            source_uuid = payload["seed"]["source_gpu_uuid"]
            assert source_uuid == current_platform.get_device_uuid(1)
            assert source_uuid != current_platform.get_device_uuid(0)

            mirror_outputs = generate(
                vllm_runner, case, mirror.socket_dir, fallback=False
            )

    assert mirror_outputs == baseline_outputs


@create_new_process_for_each_test()
@pytest.mark.distributed(num_gpus=2)
@pytest.mark.skipif(
    not has_mooncake(),
    reason="Cross-host weight seeding requires Mooncake TransferEngine",
)
def test_d2d_weight_seeding_cross_host(vllm_runner, monkeypatch):
    """Hold a remote-copy lease through graceful source shutdown.

    Both daemons run on this host, but the exchange uses the token-authenticated
    TCP listener exactly as a cross-host seed would. The source uses GPU 0 and
    the mirror and engines use GPU 1. A non-empty per-quant backend tuple must
    survive the JSON fingerprint round trip. The data plane uses TCP so the
    test does not require RDMA hardware or GPUDirect support.
    """
    monkeypatch.setenv("MC_FORCE_TCP", "1")
    _wait_for_previous_engines()
    _set_visible_devices(monkeypatch, "1")

    kernel_config = {"linear_backend_per_quant": {"fp8": "cutlass"}}
    engine_case = replace(
        QWEN_CASE,
        llm_kwargs={**QWEN_CASE.llm_kwargs, "kernel_config": kernel_config},
    )
    baseline_outputs = generate(vllm_runner, engine_case, None, fallback=True)
    assert all(text for _, texts in baseline_outputs for text in texts)

    token = "d2d-rdma-test-token"
    base_port = get_open_port()
    kernel_args = ["--kernel-config", json.dumps(kernel_config)]
    with WeightCacheDaemon(
        QWEN_CASE.model,
        tp_size=1,
        extra_args=[
            *QWEN_CASE.daemon_args,
            *kernel_args,
            "--seed-listen-host",
            "127.0.0.1",
            "--seed-listen-port",
            str(base_port),
            "--seed-token",
            token,
        ],
        env_extra=_visibility_env("0"),
    ) as source:
        source.wait_until_ready()
        with WeightCacheDaemon(
            QWEN_CASE.model,
            tp_size=1,
            extra_args=[
                *QWEN_CASE.daemon_args,
                *kernel_args,
                "--weight-cache-seed",
                f"127.0.0.1:{base_port}",
                "--seed-token",
                token,
            ],
            env_extra=_visibility_env("1"),
        ) as mirror:
            mirror.wait_until_ready()
            transfers = re.findall(
                r"Mirrored .* in (\d+) storage\(s\) over \w+ in ([\d.]+)s",
                mirror.logs,
            )
            assert len(transfers) == 1, mirror.logs
            assert int(transfers[0][0]) > 1
            # Remote copies are latency-dominated; bound stalls, not bandwidth.
            assert float(transfers[0][1]) < 30.0, transfers

            _exercise_lease_shutdown(
                source, ("127.0.0.1", base_port), "mooncake", token
            )
            mirror_outputs = generate(
                vllm_runner, engine_case, mirror.socket_dir, fallback=False
            )

    assert mirror_outputs == baseline_outputs


@contextmanager
def _capture_fds(log_path: Path):
    sys.stdout.flush()
    sys.stderr.flush()
    saved = (os.dup(1), os.dup(2))
    try:
        with log_path.open("wb") as log_file:
            os.dup2(log_file.fileno(), 1)
            os.dup2(log_file.fileno(), 2)
            yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        os.close(saved[0])
        os.close(saved[1])


@pytest.mark.distributed(num_gpus=2)
@pytest.mark.skipif(not has_mooncake(), reason="Requires Mooncake TransferEngine")
@pytest.mark.parametrize(
    "case",
    [QWEN_CASE, K3_CASE, DSV41_CASE],
    ids=["qwen3.5", "kimi-k3", "deepseek-v4.1"],
)
@create_new_process_for_each_test()
def test_engine_model_share_e2e(vllm_runner, monkeypatch, tmp_path, case: ModelCase):
    """Copy post-processed weights from a live serving engine over Mooncake."""
    if case in (
        K3_CASE,
        DSV41_CASE,
    ) and not current_platform.is_device_capability_family(100):
        pytest.skip(f"{case.model} model share requires an SM100 MXFP4 backend")

    monkeypatch.setenv("MC_FORCE_TCP", "1")
    monkeypatch.setenv("VLLM_HOST_IP", "127.0.0.1")
    monkeypatch.delenv("FLASHINFER_CUBIN_DIR", raising=False)
    _wait_for_previous_engines()
    _set_visible_devices(monkeypatch, "1")

    is_dummy = "--load-format" in case.daemon_args
    token_file = tmp_path / "seed.token"
    token_file.write_text("e2e-model-share-token\n", encoding="utf-8")
    port = get_open_port()
    max_model_len = case.llm_kwargs.get("max_model_len", 1024)
    serve_args = [
        "--max-model-len",
        str(max_model_len),
        "--max-num-batched-tokens",
        str(max_model_len),
        "--max-num-seqs",
        "1",
        "--compilation-config",
        '{"cudagraph_capture_sizes": [4]}',
        "--gpu-memory-utilization",
        "0.3",
        "--disable-flashinfer-autotune",
        "--model-share-config.port",
        str(port),
        "--model-share-config.token_file",
        str(token_file),
        "--model-share-config.warmup_cache_stores",
        "mooncake",
        *case.daemon_args,
    ]
    sampling_params = SamplingParams(temperature=0, max_tokens=16, ignore_eos=True)

    def _run(peer_port: int | None, fallback: bool) -> list:
        extra: dict[str, Any] = (
            {"load_format": "dummy"}
            if peer_port is None
            else {
                "model_share_config": {
                    "peers": f"127.0.0.1:{peer_port}",
                    "token_file": str(token_file),
                    "export": False,
                    "fallback": fallback,
                    **({} if fallback else {"warmup_cache_stores": ["mooncake"]}),
                }
            }
        )
        with vllm_runner(
            case.model,
            **{
                "block_size": None,
                **case.llm_kwargs,
                "enforce_eager": False,
                "max_model_len": max_model_len,
                "max_num_batched_tokens": max_model_len,
            },
            max_num_seqs=1,
            enable_flashinfer_autotune=False,
            **extra,
        ) as llm:
            return llm.generate(case.prompts, sampling_params, images=case.images)

    src_ws, dst_ws = tmp_path / "src_ws", tmp_path / "dst_ws"
    src_autotune, dst_autotune = tmp_path / "src_autotune", tmp_path / "dst_autotune"
    log_path = tmp_path / "model_share.log"
    with MooncakeCluster(
        tmp_path, monkeypatch, local_buffer_size="512MB", segment_size="2GB"
    ):
        env = {
            **_visibility_env("0"),
            "MC_FORCE_TCP": "1",
            "MOONCAKE_CONFIG_PATH": os.environ["MOONCAKE_CONFIG_PATH"],
            "FLASHINFER_WORKSPACE_BASE": str(src_ws),
            "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR": str(src_autotune),
        }
        with (
            _capture_fds(log_path),
            RemoteOpenAIServer(
                case.model, serve_args, env_dict=env, max_wait_seconds=600
            ),
        ):
            src_ws_files = {
                f for f in _cache_files(src_ws) if not f.endswith((".lock", ".tmp"))
            }
            if case is K3_CASE:
                assert src_ws_files
            monkeypatch.setenv("FLASHINFER_WORKSPACE_BASE", str(dst_ws))
            monkeypatch.setenv("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", str(dst_autotune))
            peer_outputs = _run(port, fallback=False)

        logs = log_path.read_text(errors="replace")
        if src_ws_files:
            assert "Published the compile cache" in logs
            assert "Adopted the compile cache from a shared store" in logs
            assert src_ws_files <= _cache_files(dst_ws)

    monkeypatch.setenv("FLASHINFER_WORKSPACE_BASE", str(tmp_path / "fallback_ws"))
    monkeypatch.setenv(
        "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path / "fallback_autotune")
    )
    fallback_outputs = _run(None if is_dummy else get_open_port(), fallback=True)
    assert all(text for _, texts in fallback_outputs for text in texts)
    assert peer_outputs == fallback_outputs


def _oversized_compile_cache(tmp_path: Path) -> Path:
    """A sparse cubin directory one byte over the compiled-cache bundle limit."""
    from vllm.preload.warmup_cache.common import BUNDLE_LIMIT

    cache_dir = tmp_path / "cubins"
    cache_dir.mkdir()
    with (cache_dir / "oversized.cubin").open("wb") as stream:
        stream.truncate(BUNDLE_LIMIT + 1)
    return cache_dir


# Needs only one GPU; the marker selects it in the Distributed Preload step.
@create_new_process_for_each_test()
@pytest.mark.distributed(num_gpus=1)
def test_preload_survives_oversized_compile_cache(vllm_runner, tmp_path):
    """A source daemon without a shared store never scans its compiled cache,
    so an oversized one cannot stop it from serving weights."""
    from vllm.preload.transport import SeedConfig, SeedTransport

    seed_port = get_open_port()
    case = ModelCase(
        model="Qwen/Qwen3-0.6B",
        prompts=["The capital of France is", "Hello, my name is"],
        llm_kwargs=dict(
            enforce_eager=True,
            max_model_len=512,
            max_num_batched_tokens=512,
            gpu_memory_utilization=0.3,
            kv_cache_memory_bytes=128 << 20,
            attention_config={"backend": "TRITON_ATTN"},
            enable_flashinfer_autotune=False,
        ),
    )
    with WeightCacheDaemon(
        case.model,
        tp_size=1,
        extra_args=[
            "--disable-flashinfer-autotune",
            "--attention-backend",
            "TRITON_ATTN",
            "--max-model-len",
            "512",
            "--seed-listen-host",
            "127.0.0.1",
            "--seed-listen-port",
            str(seed_port),
            "--seed-token",
            "test-token",
        ],
        env_extra={
            "FLASHINFER_CUBIN_DIR": str(_oversized_compile_cache(tmp_path)),
            "FLASHINFER_WORKSPACE_BASE": str(tmp_path / "workspace"),
        },
    ) as daemon:
        daemon.wait_until_ready(timeout_s=180)
        assert "Cannot publish compile cache" not in daemon.logs
        transport = SeedTransport(
            seed_config=SeedConfig(source=("127.0.0.1", seed_port), token="test-token")
        )
        assert transport.request({"kind": "compile_cache", "version": 1}) == {
            "status": "miss"
        }
        outputs = generate(vllm_runner, case, daemon.socket_dir, fallback=False)
        assert all(text for _, texts in outputs for text in texts)


def test_compile_cache_bundle_round_trip(tmp_path):
    from vllm.preload.warmup_cache.common import _bundle, _install

    source = tmp_path / "source"
    target = tmp_path / "target"
    (source / "nested").mkdir(parents=True)
    (source / "nested" / "kernel.cubin").write_bytes(b"compiled-kernel")
    (source / "nested" / "tmp.pid_1_x").mkdir()
    (source / "nested" / "tmp.pid_1_x" / "kernel.cubin").write_bytes(b"partial")
    bundle = _bundle({"flashinfer-cubins": source})
    assert bundle is not None

    _install(bundle, {"flashinfer-cubins": target})

    assert (target / "nested" / "kernel.cubin").read_bytes() == b"compiled-kernel"
    assert not (target / "nested" / "tmp.pid_1_x").exists()


def test_compile_cache_install_relocates_triton_groups(tmp_path):
    from vllm.preload.warmup_cache.common import _bundle, _install

    source, target = tmp_path / "source", tmp_path / "target"
    (source / "hash").mkdir(parents=True)
    kernel = source / "hash" / "kernel.hsaco"
    kernel.write_bytes(b"compiled-kernel")
    group = {"child_paths": {"kernel.hsaco": str(kernel)}}
    (source / "hash" / "__grp__kernel.json").write_text(json.dumps(group))
    bundle = _bundle({"triton-cache": source})
    assert bundle is not None

    _install(bundle, {"triton-cache": target})

    installed = json.loads((target / "hash" / "__grp__kernel.json").read_text())
    assert installed["child_paths"] == {
        "kernel.hsaco": str(target / "hash" / "kernel.hsaco")
    }


def test_compile_cache_bundle_deduplicates_nested_roots(tmp_path):
    import io
    import tarfile

    from vllm.preload.warmup_cache.common import _bundle

    workspace = tmp_path / "workspace"
    cubins = workspace / "cubins"
    cubins.mkdir(parents=True)
    (workspace / "workspace.json").write_bytes(b"workspace")
    (cubins / "kernel.cubin").write_bytes(b"compiled-kernel")

    bundle = _bundle(
        {
            "flashinfer-cubins": cubins,
            "flashinfer-workspace": workspace,
        }
    )
    assert bundle is not None

    with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:") as archive:
        assert archive.getnames() == [
            "flashinfer-cubins/kernel.cubin",
            "flashinfer-workspace/workspace.json",
        ]


def test_compile_cache_rejects_path_traversal():
    from vllm.preload.warmup_cache.common import _safe_path

    with pytest.raises(ValueError, match="unsafe cache path"):
        _safe_path("../escape")


def test_compile_cache_payload_rejects_oversized_bundle():
    from vllm.preload.warmup_cache.common import BUNDLE_LIMIT
    from vllm.preload.warmup_cache.compiled import CompileArtifactWarmupCache

    payload = {
        "version": 1,
        "key": artifact_key("compile_cache", "0" * 64, "bundle.tar"),
        "bundle_size": BUNDLE_LIMIT + 1,
        "sha256": "0" * 64,
    }
    cache = CompileArtifactWarmupCache()
    with pytest.raises(ValueError, match="bundle is too large"):
        cache.validate_payload(payload)


_BUNDLE_KEY = artifact_key("compile_cache", "0" * 64, "bundle.tar")


def _set_compile_cache_dir(monkeypatch, path: Path) -> None:
    """Make `path` the only compiled-cache root, whatever the job exports."""
    monkeypatch.setenv("FLASHINFER_CUBIN_DIR", str(path))
    monkeypatch.delenv("FLASHINFER_WORKSPACE_BASE", raising=False)
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)


class _MemoryArtifactStore:
    name = "memory"

    def __init__(self):
        self.artifacts: dict[str, bytes] = {}

    def get(self, key: str) -> bytes | None:
        return self.artifacts.get(key)

    def put(self, key: str, data: bytes) -> bool:
        """First writer wins, as in `MooncakeArtifactStore`."""
        if key in self.artifacts:
            return False
        self.artifacts[key] = data
        return True


def test_compile_cache_shared_store_round_trip(tmp_path, monkeypatch):
    """A target installs the exact bundle its source published to the store."""
    from vllm.preload.artifact_store import STORE_BACKENDS
    from vllm.preload.warmup_cache.compiled import CompileArtifactWarmupCache

    store = _MemoryArtifactStore()
    monkeypatch.setitem(STORE_BACKENDS, store.name, lambda: store)
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    (source_dir / "kernel.cubin").write_bytes(b"compiled-kernel")
    _set_compile_cache_dir(monkeypatch, source_dir)
    source = CompileArtifactWarmupCache(store_names=[store.name])
    source.prepare(_BUNDLE_KEY)
    payload = source.resolve({"version": 1})
    assert payload is not None
    assert payload["key"] == _BUNDLE_KEY
    assert payload["bundle_size"] == len(store.get(_BUNDLE_KEY))

    target_dir = tmp_path / "target"
    _set_compile_cache_dir(monkeypatch, target_dir)
    target = CompileArtifactWarmupCache(store_names=[store.name])
    target.install(None, target.validate_payload(payload))
    assert (target_dir / "kernel.cubin").read_bytes() == b"compiled-kernel"


def test_compile_cache_store_adoption_needs_no_source(tmp_path, monkeypatch):
    """A cache installs the bundle a shared store holds under its key without
    a source's descriptor, and can then serve that bundle to D2D targets."""
    from vllm.preload.artifact_store import STORE_BACKENDS
    from vllm.preload.warmup_cache.compiled import CompileArtifactWarmupCache

    store = _MemoryArtifactStore()
    monkeypatch.setitem(STORE_BACKENDS, store.name, lambda: store)
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    (source_dir / "kernel.cubin").write_bytes(b"compiled-kernel")
    _set_compile_cache_dir(monkeypatch, source_dir)
    source = CompileArtifactWarmupCache(store_names=[store.name])
    source.prepare(_BUNDLE_KEY)

    target_dir = tmp_path / "target"
    _set_compile_cache_dir(monkeypatch, target_dir)
    target = CompileArtifactWarmupCache(store_names=[store.name])
    other_key = artifact_key("compile_cache", "1" * 64, "bundle.tar")
    assert not target.adopt_from_stores(other_key)
    assert target.resolve({"version": 1}) is None
    assert target.adopt_from_stores(_BUNDLE_KEY)
    assert (target_dir / "kernel.cubin").read_bytes() == b"compiled-kernel"
    assert target.resolve({"version": 1}) == source.resolve({"version": 1})


def test_compile_cache_resolve_without_stores_is_a_miss(tmp_path, monkeypatch):
    """Without a shared store the source skips the scan, so even an oversized
    cache cannot fail its startup."""
    from vllm.preload.warmup_cache.compiled import CompileArtifactWarmupCache

    _set_compile_cache_dir(monkeypatch, _oversized_compile_cache(tmp_path))
    source = CompileArtifactWarmupCache()
    source.prepare(_BUNDLE_KEY)
    assert source.resolve({"version": 1}) is None


@pytest.mark.parametrize("failure", ["oversized", "put"])
def test_compile_cache_publish_failure_is_a_miss(tmp_path, monkeypatch, failure):
    """A bundle the source cannot collect or publish is a miss, not a startup
    error."""
    from vllm.preload.artifact_store import STORE_BACKENDS, DiskArtifactStore
    from vllm.preload.warmup_cache.compiled import CompileArtifactWarmupCache

    store_root = tmp_path / "store"
    if failure == "oversized":
        cache_dir = _oversized_compile_cache(tmp_path)
    else:
        cache_dir = tmp_path / "cubins"
        cache_dir.mkdir()
        (cache_dir / "kernel.cubin").write_bytes(b"compiled-kernel")
        # A file where the store expects its root directory fails every put.
        store_root.touch()
    monkeypatch.setitem(
        STORE_BACKENDS, "disk", lambda: DiskArtifactStore("compile_cache", store_root)
    )
    _set_compile_cache_dir(monkeypatch, cache_dir)
    source = CompileArtifactWarmupCache(store_names=["disk"])
    source.prepare(_BUNDLE_KEY)
    assert source.resolve({"version": 1}) is None


def test_compile_cache_losing_the_publish_is_a_miss(tmp_path, monkeypatch):
    """A store keeps its first writer, so a daemon whose bundle it refuses
    answers D2D targets with a miss instead of an unmatchable checksum."""
    from vllm.preload.artifact_store import STORE_BACKENDS
    from vllm.preload.warmup_cache.compiled import CompileArtifactWarmupCache

    store = _MemoryArtifactStore()
    monkeypatch.setitem(STORE_BACKENDS, store.name, lambda: store)
    winner_dir = tmp_path / "winner"
    winner_dir.mkdir()
    (winner_dir / "kernel.cubin").write_bytes(b"compiled-kernel")
    _set_compile_cache_dir(monkeypatch, winner_dir)
    CompileArtifactWarmupCache(store_names=[store.name]).prepare(_BUNDLE_KEY)
    published = store.get(_BUNDLE_KEY)

    loser_dir = tmp_path / "loser"
    loser_dir.mkdir()
    (loser_dir / "kernel.cubin").write_bytes(b"other-kernel")
    _set_compile_cache_dir(monkeypatch, loser_dir)
    loser = CompileArtifactWarmupCache(store_names=[store.name])
    loser.prepare(_BUNDLE_KEY)
    assert loser.resolve({"version": 1}) is None
    assert store.get(_BUNDLE_KEY) == published


@pytest.mark.parametrize("failure", ["miss", "digest"])
def test_compile_cache_store_failures_propagate(tmp_path, monkeypatch, failure):
    """Store misses and corrupt bundles must reach the caller for fallback."""
    from vllm.preload.artifact_store import STORE_BACKENDS
    from vllm.preload.warmup_cache.compiled import CompileArtifactWarmupCache

    store = _MemoryArtifactStore()
    monkeypatch.setitem(STORE_BACKENDS, store.name, lambda: store)
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    (source_dir / "kernel.cubin").write_bytes(b"compiled-kernel")
    _set_compile_cache_dir(monkeypatch, source_dir)
    source = CompileArtifactWarmupCache(store_names=[store.name])
    source.prepare(_BUNDLE_KEY)
    payload = source.resolve({"version": 1})
    assert payload is not None
    if failure == "miss":
        store.artifacts.clear()
    else:
        bundle = bytearray(store.get(payload["key"]))
        bundle[0] ^= 1
        store.artifacts[payload["key"]] = bytes(bundle)

    target_dir = tmp_path / "target"
    _set_compile_cache_dir(monkeypatch, target_dir)
    target = CompileArtifactWarmupCache(store_names=[store.name])
    with pytest.raises((RuntimeError, ValueError)):
        target.install(None, target.validate_payload(payload))
    assert not (target_dir / "kernel.cubin").exists()


def _wait_for_mooncake_store(timeout_s: float) -> None:
    """Probe a MooncakeArtifactStore in a child process until its segment mounts."""
    from vllm.preload.artifact_store import MooncakeArtifactStore

    store = MooncakeArtifactStore()
    deadline = time.monotonic() + timeout_s
    while True:
        store.put("vllm-warmup-cache/probe", b"ok")
        if store.get("vllm-warmup-cache/probe") == b"ok":
            return
        if time.monotonic() > deadline:
            raise TimeoutError("mooncake store is not ready")
        time.sleep(0.5)


def _mooncake_peer(key: str, payload: bytes, mode: str) -> None:
    """Second-process body: put/get through a real MooncakeArtifactStore."""
    from vllm.preload.artifact_store import MooncakeArtifactStore

    store = MooncakeArtifactStore()
    if mode == "put":
        store.put(key, payload)
    assert store.get(key) == payload, f"peer {mode} mismatch"


class MooncakeCluster:
    """A real mooncake master plus a standalone-store segment owner."""

    def __init__(
        self,
        tmp_path,
        monkeypatch,
        local_buffer_size: str = "16MB",
        segment_size: str = "256MB",
    ):
        self._tmp_path = tmp_path
        self._monkeypatch = monkeypatch
        # Kilobyte-sized JSON artifacts need no more than the defaults; a
        # caller publishing compiled bundles asks for room to hold one.
        self._local_buffer_size = local_buffer_size
        self._segment_size = segment_size
        self._procs: list[subprocess.Popen] = []
        self._log_chunks: list[str] = []

    def _binary(self, name: str) -> str:
        path = shutil.which(name)
        if path is not None:
            return path
        try:
            import mooncake
        except ImportError:
            pytest.skip("mooncake is not installed")
        candidate = Path(mooncake.__file__).parent / name
        if not candidate.exists():
            pytest.skip(f"the {name} binary is not available")
        return str(candidate)

    def __enter__(self) -> "MooncakeCluster":
        self.master_port = get_open_port()
        self.master_addr = f"127.0.0.1:{self.master_port}"
        self._start(
            [
                self._binary("mooncake_master"),
                "-port",
                str(self.master_port),
                "-metrics_port",
                str(get_open_port()),
            ]
        )
        deadline = time.monotonic() + 30
        while True:
            try:
                socket.create_connection(("127.0.0.1", self.master_port), timeout=1)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        f"mooncake_master did not start:\n{self.logs}"
                    ) from None
                time.sleep(0.2)

        config = {
            "metadata_server": "P2PHANDSHAKE",
            "master_server_address": self.master_addr,
            "protocol": "tcp",
            "mode": "standalone-store",
            "global_segment_size": 0,
            "local_buffer_size": self._local_buffer_size,
        }
        config_path = self._tmp_path / "mooncake.json"
        config_path.write_text(json.dumps(config))
        self._monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(config_path))
        self._monkeypatch.setenv(
            "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", str(self._tmp_path / "disk_cache")
        )
        self._start(
            [
                self._binary("mooncake_client"),
                "-port",
                str(get_open_port()),
                "-master_server_address",
                self.master_addr,
                "-metadata_server",
                "P2PHANDSHAKE",
                "-protocol",
                "tcp",
                "-global_segment_size",
                self._segment_size,
            ]
        )

        # Probe in a spawned child so Mooncake never initializes in the parent.
        proc = multiprocessing.get_context("spawn").Process(
            target=_wait_for_mooncake_store, args=(60.0,)
        )
        proc.start()
        proc.join(timeout=70.0)
        if proc.is_alive():
            proc.kill()
            raise RuntimeError(f"mooncake store probe timed out:\n{self.logs}")
        if proc.exitcode != 0:
            raise RuntimeError(f"mooncake store is not ready:\n{self.logs}")
        return self

    def __exit__(self, *exc_info) -> None:
        for proc in reversed(self._procs):
            proc.terminate()
        for proc in self._procs:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    @property
    def logs(self) -> str:
        return "".join(self._log_chunks)

    def _start(self, cmd: list[str]) -> None:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        self._procs.append(proc)
        threading.Thread(target=self._drain, args=(proc,), daemon=True).start()

    def _drain(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            self._log_chunks.append(line)

    def run_peer(self, key: str, payload: bytes, mode: str) -> None:
        """Drive a second MooncakeArtifactStore in a separate process."""
        proc = multiprocessing.get_context("spawn").Process(
            target=_mooncake_peer, args=(key, payload, mode)
        )
        proc.start()
        proc.join(timeout=180)
        if proc.is_alive():
            proc.kill()
            raise TimeoutError(f"peer {mode} timed out:\n{self.logs}")
        assert proc.exitcode == 0, f"peer {mode} failed (see captured stderr)"


def test_mooncake_store_cross_process_e2e(tmp_path, monkeypatch):
    """A real Mooncake cluster shares warmup artifacts across cache instances."""
    from vllm.preload.warmup_cache.compiled import CompileArtifactWarmupCache

    with MooncakeCluster(tmp_path, monkeypatch) as cluster:
        kind = FlashInferWarmupCache(store_names=["mooncake"])
        filename = "autotune_configs_dp0_rank0.json"
        params = {"config_hash": "9" * 64, "dp_rank": 0, "rank": 0}
        monkeypatch.setattr(kind, "request_params", lambda _: params)

        # This process publishes; a second process reads it from the store.
        table = {"records": {"op": {"shape": 1}}}
        table_bytes = json.dumps(table).encode()
        key = artifact_key("flashinfer_autotune", params["config_hash"], filename)
        kind.install(None, {filename: table})
        kind._publish_autotune_table(key)
        cluster.run_peer(key, table_bytes, "get")

        # A second process publishes; resolve falls through disk to the store.
        peer_table = {"records": {"op": {"shape": "peer"}}}
        peer_bytes = json.dumps(peer_table).encode()
        peer_key = artifact_key("flashinfer_autotune", "8" * 64, filename)
        cluster.run_peer(peer_key, peer_bytes, "put")
        assert kind.resolve(_warmup_cache_request("8" * 64)) == {filename: peer_table}

        source_dir = tmp_path / "compiled_source"
        source_dir.mkdir()
        (source_dir / "kernel.cubin").write_bytes(b"compiled-kernel")
        _set_compile_cache_dir(monkeypatch, source_dir)
        source = CompileArtifactWarmupCache(store_names=["mooncake"])
        source.prepare(_BUNDLE_KEY)
        payload = source.resolve({"version": 1})
        assert payload is not None

        target_dir = tmp_path / "compiled_target"
        _set_compile_cache_dir(monkeypatch, target_dir)
        target = CompileArtifactWarmupCache(store_names=["mooncake"])
        target.install(None, target.validate_payload(payload))
        assert (target_dir / "kernel.cubin").read_bytes() == b"compiled-kernel"


class _ReloadToyModel(torch.nn.Module):
    """Minimal model covering tied weights, buffers, quant hook, and disk load."""

    def __init__(self, device: torch.device, fill_value: float) -> None:
        from vllm.model_executor.layers.quantization.base_config import (
            QuantizeMethodBase,
        )
        from vllm.model_executor.utils import is_weights_pre_processed

        super().__init__()
        self.quant_hook_pre_processed: list[bool] = []
        self.embed = torch.nn.Parameter(
            torch.full((3, 4), fill_value, dtype=torch.float32, device=device)
        )
        self.proj = torch.nn.Parameter(
            torch.full((2, 4), fill_value + 1.0, dtype=torch.float32, device=device)
        )
        self.lm_head = self.embed
        self.sub = torch.nn.Linear(2, 2, bias=False, device=device)
        self.sub.weight.data.fill_(fill_value + 2.0)
        self.register_buffer(
            "scale",
            torch.full((4,), fill_value + 3.0, dtype=torch.float32, device=device),
        )
        self.register_buffer(
            "host_meta",
            torch.tensor([int(fill_value)], dtype=torch.int64, device="cpu"),
        )
        self.register_buffer(
            "empty", torch.empty(0, dtype=torch.float32, device=device)
        )

        owner = self

        class _QuantMethod(QuantizeMethodBase):
            supports_pre_processed_weights = True

            def create_weights(self, layer, *args, **kwargs):
                pass

            def apply(self, layer, *args, **kwargs):
                return args[0]

            def process_weights_after_loading(self, layer):
                owner.quant_hook_pre_processed.append(is_weights_pre_processed())

        self.quant_method = _QuantMethod()

    def load_weights(self, weights):
        from vllm.model_executor.model_loader.weight_utils import default_weight_loader

        params = dict(self.named_parameters())
        loaded = set()
        for name, tensor in weights:
            if name in params:
                param = params[name]
                getattr(param, "weight_loader", default_weight_loader)(param, tensor)
                loaded.add(name)
        return loaded


def _make_memory_mover():
    from vllm.preload.ipc_backends.base import record_bytes
    from vllm.preload.weight_seed.core import MOONCAKE_BACKEND, WeightMover

    class _MemoryMover(WeightMover):
        name = MOONCAKE_BACKEND

        def __init__(self) -> None:
            self.source_bytes: list[torch.Tensor] = []
            self.copy_calls = 0

        def prepare_seed(self, storages):
            self.source_bytes = [
                record_bytes(rec, rec.storage.nbytes() - rec.byte_offset).clone()
                for rec in storages
            ]
            return {"backend": self.name}

        def copy_into(self, storages, seed, buffers):
            self.copy_calls += 1
            for src, buf in zip(self.source_bytes, buffers, strict=True):
                if buf.nbytes:
                    buf.copy_(src[: buf.nbytes])

    return _MemoryMover()


def _live_map(model: torch.nn.Module) -> tuple[dict[str, torch.Tensor], set[str]]:
    from vllm.preload.utils import collect_tensors

    tensors, kinds, aliases = collect_tensors(model)
    live = dict(tensors)
    params = {n for n, k in kinds.items() if k != "buffer"}
    for alias_name, canon_name in aliases.items():
        live[alias_name] = tensors[canon_name]
        if canon_name in params:
            params.add(alias_name)
    return live, params


def test_fill_into_in_place_and_validation():
    """Verify in-place fill preserves VAs and rejects mismatches pre-write."""
    from vllm.preload.ipc_backends.base import StorageRecord
    from vllm.preload.utils import collect_tensors
    from vllm.preload.weight_seed.inplace import fill_into
    from vllm.preload.weight_seed.utils import build_manifest

    device = torch.device(current_platform.device_type, 0)
    src = _ReloadToyModel(device, fill_value=7.0)
    dst = _ReloadToyModel(device, fill_value=0.0)
    dst_live, dst_params = _live_map(dst)
    orig_ptrs = {n: t.data_ptr() for n, t in dst_live.items()}

    tensors, kinds, aliases = collect_tensors(src)
    manifest, storages = build_manifest(tensors, kinds)
    mover = _make_memory_mover()
    seed = mover.prepare_seed([StorageRecord(s, s) for s in storages])

    copied = fill_into(
        mover,
        manifest,
        seed,
        dst_live,
        device,
        required_names=dst_params,
        aliases=aliases,
    )
    assert copied == sum(1 for s in storages if s.nbytes())
    assert mover.copy_calls == 1
    assert dst.lm_head is dst.embed
    src_live, _ = _live_map(src)
    for name, expected in src_live.items():
        assert torch.equal(dst_live[name], expected)
        assert dst_live[name].data_ptr() == orig_ptrs[name]

    # Pre-write validation failures must raise without mutating target tensors.
    snap = dst.embed.clone()
    bad_shape = {
        **manifest,
        "tensors": {
            **manifest["tensors"],
            "embed": {**manifest["tensors"]["embed"], "shape": [4, 3]},
        },
    }
    with pytest.raises(RuntimeError, match="layout mismatch"):
        fill_into(
            mover,
            bad_shape,
            seed,
            dst_live,
            device,
            required_names=dst_params,
            aliases=aliases,
        )

    missing_param = {
        **manifest,
        "tensors": {k: v for k, v in manifest["tensors"].items() if k != "proj"},
    }
    with pytest.raises(RuntimeError, match="missing 1 required tensor"):
        fill_into(
            mover,
            missing_param,
            seed,
            dst_live,
            device,
            required_names=dst_params,
            aliases=aliases,
        )

    untied = _ReloadToyModel(device, fill_value=0.0)
    untied.lm_head = torch.nn.Parameter(untied.embed.clone())
    untied_live, untied_params = _live_map(untied)
    with pytest.raises(RuntimeError, match="does not share storage"):
        fill_into(
            mover,
            manifest,
            seed,
            untied_live,
            device,
            required_names=untied_params,
            aliases=aliases,
        )

    # Storage-size mismatch (e.g. packed target slab) must fail pre-write.
    slab = torch.zeros(20, dtype=torch.float32, device=device)
    packed_live = {
        **dst_live,
        "embed": slab[:12].view(3, 4),
        "lm_head": slab[:12].view(3, 4),
    }
    with pytest.raises(RuntimeError, match="storage size mismatch"):
        fill_into(
            mover,
            manifest,
            seed,
            packed_live,
            device,
            required_names=dst_params,
            aliases=aliases,
        )
    assert torch.equal(dst.embed, snap)


def test_mooncake_copy_into_unregister_and_retention(monkeypatch):
    """Mooncake copy_into cleans up MRs on read failure and retains only on
    registration failure or failed unregistration."""
    from vllm.preload.weight_seed import mooncake as mooncake_mod
    from vllm.preload.weight_seed.mooncake import MooncakeMover

    buf = torch.zeros(16, dtype=torch.uint8)
    storages = [{"nbytes": 16, "device": "cpu"}]
    seed = {"backend": "mooncake", "session": "peer:1", "regions": [[4096, 16]]}

    class _FakeEngine:
        def __init__(self, reg_ret: int, read_ret: int, unreg_ret: int) -> None:
            self.reg_ret = reg_ret
            self.read_ret = read_ret
            self.unreg_ret = unreg_ret
            self.unreg_calls = 0

        def batch_register_memory(self, pointers, lengths):
            return self.reg_ret

        def batch_transfer_sync_read(self, session, local, remote, lengths):
            return self.read_ret

        def batch_unregister_memory(self, pointers):
            self.unreg_calls += 1
            return self.unreg_ret

    retained: list[tuple[object, list[torch.Tensor]]] = []
    monkeypatch.setattr(mooncake_mod, "_retained_copies", retained)

    mover = MooncakeMover()

    # Undersized remote region must fail before initializing Mooncake.
    small_seed = {"backend": "mooncake", "session": "peer:1", "regions": [[4096, 8]]}
    with pytest.raises(RuntimeError, match="smaller than target"):
        mover.copy_into(storages, small_seed, [buf])

    # Registration failure must retain buffers.
    reg_fail = _FakeEngine(reg_ret=-1, read_ret=0, unreg_ret=0)
    monkeypatch.setattr(mover, "_initialize_engine", lambda: (reg_fail, "local:1"))
    with pytest.raises(RuntimeError, match="register"):
        mover.copy_into(storages, seed, [buf])
    assert len(retained) == 1
    assert reg_fail.unreg_calls == 0

    # Sync read failure with clean unregister must release MRs without retaining.
    retained.clear()
    read_fail_clean = _FakeEngine(reg_ret=0, read_ret=-1, unreg_ret=0)
    monkeypatch.setattr(
        mover, "_initialize_engine", lambda: (read_fail_clean, "local:1")
    )
    with pytest.raises(RuntimeError, match="read failed"):
        mover.copy_into(storages, seed, [buf])
    assert read_fail_clean.unreg_calls == 1
    assert retained == []

    # Sync read failure whose best-effort unregister also fails must retain.
    read_fail_stuck = _FakeEngine(reg_ret=0, read_ret=-1, unreg_ret=-1)
    monkeypatch.setattr(
        mover, "_initialize_engine", lambda: (read_fail_stuck, "local:1")
    )
    with pytest.raises(RuntimeError, match="read failed"):
        mover.copy_into(storages, seed, [buf])
    assert read_fail_stuck.unreg_calls == 1
    assert len(retained) == 1


def test_model_share_reload_weights_and_loader_fallback(monkeypatch, tmp_path):
    """Exercise `ModelShareLoader.reload_model` through real `SeedTransport`.

    Covers frozen `WeightCacheKey` reuse across post-load config mutation and
    peer updates, LoRA unwrap/rewrap, quantized post-load hooks, exporting
    guards (including `fallback=True`), lease cleanup on failure, post-copy
    ack warning, cold-load fallback buffer release, and real disk fallback.
    """
    import weakref

    from safetensors.torch import save_file

    from tests.config_utils import create_test_vllm_config
    from tests.single_rank_group import SingleRankGroup, override_parallel_groups
    from vllm.config import (
        LoadConfig,
        ModelConfig,
        ModelShareConfig,
        VllmConfig,
        replace,
    )
    from vllm.lora.layers import BaseLayerWithLoRA
    from vllm.model_executor.model_loader import get_model_loader
    from vllm.model_executor.model_loader.base_loader import get_bound_model_loader
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
    from vllm.model_executor.model_loader.reload.inplace import reload_weights
    from vllm.model_executor.model_loader.reload.layerwise import (
        record_metadata_for_reloading,
        reset_layerwise_reload_state,
    )
    from vllm.model_executor.model_loader.utils import _register_processed_tensors
    from vllm.model_executor.utils import runtime_scratch_device
    from vllm.preload import model_share as model_share_mod
    from vllm.preload.model_share import ModelShareEngine
    from vllm.preload.transport import SeedConfig, SeedTransport
    from vllm.preload.utils import collect_tensors
    from vllm.preload.weight_seed.utils import build_manifest

    device = torch.device(current_platform.device_type, 0)
    src_model = _ReloadToyModel(device, fill_value=5.0)
    dst_model = _ReloadToyModel(device, fill_value=0.0)

    mover = _make_memory_mover()
    monkeypatch.setattr(model_share_mod, "get_mover", lambda _name: mover)
    monkeypatch.setattr(
        "vllm.preload.weight_seed.seed.get_mover", lambda _name, **_: mover
    )

    port = get_open_port()
    token = "reload-unit-secret"
    src_cfg = create_test_vllm_config(
        model_config_kwargs={"enable_sleep_mode": False},
        model_share_config=ModelShareConfig(port=port, token=token, export=True),
    )
    dst_cfg = create_test_vllm_config(
        model_config_kwargs={"enable_sleep_mode": True},
        load_config=LoadConfig(load_format="model_share"),
        model_share_config=ModelShareConfig(
            peers=[f"127.0.0.1:{port}"], token=token, export=False, fallback=False
        ),
    )

    with override_parallel_groups(SingleRankGroup()):
        source_engine = ModelShareEngine(
            src_cfg,
            src_cfg.model_config,
            SeedConfig(listen=("127.0.0.1", port), token=token),
            global_rank=0,
            device_index=0,
        )
        source_engine.share(src_model)
        try:
            # Exporting engine must refuse in-place reload.
            with pytest.raises(ValueError, match="exporting ModelShareEngine"):
                source_engine.reload_weights(src_model)

            # Cold-load via ModelShareLoader (binding loader + freezing pre-load
            # WeightCacheKey), then mutate cache_dtype and peers post-load to
            # verify the frozen key is preserved across peer updates.
            monkeypatch.setattr(
                "vllm.model_executor.model_loader.utils."
                "build_model_from_processed_weights",
                lambda *a, **kw: dst_model,
            )
            loader = get_model_loader(dst_cfg.load_config)
            loaded = loader.load_model(dst_cfg, dst_cfg.model_config)
            assert loaded is dst_model
            dst_cfg.cache_config.cache_dtype = "fp8"
            dst_cfg.model_share_config.peers = [
                f"127.0.0.1:{port}",
                f"127.0.0.1:{port}",
            ]
            dst_cfg.model_share_config.ranks_per_node = 1

            # Exporting config must raise before fallback even when fallback=True.
            exporting_cfg = replace(
                dst_cfg,
                model_share_config=ModelShareConfig(
                    peers=[f"127.0.0.1:{port}"],
                    token=token,
                    export=True,
                    fallback=True,
                ),
            )
            with pytest.raises(ValueError, match="exporting model_share engine"):
                reload_weights(
                    exporting_cfg, dst_model, None, None, is_checkpoint_format=True
                )

            # Wrap a child module in BaseLayerWithLoRA to verify unwrap/rewrap.
            class _ToyLoraWrapper(BaseLayerWithLoRA):
                def __init__(self, base_layer: torch.nn.Module) -> None:
                    super().__init__()
                    self.base_layer = base_layer

            orig_ptrs = (
                dst_model.embed.data_ptr(),
                dst_model.proj.data_ptr(),
                dst_model.sub.weight.data_ptr(),
            )
            dst_model.embed.data.zero_()
            dst_model.sub.weight.data.zero_()
            wrapper = _ToyLoraWrapper(dst_model.sub)
            dst_model.sub = wrapper

            reload_weights(dst_cfg, dst_model, None, None, is_checkpoint_format=True)
            assert dst_model.sub is wrapper
            assert torch.equal(dst_model.embed, src_model.embed)
            assert torch.equal(dst_model.sub.base_layer.weight, src_model.sub.weight)
            assert (
                dst_model.embed.data_ptr(),
                dst_model.proj.data_ptr(),
                dst_model.sub.base_layer.weight.data_ptr(),
            ) == orig_ptrs
            assert dst_model.quant_hook_pre_processed == [True]

            # Post-copy lease ack failure must warn and still finish hooks
            # instead of falling back to disk.
            dst_model.embed.data.zero_()
            dst_model.quant_hook_pre_processed.clear()
            unacked_transports: list[Any] = []

            def _fail_ack(transport):
                unacked_transports.append(transport)
                raise RuntimeError("peer gone")

            with monkeypatch.context() as mp:
                mp.setattr(model_share_mod, "acknowledge_lease", _fail_ack)
                reload_weights(
                    dst_cfg, dst_model, None, None, is_checkpoint_format=True
                )
            assert torch.equal(dst_model.embed, src_model.embed)
            assert dst_model.quant_hook_pre_processed == [True]
            assert len(unacked_transports) == 1
            # Release the unacknowledged lease so source shutdown stays clean.
            model_share_mod.acknowledge_lease(unacked_transports[0])

            # Layout mismatch must raise and still release the source lease.
            dst_cfg.cache_config.cache_dtype = "auto"
            bad_model = torch.nn.Module()
            bad_model.register_parameter(
                "embed",
                torch.nn.Parameter(
                    torch.zeros((4, 3), dtype=torch.float32, device=device)
                ),
            )
            with pytest.raises(RuntimeError, match="layout mismatch"):
                reload_weights(
                    dst_cfg, bad_model, None, None, is_checkpoint_format=True
                )

            # Cold-load disk fallback must run outside `except` so failed peer
            # buffers in `WeightMover.fill()`'s traceback are released before
            # `DefaultModelLoader` allocates weights, while still binding self.
            failed_buf_refs: list[weakref.ref[torch.Tensor]] = []
            buffers_alive_at_fallback: list[bool] = []
            fallback_model = torch.nn.Module()

            def _fail_copy_into(storages, seed, buffers):
                failed_buf_refs.extend(weakref.ref(b) for b in buffers if b.nbytes)
                raise RuntimeError("simulated peer copy failure")

            def _observe_fallback(self_loader, *args, **kwargs):
                buffers_alive_at_fallback.append(
                    any(ref() is not None for ref in failed_buf_refs)
                )
                return fallback_model

            load_fb_cfg = replace(
                dst_cfg,
                model_share_config=ModelShareConfig(
                    peers=[f"127.0.0.1:{port}"],
                    token=token,
                    export=False,
                    fallback=True,
                ),
            )
            load_fb_loader = get_model_loader(load_fb_cfg.load_config)
            try:
                with monkeypatch.context() as mp:
                    mp.setattr(mover, "copy_into", _fail_copy_into)
                    mp.setattr(DefaultModelLoader, "load_model", _observe_fallback)
                    assert (
                        load_fb_loader.load_model(load_fb_cfg, load_fb_cfg.model_config)
                        is fallback_model
                    )
            finally:
                model_share_mod.acknowledge_lease(
                    SeedTransport(
                        seed_config=SeedConfig(source=("127.0.0.1", port), token=token)
                    )
                )
            assert failed_buf_refs
            assert buffers_alive_at_fallback == [False]
            assert get_bound_model_loader(fallback_model) is load_fb_loader
        finally:
            source_engine.shutdown(timeout_s=0.5, raise_on_timeout=True)

        # Unreachable peer or unsupported quant with fallback=True routes to
        # real DefaultModelLoader.reload_model (forcing is_checkpoint_format=True).
        ckpt_dir = tmp_path / "ckpt"
        ckpt_dir.mkdir()
        shutil.copy2(
            Path(src_cfg.model_config.model) / "config.json",
            ckpt_dir / "config.json",
        )
        disk_embed = torch.full((3, 4), 13.0, dtype=torch.float32)
        disk_proj = torch.full((2, 4), 14.0, dtype=torch.float32)
        disk_sub = torch.full((2, 2), 15.0, dtype=torch.float32)
        save_file(
            {
                "embed": disk_embed,
                "lm_head": disk_embed.clone(),
                "proj": disk_proj,
                "sub.weight": disk_sub,
            },
            str(ckpt_dir / "model.safetensors"),
        )
        with torch.device("meta"), runtime_scratch_device(device):
            fb_model = _ReloadToyModel(torch.device("meta"), fill_value=0.0)
            record_metadata_for_reloading(fb_model)
        fb_tensors, fb_kinds, fb_aliases = collect_tensors(
            _ReloadToyModel(device, fill_value=0.0)
        )
        fb_manifest, _ = build_manifest(fb_tensors, fb_kinds)
        fb_device_tensors = {
            name: tensor
            for name, tensor in fb_tensors.items()
            if name in fb_manifest["tensors"]
        }
        _register_processed_tensors(
            fb_model, fb_device_tensors, fb_manifest, fb_aliases
        )
        reset_layerwise_reload_state(fb_model)
        fb_ptrs = (fb_model.embed.data_ptr(), fb_model.proj.data_ptr())
        fb_cfg = VllmConfig(
            model_config=ModelConfig(
                model=str(ckpt_dir),
                skip_tokenizer_init=True,
                enable_sleep_mode=True,
            ),
            load_config=LoadConfig(load_format="model_share"),
            model_share_config=ModelShareConfig(
                peers=[f"127.0.0.1:{get_open_port()}"],
                token=token,
                export=False,
                fallback=True,
            ),
        )
        # Pass is_checkpoint_format=False to verify disk fallback forces True.
        reload_weights(fb_cfg, fb_model, None, None, is_checkpoint_format=False)
        assert torch.equal(fb_model.embed.cpu(), disk_embed)
        assert torch.equal(fb_model.proj.cpu(), disk_proj)
        assert (fb_model.embed.data_ptr(), fb_model.proj.data_ptr()) == fb_ptrs

        # UnsupportedQuantForIPCError from real check_ipc_quant_support must
        # also fall back when fallback=True.
        fb_model.embed.data.zero_()
        fb_model.quant_method.supports_pre_processed_weights = False
        try:
            reload_weights(fb_cfg, fb_model, None, None, is_checkpoint_format=True)
        finally:
            fb_model.quant_method.supports_pre_processed_weights = True
        assert torch.equal(fb_model.embed.cpu(), disk_embed)


@pytest.mark.distributed(num_gpus=2)
@pytest.mark.skipif(not has_mooncake(), reason="Requires Mooncake TransferEngine")
@create_new_process_for_each_test()
def test_engine_model_share_sleep_reload_e2e(vllm_runner, monkeypatch, tmp_path):
    """Sleep(level=2) -> wake_up(weights) -> reload_weights via ModelShare.

    Preserves captured CUDA graphs and reproduces identical greedy outputs.
    """
    monkeypatch.setenv("MC_FORCE_TCP", "1")
    monkeypatch.setenv("VLLM_HOST_IP", "127.0.0.1")
    _wait_for_previous_engines()
    _set_visible_devices(monkeypatch, "1")

    case = QWEN_CASE
    token_file = tmp_path / "seed.token"
    token_file.write_text("e2e-sleep-reload-token\n", encoding="utf-8")
    port = get_open_port()
    max_model_len = case.llm_kwargs.get("max_model_len", 1024)
    serve_args = [
        "--max-model-len",
        str(max_model_len),
        "--max-num-batched-tokens",
        str(max_model_len),
        "--max-num-seqs",
        "1",
        "--compilation-config",
        '{"cudagraph_capture_sizes": [4]}',
        "--gpu-memory-utilization",
        "0.3",
        "--disable-flashinfer-autotune",
        "--model-share-config.port",
        str(port),
        "--model-share-config.token_file",
        str(token_file),
        *case.daemon_args,
    ]
    sampling_params = SamplingParams(temperature=0, max_tokens=16, ignore_eos=True)
    env = {
        **_visibility_env("0"),
        "MC_FORCE_TCP": "1",
        "VLLM_HOST_IP": "127.0.0.1",
    }
    log_path = tmp_path / "reload.log"
    with (
        _capture_fds(log_path),
        RemoteOpenAIServer(case.model, serve_args, env_dict=env, max_wait_seconds=600),
        vllm_runner(
            case.model,
            **{
                "block_size": None,
                **case.llm_kwargs,
                "enforce_eager": False,
                "compilation_config": {"cudagraph_capture_sizes": [4]},
                "max_model_len": max_model_len,
                "max_num_batched_tokens": max_model_len,
            },
            max_num_seqs=1,
            enable_flashinfer_autotune=False,
            enable_sleep_mode=True,
            model_share_config={
                "peers": f"127.0.0.1:{port}",
                "token_file": str(token_file),
                "export": False,
                "fallback": False,
            },
        ) as llm,
    ):
        before = llm.generate(case.prompts, sampling_params, images=case.images)
        llm.llm.sleep(level=2)
        llm.llm.wake_up(tags=["weights"])
        llm.collective_rpc("reload_weights")
        llm.llm.wake_up(tags=["kv_cache"])
        after = llm.generate(case.prompts, sampling_params, images=case.images)

    assert all(text for _, texts in before for text in texts)
    assert after == before
    assert "in place from peer (mooncake)" in log_path.read_text(errors="replace")
