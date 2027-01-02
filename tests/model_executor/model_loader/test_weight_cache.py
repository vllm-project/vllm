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
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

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


class WeightVaultProcess:
    """Context manager running `vllm preload` (zero-CUDA WeightVault)."""

    def __init__(self) -> None:
        # Short base path: Unix socket paths are limited to ~107 characters.
        self.socket_dir = tempfile.mkdtemp(prefix="vllm_ipc_")
        self.socket_path = os.path.join(self.socket_dir, "vllm_weight_vault.sock")
        self._log_path = os.path.join(self.socket_dir, "vault.log")
        self._log_file: Any = None
        self._proc: subprocess.Popen | None = None

    def __enter__(self) -> "WeightVaultProcess":
        self._log_file = open(self._log_path, "w")
        self._proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "vllm.entrypoints.cli.main",
                "preload",
                "--weight-cache-socket-dir",
                self.socket_dir,
            ],
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        deadline = time.monotonic() + 30.0
        while not os.path.exists(self.socket_path):
            if self._proc.poll() is not None:
                logs = Path(self._log_path).read_text(errors="replace")
                raise AssertionError(f"vllm preload exited before ready: {logs}")
            if time.monotonic() > deadline:
                raise AssertionError("Timed out waiting for WeightVault socket")
            time.sleep(0.1)
        return self

    def __exit__(self, *exc_info) -> None:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        if self._log_file is not None:
            self._log_file.close()
        shutil.rmtree(self.socket_dir, ignore_errors=True)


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

    async def run_engine(engine_args: AsyncEngineArgs, check_fn=None):
        engine = AsyncLLM.from_engine_args(engine_args)
        try:
            checked = []
            if check_fn is not None:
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

    with WeightVaultProcess() as vault:
        cold_args = replace(
            base_args,
            load_format="ipc_cache",
            model_loader_extra_config={
                "socket_dir": vault.socket_dir,
                "fallback": True,
            },
        )
        _, cold = asyncio.run(run_engine(cold_args))
        assert cold == baseline

        warm_args = replace(
            base_args,
            load_format="ipc_cache",
            model_loader_extra_config={
                "socket_dir": vault.socket_dir,
                "fallback": False,
            },
        )
        warm_inodes: list[int] = []
        for _ in range(2 if dp_shared_memory else 1):
            checked, warm = asyncio.run(run_engine(warm_args, check_offloaded))
            assert warm == baseline
            if dp_shared_memory:
                (pid0, ino0), (pid1, ino1) = checked
                assert pid0 != pid1
                assert ino0 == ino1
                warm_inodes.append(ino0)
        if dp_shared_memory:
            assert warm_inodes[0] == warm_inodes[1]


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
        outputs = llm.generate(case.prompts, sampling_params, images=case.images)
        blocks = llm.llm.llm_engine.vllm_config.cache_config.num_gpu_blocks
        assert blocks is not None and blocks > 0
        return outputs, blocks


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
        if not (has_flashinfer() and current_platform.has_device_capability(90)):
            pytest.skip("FlashInfer autotune requires FlashInfer and SM90+")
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
    """Switching from a larger incompatible vault entry must evict it before
    the worker snapshot so budget, KV cache sizing, and profiling stay exact."""
    large_model = "Qwen/Qwen3-0.6B"
    small_model = "facebook/opt-125m"
    common = dict(
        enforce_eager=True,
        gpu_memory_utilization=0.1,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        max_num_seqs=1,
        kernel_config={"enable_flashinfer_autotune": False},
    )

    def _run(model: str, load_format: str, extra: dict[str, Any]):
        with vllm_runner(
            model,
            dtype="float16",
            load_format=load_format,
            model_loader_extra_config=extra,
            **common,
        ) as llm:
            requested, kv_bytes = llm.collective_rpc(
                lambda worker: (
                    worker.requested_memory,
                    worker.available_kv_cache_memory_bytes,
                )
            )[0]
            out = llm.generate_greedy(["The capital of France is"], max_tokens=8)
            return requested, kv_bytes, out

    base_req, base_kv, base_out = _run(small_model, "auto", {})

    with WeightVaultProcess() as vault:
        # Deposit a larger model so switching to small_model exercises stale
        # eviction before init_snapshot (W_new < W_old).
        with vllm_runner(
            large_model,
            dtype="bfloat16",
            load_format="ipc_cache",
            model_loader_extra_config={
                "socket_dir": vault.socket_dir,
                "fallback": True,
            },
            **common,
        ):
            pass

        fb_req, fb_kv, fb_out = _run(
            small_model,
            "ipc_cache",
            {"socket_dir": vault.socket_dir, "fallback": True},
        )

    assert fb_req == base_req, "Disk fallback retained the external weight charge"
    assert abs(fb_kv - base_kv) < 64 << 20, (
        f"KV cache budget drifted after stale eviction: {fb_kv} vs {base_kv}"
    )
    assert fb_out == base_out


def test_ipc_cache_rejects_daemon_without_vision_tower(vllm_runner):
    """A vault entry deposited with `language_model_only=True` has no vision
    tower, so an engine serving images must reject it and load from disk."""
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
    lm_only_case = replace(
        QWEN_CASE,
        llm_kwargs={**QWEN_CASE.llm_kwargs, "language_model_only": True},
    )
    baseline_outputs, _ = generate(vllm_runner, case, None, fallback=True)
    with WeightVaultProcess() as vault:
        generate(vllm_runner, lm_only_case, vault.socket_dir, fallback=True)
        outputs, _ = generate(vllm_runner, case, vault.socket_dir, fallback=True)

    assert outputs == baseline_outputs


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
def test_ipc_cache_warm_start_dp2_ep():
    """Both DP ranks must reload their own expert shard without disk fallback."""
    import asyncio

    from tests.models.utils import check_logprobs_close
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    prompts = ("The capital of France is", "Hello, my name is")
    sampling = SamplingParams(
        temperature=0,
        max_tokens=16,
        ignore_eos=True,
        logprobs=5,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )

    async def run(socket_dir: str, *, fallback: bool):
        args = AsyncEngineArgs(
            model=DSV2_EP_CASE.model,
            data_parallel_size=2,
            data_parallel_backend="mp",
            enable_expert_parallel=True,
            dtype="bfloat16",
            enforce_eager=True,
            max_model_len=1024,
            max_num_seqs=1,
            load_format="ipc_cache",
            model_loader_extra_config={"socket_dir": socket_dir, "fallback": fallback},
        )
        engine = AsyncLLM.from_engine_args(args)

        async def generate_one(rank: int, prompt: str):
            async for out in engine.generate(
                prompt=prompt,
                sampling_params=sampling,
                request_id=str(rank),
                data_parallel_rank=rank,
            ):
                completion = out.outputs[0]
                ids = list(completion.token_ids)
                assert len(ids) == sampling.max_tokens
                assert completion.logprobs is not None
                assert len(completion.logprobs) == len(ids)
                return ids, completion.text, completion.logprobs
            raise AssertionError(f"No output from DP rank {rank}")

        try:
            return await asyncio.gather(
                *(generate_one(i, prompt) for i, prompt in enumerate(prompts))
            )
        finally:
            engine.shutdown()

    with WeightVaultProcess() as vault:
        cold = asyncio.run(run(vault.socket_dir, fallback=True))
        warm = asyncio.run(run(vault.socket_dir, fallback=False))
    wait_for_gpu_memory_to_clear(devices=[0, 1], threshold_ratio=0.2)
    check_logprobs_close(
        outputs_0_lst=cold, outputs_1_lst=warm, name_0="cold", name_1="warm"
    )


def _cache_files(root: Path, pattern: str = "*") -> set[str]:
    return {str(p.relative_to(root)) for p in root.rglob(pattern) if p.is_file()}


@create_new_process_for_each_test()
@pytest.mark.distributed(num_gpus=2)
@pytest.mark.skipif(not current_platform.is_rocm(), reason="AITER requires ROCm")
@pytest.mark.skipif(
    not has_mooncake(), reason="The warmup cache store requires Mooncake"
)
def test_mooncake_compile_cache_store_e2e_rocm(tmp_path, monkeypatch):
    """AITER kernels published to a Mooncake store let a fresh engine
    skip compiling them with no source engine online."""
    from vllm._aiter_ops import rocm_aiter_ops

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    rocm_aiter_ops.refresh_env_variables()
    monkeypatch.setenv("VLLM_HOST_IP", "127.0.0.1")
    _wait_for_previous_engines()

    kernel_config = {"enable_rocm_aiter_gemm_warmup": True}
    gen1_cache, gen2_cache = tmp_path / "gen1", tmp_path / "gen2"
    gen1_log, gen2_log = tmp_path / "rocm_gen1.log", tmp_path / "rocm_gen2.log"
    serve_args = [
        "--enforce-eager",
        "--enable-chunked-prefill",
        "--gpu-memory-utilization",
        "0.3",
        "--max-model-len",
        "1024",
        "--max-num-batched-tokens",
        "256",
        "--max-num-seqs",
        "1",
        "--kernel-config",
        json.dumps(kernel_config),
        "--model-share-config",
        json.dumps({"export": False, "warmup_cache_stores": ["mooncake"]}),
    ]

    def _server_env(gpu: str, cache_dir: Path) -> dict[str, str]:
        return {
            **_visibility_env(gpu),
            "VLLM_ROCM_USE_AITER": "1",
            "VLLM_HOST_IP": "127.0.0.1",
            "MOONCAKE_CONFIG_PATH": os.environ["MOONCAKE_CONFIG_PATH"],
            "TRITON_CACHE_DIR": str(cache_dir),
        }

    def _complete(server: RemoteOpenAIServer) -> list[str]:
        resp = server.get_client().completions.create(
            model=QWEN_CASE.model,
            prompt=QWEN_CASE.prompts,
            temperature=0,
            max_tokens=16,
            extra_body={"ignore_eos": True},
        )
        return [c.text for c in resp.choices]

    with MooncakeCluster(
        tmp_path, monkeypatch, local_buffer_size="512MB", segment_size="2GB"
    ):
        with (
            _capture_fds(gen1_log),
            RemoteOpenAIServer(
                QWEN_CASE.model,
                serve_args,
                env_dict=_server_env("0", gen1_cache),
                max_wait_seconds=600,
            ) as gen1_server,
        ):
            compiled = _cache_files(gen1_cache)
            gen1_outputs = _complete(gen1_server)
        gen1_logs = gen1_log.read_text(errors="replace")
        assert "Warmed up AITER GEMMs" in gen1_logs
        assert "Published the compile cache" in gen1_logs
        assert compiled
        assert all(gen1_outputs)

        # gen1 is stopped and its root is gone: only Mooncake store can serve it.
        shutil.rmtree(gen1_cache)
        gen2_start = time.time()
        with (
            _capture_fds(gen2_log),
            RemoteOpenAIServer(
                QWEN_CASE.model,
                serve_args,
                env_dict=_server_env("1", gen2_cache),
                max_wait_seconds=600,
            ) as gen2_server,
        ):
            gen2_files = _cache_files(gen2_cache)
            gen2_mtimes = {
                name: (gen2_cache / name).stat().st_mtime
                for name in compiled
                if (gen2_cache / name).exists()
            }
            gen2_outputs = _complete(gen2_server)
        gen2_logs = gen2_log.read_text(errors="replace")
        assert "Adopted the compile cache from a shared store" in gen2_logs
        assert compiled <= gen2_files
        assert all(gen2_mtimes[name] < gen2_start for name in compiled), (
            "gen2 recompiled instead of adopting the store's bundle"
        )

    assert gen2_outputs == gen1_outputs


def run_cold_start_and_warm_restart(vllm_runner, case: ModelCase, tmp_path, capfd=None):
    # Baseline: plain disk loading with the default loader.
    baseline_outputs, _ = generate(
        vllm_runner,
        case,
        None,
        fallback=True,
    )
    assert all(text for _, texts in baseline_outputs for text in texts)

    with WeightVaultProcess() as vault:
        # Cold start: vault is empty, so engine falls back to disk and deposits.
        cold_outputs, cold_blocks = generate(
            vllm_runner, case, vault.socket_dir, fallback=True
        )
        # Warm hit: maps weights zero-copy from WeightVault without disk fallback.
        warm_outputs, warm_blocks = generate(
            vllm_runner, case, vault.socket_dir, fallback=False
        )
        # Warm restart: a second engine lifetime against the same vault.
        if case.check_flashinfer_cache:
            capfd.readouterr()
        restart_outputs, restart_blocks = generate(
            vllm_runner, case, vault.socket_dir, fallback=False
        )
        if case.check_flashinfer_cache:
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
    # Compare with the same vault's disk deposit, not the first (JIT-cold)
    # baseline. Charging mapped weights twice would shrink the warm KV cache.
    for phase, blocks in (("warm", warm_blocks), ("restart", restart_blocks)):
        assert 100 * blocks >= 99 * cold_blocks, (phase, blocks, cold_blocks)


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


def _make_cache_key(
    *,
    vllm_version: str = "1.2.3",
    model: Any = None,
    parallel: Any = None,
    cache: Any = None,
    kernel: Any = None,
    engram: Any = None,
):
    from vllm.preload.fingerprint import (
        CacheKey,
        EngramKey,
        KernelKey,
        ModelKey,
        ParallelKey,
        WeightCacheKey,
    )

    return WeightCacheKey(
        vllm_version=vllm_version,
        model=model
        or ModelKey(
            checkpoint="ckpt",
            arch="Arch",
            revision=None,
            dtype="bf16",
            quantization=None,
            quant_config_hash="qh",
            rope_parameters_hash="rh",
        ),
        parallel=parallel or ParallelKey(tp_size=1, tp_rank=0),
        cache=cache or CacheKey(kv_cache_dtype="auto", kv_cache_dtype_skip_layers=()),
        kernel=kernel or KernelKey(),
        engram=engram or EngramKey(),
    )


def test_weight_cache_key_distinguishes_dp_ranks():
    from vllm.preload.fingerprint import EngramKey, ParallelKey

    key = _make_cache_key(
        parallel=ParallelKey(
            tp_size=1, tp_rank=0, dp_size=16, dp_rank=3, pp_size=2, pp_rank=1
        ),
    )
    assert key.mismatched_fields(
        replace(key, parallel=replace(key.parallel, dp_rank=4))
    ) == ["parallel.dp_rank"]
    assert key.mismatched_fields(
        replace(key, parallel=replace(key.parallel, dp_size=8, dp_rank=3))
    ) == ["parallel.dp_size"]
    assert key.mismatched_fields(
        replace(key, parallel=replace(key.parallel, pp_rank=0))
    ) == ["parallel.pp_rank"]
    assert key.mismatched_fields(
        replace(key, engram=EngramKey(dp_shared_memory=True))
    ) == ["engram.dp_shared_memory"]


def test_weight_cache_key_round_trip_and_payload_validation():
    from dataclasses import asdict

    from pydantic import ValidationError

    from vllm.preload.fingerprint import (
        CacheKey,
        EngramKey,
        KernelKey,
        ModelKey,
        ParallelKey,
    )
    from vllm.preload.ipc_backends import serial_utils
    from vllm.preload.weight_seed.utils import validate_weights_payload

    key = _make_cache_key(
        model=ModelKey(
            checkpoint="ckpt-hash",
            arch="LlamaForCausalLM",
            revision="abc",
            dtype="torch.bfloat16",
            quantization="fp8",
            quant_config_hash="qh",
            rope_parameters_hash="rh",
            mm_disabled_modalities=("audio", "image"),
        ),
        parallel=ParallelKey(tp_size=4, tp_rank=2, enable_expert_parallel=True),
        cache=CacheKey(
            kv_cache_dtype="fp8",
            kv_cache_dtype_skip_layers=("0", "31"),
            kv_cache_dtype_per_layer=((1, "fp8_e4m3"), (2, "bf16")),
        ),
        kernel=KernelKey(
            moe_backend="cutlass",
            linear_backend_per_quant=(("fp8", "cutlass"), ("mxfp4", "triton")),
        ),
        engram=EngramKey(cpu_offload=True),
    )

    assert {key: "ok"}[key] == "ok"
    client, server = socket.socketpair()
    with client, server:
        serial_utils.send_msg(server, key)
        assert serial_utils.recv_msg(client) == key
    wire = json.loads(json.dumps(asdict(key)))

    def make_payload(cache_config: dict[str, Any], model: str = "org/model") -> dict:
        return {
            "cache_config": cache_config,
            "model": model,
            "manifest": {"storages": [], "tensors": {}},
            "aliases": {},
            "attrs": {},
            "seed": {"backend": "mooncake"},
        }

    validate_weights_payload(make_payload(wire), key, "org/model")

    with pytest.raises(ValidationError, match="extra"):
        validate_weights_payload(make_payload({**wire, "extra": 1}), key, "org/model")
    with pytest.raises(ValidationError, match=r"cache\.future_flag"):
        validate_weights_payload(
            make_payload({**wire, "cache": {**wire["cache"], "future_flag": True}}),
            key,
            "org/model",
        )

    # Omitted sub-key or required nested field must fail even on default values.
    default_key = _make_cache_key()
    default_wire = json.loads(json.dumps(asdict(default_key)))
    with pytest.raises(ValidationError, match="cache"):
        validate_weights_payload(
            make_payload({k: v for k, v in default_wire.items() if k != "cache"}),
            default_key,
            "org/model",
        )
    with pytest.raises(ValidationError, match=r"parallel\.tp_size"):
        validate_weights_payload(
            make_payload(
                {
                    **default_wire,
                    "parallel": {
                        k: v
                        for k, v in default_wire["parallel"].items()
                        if k != "tp_size"
                    },
                }
            ),
            default_key,
            "org/model",
        )
    with pytest.raises(ValidationError, match="cache"):
        validate_weights_payload(
            make_payload({**wire, "cache": None}), key, "org/model"
        )

    with pytest.raises(ValueError, match=r"\['cache\.kv_cache_dtype'\]"):
        validate_weights_payload(
            make_payload(
                {**wire, "cache": {**wire["cache"], "kv_cache_dtype": "auto"}}
            ),
            key,
            "org/model",
        )

    # Model-path fallback: source hashed local safetensors, mirror has no files.
    unhashed_local = replace(key, model=replace(key.model, checkpoint="org/model"))
    validate_weights_payload(
        make_payload(wire, model="org/model"), unhashed_local, "org/model"
    )
    with pytest.raises(ValueError, match="no safetensors under org/model"):
        validate_weights_payload(
            make_payload(wire, model="other/model"), unhashed_local, "org/model"
        )


def test_weight_cache_key_from_vllm_config_and_resolve_checkpoint(tmp_path):
    from transformers import LlamaConfig

    from vllm.config import (
        AttentionConfig,
        CacheConfig,
        EngramConfig,
        KernelConfig,
        ModelConfig,
        ParallelConfig,
        VllmConfig,
    )
    from vllm.preload.fingerprint import (
        CacheKey,
        EngramKey,
        KernelKey,
        ParallelKey,
        WeightCacheKey,
        resolve_checkpoint,
    )

    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
    ).save_pretrained(tmp_path)

    model_config = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        max_model_len=128,
        dtype="float16",
    )
    assert resolve_checkpoint(model_config) == str(tmp_path)
    model_config.model_weights = "s3://bucket/my-model"
    assert resolve_checkpoint(model_config) == "s3://bucket/my-model"

    cache_config = CacheConfig(cache_dtype="fp8", kv_cache_dtype_skip_layers=["0"])
    cache_config.resolved_kv_cache_dtype_per_layer = {1: "fp8_e4m3"}
    vllm_config = VllmConfig(
        model_config=model_config,
        parallel_config=ParallelConfig(
            tensor_parallel_size=2,
            pipeline_parallel_size=2,
            rank=3,
        ),
        cache_config=cache_config,
        attention_config=AttentionConfig(indexer_kv_dtype="fp8"),
        kernel_config=KernelConfig(
            moe_backend="triton",
            linear_backend="cutlass",
            linear_backend_per_quant={"fp8": "cutlass"},
        ),
    )
    vllm_config.parallel_config.enable_expert_parallel = True
    vllm_config.parallel_config.expert_placement_strategy = "round_robin"
    vllm_config.engram_config = EngramConfig(
        cpu_offload=True, dp_shared_memory=None, embedding_across_dp=True
    )

    target_key = WeightCacheKey.from_vllm_config(vllm_config)
    assert target_key.model.checkpoint == "s3://bucket/my-model"
    assert target_key.model.is_draft is False
    assert target_key.parallel == ParallelKey(
        tp_size=2,
        tp_rank=1,
        pp_size=2,
        pp_rank=1,
        enable_expert_parallel=True,
        expert_placement_strategy="round_robin",
    )
    assert target_key.cache == CacheKey(
        kv_cache_dtype="fp8",
        kv_cache_dtype_skip_layers=("0",),
        kv_cache_dtype_per_layer=((1, "fp8_e4m3"),),
        indexer_kv_dtype="fp8",
    )
    assert target_key.kernel == KernelKey(
        moe_backend="triton",
        linear_backend="cutlass",
        linear_backend_per_quant=(("fp8", "cutlass"),),
    )
    assert target_key.engram == EngramKey(
        cpu_offload=True, dp_shared_memory=False, embedding_across_dp=True
    )

    draft_key = WeightCacheKey.from_vllm_config(
        vllm_config, model_config, is_draft=True
    )
    assert target_key.mismatched_fields(draft_key) == [
        "model.is_draft",
        "parallel.pp_size",
        "parallel.pp_rank",
    ]


@pytest.mark.parametrize("hf_quant_config", [None, {"quant_algo": "NVFP4"}])
def test_weight_cache_key_distinguishes_nvfp4_activation_override(
    tmp_path, hf_quant_config
):
    """Cache keys isolate activation modes and reject ambiguous legacy hashes."""
    import json
    from types import SimpleNamespace

    import torch

    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.preload.fingerprint import ModelKey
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
    static_key = _make_cache_key(model=ModelKey.from_config(model_config))
    model_config.quantization_config = QuantizationConfigArgs(
        moe={"activation": "nvfp4_per_token"}
    )
    per_token_key = _make_cache_key(model=ModelKey.from_config(model_config))
    assert static_key.mismatched_fields(per_token_key) == ["model.quant_config_hash"]

    legacy_hash = (
        ""
        if hf_quant_config is None
        else safe_hash(
            json.dumps(hf_quant_config, sort_keys=True).encode(),
            usedforsecurity=False,
        ).hexdigest()
    )
    assert static_key.mismatched_fields(
        replace(
            static_key,
            model=replace(static_key.model, quant_config_hash=legacy_hash),
        )
    ) == ["model.quant_config_hash"]


@create_new_process_for_each_test()
@pytest.mark.distributed(num_gpus=1)
def test_weight_vault_restart_e2e(vllm_runner, tmp_path, monkeypatch):
    """Cold start deposits VMM weights into `vllm preload`; warm restart maps them."""
    from transformers import LlamaConfig, LlamaForCausalLM

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    model_dir = tmp_path / "model"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        LlamaForCausalLM(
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
        ).save_pretrained(model_dir)

    sampling = SamplingParams(
        temperature=0, max_tokens=4, ignore_eos=True, detokenize=False, logprobs=4
    )
    base_kwargs = dict(
        skip_tokenizer_init=True,
        dtype="float16",
        enforce_eager=True,
        max_model_len=128,
        max_num_seqs=1,
        kv_cache_memory_bytes=8 << 20,
        gpu_memory_utilization=0.1,
        attention_config={"backend": "TRITON_ATTN"},
        compilation_config={"mode": 0},
        load_format="ipc_cache",
    )

    with WeightVaultProcess() as vault:
        with vllm_runner(
            str(model_dir),
            model_loader_extra_config={
                "socket_dir": vault.socket_dir,
                "fallback": True,
            },
            **base_kwargs,
        ) as runner:
            cold = runner.generate([[1, 2, 3]], sampling, return_logprobs=True)

        with vllm_runner(
            str(model_dir),
            model_loader_extra_config={
                "socket_dir": vault.socket_dir,
                "fallback": False,
            },
            **base_kwargs,
        ) as runner:
            warm = runner.generate([[1, 2, 3]], sampling, return_logprobs=True)

        assert warm == cold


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
            ["model.mm_disabled_modalities"],
        ),
        (
            {"limit_mm_per_prompt": {"audio": 0}},
            {},
            ["model.mm_disabled_modalities"],
        ),
        (
            {"limit_mm_per_prompt": {"audio": 0}},
            {"limit_mm_per_prompt": {"image": 0, "video": 0}},
            ["model.mm_disabled_modalities"],
        ),
        ({}, {"language_model_only": True}, ["model.language_model_only"]),
        ({}, {"mm_encoder_only": True}, ["model.mm_encoder_only"]),
    ],
)
def test_ipc_cache_key_tracks_skipped_mm_components(
    tmp_path, daemon_mm_kwargs, engine_mm_kwargs, mismatched_fields
):
    """Zero limits and the language- or encoder-only modes decide which model
    components the daemon builds and exports; nonzero limits do not. An omni
    model skips its vision and audio towers independently."""
    from transformers import Qwen3OmniMoeConfig

    from vllm.config import ModelConfig
    from vllm.preload.fingerprint import ModelKey, WeightCacheKey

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
        return _make_cache_key(model=ModelKey.from_config(model_config))

    daemon_key = key(**daemon_mm_kwargs)
    assert daemon_key.mismatched_fields(key(**engine_mm_kwargs)) == mismatched_fields


@create_new_process_for_each_test()
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="VMM backend requires CUDA or ROCm"
)
def test_vmm_materialize_separates_deferrable_groups():
    """Deferrable weights pack separately from non-deferrable weights so
    ModelShareEngine preserves fill_async overlap."""
    from vllm.preload.ipc_backends.vmm_ipc import VmmAllocation, VmmIPCBackend
    from vllm.preload.utils import collect_tensors
    from vllm.preload.weight_seed.core import SYNC_STORAGE_MAX_BYTES, partition_storages
    from vllm.preload.weight_seed.utils import build_manifest

    model = torch.nn.Module()
    # Non-deferrable buffer + deferrable parameter (> SYNC_STORAGE_MAX_BYTES).
    model.register_buffer("norm", torch.ones(16, dtype=torch.float32, device="cuda:0"))
    big = torch.nn.Parameter(
        torch.ones(
            SYNC_STORAGE_MAX_BYTES // 4 + 1024, dtype=torch.float32, device="cuda:0"
        )
    )
    model.register_parameter("linear", big)

    tensors, kinds, _ = collect_tensors(model)
    kinds["linear"] = "deferrable_param"
    manifest, source_storages = build_manifest(tensors, kinds)
    views_by_storage: dict[int, list[dict]] = {}
    for view in manifest["tensors"].values():
        views_by_storage.setdefault(view["storage"], []).append(view)
    group_keys = [
        all(v["deferrable"] for v in views_by_storage[idx])
        for idx in range(len(source_storages))
    ]
    backend = VmmIPCBackend()
    records = backend.materialize(source_storages, group_keys=group_keys)
    try:
        norm_idx = manifest["tensors"]["norm"]["storage"]
        linear_idx = manifest["tensors"]["linear"]["storage"]
        assert records[norm_idx].owner is not records[linear_idx].owner

        # Re-collecting after rebinding into the VMM slabs must keep linear async.
        with torch.no_grad():
            for name, view in manifest["tensors"].items():
                rec = records[view["storage"]]
                tensors[name].set_(
                    rec.storage, view["offset"], view["shape"], view["stride"]
                )
        re_tensors, re_kinds, _ = collect_tensors(model)
        re_kinds["linear"] = "deferrable_param"
        re_manifest, _ = build_manifest(re_tensors, re_kinds)
        sync_ids, async_ids = partition_storages(re_manifest, torch.device("cuda:0"))
        assert re_manifest["tensors"]["norm"]["storage"] in sync_ids
        assert re_manifest["tensors"]["linear"]["storage"] in async_ids
    finally:
        del model, tensors
        for owner in {
            id(r.owner): r.owner for r in records if isinstance(r.owner, VmmAllocation)
        }.values():
            owner.close()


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
def test_preload_survives_oversized_compile_cache(tmp_path):
    """A ModelShare source without a shared store never scans its compiled
    cache, so an oversized one cannot stop it from serving."""
    from vllm.preload.transport import SeedConfig, SeedTransport

    seed_port = get_open_port()
    log_path = tmp_path / "oversized.log"
    serve_args = [
        "--enforce-eager",
        "--disable-flashinfer-autotune",
        "--attention-backend",
        "TRITON_ATTN",
        "--max-model-len",
        "512",
        "--max-num-batched-tokens",
        "512",
        "--gpu-memory-utilization",
        "0.3",
        "--kv-cache-memory-bytes",
        str(128 << 20),
        "--model-share-config.port",
        str(seed_port),
        "--model-share-config.token",
        "test-token",
    ]
    env = {
        "FLASHINFER_CUBIN_DIR": str(_oversized_compile_cache(tmp_path)),
        "FLASHINFER_WORKSPACE_BASE": str(tmp_path / "workspace"),
    }
    with (
        _capture_fds(log_path),
        RemoteOpenAIServer(
            "Qwen/Qwen3-0.6B", serve_args, env_dict=env, max_wait_seconds=180
        ),
    ):
        assert "Cannot publish compile cache" not in log_path.read_text(
            errors="replace"
        )
        transport = SeedTransport(
            seed_config=SeedConfig(source=("127.0.0.1", seed_port), token="test-token")
        )
        assert transport.request({"kind": "compile_cache", "version": 1}) == {
            "status": "miss"
        }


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


def _model_param_ptrs(model: torch.nn.Module) -> dict[str, int]:
    return {name: param.data_ptr() for name, param in model.named_parameters()}


@pytest.mark.distributed(num_gpus=2)
@pytest.mark.skipif(not has_mooncake(), reason="Requires Mooncake TransferEngine")
@create_new_process_for_each_test()
def test_engine_model_share_sleep_reload_e2e(vllm_runner, monkeypatch, tmp_path):
    """Sleep(level=2) -> wake_up -> reload_weights via ModelShare & disk fallback.

    Preserves parameter VAs and captured CUDA graphs across both live peer
    reload and peer-unavailable disk fallback on a meta-initialized model.
    """
    monkeypatch.setenv("MC_FORCE_TCP", "1")
    monkeypatch.setenv("VLLM_HOST_IP", "127.0.0.1")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    _wait_for_previous_engines()
    _set_visible_devices(monkeypatch, "1")

    model = "vllm/tiny-random-LlamaForCausalLM"
    prompts = ["Hello, my name is", "The capital of France is"]
    token_file = tmp_path / "seed.token"
    token_file.write_text("e2e-sleep-reload-token\n", encoding="utf-8")
    port = get_open_port()
    serve_args = [
        "--max-model-len",
        "256",
        "--max-num-batched-tokens",
        "256",
        "--max-num-seqs",
        "2",
        "--compilation-config",
        '{"cudagraph_capture_sizes": [4]}',
        "--gpu-memory-utilization",
        "0.2",
        "--disable-flashinfer-autotune",
        "--model-share-config.port",
        str(port),
        "--model-share-config.token_file",
        str(token_file),
    ]
    sampling_params = SamplingParams(temperature=0, max_tokens=16, ignore_eos=True)
    env = {
        **_visibility_env("0"),
        "MC_FORCE_TCP": "1",
        "VLLM_HOST_IP": "127.0.0.1",
    }
    log_path = tmp_path / "reload.log"

    def _sleep_and_reload(llm) -> None:
        llm.llm.sleep(level=2)
        llm.llm.wake_up(tags=["weights"])
        llm.collective_rpc("reload_weights")
        llm.llm.wake_up(tags=["kv_cache"])

    with (
        _capture_fds(log_path),
        RemoteOpenAIServer(
            model, serve_args, env_dict=env, max_wait_seconds=240
        ) as peer,
        vllm_runner(
            model,
            enforce_eager=False,
            compilation_config={"cudagraph_capture_sizes": [4]},
            gpu_memory_utilization=0.2,
            max_model_len=256,
            max_num_batched_tokens=256,
            max_num_seqs=2,
            enable_flashinfer_autotune=False,
            enable_sleep_mode=True,
            model_share_config={
                "peers": f"127.0.0.1:{port}",
                "token_file": str(token_file),
                "export": False,
                "fallback": True,
            },
        ) as llm,
    ):
        from vllm.model_executor.model_loader.reload.direct import reloads_directly

        before = llm.generate(prompts, sampling_params)
        orig_ptrs = llm.apply_model(_model_param_ptrs)
        assert all(llm.apply_model(reloads_directly))

        # 1. Peer online: in-place reload preserves VAs and CUDA graphs.
        _sleep_and_reload(llm)
        assert all(llm.apply_model(reloads_directly))
        assert llm.apply_model(_model_param_ptrs) == orig_ptrs
        assert llm.generate(prompts, sampling_params) == before

        # 2. Peer offline: fallback reloads meta-initialized model from disk
        # through direct reload.
        peer._terminate_process_tree()
        _sleep_and_reload(llm)
        assert all(llm.apply_model(reloads_directly))
        assert llm.apply_model(_model_param_ptrs) == orig_ptrs
        assert llm.generate(prompts, sampling_params) == before

    assert all(token_ids for token_ids, _ in before)
    logs = log_path.read_text(errors="replace")
    assert "tensors from peer (mooncake)" in logs
    assert "; loading from disk" not in logs
    assert "in place from peer (mooncake)" in logs
    assert "; reloading from disk" in logs
    assert "Direct reload does not support" not in logs
