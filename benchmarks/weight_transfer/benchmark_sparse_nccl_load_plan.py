# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark end-to-end sparse NCCL weight updates through a real LLM."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from safetensors import safe_open

from vllm.distributed.weight_transfer import LLMWeightSyncClient, ParamMeta
from vllm.distributed.weight_transfer.sparse_nccl_engine import (
    SparseNCCLTrainerInitInfo,
    SparseNCCLTrainerWeightTransferEngine,
    SparseWeightPatch,
)
from vllm.entrypoints.llm import LLM
from vllm.utils.network_utils import get_open_port


def _resolve_model_path(model: str) -> Path:
    path = Path(model)
    if path.exists():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, allow_patterns=["*.safetensors", "*.json"]))


def _checkpoint_files(model_path: Path) -> list[Path]:
    index = next(model_path.glob("*.safetensors.index.json"), None)
    if index is not None:
        weight_map = json.loads(index.read_text())["weight_map"]
        return sorted({model_path / name for name in weight_map.values()})
    files = sorted(model_path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors checkpoint found in {model_path}")
    return files


def _checkpoint_metadata(
    model_path: Path, dtype: torch.dtype, max_params: int | None
) -> list[ParamMeta]:
    metadata: list[ParamMeta] = []
    for filename in _checkpoint_files(model_path):
        with safe_open(filename, framework="pt", device="cpu") as handle:
            for name in handle.keys():  # noqa: SIM118
                shape = tuple(handle.get_slice(name).get_shape())
                metadata.append(ParamMeta(name, dtype, shape))
    metadata.sort(key=lambda item: math.prod(item.shape), reverse=True)
    if max_params is not None:
        metadata = metadata[:max_params]
    if not metadata:
        raise ValueError("The checkpoint did not contain any parameters")
    return metadata


def _build_patches(
    metadata: list[ParamMeta], sparsity: float, device: torch.device, seed: int
) -> list[SparseWeightPatch]:
    if not 0 < sparsity <= 1:
        raise ValueError("--sparsity must be in the range (0, 1]")
    generator = torch.Generator(device=device).manual_seed(seed)
    patches = []
    for item in metadata:
        numel = math.prod(item.shape)
        count = max(1, math.ceil(numel * sparsity))
        indices = torch.randperm(numel, device=device, generator=generator)[:count]
        values = torch.randn(
            count, device=device, dtype=item.dtype, generator=generator
        )
        patches.append(
            SparseWeightPatch(
                name=item.name,
                indices=indices.to(torch.int32),
                values=values,
                full_shape=item.shape,
            )
        )
    return patches


def _parse_dtype(name: str) -> torch.dtype:
    try:
        return getattr(torch, name)
    except AttributeError as exc:
        raise ValueError(f"Unsupported dtype: {name}") from exc


def main(args: argparse.Namespace) -> None:
    dtype = _parse_dtype(args.dtype)
    model_path = _resolve_model_path(args.model)
    metadata = _checkpoint_metadata(model_path, dtype, args.max_params)

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
        weight_transfer_config={"backend": "sparse_nccl"},
    )
    trainer_device = args.tensor_parallel_size
    if trainer_device >= torch.accelerator.device_count():
        raise ValueError(
            "Need one trainer GPU in addition to tensor-parallel GPUs: "
            f"tensor_parallel_size={args.tensor_parallel_size}, "
            f"visible_devices={torch.accelerator.device_count()}"
        )
    torch.accelerator.set_device_index(trainer_device)
    client = LLMWeightSyncClient(llm)
    init_info = SparseNCCLTrainerInitInfo(
        master_address="127.0.0.1",
        master_port=get_open_port(),
        world_size=args.tensor_parallel_size + 1,
        rank=0,
        use_load_plan=True,
        metadata=metadata,
    )
    trainer = SparseNCCLTrainerWeightTransferEngine.trainer_init(
        init_info, client=client
    )
    device = torch.device("cuda", torch.accelerator.current_device_index())
    patches = _build_patches(metadata, args.sparsity, device, args.seed)
    num_updates = sum(p.indices.numel() for p in patches)
    try:
        for _ in range(args.warmup):
            trainer.send_weights(patches)
        timings = []
        for _ in range(args.runs):
            torch.accelerator.synchronize()
            start = time.perf_counter()
            trainer.send_weights(patches)
            torch.accelerator.synchronize()
            timings.append((time.perf_counter() - start) * 1000)
        timings.sort()
        median = timings[len(timings) // 2]
        print(f"model: {args.model}")
        print(f"tensor_parallel_size: {args.tensor_parallel_size}")
        print(f"parameters: {len(metadata)}")
        print(f"sparsity: {args.sparsity:.4%}")
        print(f"sparse_updates: {num_updates}")
        print(f"median_send_weights_ms: {median:.3f}")
        print(f"all_runs_ms: {[round(value, 3) for value in timings]}")
    finally:
        trainer.shutdown()
        llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--sparsity", type=float, default=0.005)
    parser.add_argument("--max-params", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261220)
    main(parser.parse_args())
