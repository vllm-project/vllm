# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-independent BLAKE3-256 weight digests."""

import struct
from collections import defaultdict
from collections.abc import Mapping

import torch
from blake3 import blake3

from vllm.model_executor.model_loader.weight_checksum import _contiguous_bytes
from vllm.platforms import current_platform

_CHUNK_BYTES = 16 << 20
_GROUP_CHUNKS = 1 << 17
_DIGEST_BYTES = 32


def weight_header(weight: torch.Tensor) -> bytes:
    """Encode dtype, shape and byte length before the logical tensor bytes."""
    dtype = str(weight.dtype).removeprefix("torch.").encode("ascii")
    header = b"vllm.wc4\x00\x01" + struct.pack(
        "<HHQ", len(dtype), weight.ndim, weight.nbytes
    )
    header += dtype + struct.pack(f"<{weight.ndim}Q", *weight.shape)
    return header + bytes((-len(header)) % 64)


def _cpu_digest(weight: torch.Tensor) -> str:
    hasher = blake3(max_threads=blake3.AUTO)
    hasher.update(weight_header(weight))

    def update(tensor: torch.Tensor) -> None:
        if not tensor.numel():
            return
        if tensor.is_contiguous():
            data = _contiguous_bytes(tensor)
            for chunk in data.split(_CHUNK_BYTES):
                hasher.update(chunk.cpu().numpy())
        elif tensor.nbytes <= _CHUNK_BYTES:
            hasher.update(_contiguous_bytes(tensor.cpu().contiguous()).numpy())
        else:
            row_bytes = tensor.nbytes // tensor.size(0)
            rows = max(1, _CHUNK_BYTES // row_bytes)
            for start in range(0, tensor.size(0), rows):
                piece = tensor.narrow(0, start, min(rows, tensor.size(0) - start))
                update(piece.squeeze(0) if piece.size(0) == 1 else piece)

    update(weight)
    return hasher.hexdigest()


def _workspace_bytes(size: int) -> int:
    chunks = max(1, (size + 1023) // 1024)
    group = min(chunks, _GROUP_CHUNKS)
    groups = (chunks + _GROUP_CHUNKS - 1) // _GROUP_CHUNKS
    return (group + (group + 1) // 2 + groups) * _DIGEST_BYTES


def _cuda_digests(weights: list[torch.Tensor]) -> list[str]:
    # This path is synchronous at the weight-checker boundary, like SHA-256.
    from vllm import _custom_ops as ops

    if not hasattr(torch.ops._C, "blake3_weight_checksum"):
        raise RuntimeError("BLAKE3 weight checksum requires the vLLM GPU kernel")
    device = weights[0].device
    assert device.index is not None
    headers = [weight_header(weight) for weight in weights]
    workspace_size = max(
        _workspace_bytes(weight.nbytes + len(header))
        for weight, header in zip(weights, headers, strict=True)
    )
    with torch.accelerator.device_index(device.index):
        workspace = torch.empty(workspace_size, dtype=torch.uint8, device=device)
        output = torch.empty(
            (len(weights), _DIGEST_BYTES), dtype=torch.uint8, device=device
        )
        for index, (weight, header) in enumerate(zip(weights, headers, strict=True)):
            metadata = torch.tensor(list(header), dtype=torch.uint8, device="cpu")
            ops.blake3_weight_checksum(
                _contiguous_bytes(weight), metadata, workspace, output[index]
            )
        return [row.tobytes().hex() for row in output.cpu().numpy()]


def compute_blake3_digests(weights: Mapping[str, torch.Tensor]) -> dict[str, str]:
    digests: dict[str, str] = {}
    cuda_weights: dict[torch.device, list[tuple[str, torch.Tensor]]] = defaultdict(list)
    accelerator = torch.accelerator.current_accelerator()
    if accelerator is not None:
        for device in {
            w.device for w in weights.values() if w.device.type == accelerator.type
        }:
            torch.accelerator.synchronize(device)
    for name, tensor in weights.items():
        weight = tensor.detach()
        if (
            current_platform.is_cuda_alike()
            and weight.device.type == "cuda"
            and weight.is_contiguous()
        ):
            cuda_weights[weight.device].append((name, weight))
        else:
            digests[name] = _cpu_digest(weight)

    for group in cuda_weights.values():
        names, tensors = zip(*group, strict=True)
        digests.update(zip(names, _cuda_digests(list(tensors)), strict=True))
    return {name: digests[name] for name in weights}
