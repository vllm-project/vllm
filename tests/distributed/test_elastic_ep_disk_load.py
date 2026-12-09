# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The elastic EP disk-load prefetch reads exactly the tensors the load keeps."""

import json

import torch
from safetensors.torch import save_file

from vllm.distributed.elastic_ep import disk_load

EXPERT = "model.layers.0.mlp.experts.0.down_proj"


def _byte_spans(path):
    with open(path, "rb") as f:
        header_len = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(header_len))
    header.pop("__metadata__", None)
    return {
        name: tuple(8 + header_len + o for o in info["data_offsets"])
        for name, info in header.items()
    }


def test_prefetch_ranges_cover_kept_tensors_and_skip_expert_weights(tmp_path):
    path = str(tmp_path / "model.safetensors")
    tensors = {
        "model.embed_tokens.weight": torch.ones(64, 8),
        f"{EXPERT}.weight": torch.ones(1 << 19),  # 2 MiB, past the merge gap
        f"{EXPERT}.weight_scale": torch.ones(1 << 19),
        f"{EXPERT}.input_scale": torch.ones(1),
        "model.norm.weight": torch.ones(8),
    }
    save_file(tensors, path)
    kept = [name for name in tensors if not disk_load.skips(name)]
    assert sorted(kept) == sorted(
        ["model.embed_tokens.weight", f"{EXPERT}.input_scale", "model.norm.weight"]
    )

    blocks = disk_load._read_ranges(path, block_size=16)
    read = {pos for _, start, end in blocks for pos in range(start, end)}
    for name, (start, end) in _byte_spans(path).items():
        covered = set(range(start, end)) <= read
        assert covered == (name in kept), name
    assert all(end - start <= 16 for _, start, end in blocks)
