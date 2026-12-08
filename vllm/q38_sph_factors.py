# SPDX-License-Identifier: Apache-2.0
"""Read SPH4 calibration tensors, with shape checks before use on the GPU."""

import json
from pathlib import Path

import torch
from safetensors import safe_open


def load_sph4_factors(path, hidden_size, vocab_size):
    path = Path(path)
    if path.suffix == ".safetensors":
        with safe_open(path, framework="pt", device="cpu") as reader:
            data = {name: reader.get_tensor(name) for name in ("P", "V", "static")}
            meta = json.loads((reader.metadata() or {}).get("sph4", "{}"))
    elif path.suffix == ".pt":
        data = torch.load(path, map_location="cpu", weights_only=True)
        meta = data.get("meta", {})
    else:
        raise ValueError("SPH4 factors must be a .safetensors or .pt file")
    p, v, ids = (data[name] for name in ("P", "V", "static"))
    if (
        p.ndim != 2
        or p.shape != v.shape
        or p.shape[0] != hidden_size
        or p.shape[1] not in (16, 32, 64, 128, 256)
        or p.shape[1] > hidden_size
        or p.dtype != torch.float32
        or v.dtype != torch.float32
        or not torch.isfinite(p).all()
        or not torch.isfinite(v).all()
    ):
        raise ValueError("SPH4 projections must be compatible finite float32 matrices")
    if (
        ids.ndim != 1
        or ids.dtype not in (torch.int32, torch.int64)
        or not 0 < ids.numel() < vocab_size
        or ids.min().item() < 0
        or ids.max().item() >= vocab_size
        or ids.unique().numel() != ids.numel()
    ):
        raise ValueError(
            "SPH4 static IDs must be distinct and within the target vocabulary"
        )
    if not isinstance(meta, dict):
        raise ValueError("SPH4 metadata must be a JSON object")
    return {"P": p, "V": v, "static": ids, "meta": meta}
