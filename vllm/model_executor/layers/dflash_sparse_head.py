# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Calibrated vocabulary selection with the standard vLLM NVFP4 weight format."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from vllm.model_executor.layers.quantization.online.nvfp4 import _quantize_nvfp4
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    dequantize_to_dtype,
)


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


class SparseNvfp4Head:
    """Score static rows and one low-rank candidate per remaining row group."""

    def __init__(self, weight: torch.Tensor, factors: str, group: int = 32):
        if weight.ndim != 2 or weight.dtype != torch.bfloat16:
            raise ValueError("The sparse head requires a BF16 weight matrix")
        self.vocab, self.hidden = weight.shape
        if self.hidden % 16 or group <= 0:
            raise ValueError(
                "NVFP4 requires 16-element blocks and a positive group size"
            )
        self.group = group
        table = load_sph4_factors(factors, self.hidden, self.vocab)
        self.weight_projection = table["P"].to(weight.device)
        self.query_projection = table["V"].to(weight)
        self.rank = self.weight_projection.shape[1]

        static = table["static"].long().sort().values
        dynamic_mask = torch.ones(self.vocab, dtype=torch.bool, device="cpu")
        dynamic_mask[static] = False
        self.static_ids = static.to(weight.device)
        self.dynamic_ids = dynamic_mask.nonzero().flatten().to(weight.device)
        self.n_static = self.static_ids.numel()
        self.n_dyn = (self.dynamic_ids.numel() + group - 1) // group
        self.group_offsets = torch.arange(self.n_dyn, device=weight.device) * group

        self.packed = weight.new_empty(
            (self.vocab, self.hidden // 2), dtype=torch.uint8
        )
        # Byte storage also supports index_select on CPU for FP8 block scales.
        self.block_scales = weight.new_empty(
            (self.vocab, self.hidden // 16), dtype=torch.uint8
        )
        self.global_scale = weight.new_empty((), dtype=torch.float32)
        self.dynamic_projection = weight.new_empty(
            (self.dynamic_ids.numel(), self.rank)
        )
        self.refresh_weights(weight)

    @torch.no_grad()
    def refresh_weights(self, weight: torch.Tensor) -> None:
        """Refresh the tensors referenced by captured graphs in place."""
        if (
            weight.shape != (self.vocab, self.hidden)
            or weight.dtype != torch.bfloat16
            or weight.device != self.packed.device
        ):
            raise ValueError("The reloaded head must retain its BF16 shape and device")
        minimum, maximum = torch.aminmax(weight)
        amax = torch.maximum(-minimum, maximum).float()
        for start in range(0, self.vocab, 2048):
            rows = slice(start, start + 2048)
            source = weight[rows]
            # The public packer uses its PyTorch reference for FP32 input, even on
            # CUDA-equipped hosts when running a checkpoint check with CPU tensors.
            if source.device.type == "cpu":
                source = source.float()
            packed, scales, global_scale = _quantize_nvfp4(source, amax)
            self.packed[rows].copy_(packed)
            self.block_scales[rows].copy_(scales.view(torch.uint8))
        self.global_scale.copy_(global_scale)

        for start in range(0, self.dynamic_ids.numel(), 2048):
            rows = slice(start, start + 2048)
            source = weight.index_select(0, self.dynamic_ids[rows])
            self.dynamic_projection[rows].copy_(source.float() @ self.weight_projection)

    def _score(self, hidden: torch.Tensor, k: int):
        query = hidden @ self.query_projection
        approx = F.linear(query, self.dynamic_projection).amax(dim=0)
        pad = self.n_dyn * self.group - approx.numel()
        best = F.pad(approx, (0, pad), value=-torch.inf).view(-1, self.group).argmax(1)
        dynamic = self.dynamic_ids.index_select(0, self.group_offsets + best)
        candidates = torch.cat((self.static_ids, dynamic))
        logits = []
        # Bound temporary storage while decoding only the selected vocabulary.
        for ids in candidates.split(4096):
            rows = dequantize_to_dtype(
                self.packed.index_select(0, ids),
                self.block_scales.index_select(0, ids),
                self.global_scale,
                torch.bfloat16,
                block_size=16,
                swizzle=False,
            )
            if hidden.is_cuda:
                scores = torch.mm(hidden, rows.T, out_dtype=torch.float32)
            else:
                scores = F.linear(hidden.float(), rows.float())
            logits.append(scores)
        values, columns = torch.cat(logits, dim=1).topk(k, dim=1)
        return candidates[columns], values

    def top_k(self, hidden: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return vocabulary IDs and FP32 scores for each input row."""
        if hidden.ndim != 2 or hidden.shape[1] != self.hidden:
            raise ValueError("Hidden states must match the vocabulary head width")
        if not 1 <= k <= self.n_static + self.n_dyn:
            raise ValueError("Requested top-k exceeds the sparse candidate set")
        if not hidden.shape[0]:
            return hidden.new_empty((0, k), dtype=torch.long), hidden.new_empty(
                (0, k), dtype=torch.float32
            )
        hidden = hidden.to(torch.bfloat16)
        if hidden.shape[0] <= 64:
            return self._score(hidden, k)
        parts = [self._score(rows, k) for rows in hidden.split(64)]
        return torch.cat([ids for ids, _ in parts]), torch.cat([s for _, s in parts])
