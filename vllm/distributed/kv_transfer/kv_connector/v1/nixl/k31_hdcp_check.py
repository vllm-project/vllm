# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K31 hetero-DCP transfer checks (debug only, env-gated, off by default).

`VLLM_K31_HDCP_CKSUM=<dir>`: exact transfer gate of the DCP pair exchange.
  The prefiller (DCP 1) hashes, per request and per exchanged array (MLA rows,
  indexer values, indexer scales of every DSA layer), every row of the pages it
  computed; each decoder rank hashes the rows it holds after its pair exchange.
  Row ``y`` of D rank ``r`` (DCP ``g``) in the request's ``i``-th exchanged
  block holds token ``i * B * g + y * g + r`` (interleave 1, no D prefix hit);
  row ``y`` of the prefiller's ``k``-th block holds token ``k * B_p + y``. Only
  tokens below the prefiller's computed count are hashed. Two sums per array:
  a positional one (row hash mixed with its token index) and a multiset one.
  Over the decoder ranks, both sums must equal the prefiller's: the transfer
  is a pure copy. One JSON line per request per rank in `<dir>/`. The decoder
  syncs on the exchange before hashing: never on a timed run.

`VLLM_K31_HDCP_XTIME=1`: per-step DCP pair exchange time on the decoder (CUDA
  events around the exchange; logged once its end event has completed).
"""

from __future__ import annotations

import json
import os
import socket
import time
from collections.abc import Callable, Sequence

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

CKSUM_DIR = os.environ.get("VLLM_K31_HDCP_CKSUM", "")
XTIME = os.environ.get("VLLM_K31_HDCP_XTIME", "0") == "1"

_C1 = 0x9E3779B97F4A7C15 - (1 << 64)  # golden ratio, as signed int64
_C2 = 0xBF58476D1CE4E5B9 - (1 << 64)
_KEYS: dict[tuple[int, str], torch.Tensor] = {}


def _keys(num_words: int, device: torch.device) -> torch.Tensor:
    key = (num_words, str(device))
    if key not in _KEYS:
        rng = np.random.RandomState(20261212)
        k = rng.randint(1, 1 << 62, size=num_words, dtype=np.int64) * 2 + 1
        _KEYS[key] = torch.as_tensor(k, device=device)
    return _KEYS[key]


def flat_storage(cache: torch.Tensor) -> torch.Tensor:
    """A flat uint8 view of the whole storage behind a KV cache tensor."""
    storage = cache.untyped_storage()
    return torch.empty(0, dtype=torch.uint8, device=cache.device).set_(
        storage, 0, (storage.nbytes(),)
    )


def _row_hash(rows: torch.Tensor) -> torch.Tensor:
    """int64 hash of each row of a ``[..., width]`` uint8 tensor (wrapping)."""
    width = rows.shape[-1]
    pad = (-width) % 8
    if pad:
        rows = torch.nn.functional.pad(rows, (0, pad))
    words = rows.contiguous().view(torch.int64)
    return (words * _keys(words.shape[-1], words.device)).sum(-1)


def table_sums(
    table,
    flat: torch.Tensor,
    block_ids: Sequence[int],
    token_of: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    num_tokens: int,
    per_block: bool = False,
) -> dict[str, list]:
    """Per array of ``table`` (dcp_pair_exchange.PairRowTable): [positional
    sum, multiset sum, rows hashed] over the rows of ``block_ids`` whose token
    (``token_of(block_index, row)``) is below ``num_tokens``."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.dcp_pair_exchange import (
        _array_view,
    )

    out: dict[str, list[int]] = {}
    if not block_ids:
        return out
    device = flat.device
    idx = torch.as_tensor(list(block_ids), dtype=torch.long, device=device)
    b = torch.arange(len(block_ids), device=device, dtype=torch.int64)[:, None]
    y = torch.arange(table.block_size, device=device, dtype=torch.int64)[None, :]
    tok = token_of(b, y)
    mask = tok < num_tokens
    for array in table.arrays:
        view = _array_view(flat, table, array, max(block_ids) + 1)
        rows = view[idx].reshape(len(block_ids), table.block_size, array.width)
        h = _row_hash(rows)
        pos = (h ^ (tok * _C1)) * _C2
        label = f"{array.layer_name}:{array.kind.value}"
        if per_block:
            # [[pos, set, rows] per block], for joins against a decoder that
            # pulled only the blocks past its own prefix-cache hit.
            ps = torch.where(mask, pos, 0).sum(-1).tolist()
            hs = torch.where(mask, h, 0).sum(-1).tolist()
            ns = mask.sum(-1).tolist()
            out[label] = [[int(a), int(b), int(c)] for a, b, c in zip(ps, hs, ns)]
            continue
        out[label] = [
            int(torch.where(mask, pos, 0).sum().item()),
            int(torch.where(mask, h, 0).sum().item()),
            int(mask.sum().item()),
        ]
    return out


def write(side: str, record: dict) -> None:
    os.makedirs(CKSUM_DIR, exist_ok=True)
    path = os.path.join(CKSUM_DIR, f"{side}.{socket.gethostname()}.{os.getpid()}.jsonl")
    record = dict(record, side=side, t=time.time())
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


class ExchangeTimer:
    """Decoder: CUDA-event time of each step's pair exchange."""

    def __init__(self) -> None:
        self.pending: list[tuple[torch.cuda.Event, torch.cuda.Event, int, bool]] = []
        self.n = 0
        self.total_ms = 0.0
        self.total_units = 0

    def start(self) -> torch.cuda.Event:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        return ev

    def end(self, start: torch.cuda.Event, units: int, side: bool,
            stream: torch.cuda.Stream | None) -> None:
        ev = torch.cuda.Event(enable_timing=True)
        if stream is not None:
            ev.record(stream)
        else:
            ev.record()
        self.pending.append((start, ev, units, side))

    def poll(self, dcp_rank: int) -> None:
        keep = []
        for start, end, units, side in self.pending:
            if not end.query():
                keep.append((start, end, units, side))
                continue
            ms = start.elapsed_time(end)
            self.n += 1
            self.total_ms += ms
            self.total_units += units
            logger.info(
                "HDCP_XTIME rank %d units %d side %d ms %.3f (n %d, mean %.3f ms, "
                "mean %.3f ms/unit)",
                dcp_rank, units, int(side), ms, self.n, self.total_ms / self.n,
                self.total_ms / max(1, self.total_units),
            )
        self.pending = keep
