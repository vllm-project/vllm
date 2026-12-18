# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in routed-expert counting for Ergo
(`kernel_config.amd_kernels.ergo_expert_counts=<dir>`; None: the model never
imports this module), the input of `expert_placement_plan`.

Per forward step and MoE layer, the number of (token, expert) pairs the router
sends to each expert, by checkpoint expert id (under an
`ergo_expert_placement`, the ids are mapped back when written).

Only forwards that run eagerly are counted: the prefill-carrying steps above
the CUDA graph capture size, which run the `moe_fused_ep` route and on which
the per-rank expert load matters most. Steps replayed from CUDA graphs (decode)
add nothing; with CUDA graphs, the steps before the first capture (profile
and warm-up runs) are dropped. Rows routed on the rank's own token shard are
counted by every rank, rows that every TP rank routes alike by TP rank 0 only,
so the ranks' files add up to the model's counts.

A step starts when a layer at or below the previous layer runs (every rank
advances its steps alike, so the ranks' files line up). The counts accumulate
in one GPU buffer `[MAX_STEPS, layers, experts]` (int32, no host
synchronization). The recorded steps are written to
`<dir>/expert_counts_rank<rank>_<chunk>.npz` (`counts [S, L, E]`,
`layer_ids [L]`): rewritten every `WRITE_INTERVAL_S` at a step start, and
finally when the buffer is full (the next chunk starts) and at exit.
"""

import atexit
import os
import time

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

MAX_STEPS = 1024
MAX_LAYERS = 64
WRITE_INTERVAL_S = 60.0


class ExpertCounter:
    """The routed-expert counts of one process."""

    def __init__(self, out_dir: str, rank: int, tp_rank: int) -> None:
        self.out_dir = out_dir
        self.rank = rank
        self.tp_rank = tp_rank
        # layer id -> (buffer row, checkpoint expert of each expert id or None)
        self.layers: dict[int, tuple[int, np.ndarray | None]] = {}
        self.n_experts = 0
        self.buf: torch.Tensor | None = None
        self.step = -1
        self.last_layer = MAX_LAYERS
        self.chunk = 0
        self.last_write = 0.0
        # steps before the first CUDA graph capture are dropped
        self.restart = False
        self.exit_registered = False

    def register(
        self, layer_id: int, n_experts: int, perm: torch.Tensor | None
    ) -> None:
        if layer_id in self.layers:
            return
        if len(self.layers) >= MAX_LAYERS or (
            self.n_experts and n_experts != self.n_experts
        ):
            logger.warning("Ergo expert counts: not counting layer %d", layer_id)
            return
        self.n_experts = n_experts
        p = None if perm is None else perm.cpu().numpy()
        self.layers[layer_id] = (len(self.layers), p)

    def count(self, layer_id: int, topk_ids: torch.Tensor, sharded: bool) -> None:
        """Add one MoE layer's routed pairs (`topk_ids [rows, top_k]`, ids < 0
        skipped). `sharded`: the rows are this rank's token shard; otherwise
        every TP rank routes the same rows and TP rank 0 counts them."""
        if layer_id not in self.layers:
            return
        if topk_ids.is_cuda and torch.cuda.is_current_stream_capturing():
            self.restart = True
            return
        if self.buf is None or self.restart:
            if self.buf is None:
                self.buf = torch.zeros(
                    MAX_STEPS,
                    MAX_LAYERS,
                    self.n_experts,
                    dtype=torch.int32,
                    device=topk_ids.device,
                )
                if not self.exit_registered:
                    atexit.register(self._at_exit)
                    self.exit_registered = True
            else:
                self.buf.zero_()
            self.restart = False
            self.step = -1
            self.last_layer = MAX_LAYERS
            self.last_write = time.monotonic()
        if layer_id <= self.last_layer:
            if self.step + 1 == MAX_STEPS:
                self.flush()
            elif time.monotonic() - self.last_write >= WRITE_INTERVAL_S:
                self.write()
            self.step += 1
        self.last_layer = layer_id
        if not sharded and self.tp_rank != 0:
            return
        ids = topk_ids.reshape(-1).long()
        valid = (ids >= 0).to(torch.int32)
        self.buf[self.step, self.layers[layer_id][0]].scatter_add_(
            0, ids.clamp(min=0), valid
        )

    def snapshot(self) -> dict[str, np.ndarray]:
        """The recorded steps by checkpoint expert id."""
        assert self.buf is not None
        steps = self.step + 1
        ids = sorted(self.layers)
        c = self.buf[:steps].cpu().numpy()
        counts = np.zeros((steps, len(ids), self.n_experts), dtype=np.int64)
        for i, lid in enumerate(ids):
            row, perm = self.layers[lid]
            if perm is None:
                counts[:, i] = c[:, row]
            else:
                # expert id j is checkpoint expert perm[j]
                counts[:, i, perm] = c[:, row]
        return {"counts": counts, "layer_ids": np.array(ids, dtype=np.int64)}

    def write(self) -> str | None:
        """Write the recorded steps to the current chunk's file."""
        if self.buf is None or self.step < 0:
            return None
        self.last_write = time.monotonic()
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(
            self.out_dir, f"expert_counts_rank{self.rank}_{self.chunk:04d}.npz"
        )
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **self.snapshot())
        os.replace(tmp, path)
        return path

    def flush(self) -> str | None:
        """Write the recorded steps and start the next chunk."""
        path = self.write()
        if path is not None:
            assert self.buf is not None
            self.chunk += 1
            self.buf.zero_()
            self.step = -1
            self.last_layer = MAX_LAYERS
        return path

    def _at_exit(self) -> None:
        try:
            self.flush()
        except Exception as e:
            logger.warning("Ergo expert counts: final write failed: %s", e)


_COUNTER: ExpertCounter | None = None


def counter(out_dir: str, rank: int, tp_rank: int) -> ExpertCounter:
    """The process's counter."""
    global _COUNTER
    if _COUNTER is None:
        _COUNTER = ExpertCounter(out_dir, rank, tp_rank)
        logger.info("Ergo expert counts: counting routed experts into %s", out_dir)
    return _COUNTER
