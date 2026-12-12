# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Capture only segmented communication; consume current mHC tensors directly."""

import threading
from contextlib import contextmanager
from functools import partial

import torch
from b12x.preparation import require_prepared

from .owner_mhc_dma import GeneralOwnerMappedDmaAllReduce


class SharedEagerDmaReplay:
    def __init__(self, pools, workspace, max_rows, device):
        assert not torch.cuda.is_current_stream_capturing()
        self.enabled = False
        self.lock = threading.Lock()
        self.done = torch.cuda.Event()
        self.device = device
        self.graphs = {}
        self.source = torch.zeros((max_rows, 5120), device=device, dtype=torch.bfloat16)
        self.staging_bytes = self.source.numel() * self.source.element_size()
        self.done.record()
        for geometry, pool in pools.items():
            state = require_prepared(pool.plan, "comm.pcie", device)
            state.require_runtime(pool.runtime)
            source = self.source[: geometry.tokens]
            for piece in range(geometry.parts):
                output = workspace[piece * geometry.rows : (piece + 1) * geometry.rows]

                run = partial(
                    GeneralOwnerMappedDmaAllReduce._run_owner_piece_prepared,
                    pool.runtime,
                    source,
                    out=output,
                    state=state,
                    owner_parts=geometry.parts,
                    owner_piece=piece,
                )

                for _ in range(2):
                    run()
                torch.accelerator.synchronize(device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=pool.stream):
                    run()
                graph.replay()
                torch.accelerator.synchronize(device)
                self.graphs[(geometry.tokens, piece)] = graph
        self.done.record()
        self.enabled = True

    @contextmanager
    def stage(self, x):
        # One fixed source slot across geometries; no retained result aliases it.
        with self.lock:
            current = torch.cuda.current_stream(self.device)
            current.wait_event(self.done)
            source = self.source[: x.shape[0]]
            source.copy_(x)
            try:
                yield source
            finally:
                self.done.record(current)
