# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Process-wide capture-end hooks for the CUDA graphs captured in a worker."""

from functools import cache

import torch
from torch.utils.hooks import RemovableHandle

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)


@cache
def maybe_register_small_memset_rewrite() -> RemovableHandle | None:
    """Rewrite the memset nodes of at most 8 KiB in every CUDA graph captured
    in this process into fill kernels, with PyTorch's
    `torch.cuda.graphs.rewrite_small_memsets()`. Since PyTorch 2.15,
    `zero_()` on a small tensor records a memset node, which replays slower
    than a kernel node. Returns None when disabled or when the hook is
    unavailable (PyTorch < 2.17, or no cuda-bindings / CUDA 13.2+ driver)."""
    graphs = torch.cuda.graphs
    if not envs.VLLM_CUDAGRAPH_REWRITE_SMALL_MEMSETS or not hasattr(
        graphs, "rewrite_small_memsets"
    ):
        return None
    try:
        rewrite = graphs.rewrite_small_memsets()
    except RuntimeError as e:
        logger.info("Small memset nodes in CUDA graphs are kept: %s", e)
        return None

    def hook(graph: torch.cuda.CUDAGraph) -> None:
        try:
            rewrite(graph)
        except Exception as e:
            # PyTorch drops the errors of global hooks; the graph keeps its
            # memset nodes and replays correctly.
            logger.warning_once("Could not rewrite CUDA graph memsets: %s", str(e))

    logger.info("CUDA graphs: memset nodes of at most 8 KiB become fill kernels.")
    return graphs.register_graph_capture_end_hook(hook)
