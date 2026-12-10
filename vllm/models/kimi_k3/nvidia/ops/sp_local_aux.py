# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Drafter aux hidden states kept on their sequence shards (Kimi K3 under SP).

Under sequence parallelism the model ends with one all-gather of `[hidden | aux_1
.. aux_n]` so every TP rank holds every row's aux states, and the drafter then
projects all rows on every rank. When the speculator opts in
(`enable_sp_local_aux`, `vllm/v1/worker/gpu/spec_decode/sharded_aux.py`) and the
sm107_specialized prefill is selected, a large eager step instead gathers only the
final hidden states and hands the drafter the local aux shards as a
`SequenceShardedAux`: each rank projects its own shard's rows and all-gathers the
projected rows. Small steps and every step that runs, warms up or captures a CUDA
graph (forward context cudagraph_runtime_mode != NONE) keep the packed gather.
"""

import torch

from vllm.v1.worker.gpu.spec_decode.sharded_aux import SequenceShardedAux

# Steps of at least this many rows hand over sequence-shard aux states.
MIN_TOKENS = 4096

__all__ = ["MIN_TOKENS", "SequenceShardedAux", "use_local_aux"]


def use_local_aux(num_rows: int) -> bool:
    """Local aux shards only for eager steps of >= MIN_TOKENS rows. A step that
    runs (or warms up / captures) a CUDA graph keeps the packed gather, so the
    graph's persistent aux outputs hold every row (store_capture_output) and
    piecewise capture sizes may exceed MIN_TOKENS."""
    if num_rows < MIN_TOKENS or torch.cuda.is_current_stream_capturing():
        return False
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    return not (
        is_forward_context_available()
        and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE
    )
