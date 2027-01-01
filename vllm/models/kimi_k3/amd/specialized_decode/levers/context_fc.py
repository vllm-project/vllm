# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep the DSpark local context projection with the C1 target graph."""

from dataclasses import dataclass
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.specialized_decode.levers import context_cat

logger = init_logger(__name__)


def projection(spec):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.models.kimi_k3.amd.specialized_decode.levers.tpgather import (
        TPShardedFC,
    )
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    if (
        type(spec) is not DSparkSpeculator
        or spec.max_num_reqs != 1
        or spec.num_speculative_steps != 7
        or spec.num_query_per_req != 7
        or not spec.sample_from_anchor
        or spec.dp_size != 1
        or spec.dcp_size != 1
        or spec.pcp_manager is not None
        or getattr(spec, "_sd_side", None) is None
    ):
        return None
    fc = getattr(spec.model.model, "fc", None)
    if (
        type(fc) is not TPShardedFC
        or not isinstance(fc.quant_method, UnquantizedLinearMethod)
        or fc.weight.shape != (896, 35840)
        or fc.weight.dtype != torch.bfloat16
        or not fc.weight.is_cuda
        or not fc.weight.is_contiguous()
    ):
        return None
    return fc


@dataclass
class LocalContext:
    fc: Any
    weight: torch.Tensor
    address: int
    aux: tuple[int, ...]
    local: torch.Tensor


def project(fc, output):
    # Only local work here. Keep the low-latency IPC all-gather in its
    # original side-stream order on every rank, independent of this option.
    if fc is None or not isinstance(output, tuple) or len(output) != 2:
        return None
    aux = output[1]
    if (
        not isinstance(aux, (tuple, list))
        or len(aux) != 5
        or any(
            x.shape != (8, 7168)
            or x.dtype != torch.bfloat16
            or x.device != fc.weight.device
            or not x.is_contiguous()
            for x in aux
        )
    ):
        return None
    local = context_cat.take_local(fc, output[0], aux)
    if local is not None:
        logger.info_once("K31_CONTEXT_MIDDLE captured local FC alongside final Pair4")
    else:
        # The private concatenation belongs to this graph. The speculator's
        # persistent staging buffer remains available to all fallback paths.
        packed = context_cat.take(fc, output[0], aux)
        if packed is None:
            packed = torch.cat(aux, dim=-1)
        elif torch.cuda.is_current_stream_capturing():
            logger.info_once(
                "K31_CONTEXT_CAT captured the final AttnRes and DSpark pack"
            )
        local = fc.quant_method.apply(fc, packed)
    if (
        local.shape != (8, 896)
        or local.dtype != torch.bfloat16
        or local.device != fc.weight.device
        or not local.is_contiguous()
    ):
        return None
    return LocalContext(
        fc, fc.weight, fc.weight.data_ptr(), tuple(x.data_ptr() for x in aux), local
    )


def local(runner, state):
    from vllm.models.kimi_k3.amd.specialized_decode.levers.target_head import (
        for_batch,
    )

    head = for_batch(runner.cudagraph_manager, state.input_batch)
    if head is None or head.context is None or head.model is not runner.model:
        return None
    ctx = head.context
    fc = runner.speculator.model.model.fc
    aux = state.aux_hidden_states
    if (
        fc is not ctx.fc
        or fc.weight is not ctx.weight
        or fc.weight.data_ptr() != ctx.address
        or len(aux) != len(ctx.aux)
        or any(
            x.shape != (8, 7168)
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.data_ptr() != ptr
            for x, ptr in zip(aux, ctx.aux)
        )
    ):
        return None
    return ctx.local


def consume(runner, state, side):
    value = local(runner, state)
    if value is None:
        return None
    gathered = side.ag.gather_last(value)
    if gathered is not None:
        logger.info_once("K31_CONTEXT_FC consumed the target graph's local DSpark FC")
    return gathered
