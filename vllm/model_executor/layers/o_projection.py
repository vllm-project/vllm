# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Output weight shards inside one attention TP rank."""

from contextlib import ExitStack
from copy import copy
from enum import Enum, auto

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from vllm.config import get_cached_compilation_config, get_current_vllm_config
from vllm.distributed import ProjectionGroup, get_tp_group
from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import direct_register_custom_op


class OProjectionMode(Enum):
    LOCAL_WEIGHT = auto()
    FULL_WEIGHT = auto()
    EXCHANGE_TOKENS = auto()
    ALL_TO_ALL = auto()


def projection_mode(
    *, has_prefill: bool, decode_sharded: bool, dp_size: int
) -> OProjectionMode:
    """All peers must agree on has_prefill before entering any layer."""
    if has_prefill:
        return OProjectionMode.FULL_WEIGHT
    if dp_size > 1:
        return OProjectionMode.ALL_TO_ALL
    if decode_sharded:
        return OProjectionMode.EXCHANGE_TOKENS
    return OProjectionMode.LOCAL_WEIGHT


def _project(
    x: torch.Tensor, scale: torch.Tensor | None, key: str, width: int
) -> torch.Tensor:
    layer = get_forward_context().no_compile_layers[key]
    return layer.o_projection.project(layer, x, scale)


def _project_fake(
    x: torch.Tensor, scale: torch.Tensor | None, key: str, width: int
) -> torch.Tensor:
    dtype = torch.bfloat16 if scale is not None else x.dtype
    return x.new_empty((x.shape[0], width), dtype=dtype)


# Peer row counts can vary independently of the shape seen by Dynamo.
direct_register_custom_op(
    op_name="project_rows", op_func=_project, fake_impl=_project_fake
)


class OProjection:
    """Run one row projection, optionally preceded by a grouped wo_a.

    The weight rank indexes TP x DP-subgroup x PCP. Token collectives
    run only over the inner dimensions. TP reduction remains independent.
    """

    def __init__(self, layout: ProjectionGroup, prefix: str):
        self.layout = layout
        self.group = layout.tokens
        pc = get_current_vllm_config().parallel_config
        self.decode_sharded = pc.pcp_shard_decode_requests
        self.key = prefix + ".project_rows"
        self.wo_a: nn.Module | None = None
        self.pending: list[tuple[dist.Work, nn.Module, str, torch.Tensor, int]] = []
        self.full: list[nn.Module] = []

    def bind(self, layer: nn.Module) -> None:
        if layer.prefix:
            layers = get_cached_compilation_config().static_forward_context
            if self.key in layers:
                raise ValueError(f"Duplicate projection {self.key}")
            layers[self.key] = layer

    def _start(self, layer: nn.Module, *, column: bool) -> None:
        # A private view keeps the registered checkpoint shards intact even
        # when the attention kernel fails before the projection is reached.
        view = copy(layer)
        view._parameters = layer._parameters.copy()
        view._buffers = layer._buffers.copy()
        self.full.append(view)
        width = self.group.world_size
        view.tp_size //= width
        view.tp_rank //= width
        if column:
            view.output_size_per_partition *= width
            view.n_local_groups *= width
        else:
            view.input_size_per_partition *= width
        for name in ("weight", "weight_scale", "weight_scale_inv"):
            part = getattr(layer, name, None)
            if part is None:
                continue
            if name != "weight" and part.ndim < 2:
                # A per-tensor checkpoint scale is replicated.
                continue
            dim = 0 if column else 1
            if (
                name == "weight"
                and not column
                and part.shape[1] != layer.input_size_per_partition
            ):
                if part.shape[0] != layer.input_size_per_partition:
                    raise ValueError("Unsupported packed O projection weight layout")
                dim = 0
            shard = part.movedim(dim, 0).contiguous()
            shape = (shard.shape[0] * width, *shard.shape[1:])
            # Sequential layers in one step reuse a single staging allocation.
            ctx = get_forward_context()
            pool = ctx.o_proj_buffers
            assert pool is not None
            key = (column, name, shape, shard.dtype, shard.device)
            if key not in pool:
                pool[key] = shard.new_empty(shape)
            result = pool[key]
            work = dist.all_gather_into_tensor(
                result, shard, group=self.group.device_group, async_op=True
            )
            self.pending.append((work, view, name, result, dim))

    def prefetch(self, layer: nn.Module) -> None:
        if torch.compiler.is_compiling():
            return
        ctx = get_forward_context()
        if not ctx.o_proj_prefill or self.full:
            return
        assert ctx.o_proj_cleanup is not None
        ctx.o_proj_cleanup.callback(self.release)
        if self.wo_a is not None:
            self._start(self.wo_a, column=True)
        self._start(layer, column=False)

    def _wait(self) -> None:
        while self.pending:
            work, view, name, result, dim = self.pending.pop(0)
            work.wait()
            tensor = result.movedim(0, dim).contiguous()
            if name in view._parameters:
                view._parameters[name] = nn.Parameter(tensor, requires_grad=False)
            else:
                setattr(view, name, tensor)

    def release(self) -> None:
        # Also drain later gathers if attention or one wait failed.
        self.full.clear()
        with ExitStack() as stack:
            while self.pending:
                work, *_ = self.pending.pop()
                stack.callback(work.wait)

    def _exchange(
        self, x: torch.Tensor, mode: OProjectionMode, rows: int
    ) -> torch.Tensor:
        # [rows, groups, ...] for wo_a, [rows, hidden] otherwise.
        width = self.group.world_size
        if mode == OProjectionMode.LOCAL_WEIGHT:
            return x.chunk(width, dim=1)[self.group.rank_in_group].contiguous()
        if rows < x.shape[0]:
            raise ValueError("O projection input exceeds the agreed token capacity")
        if rows > x.shape[0]:
            x = F.pad(x, (0, 0) * (x.ndim - 1) + (0, rows - x.shape[0]))
        if mode == OProjectionMode.EXCHANGE_TOKENS:
            gathered = self.group.all_gather(x.contiguous(), dim=0)
            return gathered.chunk(width, dim=1)[self.group.rank_in_group].contiguous()
        send = x.unflatten(1, (width, x.shape[1] // width)).transpose(0, 1).contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=self.group.device_group)
        return recv.flatten(0, 1)

    def project(
        self, layer: nn.Module, x: torch.Tensor, scale: torch.Tensor | None = None
    ):
        mode = projection_mode(
            has_prefill=get_forward_context().o_proj_prefill,
            decode_sharded=self.decode_sharded,
            dp_size=self.layout.dp_size,
        )
        rows = x.shape[0]
        full = mode == OProjectionMode.FULL_WEIGHT
        if full:
            self.prefetch(layer)
            self._wait()
            layer = self.full[-1]
        else:
            capacity = self.layout.token_capacity(rows)
            x = self._exchange(x, mode, capacity)
            if scale is not None:
                scale = self._exchange(scale, mode, capacity)
        if self.wo_a is not None:
            wo_a = self.full[0] if full else self.wo_a
            x = wo_a.apply_shards(x, scale)
        bias = layer.bias if layer.tp_rank == 0 and not layer.skip_bias_add else None
        y = layer.quant_method.apply(layer, x, bias=bias)
        if full:
            self.release()
        elif mode == OProjectionMode.LOCAL_WEIGHT:
            y = self.group.all_reduce(y)
        else:
            result = y.new_empty((capacity, y.shape[1]))
            dist.reduce_scatter_tensor(
                result, y.contiguous(), group=self.group.device_group
            )
            y = result[:rows]
        tp = get_tp_group()
        return tp.all_reduce(y) if layer.reduce_results and tp.world_size > 1 else y

    def __call__(
        self, layer: nn.Module, x: torch.Tensor, scale: torch.Tensor | None = None
    ):
        if torch.compiler.is_compiling():
            return torch.ops.vllm.project_rows(x, scale, self.key, layer.output_size)
        return self.project(layer, x, scale)
