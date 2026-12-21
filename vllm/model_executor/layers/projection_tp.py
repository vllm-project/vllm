# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DP-axis projections. The token owner keeps its attention and recurrent state."""

import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import torch
import torch.nn.functional as F

from vllm.config import CUDAGraphMode, ParallelGroup
from vllm.distributed import (
    GroupCoordinator,
    get_dp_group,
    get_tp_group,
    peek_tp_group_for_parallel_group,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

_idle_projection: ContextVar[bool] = ContextVar("idle_projection", default=False)


@contextmanager
def idle_projection_context(idle: bool) -> Iterator[None]:
    """An idle DP rank joins the collectives without contributing real rows."""
    token = _idle_projection.set(idle)
    try:
        yield
    finally:
        _idle_projection.reset(token)


def projection_group(name: ParallelGroup, prefix: str) -> GroupCoordinator | None:
    if peek_tp_group_for_parallel_group(name) is None:
        return None
    # An out-of-tree linear implementation can own the same collectives.
    if name in current_platform.get_native_projection_tp_groups():
        return None
    from vllm.compilation.backends import model_tag

    if model_tag != "backbone":
        return None
    parts = prefix.split(".")
    if "layers" not in parts or any(
        p in parts for p in ("vision", "vision_tower", "visual", "vision_model", "mtp")
    ):
        return None
    return get_tp_group(name)


def mlp_group(prefix: str) -> GroupCoordinator | None:
    leaf = prefix.rpartition(".")[-1]
    if leaf == "mlp":
        return projection_group(ParallelGroup.MLP, prefix)
    if leaf in ("shared_experts", "shared_expert"):
        return projection_group(ParallelGroup.SHARED_EXPERT, prefix)
    return None


def projection_token_counts(group: GroupCoordinator) -> tuple[int, int] | None:
    # Split MLPs can call the gather/scatter helpers while tracing. Never
    # specialize a graph on one step's host metadata. Whole DPProjection
    # calls resolve the live counts inside the opaque op at execution time.
    if torch.compiler.is_compiling() or not is_forward_context_available():
        return None
    ctx = get_forward_context()
    if ctx.cudagraph_runtime_mode != CUDAGraphMode.NONE or ctx.dp_metadata is None:
        # The graph bucket is already uniform across DP.
        return None
    local, capacity = ctx.dp_metadata.token_counts(
        get_dp_group().rank_in_group, group.world_size
    )
    return local, max(1, capacity)


def pad_projection_input(x: torch.Tensor, group: GroupCoordinator) -> torch.Tensor:
    counts = projection_token_counts(group)
    if counts is None:
        return x
    _, capacity = counts
    n = x.shape[0]
    if n > capacity:
        raise ValueError(f"Projection has {n} rows but DP capacity is {capacity}.")
    if _idle_projection.get():
        # Never send uninitialized dummy activations to the other owners.
        return x.new_zeros((capacity, x.shape[1]))
    return F.pad(x, (0, 0, 0, capacity - n)) if n < capacity else x


def gather_projection_input(x: torch.Tensor, group: GroupCoordinator) -> torch.Tensor:
    return group.all_gather(pad_projection_input(x, group).contiguous(), dim=0)


def exchange_projection_input(x: torch.Tensor, group: GroupCoordinator) -> torch.Tensor:
    """Transpose [local token, global channel] to [global token, local channel]."""
    x = pad_projection_input(x, group)
    rows, width = x.shape
    local_width = width // group.world_size
    send = x.reshape(rows, group.world_size, local_width).transpose(0, 1)
    return group.all_to_all_single(send.contiguous().view(-1, local_width))


def scatter_projection_output(
    partial: torch.Tensor, group: GroupCoordinator, num_tokens: int | None = None
) -> torch.Tensor:
    local = group.reduce_scatter(partial, dim=0)
    if num_tokens is None:
        counts = projection_token_counts(group)
        if counts is None:
            return local
        num_tokens = counts[0]
    return local[:num_tokens]


def register_output_projection(
    layer: torch.nn.Module, group: GroupCoordinator
) -> "DPProjection":
    def project(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        sharded = exchange_projection_input(x, group)
        bias = None if group.rank_in_group or layer.skip_bias_add else layer.bias
        partial = layer.quant_method.apply(layer, sharded, bias=bias)
        return scatter_projection_output(partial, group, x.shape[0])

    return DPProjection(layer, layer.prefix, layer.output_size, project)


def register_gate_projection(
    layer: torch.nn.Module, group: GroupCoordinator
) -> "DPProjection":
    def project(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        full = gather_projection_input(x, group)
        local = layer.quant_method.apply(layer, full, bias=layer.bias)
        received = group.all_to_all_single(local)
        return (
            received.view(group.world_size, -1, local.shape[-1])[:, : x.shape[0]]
            .transpose(0, 1)
            .reshape(x.shape[0], layer.output_size)
        )

    return DPProjection(layer, layer.prefix, layer.output_size, project)


_PROJECTIONS: weakref.WeakValueDictionary[str, "DPProjection"] = (
    weakref.WeakValueDictionary()
)


def _dp_projection(x: torch.Tensor, key: str, output_size: int) -> torch.Tensor:
    return _PROJECTIONS[key].run(x)


def _dp_projection_fake(x: torch.Tensor, key: str, output_size: int) -> torch.Tensor:
    return x.new_empty((x.shape[0], output_size))


direct_register_custom_op(
    op_name="dp_projection", op_func=_dp_projection, fake_impl=_dp_projection_fake
)


class DPProjection:
    """Keep the dynamic peer capacity internal to a shape-preserving graph op."""

    def __init__(
        self,
        owner: Any,
        prefix: str,
        output_size: int,
        run: Callable[[Any, torch.Tensor], torch.Tensor],
    ) -> None:
        self._owner = weakref.ref(owner)
        self._run = run
        self.prefix = prefix
        self.output_size = output_size
        # Keep projections outside the attention/KV registry. Distinct live
        # models can use the same checkpoint names in a single process.
        self.key = prefix
        i = 0
        while self.key in _PROJECTIONS:
            i += 1
            self.key = f"{prefix}:{i}"
        _PROJECTIONS[self.key] = self

    def __deepcopy__(self, memo):
        owner = self._owner()
        return DPProjection(
            memo.get(id(owner), owner), self.prefix, self.output_size, self._run
        )

    def run(self, x: torch.Tensor) -> torch.Tensor:
        owner = self._owner()
        if owner is None:
            raise RuntimeError(f"Projection {self.key} is no longer live.")
        return self._run(owner, x)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if torch.compiler.is_compiling():
            return torch.ops.vllm.dp_projection(x, self.key, self.output_size)
        return self.run(x)


def register_mlp_projection(
    mlp: torch.nn.Module,
    prefix: str,
    *,
    group: GroupCoordinator | None = None,
) -> DPProjection | None:
    """Bind a pair of local linears, optionally on a backend-selected group."""
    if group is None:
        group = mlp_group(prefix)
    if group is None:
        return None

    def project(mlp: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        full = gather_projection_input(x, group)
        gate_up, _ = mlp.gate_up_proj(full)
        partial, _ = mlp.down_proj(mlp.act_fn(gate_up))
        return scatter_projection_output(partial, group, x.shape[0])

    return DPProjection(mlp, prefix, mlp.down_proj.output_size, project)


class PackedProjection:
    """Head-sharded slices and replicated slices in one fused column GEMM.

    A smaller, nested DP subgroup repeats its head shards inside the larger
    group. Each replica sends a distinct slice so every column travels once.
    """

    def __init__(
        self,
        widths: list[int],
        groups: tuple[GroupCoordinator | None, ...],
        padding: int = 0,
    ) -> None:
        self.group = max(
            (g for g in groups if g is not None), key=lambda g: g.world_size
        )
        self.widths = widths
        self.padding = padding
        self.block_offsets: list[int] | None = None
        self.counts = [g.world_size if g else 1 for g in groups]
        self.ranks = [g.rank_in_group if g else 0 for g in groups]
        if any(self.group.world_size % size for size in self.counts):
            raise ValueError("Packed projection TP sizes must divide the largest size.")
        if any(width % size for width, size in zip(widths, self.counts, strict=True)):
            raise ValueError("Packed projection width must divide evenly across ranks.")
        self.local = [width // size for width, size in zip(widths, self.counts)]
        self.sharded = [i for i, size in enumerate(self.counts) if size > 1]
        size = self.group.world_size
        self.send_widths = [self.widths[i] // size for i in self.sharded]
        self.send_slices = []
        self.receive_order = {}
        for i, width in zip(self.sharded, self.send_widths):
            if self.widths[i] % size:
                raise ValueError("Packed columns must divide the exchange group.")
            copies = size // self.counts[i]
            offset = (self.group.rank_in_group // self.counts[i]) * width
            self.send_slices.append(slice(offset, offset + width))
            self.receive_order[i] = [
                k * self.counts[i] + j
                for j in range(self.counts[i])
                for k in range(copies)
            ]

    @property
    def output_sizes(self) -> list[int]:
        # MergedColumnParallelLinear divides all checkpoint widths by one size.
        return [size * self.group.world_size for size in self.local]

    def __deepcopy__(self, memo):
        # An immutable layout refers to this rank's live process group.
        return self

    def align_block_scales(self, block_n: int) -> None:
        # Each checkpoint matrix has its own scales. A short beta projection
        # between two aligned matrices must not share a GEMM block with either.
        # Move its *physical* rows to the end, preserving the parameter shapes.
        tails = [i for i, width in enumerate(self.local) if width % block_n]
        if len(tails) > 1 or any(
            self.counts[i] > 1 and self.widths[i] > block_n for i in tails
        ):
            raise ValueError(
                "Packed DP projection cannot split quantization blocks across "
                f"shards (local widths {self.local}, block size {block_n})."
            )
        order = [i for i in range(len(self.local)) if i not in tails] + tails
        offsets = [0] * len(order)
        start = 0
        for i in order:
            offsets[i] = start
            start += self.local[i]
        self.block_offsets = offsets

    @staticmethod
    def for_layer(
        prefix: str, widths: list[int], padding: int
    ) -> "PackedProjection | None":
        name = prefix.rpartition(".")[-1]
        if name == "in_proj_qkvbfg_a":
            q = projection_group(ParallelGroup.QKV_IPROJ, prefix)
            if q:
                return PackedProjection(widths, (q, q, q, q, None, None))
        elif name == "in_proj_qkvgfab":
            q = projection_group(ParallelGroup.QKV_IPROJ, prefix)
            if len(widths) == 5:
                # Low-rank gates run independently after their g_a projection.
                return PackedProjection(widths, (q, q, q, q, None)) if q else None
            g = projection_group(ParallelGroup.G_PROJ, prefix)
            if q or g:
                return PackedProjection(widths, (q, q, q, g, None, q), padding)
        elif name in ("fused_qkv_a_g_proj", "fused_qkv_a_proj") and len(widths) == 3:
            g = projection_group(ParallelGroup.G_PROJ, prefix)
            if g:
                return PackedProjection(widths, (None, None, g))
        return None

    def bind(self, layer: torch.nn.Module) -> DPProjection:
        if layer.bias is not None and layer.skip_bias_add:
            raise ValueError("Packed DP projections cannot return a sharded bias.")

        def project(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
            full = gather_projection_input(x, self.group)
            packed = layer.quant_method.apply(layer, full, bias=layer.bias)
            return self.restore(packed, x.shape[0])

        return DPProjection(
            layer, layer.prefix, sum(self.widths) + self.padding, project
        )

    def restore(self, packed: torch.Tensor, n: int) -> torch.Tensor:
        group = self.group
        rows = packed.shape[0] // group.world_size
        start = group.rank_in_group * rows
        if self.block_offsets is None:
            parts = packed[:, : sum(self.local)].split(self.local, dim=-1)
        else:
            parts = tuple(
                packed.narrow(1, offset, width)
                for offset, width in zip(self.block_offsets, self.local)
            )
        send = torch.cat(
            [parts[i][:, s] for i, s in zip(self.sharded, self.send_slices)], dim=-1
        )
        received = group.all_to_all_single(send)
        chunks = received.view(group.world_size, rows, send.shape[-1])[:, :n]
        columns = iter(chunks.split(self.send_widths, dim=-1))
        out = []
        for i, part in enumerate(parts):
            if self.counts[i] == 1:
                out.append(part.narrow(0, start, n))
            else:
                shards = next(columns).unbind(0)
                out.extend(shards[r] for r in self.receive_order[i])
        if self.padding:
            out.append(packed.new_zeros((n, self.padding)))
        return torch.cat(out, dim=-1)
