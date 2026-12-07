# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tracing a model's weight loaders on zero-storage checkpoint tensors.

A `TraceTensor` stands in for one checkpoint tensor while `load_weights`
runs. View ops (`VIEW_OPS`) return a child that knows, as a meta view over
the checkpoint tensor, where each of its elements sits in that tensor.
What a trace cannot settle by itself (`copy_` from it, ops outside
`VIEW_OPS`, value reads) it hands to the bake's `_PlanSink` (`bake.py`),
which decides what each means for the plan; nothing moves data.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
from torch.utils import _pytree as pytree

if TYPE_CHECKING:
    from .bake import _PlanSink

__all__ = ["TraceTensor", "VIEW_OPS"]

# Pure views of their source; ``contiguous`` copies but keeps each element.
VIEW_OPS = frozenset(
    {
        torch.Tensor.narrow,
        torch.Tensor.view,
        torch.Tensor.view_as,
        torch.Tensor.reshape,
        torch.Tensor.reshape_as,
        torch.Tensor.__getitem__,
        torch.Tensor.unsqueeze,
        torch.Tensor.squeeze,
        torch.Tensor.transpose,
        torch.Tensor.t,
        torch.Tensor.permute,
        torch.Tensor.flatten,
        torch.Tensor.unflatten,
        torch.Tensor.contiguous,
        torch.Tensor.chunk,
        torch.Tensor.split,
        torch.Tensor.unbind,
        torch.Tensor.detach,  # the method only; `torch.detach` has no caller in vllm
    }
)

_REPEATS = frozenset({torch.Tensor.repeat_interleave, torch.repeat_interleave})

# Calls that need the tensor's values on the host.
_VALUE_READS = frozenset(
    {
        torch.Tensor.item,
        torch.Tensor.tolist,
        torch.Tensor.numpy,
        torch.Tensor.__bool__,
        torch.Tensor.__int__,
        torch.Tensor.__float__,
        torch.Tensor.__index__,
    }
)


def _is_basic_index(index: object) -> bool:
    """Whether `index` holds only ints, int slices, None and Ellipsis."""
    parts = index if isinstance(index, tuple) else (index,)
    for x in parts:
        if isinstance(x, slice):
            if not all(v is None or type(v) is int for v in (x.start, x.stop, x.step)):
                return False
        elif not (x is None or x is Ellipsis or type(x) is int):
            return False
    return True


class TraceTensor(torch.Tensor):
    """Zero-storage meta tensor that records how a loader slices a checkpoint
    tensor.

    `_geom` is a meta view over a contiguous meta tensor of the checkpoint
    shape: its offset and strides say which checkpoint element each element of
    this tensor is. It is `None` (and `_lost` says why) once this tensor
    is no longer a view of the checkpoint tensor. `_sink` is the bake that
    owns the trace. After `repeat_interleave(r, d)`, `_geom` views a virtual
    contiguous tensor of the repeated shape and `_rep` is (the geometry
    before the repeat, d, r).
    """

    # Declared at class scope so mypy can infer attribute types on instances
    # built via ``_make_wrapper_subclass``.
    _name: str
    _sink: "_PlanSink"
    _geom: torch.Tensor | None
    _lost: str | None
    _rep: tuple[torch.Tensor, int, int] | None

    @staticmethod
    def __new__(
        cls,
        name: str,
        shape: torch.Size,
        dtype: torch.dtype,
        sink: "_PlanSink",
        geom: torch.Tensor | None,
        lost: str | None = None,
        rep: tuple[torch.Tensor, int, int] | None = None,
    ) -> "TraceTensor":
        t = torch.Tensor._make_wrapper_subclass(
            cls, shape, dtype=dtype, device="meta", requires_grad=False
        )
        t._name = name
        t._sink = sink
        t._geom = geom
        t._lost = lost
        t._rep = rep
        return t

    @classmethod
    def checkpoint(
        cls, name: str, shape: torch.Size, dtype: torch.dtype, sink: "_PlanSink"
    ) -> "TraceTensor":
        """The whole checkpoint tensor `name`."""
        return cls(
            name, shape, dtype, sink, torch.empty(shape, dtype=dtype, device="meta")
        )

    @classmethod
    def __torch_function__(cls, func, types, args: tuple = (), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.Tensor.copy_:
            src = args[1] if len(args) > 1 else kwargs.get("src")
            if isinstance(src, cls) and not isinstance(args[0], cls):
                return src._sink.accept_copy(args[0], src)
        if func is torch.Tensor.__setitem__ and len(args) == 3:
            # `dst[index] = src` is `dst[index].copy_(src)` for a basic index;
            # any other index goes to dispatch unevaluated.
            dst, index, src = args
            if (
                isinstance(src, cls)
                and not isinstance(dst, cls)
                and _is_basic_index(index)
            ):
                with torch._C.DisableTorchFunctionSubclass():
                    view = dst[index]
                if view._is_view() and view.untyped_storage()._cdata == (
                    dst.untyped_storage()._cdata
                ):
                    src._sink.accept_copy(view, src)
                    return None
        self_ = args[0] if args else None
        if isinstance(self_, cls):
            if func in VIEW_OPS:
                return self_._view(func, args[1:], kwargs)
            if func in _REPEATS and self_._repeatable(args[1:], kwargs):
                return self_._repeat(*args[1:], **kwargs)
            if func is torch.Tensor.to and self_._is_noop_to(args[1:], kwargs):
                return self_
            if func in _VALUE_READS:
                return self_._sink.value_read(self_)
        # Metadata reads are answered by the wrapper subclass and stop here; ops
        # that need data fall through to __torch_dispatch__.
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)

    def _is_noop_to(self, args: tuple, kwargs: dict) -> bool:
        """`.to()` that keeps the dtype, such as `.to(param.device)`: a
        device move keeps every byte, and a trace has no device to move
        from."""
        kwargs = {k: v for k, v in kwargs.items() if k != "copy"}
        try:
            _, dtype, _, _ = torch._C._nn._parse_to(*args, **kwargs)
        except (TypeError, RuntimeError):
            return False
        return dtype is None or dtype == self.dtype

    def _repeatable(self, args: tuple, kwargs: dict) -> bool:
        """`repeat_interleave(int, int)` of a view not repeated before; any
        other goes to dispatch."""
        if self._geom is None or self._rep is not None:
            return False
        names = ("repeats", "dim")
        if len(args) > 2 or set(kwargs) - set(names[len(args) :]):
            return False
        repeats, dim = (*args, *(kwargs.get(n) for n in names[len(args) :]))
        if type(repeats) is not int or type(dim) is not int:
            return False
        return repeats >= 0 and -self.dim() <= dim < self.dim()

    def _repeat(self, repeats: int, dim: int) -> "TraceTensor":
        """Each element `repeats` times along `dim`, as a view of a virtual
        tensor that `_rep` maps back to this one."""
        assert self._geom is not None
        if repeats == 1:
            return self
        dim = dim % self.dim()
        shape = list(self.shape)
        shape[dim] *= repeats
        with torch._C.DisableTorchFunctionSubclass():
            virtual = torch.empty(shape, dtype=self.dtype, device="meta")
        rep = (self._geom, dim, repeats)
        return TraceTensor(
            self._name, virtual.shape, self.dtype, self._sink, virtual, rep=rep
        )

    def _view(self, func: Callable, args: tuple, kwargs: dict) -> Any:
        """Run the view op on `_geom` for the children's shapes and
        geometry; on a plain meta tensor when that is lost or fails."""
        name = func.__name__
        with torch._C.DisableTorchFunctionSubclass():
            if self._geom is not None and name == "contiguous":
                out: Any = self._geom
            elif self._geom is not None:
                try:
                    out = func(self._geom, *args, **kwargs)
                except Exception:
                    out = None
            else:
                out = None
            lost = self._lost
            if out is None:
                lost = lost or f"{name} that is not a view of the checkpoint tensor"
                meta = torch.empty(self.shape, dtype=self.dtype, device="meta")
                out = func(meta, *args, **kwargs)

        base = self._geom

        def child(o: torch.Tensor) -> "TraceTensor":
            if (
                lost is None
                and base is not None
                and (
                    o.untyped_storage()._cdata != base.untyped_storage()._cdata
                    or o.dtype.itemsize != base.dtype.itemsize
                )
            ):
                reason = f"{name} that copies or reinterprets elements"
                return TraceTensor(
                    self._name, o.shape, o.dtype, self._sink, None, reason
                )
            if lost is not None:
                return TraceTensor(self._name, o.shape, o.dtype, self._sink, None, lost)
            return TraceTensor(
                self._name, o.shape, o.dtype, self._sink, o, rep=self._rep
            )

        if isinstance(out, torch.Tensor):
            return child(out)
        return type(out)(child(o) for o in out)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        # A trace at the aten level means an op outside VIEW_OPS.
        kwargs = kwargs or {}
        leaves = pytree.arg_tree_leaves(*args, **kwargs)
        traces = [a for a in leaves if isinstance(a, cls)]
        return traces[0]._sink.unsupported(func, args, kwargs, traces)
