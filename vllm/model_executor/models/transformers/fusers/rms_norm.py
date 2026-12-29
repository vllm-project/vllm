# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RMSNorm fuser: detect the norm structurally and swap in vLLM's fused RMSNorm."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import fx, nn

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.distributed.parallel_state import model_parallel_is_initialized
from vllm.distributed.utils import split_tensor_along_last_dim
from vllm.logger import init_logger
from vllm.model_executor.models.transformers.fusers.base import BaseFuser
from vllm.model_executor.models.transformers.fx_utils import (
    find_node,
    forward_input_count,
    is_op,
    output_value,
    peel,
    trace,
)
from vllm.model_executor.models.transformers.layers import (
    GemmaRMSNorm,
    RMSNorm,
)
from vllm.model_executor.models.transformers.utils import Style

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


def _operand(node: fx.Node, index: int, name: str) -> object | None:
    """Operand `index` of `node`, whether it was passed positionally or as `name`."""
    if len(node.args) > index:
        return node.args[index]
    return node.kwargs.get(name)


def _is_squared(node: object, x: fx.Node) -> bool:
    """`x**2`, `x.square()` or `x * x`, through any dtype casts."""
    node = peel(node)
    if is_op(node, "pow"):
        return (
            peel(_operand(node, 0, "input")) is x and _operand(node, 1, "exponent") == 2
        )
    if is_op(node, "square"):
        return peel(_operand(node, 0, "input")) is x
    if is_op(node, "mul"):
        return (
            peel(_operand(node, 0, "input")) is x
            and peel(_operand(node, 1, "other")) is x
        )
    return False


def _is_inverse_sqrt(node: object) -> bool:
    """Detect `rsqrt(v)`, or the `pow(v, -0.5)` / `v ** -0.5` spelling of it."""
    if is_op(node, "rsqrt"):
        return True
    if is_op(node, "pow"):
        return _operand(node, 1, "exponent") == -0.5
    return False


def _variance_eps(rsqrt: fx.Node, x: fx.Node) -> float | None:
    """`eps` from `rsqrt(mean(x**2, -1) + eps)`, or `None` if not that shape."""
    add = peel(_operand(rsqrt, 0, "input"))
    if not is_op(add, "add"):
        return None
    operands = [_operand(add, 0, "input"), _operand(add, 1, "other")]
    consts = [a for a in operands if isinstance(a, (int, float))]
    nodes = [a for a in operands if isinstance(a, fx.Node)]
    if len(consts) != 1 or len(nodes) != 1:
        return None
    mean = peel(nodes[0])
    if not is_op(mean, "mean"):
        return None
    dim = _operand(mean, 1, "dim")
    dims = dim if isinstance(dim, (list, tuple)) else (dim,)
    if tuple(dims) != (-1,):
        return None
    if not _is_squared(_operand(mean, 0, "input"), x):
        return None
    return float(consts[0])


def _is_one_plus(node: object) -> bool:
    """`1 + weight` in either operand order (marks a zero-centered weight)."""
    node = peel(node)
    if not is_op(node, "add"):
        return False
    return any(
        isinstance(a, (int, float)) and a == 1
        for a in (_operand(node, 0, "input"), _operand(node, 1, "other"))
    )


def _has_trailing_compute(graph: fx.Graph, node: fx.Node) -> bool:
    """Does the forward compute anything after `node` before returning?"""
    value = output_value(graph)
    return value is not None and peel(value) is not node


class TPAwareNormMixin(nn.Module):
    """Mixin for RMSNorms that reconstructs a TP-sharded input before normalizing."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if model_parallel_is_initialized():
            self.tp_size = get_tensor_model_parallel_world_size()
            self.tp_rank = get_tensor_model_parallel_rank()
        else:
            self.tp_size, self.tp_rank = 1, 0

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.tp_size > 1 and x.shape[-1] < (full := self.weight.shape[0]):
            if x.shape[-1] * self.tp_size != full:
                raise ValueError(
                    f"Cannot gather norm of width {full}: a TP-sharded input of "
                    f"width {x.shape[-1]} does not tile it evenly across "
                    f"{self.tp_size} ranks (replicated or uneven sharding)."
                )
            x = tensor_model_parallel_all_gather(x.contiguous())
            x = super().forward(x)
            splits = split_tensor_along_last_dim(x, num_partitions=self.tp_size)
            return splits[self.tp_rank]
        return super().forward(x, residual)


class TPAwareRMSNorm(TPAwareNormMixin, RMSNorm):
    """`RMSNorm` that reconstructs a TP-sharded input before normalizing."""


class TPAwareGemmaRMSNorm(TPAwareNormMixin, GemmaRMSNorm):
    """`GemmaRMSNorm` that reconstructs a TP-sharded input before normalizing."""


@dataclass
class RMSNormFuser(BaseFuser):
    """Fuser for RMSNorm patterns, including Gemma-style zero-centered weights."""

    zero_centered: bool
    """Gemma-style `(1 + weight)` scaling (weight initialised at zero)."""
    source_cls: str
    """Class name of the norm this was matched from (for logging)."""
    eps_attr: str | None = None
    """Attribute holding `eps`, read per instance in `fuse`."""
    eps: float | None = None
    """`eps` itself, when it is not held in an attribute (see `_eps_source`)."""

    def info(self, name: str) -> str:
        norm = "GemmaRMSNorm" if self.zero_centered else "RMSNorm"
        return f"Fused: {name} ({self.source_cls}) -> {norm} (CustomOp)"

    @classmethod
    def match(cls, graph: fx.Graph, module: nn.Module) -> "RMSNormFuser | None":
        """Match a graph to the RMSNorm pattern, returning a fuser if found."""
        if forward_input_count(type(module)) != 1:
            return None
        x = find_node(graph, lambda n: n.op == "placeholder")
        if x is None:
            return None
        # Handle native torch `rms_norm` op.
        rms_norm = find_node(graph, lambda n: is_op(n, "rms_norm"))
        if rms_norm is not None and peel(_operand(rms_norm, 0, "input")) is x:
            if _has_trailing_compute(graph, rms_norm):
                return None
            shape = _operand(rms_norm, 1, "normalized_shape")
            sizes = shape if isinstance(shape, (list, tuple)) else (shape,)
            if len(sizes) != 1:
                return None
            eps_attr, eps = cls._eps_source(graph, module)
            return cls(
                zero_centered=False,
                source_cls=type(module).__name__,
                eps_attr=eps_attr,
                eps=eps,
            )
        # Handle explicit `x * rsqrt(mean(x**2, -1) + eps)` pattern.
        # The rsqrt over the mean-square variance is the spine of the norm.
        rsqrt = None
        for node in graph.nodes:
            if _is_inverse_sqrt(node) and _variance_eps(node, x) is not None:
                rsqrt = node
                break
        if rsqrt is None:
            return None
        # The `x * rsqrt(...)` normalize multiply.
        normalize = find_node(
            graph,
            lambda n: (
                is_op(n, "mul")
                and rsqrt
                in map(peel, (_operand(n, 0, "input"), _operand(n, 1, "other")))
            ),
        )
        if normalize is None:
            return None
        # An optional later `weight * normalized` (or `(1 + weight) * normalized`).
        tail, zero_centered = normalize, False
        for node in graph.nodes:
            if not is_op(node, "mul") or node is normalize:
                continue
            operands = [
                peel(a)
                for a in (_operand(node, 0, "input"), _operand(node, 1, "other"))
                if isinstance(a, fx.Node)
            ]
            if len(operands) == 2 and normalize in operands:
                weight = next(o for o in operands if o is not normalize)
                tail, zero_centered = node, _is_one_plus(weight)
                break
        # The norm must be the last compute in forward, or it is not a pure norm.
        if _has_trailing_compute(graph, tail):
            return None
        eps_attr, eps = cls._eps_source(graph, module)
        return cls(
            zero_centered=zero_centered,
            source_cls=type(module).__name__,
            eps_attr=eps_attr,
            eps=eps,
        )

    @classmethod
    def _eps_source(
        cls, graph: fx.Graph, module: nn.Module
    ) -> tuple[str | None, float | None]:
        """Where `fuse` should read `eps` from, resolved once per class."""
        eps = cls._eps_from_graph(graph)
        if eps is None:
            return None, None
        # Whatever supplied the constant must still equal it.
        candidates = {
            name: value
            for name, value in vars(module).items()
            if isinstance(value, float) and value == eps
        }
        # Use unique markers and retrace to verify exactly which attribute is eps.
        markers = {float(-index - 1): name for index, name in enumerate(candidates)}
        marked = None
        if markers:
            try:
                for marker, name in markers.items():
                    setattr(module, name, marker)
                if (remarked := trace(module)) is not None:
                    marked = cls._eps_from_graph(remarked)
            finally:
                for name, value in candidates.items():
                    setattr(module, name, value)
        if marked is not None and (name := markers.get(marked)) is not None:
            return name, None
        logger.debug_once(
            "%s does not hold its eps (%s) in an attribute. Every instance in this "
            "model will use the value traced from this instance. If this is not "
            "desired, consider storing and reading eps using attribute of %s.",
            type(module).__name__,
            eps,
            type(module).__name__,
        )
        return None, eps

    @staticmethod
    def _eps_from_graph(graph: fx.Graph) -> float | None:
        """Extract the `eps` constant from the graph, if present."""
        if (x := find_node(graph, lambda n: n.op == "placeholder")) is None:
            return None
        fused = find_node(graph, lambda n: is_op(n, "rms_norm"))
        if fused is not None and peel(_operand(fused, 0, "input")) is x:
            args, kwargs = fused.args, fused.kwargs
            eps = args[3] if len(args) > 3 else kwargs.get("eps")
            return float(eps) if isinstance(eps, (int, float)) else None
        for node in graph.nodes:
            if _is_inverse_sqrt(node) and (eps := _variance_eps(node, x)) is not None:
                return eps
        return None

    def validate(self, module: nn.Module, vllm_config: "VllmConfig") -> bool:
        return True

    def fuse(
        self,
        module: nn.Module,
        prefix: str,
        vllm_config: "VllmConfig",
        *,
        tp_plan: dict[str, Style] | None = None,
    ) -> nn.Module:
        """Fuse the matched RMSNorm pattern into a vLLM fused RMSNorm CustomOp."""
        weight = getattr(module, "weight", None)
        hidden_size = weight.size(0) if weight is not None else 0
        eps = getattr(module, self.eps_attr, None) if self.eps_attr else self.eps
        if not isinstance(eps, (int, float)):
            # If eps was not detected, match torch behaviour.
            config_dtype = vllm_config.model_config.dtype
            dtype = weight.dtype if weight is not None else config_dtype
            eps = torch.finfo(dtype).eps
        if self.zero_centered:
            return TPAwareGemmaRMSNorm(hidden_size=hidden_size, eps=eps)
        return TPAwareRMSNorm(
            hidden_size=hidden_size,
            eps=eps,
            has_weight=weight is not None,
            dtype=weight.dtype if weight is not None else None,
        )
