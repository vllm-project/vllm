# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fuse an unquantized gate_up GEMM with SiLU-and-mul into one QuACK gated
GEMM (`torch.ops.vllm.quack_gemm_swiglu`).

Matches `gemm(x, W) -> silu_and_mul`, where the GEMM is either
`linear` or vLLM's skinny-GEMM op (used for BF16 weights that have a skinny
plan), and SiluAndMul is in either its custom-op or native form. Quantized
linears lower to other ops and do not match.

Models served by the Transformers modeling backend keep leading batch
dimensions on the hidden states: each linear flattens its input and restores
the shape of its output, so a reshape `(M, 2I) -> (..., M, 2I)` sits between
the GEMM and SiLU-and-mul. The pass first moves that reshape below
SiLU-and-mul (`sink_unflatten_below_silu_and_mul`), which leaves the 2-D form
matched above.

The pass only runs on compile ranges whose smallest batch is at least
`PassConfig.quack_swiglu_min_tokens`: QuACK's gated GEMM has no split-K, so
at small batches vLLM's existing GEMMs are faster. Graphs for smaller batches
are compiled exactly as without this pass.
"""

from collections.abc import Callable

import torch
from torch import fx
from torch._higher_order_ops.auto_functionalize import auto_functionalized

from vllm.config import VllmConfig
from vllm.config.utils import Range
from vllm.logger import init_logger

from ..fx_utils import is_func
from ..vllm_inductor_pass import (
    VllmFusionPatternMatcherPass,
    VllmInductorPass,
    VllmPatternMatcherPass,
    VllmPatternReplacement,
)
from .matcher_utils import MatcherSiluAndMul

logger = init_logger(__name__)


def _linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.linear(x, w)


def _skinny(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.ops.vllm.cuda_skinny_unquantized_gemm(x, w)


class LinearSiluMulPattern(VllmPatternReplacement):
    def __init__(self, dtype: torch.dtype, gemm=_linear) -> None:
        self.dtype = dtype
        self.gemm = gemm
        self.silu_and_mul_matcher = MatcherSiluAndMul()

    def get_inputs(self) -> list[torch.Tensor]:
        return [
            self.empty(5, 16, dtype=self.dtype),
            self.empty(64, 16, dtype=self.dtype),
        ]

    @property
    def pattern(self):
        def _pattern(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return self.silu_and_mul_matcher(self.gemm(x, w))

        return _pattern

    @property
    def replacement(self):
        def _replacement(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return torch.ops.vllm.quack_gemm_swiglu(x, w)

        return _replacement


_RESHAPE = torch.ops.aten.reshape.default
# Ops of the native SiLU-and-mul between its two slices and the final mul.
_NATIVE_SILU_OPS = (
    torch.ops.prims.convert_element_type.default,
    torch.ops.aten.neg.default,
    torch.ops.aten.exp.default,
    torch.ops.aten.add.Tensor,
    torch.ops.aten.div.Tensor,
    torch.ops.aten.sigmoid.default,
    torch.ops.aten.silu.default,
    torch.ops.aten.mul.Tensor,
)


def _is_unquantized_gemm(node: fx.Node) -> bool:
    """A GEMM in one of the forms the patterns below match."""
    val = node.meta.get("val")
    if is_func(node, torch.ops.aten.mm.default):
        return (
            is_func(node.args[1], torch.ops.aten.permute.default)
            and val is not None
            and val.dtype in (torch.bfloat16, torch.float16)
        )
    if is_func(node, torch.ops.vllm.cuda_skinny_unquantized_gemm.default):
        return val is not None and val.dtype == torch.bfloat16
    return False


def _unflattens_of(gemm: fx.Node) -> list[fx.Node] | None:
    """The users of a 2-D GEMM result if they all are the same
    `reshape (M, 2I) -> (..., M, 2I)`, which only adds leading dimensions
    (one node, or one per reader before common subexpressions are merged)."""
    users = list(gemm.users)
    gemm_val = gemm.meta.get("val")
    if not users or gemm_val is None or gemm_val.dim() != 2:
        return None
    for node in users:
        if (
            not is_func(node, _RESHAPE)
            or node.args[0] is not gemm
            or node.args[1] != users[0].args[1]
        ):
            return None
        val = node.meta.get("val")
        last = node.args[1][-1]
        if (
            val is None
            or val.dim() <= 2
            or val.shape[-1] != gemm_val.shape[-1]
            or last not in (-1, gemm_val.shape[-1])
        ):
            return None
    return users


def _native_silu_and_mul_nodes(
    unflattens: list[fx.Node], half: int
) -> list[fx.Node] | None:
    """The nodes of a native SiLU-and-mul that reads `unflattens` through the
    two half slices of the last dimension, final mul last; None unless that
    is their only use and the only use of every node but the final mul."""
    slices = [user for unflatten in unflattens for user in unflatten.users]
    last_dim = unflattens[0].meta["val"].dim() - 1
    if len(slices) != 2 or not all(
        is_func(s, torch.ops.aten.slice.Tensor)
        and s.args[1] in (last_dim, -1)
        and (len(s.args) < 5 or s.args[4] == 1)
        and not s.kwargs
        for s in slices
    ):
        return None
    # Exactly the gate half [0, I) and the up half [I, 2I), as constants.
    if any(not isinstance(b, (int, type(None))) for s in slices for b in s.args[2:4]):
        return None
    bounds = sorted(
        (s.args[2] or 0, s.args[3] if len(s.args) > 3 else None) for s in slices
    )
    (gate_start, gate_end), (up_start, up_end) = bounds
    if (gate_start, gate_end, up_start) != (0, half, half) or not (
        up_end is None or (isinstance(up_end, int) and up_end >= 2 * half)
    ):
        return None
    # The up half feeds the final mul directly or through single-use ops.
    out = None
    for node in slices:
        for _ in range(8):
            if len(node.users) != 1:
                break
            (node,) = node.users
            if is_func(node, torch.ops.aten.mul.Tensor):
                out = node
                break
            if not any(is_func(node, op) for op in _NATIVE_SILU_OPS):
                break
    if out is None:
        return None
    # Everything the mul reads must come from the two slices, and nothing
    # else may read the nodes in between.
    frontier, reached = [out], set()
    while frontier:
        node = frontier.pop()
        if node in reached:
            continue
        reached.add(node)
        if node in slices:
            continue
        if node.kwargs or not any(is_func(node, op) for op in _NATIVE_SILU_OPS):
            return None
        frontier.extend(a for a in node.args if isinstance(a, fx.Node))
    if not all(s in reached for s in slices):
        return None
    if any(u not in reached for n in reached if n is not out for u in n.users):
        return None
    return [n for n in reached if n is not out] + [out]


def _flatten_leading(val: torch.Tensor) -> torch.Tensor:
    """Example value of a node after its leading dimensions were flattened."""
    return val.flatten(0, -2)


def sink_unflatten_below_silu_and_mul(
    graph: fx.Graph, is_gemm: Callable[[fx.Node], bool]
) -> int:
    """Rewrite `gemm -> reshape (..., M, 2I) -> silu_and_mul` into
    `gemm -> silu_and_mul -> reshape (..., M, I)` for the nodes `is_gemm`
    accepts. SiLU-and-mul acts on the last dimension only, so the result is
    the same tensor. The example values of the touched nodes are updated, so
    the graph stays valid whether or not it is fused afterwards."""
    silu_and_mul_op = torch.ops._C.silu_and_mul.default
    count = 0
    for gemm in list(graph.nodes):
        if not is_gemm(gemm):
            continue
        unflattens = _unflattens_of(gemm)
        if unflattens is None:
            continue
        unflatten = unflattens[0]
        shape = list(unflatten.args[1])
        width = gemm.meta["val"].shape[-1]
        if not isinstance(width, int) or width < 2 or width % 2:
            continue
        half = width // 2
        if shape[-1] != -1:
            shape[-1] = half

        users = [user for node in unflattens for user in node.users]
        if (
            len(unflattens) == 1
            and len(users) == 1
            and is_func(users[0], auto_functionalized)
            and users[0].args[0] == silu_and_mul_op
            and users[0].kwargs.get("input") is unflatten
        ):
            # Custom-op form: also needs a 2-D result buffer.
            call = users[0]
            old_result = call.kwargs["result"]
            getitems = list(call.users)
            if (
                not is_func(old_result, torch.ops.aten.empty.memory_format)
                or len(old_result.users) != 1
                or len(getitems) != 1
                or getitems[0].meta.get("val") is None
            ):
                continue
            # (..., M, I) -> (M, I): reuse the one leading size that is not 1.
            # The buffer must have the leading sizes the input is reshaped to.
            leading = [d for d in old_result.args[0][:-1] if d != 1]
            if (
                len(leading) != 1
                or old_result.args[0][-1] != half
                or list(old_result.args[0][:-1]) != shape[:-1]
            ):
                continue
            out = getitems[0]
            out_val = out.meta["val"]
            with graph.inserting_before(call):
                result = graph.call_function(
                    torch.ops.aten.empty.memory_format,
                    ([leading[0], half],),
                    dict(old_result.kwargs),
                )
            result.meta["val"] = _flatten_leading(out_val)
            call.kwargs = {**call.kwargs, "result": result, "input": gemm}
            call.meta["val"] = (None, _flatten_leading(out_val))
            if eager_vals := call.meta.get("eager_input_vals"):
                # Example inputs recorded at trace time, read when the op is
                # lowered.
                call.meta["eager_input_vals"] = (
                    eager_vals[0],
                    {
                        k: _flatten_leading(v) if k in ("result", "input") else v
                        for k, v in eager_vals[1].items()
                    },
                )
            graph.erase_node(old_result)
            out.meta["val"] = _flatten_leading(out_val)
        else:
            # Native form: the two slices move to dimension 1 of the GEMM.
            nodes = _native_silu_and_mul_nodes(unflattens, half)
            if nodes is None or any(n.meta.get("val") is None for n in nodes):
                continue
            out = nodes[-1]
            out_val = out.meta["val"]
            for s in users:
                s.args = (gemm, 1, *s.args[2:])
            for node in nodes:
                node.meta["val"] = _flatten_leading(node.meta["val"])

        with graph.inserting_after(out):
            restored = graph.call_function(_RESHAPE, (out, shape))
        restored.meta["val"] = out_val
        for user in list(out.users):
            if user is not restored:
                user.replace_input_with(out, restored)
        # A reader that flattens the result again (down_proj) reads it as is.
        for user in list(restored.users):
            val = user.meta.get("val")
            if (
                is_func(user, _RESHAPE)
                and val is not None
                and val.dim() == 2
                and val.shape[-1] == half
            ):
                user.replace_all_uses_with(out)
                graph.erase_node(user)
        if not restored.users:
            graph.erase_node(restored)
        for node in unflattens:
            graph.erase_node(node)
        count += 1
    return count


class QuackSwigluFusionPass(VllmFusionPatternMatcherPass):
    """Replace linear + SiLU-and-mul with QuACK's fused gated GEMM."""

    def __init__(self, config: VllmConfig) -> None:
        super().__init__(config, "quack_swiglu_fusion_pass")
        # Registers torch.ops.vllm.quack_gemm_swiglu.
        # Registers torch.ops.vllm.cuda_skinny_unquantized_gemm.
        from vllm.model_executor.layers import (
            quack_swiglu,  # noqa: F401
            utils,  # noqa: F401
        )

        self.min_tokens = quack_swiglu.resolved_min_tokens(config)
        for dtype in (torch.bfloat16, torch.float16):
            self.register(LinearSiluMulPattern(dtype))
        # The skinny-GEMM op only takes BF16 weights.
        self.register(LinearSiluMulPattern(torch.bfloat16, _skinny))
        self.dump_patterns(config, self.pm_pass)

    @VllmInductorPass.time_and_log
    def __call__(self, graph: fx.Graph) -> None:
        sink_unflatten_below_silu_and_mul(graph, _is_unquantized_gemm)
        self.matched_count = self.pm_pass.apply(graph)
        VllmPatternMatcherPass.match_table[self.pass_name] += self.matched_count

    def is_applicable_for_range(self, compile_range: Range) -> bool:
        return compile_range.start >= self.min_tokens
