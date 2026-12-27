# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QKV projection fuser: `q(x), k(x), v(x)` -> a fused qkv linear + split."""

import ast
import copy
import inspect
import textwrap
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from torch import fx, nn

from vllm.logger import init_logger
from vllm.model_executor.layers.linear import QKVParallelLinear
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.models.transformers.fusers.base import (
    StackedFuser,
    fused_head_size,
    shard_merged,
)
from vllm.model_executor.models.transformers.fx_utils import (
    block_chain,
    compile_forward,
    fixes_head_count,
    is_linear,
    recover_forward,
    returned_linear,
)
from vllm.model_executor.models.transformers.utils import (
    Style,
    log_replacement,
    replace_linear_class,
)
from vllm.model_executor.models.utils import ShardId, maybe_prefix
from vllm.transformers_utils.config import uses_mrope

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


def _rope_input_root(expr: ast.expr) -> str | None:
    """The name `expr` reads through `view`/`reshape`/`transpose` calls, if any."""
    method = None
    while (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr in ("view", "reshape", "transpose")
        and not expr.keywords
    ):
        method = expr.func.attr
        if method == "transpose" and not all(
            isinstance(arg, ast.Constant) and arg.value in (0, 1, 2)
            for arg in expr.args
        ):
            return None
        expr = expr.func.value
    if method not in ("view", "reshape") or not isinstance(expr, ast.Name):
        return None
    return expr.id


def _is_rotary_pos_emb(fn: object) -> bool:
    """Whether `fn` is Transformers' standard RoPE, tagged `rotary_pos_emb`."""
    if not inspect.isfunction(fn):
        return False
    node = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
    return any(
        isinstance(d, ast.Call)
        and ast.unparse(d.func) == "use_kernel_forward_from_hub"
        and [ast.unparse(a) for a in d.args] == ["'rotary_pos_emb'"]
        for d in getattr(node, "decorator_list", [])
    )


@dataclass
class QKVFuser(StackedFuser):
    """Fuser for the attention QKV pattern `q(x), k(x), v(x)`."""

    q_name: str
    k_name: str
    v_name: str
    o_name: str | None
    fuses_rope: bool = False
    merged_name: ClassVar[str] = "qkv_proj"
    merged_cls_name: ClassVar[str] = "QKVParallelLinear"
    rope_name: ClassVar[str] = "vllm_rotary_emb"

    @property
    def shards(self) -> list[tuple[str, ShardId]]:
        return [(self.q_name, "q"), (self.k_name, "k"), (self.v_name, "v")]

    @classmethod
    def _get_qkv_nodes(
        cls, graph: fx.Graph, module: nn.Module
    ) -> tuple[fx.Node, fx.Node, fx.Node] | None:
        """Search `graph` for the QKV pattern `q(x), k(x), v(x)`."""
        by_input: dict[fx.Node, list[fx.Node]] = {}
        for node in graph.nodes:
            if (
                is_linear(node, module)
                and len(node.args) == 1
                and not node.kwargs
                and isinstance(node.args[0], fx.Node)
                and node.args[0].op == "placeholder"
            ):
                by_input.setdefault(node.args[0], []).append(node)
        triples = [nodes for nodes in by_input.values() if len(nodes) == 3]
        if len(triples) != 1:
            return None

        q_node, k_node, v_node = nodes = triples[0]
        outs = [module.get_submodule(node.target).out_features for node in nodes]
        if len(set(outs)) == 2:
            # q is identified as the larger projection (GQA)
            (q_node,) = (n for n, out in zip(nodes, outs) if outs.count(out) == 1)
            k_node, v_node = (n for n, out in zip(nodes, outs) if outs.count(out) == 2)
            if module.get_submodule(q_node.target).out_features != max(outs):
                return None
        elif len(set(outs)) != 1:
            return None
        return q_node, k_node, v_node

    @classmethod
    def match(cls, graph: fx.Graph, module: nn.Module) -> "QKVFuser | None":
        if (qkv_nodes := cls._get_qkv_nodes(graph, module)) is None:
            return None
        q, k, v = qkv_nodes
        names = dict(q_name=q.target, k_name=k.target, v_name=v.target)
        # o_proj produces the module's output.
        o_name = returned_linear(graph, module)
        # o_proj must be compatible with the q/k/v projections.
        if o_name in names.values() or (
            o_name is not None
            and module.get_submodule(o_name).in_features
            != module.get_submodule(q.target).out_features
        ):
            o_name = None
        # q/k/v viewed with a fixed head count can't be sharded
        if any(fixes_head_count(user) for node in qkv_nodes for user in node.users):
            o_name = None
        names["o_name"] = o_name
        return cls(source_cls=type(module).__name__, **names)

    def update_forward(self, module: nn.Module) -> None:
        """Replace `q(x), k(x), v(x)` with `qkv(x).split(sizes, -1)` in source.

        A projection may be guarded by an existence check -- a
        `self.<proj> is (not) None` comparison (e.g. Gemma 4's `v_proj`) or a bare
        truthiness test -- which is folded to its constant value (see
        `bypass_existence_guard`). The calls may sit in different branches, so the
        fused GEMM is inserted before the earliest of them, in the innermost block
        that dominates all three.
        """
        funcdef, fn = recover_forward(type(module))
        proj_names = (self.q_name, self.k_name, self.v_name)
        calls = self._unguarded_calls(funcdef, proj_names)
        arg_dumps = {ast.dump(call.args[0]) for call in calls}
        if len(arg_dumps) != 1:
            raise ValueError("projection inputs are written differently")
        # The trace may be partial, so prove projection exclusivity in source:
        # no other linear child may consume the same input (else the matched
        # three may not be q, k and v)
        other_linears = {
            name
            for name, child in module.named_children()
            if isinstance(child, nn.Linear)
        } - set(proj_names)
        for node in ast.walk(funcdef):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in other_linears
                and any(ast.dump(arg) in arg_dumps for arg in node.args)
            ):
                raise ValueError("another linear consumes the same input")

        # Insert the fused GEMM before the earliest call, in the innermost block
        # common to all three (the calls may be split across branches).
        chains = [block_chain(funcdef.body, call) for call in calls]
        if any(not chain for chain in chains):
            raise ValueError("projection calls not found in the function body")
        depth = 0
        for level in zip(*chains):
            if len({id(block) for block, _ in level}) != 1:
                break
            depth += 1
        block = chains[0][depth - 1][0]
        indices = [chain[depth - 1][1] for chain in chains]
        insert_index = min(indices)
        self._check_input_stable(funcdef, module, calls, block, indices)

        # q(x), k(x), v(x) -> q, k, v = qkv(x).split(qkv.output_sizes / qkv.tp_size, -1)
        self._splice_merged_split(funcdef, calls, block, insert_index)
        # q, k = rope(q, k, cos, sin) -> q, k = vllm_rotary_emb(positions, q, k)
        try:
            self._splice_rope(funcdef, fn.__globals__, block, insert_index)
            self.fuses_rope = True
        except ValueError as exc:
            logger.debug("%s keeps its own RoPE: %s", self.source_cls, exc)
        self.fused_forward = compile_forward(funcdef, fn)

    def _splice_rope(
        self,
        funcdef: ast.FunctionDef,
        forward_globals: dict[str, object],
        block: list[ast.stmt],
        index: int,
    ) -> None:
        """Rotate q and k with `self.<rope_name>`, keeping HF's RoPE as the fallback."""
        if (kwargs := funcdef.args.kwarg) is None:
            raise ValueError("forward takes no **kwargs to read position_ids from")
        temps = ["_vllm_merged_0", "_vllm_merged_1", "_vllm_merged_2"]
        q_temp, k_temp, pos = temps[0], temps[1], "_vllm_positions"
        bound: dict[str, tuple[str, int]] = {}
        for i, stmt in enumerate(block[index + 1 :], index + 1):
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and (root := _rope_input_root(stmt.value)) in temps
            ):
                bound.setdefault(root, (stmt.targets[0].id, i))
        if set(bound) != set(temps):
            raise ValueError("q, k and v are not views of the split")
        (q, q_index), (k, k_index) = bound[q_temp], bound[k_temp]
        rope_stmts = [
            (i, stmt)
            for i, stmt in enumerate(block)
            if i > max(q_index, k_index)
            and isinstance(stmt, ast.Assign)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Name)
            and [ast.unparse(arg) for arg in stmt.value.args[:2]] == [q, k]
        ]
        if len(rope_stmts) != 1:
            raise ValueError("no single RoPE call on q and k")
        rope_index, rope_stmt = rope_stmts[0]
        call = rope_stmt.value
        assert isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
        if call.keywords or len(call.args) != 4:
            raise ValueError("RoPE call is not rope(q, k, cos, sin)")
        if not _is_rotary_pos_emb(forward_globals.get(call.func.id)):
            raise ValueError("RoPE is not Transformers' standard rotary_pos_emb")
        between = [
            stmt
            for i, stmt in enumerate(block[index + 1 : rope_index], index + 1)
            if i not in (q_index, k_index)
        ]
        seen = {n.id for s in between for n in ast.walk(s) if isinstance(n, ast.Name)}
        if seen & {q, k}:
            raise ValueError("q or k is used before RoPE")
        loads = [
            node
            for node in ast.walk(funcdef)
            if isinstance(node, ast.Name)
            and node.id in temps
            and isinstance(node.ctx, ast.Load)
        ]
        if len(loads) != len(temps):
            raise ValueError("split temporaries are used beyond q, k and v")

        split = block[index]
        # qkv(x).split(...) -> qkv(x).flatten(0, -2).split(...)
        flat_split = copy.deepcopy(split)
        assert isinstance(flat_split, ast.Assign)
        assert isinstance(flat_split.value, ast.Call)
        assert isinstance(flat_split.value.func, ast.Attribute)
        proj = flat_split.value.func.value
        flat_split.value.func.value = ast.Call(
            func=ast.Attribute(value=proj, attr="flatten", ctx=ast.Load()),
            args=[ast.Constant(0), ast.Constant(-2)],
            keywords=[],
        )
        rope = f"self.{self.rope_name}"
        position_ids = f"{kwargs.arg}.get('position_ids')"
        source = (
            f"{pos} = {position_ids} if {rope} is not None else None\n"
            f"if {pos} is not None:\n"
            f"    pass\n"
            f"    {q_temp}, {k_temp} = {rope}({pos}.view(-1), {q_temp}, {k_temp})\n"
            f"else:\n"
            f"    pass"
        )
        pos_assign, branch = ast.parse(source).body
        assert isinstance(branch, ast.If)
        branch.body[0], branch.orelse = flat_split, [split]
        guard = ast.parse(f"if {pos} is None:\n    pass").body[0]
        assert isinstance(guard, ast.If)
        guard.body = [rope_stmt]
        for stmt in (pos_assign, branch):
            ast.copy_location(stmt, split)
        ast.copy_location(guard, rope_stmt)
        block[rope_index] = guard
        block[index : index + 1] = [pos_assign, branch]

    def validate(self, module: nn.Module, vllm_config: "VllmConfig") -> bool:
        """Shapes must be compatible for a single merged, head-sharded GEMM."""
        q = module.get_submodule(self.q_name)
        k = module.get_submodule(self.k_name)
        v = module.get_submodule(self.v_name)
        head_size = fused_head_size(module, vllm_config)
        compatible = (
            q.in_features == k.in_features == v.in_features
            and len({proj.bias is None for proj in (q, k, v)}) == 1
            and k.out_features == v.out_features
            and q.out_features % head_size == 0
            and k.out_features % head_size == 0
        )
        if not compatible:
            logger.debug("%s is not compatible with QKV fusion", type(module))
        return compatible

    def update_attrs(
        self,
        module: nn.Module,
        prefix: str,
        vllm_config: "VllmConfig",
        *,
        tp_plan: dict[str, Style] | None = None,
    ) -> None:
        quant_config = vllm_config.quant_config
        head_size = fused_head_size(module, vllm_config)
        q = module.get_submodule(self.q_name)
        k = module.get_submodule(self.k_name)
        names = (self.q_name, self.k_name, self.v_name)
        merged = QKVParallelLinear(
            hidden_size=q.in_features,
            head_size=head_size,
            total_num_heads=q.out_features // head_size,
            total_num_kv_heads=k.out_features // head_size,
            bias=q.bias is not None,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, self.merged_name),
            return_bias=False,
            disable_tp=not shard_merged(prefix, names, self.o_name, tp_plan),
        )
        logger.debug(
            "%s: %s, %s: %s, %s: %s -> %s: %s",
            self.q_name,
            q,
            self.k_name,
            k,
            self.v_name,
            module.get_submodule(self.v_name),
            self.merged_name,
            merged,
        )
        setattr(module, self.merged_name, merged)
        # Drop the consumed submodules so their (meta) params are not expected.
        for name in names:
            delattr(module, name)
        # If there is an output projection, we know it must be rowwise.
        if self.o_name is not None:
            o_proj_prefix = maybe_prefix(prefix, self.o_name)
            o_proj = module.get_submodule(self.o_name)
            new_o = replace_linear_class(
                o_proj, "rowwise", quant_config, prefix=o_proj_prefix
            )
            setattr(module, self.o_name, new_o)
            log_replacement(o_proj_prefix, o_proj, new_o)
        # `None` keeps HF's RoPE (fusion off, M-RoPE, or RoPE parameters per
        # layer type)
        if self.fuses_rope:
            config = (
                getattr(module, "config", None)
                or vllm_config.model_config.hf_text_config
            )
            rope_parameters = getattr(config, "rope_parameters", None) or {}
            rope = None
            if (
                vllm_config.compilation_config.pass_config.fuse_rope_kvcache
                and "rope_type" in rope_parameters
                and not uses_mrope(config)
            ):
                rope = get_rope(
                    fused_head_size(module, vllm_config),
                    max_position=config.max_position_embeddings,
                    rope_parameters=rope_parameters,
                    is_neox_style=True,
                )
            setattr(module, self.rope_name, rope)
