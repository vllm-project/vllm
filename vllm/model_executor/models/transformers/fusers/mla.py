# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MLA fuser: adapt a Transformers MLA attention module for vLLM's MLA layer."""

import ast
import inspect
import textwrap
from dataclasses import dataclass
from itertools import takewhile
from typing import TYPE_CHECKING, ClassVar

from torch import fx, nn

from vllm.logger import init_logger
from vllm.model_executor.layers.attention.mla_attention import MLACommonBackend
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.models.transformers.fusers.base import StackedFuser
from vllm.model_executor.models.transformers.fusers.rms_norm import RMSNormFuser
from vllm.model_executor.models.transformers.fx_utils import (
    compile_forward,
    downstream_linear,
    is_leaf_call,
    is_linear,
    peel,
    recover_forward,
    replace_expr,
    returned_linear,
    upstream_linear,
)
from vllm.model_executor.models.transformers.utils import (
    Style,
    log_replacement,
    replace_linear_class,
)
from vllm.model_executor.models.utils import ShardId, maybe_prefix

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


def _consumes_placeholder(node: fx.Node) -> bool:
    """Whether `node` is a linear applied directly to a `forward` input."""
    return (
        len(node.args) == 1
        and isinstance(node.args[0], fx.Node)
        and node.args[0].op == "placeholder"
    )


def _is_rms_norm(module: nn.Module) -> bool:
    """Whether `module` computes an RMSNorm, verified by `RMSNormFuser`'s matcher."""
    # Go via `get_fuser` because it caches
    from vllm.model_executor.models.transformers.fuser import get_fuser

    return get_fuser(module, RMSNormFuser) is not None


def _top_level_index(funcdef: ast.FunctionDef, node: ast.AST) -> int:
    """Index in `funcdef.body` of the top-level statement containing `node`."""
    for index, stmt in enumerate(funcdef.body):
        if any(child is node for child in ast.walk(stmt)):
            return index
    raise ValueError("node is not in the function body")


def _single_expand_call(
    funcdef: ast.FunctionDef, module: nn.Module, kv_b_proj_name: str
) -> ast.Call:
    """The KV expansion call `self.<method>(kv_c_normed, k_pe, ...)`: the unique
    call with two positional arguments to a method of `module` with the
    expansion's signature.

    The expansion is `kv_c_normed, k_pe -> key, value`: two inputs, every
    `return` a pair, and it applies `kv_b_proj` -- the projection `MLAAttention`
    owns after the bypass, absorbed into the attention computation.
    """

    def is_expansion_method(name: str) -> bool:
        method = getattr(type(module), name, None)
        if method is None:
            return False
        code = getattr(inspect.unwrap(method), "__code__", None)
        if (
            code is None
            or code.co_argcount != 3  # self, kv_c_normed, k_pe
            or kv_b_proj_name not in code.co_names
        ):
            return False
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(method)))
        except (OSError, TypeError):
            return False
        returns = [node for node in ast.walk(tree) if isinstance(node, ast.Return)]
        return bool(returns) and all(
            isinstance(ret.value, ast.Tuple) and len(ret.value.elts) == 2
            for ret in returns
        )

    calls = [
        node
        for node in ast.walk(funcdef)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "self"
        and len(node.args) == 2
        and is_expansion_method(node.func.attr)
    ]
    if len(calls) != 1:
        raise ValueError("expected exactly one KV expansion method call")
    return calls[0]


@dataclass
class MLAFuser(StackedFuser):
    """Fuser for the MLA attention pattern."""

    q_proj_name: str | None
    q_a_proj_name: str | None
    q_a_layernorm_name: str | None
    q_b_proj_name: str | None
    kv_a_proj_name: str
    kv_a_layernorm_name: str
    kv_b_proj_name: str
    o_proj_name: str | None
    indexer_name: str | None = None
    """The DSA indexer, whose top-k selection `_create_attention_instances` backs."""
    merged_name: ClassVar[str] = "fused_qkv_a_proj"
    merged_cls_name: ClassVar[str] = "MergedColumnParallelLinear"

    def info(self, name: str) -> str:
        info_str = (
            f"Fused: {name} ({self.source_cls}) -> MLAAttention (attention interface)"
        )
        if self.q_a_proj_name is not None:
            info_str += "; " + super().info(name).removeprefix("Fused: ")
        if self.indexer_name is not None:
            info_str += f"; {self.indexer_name} -> Indexer (DSA)"
        return info_str

    @property
    def shards(self) -> list[tuple[str, ShardId]]:
        """`q_a_proj` and `kv_a_proj_with_mqa` stack into one down-projection."""
        if self.q_a_proj_name is None:
            return []
        return [(self.q_a_proj_name, 0), (self.kv_a_proj_name, 1)]

    @property
    def packed_modules_mapping(self) -> dict[str, list[str]]:
        if self.q_a_proj_name is None:
            return {}
        return super().packed_modules_mapping

    @classmethod
    def match(cls, graph: fx.Graph, module: nn.Module) -> "MLAFuser | None":
        # Find all `rms_norm(linear(placeholder))` chains.
        q_a_chains, kv_a_chains = [], []
        for node in graph.nodes:
            if node.op != "call_module" or is_linear(node, module) or not node.args:
                continue
            source = upstream_linear(node.args[0], module)
            if source is None or not _consumes_placeholder(source):
                continue
            if not _is_rms_norm(module.get_submodule(node.target)):
                continue
            # The query latent is normalized whole, the KV latent after splitting off
            # the rotary key. Widths can't tell them apart without RoPE (GLM-5-Next).
            if peel(node.args[0]) is source:
                q_a_chains.append((source, node))
            # A norm on the rotary key (Dots3 Note) feeds no linear.
            elif (kv_b_proj := downstream_linear(node, module)) is not None:
                kv_a_chains.append((source, node, kv_b_proj))

        # Exactly one KV chain is MLA's signature. The query chain is optional.
        if len(kv_a_chains) != 1 or len(q_a_chains) > 1:
            return None
        kv_a_proj, kv_a_layernorm, kv_b_proj = kv_a_chains[0]

        # Linear children claimed for a role so far; the rest resolve by elimination.
        claimed_linears = {kv_a_proj.target}
        q_proj_name = q_a_proj = q_a_layernorm = q_b_proj = indexer = None
        if q_a_chains:
            # Find `q_b_proj(q_a_layernorm(q_a_proj(placeholder)))`.
            q_a_proj, q_a_layernorm = q_a_chains[0]
            q_b_proj = downstream_linear(q_a_layernorm, module)
            if q_b_proj is None:
                return None
            claimed_linears |= {q_a_proj.target, q_b_proj.target}
            # A DSA indexer is the non-linear consumer of the query latent, either as it
            # leaves its norm or as `q_b_proj` reads it, e.g. scaled.
            indexers = [
                node
                for node in q_a_layernorm.users | q_b_proj.args[0].users
                if node.op == "call_module" and not is_linear(node, module)
            ]
            if len(indexers) > 1:
                return None
            indexer = indexers[0] if indexers else None
        else:
            # Find `q_proj(placeholder)`. An output gate (Ling 3.0) also reads the
            # input, but only after the attention interface.
            placeholder_linears = {
                node.target
                for node in takewhile(lambda n: not is_leaf_call(n), graph.nodes)
                if is_linear(node, module) and _consumes_placeholder(node)
            }
            if len(q_proj_candidates := placeholder_linears - claimed_linears) != 1:
                return None
            q_proj_name = next(iter(q_proj_candidates))
            claimed_linears.add(q_proj_name)

        if kv_b_proj.target in claimed_linears:
            return None
        claimed_linears.add(kv_b_proj.target)

        # Find `o_proj` if it is returned by the forward graph.
        o_proj_name = returned_linear(graph, module)
        if o_proj_name in claimed_linears:
            o_proj_name = None

        return cls(
            source_cls=type(module).__name__,
            q_proj_name=q_proj_name,
            q_a_proj_name=q_a_proj.target if q_a_proj else None,
            q_a_layernorm_name=q_a_layernorm.target if q_a_layernorm else None,
            q_b_proj_name=q_b_proj.target if q_b_proj else None,
            kv_a_proj_name=kv_a_proj.target,
            kv_a_layernorm_name=kv_a_layernorm.target,
            kv_b_proj_name=kv_b_proj.target,
            o_proj_name=o_proj_name,
            indexer_name=indexer.target if indexer else None,
        )

    def validate(self, module: nn.Module, vllm_config: "VllmConfig") -> bool:
        return vllm_config.model_config.use_mla and MLACommonBackend.supports_head_size(
            module.kv_lora_rank + module.qk_rope_head_dim
        )

    def update_forward(self, module: nn.Module) -> None:
        """Merge `q_a_proj` and `kv_a_proj` into one fused down proj then split.
        Bypass the KV expansion method so the compressed latent reaches the attention
        interface unexpanded."""
        funcdef, fn = recover_forward(type(module))
        if (q_a_proj_name := self.q_a_proj_name) is not None:
            # q_a_proj is usually inside the `else` of `if self.q_lora_rank is None`.
            # The fused call is inserted at the top-level statement preceding both.
            names = [q_a_proj_name, self.kv_a_proj_name]
            calls = self._unguarded_calls(funcdef, names)
            if ast.dump(calls[0].args[0]) != ast.dump(calls[1].args[0]):
                raise ValueError("down-projections read different inputs")
            indices = [_top_level_index(funcdef, call) for call in calls]
            self._check_input_stable(funcdef, module, calls, funcdef.body, indices)
            self._splice_merged_split(funcdef, calls, funcdef.body, min(indices))

        # Transformers expands the latent into full key/value in a dedicated method.
        # `MLAAttention` consumes the latent directly (absorbing `kv_b_proj`),
        # so replace the expansion call with its own arguments so `kv_c_normed, k_pe`
        # flow to the interface in place of `key, value`.
        expand_call = _single_expand_call(funcdef, module, self.kv_b_proj_name)
        replace_expr(
            funcdef, expand_call, ast.Tuple(elts=list(expand_call.args), ctx=ast.Load())
        )
        self.fused_forward = compile_forward(funcdef, fn)

    def update_attrs(
        self,
        module: nn.Module,
        prefix: str,
        vllm_config: "VllmConfig",
        *,
        tp_plan: dict[str, Style] | None = None,
    ):
        quant_config = vllm_config.quant_config

        def replace_linear_by_name(name: str, style: Style):
            linear = module.get_submodule(name)
            replacement = replace_linear_class(
                linear, style, quant_config, prefix=maybe_prefix(prefix, name)
            )
            setattr(module, name, replacement)
            log_replacement(maybe_prefix(prefix, name), linear, replacement)

        if (q_a_proj_name := self.q_a_proj_name) is not None:
            # `match` sets the q-LoRA names together, or none of them
            assert self.q_b_proj_name is not None
            q_a = module.get_submodule(q_a_proj_name)
            kv_a = module.get_submodule(self.kv_a_proj_name)
            merged = MergedColumnParallelLinear(
                input_size=q_a.in_features,
                output_sizes=[q_a.out_features, kv_a.out_features],
                bias=q_a.bias is not None,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, self.merged_name),
                return_bias=False,
                disable_tp=True,
            )
            logger.debug(
                "%s: %s, %s: %s -> %s: %s",
                q_a_proj_name,
                q_a,
                self.kv_a_proj_name,
                kv_a,
                self.merged_name,
                merged,
            )
            setattr(module, self.merged_name, merged)
            # The rewritten forward calls the merged projection instead.
            delattr(module, q_a_proj_name)
            delattr(module, self.kv_a_proj_name)
            replace_linear_by_name(self.q_b_proj_name, "colwise")
        else:
            assert self.q_proj_name is not None
            replace_linear_by_name(self.kv_a_proj_name, "replicate")
            replace_linear_by_name(self.q_proj_name, "colwise")

        replace_linear_by_name(self.kv_b_proj_name, "colwise")
        # MLAAttention calls kv_b_proj and expects vLLM's default return_bias=True
        module.get_submodule(self.kv_b_proj_name).return_bias = True
        if self.o_proj_name is not None:
            replace_linear_by_name(self.o_proj_name, "rowwise")
