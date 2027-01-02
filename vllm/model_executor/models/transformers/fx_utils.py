# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""fx tracing and forward-source rewriting for the Transformers backend fusers.

A small engine, independent of any particular pattern: trace a module's forward
with `torch.fx` (tolerating a partial graph), inspect the resulting nodes, and
rewrite the forward's *source* (AST) so only matched calls change while the rest
stays live Python. `fusion.py` builds the concrete fusion patterns on top.
"""

import ast
import contextlib
import inspect
import operator
import textwrap
from collections.abc import Callable
from itertools import chain
from types import FunctionType
from typing import Any, cast
from unittest import mock

import torch
from torch import fx, nn
from torch.nn import functional as F
from typing_extensions import TypeIs

from vllm.logger import init_logger

logger = init_logger(__name__)

_UNKNOWN: Any = object()
"""Sentinel meta value for proxies whose concrete value could not be inferred.
Distinct from `None`, which is a valid concrete value (e.g. `attn_weights`)."""

_MODULE_CALL = nn.Module.__call__
"""The unpatched `nn.Module.__call__`. During tracing fx patches it to record
`call_module` nodes; meta execution must call modules for real."""

_MODULE_GETATTR = nn.Module.__getattr__
"""The unpatched `nn.Module.__getattr__`. During tracing fx patches it to record
`get_attr` nodes; reading one while inferring a `get_attr`'s own value would
recurse until the stack runs out, truncating the graph."""

_ALWAYS_NONE = frozenset({"past_key_values", "cache"})
"""Cache arguments vLLM never passes, made concrete `None` to simplify tracing."""


@contextlib.contextmanager
def _unpatched_modules():
    """Restores the module hooks fx patches, so meta execution records nothing."""
    with (
        mock.patch.object(nn.Module, "__call__", _MODULE_CALL),
        mock.patch.object(nn.Module, "__getattr__", _MODULE_GETATTR),
    ):
        yield


def is_leaf_call(node: object) -> TypeIs[fx.Node]:
    """Is node a call recorded by `_as_leaf_call` (e.g. an attention interface)."""
    return isinstance(node, fx.Node) and node.meta.get("leaf_call", False)


def _reference_weight(module: nn.Module) -> torch.Tensor | None:
    """A weight whose trailing dim is the module's hidden size.

    Linears and 2-D gate weights are `[out, hidden]`; norm weights are
    `[hidden]`. Used to fabricate a placeholder input of matching size/dtype."""
    for child in module.modules():
        if isinstance(child, nn.Linear):
            return child.weight
    for param in module.parameters():
        if param.ndim in (1, 2):
            return param
    return None


class _MetaProxy(fx.Proxy):
    """Proxy carrying the meta-tensor value of the traced expression.

    Shape questions (`len`, iteration, `.shape` unpacks) are answered by
    executing each op on the meta values, so PyTorch's meta kernels are the
    single source of shape inference — no per-op rules."""

    meta: Any = _UNKNOWN

    def __len__(self) -> int:
        if self.meta is not _UNKNOWN:
            return len(self.meta)
        return super().__len__()  # type: ignore[misc]

    def __getattr__(self, k: str) -> "_MetaAttribute":
        return _MetaAttribute(self, k)

    def __setitem__(self, key: object, value: object) -> None:
        # Record `obj[key] = value` so tracing continues past in-place writes
        # into containers (e.g. Gemma 4's `shared_kv_states[...] = ...`).
        self.tracer.create_proxy(
            "call_function", operator.setitem, (self, key, value), {}
        )


class _MetaAttribute(_MetaProxy, fx.proxy.Attribute):
    """Attribute proxy (e.g. `x.shape`) carrying its meta value.

    `Proxy.__getattr__` constructs `Attribute` directly, bypassing
    `Tracer.proxy`, so the meta value must be grafted on here too."""

    def __init__(self, root: fx.Proxy, attr: str):
        super().__init__(root, attr)
        root_meta = getattr(root, "meta", _UNKNOWN)
        if root_meta is not _UNKNOWN:
            with contextlib.suppress(Exception):
                self.meta = getattr(root_meta, attr)


class _Tracer(fx.Tracer):
    """Tracer that traces through modules outside the root, which fx can't record
    (e.g. the `nn.Module` wrappers `kernels` makes of global functions)."""

    def call_module(self, module, forward, args, kwargs):
        if module not in self.submodule_paths:
            return forward(*args, **kwargs)
        return super().call_module(module, forward, args, kwargs)


class _AllLeafTracer(_Tracer):
    """Tracer that treats every submodule as a leaf.

    Each child stays one `call_module` node, so matching sees the module's own
    forward structure (activations aren't decomposed into e.g. `sigmoid * x`).
    Every traced op is also executed on meta tensors (see `_MetaProxy`) so
    shape unpacks and `*`-splats trace through; anything else untraceable ends
    the trace early and the partial graph is matched.
    """

    varkw: str | None = None
    """Name of the traced forward's `**kwargs` parameter, if any."""
    seq_len: int = 8
    """Sequence length of the placeholder hidden states."""

    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        return True

    def create_args_for_root(self, root_fn, is_module, concrete_args=None):
        # Trace the undecorated forward. fx can't trace a `(*args, **kwargs)` wrapper
        # such as Transformers' `deprecate_kwarg`.
        return super().create_args_for_root(
            inspect.unwrap(root_fn), is_module, concrete_args
        )

    def proxy(self, node: fx.Node) -> fx.Proxy:
        return _MetaProxy(node, self)

    def create_proxy(self, kind, target, args, kwargs, *extra, **extra_kwargs):
        proxy = super().create_proxy(kind, target, args, kwargs, *extra, **extra_kwargs)
        if isinstance(proxy, _MetaProxy) and proxy.meta is _UNKNOWN:
            # A failure stays _UNKNOWN; only fatal if a shape question is asked.
            with contextlib.suppress(Exception):
                proxy.meta = self._infer_meta(kind, target, args, kwargs)
        return proxy

    def _infer_meta(self, kind: str, target: object, args: tuple, kwargs: dict):
        """Execute the op on meta tensors; PyTorch infers the output value."""
        if kind == "placeholder":
            # vLLM always feeds the model [1, seq_len, hidden_size] hidden states.
            weight = _reference_weight(self.root)
            if str(target) == "hidden_states" and weight is not None:
                shape = (1, self.seq_len, weight.shape[-1])
                return torch.empty(shape, dtype=weight.dtype, device="meta")
            return _UNKNOWN
        if kind == "get_attr":
            with _unpatched_modules():
                value = operator.attrgetter(str(target))(self.root)
            if isinstance(value, torch.Tensor):
                value = torch.empty_like(value, device="meta")
            return value
        unknown = False

        def meta_of(arg: object) -> object:
            nonlocal unknown
            if isinstance(arg, fx.Proxy):
                meta = getattr(arg, "meta", _UNKNOWN)
                unknown = unknown or meta is _UNKNOWN
                return meta
            return arg

        meta_args = fx.node.map_aggregate(args, meta_of)
        meta_kwargs = fx.node.map_aggregate(kwargs, meta_of)
        if unknown:
            return _UNKNOWN
        if kind == "call_function":
            assert callable(target)
            return target(*meta_args, **meta_kwargs)
        if kind == "call_method":
            receiver, *rest = meta_args
            return getattr(receiver, str(target))(*rest, **meta_kwargs)
        if kind == "call_module":
            # Run the child's forward with all its state on "meta", without
            # mutating it (at match time params may be meta but buffers real).
            child = self.root.get_submodule(str(target))
            state = {
                name: torch.empty_like(tensor, device="meta")
                for name, tensor in chain(
                    child.named_parameters(), child.named_buffers()
                )
            }
            with _unpatched_modules():
                return torch.func.functional_call(child, state, meta_args, meta_kwargs)
        return _UNKNOWN

    def _is_varkw(self, node: object) -> bool:
        return (
            isinstance(node, fx.Node)
            and node.op == "placeholder"
            and str(node.target).lstrip("*") == self.varkw
        )

    def iter(self, obj: fx.Proxy):
        # Assume kwargs is always empty to simplify tracing.
        node = obj.node
        if self._is_varkw(node) or (
            node.op == "call_method"
            and node.target == "keys"
            and self._is_varkw(node.args[0])
        ):
            return iter(())
        meta = getattr(obj, "meta", _UNKNOWN)
        if meta is _UNKNOWN:
            return super().iter(obj)
        return iter([obj[i] for i in range(len(meta))])


def _as_leaf_call(fn: Callable, length: int | None = None) -> Callable:
    """Wrap any callable so tracing records it as one opaque `call_function` node.

    Lets the trace continue past untraceable bodies. Only the proxy arguments carry into
    the node's dataflow; the rest are dropped rather than lifted into the graph.
    `length` declares how many values the callable returns, so unpacking its result also
    traces. Called without proxies (i.e. outside tracing), the wrapper is a passthrough.
    """

    def leaf(*args, **kwargs):
        proxies = tuple(arg for arg in args if isinstance(arg, fx.Proxy))
        if not proxies:
            return fn(*args, **kwargs)
        proxy = proxies[0].tracer.create_proxy("call_function", fn, proxies, {})
        proxy.node.meta["leaf_call"] = True
        if length is not None:
            # The body never executes, so fabricate a value of the declared length.
            proxy.meta = (_UNKNOWN,) * length
        return proxy

    return leaf


def _leaf_attention_interfaces():
    """Patch `AttentionInterface.get_interface` so traced forwards see a leaf node.

    `vllm_attention_function` needs runtime context so it is untraceable.
    Every interface returns `(attn_output, attn_weights)`."""
    from transformers.modeling_utils import AttentionInterface

    original = AttentionInterface.get_interface

    def get_interface(self, *args, **kwargs):
        return _as_leaf_call(original(self, *args, **kwargs), length=2)

    return mock.patch.object(AttentionInterface, "get_interface", get_interface)


def trace(module: nn.Module, seq_len: int = 8) -> fx.Graph | None:
    """Trace `module.forward` in eval mode, returning the partial graph on failure.

    vLLM only runs inference, so branches on `self.training` take that path."""
    parameters = forward_parameters(type(module))
    concrete_args = {name: None for name in _ALWAYS_NONE & parameters.keys()} or None
    # Get the name of the kwargs parameter passed to module.forward (usually "kwargs")
    tracer = _AllLeafTracer()
    tracer.seq_len = seq_len
    tracer.varkw = next(
        (
            p.name
            for p in parameters.values()
            if p.kind is inspect.Parameter.VAR_KEYWORD
        ),
        None,
    )
    training, module.training = module.training, False
    try:
        with _leaf_attention_interfaces():
            return tracer.trace(module, concrete_args=concrete_args)
    except Exception as exc:
        logger.debug("Could not fully trace %s: %s", type(module), exc)
        return getattr(tracer, "graph", None)
    finally:
        module.training = training


class _HeadTrace(nn.Module):
    def __init__(self, model: nn.Module, projection: nn.Module):
        super().__init__()
        self.head = model
        self.projection = projection

    def forward(self, x):
        return self.head(inputs_embeds=x).logits


def trace_tokenwise_head(
    model: nn.Module, projection: nn.Module
) -> tuple[fx.GraphModule, dict[str, str]]:
    root = _HeadTrace(model, projection)
    try:
        graph = _Tracer().trace(root)
    except Exception as e:
        raise ValueError("Could not trace the output head for LoRA") from e

    input_node, *ops, output = graph.nodes
    if (
        not ops
        or (projection_node := ops.pop()).op != "call_module"
        or projection_node.target != "projection"
        or output.args != (projection_node,)
        or not isinstance(hidden := projection_node.args[0], fx.Node)
    ):
        raise ValueError(
            "LoRA requires the output projection to return logits directly"
        )
    projection_node.replace_all_uses_with(hidden)
    graph.erase_node(projection_node)

    modules: dict[str, nn.Module] = {}
    renames: dict[str, str] = {}
    for node in ops:
        if node.op == "call_function" and node.target in (
            F.gelu,
            F.relu,
            F.silu,
            torch.tanh,
            torch.sigmoid,
            operator.mul,
        ):
            continue
        if (
            is_fn(node, operator.getitem)
            and node.args[0] is input_node
            and isinstance(indices := node.args[1], tuple)
            and all(s in (slice(None), slice(0, None)) for s in indices)
        ):
            node.replace_all_uses_with(input_node)
            graph.erase_node(node)
            continue
        if node.op != "call_module":
            raise ValueError(
                f"Unsupported operation in token-wise LoRA head: {node.target}"
            )
        path = str(node.target)
        layer = root.get_submodule(path)
        if isinstance(layer, nn.Linear):
            kind = "dense"
        elif isinstance(layer, nn.LayerNorm) and len(layer.normalized_shape) == 1:
            kind = "norm"
        else:
            raise ValueError(f"Unsupported layer in token-wise LoRA head: {path}")

        path = path.removeprefix("head.")
        if path not in renames:
            name = path.rsplit(".", 1)[-1]
            if "lm_head" in name or name in modules:
                name = f"{kind}_{len(modules)}"
                while name in modules:
                    name += "_"
            modules[name] = layer
            renames[path] = name
        node.target = renames[path]

    transform = fx.GraphModule(modules, graph)
    if set(root.parameters()) != set(transform.parameters()) or set(
        root.buffers()
    ) != set(transform.buffers()):
        raise ValueError("LoRA head has weights outside the token-wise transform")
    return transform, renames


def recover_forward(cls: type[nn.Module]) -> tuple[ast.FunctionDef, Callable]:
    """Parse the source of `cls.forward`, ready for rewriting."""
    fn = inspect.unwrap(cls.forward)
    if fn.__code__.co_freevars:
        raise ValueError("forward is a closure")
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    funcdef = tree.body[0]
    if not isinstance(funcdef, ast.FunctionDef):
        raise ValueError("source is not a plain function definition")
    # `fn` is already unwrapped; don't re-apply its decorators
    funcdef.decorator_list.clear()
    # Annotations may not evaluate outside the defining module (e.g. with
    # postponed evaluation); they're not needed at runtime
    funcdef.returns = None
    args = funcdef.args
    for arg in (
        *args.posonlyargs,
        *args.args,
        *args.kwonlyargs,
        *filter(None, (args.vararg, args.kwarg)),
    ):
        arg.annotation = None
    # Recompiling outside the class body would break name mangling
    for node in ast.walk(funcdef):
        name = getattr(node, "attr", None) or getattr(node, "id", None)
        if name and name.startswith("__") and not name.endswith("__"):
            raise ValueError(f"{name} would be name mangled")
    return funcdef, fn


def forward_parameters(cls: type[nn.Module]) -> dict[str, inspect.Parameter]:
    """`cls.forward`'s signature parameters, or empty if uninspectable."""
    try:
        return dict(inspect.signature(cls.forward).parameters)
    except (TypeError, ValueError):
        return {}


def forward_input_count(cls: type[nn.Module]) -> int:
    """The number of tensor inputs `cls.forward` declares, excluding `self` and
    any `*args`/`**kwargs`. Read from the signature, so it is independent of
    whether the trace completes (unlike counting placeholders)."""
    params = list(forward_parameters(cls).values())
    if not params:
        return 1  # uninspectable: assume a single input and let matching decide
    fixed = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )
    return sum(1 for p in params[1:] if p.kind in fixed)


def compile_forward(funcdef: ast.FunctionDef, fn: Callable) -> Callable:
    """Compile `funcdef` in `fn`'s module so tracebacks point at the source."""
    # `fn` is always a plain function here (it comes from `recover_forward`,
    # which already reads `__code__`); the cast recovers `__code__` and
    # `__globals__` for the bare `Callable` annotation.
    func = cast(FunctionType, fn)
    module = ast.Module(body=[funcdef], type_ignores=[])
    ast.fix_missing_locations(module)
    ast.increment_lineno(module, func.__code__.co_firstlineno - 1)
    code = compile(module, func.__code__.co_filename, "exec")
    namespace: dict = {}
    exec(code, func.__globals__, namespace)
    return namespace[funcdef.name]


def self_call_and_refs(
    funcdef: ast.FunctionDef, name: str
) -> tuple[ast.Call, list[ast.Attribute]]:
    """The unique `self.<name>(arg)` call, plus every other `self.<name>` reference.

    Raises unless exactly one single-argument `self.<name>(arg)` call exists, so
    one fx `call_module` node maps to one syntactic call site. The remaining
    references (e.g. `is not None` guards) are returned for the caller to resolve.
    """
    uses = [
        node
        for node in ast.walk(funcdef)
        if isinstance(node, ast.Attribute)
        and node.attr == name
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    ]
    calls = [
        node
        for node in ast.walk(funcdef)
        if isinstance(node, ast.Call)
        and any(node.func is use for use in uses)
        and len(node.args) == 1
        and not isinstance(node.args[0], ast.Starred)
        and not node.keywords
    ]
    if len(calls) != 1:
        raise ValueError(f"{name} is not called exactly once as self.{name}(arg)")
    call = calls[0]
    other_refs = [use for use in uses if use is not call.func]
    return call, other_refs


def single_self_call(funcdef: ast.FunctionDef, name: str) -> ast.Call:
    """The unique `self.<name>(arg)` call in `funcdef`.

    Raises unless `name` appears exactly once, as such a call, so the source
    rewrite agrees with the fx match.
    """
    call, other_refs = self_call_and_refs(funcdef, name)
    if other_refs:
        raise ValueError(f"{name} is referenced {len(other_refs) + 1} times")
    return call


def _is_none(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _in_boolean_context(funcdef: ast.FunctionDef, ref: ast.expr) -> bool:
    """Is `ref` used only for its truth value (a test, or a `not` operand)?

    In these positions the object's identity never escapes, so a reference that
    is always truthy can be replaced by `True`. `and`/`or` are excluded: they
    yield an operand, so the module could escape (`x and self.<name>`)."""
    for node in ast.walk(funcdef):
        if (
            isinstance(node, (ast.If, ast.IfExp, ast.While, ast.Assert))
            and node.test is ref
        ):
            return True
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.Not)
            and node.operand is ref
        ):
            return True
    return False


def bypass_existence_guard(
    funcdef: ast.FunctionDef, ref: ast.Attribute, name: str
) -> None:
    """Fold a guard on `self.<name>`'s existence to its constant value.

    The fuser deletes `self.<name>` and binds only instances where it exists as a
    truthy `nn.Linear` (guaranteed by the match, the cache key, and `validate`),
    so a guard testing its presence is a fusion invariant. Two forms are folded:

    - an identity `None` check `self.<name> is None` -> `False`,
      `self.<name> is not None` -> `True` (either operand order). `==`/`!=` are
      *not* folded: `is_linear` accepts `nn.Linear` subclasses, which may override
      `__eq__`/`__ne__`, so equality is not guaranteed to track identity.
    - a bare truthiness test (`if self.<name>:`, `... if self.<name> else ...`,
      `not self.<name>`): the reference itself to `True`.

    Any other surviving reference escapes the projection's value, which no longer
    exists after fusion, so refuse rather than change semantics."""
    for node in ast.walk(funcdef):
        # `self.<name> is (not) None`, either operand order.
        if not (isinstance(node, ast.Compare) and len(node.ops) == 1):
            continue
        (op,), (right,) = node.ops, node.comparators
        if not isinstance(op, (ast.Is, ast.IsNot)):
            continue
        if (ref is node.left and _is_none(right)) or (
            ref is right and _is_none(node.left)
        ):
            value = isinstance(op, ast.IsNot)
            replace_expr(funcdef, node, ast.copy_location(ast.Constant(value), node))
            return
    # A bare truthiness test (statement `if`, ternary, or `not`); an `nn.Linear`
    # is always truthy, so the reference folds to `True`.
    if _in_boolean_context(funcdef, ref):
        replace_expr(funcdef, ref, ast.copy_location(ast.Constant(True), ref))
        return
    raise ValueError(f"{name} is referenced outside an existence guard")


def block_chain(
    block: list[ast.stmt], node: ast.AST
) -> list[tuple[list[ast.stmt], int]]:
    """Path of (statement list, index) pairs from `block` down to `node`.

    Each pair names a nested block and the index in it of the statement
    containing `node`; the last pair is `node`'s innermost block. Empty if
    `node` is not in `block`. The longest common prefix of several nodes' chains
    is the innermost block that dominates them all.
    """
    for index, stmt in enumerate(block):
        if not any(child is node for child in ast.walk(stmt)):
            continue
        child_blocks = [
            getattr(stmt, fld, None) for fld in ("body", "orelse", "finalbody")
        ]
        child_blocks += [h.body for h in getattr(stmt, "handlers", [])]
        child_blocks += [c.body for c in getattr(stmt, "cases", [])]
        for child_block in child_blocks:
            if (
                isinstance(child_block, list)
                and child_block
                and (tail := block_chain(child_block, node))
            ):
                return [(block, index), *tail]
        return [(block, index)]
    return []


def _base_name(node: ast.expr) -> str | None:
    """The root `Name` of an attribute/subscript chain (`a.b[c]` -> `a`)."""
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _rebound_names(region: list[ast.stmt]) -> set[str]:
    """Names rebound outright within `region` (`x = ...`, `del x`).

    These are `Name` nodes in a `Store`/`Del` context."""
    return {
        node.id
        for stmt in region
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del))
    }


def _inplace_target(node: ast.AST) -> str | None:
    """Base name `node` mutates in place, if any.

    A write through the name (`x[i] = ...`, `x.attr = ...`) or an in-place method
    call (`x.mul_(...)`) leaves the base name in a `Load` context, so it is not a
    plain `Name` store (see `_rebound_names`)."""
    if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(
        node.ctx, (ast.Store, ast.Del)
    ):
        return _base_name(node)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr.endswith("_")
        and not node.func.attr.endswith("__")
    ):
        return _base_name(node.func.value)
    return None


def _mutated_names(region: list[ast.stmt]) -> set[str]:
    """Names mutated in place within `region` (see `_inplace_target`)."""
    return {
        base
        for stmt in region
        for node in ast.walk(stmt)
        if (base := _inplace_target(node)) is not None
    }


def _call_name(call: ast.Call) -> str:
    """The called function's own name, without its qualifier."""
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return call.func.id if isinstance(call.func, ast.Name) else ""


def _arg_names(call: ast.Call) -> set[str]:
    """Every name `call` reads through its arguments."""
    reads = [*call.args, *(kw.value for kw in call.keywords)]
    return {
        node.id
        for arg in reads
        for node in ast.walk(arg)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }


def _writes_through_args(call: ast.Call) -> bool:
    """Does `call` write through an argument rather than return a new value?

    Torch spells this three ways: an `out=` destination, `inplace=True`, and the
    trailing-underscore convention (`torch.relu_(x)`). The underscore is checked
    on the function's own name, so it catches the free-function form that
    `_inplace_target` cannot (there the base name is the module, `torch`).
    """
    for keyword in call.keywords:
        if keyword.arg == "out":
            return True
        if keyword.arg == "inplace" and not (
            isinstance(keyword.value, ast.Constant) and keyword.value.value is False
        ):
            return True
    name = _call_name(call)
    return name.endswith("_") and not name.endswith("__")


def written_names(region: list[ast.stmt]) -> set[str]:
    """Names `region` may rebind or write through.

    Beyond plain rebinding and writes through the name itself (`_rebound_names`,
    `_mutated_names`), a call can write through an argument without naming it as
    a target: `F.relu(x, inplace=True)`, `torch.add(x, y, out=x)`,
    `torch.relu_(x)`. A statement-level call whose result is discarded is treated
    the same way, since it can only be there for a side effect.
    """
    written = _rebound_names(region) | _mutated_names(region)
    for stmt in region:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            written |= _arg_names(stmt.value)
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call) and _writes_through_args(node):
                written |= _arg_names(node)
    return written


_METADATA_ATTRS = frozenset(
    {"shape", "dtype", "device", "ndim", "size", "dim", "numel", "item"}
)


def _aliasing_reads(node: ast.expr) -> set[str]:
    """Names `node` reads in a way that could yield a view of them.

    Metadata (`x.shape`, `x.size(0)`, `x.dtype`) is ints and tuples sharing no
    storage with `x`, so reaching a name only through metadata cannot alias it.
    Shape arithmetic is pervasive between projections, so propagating through it
    would taint nearly every later name.
    """
    names: set[str] = set()
    stack: list[ast.AST] = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, ast.Attribute) and current.attr in _METADATA_ATTRS:
            continue
        if (
            isinstance(current, ast.Call)
            and isinstance(current.func, ast.Attribute)
            and current.func.attr in _METADATA_ATTRS
        ):
            stack.extend(current.args)
            stack.extend(keyword.value for keyword in current.keywords)
            continue
        if isinstance(current, ast.Name) and isinstance(current.ctx, ast.Load):
            names.add(current.id)
        stack.extend(ast.iter_child_nodes(current))
    return names


def _returns_fresh(node: ast.expr, module: nn.Module) -> bool:
    """Does evaluating `node` allocate, rather than return a view of its input?

    A `nn.Linear` writes its output into new storage, so its result aliases
    nothing that went in, and a chain of view ops on top of it aliases only that
    fresh tensor. Walking the receiver chain down to a `self.<linear>(...)` call
    therefore proves the value cannot alias the projection input. A literal
    aliases nothing either, and a branch or sequence is fresh when every part is
    -- which is how a guarded projection (`p(x) if p is not None else None`)
    stays untracked. A call on an attribute that is missing or `None` cannot run
    at all, so a branch selecting a different configuration is fresh too.
    """
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.IfExp):
        if isinstance(node.test, ast.Constant):
            # A folded existence guard leaves the untaken branch as dead code.
            taken = node.body if node.test.value else node.orelse
            return _returns_fresh(taken, module)
        return _returns_fresh(node.body, module) and _returns_fresh(node.orelse, module)
    if isinstance(node, (ast.Tuple, ast.List)):
        return all(_returns_fresh(elt, module) for elt in node.elts)
    while isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        func = node.func
        if isinstance(func.value, ast.Name) and func.value.id == "self":
            attribute = getattr(module, func.attr, None)
            if attribute is None or isinstance(attribute, nn.Linear):
                # A missing or `None` attribute cannot be called, so the branch
                # selecting it never runs (`q_proj` on a q-LoRA layer).
                return True
            # Anything else can only return storage it was handed, so it is
            # fresh exactly when its inputs are (`q_norm(q_proj(x))`).
            return bool(node.args) and all(
                _returns_fresh(arg, module) for arg in node.args
            )
        node = func.value
    return False


def aliasing_names(
    funcdef: ast.FunctionDef, seed: set[str], module: nn.Module
) -> set[str]:
    """`seed` plus every name that may alias one of them.

    A view shares storage with its base (`h = x.view(-1)`), so mutating `h`
    mutates `x`; tracking only `seed` would miss that. Any assignment reading a
    tracked name therefore taints its targets, transitively, unless its value is
    freshly allocated (`_returns_fresh`).
    """
    names = set(seed)
    assigns = [
        (node, node.value)
        for node in ast.walk(funcdef)
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        and node.value is not None
        and not _returns_fresh(node.value, module)
    ]
    changed = True
    while changed:
        changed = False
        for node, value in assigns:
            if not _aliasing_reads(value) & names:
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            stores = {
                child.id
                for target in targets
                for child in ast.walk(target)
                if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)
            }
            if stores - names:
                names |= stores
                changed = True
    return names


def replace_expr(module: ast.AST, old: ast.expr, new: ast.expr) -> None:
    """Replace the expression `old` (by identity) with `new` within `module`."""

    class _Replacer(ast.NodeTransformer):
        def visit(self, node: ast.AST) -> ast.AST:
            if node is old:
                return new
            return super().generic_visit(node)

    _Replacer().visit(module)


def is_complete(graph: fx.Graph) -> bool:
    """Did the trace run to completion? A partial graph has no `output` node.

    Only a complete graph can be read for the *absence* of an op; in a partial
    one the tail is exactly what is missing."""
    return any(node.op == "output" for node in graph.nodes)


def find_node(graph: fx.Graph, predicate: Callable[[fx.Node], bool]) -> fx.Node | None:
    """The first node in `graph` matching `predicate`, or `None`."""
    return next((n for n in graph.nodes if predicate(n)), None)


def output_value(graph: fx.Graph) -> object | None:
    """The value the graph's `output` node returns, if the trace reached one."""
    output = find_node(graph, lambda n: n.op == "output")
    if output is None or not output.args:
        return None
    return output.args[0]


def upstream_linear(node: object, module: nn.Module) -> fx.Node | None:
    """Nearest linear producing `node`, walking back through splits/reshapes.

    Non-linear submodules are transparent too (e.g. the dropout GPT-style
    attentions apply after their output projection). Never walks through a leaf
    call (e.g. an attention interface): its inputs are what attention consumes,
    not what produced the value."""
    stack = [node]
    seen: set[fx.Node] = set()
    while stack:
        current = stack.pop()
        if not isinstance(current, fx.Node) or current in seen:
            continue
        seen.add(current)
        if is_linear(current, module):
            return current
        if current.op in (
            "call_function",
            "call_method",
            "call_module",
        ) and not is_leaf_call(current):
            stack.extend(current.args)
    return None


def downstream_linear(node: fx.Node, module: nn.Module) -> fx.Node | None:
    """Nearest linear consuming `node`'s output, walking through casts/scalings.

    Never walks through a leaf call (e.g. an attention interface): what crosses
    it is consumed by the attention computation, not projected."""
    queue = list(node.users)
    seen: set[fx.Node] = set()
    while queue:
        current = queue.pop(0)
        if current in seen:
            continue
        seen.add(current)
        if is_linear(current, module):
            return current
        if current.op in ("call_function", "call_method") and not is_leaf_call(current):
            queue.extend(current.users)
    return None


def returned_linear(graph: fx.Graph, module: nn.Module) -> str | None:
    """Name of the Linear producing the graph's (first) output value."""
    value = output_value(graph)
    if isinstance(value, (tuple, list)) and value:
        value = value[0]
    linear = upstream_linear(value, module)
    return None if linear is None else str(linear.target)


def is_linear(node: fx.Node, module: nn.Module) -> bool:
    """Is node `nn.Linear.__call__()`."""
    return node.op == "call_module" and isinstance(
        module.get_submodule(node.target), nn.Linear
    )


_DTYPE_CASTS = frozenset({"to", "float", "double", "half", "bfloat16", "type_as"})


def peel(node: object) -> object:
    """Strip dtype-cast wrappers (`.to(...)`, `.float()`, `.type_as(...)`)."""
    while (
        isinstance(node, fx.Node)
        and node.op == "call_method"
        and node.target in _DTYPE_CASTS
    ):
        node = node.args[0]
    return node


def is_fn(node: object, target: object) -> TypeIs[fx.Node]:
    """Is node `<target>()`."""
    return (
        isinstance(node, fx.Node)
        and node.op == "call_function"
        and node.target is target
    )


def is_method(node: object, name: str) -> TypeIs[fx.Node]:
    """Is node `.<name>()`."""
    return (
        isinstance(node, fx.Node) and node.op == "call_method" and node.target == name
    )


def fixes_head_count(node: fx.Node) -> bool:
    """Is node a `.view` / `.reshape` with a constant head count instead of `-1`?"""
    if not (is_method(node, "view") or is_method(node, "reshape")):
        return False
    shape = node.args[1:]
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = shape[0]
    return len(shape) >= 2 and isinstance(shape[-2], int) and shape[-2] != -1


def is_op(node: object, name: str) -> TypeIs[fx.Node]:
    """Is node `<mod>.<name>()` for torch, F, operator, or Tensor."""
    return any(
        is_fn(node, getattr(module, name, None)) for module in (torch, F, operator)
    ) or (hasattr(torch.Tensor, name) and is_method(node, name))
