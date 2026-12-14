# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelOpt PRQ1/PRQ2/PRQ3 random-seed weights through FlashInfer B12X.

Decode steps run BF16 activations (A16) and pure prefill steps run NVFP4
activations (A4) on the same uint8 seed planes. The phase comes from host
attention metadata only, and PRQ ops are piecewise splitting ops so FULL decode
CUDA graphs capture A16 safely. Optional checkpoint scalars: `prefill_global`
(W2-s A4 scales), `input_scale` (static A4 quantizer multiplier 1/input_scale),
and `weight_scale_2` (per-tensor multiplier applied by B12X).
"""

import weakref
from collections import OrderedDict
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from typing import Any

import torch

import vllm.envs as envs
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
    _layer_name_type,
    _resolve_layer_name,
    get_layer_from_name,
)
from vllm.model_executor.layers.linear import (
    LinearMethodBase,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.model_loader.reload.types import WeightReloadValidator
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.platforms import current_platform
from vllm.utils.b12x import (
    B12xWarmupUnit,
    get_b12x_blockscaled,
    get_b12x_fused_moe,
)
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

# Ops that hold PRQ layers; piecewise CUDA graphs split around them.
# Attention metadata fields of backends that split decode and prefill rows.
_SPLIT_FIELDS = ("num_decodes", "num_decode_tokens", "num_prefills")
_PRQ_SPLITTING_OPS = (
    "vllm::prq_linear_out",
    "vllm::prq_moe_forward_out",
)
# Routed prefill chunks in this token range run the B12X staged kernels. Up to
# 128 tokens the fused A4 loop is bitwise equal to them and faster on GB10.
_STAGED_PREFILL_TOKENS = (129, 131072)


@dataclass(frozen=True)
class PrqCodec:
    """One PRQ weight format: checkpoint layout and B12X names.

    A layer of K input features stores `seed_columns(K)` seed columns of
    `seed_dtype` per output row (`seed_cols` columns per `seed_weights`
    weights) and `K / group_size` float8_e4m3fn scales. Checkpoints and the
    loader parameters hold the seeds as their `seed_bytes(K)` little-endian
    bytes (uint8)."""

    quant_algo: str  # ModelOpt quant_algo, e.g. "PRQ2"
    b12x_codec: str  # B12X seed codec, e.g. "p2"
    dense_recipe: str  # B12X blockscaled recipe, e.g. "prq2"
    seed_dtype: torch.dtype
    seed_weights: int  # weights per group of seed columns
    seed_cols: int = 1  # seed columns per seed_weights weights
    group_sizes: tuple[int, ...] = (128,)  # routed scale groups
    dense_group_sizes: tuple[int, ...] = (128,)  # dense scale groups
    w2_group_sizes: tuple[int, ...] = ()  # extra routed FC2 groups (FC1 128)
    staged_prefill_required: bool = False  # no fused A4 kernel above 128 tokens
    default_codebook: str | None = None  # PRQ1 seed codebook

    def seed_columns(self, k: int) -> int:
        return k // self.seed_weights * self.seed_cols

    def seed_bytes(self, k: int) -> int:
        return self.seed_columns(k) * self.seed_dtype.itemsize

    def in_features(self, seed_bytes: int) -> int:
        columns = seed_bytes // self.seed_dtype.itemsize
        return columns // self.seed_cols * self.seed_weights

    def moe_source(
        self,
        moe,
        group_size: int,
        w2_group_size: int,
        codebook: str | None = None,
        w2s: bool = False,
        static_input: bool = False,
    ):
        """The B12X `PackedSource` of routed experts in this format."""
        extra: dict[str, Any] = {}
        if w2s:
            extra["prq_w2s"] = True
        if static_input:
            extra["prq_static_input"] = True
        if self.b12x_codec != "p2":
            extra["prq_codec"] = self.b12x_codec
        if w2_group_size != group_size:
            extra["prq2_w2_group_size"] = w2_group_size
        if codebook is not None:
            extra["p1_codebook"] = codebook
        return moe.PackedSource(format="prq2", prq2_group_size=group_size, **extra)


PRQ2 = PrqCodec(
    "PRQ2",
    "p2",
    "prq2",
    torch.uint16,
    seed_weights=8,
    group_sizes=(128, 32, 16),
    dense_group_sizes=(128, 32, 16),
)
PRQ1 = PrqCodec(
    "PRQ1",
    "p1",
    "prq1",
    torch.uint16,
    seed_weights=16,
    group_sizes=(128, 32, 16),
    dense_group_sizes=(128, 32, 16),
    staged_prefill_required=True,
    default_codebook="dual32",
)
PRQ3 = PrqCodec(
    "PRQ3",
    "p3",
    "prq3",
    torch.int32,
    seed_weights=32,
    seed_cols=3,
    group_sizes=(128, 32, 16),
    dense_group_sizes=(128, 32, 16),
    staged_prefill_required=True,
)
PRQ_CODECS = {codec.quant_algo: codec for codec in (PRQ1, PRQ2, PRQ3)}
PRQ_QUANT_ALGOS = tuple(PRQ_CODECS)


def _require_prq_b12x(codec: "PrqCodec") -> None:
    """Fail at config time when the installed FlashInfer lacks the B12X PRQ API."""
    moe, dense = get_b12x_fused_moe(), get_b12x_blockscaled()
    weights_cls = getattr(moe, "PRQ2Weights", None)
    fields = getattr(weights_cls, "__dataclass_fields__", ())
    if (
        moe is None
        or dense is None
        or weights_cls is None
        or (fields and "w13_weight_scale_2" not in fields)
    ):
        raise ValueError(
            f"{codec.quant_algo} weights require flashinfer-python>=0.7.9 "
            "with the B12X PRQ API"
        )


def prq_codec(quant_algo: str) -> PrqCodec:
    """The codec of a PRQ quant_algo, or ValueError."""
    try:
        return PRQ_CODECS[quant_algo.upper()]
    except KeyError as e:
        raise ValueError(f"unsupported PRQ format {quant_algo}") from e


@dataclass(frozen=True)
class PrqRecipe:
    """The parsed `quantized_layers` entry of one PRQ layer."""

    codec: PrqCodec
    group_size: int
    w2_group_size: int  # routed experts' FC2 scale group; group_size elsewhere
    codebook: str | None = None  # PRQ1 seed codebook

    @property
    def staged_prefill_required(self) -> bool:
        """B12X runs PRQ1, PRQ3 and G32/G16 prefill above 128 tokens only in
        the staged kernels."""
        return self.codec.staged_prefill_required or self.group_size != 128


def prq_recipe(recipe: dict[str, Any], prefix: str) -> PrqRecipe:
    """Parse and check a PRQ layer recipe, or raise ValueError."""
    codec = prq_codec(str(recipe.get("quant_algo", "")))
    group = recipe.get("group_size")
    w2_group = recipe.get("moe_w2_group_size", group)
    # Dense-only groups are checked again where a routed layer uses them.
    groups = codec.group_sizes + codec.dense_group_sizes
    if group not in groups or (
        w2_group != group and (group != 128 or w2_group not in codec.w2_group_sizes)
    ):
        raise ValueError(
            f"unsupported {codec.quant_algo} recipe for {prefix}: {recipe}; expected "
            f"group_size in {tuple(sorted(set(groups), reverse=True))} and "
            "moe_w2_group_size equal to it"
            + (f" or in {codec.w2_group_sizes}" if codec.w2_group_sizes else "")
        )
    book = None
    if codec.default_codebook is not None:
        book = str(recipe.get("seed_decode_codebook", codec.default_codebook)).lower()
        if book != codec.default_codebook:
            raise ValueError(
                f"{codec.quant_algo} seed_decode_codebook must be "
                f"{codec.default_codebook}: {prefix}"
            )
    if str(recipe.get("scale_kind", "direct")).lower() != "direct":
        raise ValueError(
            f"{prefix}: PRQ scale_kind {recipe['scale_kind']!r} is not supported "
            "(only direct group scales)"
        )
    return PrqRecipe(codec, group, w2_group, book)


@dataclass(frozen=True)
class PrqMoELayout:
    """How routed experts with one vLLM activation map to B12X."""

    nonlinearity: str  # B12X nonlinearity, e.g. "relu2"
    w13_parts: int  # FC1 row blocks: 1 (up), 2 (gate and up)
    shard_ids: tuple[str, ...]  # checkpoint projections in FC1 row order, then "w2"


# MoEActivation -> layout of the routed experts PRQ supports.
PRQ_MOE_LAYOUTS = {
    MoEActivation.RELU2_NO_MUL: PrqMoELayout("relu2", 1, ("w1", "w2")),
}


def prq_moe_layout(activation: MoEActivation) -> PrqMoELayout:
    layout = PRQ_MOE_LAYOUTS.get(activation)
    if layout is None:
        raise ValueError(
            f"PRQ routed experts do not support activation {activation.value}; "
            f"supported: {sorted(a.value for a in PRQ_MOE_LAYOUTS)}"
        )
    return layout


# --------------------------------------------------------------------------
# Engine settings shared by the dense and routed runtimes.
# --------------------------------------------------------------------------


def _decode_query(config) -> int:
    """New tokens of the widest decode request: 1 + K speculative tokens plus
    any extra drafting slots (vLLM's own decode/prefill builders use the same
    limit)."""
    from vllm.v1.attention.backend import max_decode_query_len

    return max_decode_query_len(config)


def _decode_capacity(config) -> int:
    """Rows of the A16 decode plans: the largest decode step, padded up to a
    CUDA graph size, and at most the largest graph size (FULL decode graphs are
    no larger). Larger eager decode steps run A16 in pieces of this size."""
    rows = config.scheduler_config.max_num_seqs * _decode_query(config)
    sizes = config.compilation_config.cudagraph_capture_sizes or ()
    return min(
        (size for size in sizes if size >= rows), default=max(sizes, default=rows)
    )


def _pieces(start: int, stop: int, size: int):
    """Row slices of at most `size` rows that cover [start, stop)."""
    return [slice(i, min(i + size, stop)) for i in range(start, stop, size)]


def _graph_sizes(config) -> tuple[int, ...]:
    """Row counts that FULL CUDA graphs capture; () when vLLM runs eagerly.

    The runtimes plan and warm these sizes at load time, and refuse to capture
    a size that did not run eagerly first. With speculative decoding each size
    is also rounded up to whole requests (Model Runner V2). Piecewise graphs
    split around the PRQ ops (see the module docstring)."""
    compilation = config.compilation_config
    mode = getattr(compilation.cudagraph_mode, "name", "NONE")
    if config.model_config.enforce_eager or mode == "NONE":
        return ()
    if getattr(compilation, "use_breakable_cudagraph", False):
        raise ValueError(
            "PRQ does not support breakable CUDA graphs; set "
            "VLLM_USE_BREAKABLE_CUDAGRAPH=0"
        )
    if mode == "FULL":
        raise ValueError(
            "PRQ runs decode in A16 and prefill in A4; cudagraph_mode=FULL "
            "captures mixed batches. Use FULL_AND_PIECEWISE or FULL_DECODE_ONLY."
        )
    if envs.VLLM_MOE_ROUTING_SIMULATION_STRATEGY:
        raise ValueError("PRQ CUDA graphs require natural routing")
    # The runner resolves the final graph mode after loading (speculative
    # decoding can turn FULL_DECODE_ONLY into PIECEWISE): split around the PRQ
    # ops whenever the graph is split.
    if compilation.splitting_ops is not None:
        for op in _PRQ_SPLITTING_OPS:
            if op not in compilation.splitting_ops:
                compilation.splitting_ops.append(op)
    sizes = set(compilation.cudagraph_capture_sizes or ())
    # The target runner captures 1 + K tokens per request (no drafting slots).
    speculative = config.speculative_config
    query = 1 + ((speculative and speculative.num_speculative_tokens) or 0)
    if query > 1 and sizes:
        sizes |= {-(-size // query) * query for size in sizes}
    largest = getattr(compilation, "max_cudagraph_capture_size", None) or 0
    if sizes and largest:
        sizes.add(largest)
    return tuple(sorted(sizes))


def _token_capacity(config, graph_sizes) -> int:
    """The largest call in rows: a scheduled step or a graph size."""
    scheduler = config.scheduler_config
    return max(
        scheduler.max_num_batched_tokens,
        scheduler.max_num_scheduled_tokens or 0,
        *(config.compilation_config.cudagraph_capture_sizes or []),
        *graph_sizes,
    )


def _prefill_rows(config, graph_sizes) -> int:
    """The largest reachable call in rows: the token capacity, capped by what the
    running sequences can hold (the profile run is capped the same way)."""
    scheduler = config.scheduler_config
    return min(
        _token_capacity(config, graph_sizes),
        scheduler.max_num_seqs * config.model_config.max_model_len,
    )


def _check_parallel(config) -> None:
    if envs.VLLM_BATCH_INVARIANT:
        raise ValueError("PRQ does not support VLLM_BATCH_INVARIANT=1")
    if getattr(config, "weight_transfer_config", None) is not None:
        raise ValueError("PRQ does not support weight transfer")
    spec = getattr(config, "speculative_config", None)
    models = (
        getattr(config, "model_config", None),
        getattr(spec, "target_model_config", None),
        getattr(spec, "draft_model_config", None),
    )
    if any(getattr(m, "enable_sleep_mode", False) for m in models):
        raise ValueError("PRQ does not support sleep mode")
    offload = getattr(config, "offload_config", None)
    if offload is not None and (
        offload.prefetch.offload_group_size > 0 or offload.uva.cpu_offload_gb > 0
    ):
        raise ValueError("PRQ does not support weight offloading")
    parallel = config.parallel_config
    # Context parallelism also changes the decode/prefill split (Mamba's
    # decode threshold falls back to 1).
    for field in (
        "pipeline_parallel_size",
        "data_parallel_size",
        "decode_context_parallel_size",
        "prefill_context_parallel_size",
    ):
        if getattr(parallel, field, 1) != 1:
            raise ValueError(f"PRQ requires {field}=1")
    for field in ("enable_expert_parallel", "enable_eplb", "enable_dbo"):
        if getattr(parallel, field, False):
            raise ValueError(f"PRQ requires {field}=False")


def _step_split(context) -> tuple[int | None, int | None, int | None]:
    """(decode rows, longest query, active request count) from host attention
    metadata, cached once per step on the forward context."""
    metadata = context.attn_metadata
    cached = getattr(context, "_prq_step_split", None)
    if cached is not None and cached[0] is metadata:
        return cached[1]
    decode = longest = requests = None
    seen: set[int] = set()
    for group in metadata if isinstance(metadata, list) else [metadata]:
        for item in group.values() if isinstance(group, dict) else [group]:
            if id(item) in seen:
                continue
            seen.add(id(item))
            max_q = getattr(item, "max_query_len", None)
            if isinstance(max_q, int):
                longest = max(longest or 0, max_q)
                if max_q > 0 and max_q == getattr(item, "num_actual_tokens", None):
                    requests = max(requests or 0, 1)
            prefill_tokens = getattr(item, "num_prefill_tokens", None)
            if getattr(item, "num_prefills", None) == 1 and isinstance(
                prefill_tokens, int
            ):
                # FlashInfer and Mamba metadata omit max_query_len.
                longest = max(longest or 0, prefill_tokens)
            decodes, decode_tokens, prefills = (
                getattr(item, f, None) for f in _SPLIT_FIELDS
            )
            if not (
                isinstance(decodes, int)
                and isinstance(decode_tokens, int)
                and isinstance(prefills, int)
            ):
                continue
            spec_tokens = getattr(item, "num_spec_decode_tokens", None)
            decode_tokens += spec_tokens if isinstance(spec_tokens, int) else 0
            decode = max(decode or 0, decode_tokens)
            spec_reqs = getattr(item, "num_spec_decodes", None)
            requests = max(
                requests or 0,
                decodes + prefills + (spec_reqs if isinstance(spec_reqs, int) else 0),
            )
    split = (decode, longest, requests)
    context._prq_step_split = (metadata, split)
    return split


def _decode_rows(rows: int, decode_query: int, single_request: bool = False) -> int:
    """How many of the step's `rows` run as decode (A16): 0 or `rows`.

    FULL CUDA graphs always run A16. Calls without a forward context (compiled
    encoders) run A4. Otherwise, a step with any decode token runs all rows A16
    and only a pure prefill step runs A4; with speculative decoding
    (`decode_query` > 1), only a lone request with `longest > decode_query`
    proves pure prefill."""
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return 0
    context = get_forward_context()
    if context.cudagraph_runtime_mode == CUDAGraphMode.FULL or (
        context.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
        and torch.cuda.is_available()
        and torch.cuda.is_current_stream_capturing()
    ):
        return rows
    decode, longest, requests = _step_split(context)
    if decode is None and longest is None:
        return 0
    one = requests == 1 or (requests is None and single_request)
    if decode_query > 1:
        return 0 if one and longest is not None and longest > decode_query else rows
    if decode is not None:
        return rows if decode > 0 else 0
    assert longest is not None
    if longest <= decode_query or not one:
        if longest > decode_query:
            logger.warning_once(
                "PRQ: the attention backend reports no decode/prefill split, so "
                "steps with prefill tokens run all rows with BF16 activations"
            )
        return rows
    return 0


def _check_capture(rows: int, graph_sizes, warmed) -> None:
    """Allow capture of row counts up to the largest graph size that ran eagerly,
    in FULL (decode) graphs only."""
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    # FULL graphs capture with the runtime mode FULL (V1 runner) or NONE (Model
    # Runner V2); a PIECEWISE capture means the PRQ ops were not split out.
    if (
        is_forward_context_available()
        and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE
    ):
        raise RuntimeError(
            "PRQ ops must not be captured in piecewise CUDA graphs; they are "
            f"splitting ops ({', '.join(_PRQ_SPLITTING_OPS)})"
        )
    limit = max(graph_sizes, default=0)
    if rows > limit:
        raise RuntimeError(
            f"PRQ graph capture of {rows} rows is above the largest planned "
            f"CUDA graph size {limit}"
        )
    if rows not in warmed:
        raise RuntimeError(
            f"PRQ graph capture of {rows} rows requires an eager call of that size"
        )


# PRQ linear layers by prefix, for compiled calls without a forward context (a
# compiled multimodal encoder runs before the decoder step sets one).
_LINEAR_LAYERS: "dict[str, weakref.WeakSet[torch.nn.Module]]" = {}


def _register_linear_layer(prefix: str, layer: torch.nn.Module) -> None:
    _LINEAR_LAYERS.setdefault(prefix, weakref.WeakSet()).add(layer)


def _linear_layer(prefix: str) -> torch.nn.Module:
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if is_forward_context_available():
        return get_forward_context().no_compile_layers[prefix]
    owners = list(_LINEAR_LAYERS.get(prefix, ()))
    if len(owners) == 1:
        return owners[0]
    if len(owners) > 1:
        # The compiled call names the layer by prefix only; it must not pick
        # another model's weights.
        raise RuntimeError(
            f"PRQ layer {prefix} runs without a forward context (a compiled "
            "multimodal encoder) while several models in this process have a "
            "layer of that name; run one such model per process"
        )
    raise KeyError(f"no live PRQ layer {prefix}")


def _workspace_views(specs, device) -> tuple[torch.Tensor, ...]:
    """Views of vLLM's shared workspace; fresh tensors outside a worker."""
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        is_workspace_manager_initialized,
    )

    specs = [(tuple(shape), dtype) for shape, dtype in specs]
    if not specs:
        return ()
    if not is_workspace_manager_initialized():
        return tuple(torch.empty(s, dtype=d, device=device) for s, d in specs)
    if _on_shared_experts_stream():
        raise RuntimeError(
            "PRQ layers must not run on vLLM's auxiliary CUDA stream (for "
            "example shared experts run outside MoERunner: set "
            "VLLM_DISABLE_SHARED_EXPERTS_STREAM=1)"
        )
    return tuple(current_workspace_manager().get_simultaneous(*specs))


def _workspace_lane_state() -> dict[str, Any] | None:
    """Per-(ubatch, lane) scratch tracking stored in WorkspaceManager."""
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        is_workspace_manager_initialized,
    )

    if not is_workspace_manager_initialized():
        return None
    return current_workspace_manager().get_persistent_resource(
        "prq_moe_lane", lambda: {"ptr": None, "runtimes": weakref.WeakSet()}
    )


def _on_shared_experts_stream() -> bool:
    """Whether the current CUDA stream is vLLM's auxiliary stream (shared
    experts and other overlapped work)."""
    from vllm.utils.torch_utils import aux_stream

    stream = aux_stream()
    return stream is not None and torch.cuda.current_stream() == stream


def _storage(tensors) -> int | None:
    return tensors[0].untyped_storage().data_ptr() if tensors else None


def _aligned_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.contiguous()
    return tensor if tensor.data_ptr() % 16 == 0 else tensor.clone()


_OPTIONAL_SCALARS = ("prefill_global", "input_scale", "weight_scale_2")


def _register_scalar_buffer(layer, name: str, shape, loader, shards) -> None:
    """Register an optional CPU float32 scalar buffer (NaN = absent)."""
    layer.register_buffer(
        name, torch.full(shape, float("nan"), dtype=torch.float32, device="cpu")
    )
    buf = getattr(layer, name)
    buf.weight_loader = loader
    buf.dummy_weight_value = float("nan")
    buf.w2s_loaded = set()
    buf.w2s_shards = tuple(shards)
    buf.prq_name = name


def _store_scalar(param, loaded_weight, shard, index, name: str) -> None:
    """Validate one finite positive float32 scalar and enforce shard agreement."""
    if loaded_weight.numel() != 1 or loaded_weight.dtype != torch.float32:
        raise ValueError(
            f"invalid PRQ scalar {name}: expected one float32, got "
            f"{loaded_weight.dtype}{tuple(loaded_weight.shape)}"
        )
    value = loaded_weight.reshape(()).to(param.device)
    if not bool(torch.isfinite(value)) or not bool(value > 0):
        raise ValueError(f"PRQ scalar {name} must be finite and positive")
    current = param.data[index]
    if not bool(torch.isnan(current)) and not bool(current == value):
        raise ValueError(
            f"PRQ {name}: projections of one GEMM have different {param.prq_name}"
        )
    current.copy_(value)
    param.w2s_loaded.add((shard, index))


def _load_scalar(
    param, name: str, *, kind: str = "prefill_global"
) -> torch.Tensor | None:
    """Return loaded optional scalar(s), or None if absent (or all-1 weight_scale_2)."""
    if not param.w2s_loaded:
        if not bool(torch.isnan(param.data).all()):
            raise ValueError(
                f"PRQ {name}: {param.prq_name} written without the PRQ weight loader"
            )
        return None
    indices = range(param.numel()) if param.dim() else [()]
    if param.w2s_loaded != {(sh, i) for sh in param.w2s_shards for i in indices}:
        raise ValueError(
            f"PRQ {name}: {param.prq_name} must be given for every projection"
        )
    values = param.data.reshape(-1).contiguous()
    if kind == "input_scale":
        if not bool((values == values[0]).all()):
            raise ValueError(f"PRQ {name}: static input scales differ within the layer")
        if not bool(torch.isfinite(1.0 / values[0])):
            raise ValueError(f"PRQ {name}: 1 / input_scale is not a finite float32")
        logger.info_once("PRQ static A4 input scales loaded (A4 rows only)")
        return values[:1].clone()
    if kind == "weight_scale_2":
        return None if bool((values == 1).all()) else values
    if param.prq_name.endswith("prefill_global"):
        logger.info_once("PRQ W2-s prefill globals loaded (A4 rows only)")
    return values


def _copy_dense_scalar(param, loaded_weight, loaded_shard_id=None, *args, **kwargs):
    """Dense weight loader for replicated optional scalars."""
    if loaded_shard_id is None:
        shards = param.w2s_shards
    elif isinstance(loaded_shard_id, tuple):
        shards = loaded_shard_id
    else:
        shards = (loaded_shard_id,)
    name = ".".join(filter(None, (getattr(param, "prq_layer", ""), param.prq_name)))
    for shard in shards:
        _store_scalar(param, loaded_weight, shard, (), name)


# --------------------------------------------------------------------------
# Dense layers (shared experts).
# --------------------------------------------------------------------------


@torch.library.custom_op("vllm::prq_linear_out", mutates_args=("out",))
def _prq_linear_out_op(
    x: torch.Tensor, bias: torch.Tensor | None, out: torch.Tensor, prefix: str
) -> None:
    """Dense PRQ call into a caller output. As a piecewise splitting op its output
    must keep its address between capture and replay (the next graph piece reads
    it), so the caller allocates `out` in traced code, as for attention."""
    _linear_layer(prefix).quant_method.runtime(x, bias, out=out)


@_prq_linear_out_op.register_fake
def _prq_linear_out_fake(x, bias, out, prefix) -> None:
    return None


class PrqLinearRuntime:
    """Prepared B12X PRQ dense matrix: an A16 plan for decode rows and an A4
    plan for prefill rows, on the same packed weight."""

    single_request = False  # the engine schedules one request (max_num_seqs 1)

    def __init__(
        self,
        seeds: torch.Tensor,
        scales: torch.Tensor,
        *,
        codec: PrqCodec = PRQ2,
        capacity: int,
        graph_sizes: tuple[int, ...],
        decode_capacity: int,
        decode_query: int = 1,
        codebook: str | None = None,
        prefill_global: torch.Tensor | None = None,
        input_scale: torch.Tensor | None = None,
        weight_scale_2: torch.Tensor | None = None,
    ):
        api = get_b12x_blockscaled()
        assert api is not None
        self.api = api
        if weight_scale_2 is not None and prefill_global is not None:
            raise ValueError(
                "PRQ dense layers do not support weight_scale_2 together with "
                "W2-s prefill globals yet"
            )
        self.outputs, seed_k = seeds.shape
        self.k, self.device = codec.in_features(seed_k), seeds.device
        self.packed = api.pack_weight(
            _aligned_contiguous(seeds),
            _aligned_contiguous(scales),
            recipe=codec.dense_recipe,
            **({} if codebook is None else {"p1_codebook": codebook}),
            **(
                {}
                if prefill_global is None
                else {"global_scale": prefill_global.to(seeds.device)}
            ),
            **(
                {}
                if weight_scale_2 is None
                else {"weight_scale_2": weight_scale_2.to(seeds.device)}
            ),
        )
        scale_kind = (
            "w2s"
            if prefill_global is not None
            else "none"
            if weight_scale_2 is None
            else "multiplier"
        )
        self.activation_scale = (
            torch.ones(1, dtype=torch.float32, device=self.device)
            if input_scale is None
            else (1.0 / input_scale.to(self.device, torch.float32)).reshape(1)
        )

        def plan(mode, tokens, exact_m):
            return api.plan_regimes(
                api.BlockscaledQuery(
                    recipe=self.packed.codec,
                    num_tokens=tokens,
                    in_features=self.k,
                    padded_in_features=self.k,
                    out_features=self.packed.out_features,
                    activation_mode="quantized" if mode == "a4" else "a16",
                    activation_scale_available=mode == "a4",
                    global_scale_kind=scale_kind,
                    output_mode="provided",
                    workspace_form="provided",
                ),
                exact_m=exact_m,
            )

        self.graph_sizes = frozenset(graph_sizes)
        self.warmed: set[int] = set()
        self.decode_capacity = decode_capacity
        self.decode_query = decode_query
        exact = {m for m in self.graph_sizes if m <= decode_capacity} | {1}
        self.plans = {
            True: plan("a16", decode_capacity + 1, tuple(sorted(exact))),
            # Prefill rows never run inside a CUDA graph: one capacity plan.
            False: plan("a4", capacity, ()),
        }
        self.capacity = capacity
        dev_ctx = (
            torch.accelerator.device_index(self.device.index)
            if self.device.type == "cuda"
            else nullcontext()
        )
        with dev_ctx:
            self.workspace_bytes = {
                decode: max(
                    api.workspace_size(c)
                    for c in (getattr(p, "variants", None) or {0: p}).values()
                )
                for decode, p in self.plans.items()
            }

    def _run(self, x: torch.Tensor, bias, decode: bool, out=None) -> torch.Tensor:
        if out is None:
            out = x.new_empty((x.shape[0], self.outputs))
        options: dict[str, Any] = {}
        if self.workspace_bytes[decode]:
            options["workspace"] = _workspace_views(
                (((self.workspace_bytes[decode],), torch.uint8),),
                self.device,
            )[0]
        if not decode:
            options["activation_global_scale"] = self.activation_scale
        return self.api.mm(
            x, self.packed, out, plan=self.plans[decode], bias=bias, **options
        )

    def _decode(self, rows: int) -> int:
        return _decode_rows(rows, self.decode_query, self.single_request)

    def __call__(
        self,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        warmup: bool = False,
    ) -> torch.Tensor:
        if x.dtype != torch.bfloat16 or x.shape[-1] != self.k:
            raise ValueError("PRQ dense execution requires BF16 [..., K] input")
        rows = x.numel() // self.k
        shape = (*x.shape[:-1], self.outputs)
        if out is None:
            out = x.new_empty(shape)
        if not rows:
            return out
        decode = rows if warmup else self._decode(rows)
        if x.is_cuda and torch.cuda.is_current_stream_capturing():
            from vllm.forward_context import is_forward_context_available

            if is_forward_context_available():
                if decode != rows:
                    raise RuntimeError(
                        "PRQ CUDA graph capture requires decode (A16) rows"
                    )
                _check_capture(rows, self.graph_sizes, self.warmed)
        elif decode == rows and rows <= max(self.graph_sizes, default=0):
            self.warmed.add(rows)
        source = _aligned_contiguous(x.reshape(-1, self.k))
        target = out.view(rows, self.outputs)
        is_decode = decode == rows
        limit = self.decode_capacity if is_decode else self.capacity
        for piece in _pieces(0, rows, limit):
            rows_in = source if piece == slice(0, rows) else source[piece]
            self._run(_aligned_contiguous(rows_in), bias, is_decode, target[piece])
        return out


class _PrqNoReload(torch.nn.Module, WeightReloadValidator):
    """Child module so `reload_weights` rejects PRQ before mutating any layer."""

    def validate_weight_reload(self) -> None:
        raise RuntimeError("Weight reloading is not supported for PRQ layers")


@register_weight_loader_v2_supported_method
class ModelOptPrqLinearMethod(LinearMethodBase):
    """Load PRQ seeds and scales and run the prepared B12X dense API."""

    shared_experts_on_main_stream = True

    def moe_forward_entry(self, has_shared_experts: bool):
        """For a PRQ shared-expert linear inside a non-PRQ MoE layer: the MoE
        layer runs through the PRQ splitting op (see MoERunner)."""
        return prq_moe_forward_entry(has_shared_experts)

    def __init__(self, recipe: PrqRecipe, prefix: str):
        self.recipe = recipe
        self.codec, self.group_size = recipe.codec, recipe.group_size
        self.prefix = prefix
        api = get_b12x_blockscaled()
        if api is None or not api.is_supported():
            raise ValueError("PRQ dense weights require B12X on SM12x")
        _require_prq_b12x(self.codec)
        if self.group_size not in self.codec.dense_group_sizes:
            raise ValueError(
                f"{self.codec.quant_algo} dense weights require group_size in "
                f"{self.codec.dense_group_sizes}: {prefix}"
            )

    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **extra_weight_attrs,
    ):
        n, k = sum(output_partition_sizes), input_size_per_partition
        group = self.group_size
        if params_dtype != torch.bfloat16 or k % 64 or n % 8:
            raise ValueError(
                f"PRQ dense weights require BF16, K divisible by 64 and N by 8: "
                f"{self.prefix} has K{k} N{n}"
            )
        if k % group or input_size % group:
            raise ValueError(
                f"PRQ {self.prefix}: padded rows (K {k} not a multiple of group_size "
                f"{group}) are not supported yet "
                "(needs FlashInfer pack_weight(in_features=...) logical-K support)"
            )
        weight_loader = extra_weight_attrs["weight_loader"]
        for name, shape, dtype, width in (
            (
                "weight",
                (n, self.codec.seed_bytes(k)),
                torch.uint8,
                self.codec.seed_bytes(input_size),
            ),
            ("weight_scale", (n, k // group), torch.float8_e4m3fn, input_size // group),
        ):
            layer.register_parameter(
                name,
                ModelWeightParameter(
                    data=torch.empty(shape, dtype=dtype),
                    input_dim=1,
                    output_dim=0,
                    weight_loader=self._checked_loader(weight_loader, dtype, width),
                ),
            )
        shards = tuple(getattr(layer, "shard_ids", (None,)))
        for name in _OPTIONAL_SCALARS:
            _register_scalar_buffer(layer, name, (), _copy_dense_scalar, shards)
        layer.weight_scale_2.prq_layer = self.prefix
        config = get_current_vllm_config()
        _check_parallel(config)
        self.graph_sizes = _graph_sizes(config)
        self.decode_capacity = max(
            _decode_capacity(config), max(self.graph_sizes, default=0)
        )
        self.decode_query = _decode_query(config)
        # prq_linear_out finds the layer through the forward context, or without
        # one (a compiled multimodal encoder) by its prefix in this process.
        forward_context = config.compilation_config.static_forward_context
        if forward_context.get(self.prefix, layer) is not layer:
            raise ValueError(
                f"Duplicate layer name in the forward context: {self.prefix}"
            )
        forward_context[self.prefix] = layer
        _register_linear_layer(self.prefix, layer)
        layer._prq_no_reload = _PrqNoReload()

    def _checked_loader(self, weight_loader, dtype: torch.dtype, width: int):
        """Check checkpoint dtype and full input width before TP sharding."""

        def load(param, loaded_weight: torch.Tensor, *args, **kwargs):
            if loaded_weight.dtype != dtype or (
                loaded_weight.dim() != 2 or loaded_weight.shape[1] != width
            ):
                raise ValueError(
                    f"invalid PRQ tensor for {self.prefix}: expected {dtype} "
                    f"[N, {width}], got {loaded_weight.dtype}"
                    f"{tuple(loaded_weight.shape)}"
                )
            return weight_loader(param, loaded_weight, *args, **kwargs)

        return load

    def process_weights_after_loading(self, layer):
        if getattr(self, "runtime", None) is not None:
            raise RuntimeError("Weight reloading is not supported for PRQ layers")
        padding = getattr(layer, "padding_size", 0)
        if padding:
            # A padded merged layer's loader zeroes extra rows in `weight` only.
            layer.weight_scale.data[-padding:].view(torch.uint8).zero_()
        config = get_current_vllm_config()
        capacity = _token_capacity(config, self.graph_sizes)
        self.runtime = PrqLinearRuntime(
            layer.weight.data,
            layer.weight_scale.data,
            codec=self.codec,
            capacity=capacity,
            graph_sizes=self.graph_sizes,
            decode_capacity=self.decode_capacity,
            decode_query=self.decode_query,
            codebook=self.recipe.codebook,
            prefill_global=_load_scalar(
                layer.prefill_global, f"{self.prefix}.prefill_global"
            ),
            input_scale=_load_scalar(
                layer.input_scale, f"{self.prefix}.input_scale", kind="input_scale"
            ),
            weight_scale_2=_load_scalar(
                layer.weight_scale_2,
                f"{self.prefix}.weight_scale_2",
                kind="weight_scale_2",
            ),
        )
        del layer.prefill_global, layer.input_scale, layer.weight_scale_2
        self.runtime.single_request = config.scheduler_config.max_num_seqs == 1
        # The packed weight owns the storage; drop the loader parameters.
        del layer.weight, layer.weight_scale
        layer.register_buffer("prq2_seed_pairs", self.runtime.packed.values)
        layer.register_buffer("prq2_weight_scales", self.runtime.packed.metadata)
        # A [0, K/2] view of the logical width; LoRA reads the layer device
        # from it.
        layer.register_buffer(
            "weight",
            torch.empty(
                (0, self.runtime.k // 2), dtype=torch.uint8, device=self.runtime.device
            ),
            persistent=False,
        )
        # Prepare every decode graph size before capture.
        for rows in sorted(self.graph_sizes):
            if rows > self.decode_capacity:
                continue
            self.runtime(
                torch.zeros(
                    rows,
                    self.runtime.k,
                    dtype=torch.bfloat16,
                    device=layer.prq2_seed_pairs.device,
                ),
                warmup=True,
            )

    def apply(self, layer, x, bias=None):
        runtime = self.runtime
        if not torch.compiler.is_compiling():
            return runtime(x, bias)
        # The runtime picks its plans per step; keep that out of the traced graph
        # (a splitting op). The output is allocated here, in traced code, so its
        # address is the same at capture and replay of the next graph piece.
        out = x.new_empty((*x.shape[:-1], runtime.outputs))
        torch.ops.vllm.prq_linear_out(
            x.reshape(-1, x.shape[-1]), bias, out.view(-1, runtime.outputs), self.prefix
        )
        return out


# --------------------------------------------------------------------------
# Routed experts.
# --------------------------------------------------------------------------


class PrqMoERuntime:
    """Prepared B12X PRQ routed experts.

    Decode rows run W2A16 on the A4 planes (B12X `a16_max_tokens`) and
    prefill rows run W2A4; both handles share the weights. Decode executions
    are planned for exact token counts: every count up to the largest CUDA graph
    size is kept (graphs replay them); other decode counts use one capacity
    plan per power of two. Prefill
    executions are capacity plans (B12X binds fewer rows to them): one for
    chunks of up to 128 rows and one up to `prefill_rows`, so prompts of new
    lengths do not prepare B12X sessions (device syncs) while serving. Prefill
    chunks in `_STAGED_PREFILL_TOKENS` run the staged kernels where B12X
    admits the shape."""

    single_request = False  # see PrqLinearRuntime
    prefill_rows = 0  # the largest prefill call; 0: exact plans above 128 rows

    def __init__(
        self,
        w13_seeds: torch.Tensor,
        w13_scales: torch.Tensor,
        w2_seeds: torch.Tensor,
        w2_scales: torch.Tensor,
        *,
        recipe: PrqRecipe | None = None,
        layout: PrqMoELayout = PRQ_MOE_LAYOUTS[MoEActivation.RELU2_NO_MUL],
        graph_sizes: tuple[int, ...],
        decode_capacity: int,
        decode_query: int = 1,
        prefill_globals: tuple[torch.Tensor, torch.Tensor] | None = None,
        input_scales: tuple[torch.Tensor, torch.Tensor] | None = None,
        weight_scales_2: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        recipe = recipe or PrqRecipe(PRQ2, 128, 128)
        moe = get_b12x_fused_moe()
        assert moe is not None
        self.moe = moe
        self.codec, self.layout = recipe.codec, layout
        self.staged_prefill_required = recipe.staged_prefill_required
        self.device = w13_seeds.device
        self.hidden = recipe.codec.in_features(w13_seeds.shape[2])
        self.w2s = prefill_globals is not None
        self.graph_sizes = frozenset(graph_sizes)
        self.decode_capacity = decode_capacity
        self.decode_query = decode_query
        self._pinned_executions: OrderedDict = OrderedDict()
        self._executions: OrderedDict = OrderedDict()
        self.prepared_calls = 0
        static = {}
        if input_scales is not None:
            static = {
                "w13_input_scale": input_scales[0].to(self.device),
                "w2_input_scale": input_scales[1].to(self.device),
            }
        if weight_scales_2 is not None:
            # Per-expert weight scales (ModelOpt weight_scale_2), float32 [E].
            static |= {
                "w13_weight_scale_2": weight_scales_2[0].to(self.device),
                "w2_weight_scale_2": weight_scales_2[1].to(self.device),
            }
        weights = moe.PRQ2Weights(
            w13_seeds=_aligned_contiguous(w13_seeds),
            w13_scales=_aligned_contiguous(w13_scales),
            w2_seeds=_aligned_contiguous(w2_seeds),
            w2_scales=_aligned_contiguous(w2_scales),
            # W2-s: per-expert FP32 prefill globals [E] (A4 only).
            **(
                {}
                if prefill_globals is None
                else {
                    "w13_prefill_global": prefill_globals[0].to(self.device),
                    "w2_prefill_global": prefill_globals[1].to(self.device),
                }
            ),
            **static,
        )

        def prepare(a16_max_tokens):
            plan = moe.plan_weights(
                source=recipe.codec.moe_source(
                    moe,
                    recipe.group_size,
                    recipe.w2_group_size,
                    recipe.codebook,
                    w2s=prefill_globals is not None,
                    static_input=input_scales is not None,
                ),
                activation=moe.ActivationSpec(
                    mode="a4",
                    nonlinearity=layout.nonlinearity,
                    io_dtype=torch.bfloat16,
                    a16_max_tokens=a16_max_tokens,
                ),
                geometry=moe.MoEGeometry(
                    num_experts=w13_seeds.shape[0],
                    hidden_size=self.hidden,
                    intermediate_size=w13_seeds.shape[1] // layout.w13_parts,
                ),
            )
            return moe.prepare_weights(plan=plan, weights=weights)

        self.experts = prepare(0)
        self.decode_experts = prepare(decode_capacity)
        for name in ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale"):
            if (
                getattr(self.decode_experts._impl, name).data_ptr()
                != getattr(self.experts._impl, name).data_ptr()
            ):
                raise RuntimeError("PRQ A16 decode must share the A4 weights")

    def _staged_geometry(self, top_k: int) -> bool:
        """Whether B12X has staged prefill kernels for these experts (SM12x)."""
        if torch.cuda.get_device_capability(self.device) not in ((12, 0), (12, 1)):
            return False
        from b12x.moe.fused_moe._tuning import _prq2_staged_prefill_geometry

        geometry = self.experts.plan.geometry
        return _prq2_staged_prefill_geometry(
            geometry.num_experts, self.hidden, geometry.intermediate_size, top_k
        )

    def _prefill_chunk_limit(self, top_k: int) -> int:
        from b12x.moe.fused_moe._impl import _dynamic_token_chunk_limit

        geometry = self.experts.plan.geometry
        limit = _dynamic_token_chunk_limit(
            geometry.num_experts,
            self.hidden,
            geometry.intermediate_size,
            top_k,
            "nvfp4",
        )
        if self.layout.nonlinearity == "relu2":
            limit = min(limit, _STAGED_PREFILL_TOKENS[1])
        return limit

    def check_long_prefill(self, top_k: int, max_rows: int) -> None:
        """Fail at load, not at the first long prefill, when calls of up to
        `max_rows` rows can exceed 128 and B12X has no A4 kernel above 128
        tokens for these experts (PRQ1, PRQ3, G32/G16)."""
        low, _ = _STAGED_PREFILL_TOKENS
        if max_rows < low or not self.staged_prefill_required:
            return
        group = self.experts.plan.source.prq2_group_size
        if not self._staged_geometry(top_k):
            raise ValueError(
                f"{self.codec.quant_algo} with group_size {group}: prefill above "
                "128 tokens needs a B12X staged geometry "
                "(_prq2_staged_prefill_geometry) on SM12x"
            )

    def _staged_prefill_config(self, tokens: int, top_k: int):
        low, high = _STAGED_PREFILL_TOKENS
        # The staged override is ReLU2 only; for gated experts B12X picks its
        # staged kernels itself.
        if not low <= tokens <= high or self.layout.nonlinearity != "relu2":
            return None
        if not self._staged_geometry(top_k):
            return None
        return self.moe.MoeDecodeConfig(
            backend="dynamic",
            route_planner="internal",
            max_active_clusters=None,
            dynamic_tile_m=128,
            dynamic_route_mode="grouped",
            nvfp4_share_input=True,
            nvfp4_materialize_intermediate=True,
        )

    def _scratch_current(self, scratch) -> bool:
        """Whether `scratch` still views the current lane's workspace buffer."""
        from vllm.v1.worker.workspace import (
            current_workspace_manager,
            is_workspace_manager_initialized,
        )

        if scratch is None:
            return False
        if not is_workspace_manager_initialized():
            return True
        if current_workspace_manager().is_locked():
            return True
        fresh = _workspace_views(((t.shape, t.dtype) for t in scratch), self.device)
        return _storage(fresh) == _storage(scratch)

    def _key(self, x, topk_ids, decode: bool) -> tuple[int, int, bool]:
        """Execution key: (planned tokens, top_k, decode)."""
        rows, top_k = x.shape[0], topk_ids.shape[1]
        low, high = _STAGED_PREFILL_TOKENS
        if not decode and rows < low:
            rows = low - 1  # the fused A4 loop
        elif not decode and rows <= high:
            rows = max(rows, self._prefill_capacities(top_k)[1])  # the staged kernels
        elif decode and rows not in self.graph_sizes:
            warmed = [s for s in self.graph_sizes if rows <= s <= self.decode_capacity]
            rows = (
                min(warmed)
                if warmed
                else min(1 << (rows - 1).bit_length(), max(rows, self.decode_capacity))
            )
        return (rows, top_k, decode)

    def _prefill_capacities(self, top_k: int) -> tuple[int, int]:
        low, high = _STAGED_PREFILL_TOKENS
        return low - 1, min(self.prefill_rows, high, self._prefill_chunk_limit(top_k))

    def _prepare(self, x, topk_ids, topk_weights, decode: bool):
        from b12x.preparation import PreparationSession, PreparedCall

        moe = self.moe
        key = self._key(x, topk_ids, decode)
        pinned = decode or key[0] in self._prefill_capacities(key[1])
        executions, capacity = (
            (self._pinned_executions, None) if pinned else (self._executions, 3)
        )
        cached = executions.get(key)
        if cached is not None and not self._scratch_current(cached[2]):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("PRQ graph capture found a moved vLLM workspace")
            executions.pop(key)[0].close()
            cached = None
        if cached is not None:
            if capacity is not None:
                executions.move_to_end(key)
            return cached
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"PRQ graph capture of {key} requires an eager call")
        self.prepared_calls += 1
        override = None if decode else self._staged_prefill_config(*key[:2])
        plan = moe.plan_execution(
            experts=self.decode_experts if decode else self.experts,
            capacity=moe.ExecutionCapacity(max_tokens=key[0], top_k=key[1]),
            invocation={"fast_math": False},
            routing=moe.RoutingSpec(deterministic_output=key[0] > 1 and not decode),
            override=override,
        )
        if capacity is not None and len(executions) == capacity:
            executions.popitem(last=False)[1][0].close()
        prepared_scratch = None

        def prepare_call(state):
            nonlocal prepared_scratch
            specs = [(s.shape, s.dtype) for s in state.scratch.scratch_specs()]
            # Bind workspace copies so the session holds no caller tensors.
            views = _workspace_views(
                specs + [(t.shape, t.dtype) for t in (x, topk_ids, topk_weights, x)],
                self.device,
            )
            scratch = views[: len(specs)]
            a, ids, weights, output = views[len(specs) :]
            a.copy_(x)
            ids.copy_(topk_ids)
            weights.copy_(topk_weights)
            prepared_scratch = scratch
            binding = state.bind(
                a=a, topk_ids=ids, topk_weights=weights, output=output, scratch=scratch
            )
            if override is not None and state.config.to_dict() != override.to_dict():
                raise RuntimeError("PRQ prefill selected a different B12X config")
            return PreparedCall(
                run=lambda: state.run(binding), output=output, owners=(scratch, binding)
            )

        session = PreparationSession(
            device=self.device, autotune=False, compile_workers=0
        )
        try:
            session.prepare((plan.request(name="prq2", prepare_call=prepare_call),))
            if prepared_scratch is None:
                raise RuntimeError("B12X preparation created no PRQ scratch")
        except BaseException:
            session.close()
            raise
        entry = (session, plan, prepared_scratch)
        executions[key] = entry
        state = _workspace_lane_state()
        storage = _storage(prepared_scratch)
        if state is not None:
            state["runtimes"].add(self)
            if storage != state["ptr"]:
                # Release this lane's old workspace across all layers before profiling.
                state["ptr"] = storage
                for runtime in list(state["runtimes"]):
                    runtime._drop_stale()
        if executions.get(key) is not entry:
            return self._prepare(x, topk_ids, topk_weights, decode)
        return entry

    def _drop_stale(self) -> None:
        """Close executions viewing a replaced buffer and re-warm graph decode
        and <=128-row short prefill plans on the new buffer."""
        short = _STAGED_PREFILL_TOKENS[0] - 1
        rewarm_short = []
        rewarm_graphs = []
        for executions in (self._pinned_executions, self._executions):
            for key, entry in list(executions.items()):
                if not self._scratch_current(entry[2]):
                    executions.pop(key)[0].close()
                    if executions is not self._pinned_executions:
                        continue
                    if not key[2] and key[0] == short:
                        rewarm_short.append(key[1])
                    elif key[2] and key[0] in self.graph_sizes:
                        rewarm_graphs.append((key[0], key[1]))
        for tokens, top_k in rewarm_graphs:
            self._run(*self._inputs(tokens, top_k), True)
        for top_k in rewarm_short:
            self._warm_short_prefill(top_k)

    def _inputs(self, tokens: int, top_k: int):
        experts = self.experts.plan.geometry.num_experts
        ids = torch.arange(tokens * top_k, dtype=torch.int32, device=self.device)
        x = torch.zeros(tokens, self.hidden, dtype=torch.bfloat16, device=self.device)
        weights = torch.full(
            (tokens, top_k), 1 / top_k, dtype=torch.float32, device=self.device
        )
        return x, weights, (ids % experts).reshape(tokens, top_k)

    def _warm_short_prefill(self, top_k: int) -> None:
        x, weights, ids = self._inputs(1, top_k)
        self._prepare(x, ids, weights, decode=False)

    def warmup(self, top_k: int) -> None:
        """Prepare decode graph sizes and the short prefill plan during b12x
        warm-up (after the profile run sizes the shared workspace)."""
        for tokens in sorted(self.graph_sizes):
            if tokens <= self.decode_capacity:
                self._run(*self._inputs(tokens, top_k), True)
        if self.prefill_rows:
            self._warm_short_prefill(top_k)

    def close(self) -> None:
        entries = (*self._executions.values(), *self._pinned_executions.values())
        self._executions.clear()
        self._pinned_executions.clear()
        with ExitStack() as stack:
            for session, _, _ in entries:
                stack.callback(session.close)

    def _run(self, x, topk_weights, topk_ids, decode: bool) -> torch.Tensor:
        capturing = torch.cuda.is_current_stream_capturing()
        key = self._key(x, topk_ids, decode)
        if capturing:
            if not decode:
                raise RuntimeError(
                    "PRQ MoE CUDA graph capture requires decode (A16) rows"
                )
            warmed = {
                k[0]
                for k in self._pinned_executions
                if k[0] in self.graph_sizes and k[1:] == key[1:]
            }
            _check_capture(key[0], self.graph_sizes, warmed)
        session, execution, scratch = self._prepare(x, topk_ids, topk_weights, decode)
        output = torch.empty_like(x)
        with session.capture() if capturing else nullcontext():
            binding = self.moe.bind(
                execution,
                a=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                output=output,
                scratch=scratch,
            )
            self.moe.run(binding=binding)
        return output

    def __call__(self, x, topk_weights, topk_ids):
        if x.dtype != torch.bfloat16 or x.ndim != 2 or x.shape[1] != self.hidden:
            raise ValueError("PRQ MoE requires BF16 [tokens, hidden_size] input")
        if topk_ids.dtype != torch.int32 or topk_ids.shape != topk_weights.shape:
            raise ValueError("PRQ MoE requires matching routes and int32 expert IDs")
        rows = x.shape[0]
        if not rows:
            return torch.empty_like(x)
        x = _aligned_contiguous(x)
        topk_ids = topk_ids.contiguous()
        if topk_weights.dtype != torch.float32:
            topk_weights = topk_weights.float()
        topk_weights = topk_weights.contiguous()
        is_decode = _decode_rows(rows, self.decode_query, self.single_request) == rows
        limit = (
            self.decode_capacity
            if is_decode
            else self._prefill_chunk_limit(topk_ids.shape[1])
        )
        if rows <= limit:
            return self._run(x, topk_weights, topk_ids, is_decode)
        return torch.cat(
            [
                self._run(x[r], topk_weights[r], topk_ids[r], is_decode)
                for r in _pieces(0, rows, limit)
            ]
        )


def _prq_moe_forward_out(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    shared_experts_input: torch.Tensor | None,
    input_ids: torch.Tensor | None,
    layer_name: _layer_name_type,
    out: torch.Tensor,
    shared_out: torch.Tensor | None,
) -> None:
    """The MoE layer (routing, shared experts, PRQ routed experts) into caller
    outputs. As a piecewise splitting op its outputs must keep their addresses
    between capture and replay (the next graph piece reads them), so the entry
    allocates them in traced code, as for attention."""
    layer = get_layer_from_name(_resolve_layer_name(layer_name))
    result = layer._forward_impl(
        hidden_states, router_logits, shared_experts_input, input_ids
    )
    shared, routed = result if isinstance(result, tuple) else (None, result)
    out.copy_(routed)
    if shared_out is not None:
        shared_out.copy_(shared)


def _prq_moe_forward_out_fake(
    hidden_states,
    router_logits,
    shared_experts_input,
    input_ids,
    layer_name,
    out,
    shared_out,
) -> None:
    return None


direct_register_custom_op(
    op_name="prq_moe_forward_out",
    op_func=_prq_moe_forward_out,
    mutates_args=["out", "shared_out"],
    fake_impl=_prq_moe_forward_out_fake,
    tags=(torch.Tag.needs_exact_strides,),
)


def _routed_out(hidden_states: torch.Tensor, hidden_dim_unpadded: int):
    """The routed output buffer, as the moe_forward fake: narrower than the
    input when the routed kernel writes an unpadded hidden size (e.g. PRQ
    shared experts next to TRT-LLM MXFP4 routed experts)."""
    if hidden_dim_unpadded > 0:
        return hidden_states.new_empty((*hidden_states.shape[:-1], hidden_dim_unpadded))
    return torch.empty_like(hidden_states)


def prq_moe_forward_entry(has_shared_experts: bool):
    """The MoE forward entry for a layer whose routed or shared experts hold PRQ
    layers: the splitting op keeps the PRQ calls out of piecewise graphs."""
    return _prq_moe_shared_entry if has_shared_experts else _prq_moe_entry


def _call_prq_moe_entry(
    hidden_states,
    router_logits,
    shared_experts_input,
    input_ids,
    layer_name,
    hidden_dim_unpadded,
    *,
    with_shared: bool,
):
    out = _routed_out(hidden_states, hidden_dim_unpadded)
    shared_out = (
        torch.empty_like(
            hidden_states if shared_experts_input is None else shared_experts_input
        )
        if with_shared
        else None
    )
    torch.ops.vllm.prq_moe_forward_out(
        hidden_states,
        router_logits,
        shared_experts_input,
        input_ids,
        layer_name,
        out,
        shared_out,
    )
    return (shared_out, out) if with_shared else out


def _prq_moe_entry(*args):
    return _call_prq_moe_entry(*args, with_shared=False)


def _prq_moe_shared_entry(*args):
    return _call_prq_moe_entry(*args, with_shared=True)


class ModelOptPrqMoEMethod(FusedMoEMethodBase):
    """Load PRQ expert seeds and scales and run the B12X PRQ fused MoE."""

    shared_experts_on_main_stream = True  # see ModelOptPrqLinearMethod

    def __init__(self, moe_config: FusedMoEConfig, recipe: PrqRecipe, prefix: str):
        super().__init__(moe_config)
        self.recipe, self.codec = recipe, recipe.codec
        self.prefix = prefix
        moe = get_b12x_fused_moe()
        if moe is None or not moe.is_supported():
            raise ValueError("PRQ routed experts require B12X on SM12x")
        _require_prq_b12x(recipe.codec)
        if moe_config.moe_backend not in ("auto", "b12x"):
            raise ValueError("PRQ routed experts require the b12x MoE backend")
        parallel = moe_config.moe_parallel_config
        if parallel.use_ep or parallel.ep_size != 1 or parallel.enable_eplb:
            raise ValueError("PRQ routed experts support TP, not EP or EPLB")
        clamp = ("swiglu_limit", "swiglu_alpha", "swiglu_beta")
        if any(getattr(moe_config, name, None) is not None for name in clamp):
            raise ValueError(
                "PRQ routed experts do not support a SwiGLU limit/alpha/beta"
            )
        if moe_config.in_dtype != torch.bfloat16:
            raise ValueError("PRQ routed experts require BF16 activations")
        if moe_config.has_bias:
            raise ValueError("PRQ routed experts require bias-free experts")
        self.layout = prq_moe_layout(moe_config.activation)
        if recipe.group_size not in self.codec.group_sizes:
            raise ValueError(
                f"{self.codec.quant_algo} routed experts require group_size in "
                f"{self.codec.group_sizes}: {prefix}"
            )

    @property
    def topk_indices_dtype(self) -> torch.dtype | None:
        return torch.int32

    def moe_forward_entry(self, has_shared_experts: bool):
        """The MoERunner forward entry: vllm::prq_moe_forward_out with outputs
        allocated in traced code (a piecewise splitting op, see _graph_sizes)."""
        return prq_moe_forward_entry(has_shared_experts)

    def maybe_roundup_sizes(
        self,
        hidden_size,
        intermediate_size_per_partition,
        act_dtype,
        moe_parallel_config,
    ):
        # Keep the logical sizes: the checkpoint pads the FC2 rows to whole
        # groups (create_weights).
        if hidden_size % 128:
            raise ValueError(
                f"PRQ {self.prefix}: hidden {hidden_size} must align to 128"
            )
        if (
            self.layout.nonlinearity == "relu2"
            and intermediate_size_per_partition % 128
        ):
            raise ValueError(
                f"PRQ {self.prefix}: ReLU2 per-rank intermediate "
                f"{intermediate_size_per_partition} must align to 128"
            )
        return hidden_size, intermediate_size_per_partition

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ):
        if layer.apply_router_weight_on_input:
            raise ValueError("PRQ routed experts require output-weighted routing")
        self.maybe_roundup_sizes(
            hidden_size, intermediate_size_per_partition, params_dtype, None
        )
        local_i, codec = intermediate_size_per_partition, self.codec
        w13_rows = local_i * self.layout.w13_parts
        seeds, e4m3 = torch.uint8, torch.float8_e4m3fn
        group, w2_group = self.recipe.group_size, self.recipe.w2_group_size
        if local_i % w2_group:
            raise ValueError(
                f"PRQ {self.prefix}: padded FC2 rows (I {local_i} not a multiple of "
                f"group_size {w2_group}) are not supported yet "
                "(needs FlashInfer pack_weight(in_features=...) logical-K support)"
            )
        if local_i % codec.seed_weights:
            raise ValueError(
                f"PRQ {self.prefix}: {codec.quant_algo} FC2 width {local_i} does not "
                f"hold whole seeds ({codec.seed_weights} weights each)"
            )
        h = hidden_size
        for name, shape, dtype in (
            ("w13_weight", (num_experts, w13_rows, codec.seed_bytes(h)), seeds),
            ("w13_weight_scale", (num_experts, w13_rows, h // group), e4m3),
            ("w2_weight", (num_experts, h, codec.seed_bytes(local_i)), seeds),
            ("w2_weight_scale", (num_experts, h, local_i // w2_group), e4m3),
        ):
            layer.register_parameter(
                name,
                torch.nn.Parameter(
                    torch.empty(shape, dtype=dtype), requires_grad=False
                ),
            )
            getattr(layer, name).weight_loader = self.weight_loader
            # (expert, projection) pairs the checkpoint supplied: the loader
            # reports the parameter name, not the expert, as loaded.
            getattr(layer, name).prq_loaded = set()
        fc1_shards = tuple(s for s in self.layout.shard_ids if s != "w2")
        for suffix in _OPTIONAL_SCALARS:
            for prefix, shards in (("w13", fc1_shards), ("w2", ("w2",))):
                _register_scalar_buffer(
                    layer,
                    f"{prefix}_{suffix}",
                    (num_experts,),
                    self.prefill_global_loader,
                    shards,
                )
        config = get_current_vllm_config()
        _check_parallel(config)
        if getattr(config, "lora_config", None) is not None:
            # moe_forward is opaque for the MoE-LoRA path; the PRQ entry is not.
            raise ValueError("PRQ routed experts do not support LoRA")
        self.graph_sizes = _graph_sizes(config)
        self.decode_capacity = max(
            _decode_capacity(config), max(self.graph_sizes, default=0)
        )
        self.decode_query = _decode_query(config)
        layer._prq_no_reload = _PrqNoReload()

    def weight_loader(
        self,
        param,
        loaded_weight,
        weight_name,
        shard_id,
        expert_id,
        return_success=False,
    ):
        """Copy one expert projection. FC1 projections (w1, and w3 for gated
        experts) keep this rank's I rows in their row block; w2 (down) keeps this
        rank's K range (whole seeds and scale groups; seeds are uint8 bytes, and
        a rank's byte range holds whole seeds)."""
        if shard_id not in self.layout.shard_ids:
            raise ValueError(
                f"PRQ {self.layout.nonlinearity} experts have no {shard_id} projection"
            )
        if not 0 <= expert_id < param.shape[0]:
            raise ValueError(f"invalid PRQ expert index: {expert_id}")
        rank, tp = self.moe.tp_rank, self.moe.moe_parallel_config.tp_size
        destination = param.data[expert_id]
        if shard_id != "w2":
            # FC1 row blocks in layout order (up, then gate, for gated experts).
            rows = destination.shape[0] // self.layout.w13_parts
            block = self.layout.shard_ids.index(shard_id)
            destination = destination[block * rows : (block + 1) * rows]
        rows, cols = destination.shape
        expected = (rows, cols * tp) if shard_id == "w2" else (rows * tp, cols)
        if (
            loaded_weight.dtype != destination.dtype
            or tuple(loaded_weight.shape) != expected
        ):
            raise ValueError(
                f"invalid PRQ tensor {weight_name}: expected {destination.dtype}"
                f"{expected}, got {loaded_weight.dtype}{tuple(loaded_weight.shape)}"
            )
        if shard_id == "w2":
            source = loaded_weight.narrow(1, rank * cols, cols)
        else:
            source = loaded_weight.narrow(0, rank * rows, rows)
        if (
            source.device.type == "cpu"
            and destination.is_cuda
            and current_platform.is_integrated_gpu(destination.device.index)
        ):
            # On GB10 a host-to-GPU copy that first touches memory-mapped
            # checkpoint pages is slow; a host copy first touches them at 2-5
            # GB/s. A large MoE checkpoint loads in 50-54 s this way and in 74 s
            # with copy_weight_ (its page touch); discrete GPUs copy directly.
            source = source.clone()
        destination.copy_(source)
        param.prq_loaded.add((expert_id, shard_id))
        return True if return_success else None

    def prefill_global_loader(
        self,
        param,
        loaded_weight,
        weight_name,
        shard_id,
        expert_id,
        return_success=False,
    ):
        """One expert projection's W2-s prefill global (float32 scalar). Gated
        experts run one FC1 global: gate and up must carry the same value."""
        if not 0 <= expert_id < param.shape[0]:
            raise ValueError(f"invalid PRQ expert index: {expert_id}")
        _store_scalar(param, loaded_weight, shard_id, expert_id, weight_name)
        return True if return_success else None

    def get_fused_moe_quant_config(self, layer):
        return None

    def _pop_optional_pair(self, layer, suffix: str):
        kind = "input_scale" if suffix == "input_scale" else "prefill_global"
        n13, n2 = f"w13_{suffix}", f"w2_{suffix}"
        v13 = _load_scalar(getattr(layer, n13), f"{self.prefix}.{n13}", kind=kind)
        v2 = _load_scalar(getattr(layer, n2), f"{self.prefix}.{n2}", kind=kind)
        delattr(layer, n13)
        delattr(layer, n2)
        if (v13 is None) != (v2 is None):
            raise ValueError(f"PRQ {self.prefix}: {suffix} for FC1 or FC2 only")
        if v13 is None or v2 is None:
            return None
        if suffix == "weight_scale_2" and bool((v13 == 1).all() and (v2 == 1).all()):
            return None
        return v13, v2

    def _check_coverage(self, layer) -> None:
        """Every expert projection must be loaded once any is: a missing one
        would stay uninitialized memory. (No load at all: a dummy load.)"""
        experts = range(layer.w13_weight.shape[0])
        fc1 = [s for s in self.layout.shard_ids if s != "w2"]
        names = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
        if not any(getattr(layer, name).prq_loaded for name in names):
            return
        for name in names:
            loaded = getattr(layer, name).prq_loaded
            shards = ["w2"] if name.startswith("w2") else fc1
            missing = {(e, s) for e in experts for s in shards} - loaded
            if missing:
                raise ValueError(
                    f"PRQ {self.prefix}.{name}: the checkpoint has no tensor for "
                    f"(expert, projection) {sorted(missing)[:4]}"
                    + (" ..." if len(missing) > 4 else "")
                )

    def process_weights_after_loading(self, layer):
        if getattr(self, "runtime", None) is not None:
            raise RuntimeError("Weight reloading is not supported for PRQ layers")
        self._check_coverage(layer)
        self.runtime = PrqMoERuntime(
            layer.w13_weight.data,
            layer.w13_weight_scale.data,
            layer.w2_weight.data,
            layer.w2_weight_scale.data,
            recipe=self.recipe,
            layout=self.layout,
            graph_sizes=self.graph_sizes,
            decode_capacity=self.decode_capacity,
            decode_query=self.decode_query,
            prefill_globals=self._pop_optional_pair(layer, "prefill_global"),
            input_scales=self._pop_optional_pair(layer, "input_scale"),
            weight_scales_2=self._pop_optional_pair(layer, "weight_scale_2"),
        )
        config = get_current_vllm_config()
        self.runtime.single_request = config.scheduler_config.max_num_seqs == 1
        self.runtime.prefill_rows = _prefill_rows(config, self.graph_sizes)
        self.runtime.check_long_prefill(
            self.moe.experts_per_token, self.runtime.prefill_rows
        )
        prepared = self.runtime.experts._impl.representation_for("nvfp4")
        # The prepared representation owns (or aliases) the storage; replace the
        # loader parameters with it.
        for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
            delattr(layer, name)
        for name in ("w13", "w2", "w13_scale", "w2_scale"):
            layer.register_buffer(f"prq2_{name}", getattr(prepared, name))
        # vLLM's b12x warm-up (after the profile run has sized the shared
        # workspace, before CUDA graph capture) prepares the executions.
        layer.b12x_warmup_provider = self

    def get_b12x_warmup_unit(
        self, layer, token_counts: tuple[int, ...], output_dtype: torch.dtype
    ) -> B12xWarmupUnit:
        """One decode execution per graph size and the short prefill plan, on
        the workspace that the profile run sized (a load-time warm-up would be
        closed and prepared again when the profile run grows it)."""
        runtime = self.runtime
        return B12xWarmupUnit(
            name="PRQ routed experts",
            key=(type(self), id(runtime)),
            compile=lambda: runtime.warmup(self.moe.experts_per_token),
        )

    def apply(
        self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
    ):
        return self.runtime(x, topk_weights, topk_ids)


ROUTED_PROJECTIONS = (
    "gate_proj",
    "up_proj",
    "down_proj",
    "gate_up_proj",
    "w1",
    "w2",
    "w3",
)


def _prq_routed_entries(config, prefix: str) -> list[dict[str, Any]]:
    """Quantized-layer entries belonging to a routed-experts module."""
    entries = [
        info
        for c in config._quantized_layer_prefix_candidates(prefix)
        for key, info in config.quantized_layers.items()
        if key == c or key.startswith(c + ".")
    ]
    if prefix.endswith(".experts"):
        parent = prefix.rsplit(".experts", 1)[0]
        entries += [
            config.quantized_layers[key]
            for c in config._quantized_layer_prefix_candidates(parent)
            for proj in ROUTED_PROJECTIONS
            if (key := f"{c}.{proj}") in config.quantized_layers
        ]
    return entries


def get_prq_quant_method(config, layer, prefix: str, quant_algo: str | None):
    """Resolve a PRQ quant method for a MIXED_PRECISION layer, or None."""
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.linear import LinearBase

    if isinstance(layer, RoutedExperts):
        entries = _prq_routed_entries(config, prefix)
        algos = {str(info.get("quant_algo")).upper() for info in entries}
        if not (algos & set(PRQ_QUANT_ALGOS)):
            return None
        if len(algos) > 1:
            raise ValueError(f"Mixed quant_algo within {prefix}: {sorted(algos)}")
        recipes = {prq_recipe(dict(info), prefix) for info in entries}
        if len(recipes) > 1:
            raise ValueError(
                f"Mixed PRQ recipes within {prefix}: {sorted(map(str, recipes))}"
            )
        return ModelOptPrqMoEMethod(
            layer.moe_config, next(iter(recipes)), prefix=prefix
        )
    if quant_algo not in PRQ_QUANT_ALGOS:
        return None
    fields = (
        "quant_algo",
        "group_size",
        "seed_decode_codebook",
        "scale_kind",
    )
    defaults = {"scale_kind": "direct"}
    if quant_algo == "PRQ1":
        defaults["seed_decode_codebook"] = "dual32"
    entry = {f: config._resolve_layer_field(prefix, f, defaults.get(f)) for f in fields}
    recipe = prq_recipe({f: v for f, v in entry.items() if v is not None}, prefix)
    if isinstance(layer, LinearBase):
        return ModelOptPrqLinearMethod(recipe, prefix=prefix)
    raise ValueError(f"{quant_algo} requires a linear or routed experts: {prefix}")


# The loader takes routed expert weights (FusedMoE weight_loader contract).
ModelOptPrqMoEMethod.weight_loader.supports_moe_loading = True  # ty: ignore[missing-attribute]
