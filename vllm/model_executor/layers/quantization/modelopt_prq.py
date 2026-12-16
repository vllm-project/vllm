# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelOpt PRQ1/PRQ2/PRQ3 random-seed weights through FlashInfer B12X.

Dense and routed kernels consume BF16 activations. ModelOpt checkpoints
can supply a per-tensor weight multiplier (`weight_scale_2`).
"""

import weakref
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from typing import Any

import torch

import vllm.envs as envs
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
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
    ):
        """The B12X `PackedSource` of routed experts in this format."""
        extra: dict[str, Any] = {}

        if self.b12x_codec != "p2":
            extra["prq_codec"] = self.b12x_codec
        if w2_group_size != group_size:
            extra["prq2_w2_group_size"] = w2_group_size
        if codebook is not None:
            extra["p1_codebook"] = codebook
        return moe.PackedSource(format="prq2", prq2_group_size=group_size, **extra)


_PRQ_GROUP_SIZES = (16, 32, 64, 128, 256)


PRQ2 = PrqCodec(
    "PRQ2",
    "p2",
    "prq2",
    torch.uint16,
    seed_weights=8,
)
PRQ1 = PrqCodec(
    "PRQ1",
    "p1",
    "prq1",
    torch.uint16,
    seed_weights=16,
    default_codebook="dual32",
)
PRQ3 = PrqCodec(
    "PRQ3",
    "p3",
    "prq3",
    torch.int32,
    seed_weights=32,
    seed_cols=3,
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


def prq_recipe(recipe: dict[str, Any], prefix: str) -> PrqRecipe:
    """Parse and check a PRQ layer recipe, or raise ValueError."""
    codec = prq_codec(str(recipe.get("quant_algo", "")))
    group = recipe.get("group_size")
    w2_group = recipe.get("moe_w2_group_size", group)
    if group not in _PRQ_GROUP_SIZES or w2_group != group:
        raise ValueError(
            f"unsupported {codec.quant_algo} recipe for {prefix}: {recipe}; expected "
            f"group_size in {_PRQ_GROUP_SIZES} and moe_w2_group_size equal to it"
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


def _pieces(rows: int, size: int):
    for start in range(0, rows, size):
        yield slice(start, start + size)


def _token_capacity(config) -> int:
    """The largest call in rows: a scheduled step or a graph size."""
    scheduler = config.scheduler_config
    return max(
        scheduler.max_num_batched_tokens,
        scheduler.max_num_scheduled_tokens or 0,
        *(config.compilation_config.cudagraph_capture_sizes or []),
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
            "PRQ cannot use the main workspace on the auxiliary stream. "
            "For shared experts outside MoERunner, set "
            "VLLM_DISABLE_SHARED_EXPERTS_STREAM=1"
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


def _shared_expert_workspace(size: int, device: torch.device) -> torch.Tensor | None:
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        is_workspace_manager_initialized,
    )

    if not is_workspace_manager_initialized():
        return None

    # Shared projections run serially on the auxiliary stream. Grow the same
    # tensor during loading, before graph capture freezes its address.
    scratch = current_workspace_manager().get_persistent_resource(
        "prq_shared_experts", lambda: torch.empty(0, dtype=torch.uint8, device=device)
    )
    if scratch.numel() < size:
        scratch.resize_(size)
    return scratch


def _storage(tensors) -> int | None:
    return tensors[0].untyped_storage().data_ptr() if tensors else None


def _aligned_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.contiguous()
    return tensor if tensor.data_ptr() % 16 == 0 else tensor.clone()


def _register_scalar_buffer(layer, name: str, shape, loader, shards) -> None:
    """Register an optional CPU float32 scalar buffer (NaN = absent)."""
    layer.register_buffer(
        name, torch.full(shape, float("nan"), dtype=torch.float32, device="cpu")
    )
    buf = getattr(layer, name)
    buf.weight_loader = loader
    buf.dummy_weight_value = float("nan")
    buf.prq_loaded = set()
    buf.prq_shards = tuple(shards)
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
    param.prq_loaded.add((shard, index))


def _load_scalar(param, name: str) -> torch.Tensor | None:
    """Return loaded optional scalar(s), or None if absent."""
    if not param.prq_loaded:
        if not bool(torch.isnan(param.data).all()):
            raise ValueError(
                f"PRQ {name}: {param.prq_name} written without the PRQ weight loader"
            )
        return None
    indices = range(param.numel()) if param.dim() else [()]
    if param.prq_loaded != {(sh, i) for sh in param.prq_shards for i in indices}:
        raise ValueError(
            f"PRQ {name}: {param.prq_name} must be given for every projection"
        )
    return param.data.reshape(-1).contiguous()


def _copy_dense_scalar(param, loaded_weight, loaded_shard_id=None, *args, **kwargs):
    """Dense weight loader for replicated optional scalars."""
    if loaded_shard_id is None:
        shards = param.prq_shards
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
    _linear_layer(prefix).quant_method.runtime(x, bias, out=out)


@_prq_linear_out_op.register_fake
def _prq_linear_out_fake(x, bias, out, prefix) -> None:
    return None


class PrqLinearRuntime:
    """A prepared B12X PRQ weight and its BF16 execution plan."""

    def __init__(
        self,
        seeds: torch.Tensor,
        scales: torch.Tensor,
        *,
        codec: PrqCodec = PRQ2,
        capacity: int,
        graph_sizes: tuple[int, ...],
        shared_expert: bool = False,
        codebook: str | None = None,
        weight_scale_2: torch.Tensor | None = None,
    ):
        api = get_b12x_blockscaled()
        assert api is not None
        self.api = api

        self.outputs, seed_k = seeds.shape
        self.k, self.device = codec.in_features(seed_k), seeds.device
        self.packed = api.pack_weight(
            _aligned_contiguous(seeds),
            _aligned_contiguous(scales),
            recipe=codec.dense_recipe,
            **({} if codebook is None else {"p1_codebook": codebook}),
            **(
                {}
                if weight_scale_2 is None
                else {"weight_scale_2": weight_scale_2.to(seeds.device)}
            ),
        )
        self.plan = api.plan_regimes(
            api.BlockscaledQuery(
                recipe=self.packed.codec,
                num_tokens=capacity + 1,
                in_features=self.k,
                padded_in_features=self.k,
                out_features=self.packed.out_features,
                activation_mode="a16",
                activation_scale_available=False,
                global_scale_kind="none" if weight_scale_2 is None else "multiplier",
                output_mode="provided",
                workspace_form="provided",
            ),
            exact_m=tuple(sorted(set(graph_sizes) | {1})),
        )
        self.capacity = capacity
        dev_ctx = (
            torch.accelerator.device_index(self.device.index)
            if self.device.type == "cuda"
            else nullcontext()
        )
        with dev_ctx:
            variants = getattr(self.plan, "variants", None)
            plans = variants.values() if variants else (self.plan,)
            self.workspace_bytes = max(api.workspace_size(plan) for plan in plans)

        self.shared_workspace = (
            _shared_expert_workspace(self.workspace_bytes, self.device)
            if shared_expert
            else None
        )

    def _run(self, x: torch.Tensor, bias, out) -> None:
        options: dict[str, Any] = {}
        if size := self.workspace_bytes:
            workspace = self.shared_workspace
            if workspace is None:
                workspace = _workspace_views((((size,), torch.uint8),), self.device)[0]
            options["workspace"] = workspace

        self.api.mm(x, self.packed, out, plan=self.plan, bias=bias, **options)

    def __call__(
        self,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.dtype != torch.bfloat16 or x.shape[-1] != self.k:
            raise ValueError("PRQ dense execution requires BF16 [..., K] input")
        rows = x.numel() // self.k
        shape = (*x.shape[:-1], self.outputs)
        if out is None:
            out = x.new_empty(shape)
        if not rows:
            return out
        source = x.reshape(-1, self.k)
        target = out.view(rows, self.outputs)
        for piece in _pieces(rows, self.capacity):
            self._run(_aligned_contiguous(source[piece]), bias, target[piece])
        return out


class _PrqNoReload(torch.nn.Module, WeightReloadValidator):
    """Child module so `reload_weights` rejects PRQ before mutating any layer."""

    def validate_weight_reload(self) -> None:
        raise RuntimeError("Weight reloading is not supported for PRQ layers")


@register_weight_loader_v2_supported_method
class ModelOptPrqLinearMethod(LinearMethodBase):
    """Load PRQ seeds and scales and run the prepared B12X dense API."""

    def __init__(self, recipe: PrqRecipe, prefix: str):
        self.recipe = recipe
        self.codec, self.group_size = recipe.codec, recipe.group_size
        self.prefix = prefix
        api = get_b12x_blockscaled()
        if api is None or not api.is_supported():
            raise ValueError("PRQ dense weights require B12X on SM12x")
        _require_prq_b12x(self.codec)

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
        _register_scalar_buffer(layer, "weight_scale_2", (), _copy_dense_scalar, shards)
        layer.weight_scale_2.prq_layer = self.prefix
        config = get_current_vllm_config()
        _check_parallel(config)
        self.graph_sizes = tuple(
            config.compilation_config.cudagraph_capture_sizes or ()
        )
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
        compilation = config.compilation_config
        shared_expert = any(
            layer in shared.modules()
            for name in compilation.static_all_moe_layers
            if (shared := compilation.static_forward_context[name].shared_experts)
            is not None
        )
        self.runtime = PrqLinearRuntime(
            layer.weight.data,
            layer.weight_scale.data,
            codec=self.codec,
            capacity=_token_capacity(config),
            shared_expert=shared_expert,
            graph_sizes=self.graph_sizes,
            codebook=self.recipe.codebook,
            weight_scale_2=_load_scalar(
                layer.weight_scale_2,
                f"{self.prefix}.weight_scale_2",
            ),
        )
        del layer.weight_scale_2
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
            self.runtime(
                torch.zeros(
                    rows,
                    self.runtime.k,
                    dtype=torch.bfloat16,
                    device=layer.prq2_seed_pairs.device,
                ),
            )

    def apply(self, layer, x, bias=None):
        runtime = self.runtime
        if not torch.compiler.is_compiling():
            return runtime(x, bias)
        # Keep B12X plan selection outside the traced code.
        out = x.new_empty((*x.shape[:-1], runtime.outputs))
        torch.ops.vllm.prq_linear_out(
            x.reshape(-1, x.shape[-1]), bias, out.view(-1, runtime.outputs), self.prefix
        )
        return out


# --------------------------------------------------------------------------
# Routed experts.
# --------------------------------------------------------------------------


class PrqMoERuntime:
    """A16 routed experts with exact graph sizes and bucketed eager calls."""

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
        capacity: int,
        weight_scales_2: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        recipe = recipe or PrqRecipe(PRQ2, 128, 128)
        moe = get_b12x_fused_moe()
        assert moe is not None
        self.moe = moe

        self.device = w13_seeds.device
        self.hidden = recipe.codec.in_features(w13_seeds.shape[2])

        self.graph_sizes = frozenset(graph_sizes)
        self.capacity = capacity
        self._executions: dict[tuple[int, int], tuple] = {}
        static = {}

        if weight_scales_2 is not None:
            # Per-expert weight scales (ModelOpt weight_scale_2), float32 [E].
            static = {
                "w13_weight_scale_2": weight_scales_2[0].to(self.device),
                "w2_weight_scale_2": weight_scales_2[1].to(self.device),
            }
        weights = moe.PRQ2Weights(
            w13_seeds=_aligned_contiguous(w13_seeds),
            w13_scales=_aligned_contiguous(w13_scales),
            w2_seeds=_aligned_contiguous(w2_seeds),
            w2_scales=_aligned_contiguous(w2_scales),
            **static,
        )

        # FlashInfer uses the row layout for G256. The inclusive A16 limit
        # covers every call, including each chunk of an oversized input.
        plan = moe.plan_weights(
            source=recipe.codec.moe_source(
                moe,
                recipe.group_size,
                recipe.w2_group_size,
                recipe.codebook,
            ),
            activation=moe.ActivationSpec(
                mode="a4",
                nonlinearity=layout.nonlinearity,
                io_dtype=torch.bfloat16,
                a16_max_tokens=capacity,
            ),
            geometry=moe.MoEGeometry(
                num_experts=w13_seeds.shape[0],
                hidden_size=self.hidden,
                intermediate_size=w13_seeds.shape[1] // layout.w13_parts,
            ),
        )
        self.experts = moe.prepare_weights(plan=plan, weights=weights)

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

    def _prepare(self, x, topk_ids, topk_weights):
        from b12x.preparation import PreparationSession, PreparedCall

        moe = self.moe
        rows = x.shape[0]
        tokens = min(
            (size for size in self.graph_sizes if size >= rows),
            default=min(1 << (rows - 1).bit_length(), self.capacity),
        )
        key = (tokens, topk_ids.shape[1])
        executions = self._executions
        cached = executions.get(key)
        if cached is not None and not self._scratch_current(cached[2]):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("PRQ graph capture found a moved vLLM workspace")
            executions.pop(key)[0].close()
            cached = None
        if cached is not None:
            return cached
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"PRQ graph capture of {key} requires an eager call")

        plan = moe.plan_execution(
            experts=self.experts,
            capacity=moe.ExecutionCapacity(max_tokens=key[0], top_k=key[1]),
            invocation={"fast_math": False},
            routing=moe.RoutingSpec(deterministic_output=False),
        )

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
            return self._prepare(x, topk_ids, topk_weights)
        return entry

    def _drop_stale(self) -> None:
        """Release stale workspace views and prepare graph sizes again."""
        rewarm = []
        for key, entry in list(self._executions.items()):
            if not self._scratch_current(entry[2]):
                self._executions.pop(key)[0].close()
                if key[0] in self.graph_sizes:
                    rewarm.append(key)
        for tokens, top_k in rewarm:
            self._run(*self._inputs(tokens, top_k))

    def _inputs(self, tokens: int, top_k: int):
        experts = self.experts.plan.geometry.num_experts
        ids = torch.arange(tokens * top_k, dtype=torch.int32, device=self.device)
        x = torch.zeros(tokens, self.hidden, dtype=torch.bfloat16, device=self.device)
        weights = torch.full(
            (tokens, top_k), 1 / top_k, dtype=torch.float32, device=self.device
        )
        return x, weights, (ids % experts).reshape(tokens, top_k)

    def warmup(self, top_k: int) -> None:
        """Prepare graph sizes after profiling sizes the workspace."""
        for tokens in sorted(self.graph_sizes):
            self._run(*self._inputs(tokens, top_k))

    def close(self) -> None:
        entries = self._executions
        self._executions = {}
        with ExitStack() as stack:
            for session, _, _ in entries.values():
                stack.callback(session.close)

    def _run(self, x, topk_weights, topk_ids) -> torch.Tensor:
        capturing = torch.cuda.is_current_stream_capturing()
        session, execution, scratch = self._prepare(x, topk_ids, topk_weights)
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
        if rows <= self.capacity:
            return self._run(x, topk_weights, topk_ids)

        return torch.cat(
            [
                self._run(x[r], topk_weights[r], topk_ids[r])
                for r in _pieces(rows, self.capacity)
            ]
        )


class ModelOptPrqMoEMethod(FusedMoEMethodBase):
    """Load PRQ expert seeds and scales and run the B12X PRQ fused MoE."""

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

    @property
    def topk_indices_dtype(self) -> torch.dtype | None:
        return torch.int32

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
        if hidden_size % group:
            raise ValueError(
                f"PRQ hidden size {hidden_size} must align to group_size {group}"
            )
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
        for prefix, shards in (("w13", fc1_shards), ("w2", ("w2",))):
            _register_scalar_buffer(
                layer,
                f"{prefix}_weight_scale_2",
                (num_experts,),
                self.weight_scale_2_loader,
                shards,
            )
        config = get_current_vllm_config()
        _check_parallel(config)
        if getattr(config, "lora_config", None) is not None:
            raise ValueError("PRQ routed experts do not support LoRA")
        self.graph_sizes = tuple(
            config.compilation_config.cudagraph_capture_sizes or ()
        )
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

    def weight_scale_2_loader(
        self,
        param,
        loaded_weight,
        weight_name,
        shard_id,
        expert_id,
        return_success=False,
    ):
        """Load one per-expert weight multiplier."""
        if not 0 <= expert_id < param.shape[0]:
            raise ValueError(f"invalid PRQ expert index: {expert_id}")
        _store_scalar(param, loaded_weight, shard_id, expert_id, weight_name)
        return True if return_success else None

    def get_fused_moe_quant_config(self, layer):
        return None

    def _pop_weight_scales(self, layer):
        v13 = _load_scalar(
            layer.w13_weight_scale_2, f"{self.prefix}.w13_weight_scale_2"
        )
        v2 = _load_scalar(layer.w2_weight_scale_2, f"{self.prefix}.w2_weight_scale_2")
        del layer.w13_weight_scale_2, layer.w2_weight_scale_2
        if v13 is None and v2 is None:
            return None
        if v13 is None or v2 is None:
            raise ValueError(f"PRQ {self.prefix}: weight_scale_2 for FC1 or FC2 only")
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
            capacity=_token_capacity(get_current_vllm_config()),
            weight_scales_2=self._pop_weight_scales(layer),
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
        """Prepare graph executions after the profile run sizes the workspace."""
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
