# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelOpt PRQ weights (seeds and signed E4M3 scales) through B12X.

PRQ formats store random-seed codes that B12X expands on the fly into E2M1
values, plus one signed E4M3 scale per group of `group_size` weights. PRQ2
stores 8 weights per uint16 seed. Each checkpoint layer declares its own recipe,
for example `{"quant_algo": "PRQ2", "group_size": 128}`, in the ModelOpt
`MIXED_PRECISION` config, next to layers in other formats. `PrqCodec`
describes one format; `PRQ_CODECS` lists them (PRQ1, PRQ2, PRQ3).

Decode tokens run with BF16 activations (A16). Prefill tokens run with NVFP4
activations (A4: B12X quantizes them) on the same stored planes. Routed ReLU2
prefill chunks above 128 tokens use the B12X staged kernels where B12X admits
the shape.

The phase comes from host data only, so it is safe under CUDA graphs:

* FULL CUDA graphs hold uniform decode batches only (FULL_AND_PIECEWISE,
  FULL_DECODE_ONLY); their capture runs with decode attention metadata, so all
  rows run A16, at capture and at replay;
* other steps take the decode/prefill split from the step's attention metadata:
  a step with any decode token runs all rows A16, a pure prefill step runs A4
  (see `_decode_rows`).

A piecewise graph would freeze one choice for every mix of decode and prefill
rows, so the PRQ ops are splitting ops: piecewise graphs never capture them.
Breakable CUDA graphs (VLLM_USE_BREAKABLE_CUDAGRAPH=1) are rejected.

Checkpoint tensors use the ModelOpt names: `weight` holds the seeds as raw
little-endian bytes (uint8 `[N, seed_bytes(K)]`: PRQ1 `[N, K/8]`, PRQ2
`[N, K/4]`, PRQ3 `[N, 3K/8]`), which B12X takes as they are, and `weight_scale` the
scales (float8_e4m3fn `[N, K/G]`); routed experts hold one such pair per
expert projection. Checkpoints that store the seeds as uint16 or int32 are
rejected; `prq_repack` (see `PRQ_REPACK_HINT`) rewrites their headers.

When K is not a multiple of G, ModelOpt pads each row to Kp = ceil(K / G) * G
(the tensors above with Kp in place of K; the pad seeds do not decode to zero).
vLLM loads the rows as stored and passes the logical K from the model config
to B12X, which treats activations at index >= K as zero. Routed experts pad
only FC2 rows (K = I); a tensor-parallel split of K must be unpadded.

An optional `prefill_global` (float32 scalar per projection, G = A_w / 2688 of
an AutoQuant prefill range) selects W2-s prefill scales: A4 rows use the NVFP4
block scale of each group's |g| under G (B12X `w2s_scale_table`), decode rows
are unchanged. A layer loads it for every projection or for none.

An optional `weight_scale_2` (float32 scalar per weight tensor, ModelOpt name)
multiplies the group scales: weight = seed value x weight_scale x
weight_scale_2. Absent means 1, and all-1 values load as absent, so direct-scale
checkpoints keep their numerics. It is not folded into the E4M3 group scales:
B12X applies it; on SM100 (CuTe DSL) it becomes the FlashInfer per-expert
alphas (A16 alpha = weight_scale_2, A4 alpha = weight_scale_2 x the activation
global). The projections of one fused GEMM (QKV, gate/up) must carry the same
value; routed experts carry one per expert projection.

An optional `input_scale` (float32 scalar, ModelOpt name and meaning: A_x / 2688
of a saved activation range) makes the A4 activation global static: B12X
quantizes prefill rows with the multiplier 1 / input_scale instead of 1. One
value per GEMM: routed experts give it per expert projection, and every expert
of a layer must carry the same value (B12X quantizes the shared input once).
Decode rows are unchanged. Without it, A4 keeps the unit global.
"""

import inspect
import weakref
from collections import OrderedDict
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch

import vllm.envs as envs
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import prq_cutedsl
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
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import (
    LinearMethodBase,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.quantization.utils.phase_split import (
    decode_bound as _decode_bound,
)
from vllm.model_executor.layers.quantization.utils.phase_split import (
    decode_capacity as _decode_capacity,
)
from vllm.model_executor.layers.quantization.utils.phase_split import (
    decode_query as _decode_query,
)
from vllm.model_executor.layers.quantization.utils.phase_split import (
    decode_rows as _decode_rows,
)
from vllm.model_executor.layers.quantization.utils.phase_split import (
    device_split as _device_split,
)
from vllm.model_executor.layers.quantization.utils.phase_split import (
    enable_device_split as _enable_device_split,
)
from vllm.model_executor.layers.quantization.utils.phase_split import (
    select_decode_rows as _select_decode_rows,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic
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
_PRQ_SPLITTING_OPS = (
    "vllm::prq_linear_out",
    "vllm::prq_linear_nvfp4_out",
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

    def check(self, recipe: dict[str, Any], prefix: str) -> None:
        """Format-specific recipe checks (for example a codebook field)."""


@dataclass(frozen=True)
class _Prq1Codec(PrqCodec):
    """PRQ1 seeds decode through the dual32 seed codebook (`seed_decode_codebook`
    may name it); the layer passes it to B12X explicitly."""

    def check(self, recipe: dict[str, Any], prefix: str) -> None:
        book = str(recipe.get("seed_decode_codebook", "dual32")).lower()
        if book != "dual32":
            raise ValueError(f"PRQ1 seed_decode_codebook must be dual32: {prefix}")


# Scale groups 128, 32 and 16 add 0.0625, 0.25 and 0.5 bits per weight.
# PRQ2: one uint16 seed per 8 weights (2.0625 bits per weight at group 128).
PRQ2 = PrqCodec(
    "PRQ2",
    "p2",
    "prq2",
    torch.uint16,
    seed_weights=8,
    group_sizes=(128, 32, 16),
    dense_group_sizes=(128, 32, 16),
)
# PRQ1: one uint16 seed per 16 weights (1.0625 bits at group 128).
PRQ1 = _Prq1Codec(
    "PRQ1",
    "p1",
    "prq1",
    torch.uint16,
    seed_weights=16,
    group_sizes=(128, 32, 16),
    dense_group_sizes=(128, 32, 16),
    staged_prefill_required=True,
)
# PRQ3: eight 12-bit seeds per 32 weights, packed in three int32 (3.0625 bits).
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
# Checkpoints exported before the NRV -> PRQ rename name the formats
# NRV1/NRV2/NRV3. They load as PRQ.
PRQ_QUANT_ALGO_ALIASES = {"NRV1": "PRQ1", "NRV2": "PRQ2", "NRV3": "PRQ3"}
# Checkpoints that store PRQ seeds as uint16/int32 (not uint8 bytes) need a
# header rewrite; the data bytes stay the same.
PRQ_REPACK_HINT = (
    "PRQ seeds must be uint8 (their little-endian bytes); re-pack the "
    "checkpoint into a new folder with `python -m "
    "vllm.model_executor.layers.quantization.utils.prq_repack SRC DST`"
)


def _check_sm100_flashinfer(prefix: str) -> None:
    """SM100 with a FlashInfer CuTe DSL MoE that predates the PRQ seed bytes:
    name the missing API instead of falling back to B12X."""
    if prq_cutedsl.cutedsl_moe_supported():
        raise ValueError(
            f"PRQ {prefix} on SM100 needs a FlashInfer CuTe DSL MoE with PRQ "
            "uint8 seed bytes (flashinfer.fused_moe.cute_dsl.moe_utils."
            "prq_seed_words); the installed FlashInfer does not have them"
        )


def prq_quant_algo(quant_algo: Any) -> Any:
    """The upper-case PRQ name of a PRQ or old NRV quant_algo (any case); other
    values as given."""
    if isinstance(quant_algo, str):
        name = PRQ_QUANT_ALGO_ALIASES.get(quant_algo.upper(), quant_algo.upper())
        if name in PRQ_CODECS:
            return name
    return quant_algo


def _prq_dense_recipes() -> tuple[str, ...]:
    """The dense PRQ recipes the installed B12X packs. Builds from before the
    recipe registry (PRQ_RECIPES) pack PRQ2 only."""
    try:
        from b12x.gemm.blockscaled._tuning import PRQ_RECIPES
    except ImportError:
        return ("prq2",)
    return tuple(PRQ_RECIPES)


def _require_prq_b12x(codec: "PrqCodec") -> None:
    """Fail at config time when the installed B12X cannot run this PRQ format.
    PRQ needs a FlashInfer newer than 0.7.8 with the B12X PRQ API of
    flashinfer-ai/flashinfer#10683 (uint8 seed bytes, `weight_scale_2`):
    routed `PRQ2Weights(w13_weight_scale_2=)`, `pack_weight(weight_scale_2=,
    p1_codebook=)` and the codec's dense recipe.
    The pinned release (requirements/cuda.txt) predates it."""
    moe, dense = get_b12x_fused_moe(), get_b12x_blockscaled()
    missing = None
    if moe is None or not hasattr(moe, "PRQ2Weights"):
        missing = "b12x.moe.fused_moe.PRQ2Weights"
    elif "w13_weight_scale_2" not in inspect.signature(moe.PRQ2Weights).parameters:
        missing = "PRQ2Weights(w13_weight_scale_2=...)"
    elif dense is None or not {"weight_scale_2", "p1_codebook"} <= set(
        inspect.signature(dense.pack_weight).parameters
    ):
        missing = "b12x pack_weight(weight_scale_2=..., p1_codebook=...)"
    elif codec.dense_recipe not in _prq_dense_recipes():
        missing = f"the {codec.dense_recipe!r} dense recipe"
    if missing is not None:
        raise ValueError(
            f"{codec.quant_algo} weights need a FlashInfer newer than 0.7.8 with "
            "the B12X PRQ API of flashinfer-ai/flashinfer#10683 (uint8 seed bytes, "
            f"weight_scale_2); the installed one has no {missing}"
        )


def _require_prq_padding(prefix: str) -> None:
    """Fail at load time when the installed B12X cannot run padded PRQ rows
    (see `_stored_width`): dense layers pass the logical K as
    `pack_weight(in_features=)`, routed experts the logical I in
    `MoEGeometry`. Both need a FlashInfer change beyond
    flashinfer-ai/flashinfer#10683; the dense argument marks it."""
    pack = getattr(get_b12x_blockscaled(), "pack_weight", None)
    if pack is None or "in_features" not in inspect.signature(pack).parameters:
        raise ValueError(
            f"PRQ {prefix}: padded rows (K not a multiple of the scale group) "
            "need a FlashInfer whose B12X PRQ API takes the logical K "
            "(pack_weight(in_features=...)), a change beyond "
            "flashinfer-ai/flashinfer#10683; the installed one does not"
        )


def _stored_width(
    prefix: str, codec: "PrqCodec", logical: int, full: int, group: int
) -> int:
    """The stored input width Kp of `logical` (= K of this rank) input features.

    ModelOpt pads every row to Kp = ceil(K / G) * G with seeds that do not
    decode to zero; B12X treats activations at index >= K as zero. A
    tensor-parallel split of the inputs (`logical` < `full`) must give every
    rank whole scale groups. vLLM splits K equally, so only an unpadded K can
    be split: the pad would fall inside a group of a rank that is not last."""
    if logical != full and logical % group:
        raise ValueError(
            f"PRQ {prefix}: a tensor-parallel split of K {full} into {logical} "
            f"per rank must give whole scale groups of {group}"
        )
    kp = -(-logical // group) * group
    if kp % codec.seed_weights:
        raise ValueError(
            f"PRQ {prefix}: a {codec.quant_algo} row padded to {kp} does not "
            f"hold whole seeds ({codec.seed_weights} weights each)"
        )
    return kp


def prq_codec(quant_algo: str) -> PrqCodec:
    """The codec of a PRQ quant_algo, or ValueError."""
    try:
        return PRQ_CODECS[prq_quant_algo(quant_algo).upper()]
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
    codec.check(recipe, prefix)
    # B12X decodes seed x g: a reciprocal-scale export (seed x G / g with a
    # weight_scale_2 G, as ModelOpt AutoQuant writes) would decode wrongly.
    if str(recipe.get("scale_kind", "direct")).lower() != "direct":
        raise ValueError(
            f"{prefix}: PRQ scale_kind {recipe['scale_kind']!r} is not supported "
            "(only direct group scales)"
        )
    book = None
    if isinstance(codec, _Prq1Codec):
        book = str(recipe.get("seed_decode_codebook", "dual32")).lower()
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


def _pieces(start: int, stop: int, size: int):
    """Row slices of at most `size` rows that cover [start, stop)."""
    return [slice(i, min(i + size, stop)) for i in range(start, stop, size)]


def _graph_sizes(config, splitting_ops: bool = True) -> tuple[int, ...]:
    """Row counts that FULL CUDA graphs capture; () when vLLM runs eagerly.

    The runtimes plan and warm these sizes at load time, and refuse to capture
    a size that did not run eagerly first. With speculative decoding each size
    is also rounded up to whole requests (Model Runner V2). Piecewise graphs
    split around the PRQ ops (see the module docstring); `splitting_ops`
    False leaves them out (SM100 CuTe DSL calls run inside the graphs)."""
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
    if splitting_ops and compilation.splitting_ops is not None:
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
        # A request's rows run A16 or A4 by the step's decode/prefill split,
        # so its activation format depends on the other requests of the step.
        raise ValueError("PRQ does not support VLLM_BATCH_INVARIANT=1")
    from vllm.model_executor.model_loader.reload.lifecycle import weight_update_reason

    # Weight reloading is refused (check_weight_reload): refuse the features
    # that need it (sleep level 2, weight transfer) before the engine starts.
    if (reason := weight_update_reason(config)) is not None:
        raise ValueError(f"PRQ does not support {reason}")
    # PRQ replaces the loaded parameters with packed GPU buffers, which the
    # weight offloaders do not track.
    offload = getattr(config, "offload_config", None)
    if offload is not None and (
        offload.prefetch.offload_group_size > 0 or offload.uva.cpu_offload_gb > 0
    ):
        raise ValueError("PRQ does not support weight offloading")
    parallel = config.parallel_config
    # SM100: the CuTe DSL MoE layers run DP + EP themselves (prq_cutedsl).
    dp_ep = prq_cutedsl.cutedsl_moe_supported(prq=True)
    # Context parallelism also changes the decode/prefill split (Mamba's
    # decode threshold falls back to 1).
    for field in (
        "pipeline_parallel_size",
        "data_parallel_size",
        "decode_context_parallel_size",
        "prefill_context_parallel_size",
    ):
        if field == "data_parallel_size" and dp_ep:
            continue
        if getattr(parallel, field, 1) != 1:
            raise ValueError(f"PRQ requires {field}=1")
    for field in ("enable_expert_parallel", "enable_eplb", "enable_dbo"):
        if field == "enable_expert_parallel" and dp_ep:
            continue
        if getattr(parallel, field, False):
            raise ValueError(f"PRQ requires {field}=False")
    if (
        dp_ep
        and getattr(parallel, "data_parallel_size", 1) > 1
        and parallel.all2all_backend != "allgather_reducescatter"
    ):
        # The decode marks travel in the top-k IDs of this all-gather.
        raise ValueError(
            "PRQ with DP + EP requires all2all_backend=allgather_reducescatter, "
            f"got {parallel.all2all_backend}"
        )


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


# All routed runtimes, so that a growth of the shared workspace releases every
# execution that still views the old buffer.
_MOE_RUNTIMES: "weakref.WeakSet[PrqMoERuntime]" = weakref.WeakSet()
# PRQ linear layers by prefix, for compiled calls without a forward context (a
# compiled multimodal encoder runs before the decoder step sets one).
# The live layers of each prefix (several models in one process can share one).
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


# The shared workspace buffer that the routed executions of each workspace lane
# last viewed (a speculator can run on its own lane).
_WORKSPACE_STORAGE: dict[int, int | None] = {}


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
    # The manager keys workspaces by ubatch, not by CUDA stream: a PRQ call on
    # the shared-experts stream could overwrite scratch of the main stream.
    # MoERunner keeps the shared experts of PRQ MoE layers on the main stream.
    if _on_shared_experts_stream():
        raise RuntimeError(
            "PRQ layers must not run on vLLM's auxiliary CUDA stream (for "
            "example shared experts run outside MoERunner: set "
            "VLLM_DISABLE_SHARED_EXPERTS_STREAM=1)"
        )
    return tuple(current_workspace_manager().get_simultaneous(*specs))


def _lane() -> int:
    """The current workspace lane (0 outside a worker)."""
    from vllm.v1.worker.workspace import current_workspace_lane

    return current_workspace_lane()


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


def _prefill_global_buffer(layer, name: str, shape, loader, shards) -> None:
    """W2-s prefill globals: optional checkpoint tensors, so a persistent buffer
    (not a parameter: W1 checkpoints do not carry it). `w2s_loaded` records
    which (shard, index) entries the checkpoint supplied; `shards` are the
    shard IDs that must all be covered when any entry is loaded: the routed
    projections, or a fused dense layer's checkpoint shard IDs (`shard_ids`,
    padding excluded; `(None,)` for one projection). The buffer lives on the
    CPU: the per-value checks of the loader read it without GPU syncs; the
    runtimes move the loaded values to the device once."""
    layer.register_buffer(
        name, torch.full(shape, float("nan"), dtype=torch.float32, device="cpu")
    )
    buffer = getattr(layer, name)
    buffer.weight_loader = loader
    buffer.dummy_weight_value = float("nan")  # --load-format dummy keeps W1
    buffer.w2s_loaded = set()
    buffer.w2s_shards = tuple(shards)
    buffer.prq_name = name
    buffer.keep_weight_loader = True  # one replicated value per projection


def _store_prefill_global(param, loaded_weight, shard, index, name) -> None:
    """Check one checkpoint global (one finite, positive float32) and store it;
    every projection of one GEMM must carry the same value."""
    if loaded_weight.numel() != 1 or loaded_weight.dtype != torch.float32:
        raise ValueError(
            f"invalid PRQ prefill global {name}: expected one float32, got "
            f"{loaded_weight.dtype}{tuple(loaded_weight.shape)}"
        )
    value = loaded_weight.reshape(()).to(param.device)
    if not bool(torch.isfinite(value)) or not bool(value > 0):
        raise ValueError(f"PRQ prefill global {name} must be finite and positive")
    current = param.data[index]
    if not bool(torch.isnan(current)) and not bool(current == value):
        if name.endswith("weight_scale_2"):
            raise ValueError(
                f"PRQ {name}: the projections of one GEMM (fused q/k/v or "
                "gate/up, or one expert's gate and up) have different "
                "weight_scale_2 values; PRQ does not support this yet (B12X takes "
                "one value per GEMM, and the loader does not fold it into the "
                "group scales)"
            )
        raise ValueError(
            f"PRQ {name}: projections of one GEMM have different "
            + (
                "static input scales"
                if name.endswith("input_scale")
                else "W2-s prefill globals"
            )
        )
    current.copy_(value)
    param.w2s_loaded.add((shard, index))


def _loaded_prefill_global(param, name: str) -> torch.Tensor | None:
    """The loaded W2-s globals, None if the checkpoint has none; a global
    missing for any shard or index raises."""
    if not param.w2s_loaded:
        if not bool(torch.isnan(param.data).all()):
            # A loader that copies tensors directly (pre-sharded state dicts)
            # skips weight_loader, so coverage is unknown: refuse, never W1.
            raise ValueError(
                f"PRQ {name}: W2-s prefill globals were written without the PRQ "
                "weight loader; this load path is not supported"
            )
        return None
    indices = range(param.numel()) if param.dim() else [()]  # dense: one scalar
    if param.w2s_loaded != {(sh, i) for sh in param.w2s_shards for i in indices}:
        raise ValueError(
            f"PRQ {name}: {param.prq_name} must be given for every projection "
            "of the layer"
        )
    if param.prq_name.endswith("prefill_global"):
        logger.info_once(
            "PRQ W2-s prefill scales: prefill_global loaded (A4 rows only)"
        )
    return param.data.reshape(-1).contiguous()


def _loaded_input_scale(param, name: str) -> torch.Tensor | None:
    """The static A4 input scale of one GEMM (ModelOpt `input_scale` =
    A_x / 2688) as a float32 [1], or None if the checkpoint has none. Routed
    experts must all carry the same value: B12X quantizes the input once."""
    values = _loaded_prefill_global(param, name)
    if values is None:
        return None
    if not bool((values == values[0]).all()):
        raise ValueError(
            f"PRQ {name}: static input scales differ within the layer; one value "
            "per layer projection is required"
        )
    if not bool(torch.isfinite(1.0 / values[0])):
        raise ValueError(f"PRQ {name}: 1 / input_scale is not a finite float32")
    logger.info_once("PRQ static A4 input scales: input_scale loaded (A4 rows only)")
    return values[:1].clone()


def _loaded_weight_scale_2(param, name: str) -> torch.Tensor | None:
    """The per-tensor weight scale (ModelOpt `weight_scale_2`) of a dense GEMM
    as a float32 [1], or None when the checkpoint has none or it is 1."""
    values = _loaded_prefill_global(param, name)
    return None if values is None or bool((values == 1).all()) else values


def _copy_prefill_global(param, loaded_weight, loaded_shard_id=None, *args, **kwargs):
    """Dense W2-s prefill global or static input scale (replicated over TP
    ranks). Fused layers (QKV, gate/up) pass a shard ID per projection; all
    must carry the same value."""
    # None: a tensor of the whole (already fused) GEMM; a tuple: several shards.
    if loaded_shard_id is None:
        shards = param.w2s_shards
    elif isinstance(loaded_shard_id, tuple):
        shards = loaded_shard_id
    else:
        shards = (loaded_shard_id,)
    name = ".".join(filter(None, (getattr(param, "prq_layer", ""), param.prq_name)))
    for shard in shards:
        _store_prefill_global(param, loaded_weight, shard, (), name)


def _check_scales(scales: torch.Tensor, name: str) -> None:
    if scales.dtype != torch.float8_e4m3fn:
        raise ValueError(f"PRQ {name} must be float8_e4m3fn")
    if not torch.isfinite(scales.float()).all().item():
        raise ValueError(f"PRQ {name} must be finite")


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


@torch.library.custom_op("vllm::prq_linear_nvfp4_out", mutates_args=("out",))
def _prq_linear_nvfp4_out_op(
    data: torch.Tensor,
    scale: torch.Tensor,
    unquantized: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    prefix: str,
) -> None:
    """prq_linear_out on a dual producer output (NVFP4 data, its swizzled scales
    and the unquantized rows): the runtime picks A16 or A4 per row each step."""
    layer = _linear_layer(prefix)
    qa = QuantizedActivation(
        data, scale, unquantized.dtype, unquantized.shape, kNvfp4Dynamic, unquantized
    )
    layer.quant_method.runtime.call_nvfp4_input(qa, bias, out=out)


@_prq_linear_nvfp4_out_op.register_fake
def _prq_linear_nvfp4_out_fake(data, scale, unquantized, bias, out, prefix) -> None:
    return None


class PrqLinearRuntime:
    """Prepared B12X PRQ dense matrix: an A16 plan for decode rows and an A4
    plan for prefill rows, on the same packed weight."""

    single_request = False  # the engine schedules one request (max_num_seqs 1)
    static_input = False  # a static A4 input scale (input_scale) was loaded
    # The most decode rows of a step (phase_split.decode_bound); None outside
    # an engine (host split rule only).
    decode_bound: int | None = None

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
        in_features: int | None = None,
    ):
        """`in_features` is the logical K of padded rows (default: the stored
        width)."""
        api = get_b12x_blockscaled()
        assert api is not None
        self.api = api
        if weight_scale_2 is not None and prefill_global is not None:
            raise ValueError(
                "PRQ dense layers do not support weight_scale_2 together with "
                "W2-s prefill globals yet"
            )
        self.outputs, seed_k = seeds.shape
        stored, self.device = codec.in_features(seed_k), seeds.device
        self.k = stored if in_features is None else in_features
        self.padded = self.k != stored
        self.packed = api.pack_weight(
            _aligned_contiguous(seeds),
            _aligned_contiguous(scales),
            recipe=codec.dense_recipe,
            **({} if self.k == stored else {"in_features": self.k}),
            # PRQ1 seed codebook of this layer (a B12X compile-time choice).
            **({} if codebook is None else {"p1_codebook": codebook}),
            # W2-s prefill scales (the A16 decode plan ignores G).
            **(
                {}
                if prefill_global is None
                else {"global_scale": prefill_global.to(seeds.device)}
            ),
            # Per-tensor weight scale (ModelOpt weight_scale_2; B12X default 1).
            **(
                {}
                if weight_scale_2 is None
                else {"weight_scale_2": weight_scale_2.to(seeds.device)}
            ),
        )
        # B12X plans must name the packed weight's scale kind.
        scale_kind = (
            "w2s"
            if prefill_global is not None
            else "none"
            if weight_scale_2 is None
            else "multiplier"
        )
        # The A4 activation quantizer multiplier: 1, or 1 / input_scale (static).
        self.static_input = input_scale is not None
        self.activation_scale = (
            torch.ones(1, dtype=torch.float32, device=self.device)
            if input_scale is None
            else (1.0 / input_scale.to(self.device, torch.float32)).reshape(1)
        )

        def plan(mode, tokens, exact_m):
            # vLLM's shared workspace backs the plans; they own none.
            return api.plan_regimes(
                api.BlockscaledQuery(
                    # The packed codec names the scale group ("prq2", "prq2_g32").
                    recipe=self.packed.codec,
                    num_tokens=tokens,
                    in_features=self.k,
                    padded_in_features=stored,
                    out_features=self.packed.out_features,
                    activation_mode="quantized" if mode == "a4" else "a16",
                    activation_scale_available=mode == "a4",
                    global_scale_kind=scale_kind,
                    # Every call writes into a caller output (B12X checks that
                    # out= matches the plan's output mode).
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

    def nvfp4_input_key(self):
        """kNvfp4Dynamic for steps with prefill rows, else None: what vLLM's
        NVFP4 producers may hand this layer (QuantizedActivation with the
        unquantized rows). Decode-only steps keep the BF16 input. A traced
        graph serves every step, so under torch.compile the key is always
        offered: a dual producer then writes both outputs and the splitting op
        picks A16 or A4 per row at run time."""
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        if torch.compiler.is_compiling():
            return kNvfp4Dynamic
        if not is_forward_context_available():
            return None
        descriptor = get_forward_context().batch_descriptor
        if descriptor is None:
            return None
        rows = descriptor.num_tokens
        if self._split(rows)[0] >= rows:
            return None
        return kNvfp4Dynamic

    def _split(self, rows: int) -> tuple[int, torch.Tensor | None]:
        """(decode rows, GPU decode count or None): phase_split.device_split,
        else the host rule."""
        return _device_split(rows, self.decode_bound) or (
            _decode_rows(
                rows, self.decode_capacity, self.decode_query, self.single_request
            ),
            None,
        )

    def call_nvfp4_input(self, x, bias=None, out=None) -> torch.Tensor:
        """A step on a producer-quantized activation (QuantizedActivation,
        kNvfp4Dynamic: packed E2M1 `[M, K/2]`, F8_128x4 E4M3 scales, global
        scale 1, plus the unquantized rows). Prefill rows run the A4 plan on the
        NVFP4 data through mm_nvfp4_input; decode rows (the first ones) run A16
        on the unquantized rows. The swizzled scales cannot be sliced at an
        arbitrary row, so the A4 GEMM covers all rows and the decode rows of
        its result are replaced. With `out` ([..., N], BF16) the GEMMs write
        into it (B12X mm_nvfp4_input out=)."""
        if self.static_input:
            # Producers quantize with their own multiplier, which several
            # consumers may share; a static-scale layer quantizes its input itself.
            raise RuntimeError("PRQ layers with a static input scale take BF16 input")
        values = x.data
        if values.shape[-1] * 2 != self.k:
            raise ValueError("PRQ NVFP4 input K does not match the weights")
        rows = values.numel() // (self.k // 2)
        if rows > self.capacity:
            # Above the A4 plan (a multimodal encoder call can exceed the
            # decoder token budget). The swizzled scales cannot be sliced at an
            # arbitrary row: run the 16-bit rows in pieces of the capacity.
            if x.unquantized is None:
                raise ValueError(
                    f"PRQ NVFP4 input of {rows} rows exceeds the A4 plan "
                    f"capacity {self.capacity} and has no unquantized rows"
                )
            return self(x.unquantized.reshape(*x.orig_shape), bias, out=out)
        decode, count = self._split(rows)
        if decode and x.unquantized is None:
            raise RuntimeError(
                "PRQ needs the unquantized rows (needs_unquantized_rows) for the "
                "decode rows of an NVFP4 input"
            )
        shape = (*x.orig_shape[:-1], self.outputs)
        if decode == rows:
            return self(x.unquantized.reshape(*x.orig_shape), bias, out=out)
        if values.is_cuda and torch.cuda.is_current_stream_capturing():
            _check_capture(rows, self.graph_sizes, self.warmed)
        if out is None:
            out = values.new_empty(shape, dtype=torch.bfloat16)
        options: dict[str, Any] = {"out": out.view(rows, self.outputs)}
        if self.workspace_bytes[False]:
            options["workspace"] = _workspace_views(
                (((self.workspace_bytes[False],), torch.uint8),),
                self.device,
            )[0]
        result = self.api.mm_nvfp4_input(
            values.reshape(rows, self.k // 2),
            x.scale,
            self.packed,
            plan=self.plans[False],
            **options,
        )
        if decode:
            source = x.unquantized.reshape(rows, self.k)
            # With a GPU count the A16 rows go to a buffer and replace the A4
            # rows below the count.
            a16 = result if count is None else result.new_empty((decode, self.outputs))
            for piece in _pieces(0, decode, self.decode_capacity):
                self._run(_aligned_contiguous(source[piece]), None, True, a16[piece])
            if count is not None:
                _select_decode_rows(result, a16, count)
        if bias is not None:
            result += bias
        return out

    def __call__(
        self,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """All rows run A16 or A4, as `_decode_rows` decides for the step (A16
        in pieces of the decode capacity, A4 in pieces of the A4 capacity). With
        `out` ([..., N], BF16) the GEMMs write into it; else a new tensor."""
        if x.dtype != torch.bfloat16 or x.shape[-1] != self.k:
            raise ValueError("PRQ dense execution requires BF16 [..., K] input")
        rows = x.numel() // self.k
        decode, count = self._split(rows)
        if x.is_cuda and torch.cuda.is_current_stream_capturing():
            _check_capture(rows, self.graph_sizes, self.warmed)
        elif decode == rows and rows <= max(self.graph_sizes, default=0):
            self.warmed.add(rows)
        shape = (*x.shape[:-1], self.outputs)
        if out is None:
            out = x.new_empty(shape)
        if not rows:
            return out
        source = _aligned_contiguous(x.reshape(-1, self.k))
        target = out.view(rows, self.outputs)
        if count is not None:
            # GPU split: A4 on all rows, A16 on the first `decode` rows (the
            # most a step can hold), and the rows below the count keep A16.
            self._run(source, bias, False, target)
            a16 = target.new_empty((decode, self.outputs))
            for piece in _pieces(0, decode, self.decode_capacity):
                self._run(_aligned_contiguous(source[piece]), bias, True, a16[piece])
            _select_decode_rows(target, a16, count)
            return out
        # Decode rows come first in a step; they run A16 in pieces of at most
        # the decode capacity, the prefill rows after them run A4 in pieces of
        # at most the A4 plan's capacity (encoder calls can exceed the step's
        # token budget).
        pieces = [(r, True) for r in _pieces(0, decode, self.decode_capacity)]
        pieces += [(r, False) for r in _pieces(decode, rows, self.capacity)]
        for piece, is_decode in pieces:
            rows_in = source if piece == slice(0, rows) else source[piece]
            self._run(_aligned_contiguous(rows_in), bias, is_decode, target[piece])
        return out


_PRQ_RELOAD_ERROR = (
    "Weight reloading is not supported for PRQ layers: their seeds and scales "
    "are packed into B12X buffers at load, which neither reload format can "
    "write."
)


def _check_prq_weight_reload() -> None:
    """Called by the reload entry before any parameter is written: a
    kernel-format reload cannot find the packed buffers, and a checkpoint
    reload would pack them on the temporary loading tensors."""
    raise RuntimeError(_PRQ_RELOAD_ERROR)


@register_weight_loader_v2_supported_method
class ModelOptPrqLinearMethod(LinearMethodBase):
    """Load PRQ seeds and scales and run the prepared B12X dense API."""

    # Shared experts of MoE layers with PRQ layers stay on the main stream
    # (vLLM's workspace is keyed by ubatch, not by CUDA stream; see MoERunner).
    shared_experts_on_main_stream = True
    in_features: int | None = None  # logical K (None: the stored width)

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

    # Input width multiple of the B12X dense kernels.
    k_align = 64

    def check_weight_reload(self) -> None:
        _check_prq_weight_reload()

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
        kp = _stored_width(self.prefix, self.codec, k, input_size, group)
        # The kernels need the stored (padded) width Kp divisible by k_align.
        if params_dtype != torch.bfloat16 or kp % self.k_align or n % 8:
            raise ValueError(
                f"PRQ dense weights require BF16, a stored K divisible by "
                f"{self.k_align} and N by 8: {self.prefix} has K{k} (stored {kp}) "
                f"N{n}"
            )
        if kp != k:
            _require_prq_padding(self.prefix)
        self.in_features = k
        full = input_size if kp == k else kp  # a K split is never padded
        weight_loader = extra_weight_attrs["weight_loader"]
        for name, shape, dtype, width in (
            (
                "weight",
                (n, self.codec.seed_bytes(kp)),
                torch.uint8,
                self.codec.seed_bytes(full),
            ),
            ("weight_scale", (n, kp // group), torch.float8_e4m3fn, full // group),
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
            # Loaders that replace weight_loader (Mamba2 group-replicated
            # in_proj) run this check first.
            getattr(layer, name).check_loaded_weight = self._tensor_check(dtype, width)
        # One global per GEMM; a fused layer's projections (QKV, gate/up) arrive
        # with one checkpoint shard ID each, and every one of them must supply it.
        _prefill_global_buffer(
            layer,
            "prefill_global",
            (),
            _copy_prefill_global,
            tuple(getattr(layer, "shard_ids", (None,))),
        )
        # Optional static A4 input scale (ModelOpt input_scale), one per GEMM.
        _prefill_global_buffer(
            layer,
            "input_scale",
            (),
            _copy_prefill_global,
            tuple(getattr(layer, "shard_ids", (None,))),
        )
        # Optional per-tensor weight scale (ModelOpt weight_scale_2), one per GEMM.
        _prefill_global_buffer(
            layer,
            "weight_scale_2",
            (),
            _copy_prefill_global,
            tuple(getattr(layer, "shard_ids", (None,))),
        )
        layer.weight_scale_2.prq_layer = self.prefix  # names the layer in errors
        config = get_current_vllm_config()
        _check_parallel(config)
        self.graph_sizes = _graph_sizes(config)
        self.decode_capacity = _decode_capacity(config)
        self.decode_query = _decode_query(config)
        self.decode_bound = _decode_bound(config)
        _enable_device_split(layer)
        # prq_linear_out finds the layer through the forward context, or without
        # one (a compiled multimodal encoder) by its prefix in this process.
        forward_context = config.compilation_config.static_forward_context
        if forward_context.get(self.prefix, layer) is not layer:
            raise ValueError(
                f"Duplicate layer name in the forward context: {self.prefix}"
            )
        forward_context[self.prefix] = layer
        _register_linear_layer(self.prefix, layer)

    def _tensor_check(self, dtype: torch.dtype, width: int):
        """Check a checkpoint tensor's dtype and full input width before the
        TP loader narrows it (a narrowed G32 scale would fit a G128 layer)."""

        def check(loaded_weight: torch.Tensor) -> None:
            if loaded_weight.dtype != dtype or (
                loaded_weight.dim() != 2 or loaded_weight.shape[1] != width
            ):
                raise ValueError(
                    f"invalid PRQ tensor for {self.prefix}: expected {dtype} "
                    f"[N, {width}], got {loaded_weight.dtype}"
                    f"{tuple(loaded_weight.shape)}"
                    + (
                        f". {PRQ_REPACK_HINT}"
                        if dtype == torch.uint8
                        and loaded_weight.dtype == self.codec.seed_dtype
                        else ""
                    )
                )

        return check

    def _checked_loader(self, weight_loader, dtype: torch.dtype, width: int):
        check = self._tensor_check(dtype, width)

        def load(param, loaded_weight, *args, **kwargs):
            check(loaded_weight)
            return weight_loader(param, loaded_weight, *args, **kwargs)

        return load

    def process_weights_after_loading(self, layer):
        padding = getattr(layer, "padding_size", 0)
        if padding:
            # A padded merged layer's extra output rows are not checkpoint data:
            # its loader zeroes them in `weight` only, so zero their scales too.
            layer.weight_scale.data[-padding:].view(torch.uint8).zero_()
        _check_scales(layer.weight_scale.data, f"{self.prefix}.weight_scale")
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
            prefill_global=_loaded_prefill_global(
                layer.prefill_global, f"{self.prefix}.prefill_global"
            ),
            input_scale=_loaded_input_scale(
                layer.input_scale, f"{self.prefix}.input_scale"
            ),
            weight_scale_2=_loaded_weight_scale_2(
                layer.weight_scale_2, f"{self.prefix}.weight_scale_2"
            ),
            in_features=self.in_features,
        )
        del layer.prefill_global, layer.input_scale, layer.weight_scale_2
        self.runtime.single_request = config.scheduler_config.max_num_seqs == 1
        self.runtime.decode_bound = self.decode_bound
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
        if (
            hasattr(self.runtime.api, "mm_nvfp4_input")
            and not self.runtime.static_input
            # B12X takes producer rows Kp wide; producers write K.
            and not self.runtime.padded
        ):
            # vLLM's NVFP4 producers may feed prefill steps (with the
            # unquantized rows for the decode rows). They read the inverse
            # global input scale (B12X A4 uses 1). A producer quantizes once
            # for all its consumers (for example the Mamba2 in_proj groups),
            # so a static-scale layer quantizes its own BF16 input.
            # Older B12X builds have mm_nvfp4_input without out=, which
            # call_nvfp4_input always passes: keep the BF16 input there.
            takes_out = (
                "out" in inspect.signature(self.runtime.api.mm_nvfp4_input).parameters
            )
            if takes_out:
                layer.needs_unquantized_rows = True
                layer.input_quant_key_for_step = self.runtime.nvfp4_input_key
            layer.register_buffer(
                "input_global_scale_inv",
                torch.ones(1, dtype=torch.float32, device=self.runtime.device),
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
                )
            )

    def apply(self, layer, x, bias=None):
        runtime = self.runtime
        if (
            isinstance(x, QuantizedActivation)
            and runtime.static_input
            and x.unquantized is not None
        ):
            # A static-scale layer quantizes its own input (see call_nvfp4_input).
            x = x.unquantized.reshape(*x.orig_shape)
        if isinstance(x, QuantizedActivation):
            if x.quant_key != kNvfp4Dynamic:
                raise ValueError(f"PRQ cannot consume a {x.quant_key} activation")
            if torch.compiler.is_compiling():
                if x.unquantized is None:
                    raise ValueError("PRQ needs the unquantized rows under compile")
                # As prq_linear_out: a splitting op into a traced output.
                out = x.data.new_empty(
                    (*x.orig_shape[:-1], runtime.outputs), dtype=x.orig_dtype
                )
                torch.ops.vllm.prq_linear_nvfp4_out(
                    x.data.reshape(-1, x.data.shape[-1]),
                    x.scale,
                    x.unquantized.reshape(-1, x.orig_shape[-1]),
                    bias,
                    out.view(-1, runtime.outputs),
                    self.prefix,
                )
                return out
            return runtime.call_nvfp4_input(x, bias)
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


def _check_cutedsl_engine(config) -> None:
    """Engine settings that the SM100 CuTe DSL runtimes do not support, beyond
    the checks of all PRQ layers (_check_parallel, _graph_sizes)."""
    reason = prq_cutedsl.runner_count_reason(config)
    if reason is not None:
        # The calls run inside the piecewise graphs and split rows by the
        # runner's GPU decode count, which it then does not keep.
        raise ValueError(f"PRQ on SM100 (CuTe DSL) does not support {reason}")


# Up and down linears of PRQ shared experts on SM100, by parent prefix, until
# both have loaded.
_SHARED_PARTS: dict[str, dict[str, Any]] = {}


@register_weight_loader_v2_supported_method
class PrqCuteDslSharedMethod(ModelOptPrqLinearMethod):
    """SM100/SM103: PRQ shared-expert linears (`up_proj`, `down_proj`).
    There is no PRQ dense kernel on SM100: once both linears have loaded, the
    shared MLP runs as one 1-expert CuTe DSL MoE call (`shared_runtime`,
    which SharedExperts calls in place of the MLP). Each rank runs its TP
    shard; the MoE layer reduces the shared output with the routed output."""

    def __init__(self, recipe: PrqRecipe, prefix: str):
        self.recipe = recipe
        self.codec, self.group_size = recipe.codec, recipe.group_size
        self.prefix = prefix
        self.shared_runtime = None
        prq_cutedsl.check_prq_recipe(recipe, prefix)
        parent, name = (prefix.rsplit(".", 1) + [""])[:2]
        if not parent.split(".")[-1].startswith("shared_expert") or name not in (
            "up_proj",
            "down_proj",
        ):
            raise ValueError(
                "PRQ dense linears need B12X (SM12x); on SM100 only ReLU2 shared "
                f"experts (up_proj, down_proj) run, as a 1-expert MoE call: {prefix}"
            )

    # The 1-expert call runs inside the MoE layer's default op, in the
    # piecewise graphs (no PRQ splitting entry).
    moe_forward_entry = None
    # The CuTe DSL MoE kernels take K divisible by 128 (PrqCuteDslMoE).
    k_align = 128

    def create_weights(self, layer, *args, **kwargs):
        super().create_weights(layer, *args, **kwargs)
        if self.in_features % self.k_align:
            # The CuTe DSL kernels take the stored width as K: no padded rows.
            raise ValueError(
                f"PRQ {self.prefix}: padded rows (K {self.in_features} not a "
                f"multiple of {self.k_align}) are not supported on SM100 (CuTe DSL)"
            )
        # The 1-expert call splits rows inside the piecewise graphs.
        _enable_device_split(layer, every_step=True)
        # The row split of the 1-expert call needs the engine config.
        self.config = config = get_current_vllm_config()
        _check_cutedsl_engine(config)
        if getattr(config, "lora_config", None) is not None:
            # The 1-expert call bypasses the LoRA wrappers of the linears.
            raise ValueError("PRQ shared experts on SM100 do not support LoRA")
        if config.parallel_config.use_sequence_parallel_moe:
            # Each TP rank then holds a slice of the rows, but the GPU decode
            # count is for the whole step.
            raise ValueError(
                "PRQ shared experts on SM100 do not support sequence-parallel MoE"
            )

    @staticmethod
    def check_shared_mlp(mlp: torch.nn.Module) -> None:
        """The 1-expert call computes down(relu2(up(x))): the MLP must hold
        exactly these parts (SharedExperts calls this before it bypasses the
        MLP's forward)."""
        parts = dict(mlp.named_children())
        act = parts.pop("act_fn", None)
        if (
            set(parts) != {"up_proj", "down_proj"}
            or type(act).__name__ != "ReLUSquaredActivation"
            or not all(
                isinstance(getattr(p, "quant_method", None), PrqCuteDslSharedMethod)
                # The 1-expert call reads no bias.
                and getattr(p, "bias", None) is None
                for p in parts.values()
            )
        ):
            raise ValueError(
                "PRQ shared experts on SM100 require an MLP of PRQ up_proj, "
                f"ReLU2 (act_fn) and PRQ down_proj, got {type(mlp).__name__} "
                f"with parts {sorted(dict(mlp.named_children()))}"
            )

    def process_weights_after_loading(self, layer):
        _check_scales(layer.weight_scale.data, f"{self.prefix}.weight_scale")
        for buffer, loaded in (
            ("prefill_global", _loaded_prefill_global),
            ("input_scale", _loaded_input_scale),
        ):
            if loaded(getattr(layer, buffer), f"{self.prefix}.{buffer}") is not None:
                raise ValueError(
                    f"PRQ {self.prefix}: {buffer} is not supported on SM100 "
                    "(CuTe DSL shared experts)"
                )
            delattr(layer, buffer)
        # The 1-expert call takes weight_scale_2 as its per-expert alphas.
        self.weight_scale_2 = _loaded_weight_scale_2(
            layer.weight_scale_2, f"{self.prefix}.weight_scale_2"
        )
        del layer.weight_scale_2
        parent, name = self.prefix.rsplit(".", 1)
        parts = _SHARED_PARTS.setdefault(parent, {})
        parts[name] = (layer, self)
        if len(parts) < 2:
            return
        del _SHARED_PARTS[parent]
        (up, up_method), (down, down_method) = parts["up_proj"], parts["down_proj"]
        if up_method.recipe != down_method.recipe:
            raise ValueError(
                f"PRQ shared experts on SM100 need one recipe for up_proj and "
                f"down_proj: {parent} has {up_method.recipe} and {down_method.recipe}"
            )
        if getattr(down, "reduce_results", False) and getattr(down, "tp_size", 1) > 1:
            raise ValueError(
                f"PRQ shared experts on SM100 need down_proj without its own "
                f"all-reduce (reduce_results=False): {parent}"
            )
        scales_2 = (up_method.weight_scale_2, down_method.weight_scale_2)
        runtime = prq_cutedsl.PrqCuteDslMoE(
            up.weight.data.unsqueeze(0),
            up.weight_scale.data.unsqueeze(0),
            down.weight.data.unsqueeze(0),
            down.weight_scale.data.unsqueeze(0),
            recipe=self.recipe,
            split=prq_cutedsl.RowSplit(self.config),
            weight_scales_2=None
            if scales_2 == (None, None)
            else tuple(
                torch.ones(1) if v is None else v.reshape(1).float() for v in scales_2
            ),
        )
        sizes = [s for s in self.graph_sizes if s <= self.decode_capacity]
        if sizes:
            runtime.warmup(sizes, 1)
        up_method.shared_runtime = down_method.shared_runtime = runtime.dense

    def apply(self, layer, x, bias=None):
        raise RuntimeError(
            f"PRQ shared linear {self.prefix} runs inside the 1-expert MoE call"
        )


def prq_linear_method(recipe: PrqRecipe, prefix: str) -> ModelOptPrqLinearMethod:
    """The PRQ linear method of this device: B12X dense (SM12x), or on SM100 the
    shared-expert linears of a 1-expert CuTe DSL call."""
    api = get_b12x_blockscaled()
    sm100 = prq_cutedsl.cutedsl_moe_supported(prq=True)
    if not sm100:
        _check_sm100_flashinfer(prefix)
    if (api is None or not api.is_supported()) and sm100:
        return PrqCuteDslSharedMethod(recipe, prefix)
    return ModelOptPrqLinearMethod(recipe, prefix=prefix)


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
    decode_bound: int | None = None  # see PrqLinearRuntime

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
        self._graph_executions: OrderedDict = OrderedDict()
        # At most two capacity plans per top_k.
        self._prefill_executions: OrderedDict = OrderedDict()
        self._executions: OrderedDict = OrderedDict()
        # Decode calls that no CUDA graph covers (eager mode): one capacity
        # plan per power of two, kept (at most log2 of the decode capacity).
        self._decode_executions: OrderedDict = OrderedDict()
        self.session = self.execution = self.scratch = self.execution_key = None
        # Executions prepared so far (a cache miss each); reported by the tests.
        self.prepared_calls = 0
        static = {}
        if input_scales is not None:
            # Static A4 input scales (ModelOpt input_scale, float32 [1] each).
            if "w13_input_scale" not in inspect.signature(moe.PRQ2Weights).parameters:
                raise ValueError(
                    "PRQ static input scales (w13_input_scale, w2_input_scale) need "
                    "a B12X whose PRQ2Weights accepts them; this FlashInfer build "
                    "does not"
                )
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
            w13_seeds=w13_seeds,
            w13_scales=w13_scales,
            w2_seeds=w2_seeds,
            w2_scales=w2_scales,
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
        _MOE_RUNTIMES.add(self)

    def _staged_geometry(self, top_k: int) -> bool:
        """Whether B12X has staged prefill kernels for these experts (GB10)."""
        if torch.cuda.get_device_capability(self.device) != (12, 1):
            return False
        from b12x.moe.fused_moe._tuning import _prq2_staged_prefill_geometry

        geometry = self.experts.plan.geometry
        return _prq2_staged_prefill_geometry(
            geometry.num_experts, self.hidden, geometry.intermediate_size, top_k
        )

    def check_long_prefill(self, top_k: int, max_rows: int) -> None:
        """Fail at load, not at the first long prefill, when calls of up to
        `max_rows` rows can exceed 128 and B12X has no A4 kernel above 128
        tokens for these experts (PRQ1, PRQ3, G32/G16)."""
        low, _ = _STAGED_PREFILL_TOKENS
        if max_rows < low:
            return
        # W2-s needs no extra check: B12X's staged phases, unstaged dynamic tile
        # and fused A4 loop all apply W2-s scales (only its micro kernel does not,
        # and B12X rejects that plan itself).
        if not self.staged_prefill_required:
            return
        group = self.experts.plan.source.prq2_group_size
        high = _STAGED_PREFILL_TOKENS[1]
        if self.layout.nonlinearity == "relu2" and max_rows > high:
            # Above the ReLU2 staged override B12X has only its unstaged PRQ2 G128 tile.
            raise ValueError(
                f"{self.codec.quant_algo} with group_size {group}: ReLU2 prefill "
                f"takes at most {high} rows per call; this engine can reach "
                f"{max_rows}: lower "
                "--max-num-batched-tokens (or max_num_seqs x max_model_len)"
            )
        if not self._staged_geometry(top_k):
            raise ValueError(
                f"{self.codec.quant_algo} with group_size {group}: prefill above "
                "128 tokens needs a B12X staged geometry "
                "(_prq2_staged_prefill_geometry) on SM121"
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

    def _scratch_current(self, scratch, lane: int) -> bool:
        """Whether `scratch` still views workspace lane `lane`'s buffer."""
        from vllm.v1.worker.workspace import (
            is_workspace_manager_initialized,
            use_workspace_lane,
        )

        if scratch is None:
            return False
        if not is_workspace_manager_initialized():
            return True
        with use_workspace_lane(lane):
            fresh = _workspace_views(((t.shape, t.dtype) for t in scratch), self.device)
        return _storage(fresh) == _storage(scratch)

    def _key(self, x, topk_ids, topk_weights, decode: bool) -> tuple:
        """The execution of a call: (planned tokens, top_k, dtype, decode,
        workspace lane). Each lane has its own workspace buffer."""
        rows = x.shape[0]
        low, high = _STAGED_PREFILL_TOKENS
        if not decode and rows < low:
            rows = low - 1  # the fused A4 loop
        elif not decode and rows <= high:
            rows = max(rows, min(self.prefill_rows, high))  # the staged kernels
        elif decode and rows not in self.graph_sizes:
            # A capacity plan (B12X binds fewer rows to it), so decode calls of
            # other sizes (eager batches, the pieces of a mixed step) do not
            # prepare B12X sessions (device syncs) while serving: the smallest
            # warmed graph size that holds the rows, else a power of two. Decode
            # calls hold at most decode_capacity rows.
            warmed = [s for s in self.graph_sizes if rows <= s <= self.decode_capacity]
            rows = (
                min(warmed)
                if warmed
                else min(1 << (rows - 1).bit_length(), max(rows, self.decode_capacity))
            )
        return (rows, topk_ids.shape[1], topk_weights.dtype, decode, _lane())

    def _prefill_capacities(self) -> tuple[int, int]:
        low, high = _STAGED_PREFILL_TOKENS
        return low - 1, min(self.prefill_rows, high)

    def _prepare(self, x, topk_ids, topk_weights, decode: bool) -> None:
        from b12x.preparation import PreparationSession, PreparedCall

        moe = self.moe
        key = self._key(x, topk_ids, topk_weights, decode)
        if decode and key[0] in self.graph_sizes:
            # Graphs replay decode executions only; prefill ones are bounded.
            executions, capacity = self._graph_executions, None
        elif not decode and key[0] in self._prefill_capacities():
            executions, capacity = self._prefill_executions, None
        elif decode:
            executions, capacity = self._decode_executions, None
        else:
            executions, capacity = self._executions, 3
        cached = executions.get(key)
        if cached is not None and not self._scratch_current(cached[2], key[4]):
            # The shared workspace grew; the session views the old buffer.
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("PRQ graph capture found a moved vLLM workspace")
            executions.pop(key)[0].close()
            cached = None
        if cached is not None:
            if capacity is not None:
                executions.move_to_end(key)
            self.session, self.execution, self.scratch = cached
            self.execution_key = key
            return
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
            # The session keeps the prepare-time binding alive; bind copies of the
            # inputs in the shared workspace so it holds no caller tensors.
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
        # Closing the session invalidates its plans; keep it with the execution.
        self.session, self.execution, self.scratch = session, plan, prepared_scratch
        self.execution_key = key
        executions[key] = (session, plan, prepared_scratch)
        storage, lane = _storage(prepared_scratch), key[4]
        if storage != _WORKSPACE_STORAGE.get(lane):
            # Release the lane's old workspace in every layer now, so vLLM's
            # memory profile does not count it.
            _WORKSPACE_STORAGE[lane] = storage
            for runtime in list(_MOE_RUNTIMES):
                runtime._drop_stale(lane)

    def _drop_stale(self, lane: int) -> None:
        """Close the executions of workspace lane `lane` that view a replaced
        buffer. vLLM locks the workspace after capture, so this never closes a
        captured execution. A closed short prefill plan is prepared again at
        once (this runs while vLLM sizes the workspace, not while serving)."""
        from vllm.v1.worker.workspace import use_workspace_lane

        short = _STAGED_PREFILL_TOKENS[0] - 1
        rewarm = []
        for executions in (
            self._graph_executions,
            self._prefill_executions,
            self._executions,
            self._decode_executions,
        ):
            for key, entry in list(executions.items()):
                if key[4] == lane and not self._scratch_current(entry[2], lane):
                    executions.pop(key)[0].close()
                    if executions is self._prefill_executions and key[0] == short:
                        rewarm.append(key)
                    if key == self.execution_key:
                        self.session = self.execution = None
                        self.scratch = self.execution_key = None
        with use_workspace_lane(lane):
            for key in rewarm:
                self._warm_short_prefill(key[1], key[2])

    def _inputs(self, tokens: int, top_k: int, dtype=torch.float32):
        """Zero activations and valid routes for preparation calls."""
        experts = self.experts.plan.geometry.num_experts
        ids = torch.arange(tokens * top_k, dtype=torch.int32, device=self.device)
        x = torch.zeros(tokens, self.hidden, dtype=torch.bfloat16, device=self.device)
        weights = torch.full(
            (tokens, top_k), 1 / top_k, dtype=dtype, device=self.device
        )
        return x, weights, (ids % experts).reshape(tokens, top_k)

    def _warm_short_prefill(self, top_k: int, dtype=torch.float32) -> None:
        """Prepare the prefill plan of chunks up to 128 rows; the current
        execution stays selected."""
        current = (self.session, self.execution, self.scratch, self.execution_key)
        x, weights, ids = self._inputs(1, top_k, dtype)
        self._prepare(x, ids, weights, decode=False)
        live = any(
            entry[0] is current[0]
            for executions in (
                self._graph_executions,
                self._prefill_executions,
                self._executions,
                self._decode_executions,
            )
            for entry in executions.values()
        )
        if (
            current[0] is not None
            and current[3] is not None
            and live
            and self._scratch_current(current[2], current[3][4])
        ):
            # Keep the execution of the call in progress selected.
            self.session, self.execution, self.scratch, self.execution_key = current

    def warmup(self, top_k: int) -> None:
        """Prepare one decode execution per graph size before capture, and the
        prefill execution of chunks up to 128 rows (vLLM's profile run prepares
        the one of long chunks). vLLM's b12x warm-up runs it
        (`ModelOptPrqMoEMethod.get_b12x_warmup_unit`)."""
        for tokens in sorted(self.graph_sizes):
            if tokens <= self.decode_capacity:
                self(*self._inputs(tokens, top_k))
        if self.prefill_rows:
            self._warm_short_prefill(top_k)

    def close(self) -> None:
        entries = (
            *self._executions.values(),
            *self._decode_executions.values(),
            *self._prefill_executions.values(),
            *self._graph_executions.values(),
        )
        for executions in (
            self._executions,
            self._decode_executions,
            self._prefill_executions,
            self._graph_executions,
        ):
            executions.clear()
        self.session = self.execution = self.scratch = self.execution_key = None
        with ExitStack() as stack:
            for session, _, _ in entries:
                stack.callback(session.close)

    def _run(self, x, topk_weights, topk_ids, decode: bool) -> torch.Tensor:
        capturing = torch.cuda.is_current_stream_capturing()
        key = self._key(x, topk_ids, topk_weights, decode)
        if capturing:
            # The plan a call binds (a graph size, or the warmed graph size it
            # snaps up to) must have run eagerly before capture.
            warmed = {k[0] for k in self._graph_executions if k[1:] == key[1:]}
            _check_capture(key[0], self.graph_sizes, warmed)
        if self.execution_key != key or not self._scratch_current(self.scratch, key[4]):
            self._prepare(x, topk_ids, topk_weights, decode)
        session = self.session
        assert session is not None
        output = torch.empty_like(x)
        with session.capture() if capturing else nullcontext():
            binding = self.moe.bind(
                self.execution,
                a=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                output=output,
                scratch=self.scratch,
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
        decode, count = _device_split(rows, self.decode_bound) or (
            _decode_rows(
                rows, self.decode_capacity, self.decode_query, self.single_request
            ),
            None,
        )
        if count is not None:
            # GPU split: A4 on all rows, A16 on the first `decode` rows (the
            # most a step can hold), and the rows below the count keep A16.
            output = self._run(x, topk_weights, topk_ids, False)
            parts = [
                self._run(x[r], topk_weights[r], topk_ids[r], True)
                for r in _pieces(0, decode, self.decode_capacity)
            ]
            a16 = parts[0] if len(parts) == 1 else torch.cat(parts)
            _select_decode_rows(output, a16, count)
            return output
        if decode == 0:
            return self._run(x, topk_weights, topk_ids, False)
        if decode == rows <= self.decode_capacity:
            return self._run(x, topk_weights, topk_ids, True)
        # Decode rows come first in a step (A16 in pieces of at most the decode
        # capacity); each token routes on its own, so the split is exact.
        pieces = [(r, True) for r in _pieces(0, decode, self.decode_capacity)]
        if decode < rows:
            pieces.append((slice(decode, rows), False))
        return torch.cat(
            [
                self._run(x[r], topk_weights[r], topk_ids[r], is_decode)
                for r, is_decode in pieces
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


def _prq_moe_entry(
    hidden_states,
    router_logits,
    shared_experts_input,
    input_ids,
    layer_name,
    hidden_dim_unpadded,
):
    """MoERunner forward entry of PRQ MoE layers (as moe_forward)."""
    out = _routed_out(hidden_states, hidden_dim_unpadded)
    torch.ops.vllm.prq_moe_forward_out(
        hidden_states,
        router_logits,
        shared_experts_input,
        input_ids,
        layer_name,
        out,
        None,
    )
    return out


def _prq_moe_shared_entry(
    hidden_states,
    router_logits,
    shared_experts_input,
    input_ids,
    layer_name,
    hidden_dim_unpadded,
):
    """MoERunner forward entry of PRQ MoE layers with shared experts (as
    moe_forward_shared): returns (shared output, routed output)."""
    out = _routed_out(hidden_states, hidden_dim_unpadded)
    shared_out = torch.empty_like(
        hidden_states if shared_experts_input is None else shared_experts_input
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
    return shared_out, out


class ModelOptPrqMoEMethod(FusedMoEMethodBase):
    """Load PRQ expert seeds and scales and run the B12X PRQ fused MoE."""

    shared_experts_on_main_stream = True  # see ModelOptPrqLinearMethod

    def __init__(self, moe_config: FusedMoEConfig, recipe: PrqRecipe, prefix: str):
        super().__init__(moe_config)
        self.recipe, self.codec = recipe, recipe.codec
        self.prefix = prefix
        parallel = moe_config.moe_parallel_config
        # SM100/SM103: FlashInfer CuTe DSL kernels (TP, EP and DP + EP).
        self.cutedsl = prq_cutedsl.cutedsl_moe_supported(prq=True)
        if self.cutedsl:
            prq_cutedsl.check_prq_recipe(recipe, prefix)
            if moe_config.moe_backend not in ("auto", "flashinfer_cutedsl"):
                raise ValueError(
                    "PRQ routed experts on SM100 require the flashinfer_cutedsl "
                    "MoE backend"
                )
            if parallel.enable_eplb or parallel.is_sequence_parallel:
                raise ValueError(
                    "PRQ routed experts on SM100 do not support EPLB or "
                    "sequence-parallel MoE"
                )
        elif (
            _check_sm100_flashinfer(prefix)
            or (moe := get_b12x_fused_moe()) is None
            or not moe.is_supported()
        ):
            raise ValueError("PRQ routed experts require B12X on SM12x")
        elif moe_config.moe_backend not in ("auto", "b12x"):
            raise ValueError("PRQ routed experts require the b12x MoE backend")
        elif parallel.use_ep or parallel.ep_size != 1 or parallel.enable_eplb:
            raise ValueError("PRQ routed experts support TP, not EP or EPLB")
        if not self.cutedsl:
            _require_prq_b12x(recipe.codec)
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

    def check_weight_reload(self) -> None:
        _check_prq_weight_reload()

    @property
    def topk_indices_dtype(self) -> torch.dtype | None:
        return torch.int32

    @property
    def supports_internal_mk(self) -> bool:
        """SM100 with DP + EP: apply() gathers the routed rows itself (with the
        decode marks), so the runner skips its naive DP dispatch."""
        return self.cutedsl

    def moe_forward_entry(self, has_shared_experts: bool):
        """The MoERunner forward entry. B12X: vllm::prq_moe_forward_out with
        outputs allocated in traced code (a piecewise splitting op, see
        _graph_sizes). SM100 CuTe DSL: None, the default MoE op inside the
        piecewise graphs (the row split reads the GPU count, prq_cutedsl)."""
        if getattr(self, "cutedsl", False):
            return None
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
        seeds, e4m3 = torch.uint8, torch.float8_e4m3fn  # seed bytes, as loaded
        group, w2_group = self.recipe.group_size, self.recipe.w2_group_size
        # The stored (padded) FC2 input width; FC2 splits I over TP.
        tp = self.moe.moe_parallel_config.tp_size
        ip = _stored_width(self.prefix, codec, local_i, local_i * tp, w2_group)
        if ip != local_i and self.cutedsl:
            # The CuTe DSL kernels take the stored width as I.
            raise ValueError(
                f"PRQ {self.prefix}: padded FC2 rows (I {local_i} not a multiple "
                f"of the scale group {w2_group}) are not supported on SM100 "
                "(CuTe DSL)"
            )
        if ip != local_i:
            _require_prq_padding(self.prefix)
        h = hidden_size  # never padded (B12X needs H % 128 == 0)
        for name, shape, dtype in (
            ("w13_weight", (num_experts, w13_rows, codec.seed_bytes(h)), seeds),
            ("w13_weight_scale", (num_experts, w13_rows, h // group), e4m3),
            ("w2_weight", (num_experts, h, codec.seed_bytes(ip)), seeds),
            ("w2_weight_scale", (num_experts, h, ip // w2_group), e4m3),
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
        for name in ("w13_prefill_global", "w2_prefill_global"):
            _prefill_global_buffer(
                layer,
                name,
                (num_experts,),
                self.prefill_global_loader,
                ("w2",)
                if name.startswith("w2")
                else tuple(s for s in self.layout.shard_ids if s != "w2"),
            )
        # Optional static A4 input scales (ModelOpt input_scale per expert
        # projection; one value per layer projection) and per-tensor weight
        # scales (ModelOpt weight_scale_2; gate and up share one per expert).
        for name in (
            "w13_input_scale",
            "w2_input_scale",
            "w13_weight_scale_2",
            "w2_weight_scale_2",
        ):
            _prefill_global_buffer(
                layer,
                name,
                (num_experts,),
                self.prefill_global_loader,
                ("w2",)
                if name.startswith("w2")
                else tuple(s for s in self.layout.shard_ids if s != "w2"),
            )
        config = get_current_vllm_config()
        _check_parallel(config)
        if getattr(config, "lora_config", None) is not None:
            # moe_forward is opaque for the MoE-LoRA path; the PRQ entry is not.
            raise ValueError("PRQ routed experts do not support LoRA")
        if self.cutedsl:
            _check_cutedsl_engine(config)
        # Expert parallelism: this rank holds a contiguous range of experts.
        parallel = self.moe.moe_parallel_config
        if parallel.use_ep:
            # The effective placement (round_robin may fall back to linear).
            placement = getattr(layer, "expert_placement_strategy", None)
            if not isinstance(placement, str):
                placement = config.parallel_config.expert_placement_strategy
            if placement != "linear":
                raise ValueError(
                    "PRQ with EP requires expert_placement_strategy=linear"
                )
        if parallel.use_ep and self.moe.num_experts % parallel.ep_size:
            # Equal ranges: rank r holds experts [r * E_local, (r + 1) * E_local).
            raise ValueError(
                f"PRQ with EP requires {self.moe.num_experts} experts divisible "
                f"by the EP size {parallel.ep_size}"
            )
        self.expert_offset = parallel.ep_rank * num_experts if parallel.use_ep else 0
        # SM100 CuTe DSL calls run inside the piecewise graphs: no splitting ops.
        self.graph_sizes = (
            _graph_sizes(config, splitting_ops=False)
            if self.cutedsl
            else _graph_sizes(config)
        )
        self.decode_capacity = _decode_capacity(config)
        self.decode_query = _decode_query(config)
        self.decode_bound = _decode_bound(config)
        # The CuTe DSL calls split rows inside the piecewise graphs: the runner
        # writes the GPU decode count on every step and in captures.
        _enable_device_split(layer, every_step=self.cutedsl)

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
        if self.moe.moe_parallel_config.use_ep:
            # Checkpoint expert IDs are global: skip the other ranks' experts.
            if not 0 <= expert_id < self.moe.num_experts:
                raise ValueError(f"invalid PRQ expert index: {expert_id}")
            expert_id -= self.expert_offset
            if not 0 <= expert_id < param.shape[0]:
                return False if return_success else None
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
                + (
                    f". {PRQ_REPACK_HINT}"
                    if destination.dtype == torch.uint8
                    and loaded_weight.dtype == self.codec.seed_dtype
                    else ""
                )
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
        """One expert projection's float32 scalar (W2-s prefill global, input
        scale or weight_scale_2). Gated experts run one FC1 value: gate and up
        must carry the same value."""
        if self.moe.moe_parallel_config.use_ep:
            # Checkpoint expert IDs are global: skip the other ranks' experts.
            if not 0 <= expert_id < self.moe.num_experts:
                raise ValueError(f"invalid PRQ expert index: {expert_id}")
            expert_id -= self.expert_offset
            if not 0 <= expert_id < param.shape[0]:
                return False if return_success else None
        if not 0 <= expert_id < param.shape[0]:
            raise ValueError(f"invalid PRQ expert index: {expert_id}")
        _store_prefill_global(param, loaded_weight, shard_id, expert_id, weight_name)
        return True if return_success else None

    def get_fused_moe_quant_config(self, layer):
        return None

    def _prefill_globals(self, layer):
        """Loaded W2-s globals (w13, w2), or None; the buffers are dropped."""
        g13 = _loaded_prefill_global(
            layer.w13_prefill_global, f"{self.prefix}.w13_prefill_global"
        )
        g2 = _loaded_prefill_global(
            layer.w2_prefill_global, f"{self.prefix}.w2_prefill_global"
        )
        del layer.w13_prefill_global, layer.w2_prefill_global
        if (g13 is None) != (g2 is None):
            raise ValueError(f"PRQ {self.prefix}: W2-s globals for FC1 or FC2 only")
        return None if g13 is None else (g13, g2)

    def _weight_scales_2(self, layer):
        """Loaded per-expert weight scales (w13, w2) as float32 [E] each, or
        None when the checkpoint has none or all are 1; the buffers are
        dropped."""
        s13, s2 = (
            _loaded_prefill_global(getattr(layer, n), f"{self.prefix}.{n}")
            for n in ("w13_weight_scale_2", "w2_weight_scale_2")
        )
        del layer.w13_weight_scale_2, layer.w2_weight_scale_2
        if (s13 is None) != (s2 is None):
            raise ValueError(f"PRQ {self.prefix}: weight_scale_2 for FC1 or FC2 only")
        if s13 is None or s2 is None or bool((s13 == 1).all() and (s2 == 1).all()):
            return None
        return s13, s2

    def _input_scales(self, layer):
        """Loaded static input scales (w13, w2) as float32 [1] each, or None;
        the buffers are dropped."""
        s13 = _loaded_input_scale(
            layer.w13_input_scale, f"{self.prefix}.w13_input_scale"
        )
        s2 = _loaded_input_scale(layer.w2_input_scale, f"{self.prefix}.w2_input_scale")
        del layer.w13_input_scale, layer.w2_input_scale
        if (s13 is None) != (s2 is None):
            raise ValueError(
                f"PRQ {self.prefix}: static input scales for FC1 or FC2 only"
            )
        return None if s13 is None else (s13, s2)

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
        self._check_coverage(layer)
        for name in ("w13_weight_scale", "w2_weight_scale"):
            _check_scales(getattr(layer, name).data, f"{self.prefix}.{name}")
        if self.cutedsl:
            if (
                self._prefill_globals(layer) is not None
                or self._input_scales(layer) is not None
            ):
                raise ValueError(
                    f"PRQ {self.prefix}: W2-s prefill globals and static input "
                    "scales are not supported on SM100 (CuTe DSL)"
                )
            self._load_cutedsl(layer, self._weight_scales_2(layer))
            return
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
            prefill_globals=self._prefill_globals(layer),
            input_scales=self._input_scales(layer),
            weight_scales_2=self._weight_scales_2(layer),
        )
        config = get_current_vllm_config()
        self.runtime.single_request = config.scheduler_config.max_num_seqs == 1
        self.runtime.prefill_rows = _prefill_rows(config, self.graph_sizes)
        self.runtime.decode_bound = self.decode_bound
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

    def _load_cutedsl(self, layer, weight_scales_2=None):
        """SM100: the CuTe DSL kernels read the loaded seeds and scales as they
        are (views, no copy); `weight_scales_2` (w13, w2) set the per-expert
        alphas."""
        config = get_current_vllm_config()
        dp = self.moe.moe_parallel_config.dp_size
        self.runtime = prq_cutedsl.PrqCuteDslMoE(
            layer.w13_weight.data,
            layer.w13_weight_scale.data,
            layer.w2_weight.data,
            layer.w2_weight_scale.data,
            recipe=self.recipe,
            split=prq_cutedsl.RowSplit(config, dp),
            num_experts=self.moe.num_experts,
            local_expert_offset=self.expert_offset,
            top_k=self.moe.experts_per_token,
            weight_scales_2=weight_scales_2,
        )
        # FULL graphs hold decode batches of at most the decode capacity; with
        # DP their MoE call holds the gathered rows of all DP ranks.
        sizes = {
            s * m
            for s in self.graph_sizes
            if s <= self.decode_capacity
            for m in {1, dp}
        }
        if sizes:
            self.runtime.warmup(sizes, self.moe.experts_per_token)
        self.run = self.runtime
        if dp > 1:
            self.run = partial(prq_cutedsl.dp_gathered_moe, self.runtime)

    def apply(
        self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
    ):
        run = self.run if self.cutedsl else self.runtime
        return run(x, topk_weights, topk_ids)


# The loader takes routed expert weights (FusedMoE weight_loader contract).
ModelOptPrqMoEMethod.weight_loader.supports_moe_loading = True  # ty: ignore[missing-attribute]
