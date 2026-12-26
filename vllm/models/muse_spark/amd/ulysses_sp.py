# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ulysses attention for Muse Spark prefill on ROCm.

Enabled with `additional_config={"ulysses_prefill": "full"}` (default "off"). It runs
on eager steps whose residual stream is token-sharded across the TP group
(`TokenShard` in `model.py`) and replaces what that stream does around attention
and the MoE input:

* attention: every rank projects its token shard with the full (all-gathered, FP8)
  QKV-gate weight, one all-to-all hands every rank all tokens of its own heads
  (the TP layout, so KV insert and attention are unchanged), and a second
  all-to-all returns the attention output of all heads for the rank's tokens, which
  is gated locally and projected by the full O weight with no reduction;
* MoE input: the pre-expert-normed pooled rows are quantized to MXFP4 on the shard
  and gathered as FP4 bytes plus E8M0 scales instead of BF16 rows.

The all-to-all payloads (QKV to heads, attention output back to tokens) are FP8 with
one scale per token and head (`ops.fp8_a2a`), half the bytes of BF16.

On these steps the QKV-gate and O projections run as FP8 W8A8 (per-channel weights,
per-token activations) from FP8 copies of the BF16/FP16 weights. The copies stay
resident on every rank; they are built after weight loading, so the KV cache
sizing accounts for them.

With `"ulysses_prefill": "output_only"` only the output side runs Ulysses: the
normed rows are all-gathered as per-token FP8 rows and projected by the rank's own
QKV-gate shard (the TP layout, so no QKV-gate copy is kept), the O-gate is applied
to the rank's heads, and one all-to-all hands the gated heads to the full O copy on
the token shard. Only the O weight is copied.

On ROCm, `"full"` moves the exchanges of large steps to the copy engines
(`ulysses_ce`) where they are available.
"""

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from vllm import _custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group
from vllm.logger import init_logger
from vllm.platforms import current_platform

from . import fp8_dense
from .ops import fp8_a2a

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization import QuantizationConfig
    from vllm.v1.worker.gpu_worker import Worker

    from .expert_replicas import LayerExpertReplicas
    from .model import TokenShard

logger = init_logger(__name__)

_OPTION = "ulysses_prefill"
_MODES = ("off", "full", "output_only")
# Smaller steps keep RCCL: copy-engine transfers only pay for MiB-scale messages.
COPY_ENGINE_MIN_TOKENS = 4096


def _mode(vllm_config: VllmConfig) -> str:
    """The validated `additional_config` Ulysses prefill mode ("off" when unset)."""
    extra = vllm_config.additional_config
    if not isinstance(extra, dict):
        return "off"
    for key in extra:
        if key.startswith("ulysses") and key != _OPTION:
            raise ValueError(
                f"Unknown additional_config key {key!r}; the Muse Spark Ulysses "
                f"prefill key is {_OPTION!r}."
            )
    value = extra.get(_OPTION, "off")
    # Exact type: no booleans or other aliases.
    if type(value) is not str or value not in _MODES:
        raise ValueError(
            f"additional_config {_OPTION!r} must be one of "
            f"{', '.join(map(repr, _MODES))}, got {value!r}."
        )
    return value


def _enabled_option(vllm_config: VllmConfig) -> bool:
    return _mode(vllm_config) != "off"


def output_only(vllm_config: VllmConfig) -> bool:
    """Whether Ulysses runs on the attention output side only
    (`additional_config={"ulysses_prefill": "output_only"}`)."""
    return _mode(vllm_config) == "output_only"


def _eager_min_tokens(vllm_config: VllmConfig, min_tokens: int) -> int:
    """The smallest step of at least `min_tokens` tokens that runs eagerly: graph
    replays never take the Ulysses path, and piecewise graphs cover the mixed
    steps up to the largest capture size."""
    compilation = vllm_config.compilation_config
    if compilation.cudagraph_mode.has_piecewise_cudagraphs():
        largest = compilation.max_cudagraph_capture_size or 0
        min_tokens = max(min_tokens, largest + 1)
    return min_tokens


def _eager_steps_reach(vllm_config: VllmConfig, min_tokens: int) -> bool:
    """Whether a step of at least `min_tokens` tokens can run eagerly."""
    return (
        _eager_min_tokens(vllm_config, min_tokens)
        <= vllm_config.scheduler_config.max_num_batched_tokens
    )


def ulysses_prefill_enabled(
    vllm_config: VllmConfig, token_shard_min_tokens: int
) -> bool:
    """Whether the token-sharded eager steps run Ulysses
    (`additional_config={"ulysses_prefill": "full"}` or `"output_only"`).

    `token_shard_min_tokens` is the model's token-sharded stream threshold (0 when
    the stream is never sharded).
    """
    if not _enabled_option(vllm_config):
        return False
    if token_shard_min_tokens <= 0:
        logger.warning_once(
            "Muse Spark ulysses_prefill is ignored: it runs on the token-sharded "
            "residual stream, which needs VLLM_ROCM_MUSE_SP_MIN_TOKENS > 0, TP > 1 "
            "with expert parallelism or VLLM_ROCM_MUSE_MOE_REDUCE_DTYPE=bf16, only "
            "sparse MLP layers, and no PP, DP, context parallelism or "
            "sequence-parallel MoE."
        )
        return False
    if vllm_config.lora_config is not None:
        raise ValueError(
            "Muse Spark ulysses_prefill does not support LoRA: its steps project "
            "with copies of the base QKV and O weights."
        )
    if not _eager_steps_reach(vllm_config, token_shard_min_tokens):
        logger.warning_once(
            "Muse Spark ulysses_prefill is ignored: no eager step reaches "
            "VLLM_ROCM_MUSE_SP_MIN_TOKENS (%d) within max_num_batched_tokens (%d) "
            "and above the CUDA graph capture sizes.",
            token_shard_min_tokens,
            vllm_config.scheduler_config.max_num_batched_tokens,
        )
        return False
    supported = current_platform.is_rocm()
    if supported:
        from vllm.platforms.rocm import on_gfx950

        supported = on_gfx950() and rocm_aiter_ops.is_enabled()
    if not supported:
        raise ValueError(
            "Muse Spark ulysses_prefill needs a gfx950 GPU with AITER "
            "(VLLM_ROCM_USE_AITER=1)."
        )
    return True


def copy_engine_enabled(vllm_config: VllmConfig, token_shard_min_tokens: int) -> bool:
    """Whether the Ulysses steps of at least `COPY_ENGINE_MIN_TOKENS` tokens move
    their exchanges on the copy engines (`ulysses_ce`): in `"full"` mode, when an
    eager step that large fits `max_num_batched_tokens`."""
    if _mode(vllm_config) != "full":
        return False
    min_tokens = max(token_shard_min_tokens, COPY_ENGINE_MIN_TOKENS)
    return _eager_steps_reach(vllm_config, min_tokens)


def warmup(worker: "Worker") -> None:
    """Run one eager step at each step size whose MoE expert kernels the startup
    steps have not launched.

    AITER picks the experts' FlyDSL stage tiles by padded token count, and FlyDSL
    compiles a tile on its first launch, which takes seconds. The profile run only
    reaches `max_num_batched_tokens` and CUDA graph capture only the capture sizes,
    so without this the first prompt chunk of another size compiles while serving.
    """
    from .decode_moe import native_routes_token_counts
    from .model import MuseSparkModel, MuseSparkMoE

    model = next(
        (m for m in worker.get_model().modules() if isinstance(m, MuseSparkModel)),
        None,
    )
    if model is None or not model.ulysses_prefill:
        return
    config = worker.vllm_config
    first = _eager_min_tokens(config, model.token_shard_min_tokens)
    last = config.scheduler_config.max_num_batched_tokens
    num_tokens = sorted(
        {
            n
            for moe in model.modules()
            if isinstance(moe, MuseSparkMoE)
            for n in native_routes_token_counts(moe, first, last)
        }
    )
    if not num_tokens:
        return
    start = time.perf_counter()
    for n in num_tokens:
        worker.model_runner._dummy_run(num_tokens=n, skip_eplb=True, is_profile=True)
    logger.info(
        "Muse Spark Ulysses prefill: warmed up the MoE expert kernels of %s-token "
        "steps in %.1fs.",
        "/".join(map(str, num_tokens)),
        time.perf_counter() - start,
    )


_PREQUANT_ATTR = "_muse_ulysses_prequant"


def attach_prequant(
    x: torch.Tensor,
    a1: torch.Tensor,
    scale: torch.Tensor,
    *,
    local_index: torch.Tensor | None = None,
    replicas: "LayerExpertReplicas | None" = None,
) -> None:
    """Attach one pre-quantized MXFP4 row per row of `x` (FP4 `a1`, E8M0 `scale`)
    for the experts, which take it instead of quantizing `x` (`take_prequant`).
    `local_index`: the layer's `[E]` global-to-local expert map under EP;
    `replicas`: the expert replicas its routes were split over (if any)."""
    setattr(x, _PREQUANT_ATTR, (a1, scale, local_index, replicas))


# FP4 rows, E8M0 scales, the expert map and the replicas (`attach_prequant`).
_Prequant = tuple[
    torch.Tensor, torch.Tensor, "torch.Tensor | None", "LayerExpertReplicas | None"
]


def take_prequant(x: torch.Tensor) -> _Prequant | None:
    """Detach the pre-quantized rows attached to `x` (None when there are none)."""
    prequant = x.__dict__.pop(_PREQUANT_ATTR, None)
    if prequant is not None and prequant[0].shape[0] != x.shape[0]:
        raise RuntimeError(
            f"{prequant[0].shape[0]} pre-quantized MoE rows for {x.shape[0]} tokens."
        )
    return prequant


def gather_rows_fp8(
    x: torch.Tensor, shard: "TokenShard"
) -> tuple[torch.Tensor, torch.Tensor]:
    """All-gather the shard's rows as per-token FP8 rows and their scales."""
    xq, xs = quant_rows(x)
    return gather_bytes(xq, shard), shard.gather(xs)


def gather_bytes(xs: torch.Tensor, shard: "TokenShard") -> torch.Tensor:
    """All-gather a byte-typed tensor (fp4x2 / e8m0) as bf16 words, so the custom AG
    carries it.
    """
    xs = xs.contiguous()
    words = xs.view(torch.uint8).view(torch.bfloat16)
    return shard.gather(words).view(torch.uint8).view(xs.dtype)


def _group():
    return get_tp_group().device_group


def _pad(x: torch.Tensor, shard: "TokenShard") -> torch.Tensor:
    padded = shard.rows * shard.world
    if padded == x.shape[0]:
        return x
    return torch.cat([x, x.new_zeros((padded - x.shape[0], *x.shape[1:]))])


def _wide(x: torch.Tensor) -> torch.Tensor:
    """View the last dim as 8-byte words so layout copies run vectorized (generic
    byte/half strided copies are much slower).
    """
    if x.shape[-1] * x.element_size() % 8 == 0 and x.stride(-1) == 1:
        return x.view(torch.int64)
    return x


def expand_rows(x: torch.Tensor, k: int) -> torch.Tensor:
    """Repeat each row k times ([T, C] -> [T*k, C]) with wide copies."""
    w = _wide(x.contiguous())
    # contiguous(): for one row, reshape returns a stride-0 view instead of a copy.
    out = w[:, None, :].expand(w.shape[0], k, w.shape[1]).reshape(-1, w.shape[1])
    return out.contiguous().view(x.dtype)


def a2a_tokens_to_heads(
    ys: torch.Tensor, cols: int, shard: "TokenShard", head_dim: int | None = None
) -> torch.Tensor:
    """[rows, W*cols] (columns grouped by owning rank) -> [T, cols] (all tokens).
    With `head_dim`, the payload is FP8 with one scale per token and head."""
    if head_dim is not None:
        send = fp8_a2a.quant_pack(ys, shard.world, shard.rows, head_dim)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=_group())
        return fp8_a2a.dequant_unpack(
            recv.view(1, shard.world * shard.rows, -1),
            shard.num_tokens,
            cols,
            head_dim,
            ys.dtype,
        )
    view = _wide(ys.view(shard.rows, shard.world, cols))
    send = view.transpose(0, 1).contiguous().view(ys.dtype)
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=_group())
    return recv.view(shard.rows * shard.world, cols)[: shard.num_tokens]


def a2a_heads_to_tokens_packed(
    y: torch.Tensor, shard: "TokenShard", head_dim: int
) -> torch.Tensor:
    """`a2a_heads_to_tokens` with an FP8 payload, before unpacking: the received
    `[W, rows, row_bytes]` buffer (`fp8_a2a.quant_pack` layout, one group per
    source rank)."""
    send = fp8_a2a.quant_pack(y, 1, shard.rows * shard.world, head_dim)
    recv = torch.empty_like(send)
    # torch >= 2.14 requires dim 0 to split evenly across the group.
    dist.all_to_all_single(
        recv.view(shard.world, -1), send.view(shard.world, -1), group=_group()
    )
    return recv.view(shard.world, shard.rows, -1)


def a2a_heads_to_tokens(
    y: torch.Tensor, shard: "TokenShard", head_dim: int | None = None
) -> torch.Tensor:
    """[T, cols] (this rank's heads) -> [rows, W*cols] (all heads, rank order).
    With `head_dim`, the payload is FP8 with one scale per token and head."""
    cols = y.shape[1]
    if head_dim is not None:
        packed = a2a_heads_to_tokens_packed(y, shard, head_dim)
        return fp8_a2a.dequant_unpack(packed, shard.rows, cols, head_dim, y.dtype)
    send = _pad(y, shard).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=_group())
    r = _wide(recv.view(shard.world, shard.rows, cols))
    return r.transpose(0, 1).reshape(shard.rows, -1).view(y.dtype)


FP8Weight = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class UlyssesWeights:
    """One attention layer's full projection weights (all ranks' heads, rank-major)
    as per-output-channel FP8 with `[1, N]` scales. `qkv` and `gate` are None when
    only the output side runs Ulysses, or when `qkv_gate` holds both as the
    rank-major concatenation of the fused `[q|k|v|o-gate]` shards."""

    qkv: FP8Weight | None
    gate: FP8Weight | None
    o: FP8Weight
    qkv_gate: FP8Weight | None = None

    @property
    def output_only(self) -> bool:
        return self.qkv is None and self.qkv_gate is None

    @property
    def tensors(self) -> tuple[torch.Tensor, ...]:
        parts = (self.qkv, self.gate, self.qkv_gate, self.o)
        return tuple(t for part in parts if part is not None for t in part)

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)

    def refill(self, new: "UlyssesWeights") -> None:
        """Copy `new` into these tensors, so they keep their storage."""
        for held, t in zip(self.tensors, new.tensors, strict=True):
            held.copy_(t)


def _all_gather_weight(layer: torch.nn.Module) -> list[torch.Tensor]:
    local = layer.weight
    if local.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            "Muse Spark ulysses_prefill needs BF16 or FP16 attention weights, got "
            f"{local.dtype} for {type(layer).__name__}."
        )
    local = local.data.contiguous()
    parts = [
        torch.empty_like(local) for _ in range(get_tensor_model_parallel_world_size())
    ]
    dist.all_gather(parts, local, group=_group())
    return parts


def _quant_weight(full: torch.Tensor) -> FP8Weight:
    weight, scale = ops.scaled_fp8_quant(full, use_per_token_if_dynamic=True)
    return weight, scale.view(1, -1)


def _rows(parts: list[torch.Tensor], rows: slice) -> torch.Tensor:
    return torch.cat([p[rows] for p in parts])


def build_weights(
    qkv_proj: torch.nn.Module,
    o_proj: torch.nn.Module,
    q: int,
    kv: int,
    output_only: bool = False,
    alias: bool = False,
    ring_order: bool = False,
) -> UlyssesWeights:
    """The full FP8 weights of the TP-sharded fused `[q|k|v|o-gate]` (`q`, `kv`:
    this rank's sizes) and O projections; only O with `output_only`.

    An FP8 `qkv_proj` gives the fused copy (`qkv_gate`), and with `alias` its own
    weight becomes the view of its rows in that copy, so they are stored once.
    With `ring_order` (`ulysses_ce`) the QKV and O-gate copies are separate and the
    ranks' QKV row blocks are stored in ring order from the next rank."""
    if output_only:
        o = torch.cat(_all_gather_weight(o_proj), dim=1)
        torch.accelerator.empty_cache()
        return UlyssesWeights(None, None, _quant_weight(o))
    qkv_rows, gate_rows = slice(0, q + 2 * kv), slice(q + 2 * kv, 2 * q + 2 * kv)
    fp8 = fp8_dense.is_fp8(qkv_proj)
    if fp8:
        # Rows are quantized independently, so the gathered FP8 rows and scales
        # equal quantizing the gathered BF16 weight.
        weights, scales = fp8_dense.full_weight_parts(
            qkv_proj, _group(), get_tensor_model_parallel_world_size()
        )
        if not ring_order:
            fused = torch.cat(weights), torch.cat(scales).view(1, -1)
            del weights, scales
            if alias:
                rank = get_tp_group().rank_in_group
                fp8_dense.alias_weight_rows(qkv_proj, fused[0], rank)
            o = torch.cat(_all_gather_weight(o_proj), dim=1)
            torch.accelerator.empty_cache()
            return UlyssesWeights(None, None, _quant_weight(o), qkv_gate=fused)
        qkv, gate = (
            (_rows(weights, rows), _rows(scales, rows).view(1, -1))
            for rows in (qkv_rows, gate_rows)
        )
        del weights, scales
    else:
        parts = _all_gather_weight(qkv_proj)
        qkv, gate = _rows(parts, qkv_rows), _rows(parts, gate_rows)
        del parts
    o = torch.cat(_all_gather_weight(o_proj), dim=1)
    # Release the cached blocks so the resident copies get blocks of their own size.
    torch.accelerator.empty_cache()
    if not fp8:
        qkv, gate = _quant_weight(qkv), _quant_weight(gate)
    if ring_order:
        qkv = _ring_order(qkv)
    return UlyssesWeights(qkv, gate, _quant_weight(o))


def _ring_order(w: FP8Weight) -> FP8Weight:
    """`w` with its rank-major row blocks in ring order from the next rank (this
    rank's block last)."""
    world = get_tensor_model_parallel_world_size()
    shift = (get_tp_group().rank_in_group + 1) % world * (w[0].shape[0] // world)
    # torch.roll has no FP8 kernel: roll the bytes.
    weight = torch.roll(w[0].view(torch.uint8), -shift, dims=0).view(w[0].dtype)
    return weight, torch.roll(w[1], -shift, dims=1).contiguous()


def require_bf16_o_proj(
    o_proj: torch.nn.Module, quant_config: "QuantizationConfig | None"
) -> None:
    """Refuse online quantization of `o_proj`: the Ulysses prefill builds its own
    FP8 copy from the BF16 weight."""
    if fp8_dense.online_target(o_proj, quant_config):
        raise ValueError(
            f"Muse Spark ulysses_prefill needs a BF16 {o_proj.prefix}; add "
            '"*o_proj" to quantization_config.ignore.'
        )


def quant_rows(x: torch.Tensor) -> FP8Weight:
    """Per-token dynamic FP8 quantization of `x` (aiter)."""
    return rocm_aiter_ops.per_token_quant(x.contiguous(), current_platform.fp8_dtype())


def gemm(xq: FP8Weight, w: FP8Weight, out_dtype: torch.dtype) -> torch.Tensor:
    """FP8 GEMM of the `quant_rows` output `xq` with `w` (hipBLASLt's row-wise
    scaled GEMM)."""
    return torch._scaled_mm(
        xq[0],
        w[0].t(),
        scale_a=xq[1].view(-1, 1),
        scale_b=w[1].view(1, -1),
        out_dtype=out_dtype,
    )
