# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark decode monokernel: layers 1-60 of a verify step as FlyDSL launches.

See README.md. Every rank must take the same path (the kernel waits on its
peers), so the decision uses only rank-invariant data: the static deployment
checked at attach, the batch shape and the attention metadata counts.
"""

import dataclasses
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import torch
from torch import nn

from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.models.muse_spark.common.layers import (
    MuseSparkNormPreservingResidualConnection,
    MuseSparkRMSNormWithInputScale,
    norm_then_gated_residual,
)

from .. import fp8_dense
from ..muse_moe_runner import MuseSparkQuarkOCPMXFusedMoE
from .peer import PeerBuffer

logger = init_logger(__name__)

FIRST_LAYER = 1
LAST_LAYER = 60
ROWS_PER_REQUEST = 8
K3_ROWS = (8, 16)
K5_ROWS = (32, 64, 96, 128)
WORLD_SIZE = 8
NUM_CUS = 256
KV_BLOCK_SIZE = 16
# The dtype of `fp8_per_channel` qkv / pooler / unpooler weights the launches
# read W8A16 (with their fp32 row scales).
FP8_DENSE_DTYPE = torch.float8_e4m3fn
# Attention types whose verify attention runs inside the launch, per build.
# Other builds and layer 1 run vLLM's attention op.
FUSED_ATTENTION = {8: ("swa", "full"), 16: ("swa", "full"), 32: ("swa", "full")}
SLIDING_WINDOW = (2047, 0)
# Other launches' health checks (the DSpark drafter's), run by poll_health.
_HEALTH_CHECKS: dict[int, Callable[[bool], None]] = {}


def register_health_check(key: int, check: Callable[[bool], None]) -> None:
    _HEALTH_CHECKS[key] = check


class HealthWords:
    """The health words of a set of builds, one row each: word 0 is set when
    a launch timed out waiting for a peer rank, then one 8-word record per
    CTA. The kernels keep running on stale peer data after a timeout, so
    `poll` runs every step: it checks the last asynchronous copy that has
    landed and starts the next one.
    """

    def __init__(
        self, name: str, rank: int, words: dict[int, int], device: torch.device
    ) -> None:
        self.name, self.rank = name, rank
        self.words = torch.zeros(
            len(words), max(words.values()), dtype=torch.int32, device=device
        )
        self.rows = {b: self.words[j, :n] for j, (b, n) in enumerate(words.items())}
        self._host = torch.zeros_like(self.words, device="cpu").pin_memory()
        # Word 0 of every row, checked with one host op per poll.
        self._flags = self._host.numpy()[:, 0]
        self._event = torch.cuda.Event()
        self._pending = False

    def _copy(self) -> None:
        self._host.copy_(self.words, non_blocking=True)
        self._event.record()
        self._pending = True

    def poll(self, wait: bool = False) -> None:
        """Raise if a launch timed out; `wait`: check the launches so far."""
        if wait:
            self._copy()
            self._event.synchronize()
        if self._pending and self._event.query():
            self._pending = False
            if self._flags.any():
                for b, host in zip(self.rows, self._host):
                    if int(host[0]) != 0:
                        records = host[8:].view(-1, 8)
                        stuck = records[records[:, 0] != 0][:8].tolist()
                        raise RuntimeError(
                            f"{self.name}: rank {self.rank}, S={b}: a launch "
                            f"timed out waiting for a peer rank {stuck}"
                        )
        if not self._pending:
            self._copy()


BF16_KV_DTYPES = ("auto", "bfloat16")
FP8_KV_DTYPES = ("fp8", "fp8_e4m3")

# The model shape the K3 build is specialized for.
KERNEL_CONFIG: dict[str, float] = {
    "hidden_size": 8192,
    "moe_hidden_size": 4096,
    "moe_intermediate_size": 4096,
    "num_local_experts": 256,
    "num_experts_per_tok": 8,
    "head_dim": 64,
    "num_attention_heads": 128,
    "num_key_value_heads": 16,
    "num_hidden_layers": 62,
    "routed_scaling_factor": 1.0,
    "rms_norm_eps": 1e-5,
    "post_norm_eps": 1e-8,
    "residual_gate_temperature": 0.3,
}


@dataclass(frozen=True, slots=True)
class MonoDims:
    """Per-rank tensor sizes of a TP = EP rank."""

    world_size: int
    hidden_size: int
    pooled_size: int
    intermediate_size: int
    num_experts: int
    num_heads: int
    num_kv_heads: int
    head_dim: int

    @classmethod
    def from_config(cls, config: Any, world_size: int) -> "MonoDims":
        return cls(
            world_size=world_size,
            hidden_size=config.hidden_size,
            pooled_size=config.moe_hidden_size,
            intermediate_size=config.moe_intermediate_size,
            num_experts=config.num_local_experts,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
        )

    @property
    def local_experts(self) -> int:
        return self.num_experts // self.world_size

    @property
    def local_kv_heads(self) -> int:
        return self.num_kv_heads // self.world_size

    @property
    def q_rows(self) -> int:
        return self.num_heads // self.world_size * self.head_dim

    @property
    def kv_rows(self) -> int:
        return self.local_kv_heads * self.head_dim

    @property
    def qkvg_rows(self) -> int:
        return 2 * self.q_rows + 2 * self.kv_rows

    def expert_shapes(self) -> dict[str, tuple[int, ...]]:
        """MXFP4 expert tensors of the local experts, as uint8."""
        e, h, i = self.local_experts, self.pooled_size, self.intermediate_size
        return {
            "w13_weight": (e, 2 * i, h // 2),
            "w13_weight_scale": (e, 2 * i, h // 32),
            "w2_weight": (e, h, i // 2),
            "w2_weight_scale": (e, h, i // 32),
        }


def bucket_of(rows: int) -> int | None:
    """The kernel build that serves `rows` (padded up); None = stock."""
    if rows <= 0 or rows % ROWS_PER_REQUEST:
        return None
    if rows in K3_ROWS:
        return rows
    return next((s for s in K5_ROWS if rows <= s), None)


@dataclass
class LayerWeights:
    """Views of vLLM's parameters (and small norm copies) for layer i's launches."""

    w_o: torch.Tensor
    alpha_a: torch.Tensor
    beta_a: torch.Tensor
    w_pffn: torch.Tensor
    w_r: torch.Tensor
    bias: torch.Tensor
    w_pre: torch.Tensor
    w_pren: torch.Tensor
    w13: torch.Tensor
    w13s: torch.Tensor
    w2: torch.Tensor
    w2s: torch.Tensor
    w_post: torch.Tensor
    w_pp: torch.Tensor
    w_pff: torch.Tensor
    alpha: torch.Tensor
    beta: torch.Tensor
    w_in: torch.Tensor
    w_qkvg: torch.Tensor
    next_rope: bool
    # fp32 row scales of e4m3 pooler / unpooler / qkvg rows (fp8_per_channel);
    # None for bf16 weights
    w_pre_s: torch.Tensor | None = None
    w_pp_s: torch.Tensor | None = None
    w_qkvg_s: torch.Tensor | None = None
    # EP ring1: copies of rank r + 1's w13, w13s, w2, w2s (read by K3 only)
    ring1: tuple[torch.Tensor, ...] | None = None

    @property
    def fp8(self) -> bool:
        return self.w_qkvg_s is not None

    def __post_init__(self) -> None:
        def ptrs(names: str) -> tuple[int, ...]:
            return tuple(getattr(self, n).data_ptr() for n in names.split())

        # HA (and K3): attention boundary, router and pre-expert projection;
        # HM: the local experts; HB: post-expert projection, FFN boundary and
        # the next QKV. Without ring1 copies, the replica arguments are the own
        # experts.
        self.ha = ptrs("w_o alpha_a beta_a w_pffn w_r bias w_pre w_pren")
        self.hm = ptrs("w13 w13s w2 w2s w_post")
        self.hb = ptrs("w_pp w_pff alpha beta w_in w_qkvg")
        self.replicas = ptrs("w13 w13s w2 w2s w13")
        if self.ring1 is not None:
            rep = tuple(t.data_ptr() for t in self.ring1)
            self.replicas = (*rep, rep[0])
        # The row scales (read by fp8 builds only).
        self.scales = ptrs("w_pre_s w_pp_s w_qkvg_s") if self.fp8 else (0, 0, 0)


def ring1_exchange(
    weights: dict[int, LayerWeights],
    group: Any,
    prev: dict[int, LayerWeights] | None = None,
) -> dict[int, LayerWeights]:
    """Give every layer's weights a copy of rank r + 1's experts (w13, w13s, w2,
    w2s in the kernel layout). A refresh receives into `prev`'s copies. Collective
    over the TP `GroupCoordinator` (send to r - 1, receive from r + 1)."""
    import torch.distributed as dist

    w, me = group.world_size, group.rank_in_group
    src, dst = group.ranks[(me + 1) % w], group.ranks[(me - 1) % w]
    out = {}
    for i, lw in weights.items():
        own = [lw.w13, lw.w13s, lw.w2, lw.w2s]
        old = prev[i].ring1 if prev is not None and i in prev else None
        if old is not None and [t.shape for t in old] == [t.shape for t in own]:
            rep = list(old)
        else:
            rep = [torch.empty_like(t) for t in own]
        ops = [
            dist.P2POp(dist.isend, t.contiguous(), dst, group.device_group) for t in own
        ]
        ops += [dist.P2POp(dist.irecv, t, src, group.device_group) for t in rep]
        for req in dist.batch_isend_irecv(ops):
            req.wait()
        out[i] = dataclasses.replace(lw, ring1=tuple(rep))
    torch.accelerator.synchronize()
    return out


def ring1_shared(
    layers: Sequence[nn.Module], weights: dict[int, LayerWeights]
) -> dict[int, LayerWeights] | None:
    """Every layer's weights with ring1 views of the regular path's copies (the
    "ring1" expert replica placement: each expert tensor's `[local + local]`
    storage holds rank r + 1's whole tensor after the own experts, in its slot
    order, so the same bytes `ring1_exchange` would receive). None unless every
    layer has them and the own halves of those storages are the tensors the
    kernels read."""
    out = {}
    for i, lw in weights.items():
        rep = getattr(layers[i].feed_forward, "expert_replicas", None)
        if rep is None or not rep.ring1:
            return None
        views = []
        # storages: w13, w2, w13 scales, w2 scales. The kernels' tensors are byte
        # views of the parameters, whose dtype (e.g. FP4 / E8M0) may differ, so
        # the comparison is by bytes.
        for t, st in zip((lw.w13, lw.w2, lw.w13s, lw.w2s), rep.storages):
            n = t.numel() * t.element_size()
            if (
                not t.is_contiguous()
                or not st.is_contiguous()
                or st.data_ptr() != t.data_ptr()
                or st.numel() * st.element_size() != 2 * n
            ):
                return None
            half = st.view(torch.uint8).reshape(-1)[n:]
            views.append(half.view(t.dtype).view(t.shape))
        w13, w2, w13s, w2s = views
        out[i] = dataclasses.replace(lw, ring1=(w13, w13s, w2, w2s))
    return out


def effective_norm_weight(norm: nn.Module) -> torch.Tensor:
    """The bf16 multiplier the kernel applies: `weight (+ gain_center)`."""
    weight = norm.weight.detach().float()
    if norm.zero_centered_gamma:
        weight = weight + norm.gain_center
    return weight.to(torch.bfloat16).contiguous()


def _routed_experts(layer: nn.Module) -> nn.Module | None:
    experts = getattr(layer.feed_forward, "experts", None)
    return getattr(experts, "routed_experts", None)


def _rows(t: torch.Tensor, rank: int, n: int) -> torch.Tensor:
    return t.detach()[rank * n : (rank + 1) * n]


def _scale_rows(lin: nn.Module, rank: int, n: int | None) -> torch.Tensor | None:
    """The fp32 row scales of an e4m3 linear (this rank's n rows, or all); None
    for bf16."""
    if not fp8_dense.is_fp8(lin):
        return None
    scale = lin.weight_scale.detach().view(-1)
    return scale if n is None else scale[rank * n : (rank + 1) * n]


def dense_fp8(model: nn.Module) -> bool:
    """Whether the launches read e4m3 qkv / pooler / unpooler weights
    (`fp8_per_channel`); `layer_refusals` checks that every layer agrees."""
    return fp8_dense.is_fp8(model.layers[FIRST_LAYER].self_attn.qkv_proj)


def collect_layer_weights(
    layers: Sequence[nn.Module], i: int, rank: int, dims: MonoDims
) -> LayerWeights:
    """Layer i's kernel weights from decoder layers `i` and `i + 1`; no copy."""
    layer, nxt = layers[i], layers[i + 1]
    moe = layer.feed_forward
    experts = _routed_experts(layer)
    assert experts is not None
    w = dims.world_size
    return LayerWeights(
        w_o=layer.self_attn.o_proj.weight.detach(),
        alpha_a=layer.add_attn.alpha,
        beta_a=layer.add_attn.beta,
        w_pffn=effective_norm_weight(layer.pre_ffn_norm),
        w_r=_rows(moe.router.weight, rank, dims.num_experts // w),
        bias=moe.expert_bias,
        w_pre=_rows(fp8_dense.nk_weight(moe.pooler), rank, dims.pooled_size // w),
        w_pren=effective_norm_weight(moe.pre_expert_norm),
        w13=experts.w13_weight.detach().view(torch.uint8),
        w13s=experts.w13_weight_scale.detach().view(torch.uint8),
        w2=experts.w2_weight.detach().view(torch.uint8),
        w2s=experts.w2_weight_scale.detach().view(torch.uint8),
        w_post=effective_norm_weight(moe.post_expert_norm),
        w_pp=_rows(fp8_dense.nk_weight(moe.unpooler), rank, dims.hidden_size // w),
        w_pff=effective_norm_weight(layer.post_ffn_norm),
        alpha=layer.add_ffn.alpha,
        beta=layer.add_ffn.beta,
        w_in=effective_norm_weight(nxt.self_attn.pre_qkv_proj_norm),
        w_qkvg=fp8_dense.nk_weight(nxt.self_attn.qkv_proj).detach(),
        next_rope=nxt.self_attn.rotary_emb is not None,
        w_pre_s=_scale_rows(moe.pooler, rank, dims.pooled_size // w),
        w_pp_s=_scale_rows(moe.unpooler, rank, dims.hidden_size // w),
        w_qkvg_s=_scale_rows(nxt.self_attn.qkv_proj, rank, None),
    )


def config_refusals(config: Any) -> list[str]:
    reasons = []
    for name, want in KERNEL_CONFIG.items():
        got = getattr(config, name, None)
        if not isinstance(got, (int, float)) or abs(got - want) > 1e-12 * max(
            1.0, abs(want)
        ):
            reasons.append(f"config.{name}={got} (kernel: {want})")
    return reasons


# KV connectors known to move whole blocks between steps (scheduler metadata
# and the worker's step-level loads and saves) without per-layer hooks: the
# kernels run the attention of layers 1-60 themselves, so `wait_for_layer_load`
# and `save_kv_layer` are never called for them.
STEP_LEVEL_KV_CONNECTORS = frozenset(
    ("OffloadingConnector", "SimpleCPUOffloadConnector", "UMBPStoreConnector")
)


def kv_connector_refusal(kv_transfer: Any) -> str | None:
    """Why the kernels cannot run beside the configured KV connector (also the
    one `--kv-offloading-size` configures), alone or in a MultiConnector; None
    when they can."""
    if kv_transfer is None or kv_transfer.kv_connector is None:
        return None
    children = kv_transfer.kv_connector_extra_config.get("connectors", [])
    paths = [kv_transfer.kv_connector_module_path]
    if kv_transfer.kv_connector == "MultiConnector":
        paths += [c.get("kv_connector_module_path") for c in children]
    names = kv_transfer.connector_names()
    unknown = [n for n in names if n not in STEP_LEVEL_KV_CONNECTORS]
    if names and not unknown and all(p is None for p in paths):
        return None
    return (
        f"KV connector {'+'.join(unknown or names or [kv_transfer.kv_connector])} "
        "(not known to run without per-layer KV hooks)"
    )


def deployment_refusals(
    vllm_config: Any, tp_rank: int, tp_size: int, moe_parallel: Any
) -> list[str]:
    """Parallel layout and server features the monokernel does not support."""
    reasons = []
    parallel = vllm_config.parallel_config
    if tp_size != WORLD_SIZE:
        reasons.append(f"tensor_parallel_size={tp_size} (kernel: {WORLD_SIZE})")
    for name in (
        "pipeline_parallel_size",
        "data_parallel_size",
        "decode_context_parallel_size",
        "prefill_context_parallel_size",
    ):
        if getattr(parallel, name, 1) != 1:
            reasons.append(f"{name}={getattr(parallel, name)}")
    if not parallel.enable_expert_parallel:
        reasons.append("expert parallelism off (needs --enable-expert-parallel)")
    if parallel.enable_eplb:
        reasons.append("EPLB on")
    if parallel.expert_placement_strategy != "linear":
        reasons.append(f"expert placement {parallel.expert_placement_strategy}")
    if moe_parallel is None or not moe_parallel.use_ep:
        reasons.append("MoE layers not expert parallel")
    elif moe_parallel.ep_size != tp_size or moe_parallel.ep_rank != tp_rank:
        reasons.append(
            f"EP rank {moe_parallel.ep_rank}/{moe_parallel.ep_size} "
            f"!= TP rank {tp_rank}/{tp_size}"
        )
    spec = vllm_config.speculative_config
    if spec is None or spec.num_speculative_tokens != ROWS_PER_REQUEST - 1:
        reasons.append(
            f"needs speculative decoding with {ROWS_PER_REQUEST - 1} draft tokens"
        )
    if vllm_config.lora_config is not None:
        reasons.append("LoRA on")
    if vllm_config.model_config.enable_sleep_mode:
        reasons.append("sleep mode on")
    if vllm_config.weight_transfer_config is not None:
        reasons.append("weight transfer on")
    if (reason := kv_connector_refusal(vllm_config.kv_transfer_config)) is not None:
        reasons.append(reason)
    cache = vllm_config.cache_config
    if cache.block_size != KV_BLOCK_SIZE:
        reasons.append(f"block_size={cache.block_size} (kernel: {KV_BLOCK_SIZE})")
    if cache.cache_dtype not in BF16_KV_DTYPES + FP8_KV_DTYPES:
        reasons.append(f"kv_cache_dtype={cache.cache_dtype} (kernel: bf16, fp8_e4m3)")
    if vllm_config.model_config.dtype != torch.bfloat16:
        reasons.append(f"model dtype {vllm_config.model_config.dtype}")
    return reasons


def _shape(t: torch.Tensor | None) -> tuple[int, ...] | None:
    return None if t is None else tuple(t.shape)


def layer_refusals(model: nn.Module, dims: MonoDims) -> list[str]:
    """Module and tensor guards for layers FIRST_LAYER .. LAST_LAYER + 1."""
    reasons: list[str] = []
    if getattr(model, "residual_dtype", None) != torch.float32:
        reasons.append("residual dtype not fp32")
    if not getattr(model, "fuse_across_layers", False):
        reasons.append("layer fusion off")
    layers = model.layers
    if len(layers) != LAST_LAYER + 2:
        return reasons + [f"{len(layers)} layers"]
    bad = reasons.append
    h, p = dims.hidden_size, dims.pooled_size

    # qkv_proj / pooler / unpooler: all bf16, or all e4m3 with fp32 row scales
    # (fp8_per_channel) on every layer: one build set serves every layer.
    fp8 = dense_fp8(model)

    def check_bf16(i: int, name: str, w: torch.Tensor, shape: tuple) -> None:
        if _shape(w) != shape or w.dtype != torch.bfloat16 or not w.is_contiguous():
            bad(f"layer {i}: {name} {_shape(w)} {w.dtype}")

    def check_dense(i: int, name: str, lin: nn.Module, shape: tuple) -> None:
        w = fp8_dense.nk_weight(lin)
        if not fp8:
            check_bf16(i, name, w, shape)
            return
        scale = getattr(lin, "weight_scale", None)
        if (
            _shape(w) != shape
            or w.dtype != FP8_DENSE_DTYPE
            or not w.is_contiguous()
            or scale is None
            or scale.dtype != torch.float32
            or scale.numel() != shape[0]
            or not scale.is_contiguous()
        ):
            bad(
                f"layer {i}: {name} {_shape(w)} {w.dtype} scale {_shape(scale)} "
                f"{getattr(scale, 'dtype', None)} (FP8 dense needs qkv_proj, "
                "pooler and unpooler in e4m3 with fp32 row scales on every layer)"
            )

    for i in range(FIRST_LAYER, LAST_LAYER + 2):
        layer, attn = layers[i], layers[i].self_attn
        if not (
            attn.use_qk_norm
            and attn.use_o_norm
            and attn.use_o_gate
            and attn.fuse_o_norm_gate
            and attn.fused_qk_norm_rope_kv_insert
        ) or getattr(attn, "use_attn_temperature_tuning", False):
            bad(f"layer {i}: attention options (needs the fused KV insert)")
        backend = getattr(getattr(attn.attn, "attn_backend", None), "__name__", None)
        if backend != "AiterFlashAttentionBackend":
            bad(f"layer {i}: attention backend {backend}")
        check_dense(i, "qkv_proj", attn.qkv_proj, (dims.qkvg_rows, h))
        rope = attn.rotary_emb
        if rope is not None and (
            rope.cos_sin_cache.dtype != torch.float32
            or rope.cos_sin_cache.shape[-1] != dims.head_dim
            or rope.rotary_dim != dims.head_dim
            or rope.is_neox_style
        ):
            bad(f"layer {i}: RoPE cache {_shape(rope.cos_sin_cache)}")
        if not layer.self_attn.pre_qkv_proj_norm.has_weight:
            bad(f"layer {i}: weightless pre_qkv_proj_norm")
        for name in ("_k_scale", "_v_scale"):
            scale = getattr(attn.attn, name, None)
            if scale is None or scale.dtype != torch.float32 or scale.numel() != 1:
                bad(f"layer {i}: {name} {_shape(scale)}")
        if i > LAST_LAYER:
            continue
        check_bf16(i, "o_proj", attn.o_proj.weight, (h, dims.q_rows))
        for name in ("add_attn", "add_ffn"):
            conn = getattr(layer, name)
            if not isinstance(
                conn, MuseSparkNormPreservingResidualConnection
            ) or not getattr(conn, "_coefficients_ready", False):
                bad(f"layer {i}: {name} coefficients not materialized")
        if layer.post_attn_norm.has_weight:
            bad(f"layer {i}: post_attn_norm has a weight")
        if not isinstance(layer.post_ffn_norm, MuseSparkRMSNormWithInputScale):
            bad(f"layer {i}: post_ffn_norm type")
        if not getattr(layer, "is_moe_layer", False):
            bad(f"layer {i}: dense FFN")
            continue
        moe = layer.feed_forward
        r = moe.router.weight
        if _shape(r) != (dims.num_experts, h) or r.dtype != torch.float32:
            bad(f"layer {i}: router {_shape(r)} {r.dtype}")
        if moe.router_output_multiplier is not None and not getattr(
            moe, "_router_multiplier_folded", False
        ):
            bad(f"layer {i}: router multiplier not folded")
        check_dense(i, "pooler", moe.pooler, (p, h))
        check_dense(i, "unpooler", moe.unpooler, (h, p))
        experts = _routed_experts(layer)
        if experts is None or not isinstance(
            getattr(experts, "quant_method", None), MuseSparkQuarkOCPMXFusedMoE
        ):
            bad(f"layer {i}: experts not MXFP4 W4A4")
            continue
        for name, want in dims.expert_shapes().items():
            t = getattr(experts, name)
            if _shape(t) != want or t.element_size() != 1 or not t.is_contiguous():
                bad(f"layer {i}: {name} {_shape(t)} {t.dtype}")
        if not (
            getattr(experts.w13_weight, "is_shuffled", False)
            and getattr(experts.w2_weight, "is_shuffled", False)
        ):
            bad(f"layer {i}: expert weights not shuffled")
        for e_n in (2 * dims.intermediate_size, dims.pooled_size):
            if dims.local_experts * e_n % 256:
                bad(f"layer {i}: padded scale shuffle ({dims.local_experts} x {e_n})")
    return reasons


def kv_cache_refusal(kv_cache: torch.Tensor, kv_heads: int, kv_fp8: bool) -> str | None:
    """K3 writes LBHNC pages `[block][kv head][16 tokens][K | V]`: bf16, or
    e4m3 (uint8 storage) with `kv_fp8`."""
    if kv_cache.numel() == 0:
        return "kv:unbound"
    dtypes = (torch.uint8, torch.float8_e4m3fn) if kv_fp8 else (torch.bfloat16,)
    if kv_cache.dtype not in dtypes:
        return f"kv:{kv_cache.dtype}"
    want_shape = (kv_heads, KV_BLOCK_SIZE, 2 * 64)
    if tuple(kv_cache.shape[1:]) != want_shape:
        return f"kv:shape{tuple(kv_cache.shape)}"
    if tuple(kv_cache.stride()[1:]) != (KV_BLOCK_SIZE * 128, 128, 1):
        return f"kv:stride{tuple(kv_cache.stride())}"
    return None


def attention_type(layer: nn.Module) -> str | None:
    """`"swa"` / `"full"` when the fused attention can run layer's
    attention (vLLM's `sliding_window` (2047, 0) or none); else None."""
    window = getattr(
        getattr(layer.self_attn.attn, "impl", None), "sliding_window", None
    )
    if window == SLIDING_WINDOW:
        return "swa"
    if window in (None, (-1, -1)):
        return "full"
    return None


def fused_attention_layers(
    layers: Sequence[nn.Module], max_model_len: int, max_keys: int
) -> dict[int, str]:
    """Layers whose attention the launches can fuse: `{i: type}`.

    Empty when a request may hold more keys than a build stages block ids for.
    """
    if max_model_len > max_keys:
        return {}
    fused = {}
    for i in range(FIRST_LAYER + 1, LAST_LAYER + 1):
        kind = attention_type(layers[i])
        if kind is not None:
            fused[i] = kind
    return fused


def batch_refusal(
    num_tokens: int, forward_context: Any, layer_names: Sequence[str]
) -> str | None:
    """Why this step runs stock, from rank-invariant data only; None = mono.

    Reads the attention metadata of the kernels' layers (`layer_names`) only:
    the dict also holds the draft model's layers.
    """
    if bucket_of(num_tokens) is None:
        return f"rows:{num_tokens}"
    mode = forward_context.cudagraph_runtime_mode
    if mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL):
        return f"cudagraph:{mode.name}"
    metadata = forward_context.attn_metadata
    if not isinstance(metadata, dict) or not metadata:
        return "attn-metadata"
    seen: set[int] = set()
    for name in layer_names:
        md = metadata.get(name)
        if md is None:
            return "attn-metadata"
        if id(md) in seen:
            continue
        seen.add(id(md))
        decode = getattr(md, "decode_metadata", None)
        if (
            getattr(md, "num_prefills", None) != 0
            or getattr(md, "num_extends", None) != 0
            or decode is None
        ):
            return "not-decode"
        if decode.max_query_len != ROWS_PER_REQUEST:
            return f"query-len:{decode.max_query_len}"
        if md.num_decodes * ROWS_PER_REQUEST != num_tokens:
            return f"width:{num_tokens}/{md.num_decodes}"
    return None


@dataclass(frozen=True, slots=True)
class MonoKernels:
    """The FlyDSL kernel modules (`kernels.k3`, `k5`, `k5m`, `attn_frag`)."""

    k3: ModuleType
    k5: ModuleType
    k5m: ModuleType
    attn_frag: ModuleType


class _FusedAttention:
    """The fused attention of one build: its output, scratch and descriptor
    tables (`kernels/attn_frag.py`; row i = layer i).

    The rows hold pointers and counts only (q, KV cache, block table,
    seq_lens, output, request count, scale, next SWA layer). Tables are keyed
    by their rows, so the rows are written once and never change after a CUDA
    graph captured a launch that reads them. The geometry records behind the
    rows start as zeros; K3's SWA launches write and read them every step.
    """

    def __init__(
        self,
        attn_frag: ModuleType,
        layers: dict[int, str],
        scales: dict[int, float],
        rows: int,
        dims: MonoDims,
        device: torch.device,
    ) -> None:
        self.af = attn_frag
        self.layers = layers
        self.scales = scales
        self.out = torch.zeros(rows, dims.q_rows, dtype=torch.bfloat16, device=device)
        self.part = torch.zeros(
            attn_frag.part_bytes() // 4, dtype=torch.int32, device=device
        )
        self.words = attn_frag.TABLE_ROWS * attn_frag.DESC_WORDS
        self.device = device
        self.tables: dict[tuple, torch.Tensor] = {}
        # Pinned sources of the table copies captured in CUDA graphs: a pinned
        # allocation is not allowed while a stream captures.
        self._pinned = [
            torch.zeros(self.words, dtype=torch.int64, pin_memory=True)
            for _ in range(8)
        ]
        self._keep: list[torch.Tensor] = []

    def table(
        self, layers: Sequence[nn.Module], q_of: Any, num_reqs: int
    ) -> torch.Tensor:
        """The descriptor table of this step; `q_of(i)` = layer i's q."""
        rows = {}
        # next_layer = the next SWA layer with the same block table and
        # seq_lens. Last layer first, so it always runs later. The geometry
        # records depend on both (kernels/attn_frag.py).
        later: dict[tuple[int, int], int] = {}
        for i in sorted(self.layers, reverse=True):
            md, attn, kv_cache, _ = get_attention_context(
                layers[i].self_attn.attn.layer_name
            )
            next_layer = -1
            if self.layers[i] == "swa":
                group = (md.block_table.data_ptr(), md.seq_lens.data_ptr())
                next_layer = later.get(group, -1)
                later[group] = i
            rows[i] = self.af.vllm_desc(
                q_of(i),
                kv_cache,
                md.block_table,
                md.seq_lens,
                self.out,
                self.part,
                num_reqs,
                self.scales[i],
                attn._k_scale,
                attn._v_scale,
                next_layer,
            )
        key = tuple((i, *w) for i, w in rows.items())
        table = self.tables.get(key)
        if table is not None:
            return table
        # The copy's source is pinned and kept alive, so the copy does not
        # block the host, whether captured or run eagerly.
        if torch.cuda.is_current_stream_capturing():
            if not self._pinned:
                raise RuntimeError(
                    "Muse Spark monokernel: more fused-attention tables than "
                    "pinned buffers"
                )
            host = self._pinned.pop()
        else:
            host = torch.zeros(self.words, dtype=torch.int64, pin_memory=True)
        n = self.af.DESC_WORDS
        for i, w in rows.items():
            host[i * n : (i + 1) * n] = torch.tensor(w, dtype=torch.int64)
        self._keep.append(host)
        table = torch.zeros(
            self.af.table_words(), dtype=torch.int64, device=self.device
        )
        table[: self.words].copy_(host, non_blocking=True)
        self.tables[key] = table
        return table

    def row(self, table: torch.Tensor, i: int) -> int:
        return table.data_ptr() + i * self.af.DESC_WORDS * table.element_size()


class _Bucket:
    """Launchers and persistent buffers of one kernel build (row count)."""

    q: list[torch.Tensor]

    def __init__(
        self,
        kernel: ModuleType,
        peer_bytes: int,
        dims: MonoDims,
        device: torch.device,
        group: Any,
        health: torch.Tensor,
    ) -> None:
        self.dims = dims
        self.peers = PeerBuffer(peer_bytes + 256, group)
        self.epoch = torch.zeros(4, dtype=torch.int32, device=device)
        self.health = health
        self.timeline = torch.zeros(
            kernel.BLOCKS * kernel.TL_POINTS, dtype=torch.int64, device=device
        )
        self.no_rope = torch.zeros(64, dtype=torch.float32, device=device)
        self.fa: _FusedAttention | None = None

    def _common(self) -> tuple[int, ...]:
        return (
            self.epoch.data_ptr(),
            self.health.data_ptr(),
            self.timeline.data_ptr(),
            *self.peers.pointers,
        )

    def run(self, mono, layers, positions, o, g, stream, aux_layers, aux_hidden_states):
        """Layers FIRST_LAYER..LAST_LAYER; returns layer 61's (stream, q, g)."""
        q, fa, table = o, self.fa, None
        if fa is not None:
            nreq = stream.shape[0] // ROWS_PER_REQUEST
            table = fa.table(layers, lambda i: self.q[(i - 1) % 2], nreq)
        for i in range(FIRST_LAYER, LAST_LAYER + 1):
            kind = fa.layers.get(i) if fa is not None else None
            if fa is not None and kind is not None:
                attn_o = fa.row(table, i)
            else:
                if i > FIRST_LAYER:
                    o = layers[i].self_attn.attn(q, None, None)
                attn_o = o.data_ptr()
            nxt = layers[i + 1].self_attn
            _, _, kv_cache, slots = get_attention_context(nxt.attn.layer_name)
            rope = nxt.rotary_emb
            cos_sin = rope.cos_sin_cache if rope is not None else self.no_rope
            ptrs = (
                slots.data_ptr(),
                cos_sin.data_ptr(),
                positions.data_ptr(),
                nxt.attn._k_scale.data_ptr(),
                nxt.attn._v_scale.data_ptr(),
            )
            # The kernels take the block stride (elements) in the V slot.
            kv = (kv_cache.data_ptr(), kv_cache.stride(0), *ptrs)
            stream, q, g = self.layer(mono, i, kind, attn_o, g, stream, kv, aux_layers)
            if i + 1 in aux_layers:
                aux_hidden_states.append(stream.clone())
        return stream, q, g

    def layer(self, mono, i, kind, attn_o, g, stream, kv, aux_layers):
        """Layer i's launches; returns layer i + 1's (stream, q, g)."""
        raise NotImplementedError


class _K3Bucket(_Bucket):
    """8 / 16 rows: one K3 launch a layer."""

    def __init__(
        self,
        k3: ModuleType,
        rows: int,
        dims: MonoDims,
        device: torch.device,
        group: Any,
        health: torch.Tensor,
        fa: _FusedAttention | None = None,
        fused_kinds: Sequence[tuple[bool, str]] = (),
        fp8: bool = False,
        kv_fp8: bool = False,
        ring1: int = 0,
    ) -> None:
        w = dims.world_size
        super().__init__(k3, k3.peer_layout(rows, w)[1], dims, device, group, health)
        self.ring1 = ring1

        def build(next_rope: bool, attn: str = ""):
            return k3.build(
                k3.build_vllm(
                    S=rows,
                    W=w,
                    next_rope=next_rope,
                    attn=attn,
                    fp8=fp8,
                    kv_fp8=kv_fp8,
                    ring1=ring1,
                )
            )

        self.launchers = {next_rope: build(next_rope) for next_rope in (True, False)}
        self.fa = fa
        self.fused_launchers = {
            (next_rope, kind): build(next_rope, kind) for next_rope, kind in fused_kinds
        }
        self.scratch = torch.zeros(
            k3.scratch_layout(rows, w)[1] // 4 + 64, dtype=torch.int32, device=device
        )
        bf16 = torch.bfloat16
        self.outs = [
            {
                "stream": torch.zeros(
                    rows, dims.hidden_size, dtype=torch.float32, device=device
                ),
                "xn": torch.zeros(rows, dims.hidden_size, dtype=bf16, device=device),
                "part": torch.zeros(rows, dims.pooled_size, dtype=bf16, device=device),
                "q": torch.zeros(rows, dims.q_rows, dtype=bf16, device=device),
                "g": torch.zeros(rows, dims.q_rows, dtype=bf16, device=device),
            }
            for _ in range(2)
        ]
        self.q = [out["q"] for out in self.outs]

    def layer(self, mono, i, kind, attn_o, g, stream, kv, aux_layers):
        a, out = mono.weights[i], self.outs[i % 2]
        launch = (
            self.launchers[a.next_rope]
            if kind is None
            else self.fused_launchers[(a.next_rope, kind)]
        )
        launch(
            attn_o,
            g.data_ptr(),
            stream.data_ptr(),
            *a.ha,
            *a.hm,
            *a.hb,
            out["stream"].data_ptr(),
            out["xn"].data_ptr(),
            out["part"].data_ptr(),
            out["q"].data_ptr(),
            out["g"].data_ptr(),
            *kv,
            self.scratch.data_ptr(),
            *self._common(),
            i,
            mono.rank,
            g.stride(0),
            *a.replicas,
            *a.scales,
            stream=torch.cuda.current_stream(),
        )
        return out["stream"], out["q"], out["g"]


class _K5Bucket(_Bucket):
    """24-128 rows: HA (attention boundary, router, pre-expert projection),
    HM (the local experts) and HB (FFN boundary, next QKV) a layer; between
    the launches the residual stream lives token-sharded unless the build
    replicates it (`key.bnd`)."""

    def __init__(
        self,
        k5: ModuleType,
        k5m: ModuleType,
        rows: int,
        dims: MonoDims,
        device: torch.device,
        group: Any,
        health: torch.Tensor,
        fa: _FusedAttention | None = None,
        fused_kinds: Sequence[str] = (),
        fp8: bool = False,
        kv_fp8: bool = False,
    ) -> None:
        w = dims.world_size
        key = k5.build_vllm(S=rows, W=w, next_rope=True, fp8=fp8, kv_fp8=kv_fp8)
        peer_bytes = k5.peer_layout(rows, w, key.bnd)[1]
        super().__init__(k5, peer_bytes, dims, device, group, health)
        self.bnd = key.bnd
        self.launch_a, launch_b = k5.build(key)
        self.launch_b = {
            True: launch_b,
            False: k5.build(dataclasses.replace(key, next_rope=False))[1],
        }
        self.launch_m = k5m.build(k5m.build_vllm(S=rows, W=w))
        self.fa = fa
        self.fused_launch_a = {
            kind: k5.build(dataclasses.replace(key, attn=kind))[0]
            for kind in fused_kinds
        }
        i32, f32, bf16 = torch.int32, torch.float32, torch.bfloat16
        self.scratch = torch.zeros(
            k5.scratch_layout(rows, w, key.bnd)[1] // 4 + 64, dtype=i32, device=device
        )
        self.scratch_m = torch.zeros(
            k5m.scratch_layout(rows)[1] // 4 + 64, dtype=i32, device=device
        )
        self.timeline_m = torch.zeros(k5.BLOCKS * 8, dtype=torch.int64, device=device)
        topk = int(KERNEL_CONFIG["num_experts_per_tok"])
        self.h = torch.zeros(rows, dims.pooled_size, dtype=bf16, device=device)
        self.ids = torch.zeros(rows, topk, dtype=i32, device=device)
        self.scores = torch.zeros(rows, topk, dtype=f32, device=device)
        self.part = torch.zeros(rows, dims.pooled_size, dtype=bf16, device=device)
        sharded_rows = rows // w if key.bnd < 2 else rows
        self.ts = [
            torch.zeros(sharded_rows, dims.hidden_size, dtype=f32, device=device)
            for _ in range(2)
        ]
        self.sfull = torch.zeros(rows, dims.hidden_size, dtype=f32, device=device)
        self.next_in: tuple[torch.Tensor, int] = (self.sfull, 1)
        self.q = [
            torch.zeros(rows, dims.q_rows, dtype=bf16, device=device) for _ in range(2)
        ]
        self.g = [
            torch.zeros(rows, dims.q_rows, dtype=bf16, device=device) for _ in range(2)
        ]

    def layer(self, mono, i, kind, attn_o, g, stream, kv, aux_layers):
        nrows, a, cur = stream.shape[0], mono.weights[i], torch.cuda.current_stream()
        s_in, s_full = (stream, 1) if i == FIRST_LAYER else self.next_in
        launch_a = self.launch_a if kind is None else self.fused_launch_a[kind]
        launch_a(
            attn_o,
            g.data_ptr(),
            s_in.data_ptr(),
            *a.ha,
            self.h.data_ptr(),
            self.ids.data_ptr(),
            self.scores.data_ptr(),
            self.scratch.data_ptr(),
            *self._common(),
            i,
            mono.rank,
            g.stride(0),
            s_full,
            nrows,
            *a.scales[:1],
            stream=cur,
        )
        self.launch_m(
            self.h.data_ptr(),
            self.ids.data_ptr(),
            self.scores.data_ptr(),
            *a.hm,
            self.part.data_ptr(),
            self.scratch_m.data_ptr(),
            self.epoch.data_ptr(),
            self.health.data_ptr(),
            self.timeline_m.data_ptr(),
            *self.peers.pointers,
            i,
            mono.rank,
            nrows,
            *a.replicas,
            stream=cur,
        )
        gather = int(i == LAST_LAYER or i + 1 in aux_layers or self.bnd == 1)
        ts, q_out, g_out = self.ts[i % 2], self.q[i % 2], self.g[i % 2]
        self.launch_b[a.next_rope](
            self.part.data_ptr(),
            *a.hb,
            ts.data_ptr(),
            self.sfull.data_ptr(),
            q_out.data_ptr(),
            g_out.data_ptr(),
            *kv,
            self.scratch.data_ptr(),
            *self._common(),
            i,
            mono.rank,
            self.dims.hidden_size,
            0,
            gather,
            nrows,
            *a.scales[1:],
            stream=cur,
        )
        self.next_in = (self.sfull, 1) if self.bnd == 1 else (ts, int(self.bnd >= 2))
        return self.sfull[:nrows], q_out[:nrows], g_out[:nrows]


def mono_rows(
    max_num_seqs: int, requests: Collection[int] | None, fp8: bool = False
) -> list[int]:
    """The verify steps (rows) that run the kernels: those of `requests`
    requests (None: every count a build serves) up to `max_num_seqs`. With FP8
    dense weights, steps above the first HA + HB build run the stock FP8
    layers."""
    top = min(max_num_seqs, (K5_ROWS[0] if fp8 else K5_ROWS[-1]) // ROWS_PER_REQUEST)
    return [
        n * ROWS_PER_REQUEST
        for n in range(1, top + 1)
        if requests is None or n in requests
    ]


def built_buckets(rows: Collection[int]) -> list[int]:
    """The builds that serve `rows`."""
    return sorted({b for r in rows if (b := bucket_of(r)) is not None})


class MuseSparkMono:
    """Runs decoder layers 1-60 of eligible verify steps through the kernels."""

    def __init__(
        self,
        model: nn.Module,
        kernels: MonoKernels,
        rank: int,
        group: Any,
        device: torch.device,
        dims: MonoDims,
        rows: Collection[int],
        fused_attention: dict[int, str],
        kv_fp8: bool = False,
        ring1_group: Any = None,
        ring1_exchange: bool = True,
    ) -> None:
        self.rank = rank
        self.dims = dims
        self.fp8 = dense_fp8(model)
        self.rows = frozenset(rows)
        self.kv_fp8 = kv_fp8
        # the TP GroupCoordinator when K3 runs EP ring1 (rank r + 1's experts);
        # ring1_exchange: receive own copies where the regular path's can't be
        # viewed (else run without ring1)
        self.ring1_group = ring1_group
        self.ring1_exchange = ring1_exchange
        self.refresh_weights(model)
        buckets = built_buckets(rows)
        self.health = HealthWords(
            "Muse Spark monokernel",
            rank,
            {
                b: (kernels.k3 if b in K3_ROWS else kernels.k5).HEALTH_WORDS
                for b in buckets
            },
            device,
        )
        self.buckets: dict[int, _Bucket] = {}
        for b in buckets:
            kinds = FUSED_ATTENTION.get(b, ())
            layers = {i: t for i, t in fused_attention.items() if t in kinds}
            fa = None
            if layers:
                scales = {
                    i: float(model.layers[i].self_attn.attn.impl.scale) for i in layers
                }
                fa = _FusedAttention(kernels.attn_frag, layers, scales, b, dims, device)
            if b in K3_ROWS:
                k3_kinds = sorted(
                    {(self.weights[i].next_rope, t) for i, t in layers.items()}
                )
                self.buckets[b] = _K3Bucket(
                    kernels.k3,
                    b,
                    dims,
                    device,
                    group,
                    self.health.rows[b],
                    fa,
                    k3_kinds,
                    self.fp8,
                    kv_fp8,
                    # refresh_weights settled ring1 (it may have turned it off)
                    int(self.ring1_group is not None),
                )
            else:
                self.buckets[b] = _K5Bucket(
                    kernels.k5,
                    kernels.k5m,
                    b,
                    dims,
                    device,
                    group,
                    self.health.rows[b],
                    fa,
                    sorted(set(layers.values())),
                    self.fp8,
                    kv_fp8,
                )
        self._validated: set[int] = set()
        self._fallbacks: set[str] = set()
        self._engaged: set[int] = set()
        # The first poll waits for the copy, with or without graph capture.
        self._sync_next_poll = True

    def refresh_weights(self, model: nn.Module) -> None:
        """Re-take the views, e.g. after a weight reload replaced parameters (and
        with EP ring1, re-receive rank r + 1's experts)."""
        weights = {
            i: collect_layer_weights(model.layers, i, self.rank, self.dims)
            for i in range(FIRST_LAYER, LAST_LAYER + 1)
        }
        if any(lw.fp8 != self.fp8 for lw in weights.values()):
            raise RuntimeError(
                "Muse Spark monokernel: a reload changed the qkv / pooler / "
                "unpooler weight dtype (the builds read one dtype on every layer)"
            )
        shared = None
        if self.ring1_group is not None:
            # The regular path's EP ring1 copies hold the same bytes: view them
            # rather than hold a second set. ring1_exchange is collective, so
            # share only where every rank can.
            from vllm.distributed import get_ep_group

            shared = ring1_shared(model.layers, weights)
            if get_ep_group().rank_in_group != self.rank:
                shared = None  # the copies follow EP rank order
            agree = torch.tensor([int(shared is not None)], dtype=torch.int32)
            torch.distributed.all_reduce(
                agree,
                op=torch.distributed.ReduceOp.MIN,
                group=self.ring1_group.cpu_group,
            )
            if not agree.item():
                shared = None
            if shared is not None:
                weights = shared
                logger.info(
                    "Muse Spark monokernel EP ring1: rank %d holds rank %d's "
                    "experts (+0.00 GiB, shared with the regular path's EP ring1 "
                    "copies)",
                    self.rank,
                    (self.rank + 1) % self.dims.world_size,
                )
        if self.ring1_group is not None and shared is None and not self.ring1_exchange:
            if getattr(self, "weights", None) is not None:
                raise RuntimeError(
                    "Muse Spark monokernel EP ring1: the regular path's ring1 copies "
                    "can no longer be viewed"
                )
            logger.warning(
                "Muse Spark monokernel: EP ring1 off (the ring1 expert placement's "
                "copies cannot be viewed on every rank; set additional_config "
                "monokernel_ep_ring1 to receive own copies)"
            )
            self.ring1_group = None
        if self.ring1_group is not None and shared is None:
            rep = getattr(
                model.layers[FIRST_LAYER].feed_forward, "expert_replicas", None
            )
            if rep is not None and rep.ring1:
                logger.warning(
                    "Muse Spark monokernel EP ring1: the ring1 expert placement's "
                    "copies cannot be viewed; receiving a second copy of rank r + 1's "
                    "experts"
                )
            before = torch.accelerator.memory_allocated()
            weights = ring1_exchange(
                weights, self.ring1_group, getattr(self, "weights", None)
            )
            logger.info(
                "Muse Spark monokernel EP ring1: rank %d holds rank %d's experts "
                "(+%.2f GiB)",
                self.rank,
                (self.rank + 1) % self.dims.world_size,
                (torch.accelerator.memory_allocated() - before) / 2**30,
            )
        self.weights = weights

    def _step_refusal(
        self, model: nn.Module, positions: torch.Tensor, x: Any
    ) -> str | None:
        if not isinstance(x, torch.Tensor):
            return "input"
        rows = x.shape[0]
        names = [
            model.layers[i].self_attn.attn.layer_name
            for i in range(FIRST_LAYER, LAST_LAYER + 2)
        ]
        reason = batch_refusal(rows, get_forward_context(), names)
        if reason is not None:
            return reason
        if rows not in self.rows:
            return f"rows:{rows}"
        if positions.dtype != torch.int64 or positions.shape != (rows,):
            return "positions"
        for name in names[1:]:
            _, _, kv_cache, slots = get_attention_context(name)
            reason = kv_cache_refusal(kv_cache, self.dims.local_kv_heads, self.kv_fp8)
            if reason is not None:
                return reason
            if (
                slots is None
                or slots.dtype != torch.int64
                or slots.shape[0] < rows
                or slots.stride(-1) != 1
            ):
                return "slot-mapping"
        return None

    def try_forward(
        self,
        model: nn.Module,
        positions: torch.Tensor,
        x: Any,
        aux_hidden_states: list[torch.Tensor],
    ) -> Any:
        """Returns the residual stream after the last layer, or None for stock."""
        reason = self._step_refusal(model, positions, x)
        if reason is not None:
            if reason not in self._fallbacks:
                self._fallbacks.add(reason)
                # A KV cache the kernels cannot read sends every step stock.
                if reason.startswith("kv:") and reason != "kv:unbound":
                    logger.warning("Muse Spark monokernel: stock step (%s)", reason)
                else:
                    logger.debug("Muse Spark monokernel: stock step (%s)", reason)
            return None
        n, rows = x.shape[0], bucket_of(x.shape[0])
        assert rows is not None
        if n not in self._engaged:
            self._engaged.add(n)
            kernel = "K3" if rows in K3_ROWS else "HA+HM+HB"
            logger.info(
                "Muse Spark monokernel engaged: %d rows, %s S=%d", n, kernel, rows
            )
        layers, aux_layers = model.layers, model.aux_hidden_state_layers
        bucket = self.buckets[rows]
        # No step polls between the warmups and captures (see poll_health).
        self._sync_next_poll |= torch.cuda.is_current_stream_capturing()
        bucket.epoch.add_(1)

        y = layers[0](positions, x)
        if 1 in aux_layers:
            aux_hidden_states.append(norm_then_gated_residual(y))
        from ..model import norm_residual_then_norm  # model.py imports this package

        first = layers[FIRST_LAYER]
        attn = first.self_attn
        if fp8_dense.takes_fp8_input(attn.qkv_proj):
            # The regular FP8 layer's prelude: the boundary norm straight to FP8,
            # then the qkv-gate GEMM with its QK-norm / RoPE / KV insert.
            xq, xs, stream = first._pre_attention_fp8(y)
            q, _, _, g = attn.qkv_fp8(positions, xq, xs)
        else:
            attn_input, stream = norm_residual_then_norm(
                y, attn.pre_qkv_proj_norm, out_dtype=first.default_dtype
            )
            qkv, _ = attn.qkv_proj(attn_input)
            q, _, _, g = attn._qk_norm_rope_kv_insert(qkv, positions)
        o = attn.attn(q, None, None)
        self._validate(o, g, stream)
        stream, q, g = bucket.run(
            self, layers, positions, o, g, stream, aux_layers, aux_hidden_states
        )

        last = layers[LAST_LAYER + 1]
        # The regular layer's tail: the attention all-reduce fused with the
        # boundary norms where it serves the step.
        fused = last._fused_attention_boundary(stream, None)
        o = last.self_attn.attn(q, None, None)
        attn_out = last.self_attn.back(o, g, None, reduce=fused is None)
        y = last.after_attention(stream, attn_out, None, fused)
        if LAST_LAYER + 2 in aux_layers:
            aux_hidden_states.append(norm_then_gated_residual(y))
        return y

    def _validate(
        self, attn_o: torch.Tensor, attn_g: torch.Tensor, stream: torch.Tensor
    ) -> None:
        """Check the stock layer-1 tensors the kernels read, once a row count."""
        rows, d = stream.shape[0], self.dims
        if rows in self._validated:
            return
        for name, t, dtype, cols in (
            ("attn_o", attn_o, torch.bfloat16, d.q_rows),
            ("o-gate", attn_g, torch.bfloat16, d.q_rows),
            ("stream", stream, torch.float32, d.hidden_size),
        ):
            # The o-gate is a column slice of the QKV + O-gate output.
            if (
                t.dtype != dtype
                or tuple(t.shape) != (rows, cols)
                or not (t.stride(1) == 1 if t is attn_g else t.is_contiguous())
            ):
                raise RuntimeError(
                    f"Muse Spark monokernel: {name} is {t.dtype} "
                    f"{tuple(t.shape)} {t.stride()}, expected {dtype} {(rows, cols)}"
                )
        self._validated.add(rows)

    def poll_health(self) -> None:
        """Raise if a launch timed out waiting for a peer rank.

        The first poll, and the first after a graph capture, waits for the
        copy, so a timeout in the startup warmups stops the server before a
        step's output. Both run before the worker enables the GPU sync check;
        steps only check copies that have already landed.
        """
        if torch.cuda.is_current_stream_capturing():
            return
        wait, self._sync_next_poll = self._sync_next_poll, False
        for check in _HEALTH_CHECKS.values():
            check(wait)
        self.health.poll(wait)

    def close(self) -> None:
        for buf in self.buckets.values():
            buf.peers.close()
