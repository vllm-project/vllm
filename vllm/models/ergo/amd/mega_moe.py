# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AITER MegaMoE (MXFP8 dispatch, MXFP8 x MXFP4 ReLU² GEMMs, per-expert output
RMSNorm, BF16 combine summed in fp32) for Ergo's token-sharded prefill under
TP + EP (`--moe-backend aiter_mega_moe`). Smaller batches stay on the
AITER MXFP4 experts.

Each rank feeds its own rows of the token-sharded residual stream and gets
back its own rows of `sum_k w_k * bf16(g[e_k] * y_k / rms(y_k))`, so the
routed experts need no all-gather of the rows or router logits and no
reduce-scatter after. The shared expert runs on the same rows from a
replicated copy of its weights, so the MoE block has no collective at all.

Memory per GPU: the replicated shared expert (2 x hidden x shared width per
layer, BF16 or as `quantization_config.targets` quantizes the shared expert),
a copy of the gate scales in MegaMoEV2's layout (E_local x I x hidden / 32
bytes per layer), the global per-expert gains (fp32
`[experts, hidden]` per layer), and the MORI symmetric heap
(`MORI_SHMEM_HEAP_SIZE`, reserved whole when the first MegaMoE batch runs).
"""

import gc
import inspect
import itertools
import os
import weakref
from collections.abc import Callable
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.config.quantization import user_activation_override
from vllm.distributed import get_ep_group
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.utils.math_utils import next_power_of_2

logger = init_logger(__name__)

# MegaMoEV2's per-expert norm runs only on its large-input route, which takes
# at least this many rows per rank (aiter's LARGE_M_MIN_TOKENS).
LARGE_M_MIN_ROWS = 513


def mega_moe_enabled(vllm_config: VllmConfig) -> bool:
    """Whether Ergo's MoE layers run large token-sharded batches on MegaMoE.

    Raises:
        NotImplementedError: If MegaMoE is requested but the residual stream
            cannot be token-sharded, the GPU is older than gfx950, or AITER
            lacks the Ergo MegaMoEV2 options.

    """
    if vllm_config.kernel_config.moe_backend != "aiter_mega_moe":
        return False
    from vllm.platforms.rocm import get_cdna_version

    from .model import sequence_parallel_supported

    if get_cdna_version() < 4:
        raise NotImplementedError("AITER MegaMoE requires CDNA4 (gfx950) or later.")
    if not sequence_parallel_supported(vllm_config):
        raise NotImplementedError(
            "--moe-backend aiter_mega_moe runs on Ergo's sequence-parallel "
            "residual stream: it requires --enable-expert-parallel with TP > 1, DP, PP "
            "and context parallel 1, no sequence-parallel MoE, "
            "VLLM_RESIDUAL_SP_MIN_TOKENS > 0 and "
            "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE."
        )
    if vllm_config.parallel_config.enable_eplb:
        raise NotImplementedError(
            "--moe-backend aiter_mega_moe does not support EPLB on Ergo."
        )
    try:
        from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2
    except ImportError as e:
        raise NotImplementedError(
            "--moe-backend aiter_mega_moe needs an AITER build with MegaMoEV2."
        ) from e
    params = inspect.signature(MegaMoEV2).parameters
    if "act" not in params or "post_gemm2_rms_per_expert" not in params:
        raise NotImplementedError(
            "--moe-backend aiter_mega_moe needs MegaMoEV2 with the ReLU² activation "
            "and the per-expert output norm."
        )
    return True


def moe_activation_set(vllm_config: VllmConfig, routed_experts: Any) -> bool:
    """Whether the user set the routed experts' activation quantization,
    explicit `null` included, through `quantization_config.moe` or a
    `targets` entry matching the layer."""
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )

    quant_config = vllm_config.quant_config
    online = (
        quant_config
        if isinstance(quant_config, OnlineQuantizationConfig)
        else getattr(quant_config, "online_quantization_config", None)
    )
    if online is None:
        return user_activation_override("moe", vllm_config)[1]
    override = online.get_activation_override(
        type(routed_experts), routed_experts.layer_name
    )
    return override is not None


def _max_tok_per_rank(vllm_config: VllmConfig, ep_size: int) -> int:
    tokens = vllm_config.scheduler_config.max_num_batched_tokens
    return next_power_of_2(-(-tokens // ep_size))


def check_mega_moe_layout(
    vllm_config: VllmConfig,
    *,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
) -> None:
    """Checks at load that MegaMoEV2 builds its large-input route for this
    layer: the layout, and a capacity from `--max-num-batched-tokens`.

    Raises:
        NotImplementedError: If AITER has no fused MegaMoE kernel for this
            layout or no large-input kernel at this capacity.

    """
    try:
        from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
            fused_layout_supported,
            large_m_layout_mtpr,
        )
    except ImportError as e:
        raise NotImplementedError(
            "--moe-backend aiter_mega_moe needs an AITER build with MegaMoEV2."
        ) from e
    from vllm.platforms.rocm import _GCN_ARCH

    ep_size = get_ep_group().world_size
    layout = dict(
        world_size=ep_size,
        model_dim=hidden_size,
        inter_dim=intermediate_size,
        experts=num_experts,
        topk=top_k,
    )
    if not fused_layout_supported(
        arch=_GCN_ARCH, quant="a8w4", swiglu_limit=0.0, act="relu2", **layout
    ):
        raise NotImplementedError(
            f"AITER MegaMoE has no fused ReLU² kernel for EP{ep_size} with "
            f"hidden {hidden_size}, I {intermediate_size}, {num_experts} experts, "
            f"top-{top_k} on {_GCN_ARCH}; use --moe-backend aiter."
        )
    mtpr = _max_tok_per_rank(vllm_config, ep_size)
    if not large_m_layout_mtpr(
        mtpr,
        world_size=ep_size,
        experts_per_rank=num_experts // ep_size,
        model_dim=hidden_size,
        inter_dim=intermediate_size,
        quant="a8w4",
        combine_wire="bf16",
    ):
        raise NotImplementedError(
            "AITER MegaMoE builds no large-input kernel at "
            f"{mtpr} rows per rank (--max-num-batched-tokens "
            f"{vllm_config.scheduler_config.max_num_batched_tokens} over EP"
            f"{ep_size}); it needs {LARGE_M_MIN_ROWS * ep_size} or more tokens."
        )


class AiterExpertsConfig(FusedMoEConfig):
    """`FusedMoEFactory(moe_config_cls=...)` for the experts that run the
    batches below MegaMoE's: the AITER MXFP4 backend."""

    def __post_init__(self):
        self.moe_backend = "aiter"
        super().__post_init__()


_GATHER_INDEX: dict[tuple, torch.Tensor] = {}


def gate_up_scale(w13_scale: torch.Tensor, num_experts: int) -> torch.Tensor:
    """A copy of the gate-only W1 e8m0 scales in MegaMoEV2's gate/up shuffle
    (`shuffle_scale_a16w4(raw, E, gate_up=True)`), from the scales the AITER
    experts hold (`shuffle_scale_a16w4(raw, E, gate_up=False)`). Both shuffles
    are permutations at Ergo's shapes, so this is one gather."""
    from aiter.ops.shuffle import shuffle_scale_a16w4

    scale = w13_scale.data.view(torch.uint8)
    scale = scale.reshape(-1, scale.shape[-1])
    key = (tuple(scale.shape), num_experts, scale.device)
    index = _GATHER_INDEX.get(key)
    if index is None:
        idx = torch.arange(scale.numel(), dtype=torch.int32, device=scale.device)
        idx = idx.view(scale.shape)
        held = shuffle_scale_a16w4(idx, num_experts, False).flatten().long()
        wanted = shuffle_scale_a16w4(idx, num_experts, True).flatten().long()
        inverse = torch.empty_like(held)
        inverse[held] = torch.arange(held.numel(), device=held.device)
        index = _GATHER_INDEX[key] = inverse[wanted]
    return scale.flatten()[index].view(scale.shape)


def _init_shmem(name: str, cpu_group: Any) -> None:
    # MORI reserves the whole static heap up front, out of the KV cache's
    # share; one Ergo runtime at 1024 rows per rank fits well inside 8G.
    os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "8G")
    import mori

    torch._C._distributed_c10d._register_process_group(name, cpu_group)
    mori.shmem.shmem_torch_process_group_init(name)


def _finalize_shmem(name: str) -> None:
    import mori

    mori.shmem.shmem_finalize()
    torch._C._distributed_c10d._unregister_process_group(name)


def _new_runtime(**kwargs: Any) -> Any:
    from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2

    return MegaMoEV2(**kwargs)


def _release(runtimes: dict[tuple, Any], shmem: list[str]) -> None:
    runtimes.clear()
    if shmem:
        # The runtimes' symmetric-heap tensors go before the heap.
        gc.collect()
        _finalize_shmem(shmem.pop())


class MegaMoERuntimes:
    """The MegaMoEV2 runtimes of one model on one EP group, shared by its
    layers (their symmetric-heap buffers are large), and the MORI setup on
    that group. Both are released when the last layer holding them goes."""

    _live: "weakref.WeakValueDictionary[tuple[int, int], MegaMoERuntimes]" = (
        weakref.WeakValueDictionary()
    )
    _names = itertools.count()

    def __init__(self, vllm_config: VllmConfig, ep: Any) -> None:
        # Held, so the ids keying `_live` stay theirs while this lives.
        self.vllm_config, self.ep = vllm_config, ep
        self.runtimes: dict[tuple, Any] = {}
        self._shmem: list[str] = []
        # Not at interpreter exit, where the other ranks may already be gone.
        weakref.finalize(self, _release, self.runtimes, self._shmem).atexit = False

    @classmethod
    def of(cls, vllm_config: VllmConfig) -> "MegaMoERuntimes":
        ep = get_ep_group()
        key = (id(vllm_config), id(ep))
        runtimes = cls._live.get(key)
        if runtimes is None:
            runtimes = cls._live[key] = cls(vllm_config, ep)
        return runtimes

    def get(self, key: tuple, build: Callable[[], Any]) -> Any:
        rt = self.runtimes.get(key)
        if rt is None:
            if not self._shmem:
                name = f"ergo_mega_moe_{next(self._names)}"
                _init_shmem(name, self.ep.cpu_group)
                self._shmem.append(name)
            rt = self.runtimes[key] = build()
        return rt


class ErgoMegaMoE:
    """One layer's MegaMoEV2 weights and per-expert gains over its model's
    shared runtime."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        weights: tuple[torch.Tensor, ...],
        gain: torch.Tensor,
        eps: float,
    ) -> None:
        ep = get_ep_group()
        self.ep_rank, self.ep_size = ep.rank_in_group, ep.world_size
        self.num_experts, self.top_k = num_experts, top_k
        self.hidden_size, self.intermediate_size = hidden_size, intermediate_size
        self.weights = weights
        if gain.shape != (num_experts, hidden_size) or gain.dtype != torch.float32:
            raise ValueError(
                f"per-expert gain must be fp32 [{num_experts}, {hidden_size}], "
                f"got {gain.dtype} {tuple(gain.shape)}"
            )
        self.gain = gain
        self.eps = float(eps)
        self.max_tok_per_rank = _max_tok_per_rank(vllm_config, self.ep_size)
        self.runtimes = MegaMoERuntimes.of(vllm_config)

    @classmethod
    def from_experts(
        cls,
        vllm_config: VllmConfig,
        routed_experts: torch.nn.Module,
        *,
        num_experts: int,
        top_k: int,
        eps: float,
    ) -> "ErgoMegaMoE":
        """Read the AITER MXFP4 experts' weights in place, plus a gate-scale
        copy and the all-gathered per-expert gains."""
        w13, s13 = routed_experts.w13_weight, routed_experts.w13_weight_scale
        w2, s2 = routed_experts.w2_weight, routed_experts.w2_weight_scale
        n_local, inter, half_h = w13.shape
        hidden = 2 * half_h
        if w2.shape != (n_local, hidden, inter // 2):
            raise ValueError(
                f"unexpected gate-only MXFP4 expert shapes w13 {tuple(w13.shape)} "
                f"w2 {tuple(w2.shape)}"
            )
        # MegaMoEV2 checks W1's gate/up order from AITER's shuffle tags, which
        # these views lack: W1 is gate-only (separated), its scale copy in
        # the gate/up shuffle.
        w1, w1_scale = w13.data, gate_up_scale(s13, n_local)
        w1.gate_up_interleave = False
        w1_scale.gate_up_interleave = True
        weights = (w1, w1_scale, w2.data, s2.data.view(-1, s2.shape[-1]))
        # Without EPLB rank r holds experts [r * n_local, (r + 1) * n_local).
        local_gain = routed_experts.expert_output_norm_scale.data
        gain = get_ep_group().all_gather(local_gain.contiguous(), 0)
        return cls(
            vllm_config,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden,
            intermediate_size=inter,
            weights=weights,
            gain=gain.contiguous(),
            eps=eps,
        )

    def _runtime(self) -> Any:
        key = (self.max_tok_per_rank, self.hidden_size, self.intermediate_size)
        return self.runtimes.get(key, self._build_runtime)

    def _build_runtime(self) -> Any:
        w13, s13, w2, s2 = self.weights
        rt = _new_runtime(
            rank=self.ep_rank,
            world_size=self.ep_size,
            model_dim=self.hidden_size,
            inter_dim=self.intermediate_size,
            experts=self.num_experts,
            topk=self.top_k,
            quant="a8w4",
            w1=w13,
            w1_scale=s13,
            w2=w2,
            w2_scale=s2,
            max_tok_per_rank=self.max_tok_per_rank,
            swiglu_limit=0.0,
            act="relu2",
            w1_gate_up="separated",
            combine_wire="bf16",
            post_gemm2_rmsnorm=True,
            post_gemm2_rms_per_expert=True,
            routed=True,
            small_m_mtprs=(),
        )
        if rt._large_m is None:
            raise RuntimeError("MegaMoEV2 did not build the large-input route")
        rt.preload_aot_bundles()
        logger.info_once(
            "Ergo MegaMoE: MegaMoEV2 mtpr=%d, BF16 combine, per-expert norm",
            self.max_tok_per_rank,
        )
        return rt

    def __call__(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        max_tokens: int,
    ) -> torch.Tensor:
        """This rank's routed output rows. `max_tokens`: the rows of the
        largest EP rank, the same on every rank (it picks the route)."""
        rt = self._runtime()
        rt.bind_weights(*self.weights)
        out = rt.forward(
            x.contiguous(),
            topk_weights.to(torch.float32).contiguous(),
            topk_ids.to(torch.int32).contiguous(),
            max_tokens=max_tokens,
            post_gemm2_rms_weight=self.gain,
            post_gemm2_rms_eps=self.eps,
        )
        # A view into the runtime's combine buffer, which the next layer reuses.
        return out.clone()
