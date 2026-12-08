# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AITER MegaMoE (fused dispatch, expert GEMMs, post-route norm, combine) for
Muse Spark's token-sharded prefill under TP + EP (`--moe-backend aiter_mega_moe`):
MegaMoEV2 on MXFP4 experts (CDNA4), MegaMoEGfx942 on PTPC FP8 experts (CDNA3).

Each rank feeds its own rows of the token-sharded residual stream and gets
back its own rows of `sum_k w_k * rms_norm(gain * y_k)`, so the MoE needs no
all-gather of the pooled rows or router logits and no reduce-scatter after.
Smaller batches run the layer's AITER experts (see `_MEGA_MOE_MIN_TOKENS` in
model.py): MXFP4 on CDNA4, per-channel FP8 on CDNA3.

Memory: MegaMoE reads the AITER experts' (16, 16)-shuffled weights in place,
`w13` gate rows then up rows. MXFP4 keeps a copy of the gate/up scales (about
1.9 GiB per GPU for Muse Spark Open at EP8); PTPC FP8 a flat f32 copy of the
channel scales (a few MB). The MORI symmetric heap (`MORI_SHMEM_HEAP_SIZE`)
is reserved whole when the first MegaMoE batch runs.
"""

import os
from dataclasses import dataclass
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.distributed import get_ep_group
from vllm.logger import init_logger
from vllm.models.muse_spark.common.moe import MuseSparkMoEConfig
from vllm.utils.math_utils import next_power_of_2

logger = init_logger(__name__)

MEGA_MOE_BACKEND = "aiter_mega_moe"
# MegaMoEV2's `stage2_p2p_quant`: "auto", "none" or "fp8_blockwise_1x32" (see
# P2P_QUANT_* in aiter's mega_moe_config.py). The large-input route ignores it:
# its tune sends INT8 rows (`route_i8`).
_P2P_QUANT = "auto"


def mega_moe_requested(vllm_config: VllmConfig) -> bool:
    return vllm_config.kernel_config.moe_backend == MEGA_MOE_BACKEND


def validate_mega_moe_config(vllm_config: VllmConfig, token_sharded: bool) -> None:
    """Reject `--moe-backend aiter_mega_moe` deployments MegaMoE cannot serve.
    `token_sharded`: whether the layer's residual stream is token-sharded
    across TP + EP."""
    if not mega_moe_requested(vllm_config):
        return
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.platforms.rocm import get_cdna_version

    if not rocm_aiter_ops.is_fused_moe_enabled():
        raise ValueError(
            "--moe-backend aiter_mega_moe requires VLLM_ROCM_USE_AITER=1 and "
            "VLLM_ROCM_USE_AITER_MOE=1."
        )
    if get_cdna_version() < 3:
        raise NotImplementedError("AITER MegaMoE requires CDNA3 (gfx942) or later.")
    if not token_sharded:
        raise NotImplementedError(
            "Muse Spark runs AITER MegaMoE on its token-sharded residual stream: "
            "--moe-backend aiter_mega_moe requires --enable-expert-parallel with "
            "TP > 1, DP, PP and context parallel 1, no sequence-parallel MoE, and "
            "VLLM_ROCM_MUSE_SP_MIN_TOKENS > 0."
        )


@dataclass
class MuseSparkRocmMoEConfig(MuseSparkMoEConfig):
    """Under `--moe-backend aiter_mega_moe`, the batches MegaMoE does not take
    (and the drafter's MoE layers) pick their experts as under `auto` on CDNA4
    and under `aiter` on CDNA3, whose shuffled FP8 weights MegaMoEGfx942 reads.
    `mega_moe`: whether MegaMoE also reads the layer's expert weights."""

    mega_moe: bool = False

    def __post_init__(self) -> None:
        if self.moe_backend == MEGA_MOE_BACKEND:
            from vllm.platforms.rocm import get_cdna_version

            self.moe_backend = "aiter" if get_cdna_version() == 3 else "auto"
        super().__post_init__()


@dataclass
class MuseSparkMegaMoEConfig(MuseSparkRocmMoEConfig):
    mega_moe: bool = True


def shuffle_mega_gate_up_scale(layer: torch.nn.Module) -> torch.Tensor:
    """A copy of this rank's gate/up e8m0 scales, as loaded (`[E, 2I, H/32]`),
    in MegaMoEV2's layout: the loaded scales are then converted in place for
    the AITER experts that serve the other batches."""
    from aiter.ops.shuffle import shuffle_scale_a16w4

    w13, s13 = layer.w13_weight.data, layer.w13_weight_scale.data
    w2, s2 = layer.w2_weight.data, layer.w2_weight_scale.data
    n, two_i, half_h = w13.shape
    hidden, inter = 2 * half_h, two_i // 2
    if w2.shape != (n, hidden, inter // 2) or s13.shape != (n, two_i, hidden // 32):
        raise ValueError(
            f"unexpected MXFP4 expert shapes w13 {tuple(w13.shape)} "
            f"s13 {tuple(s13.shape)} w2 {tuple(w2.shape)} s2 {tuple(s2.shape)}"
        )
    return shuffle_scale_a16w4(
        s13.reshape(-1, hidden // 32).clone(), n, True
    ).contiguous()


def mega_weights(
    layer: torch.nn.Module, gate_up_scale: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """MegaMoEV2's `(w1, w1_scale, w2, w2_scale)`: the AITER experts' own
    weights and down scales, and the gate/up scale copy."""
    # AITER's 16x16 weight shuffle and e8m0 scale shuffle of `w2` are byte for
    # byte MegaMoEV2's a16w4 shuffles (no padding at these shapes). `w13` holds
    # gate rows then up rows: MegaMoEV2's w1_gate_up="separated".
    s2 = layer.w2_weight_scale.data
    return (
        layer.w13_weight.data,
        gate_up_scale,
        layer.w2_weight.data,
        s2.view(-1, s2.shape[-1]),
    )


def ptpc_mega_weights(layer: torch.nn.Module) -> tuple[torch.Tensor, ...]:
    """The AITER per-channel FP8 experts' `(w13, w13_scale, w2, w2_scale)` in
    place: (16, 16)-shuffled e4m3fnuz weights, `w13` gate rows then up rows,
    and f32 per-channel scales as `[E, N]`."""
    w13, s13 = layer.w13_weight.data, layer.w13_weight_scale.data
    w2, s2 = layer.w2_weight.data, layer.w2_weight_scale.data
    n, two_i, hidden = w13.shape
    if (
        not getattr(layer.w13_weight, "is_shuffled", False)
        or not getattr(layer.w2_weight, "is_shuffled", False)
        or w13.dtype != torch.float8_e4m3fnuz
        or w2.shape != (n, hidden, two_i // 2)
        or s13.numel() != n * two_i
        or s2.numel() != n * hidden
        or s13.dtype != torch.float32
    ):
        raise ValueError(
            f"unexpected PTPC FP8 expert tensors w13 {tuple(w13.shape)} {w13.dtype} "
            f"s13 {tuple(s13.shape)} {s13.dtype} w2 {tuple(w2.shape)} "
            f"s2 {tuple(s2.shape)}"
        )
    return w13, s13.view(n, two_i), w2, s2.view(n, hidden)


_SHMEM_READY = False


def _init_shmem(max_tok_per_rank: int, quant: str) -> None:
    global _SHMEM_READY
    if _SHMEM_READY:
        return
    # MORI reserves the whole static heap up front. At 2048 tokens per rank
    # (Muse Spark: top-8, hidden 4096, EP8) MegaMoEV2 allocates about 450 MB of
    # symmetric tensors per rank for a4w4; 1G per 2048 tokens leaves about 2x
    # headroom. MegaMoEGfx942 a8w8_ptpc ran Muse Spark at 2048 in a 4G heap.
    tokens_per_gib = 512 if quant == "a8w8_ptpc" else 2048
    os.environ.setdefault(
        "MORI_SHMEM_HEAP_SIZE", f"{-(-max_tok_per_rank // tokens_per_gib)}G"
    )
    import mori

    torch._C._distributed_c10d._register_process_group(
        "muse_mega_moe", get_ep_group().cpu_group
    )
    mori.shmem.shmem_torch_process_group_init("muse_mega_moe")
    _SHMEM_READY = True


class MuseSparkMegaMoE:
    """One layer's MegaMoEV2 weights and norm weight over a runtime shared by
    every layer (its symmetric-heap buffers are large)."""

    _runtimes: dict[tuple, Any] = {}

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        weights: tuple[torch.Tensor, ...],
        quant: str,
        norm_weight: torch.Tensor,
        norm_gain_center: float,
        norm_eps: float,
    ) -> None:
        ep = get_ep_group()
        self.ep_rank, self.ep_size = ep.rank_in_group, ep.world_size
        self.num_experts, self.top_k = num_experts, top_k
        self.hidden_size, self.intermediate_size = hidden_size, intermediate_size
        self.quant = quant
        if quant == "a8w8_ptpc":
            from aiter.ops.flydsl.kernels.mega_moe_gfx942 import MegaMoEGfx942

            weights = MegaMoEGfx942.prepare_weights(*weights, quant=quant)
        self.weights = weights
        # MegaMoEV2's post-GEMM2 RMSNorm scales by the weight, or by 1 + weight
        # (zero-centered).
        if norm_gain_center not in (0.0, 1.0):
            raise NotImplementedError(
                f"MegaMoE needs a post-expert norm gain center of 0 or 1, got "
                f"{norm_gain_center}"
            )
        self.norm_weight = norm_weight.to(torch.bfloat16).contiguous()
        self.norm_zero_centered = norm_gain_center == 1.0
        self.eps = float(norm_eps)
        tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.max_tok_per_rank = next_power_of_2(-(-tokens // self.ep_size))

    def _runtime(self) -> Any:
        key = (
            self.max_tok_per_rank,
            self.quant,
            self.hidden_size,
            self.intermediate_size,
            self.norm_zero_centered,
        )
        rt = self._runtimes.get(key)
        if rt is None and self.quant == "a8w8_ptpc":
            _init_shmem(self.max_tok_per_rank, self.quant)
            from aiter.ops.flydsl.kernels.mega_moe_gfx942 import MegaMoEGfx942

            w13, s13, w2, s2 = self.weights
            rt = MegaMoEGfx942(
                rank=self.ep_rank,
                world_size=self.ep_size,
                model_dim=self.hidden_size,
                inter_dim=self.intermediate_size,
                experts=self.num_experts,
                topk=self.top_k,
                quant=self.quant,
                w1=w13,
                w1_scale=s13,
                w2=w2,
                w2_scale=s2,
                max_tok_per_rank=self.max_tok_per_rank,
                large_m_enabled=True,
                post_gemm2_rmsnorm=True,
                post_gemm2_rms_zero_centered=self.norm_zero_centered,
            )
            logger.info_once(
                "Muse Spark MegaMoE: MegaMoEGfx942 mtpr=%d", self.max_tok_per_rank
            )
            self._runtimes[key] = rt
        elif rt is None:
            _init_shmem(self.max_tok_per_rank, self.quant)
            from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2

            w13, s13, w2, s2 = self.weights
            rt = MegaMoEV2(
                rank=self.ep_rank,
                world_size=self.ep_size,
                model_dim=self.hidden_size,
                inter_dim=self.intermediate_size,
                experts=self.num_experts,
                topk=self.top_k,
                quant=self.quant,
                w1=w13,
                w1_scale=s13,
                w2=w2,
                w2_scale=s2,
                max_tok_per_rank=self.max_tok_per_rank,
                stage2_p2p_quant=_P2P_QUANT,
                swiglu_limit=0.0,
                routed=True,
                post_gemm2_rmsnorm=True,
                post_gemm2_rms_zero_centered=self.norm_zero_centered,
                w1_gate_up="separated",
            )
            logger.info_once(
                "Muse Spark MegaMoE: MegaMoEV2 mtpr=%d", self.max_tok_per_rank
            )
            self._runtimes[key] = rt
        return rt

    def __call__(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        max_tokens: int,
    ) -> torch.Tensor:
        """This rank's MoE output rows: a view into the shared runtime's
        buffer, valid until the next layer's call. `max_tokens`: the rows of
        the largest EP rank, the same on every rank (it picks MegaMoEV2's
        route; MegaMoEGfx942 picks its own from each rank's rows)."""
        rt = self._runtime()
        rt.bind_weights(*self.weights)
        kwargs = {} if self.quant == "a8w8_ptpc" else {"max_tokens": max_tokens}
        return rt.forward(
            x.contiguous(),
            topk_weights.to(torch.float32).contiguous(),
            topk_ids.to(torch.int32).contiguous(),
            post_gemm2_rms_weight=self.norm_weight,
            post_gemm2_rms_eps=self.eps,
            **kwargs,
        )
