# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routed experts of a DP + EP instance on DeepGEMM MegaMoE.

It is the default (`--moe-backend auto` or `deep_gemm_mega_moe`) wherever it
runs: SM100 with data + expert parallelism. MegaMoE runs the dispatch, both
expert GEMMs and the combine in one kernel, which overlaps the NVLink traffic
with the GEMMs; the stock path runs an all-gather, the TRTLLM-Gen experts and a
reduce-scatter back to back.

MegaMoE takes MXFP8 or NVFP4 (NVFP4-expert checkpoints) weights in its own
layout, and the routed experts do not fit
twice in memory, so the TRTLLM-Gen layout is never built: the instance
cannot run the stock MoE afterwards. It serves prefill and decode, so it
suits disaggregated prefill and decode instances and colocated serving. The
checkpoint weights and scales are rewritten in place of the stock weights, one
layer at a time. The shared expert runs in the same launch where the kernel
supports it.
"""

import types
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any, cast

import torch
import torch.nn as nn

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.config import VllmConfig
from vllm.distributed import get_ep_group
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_MXFP8,
    MEGA_MOE_NVFP4,
    DeepGemmMegaMoEExperts,
    MegaMoEActivation,
    MegaMoEWeightFormat,
)
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MoE
from vllm.platforms import current_platform

logger = init_logger(__name__)


MEGA_MOE_BACKEND = "deep_gemm_mega_moe"


def ep_mega_moe_enabled(vllm_config: VllmConfig) -> bool:
    """Whether the routed experts run on MegaMoE: requested with
    `--moe-backend deep_gemm_mega_moe`, or by default on a DP + EP instance
    that can run it."""
    extra = vllm_config.additional_config
    if isinstance(extra, dict) and "prefill_backend" in extra:
        raise ValueError(
            "additional_config prefill_backend was replaced by "
            f"--moe-backend {MEGA_MOE_BACKEND} (the default)."
        )
    backend = vllm_config.kernel_config.moe_backend
    if backend not in ("auto", MEGA_MOE_BACKEND):
        return False
    parallel = vllm_config.parallel_config
    # A 128x128 block-FP8 checkpoint also reports `fp8`, and MegaMoE would read
    # its FP32 block scales as powers of two. Workers keep the block size only on
    # `quant_config`, which is not resolved yet when selection first runs.
    model_config = vllm_config.model_config
    if vllm_config.quant_config is None:
        quant_cfg = model_config.model_arch_config.quantization_config or {}
        weight_block_size = quant_cfg.get("weight_block_size")
    else:
        weight_block_size = getattr(vllm_config.quant_config, "weight_block_size", None)
    missing = [
        need
        for need, ok in {
            "an SM100-family GPU": current_platform.is_device_capability_family(100),
            "data/pcp + expert parallel without tensor parallel": (
                parallel.enable_expert_parallel
                and (
                    parallel.data_parallel_size
                    * getattr(parallel, "prefill_context_parallel_size", 1)
                    > 1
                )
                and parallel.tensor_parallel_size == 1
            ),
            "VLLM_BATCH_INVARIANT unset": not envs.VLLM_BATCH_INVARIANT,
            "1x32 block-FP8 or compressed-tensors NVFP4 expert weights": (
                model_config.quantization not in ("mxfp8", "modelopt_mxfp8")
                and not (
                    model_config.quantization == "fp8" and weight_block_size != [1, 32]
                )
            ),
        }.items()
        if not ok
    ]
    if backend == "auto":
        return not missing
    if missing:
        raise ValueError(
            f"--moe-backend {MEGA_MOE_BACKEND} needs {'; '.join(missing)}."
        )
    return True


@contextmanager
def stock_moe_backend(vllm_config: VllmConfig) -> Generator[None]:
    """Build the stock `FusedMoE` (which holds the checkpoint weights until
    MegaMoE replaces it) with `auto` experts: the stock quantization methods
    do not take `deep_gemm_mega_moe`."""
    kernel = vllm_config.kernel_config
    if kernel.moe_backend != MEGA_MOE_BACKEND:
        yield
        return
    kernel.moe_backend = "auto"
    try:
        yield
    finally:
        kernel.moe_backend = MEGA_MOE_BACKEND


_MXFP8_SHARED = MEGA_MOE_MXFP8.shared[0]


def _kernel_fuses_shared_expert(weight_format: MegaMoEWeightFormat) -> bool:
    fmt = types.SimpleNamespace(weight_format=weight_format)
    return DeepGemmMegaMoEExperts._kernel_fuses_shared_experts(
        cast(Any, fmt), _MXFP8_SHARED
    )


class _SharedFusedMegaExperts(DeepGemmMegaMoEExperts):
    """Fuses an MXFP8 shared MLP."""

    def _fusable_shared_experts(self, shared_experts):
        size = shared_experts.down_proj.weight.shape[-1]
        assert size % self.intermediate_size == 0
        return size // self.intermediate_size, _MXFP8_SHARED


def _exponents(scale: torch.Tensor) -> torch.Tensor:
    """E8M0 bytes of UE8M0 scales, stored as E8M0 or as power-of-two FP32."""
    if scale.dtype == torch.float8_e8m0fnu:
        return scale.view(torch.uint8)
    return (scale.contiguous().view(torch.int32) >> 23).to(torch.uint8)


class _MegaExperts:
    """Builds the MegaMoE experts from the loaded MXFP8 or NVFP4 weights of
    one stock `FusedMoE` layer, replacing them."""

    def __init__(self, moe: DeepseekV2MoE, vllm_config: VllmConfig, prefix: str):
        self.moe = moe
        self.vllm_config = vllm_config
        self.prefix = prefix
        self.mega: DeepGemmMegaMoEExperts | None = None
        # Shared MLP linears to fuse, by role, with their weights and scales.
        self.shared: dict[str, tuple[nn.Module, torch.Tensor, torch.Tensor]] = {}
        self.fuse_shared = False

    def stash_shared(self, shared: nn.Module) -> None:
        """Keep the shared MLP's MXFP8 weights for the fused launch instead of
        preparing them for its own GEMMs (the shared MLP's linears are
        processed before the routed experts)."""
        self.fuse_shared = True
        for role, linear in (("l1", shared.gate_up_proj), ("l2", shared.down_proj)):

            def keep(layer: nn.Module, role: str = role) -> None:
                w, s = layer.weight.data, layer.weight_scale_inv.data
                self.shared[role] = (layer, w, s)

            linear.quant_method.process_weights_after_loading = keep

    def _new_mega(
        self, layer: nn.Module, num_local: int, hidden: int, inter: int, fmt, device
    ) -> DeepGemmMegaMoEExperts:
        ep = get_ep_group()
        fused = self.moe.shared_experts if self.fuse_shared else None
        assert fused is None or len(self.shared) == 2, "shared MLP not loaded yet"
        cls = DeepGemmMegaMoEExperts if fused is None else _SharedFusedMegaExperts
        with torch.device(device):
            return cls(
                self.vllm_config,
                num_experts=num_local * ep.world_size,
                num_local_experts=num_local,
                experts_start_idx=ep.rank_in_group * num_local,
                num_logical_experts=self.moe.n_logical_experts,
                top_k=layer.top_k,
                hidden_size=hidden,
                intermediate_size=inter,
                activation=MegaMoEActivation("swiglu"),
                weight_format=fmt,
                shared_experts=fused,
                prefix=f"{self.prefix}.mega_experts",
            )

    def build(self, layer: nn.Module) -> None:
        if hasattr(layer, "w13_weight_packed"):
            self._build_nvfp4(layer)
        else:
            self._build_mxfp8(layer)
        if self.fuse_shared:
            assert self.mega is not None
            self._load_shared(self.mega)

    def _build_nvfp4(self, layer: nn.Module) -> None:
        """Load compressed-tensors NVFP4 experts (packed E2M1, E4M3 1x16 block
        scales, FP32 global scales) as they were read from the checkpoint."""
        w13, w2 = layer.w13_weight_packed.data, layer.w2_weight_packed.data
        num_local, two_i, half_hidden = w13.shape
        inter = two_i // 2
        mega = self._new_mega(
            layer, num_local, 2 * half_hidden, inter, MEGA_MOE_NVFP4, w13.device
        )
        s13, s2 = layer.w13_weight_scale.data, layer.w2_weight_scale.data
        g13 = 1.0 / layer.w13_weight_global_scale.data.float()
        g2 = 1.0 / layer.w2_weight_global_scale.data.float()
        a2 = 1.0 / layer.w2_input_global_scale.data.float()
        start = mega.experts_start_idx
        for e in range(num_local):
            expert = start + e
            for i, (shard, rows) in enumerate(
                (("w1", slice(0, inter)), ("w3", slice(inter, two_i)))
            ):
                for name, src in (
                    ("w13_weight", w13[e, rows]),
                    ("w13_weight_scale", s13[e, rows]),
                    ("w13_weight_scale_2", g13[e, i]),
                ):
                    mega.weight_loader(getattr(mega, name), src, name, shard, expert)
            for name, src in (
                ("w2_weight", w2[e]),
                ("w2_weight_scale", s2[e]),
                ("w2_weight_scale_2", g2[e]),
                ("w2_input_scale", a2[e]),
            ):
                mega.weight_loader(getattr(mega, name), src, name, "w2", expert)
        # One L2 activation scale per launch: this rank saw only its own
        # experts' input scales, so take the max over the EP group.
        l2 = torch.tensor([mega.l2_activation_scale], device=w13.device)
        torch.distributed.all_reduce(
            l2, op=torch.distributed.ReduceOp.MAX, group=get_ep_group().device_group
        )
        mega.l2_activation_scale = float(l2)
        for name, param in list(layer.named_parameters(recurse=False)):
            if name.startswith(("w13_", "w2_")):
                param.data = torch.empty(0, device=w13.device)
        self.mega = mega

    def _build_mxfp8(self, layer: nn.Module) -> None:
        w13, w2 = layer.w13_weight.data, layer.w2_weight.data
        s13, s2 = layer.w13_weight_scale_inv.data, layer.w2_weight_scale_inv.data
        e13, e2 = _exponents(s13), _exponents(s2)
        num_local, two_i, hidden = w13.shape
        inter = two_i // 2
        mega = self._new_mega(
            layer, num_local, hidden, inter, MEGA_MOE_MXFP8, w13.device
        )
        bi = e13.shape[1] // 2
        for e in range(num_local):
            for shard, rows, srows in (
                ("w1", slice(0, inter), slice(0, bi)),
                ("w3", slice(inter, two_i), slice(bi, 2 * bi)),
            ):
                mega._load_weight(mega.w13_weight.data[e], w13[e, rows], shard, False)
                mega._load_weight(
                    mega.w13_weight_scale.data[e], e13[e, srows], shard, True
                )
            mega._load_weight(mega.w2_weight.data[e], w2[e], "w2", False)
            mega._load_weight(mega.w2_weight_scale.data[e], e2[e], "w2", True)
        for name in (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale_inv",
            "w2_weight_scale_inv",
        ):
            getattr(layer, name).data = torch.empty(0, device=w13.device)
        self.mega = mega

    def _load_shared(self, mega: DeepGemmMegaMoEExperts) -> None:
        (l1, w13, s13), (l2, w2, s2) = self.shared["l1"], self.shared["l2"]
        e13, e2 = _exponents(s13), _exponents(s2)
        inter, bi = w2.shape[-1], e13.shape[0] // 2
        for shard, rows, srows in (
            ("w1", slice(0, inter), slice(0, bi)),
            ("w3", slice(inter, 2 * inter), slice(bi, 2 * bi)),
        ):
            mega._load_weight(mega.shared_l1_weight.data, w13[rows], shard, False)
            mega._load_weight(mega.shared_l1_weight_scale.data, e13[srows], shard, True)
        mega._load_weight(mega.shared_l2_weight.data, w2, "w2", False)
        mega._load_weight(mega.shared_l2_weight_scale.data, e2, "w2", True)
        for linear in (l1, l2):
            linear.weight.data = torch.empty(0, device=w2.device)
            linear.weight_scale_inv.data = torch.empty(0, device=w2.device)
        self.shared.clear()

    # EPLB reaches the experts through ``moe_layers`` before they are built.
    @property
    def eplb_state(self):
        assert self.mega is not None
        return self.mega.eplb_state

    def set_eplb_state(self, *args, **kwargs) -> None:
        assert self.mega is not None
        self.mega.set_eplb_state(*args, **kwargs)

    def get_expert_weights(self) -> list[torch.Tensor]:
        assert self.mega is not None
        return self.mega.get_expert_weights()

    def update_expert_map(self) -> None:
        pass


def install_ep_mega_moe(
    moe: DeepseekV2MoE, vllm_config: VllmConfig, prefix: str
) -> None:
    """Run `moe`'s routed experts on MegaMoE once the weights are loaded."""
    logger.info_once("GLM Loop: routed experts run on DeepGEMM MegaMoE.")
    holder = _MegaExperts(moe, vllm_config, prefix)
    routed = moe.experts.routed_experts
    method = cast(Any, routed.quant_method)
    method.process_weights_after_loading = holder.build
    # The stock experts are never built, so nothing (e.g. the DeepGEMM warmup)
    # may read their kernel config.
    method.get_fused_moe_quant_config = lambda layer: None
    gate, shared = moe.gate, moe.shared_experts
    fmt = MEGA_MOE_NVFP4 if hasattr(routed, "w13_weight_packed") else MEGA_MOE_MXFP8
    if shared is not None and _kernel_fuses_shared_expert(fmt):
        holder.stash_shared(shared)
        shared = None
    top_k = routed.top_k
    scale = moe.routed_scaling_factor

    def forward(
        hidden_states: torch.Tensor, already_sequence_parallel: bool = False
    ) -> torch.Tensor:
        assert holder.mega is not None and not already_sequence_parallel
        x = hidden_states.view(-1, hidden_states.shape[-1])
        logits, _ = gate(x)
        weights, ids = ops.grouped_topk(
            logits.float(),
            1,
            1,
            top_k,
            True,
            scale,
            gate.e_score_correction_bias,
            1,
            get_moe_padding_mask(x.shape[0]),
        )
        out = holder.mega(x, weights, ids)
        if shared is not None:
            out += shared(x)
        return out.view_as(hidden_states)

    cast(Any, moe).forward = forward
    moe._glm_loop_ep_mega = holder
