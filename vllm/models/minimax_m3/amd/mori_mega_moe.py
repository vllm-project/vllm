# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 routed MXFP4 experts on MoRI MegaMoE (ROCm gfx950)."""

import os
from collections.abc import Iterable
from typing import Any, NoReturn

import torch
import torch.distributed as dist
from torch import nn
from transformers import PreTrainedConfig

from vllm.config import VllmConfig
from vllm.distributed import get_ep_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.utils.math_utils import next_power_of_2
from vllm.utils.system_utils import set_env_var

logger = init_logger(__name__)

_SMALL_ROWS = 512
_VMM_HEADROOM = 512 << 20  # Communicator resources and VMM rounding.


def use_mori_mega_moe(vllm_config: VllmConfig) -> bool:
    """Validate the opt-in deployment once, before constructing any layers."""
    if vllm_config.kernel_config.moe_backend != "mori_mega_moe":
        return False

    from vllm.config.parallel import _ep_spans_hosts
    from vllm.platforms.rocm import on_gfx950

    def refuse(why: str) -> NoReturn:
        raise NotImplementedError(f"MiniMax M3 moe_backend=mori_mega_moe {why}.")

    if not on_gfx950():
        refuse("needs gfx950")
    pc = vllm_config.parallel_config
    if not pc.enable_expert_parallel:
        refuse("requires expert parallel (--enable-expert-parallel)")
    # Tokens are replicated across TP ranks; MegaMoE has no sequence-parallel
    # split. Each PP stage builds its own runtime on its own EP group.
    if pc.tensor_parallel_size != 1:
        refuse(
            "runs DP attention + EP: set --tensor-parallel-size 1 and "
            "scale with --data-parallel-size"
        )
    if pc.enable_eplb:
        refuse("does not support EPLB")
    if pc.use_ubatching:
        # Each call is a persistent grid that waits for its peers' grids.
        refuse("cannot overlap two micro-batches' MoE calls (--enable-dbo)")
    # Only DP ranks exchange the token counts used to select the collective.
    if pc.prefill_context_parallel_size != 1:
        refuse("requires PCP size 1")
    # MTP draft layers build their MoE without the MoRI runtime, and no other
    # MoE backend accepts moe_backend=mori_mega_moe. Refuse before loading.
    spec = vllm_config.speculative_config
    if (
        spec is not None
        and spec.draft_model_config is not None
        and spec.draft_model_config.hf_config.model_type == "minimax_m3_mtp"
    ):
        refuse("does not support MTP draft layers")
    ep_size = pc.data_parallel_size
    if _ep_spans_hosts(pc, ep_size):
        refuse("needs every EP rank on one host")
    # MoRI checks the EP size, dtype, token capacity and op arguments itself.
    logger.info_once("MiniMax M3: MoE layers run MoRI MegaMoE on EP%d", ep_size)
    return True


def _small_rows(ep_size: int, config: PreTrainedConfig) -> int:
    """Capacity supported by both the installed op and this GPU."""
    try:
        from mori.cco import cco
        from mori.ops.mega_moe.small import small_supported
    except ImportError:
        return 0
    props = torch.cuda.get_device_properties()
    supported = small_supported(
        world=ep_size,
        epr=config.num_local_experts // ep_size,
        hidden=config.hidden_size,
        inter=config.intermediate_size,
        topk=config.num_experts_per_tok,
        arch=props.gcnArchName.split(":")[0],
        num_cu=props.multi_processor_count,
        uncached=cco.window_uncached(),
    )
    if not supported:
        return 0
    # MoRI's explicit small-path override also applies to the fused instance.
    limit = os.environ.get("MM_SMALL", "").strip()
    return int(limit) if limit in ("0", "256") else _SMALL_ROWS


def _dp_max_tokens(capacity: int) -> int:
    # Without DP metadata, all ranks must still take the same collective.
    if is_forward_context_available():
        meta = get_forward_context().dp_metadata
        if meta is not None:
            return int(meta.num_tokens_across_dp_cpu.max())
    return capacity


def _shared_expert_weights(shared_experts: nn.Module) -> tuple[Any, str | None]:
    """Wrap shuffled FlyDSL weights or shuffle row-major MXFP8 weights once."""
    from mori.ops.mega_moe import MegaMoeSharedWeights, preshuffle_shared_weights

    from vllm.model_executor.kernels.linear.mxfp8.aiter import (
        AiterFlyDSLMxfp8LinearKernel,
        AiterTritonMxfp8LinearKernel,
        get_mxfp8_linear_kernel,
        row_major_weight,
    )
    from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (
        RocmDotScaledMxfp8LinearKernel,
    )

    supported = (
        AiterFlyDSLMxfp8LinearKernel,
        AiterTritonMxfp8LinearKernel,
        RocmDotScaledMxfp8LinearKernel,
    )
    gate_up, down = shared_experts.gate_up_proj, shared_experts.down_proj
    # The kernel decides the weight layout; MoRI checks the shapes. Exact
    # types: a subclass may shuffle the weights its own way at load.
    kernels = [type(get_mxfp8_linear_kernel(linear)) for linear in (gate_up, down)]
    for name, kernel in zip(("gate_up_proj", "down_proj"), kernels):
        if kernel not in supported:
            return None, f"{name} does not run an MXFP8 kernel MegaMoE can read"
    if all(kernel is AiterFlyDSLMxfp8LinearKernel for kernel in kernels):
        weights = MegaMoeSharedWeights.from_preshuffled(
            gate_up.weight, gate_up.weight_scale, down.weight, down.weight_scale
        )
    else:
        weights = preshuffle_shared_weights(
            row_major_weight(gate_up),
            gate_up.weight_scale,
            row_major_weight(down),
            down.weight_scale,
        )
    return weights, None


def _call(
    op: Any,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    weights: Any,
    max_tokens: int,
) -> torch.Tensor:
    # The op's buffers are created outside inference mode.
    with torch.inference_mode(False), torch.no_grad():
        return op(
            x,
            topk_weights,
            topk_ids,
            expert_weights=weights,
            out=torch.empty_like(x),
            max_tokens=max_tokens,
        )


class MoriMegaMoERuntime:
    """One communicator and one set of ops per model, shared by all MoE layers."""

    def __init__(self, config: PreTrainedConfig, max_rows: int) -> None:
        from mori.ops import mega_moe

        self.config = config
        ep_group = get_ep_group()
        self.ep_rank = ep_group.rank_in_group
        self.ep_size = ep_group.world_size
        self.max_num_tokens = max(next_power_of_2(max_rows), _SMALL_ROWS)
        self.small_rows = _small_rows(self.ep_size, config)
        # Until a layer's shared MLP turns out not to run a kernel MegaMoE reads.
        self.fuse_shared = bool(self.small_rows) and hasattr(
            mega_moe, "preshuffle_shared_weights"
        )
        self.comm: Any = None
        self.routed: Any = None
        self.fused: Any = None

    def initialize(self, weights: Any) -> None:
        """Allocate and warm up during memory profiling, before graph capture."""
        from mori.cco import Communicator, UniqueId
        from mori.ops.mega_moe import MegaMoeOp

        from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

        cpu_group = get_ep_group().cpu_group
        # Every layer has finalized its weights. The ranks load the same
        # checkpoint on the same GPUs, so they build the same ops.
        fuse = self.fuse_shared
        cfg = self.config
        shape = dict(
            experts=cfg.num_local_experts,
            topk=cfg.num_experts_per_tok,
            hidden=cfg.hidden_size,
            small=self.small_rows,
        )
        op_kwargs = dict(
            shape,
            inter=cfg.intermediate_size,
            act="swigluoai",
            swiglu_limit=cfg.swiglu_limit,
            swiglu_alpha=cfg.swiglu_alpha,
        )
        shared = dict(m_max=self.small_rows, shared_inter=cfg.intermediate_size)
        vmm = _VMM_HEADROOM + MegaMoeOp.vmm_bytes_for(
            self.ep_size, **shape, m_max=self.max_num_tokens
        )
        if fuse:
            vmm += MegaMoeOp.vmm_bytes_for(self.ep_size, **shape, **shared)
        uid = [bytes(Communicator.get_unique_id()) if self.ep_rank == 0 else None]
        dist.broadcast_object_list(uid, group_src=0, group=cpu_group)

        # Other MoRI contexts (e.g. KV transfer) must keep their SDMA setting.
        with set_env_var("MORI_ENABLE_SDMA", "1"):
            self.comm = Communicator.init(
                self.ep_size,
                self.ep_rank,
                UniqueId.from_bytes(uid[0]),
                per_rank_vmm=vmm,
            )
            # The cco fabric-handle probe can leave hipErrorNotSupported behind.
            CudaRTLibrary().cudaGetLastError()
            with torch.inference_mode(False), torch.no_grad():
                self.routed = MegaMoeOp(
                    self.comm, m_max=self.max_num_tokens, **op_kwargs
                )
                if fuse:
                    self.fused = MegaMoeOp(self.comm, **shared, **op_kwargs)
                for op in (self.routed, self.fused):
                    if op is not None:
                        op.self_test()
                        op.warmup(expert_weights=weights)
            torch.accelerator.synchronize()
        logger.info(
            "MoRI MegaMoE: EP%d, %d rows per rank, small path up to %d rows, "
            "fused shared expert: %s, cco %.2f GiB per rank",
            self.ep_size,
            self.max_num_tokens,
            self.small_rows,
            self.fused is not None,
            vmm / 2**30,
        )


class MiniMaxM3MoriMegaMoEExperts(nn.Module):
    """The local MXFP4 routed experts of one MiniMax-M3 layer."""

    def __init__(self, runtime: MoriMegaMoERuntime, prefix: str = "") -> None:
        super().__init__()
        self.runtime = runtime
        self.prefix = prefix
        config = runtime.config
        e = config.num_local_experts // runtime.ep_size
        self.experts_start_idx = runtime.ep_rank * e
        self.num_local_experts = e
        h, i = config.hidden_size, config.intermediate_size

        def make_param(*shape: int) -> nn.Parameter:
            return nn.Parameter(
                torch.zeros(e, *shape, dtype=torch.uint8), requires_grad=False
            )

        # MXFP4 codes (two a byte) and E8M0 1x32 scales; w13 rows are
        # [gate; up], the uninterleaved SwiGLU-OAI layout MegaMoE reads.
        self.w13_weight = make_param(2 * i, h // 2)
        self.w13_weight_scale = make_param(2 * i, h // 32)
        self.w2_weight = make_param(h, i // 2)
        self.w2_weight_scale = make_param(h, i // 32)
        self.weights: Any = None

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        """Per-expert `{e}.{w1,w2,w3}.{weight,weight_scale}` tensors; MegaMoE
        reads MXFP4 routed experts only."""
        i = self.runtime.config.intermediate_size
        if self.weights is not None:
            # finalize_weights() preshuffled these buffers in place with
            # their shapes unchanged. New raw bytes would pass the shape check
            # and finalize_weights() would not shuffle them again.
            raise NotImplementedError(
                f"{self.prefix}: MoRI MegaMoE does not support reloading "
                "experts: the weights were already preshuffled into the "
                "MegaMoE layout, so new checkpoint bytes would be read in the "
                "wrong layout"
            )
        for name, loaded_weight in weights:
            expert, _, rest = name.partition(".")
            shard_id, _, suffix = rest.partition(".")
            param_name = ("w2_" if shard_id == "w2" else "w13_") + suffix
            local_expert = int(expert) - self.experts_start_idx
            if 0 <= local_expert < self.num_local_experts:
                dst = getattr(self, param_name).data[local_expert]
                if shard_id == "w1":
                    dst = dst[:i]
                elif shard_id == "w3":
                    dst = dst[i:]
                src = loaded_weight.view(torch.uint8)
                if src.shape != dst.shape:
                    raise ValueError(
                        f"{self.prefix}: {name} is {tuple(loaded_weight.shape)} "
                        f"{loaded_weight.dtype}; MoRI MegaMoE reads MXFP4 bytes "
                        f"of shape {tuple(dst.shape)}"
                    )
                dst.copy_(src)
            yield param_name

    def finalize_weights(self, shared_experts: nn.Module) -> None:
        """Shuffle routed weights after the shared linears reach their final layout."""
        if self.weights is not None:
            return
        from mori.ops.mega_moe import preshuffle_weights

        runtime = self.runtime
        kwargs = {}
        if runtime.fuse_shared:
            shared, why = _shared_expert_weights(shared_experts)
            if shared is None:
                logger.info_once(
                    "MoRI MegaMoE: keeping the shared MLP separate: %s", why
                )
                runtime.fuse_shared = False
            else:
                kwargs["shared"] = shared
        self.weights = preshuffle_weights(
            self.w13_weight.data,
            self.w13_weight_scale.data,
            self.w2_weight.data,
            self.w2_weight_scale.data,
            **kwargs,
        )
        self.w13_weight.data = self.weights.w1
        self.w13_weight_scale.data = self.weights.w1_scale.view_as(
            self.w13_weight_scale
        )
        self.w2_weight.data = self.weights.w2
        self.w2_weight_scale.data = self.weights.w2_scale.view_as(self.w2_weight_scale)

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: nn.Module,
        shared_prequant: Any = None,
    ) -> torch.Tensor:
        runtime = self.runtime
        if runtime.routed is None:
            runtime.initialize(self.weights)
        max_tokens = _dp_max_tokens(runtime.max_num_tokens)
        fused = runtime.fused is not None and max_tokens <= runtime.small_rows
        out = _call(
            runtime.fused if fused else runtime.routed,
            hidden_states.contiguous(),
            topk_weights.float().contiguous(),
            topk_ids.int().contiguous(),
            self.weights,
            max_tokens,
        )
        if fused:
            return out
        if shared_prequant is not None:
            shared_experts.set_prequant(hidden_states, shared_prequant)
        return out.add_(shared_experts(hidden_states))
