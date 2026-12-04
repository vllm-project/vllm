# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer NVLinkOneSided experts for DeepSeek-V4.1 prefill and decode."""

import torch
import torch.distributed as dist
from torch import nn

import vllm.envs as envs
from vllm.config import CompilationMode, VllmConfig
from vllm.distributed import get_ep_group
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_MXFP4,
    DeepGemmMegaMoEExperts,
)
from vllm.platforms import current_platform

logger = init_logger(__name__)
_MAX_WORKSPACE_ROWS = 8192


def runtime_max_tokens(
    counts: torch.Tensor, local_rows: int, rank: int, world_size: int, capacity: int
) -> int:
    """Use the runner's agreed, padded CPU counts; never infer peers from local M."""
    if counts.device.type != "cpu" or counts.dtype not in (torch.int32, torch.int64):
        raise ValueError("Joint requires CPU integer DP token counts")
    if counts.ndim != 1 or counts.numel() != world_size:
        raise ValueError("Joint requires one token count per EP rank")
    sizes = counts.tolist()
    if not 0 <= rank < world_size or sizes[rank] != local_rows:
        raise ValueError("Joint DP metadata does not describe the local input rows")
    if min(sizes) < 0 or max(sizes) > capacity:
        raise ValueError("Joint DP token counts exceed the workspace capacity")
    return max(sizes)


def ep_slices(bound: int, rows: int, capacity: int):
    """Index local rows in the same EP calls, including the empty tail ranks."""
    for start in range(0, max(bound, 1), capacity):
        size = min(bound - start, capacity)
        yield slice(min(start, rows), min(start + size, rows)), size


def _validate_config(config: VllmConfig) -> None:
    p, c, m = config.parallel_config, config.compilation_config, config.model_config
    ep = get_ep_group()
    spec = config.speculative_config
    requirements = {
        "no KV transfer or non-DSpark draft": (
            config.kv_transfer_config is None
            and (spec is None or spec.method == "dspark")
        ),
        "B300 (SM103)": current_platform.is_device_capability(103),
        "TP1, PP1, CP1, DP=EP=2/4/8": (
            p.tensor_parallel_size == p.pipeline_parallel_size == 1
            and p.prefill_context_parallel_size == p.decode_context_parallel_size == 1
            and p.enable_expert_parallel
            and p.data_parallel_size == ep.world_size
            and ep.world_size in (2, 4, 8)
        ),
        "linear experts, no microbatching, EPLB, redundancy or fault tolerance": (
            not p.use_ubatching
            and not p.enable_eplb
            and p.expert_placement_strategy == "linear"
            and not p.eplb_config.num_redundant_experts
            and not p.enable_fault_tolerance
        ),
        "model execution without torch.compile": c.mode == CompilationMode.NONE,
        "no weight reload, sleep, LoRA or batch invariance": (
            config.weight_transfer_config is None
            and not m.enable_sleep_mode
            and config.lora_config is None
            and not envs.VLLM_BATCH_INVARIANT
        ),
        "ordinary checkpoint loading without expert-weight offload": (
            config.load_config.load_format in ("auto", "safetensors")
            and not config.offload_config.uva.cpu_offload_gb
            and not config.offload_config.prefetch.offload_group_size
        ),
        "one node": all(in_the_same_node_as(ep.cpu_group, source_rank=0)),
    }
    try:
        from flashinfer.moe_ep import (  # noqa: F401
            MoEEpMegaLayer,
            MoEEpTensors,
            PrequantizedMoEWeightsWithSharedExpert,
            Sm103_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig,
        )
    except ImportError:
        requirements["FlashInfer NVLinkOneSided MegaMoE API (#10057)"] = False
    missing = [key for key, ok in requirements.items() if not ok]
    supported = torch.tensor([not missing], dtype=torch.int32, device="cpu")
    dist.all_reduce(supported, op=dist.ReduceOp.MIN, group=ep.cpu_group)
    if not supported.item():
        raise ValueError(
            "Joint MoE requires "
            + ("; ".join(missing) or "the same supported configuration on every rank")
        )


class JointMegaMoEExperts(DeepGemmMegaMoEExperts):
    """Reuse vLLM's expert loader, then retain only Joint's transformed weights.

    Joint owns dispatch, GEMMs, the shared expert and combine at every batch size.
    """

    supports_deep_gemm_warmup = False

    def __init__(self, vllm_config: VllmConfig, *, max_num_tokens=None, **kwargs):
        capacity = (
            vllm_config.scheduler_config.max_num_batched_tokens
            if max_num_tokens is None
            else max_num_tokens
        )
        _validate_config(vllm_config)
        super().__init__(vllm_config, max_num_tokens=capacity, **kwargs)
        self.workspace_rows = min(1 << (capacity - 1).bit_length(), _MAX_WORKSPACE_ROWS)
        if (
            self.weight_format != MEGA_MOE_MXFP4
            or self.num_shared_experts != 1
            or self.shared_spec is None
            or self.shared_spec.dtype != torch.float8_e4m3fn
            or self.shared_spec.scale_group_k != 32
        ):
            raise ValueError(
                "Joint requires MXFP4 experts and one fused MXFP8 shared expert"
            )
        self.joint = None
        self._warmed = False

    @staticmethod
    def _kernel_layout_shard(dst, src, shard_id: str, is_scale: bool):
        # Keep checkpoint gate/up order until FlashInfer performs its one
        # transform. DeepGEMM's 8-row interleave and UTCCP are not Joint layouts.
        if shard_id == "w2":
            return dst, src
        half = 0 if shard_id == "w1" else 1
        rows = dst.shape[0] // 2
        return dst[half * rows : (half + 1) * rows], src

    @torch.no_grad()
    def process_weights_after_loading(self) -> None:
        if self.joint is not None:
            raise RuntimeError("Joint expert weight reload is not supported")
        from flashinfer.moe_ep import (
            BootstrapConfig,
            FleetParams,
            MegaConfig,
            MoEEpMegaLayer,
            PrequantizedMoEWeightsWithSharedExpert,
            Sm103_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig,
        )

        def scale(name):
            # The loader expands checkpoint block scales and packs four UE8M0
            # bytes into each int32; no numerical conversion is needed here.
            return getattr(self, name).data.contiguous().view(torch.uint8)

        pack = PrequantizedMoEWeightsWithSharedExpert(
            w13=self.w13_weight.data.view(torch.uint8),
            w2=self.w2_weight.data.view(torch.uint8),
            w13_scale=scale("w13_weight_scale"),
            w2_scale=scale("w2_weight_scale"),
            shared_w13=self.shared_l1_weight.data,
            shared_w2=self.shared_l2_weight.data,
            shared_w13_scale=scale("shared_l1_weight_scale"),
            shared_w2_scale=scale("shared_l2_weight_scale"),
        )
        ep = get_ep_group()
        self.joint = MoEEpMegaLayer(
            BootstrapConfig(
                world_size=ep.world_size,
                rank=ep.rank_in_group,
                device=torch.accelerator.current_device_index(),
                process_group=ep.device_group,
            ),
            FleetParams(
                num_experts=self.num_experts,
                max_tokens_per_rank=self.workspace_rows,
                token_hidden_size=self.hidden_size,
            ),
            pack,
            MegaConfig(
                megakernel=Sm103_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig(
                    intermediate_size=self.intermediate_size,
                    top_k=self.top_k,
                    activation_clamp=self.activation.clamp,
                    shared_expert="fp8_in_kernel",
                    shared_gate_up_clamp=self.activation.clamp,
                    shared_bf16_rounding=False,
                    routing_weights_after_fc2=False,
                    reduce_topk_in_kernel=False,
                ),
                quantize_input=True,
            ),
        )
        del pack
        # Loader bookkeeping can still reference Parameters. Empty their
        # storage too; keeping the old layout is not a prefill fallback.
        for name, param in list(self.named_parameters(recurse=False)):
            param.data = torch.empty(0, dtype=param.dtype, device=param.device)
            delattr(self, name)
        logger.info_once(
            "Joint MoE: one transformed weight layout per layer; "
            "workspace capacity %d tokens per EP rank, runtime-selected tactics.",
            self.workspace_rows,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: nn.Module | None = None,
    ) -> torch.Tensor:
        from flashinfer.moe_ep import MoEEpTensors

        if self.joint is None:
            raise RuntimeError("Joint weights have not been processed")
        if shared_experts is not None:
            raise ValueError("Joint already includes the shared expert")
        context = get_forward_context()
        if context.dp_metadata is None:
            raise ValueError(
                "Joint requires synchronized DP metadata, including warmup"
            )
        ep = get_ep_group()
        rows = hidden_states.shape[0]
        bound = runtime_max_tokens(
            context.dp_metadata.num_tokens_across_dp_cpu,
            rows,
            ep.rank_in_group,
            ep.world_size,
            self.max_num_tokens,
        )
        if self.capture_fn is not None:
            self.capture_fn(topk_ids)
        if envs.VLLM_MOE_SKIP_PADDING and context.is_padding is not None:
            topk_ids = topk_ids.masked_fill(context.is_padding[:rows, None], -1)
        if bound <= self.workspace_rows:
            return self._launch(
                MoEEpTensors(
                    hidden_states=hidden_states,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    runtime_max_tokens_per_rank=bound,
                )
            )

        # MoE is row-local after routing. Ranks with an empty slice must
        # still enter Joint to service remote expert routes.
        output = torch.empty_like(hidden_states)
        for part, peer_max in ep_slices(bound, rows, self.workspace_rows):
            self._launch(
                MoEEpTensors(
                    hidden_states=hidden_states[part],
                    topk_ids=topk_ids[part],
                    topk_weights=topk_weights[part],
                    runtime_max_tokens_per_rank=peer_max,
                    output=output[part],
                )
            )
        return output

    def _launch(self, tensors):
        assert self.joint is not None
        # Empty ranks must take the same calls. Warmup also compiles the large
        # workspace's small-batch tactics before any FULL graph is captured.
        if not self._warmed:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Joint must run eagerly on every EP rank before capture"
                )
            self.joint.warmup(tensors)
            self._warmed = True
        # Keep the result alive independently of the next pooled workspace launch.
        return self.joint.forward(tensors)


class JointDSparkMegaMoEExperts(JointMegaMoEExperts):
    def __init__(self, vllm_config: VllmConfig, **kwargs):
        from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig

        spec = vllm_config.speculative_config
        assert spec is not None and spec.method == "dspark"
        speculator = spec.speculator_config
        assert isinstance(speculator, DFlashSpeculatorConfig)
        # Context KV bypasses draft MoE. The FULL query graphs are capped at
        # max_num_seqs groups, including padding. Joint uses power-of-two tactics.
        rows = vllm_config.scheduler_config.max_num_seqs * speculator.num_query_tokens
        super().__init__(
            vllm_config, max_num_tokens=1 << (rows - 1).bit_length(), **kwargs
        )
