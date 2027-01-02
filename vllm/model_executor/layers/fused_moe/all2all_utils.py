# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import get_current_vllm_config
from vllm.distributed import (
    GroupCoordinator,
    get_ep_group,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    AllToAllBatchedPrepareAndFinalize,
    BatchedPrepareAndFinalize,
    make_moe_prepare_and_finalize_naive_dp_ep,
    make_moe_prepare_and_finalize_no_dp_ep,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_nvlink_one_sided import (  # noqa: E501
    FlashInferNVLinkOneSidedPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_nvlink_two_sided import (  # noqa: E501
    FlashInferNVLinkTwoSidedPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.passthrough import (
    PassThroughPrepareAndFinalize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.platforms import current_platform
from vllm.utils.import_utils import (
    has_deep_ep,
    has_deep_ep_v2,
    has_mooncake_ep,
    has_mooncake_ep_v2,
    has_moonep,
    has_mori,
    has_nixl_ep,
    mori_epv2_has_own_sdma_queue,
    mori_epv2_has_segmented_recv,
)
from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from flashinfer.fused_moe import QuantFormat


@dataclass(frozen=True, slots=True)
class FlashInferOneSidedDispatchLayout:
    dispatch_format: "QuantFormat"
    extra_payload_bytes_per_token: int = 0


def flashinfer_one_sided_dispatch_layout(
    hidden_dim: int,
    quant_config: FusedMoEQuantConfig,
    input_dtype: torch.dtype | None = None,
) -> FlashInferOneSidedDispatchLayout:
    """Return the one-sided activation payload layout."""
    if input_dtype is not None and input_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            "flashinfer_nvlink_one_sided unpacked inputs must be float16 "
            f"or bfloat16, got {input_dtype}"
        )

    from flashinfer.fused_moe import QuantFormat

    if input_dtype is not None:
        return FlashInferOneSidedDispatchLayout(
            QuantFormat.FP16 if input_dtype == torch.float16 else QuantFormat.BF16
        )
    if quant_config.quant_dtype is None:
        return FlashInferOneSidedDispatchLayout(QuantFormat.BF16)
    if quant_config.quant_dtype == "nvfp4":
        return FlashInferOneSidedDispatchLayout(QuantFormat.NVFP4)
    if quant_config.quant_dtype == "mxfp8":
        align = quant_config.mx_alignment
        padded_k = (
            ((hidden_dim + align - 1) // align) * align if align > 0 else hidden_dim
        )
        # FI accounts for the logical row's scales; include vLLM's padding.
        extra_scale_bytes = padded_k // 32 - (hidden_dim + 31) // 32
        return FlashInferOneSidedDispatchLayout(
            QuantFormat.MXFP8, max(0, extra_scale_bytes)
        )
    if (
        quant_config.use_fp8_w8a8
        and quant_config.quant_dtype == current_platform.fp8_dtype()
        and quant_config.block_shape == [128, 128]
    ):
        if hidden_dim % 128 != 0:
            raise NotImplementedError(
                "flashinfer_nvlink_one_sided DeepSeek Blockwise FP8 dispatch "
                f"requires hidden_dim divisible by 128; got {hidden_dim}"
            )
        return FlashInferOneSidedDispatchLayout(QuantFormat.DeepSeekFp8)
    raise NotImplementedError(
        "flashinfer_nvlink_one_sided dispatch supports nvfp4, mxfp8, "
        "DeepSeek Blockwise FP8 (E4M3 with FP32 1x128 scales), and bf16 "
        "(quant_dtype=None) today; got "
        f"quant_dtype={quant_config.quant_dtype!r}, "
        f"use_fp8_w8a8={quant_config.use_fp8_w8a8!r}, "
        f"block_shape={quant_config.block_shape!r}"
    )


logger = init_logger(__name__)

if current_platform.is_cuda_alike():
    if has_deep_ep():
        from .prepare_finalize.deepep_ht import DeepEPHTPrepareAndFinalize
        from .prepare_finalize.deepep_ll import (
            DEEPEP_QUANT_BLOCK_SHAPE,
            DeepEPLLPrepareAndFinalize,
        )
    if has_deep_ep_v2():
        from .prepare_finalize.deepep_v2 import DeepEPV2PrepareAndFinalize
    if has_mori():
        from .prepare_finalize.mori import MoriPrepareAndFinalize
        from .prepare_finalize.mori_epv2 import MoriEPv2PrepareAndFinalize
    if has_mooncake_ep():
        from .prepare_finalize.mooncake_ep import (
            MOONCAKE_EP_QUANT_BLOCK_SHAPE,
            MooncakeEPPrepareAndFinalize,
        )
    if has_nixl_ep():
        from .prepare_finalize.nixl_ep import (
            NIXL_EP_QUANT_BLOCK_SHAPE,
            NixlEPPrepareAndFinalize,
        )
    if has_moonep():
        from .prepare_finalize.moonep import (
            MOONEP_DEFAULT_NUM_PREFETCH_SLOTS,
            MOONEP_DEFAULT_NUM_SMS,
            MOONEP_DEFAULT_TOKEN_PADDING,
            MoonEPPrepareAndFinalize,
        )

if has_mooncake_ep_v2():
    from .prepare_finalize.mooncake_ep_v2 import (
        MooncakeEPV2PrepareAndFinalize,
    )


def get_ep_all2all_manager(
    ep_group: GroupCoordinator | None = None,
) -> Any:
    if ep_group is None:
        ep_group = get_ep_group()
    device_communicator = ep_group.device_communicator
    assert device_communicator is not None
    all2all_manager = device_communicator.all2all_manager
    assert all2all_manager is not None
    return all2all_manager


def maybe_roundup_layer_hidden_size(
    hidden_size: int,
    act_dtype: torch.dtype,
    moe_parallel_config: FusedMoEParallelConfig,
) -> int:
    """Given layer hidden size and MoE configurations, round up hidden_size
    if necessary.

    Args:
        hidden_size: Layer hidden-size
        act_dtype: Data type of the layer activations.
        moe_parallel_config: Fused MoE parallelization strategy configuration.

    Return:
        Rounded up hidden_size if rounding up is required based on the configs
        and all2all backend.
        Original hidden size otherwise.

    """
    if moe_parallel_config.use_deepep_ht_kernels:
        hidden_size = DeepEPHTPrepareAndFinalize.maybe_roundup_layer_hidden_size(
            hidden_size, act_dtype
        )

    if moe_parallel_config.use_deepep_ll_kernels:
        hidden_size = DeepEPLLPrepareAndFinalize.maybe_roundup_layer_hidden_size(
            hidden_size
        )

    if moe_parallel_config.use_deepep_v2_kernels:
        hidden_size = DeepEPV2PrepareAndFinalize.maybe_roundup_layer_hidden_size(
            hidden_size, act_dtype
        )

    if moe_parallel_config.use_mooncake_ep_v2_kernels:
        hidden_size = MooncakeEPV2PrepareAndFinalize.maybe_roundup_layer_hidden_size(
            hidden_size, act_dtype
        )

    if moe_parallel_config.use_nixl_ep_kernels:
        hidden_size = NixlEPPrepareAndFinalize.maybe_roundup_layer_hidden_size(
            hidden_size
        )

    return hidden_size


def _mori_ubatch_max_tokens(max_num_tokens: int, num_ubatches: int) -> int:
    """Most tokens a later DBO microbatch holds on one rank.

    DBO cuts each rank's padded N <= max_num_tokens tokens at multiples of
    N // n (n = num_ubatches), or of q * (N // (q * n)) for uniform q-token
    queries, so a later microbatch holds fewer than N / n + (n - 1) * q.
    """
    if num_ubatches <= 1:
        return max_num_tokens
    spec_config = get_current_vllm_config().speculative_config
    q = 1
    if spec_config is not None and spec_config.num_speculative_tokens:
        q += spec_config.num_speculative_tokens
    bound = cdiv(max_num_tokens, num_ubatches) + (num_ubatches - 1) * q
    return min(max_num_tokens, bound)


def _make_mori_epv2_ops(
    all2all_manager: Any, all_to_all_args: dict[str, Any]
) -> list[Any]:
    """One MORI EPv2 op per DBO microbatch, or a single op without DBO.

    Microbatch 0's op also serves unsplit steps and keeps the full size; the
    later ones are sized to a microbatch's share.
    """
    from vllm.v1.worker.ubatch_utils import get_num_ubatches

    num_ops = get_num_ubatches(get_current_vllm_config().parallel_config)
    later_args = {
        **all_to_all_args,
        "max_num_inp_token_per_rank": _mori_ubatch_max_tokens(
            all_to_all_args["max_num_inp_token_per_rank"], num_ops
        ),
    }
    return [all2all_manager.get_handle({**all_to_all_args, "ubatch_id": 0})] + [
        all2all_manager.get_handle({**later_args, "ubatch_id": i})
        for i in range(1, num_ops)
    ]


# Elements per E8M0 exponent in AITER's per_1x32 MXFP8 activation quant.
MXFP8_GROUP_SIZE = 32


def maybe_make_prepare_finalize(
    moe: FusedMoEConfig,
    quant_config: FusedMoEQuantConfig | None,
    routing_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    allow_new_interface: bool = False,
    use_monolithic: bool = False,
    all2all_manager: Any | None = None,
    input_dtype: torch.dtype | None = None,
    expert_input_alignment: int = 1,
) -> FusedMoEPrepareAndFinalize | None:
    if moe.moe_parallel_config.use_passthrough_all2all:
        # The experts dispatch and combine themselves, in every EP topology.
        return PassThroughPrepareAndFinalize()

    if not moe.moe_parallel_config.use_all2all_kernels:
        if not allow_new_interface:
            return None

        # Opt-in XPU batched path: reorganize tokens into E x T x K locally
        # (no all-to-all) so BatchedTritonExperts (moe_mmk TD) can run.
        if current_platform.is_xpu() and moe.moe_backend == "batched_triton":
            return BatchedPrepareAndFinalize(
                max_num_tokens=moe.max_num_tokens,
                num_local_experts=moe.num_local_experts,
                num_dispatchers=1,
                rank=moe.moe_parallel_config.ep_rank,
            )

        # For DP/TP case, fall back to naive P/F.
        if moe.moe_parallel_config.dp_size > 1:
            logger.info_once(
                "Detected DP deployment with no --enable-expert-parallel. "
                "Falling back to AllGather+ReduceScatter dispatch/combine."
            )
            if all2all_manager is None:
                all2all_manager = get_ep_all2all_manager()
            return make_moe_prepare_and_finalize_naive_dp_ep(
                is_sequence_parallel=moe.moe_parallel_config.is_sequence_parallel,
                num_dispatchers=all2all_manager.world_size,
                use_monolithic=use_monolithic,
            )
        else:
            return make_moe_prepare_and_finalize_no_dp_ep(use_monolithic)

    if all2all_manager is None:
        all2all_manager = get_ep_all2all_manager()

    prepare_finalize: FusedMoEPrepareAndFinalize | None = None

    if moe.use_deepep_ht_kernels:
        assert moe.dp_size == all2all_manager.dp_world_size

        all_to_all_args: dict[str, Any] = dict()
        handle = all2all_manager.get_handle(all_to_all_args)
        prepare_finalize = DeepEPHTPrepareAndFinalize(
            handle,
            num_dispatchers=all2all_manager.world_size,
            dp_size=all2all_manager.dp_world_size,
            rank_expert_offset=all2all_manager.rank * moe.num_local_experts,
        )

    elif moe.use_deepep_ll_kernels:
        assert quant_config is not None
        global_to_physical = physical_to_global = local_expert_global_ids = None
        if routing_tables is not None:
            (
                global_to_physical,
                physical_to_global,
                local_expert_global_ids,
            ) = routing_tables
        all_to_all_args = dict(
            max_num_tokens_per_dp_rank=moe.max_num_tokens,
            token_hidden_size=moe.hidden_dim,
            num_ep_ranks=all2all_manager.world_size,
            num_global_experts=moe.num_experts,
            num_local_experts=moe.num_experts // all2all_manager.world_size,
        )
        handle = all2all_manager.get_handle(all_to_all_args)

        # Note: We may want to use FP8 dispatch just to reduce
        # data movement.
        use_fp8_dispatch = (
            quant_config.quant_dtype == current_platform.fp8_dtype()
            and quant_config.block_shape == DEEPEP_QUANT_BLOCK_SHAPE
        )

        prepare_finalize = DeepEPLLPrepareAndFinalize(
            handle,
            max_tokens_per_rank=moe.max_num_tokens,
            num_dispatchers=all2all_manager.world_size,
            use_fp8_dispatch=use_fp8_dispatch,
            global_to_physical=global_to_physical,
            physical_to_global=physical_to_global,
            local_expert_global_ids=local_expert_global_ids,
        )
    elif moe.use_deepep_v2_kernels or moe.use_mooncake_ep_v2_kernels:
        assert moe.dp_size == all2all_manager.dp_world_size

        use_fp8_dispatch = (
            quant_config is not None
            and quant_config.quant_dtype == current_platform.fp8_dtype()
            and quant_config.is_block_quantized
        )
        all_to_all_args = dict(
            num_max_tokens_per_rank=moe.max_num_tokens,
            hidden=moe.hidden_dim,
            num_topk=moe.experts_per_token,
            num_experts=moe.num_experts,
            use_fp8_dispatch=use_fp8_dispatch,
        )
        handle = all2all_manager.get_handle(all_to_all_args)
        kernel_config = get_current_vllm_config().kernel_config
        pf_cls = (
            MooncakeEPV2PrepareAndFinalize
            if moe.use_mooncake_ep_v2_kernels
            else DeepEPV2PrepareAndFinalize
        )
        prepare_finalize = pf_cls(
            buffer=handle,
            num_dispatchers=all2all_manager.world_size,
            dp_size=all2all_manager.dp_world_size,
            rank_expert_offset=all2all_manager.rank * moe.num_local_experts,
            num_experts=moe.num_experts,
            num_topk=moe.experts_per_token,
            use_fp8_dispatch=use_fp8_dispatch,
            sp_size=moe.moe_parallel_config.sp_size,
            do_expand=kernel_config.deepep_v2_do_expand,
            do_cpu_sync=kernel_config.deepep_v2_do_cpu_sync,
            expert_alignment=expert_input_alignment,
        )

    elif moe.use_moonep_kernels:
        all_to_all_args = dict(
            max_num_tokens_per_dp_rank=moe.max_num_tokens,
            token_hidden_size=moe.hidden_dim,
            num_topk=moe.experts_per_token,
            num_global_experts=moe.num_experts,
            num_prefetch_slots=MOONEP_DEFAULT_NUM_PREFETCH_SLOTS,
            token_padding=MOONEP_DEFAULT_TOKEN_PADDING,
            num_sms=MOONEP_DEFAULT_NUM_SMS,
        )
        handle = all2all_manager.get_handle(all_to_all_args)

        # The [E+B] weight layout is picked up from the experts (their
        # process_weights_after_loading hook) once the layer has loaded and
        # converted its weights.
        prepare_finalize = MoonEPPrepareAndFinalize(
            buffer_pool=handle,
            max_tokens_per_rank=moe.max_num_tokens,
            num_dispatchers=all2all_manager.world_size,
            num_global_experts=moe.num_experts,
        )

    elif moe.use_mori_epv2_kernels:
        num_local_experts = moe.num_experts // all2all_manager.world_size
        # MORI EPv2 routes expert e to rank e // num_local_experts, so every rank
        # must hold the same number of experts.
        if num_local_experts * all2all_manager.world_size != moe.num_experts:
            raise ValueError(
                f"MORI EPv2 needs the {moe.num_experts} experts to split evenly "
                f"over {all2all_manager.world_size} expert-parallel ranks"
            )
        all_to_all_args = dict(
            hidden_dim=moe.hidden_dim,
            max_num_inp_token_per_rank=moe.max_num_tokens,
            num_experts_per_rank=num_local_experts,
            num_experts_per_token=moe.experts_per_token,
        )
        async_ll = get_current_vllm_config().parallel_config.mori_epv2_async_ll
        if async_ll:
            # Only MORI's hip backend has the AsyncLL kernels.
            all_to_all_args.update(
                async_ll=True, async_ll_transport="sdma", kernel_backend="hip"
            )
            # DBO issues both microbatches on one stream: one SDMA queue per op.
            if mori_epv2_has_own_sdma_queue():
                all_to_all_args.update(async_ll_own_sdma_queue=True)
            # Where the op supports it, MORI lands each source's rows in its own
            # segment and the experts read them in place, skipping the copy
            # into a compact buffer.
            if mori_epv2_has_segmented_recv():
                all_to_all_args.update(async_ll_recv_layout="auto")
        prepare_finalize = MoriEPv2PrepareAndFinalize(
            _make_mori_epv2_ops(all2all_manager, all_to_all_args),
            max_tokens_per_rank=moe.max_num_tokens,
            num_dispatchers=all2all_manager.world_size,
            num_local_experts=num_local_experts,
            rank_expert_offset=all2all_manager.rank * num_local_experts,
            async_ll=async_ll,
        )

    elif moe.use_mori_epv1_kernels:
        assert quant_config is not None

        # MXFP4 activations are dispatched as packed FP4 with their e8m0
        # block scales, which the experts consume without re-quantizing.
        use_fp4_dispatch = quant_config.use_mxfp4_w4a4
        # Experts that quantize their BF16 input to group-32 MXFP8 themselves
        # say so in the quant config. Doing that in prepare() instead means a
        # token is quantized once by the rank that owns it rather than once
        # per rank it was replicated to, and halves the dispatch payload.
        use_mxfp8_dispatch = (
            not use_fp4_dispatch
            and quant_config.deferred_activation_key == kMxfp8Dynamic
        )
        # Note: We may want to use FP8 dispatch just to reduce
        # data movement.
        use_fp8_dispatch = not (use_fp4_dispatch or use_mxfp8_dispatch) and (
            quant_config.is_per_act_token
            or quant_config.is_block_quantized
            or quant_config.is_per_tensor
        )
        if use_mxfp8_dispatch:
            # One e8m0 scale per 32-element block, one byte each, not the fp32
            # the per-token/per-tensor FP8 paths below assume.
            quant_dtype = current_platform.fp8_dtype()
            scale_dim = moe.hidden_dim // MXFP8_GROUP_SIZE
            scale_type_size = torch.float8_e8m0fnu.itemsize
        elif use_fp4_dispatch:
            # One e8m0 scale per 32-element block. token_hidden_size stays
            # the unpacked hidden size: mori sizes its token buffers by the
            # BF16 input type, which also covers the BF16 combine.
            quant_dtype = torch.float4_e2m1fn_x2
            scale_dim = moe.hidden_dim // 32
            scale_type_size = torch.float8_e8m0fnu.itemsize
        elif use_fp8_dispatch:
            # For PTPC (per token per channel) or per-tensor quant,
            # scale dim is 1. For 1x128 quant, scale dim is
            # hidden_dim // 128
            quant_dtype = quant_config.quant_dtype
            scale_dim = (
                1
                if (quant_config.is_per_act_token or quant_config.is_per_tensor)
                else moe.hidden_dim // 128
            )
            scale_type_size = torch.float32.itemsize
        else:
            # Unquantized dispatch (e.g. AITER with defer_input_quant):
            # dispatch raw BF16/FP16 data, no scales needed.
            quant_dtype = moe.in_dtype
            scale_dim = 0
            scale_type_size = 0
        all_to_all_args = dict(
            rank=all2all_manager.rank,
            num_ep_ranks=all2all_manager.world_size,
            quant_dtype=quant_dtype,
            token_hidden_size=moe.hidden_dim,
            scale_dim=scale_dim,
            scale_type_size=scale_type_size,
            max_num_tokens_per_dp_rank=moe.max_num_tokens,
            input_dtype=moe.in_dtype,
            num_local_experts=moe.num_experts // all2all_manager.world_size,
            num_experts_per_token=moe.experts_per_token,
        )
        handle = all2all_manager.get_handle(all_to_all_args)

        prepare_finalize = MoriPrepareAndFinalize(
            handle,
            max_tokens_per_rank=moe.max_num_tokens,
            num_dispatchers=all2all_manager.world_size,
            use_fp8_dispatch=use_fp8_dispatch,
            use_fp4_dispatch=use_fp4_dispatch,
            use_mxfp8_dispatch=use_mxfp8_dispatch,
        )

    elif moe.use_fi_nvl_two_sided_kernels:
        assert quant_config is not None
        prepare_finalize = FlashInferNVLinkTwoSidedPrepareAndFinalize(
            max_num_tokens=(
                get_current_vllm_config().scheduler_config.max_num_batched_tokens
            ),
            top_k=moe.experts_per_token,
            num_experts=moe.num_experts,
            hidden_size=moe.hidden_dim,
            num_dispatchers=all2all_manager.world_size,
        )

    elif moe.use_fi_nvl_one_sided_kernels:
        assert quant_config is not None
        max_num_tokens = (
            get_current_vllm_config().scheduler_config.max_num_batched_tokens
        )
        dispatch_layout = flashinfer_one_sided_dispatch_layout(
            moe.hidden_dim, quant_config, input_dtype=input_dtype
        )
        prepare_finalize = FlashInferNVLinkOneSidedPrepareAndFinalize(
            max_num_tokens=max_num_tokens,
            top_k=moe.experts_per_token,
            num_experts=moe.num_experts,
            hidden_size=moe.hidden_dim,
            num_dispatchers=all2all_manager.world_size,
            dispatch_format=dispatch_layout.dispatch_format,
            extra_payload_bytes_per_token=dispatch_layout.extra_payload_bytes_per_token,
        )

    elif moe.use_alltoall_batched_kernels and allow_new_interface:
        if current_platform.is_xpu() and not use_monolithic:
            prepare_finalize = AllToAllBatchedPrepareAndFinalize(
                max_num_tokens=moe.max_num_tokens,
                num_local_experts=moe.num_local_experts,
                num_dispatchers=all2all_manager.world_size,
                rank=moe.moe_parallel_config.ep_rank,
                is_sequence_parallel=moe.moe_parallel_config.is_sequence_parallel,
            )
            logger.info_once("XPU MoE EP: using AllToAllBatchedPrepareAndFinalize.")
        else:
            prepare_finalize = make_moe_prepare_and_finalize_naive_dp_ep(
                use_monolithic=use_monolithic,
                is_sequence_parallel=moe.moe_parallel_config.is_sequence_parallel,
                num_dispatchers=all2all_manager.world_size,
            )

    elif moe.use_ag_rs_all2all_kernels and allow_new_interface:
        prepare_finalize = make_moe_prepare_and_finalize_naive_dp_ep(
            use_monolithic=use_monolithic,
            is_sequence_parallel=moe.moe_parallel_config.is_sequence_parallel,
            num_dispatchers=all2all_manager.world_size,
        )

    elif moe.use_mooncake_ep_kernels:
        assert quant_config is not None
        global_to_physical = physical_to_global = local_expert_global_ids = None
        if routing_tables is not None:
            (
                global_to_physical,
                physical_to_global,
                local_expert_global_ids,
            ) = routing_tables
        all_to_all_args = dict(
            max_num_tokens_per_dp_rank=moe.max_num_tokens,
            token_hidden_size=moe.hidden_dim,
            num_local_experts=moe.num_local_experts,
        )
        handle = all2all_manager.get_handle(all_to_all_args)

        # Note: We may want to use FP8 dispatch just to reduce
        # data movement.
        use_fp8_dispatch = (
            quant_config.quant_dtype == current_platform.fp8_dtype()
            and quant_config.block_shape == MOONCAKE_EP_QUANT_BLOCK_SHAPE
        )

        prepare_finalize = MooncakeEPPrepareAndFinalize(
            handle,
            max_tokens_per_rank=moe.max_num_tokens,
            num_dispatchers=all2all_manager.max_num_ep_ranks,
            expert_capacity=moe.num_local_experts * all2all_manager.max_num_ep_ranks,
            use_fp8_dispatch=use_fp8_dispatch,
            global_to_physical=global_to_physical,
        )

    elif moe.use_nixl_ep_kernels:
        assert quant_config is not None
        global_to_physical = physical_to_global = local_expert_global_ids = None
        if routing_tables is not None:
            (
                global_to_physical,
                physical_to_global,
                local_expert_global_ids,
            ) = routing_tables
        all_to_all_args = dict(
            max_num_tokens_per_dp_rank=moe.max_num_tokens,
            token_hidden_size=moe.hidden_dim,
            num_local_experts=moe.num_local_experts,
        )
        handle = all2all_manager.get_handle(all_to_all_args)

        # Note: We may want to use FP8 dispatch just to reduce
        # data movement.
        use_fp8_dispatch = (
            quant_config.quant_dtype == current_platform.fp8_dtype()
            and quant_config.block_shape == NIXL_EP_QUANT_BLOCK_SHAPE
        )

        prepare_finalize = NixlEPPrepareAndFinalize(
            handle,
            max_tokens_per_rank=moe.max_num_tokens,
            num_dispatchers=all2all_manager.max_num_ep_ranks,
            expert_capacity=(moe.num_local_experts * all2all_manager.max_num_ep_ranks),
            use_fp8_dispatch=use_fp8_dispatch,
            global_to_physical=global_to_physical,
            physical_to_global=physical_to_global,
            local_expert_global_ids=local_expert_global_ids,
        )

    return prepare_finalize
