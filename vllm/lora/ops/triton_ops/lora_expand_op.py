# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Based on:
Chen, L., Ye, Z., Wu, Y., Zhuo, D., Ceze, L., & Krishnamurthy, A. (2023).
Punica: Multi-Tenant LoRA Serving.
https://arxiv.org/abs/2310.18547
"""

import torch

from vllm.lora.ops.triton_ops.kernel_utils import do_expand_kernel
from vllm.lora.ops.triton_ops.utils import (
    LORA_DUAL_STREAM_MAX_TOKENS,
    _get_lora_b_ptr,
    get_lora_op_configs,
    supports_pdl,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _lora_expand_kernel(
    input_ptr,
    lora_ptr,
    out_ptr,
    M,
    N,
    K,
    token_indices_sorted_by_lora_ids,
    num_tokens_per_lora,
    lora_token_start_loc,
    lora_ids,
    slice_start_loc,
    input_d0_stride,
    input_d1_stride,
    input_d2_stride,  # 1
    ls_d0_ptr,
    ls_d1_ptr,
    ls_d2_ptr,  # 1
    output_d0_stride,
    output_d1_stride,  # 1
    output_hs_ptr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    ADD_INPUTS: tl.constexpr,
    CAST_TYPE: tl.constexpr,
    SLICE_NUM: tl.constexpr,
    SAME_STRIDE: tl.constexpr,
    USE_GDC: tl.constexpr,
    launch_pdl: tl.constexpr,
    lora_ptr_1=None,
    ls1_d0=0,
    ls1_d1=0,
    ls1_d2=0,
    slice1_start=0,
    slice0_n=0,
    slice1_n=0,
):
    cta_n_num = tl.cdiv(N, BLOCK_N)
    cta_m_num = tl.cdiv(M, BLOCK_M)

    pid_mn = tl.program_id(axis=0)
    pid_m = pid_mn % cta_m_num
    pid_n = (pid_mn // cta_m_num) % cta_n_num

    slice_id = tl.program_id(axis=1)
    lora_idx = tl.program_id(axis=2)

    lora_id = tl.load(lora_ids + lora_idx)
    if lora_id == -1:
        # Early exit for the no-lora case.
        return

    lora_m_size = tl.load(num_tokens_per_lora + lora_idx)

    cta_m_offset = pid_m * BLOCK_M
    if cta_m_offset >= lora_m_size:
        # Early exit CTA.
        return

    # When the output dimensions of each slice are the same,cur_n=N, otherwise
    # cur_n=tl.load(output_hs_ptr + slice_id), this situation exists in GQA's
    # qkv linear.
    if SAME_STRIDE:
        curr_N = N
    elif SLICE_NUM == 2:
        curr_N = tl.where(slice_id == 0, slice0_n, slice1_n)
    else:
        curr_N = tl.load(output_hs_ptr + slice_id)
    if pid_n * BLOCK_N >= curr_N:
        # Early exit CTA.
        return

    # num rows this CTA should process.
    cta_m_len = min(BLOCK_M, lora_m_size - cta_m_offset)

    # Identify all rows that this CTA should process.
    lora_m_indices_start = tl.load(lora_token_start_loc + lora_idx)
    cta_lora_seq_indices = (
        token_indices_sorted_by_lora_ids + lora_m_indices_start + cta_m_offset
    )

    # Load all relevant row indices.
    offset_m = tl.arange(0, BLOCK_M) % cta_m_len
    ram = tl.load(cta_lora_seq_indices + offset_m)

    do_expand_kernel(
        pid_n,
        lora_id,
        slice_id,
        input_ptr,
        lora_ptr,
        out_ptr,
        curr_N,
        K,
        cta_m_len,
        ram,  # array identifying the rows of Input ptr to operate on
        slice_start_loc,
        # input ptr strides
        input_d0_stride,
        input_d1_stride,
        input_d2_stride,
        # lora ptr strides
        ls_d0_ptr,
        ls_d1_ptr,
        ls_d2_ptr,
        # out ptr strides
        output_d0_stride,
        output_d1_stride,
        # constants
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        SAME_STRIDE,
        SLICE_NUM,
        EVEN_K,
        CAST_TYPE,
        ADD_INPUTS,
        USE_GDC,
        lora_ptr_1,
        ls1_d0,
        ls1_d1,
        ls1_d2,
        slice1_start,
    )


@torch.inference_mode()
def _lora_expand(
    inputs: torch.Tensor,  # shape [num_slices, num_tokens, lora_rank]
    lora_b_weights: list[torch.Tensor],  # shape [num_lora, hidden_size, lora_rank]
    output_tensor: torch.Tensor,  # shape [num_tokens, hidden_size * num_slices]
    token_lora_mapping: torch.Tensor,  # shape [num_tokens]
    token_indices_sorted_by_lora_ids: torch.Tensor,  # shape [num_tokens]
    num_tokens_per_lora: torch.Tensor,  # shape [max-loras + 1]
    lora_token_start_loc: torch.Tensor,  # shape [max-loras + 2]
    lora_ids: torch.Tensor,  # shape [max-loras + 1]
    no_lora_flag_cpu: torch.Tensor,  # shape [1]
    num_active_loras: torch.Tensor,  # CPU tensor [1], number of active LoRAs
    offset_start: int = 0,
    add_inputs: bool = False,
) -> None:
    """Args:
    inputs (torch.Tensor): input tensor
    lora_b_weights (list[torch.Tensor]): lora'b weight
    output_tensor (torch.Tensor): output tensor
    token_lora_mapping (torch.Tensor): A tensor mapping each input token
        to the lora-id related to that token. A value of -1 indicates that
        LoRA doesn't apply to that token.
    token_indices_sorted_by_lora_ids (torch.Tensor): Row/Token indices from
        the A matrix grouped by LoRA IDs.
    num_tokens_per_lora (torch.Tensor): num_tokens_per_lora[i] is the number
        of tokens that are to be processed by LoRA ID lora_ids[i]
    lora_token_start_loc (torch.Tensor): A cumulative sum of
        num_tokens_per_lora. lora_token_start_loc[0] is always 0 so that
        lora_token_start_loc[i], along with num_tokens_per_lora[i]
        identifies the region in token_indices_sorted_by_lora_ids that
        LoRA lora_ids[i] should process.
    lora_ids (torch.Tensor): LoRA ids to process.
    no_lora_flag_cpu (torch.Tensor): A CPU tensor of size 1, that indicates
        if there are any requests that require LoRA.
    offset_start (int, optional): Offset start for output_tensor.
        Defaults to 0.
    add_inputs (bool, optional): Whether to add the input tensor to the
        output tensor. Defaults to False.

    """
    assert no_lora_flag_cpu.numel() == 1
    if no_lora_flag_cpu.item():
        # None of the inputs require LoRA.
        return

    assert inputs.dtype in [torch.float16, torch.bfloat16, torch.float32]
    for weight in lora_b_weights:
        assert weight.dtype in [torch.float16, torch.bfloat16]

    assert inputs.size(0) == len(lora_b_weights)
    assert output_tensor.is_contiguous()

    # metadata sanity check.
    M = inputs.size(1)
    assert token_lora_mapping.size(0) == M
    assert token_lora_mapping.size(0) == token_indices_sorted_by_lora_ids.size(0)
    assert lora_ids.size(0) == num_tokens_per_lora.size(0)
    assert lora_token_start_loc.size(0) == lora_ids.size(0) + 1

    NUM_SLICES = len(lora_b_weights)
    if NUM_SLICES == 2:
        # Pass both slice pointers directly to avoid H2D pointer tables during capture.
        w0 = (
            lora_b_weights[0].squeeze(1)
            if lora_b_weights[0].ndim == 4
            else lora_b_weights[0]
        )
        w1 = (
            lora_b_weights[1].squeeze(1)
            if lora_b_weights[1].ndim == 4
            else lora_b_weights[1]
        )
        assert w0.is_contiguous() and w1.is_contiguous()
        slice0_n, slice1_n = w0.size(1), w1.size(1)
        slice_start_tensor = offset_start
        slice1_start = offset_start + slice0_n
        lora_ptr_tensor, lora_ptr_1 = w0, w1
        lora_strides_d0_tensor, lora_strides_d1_tensor, lora_strides_d2_tensor = (
            w0.stride()
        )
        ls1_d0, ls1_d1, ls1_d2 = w1.stride()
        hidden_sizes_tensor = slice0_n
        same_stride = w0.stride() == w1.stride() and slice0_n == slice1_n
        MAX_N = max(slice0_n, slice1_n)
    else:
        (
            slice_start_tensor,
            lora_ptr_tensor,
            lora_strides_d0_tensor,
            lora_strides_d1_tensor,
            lora_strides_d2_tensor,
            hidden_sizes_tensor,
            same_stride,
            MAX_N,
        ) = _get_lora_b_ptr(lora_b_weights, offset_start, inputs.device)
        lora_ptr_1 = lora_b_weights[0]
        ls1_d0 = ls1_d1 = ls1_d2 = slice1_start = slice0_n = slice1_n = 0

    K = lora_b_weights[0].shape[-1]  # K= rank
    ADD_INPUTS = add_inputs
    MAX_LORAS = lora_ids.size(0)
    CAST_TYPE = False

    # Triton kernel configs.
    kernel_config = get_lora_op_configs(
        op_type="expand",
        max_loras=MAX_LORAS,
        batch=M,
        hidden_size=MAX_N,
        rank=K,
        num_slices=NUM_SLICES,
        add_inputs=add_inputs,
    )
    BLOCK_M = kernel_config["block_m"]
    BLOCK_N = kernel_config["block_n"]
    BLOCK_K = kernel_config["block_k"]
    NUM_WARPS = kernel_config["num_warps"]
    NUM_CTAS = kernel_config["num_ctas"]
    NUM_STAGES = kernel_config["num_stages"]

    EVEN_K = K % BLOCK_K == 0

    if inputs.dtype == torch.float32 and lora_b_weights[0].dtype in [
        torch.float16,
        torch.bfloat16,
    ]:
        CAST_TYPE = True
        # Pipelined wgmma with a register A operand is miscompiled by
        # ptxas < 13.3 on SM90 (triton-lang/triton#9433).
        if current_platform.is_cuda() and current_platform.is_device_capability(90):
            NUM_STAGES = 1

    # TODO (varun): This grid formulation maximizes parallelization at the
    # cost of wasteful thread block launch when only a few input tokens require
    # LoRA. This might not be the best in all cases.
    grid = (
        triton.cdiv(M, BLOCK_M) * triton.cdiv(MAX_N, BLOCK_N),
        NUM_SLICES,
        num_active_loras.item(),
    )

    # PDL pays off only when shrink and expand run back-to-back on the aux stream.
    use_gdc = supports_pdl(inputs.device) and M <= LORA_DUAL_STREAM_MAX_TOKENS
    rocm_kwargs = {"matrix_instr_nonkdim": 16} if current_platform.is_rocm() else {}
    _lora_expand_kernel[grid](
        inputs,
        lora_ptr_tensor,
        output_tensor,
        M,
        MAX_N,
        K,
        token_indices_sorted_by_lora_ids,
        num_tokens_per_lora,
        lora_token_start_loc,
        lora_ids,
        slice_start_tensor,
        inputs.stride(0),
        inputs.stride(1),
        inputs.stride(2),
        lora_strides_d0_tensor,
        lora_strides_d1_tensor,
        lora_strides_d2_tensor,
        output_tensor.stride(0),
        output_tensor.stride(1),
        hidden_sizes_tensor,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        EVEN_K,
        ADD_INPUTS,
        CAST_TYPE,
        NUM_SLICES,
        same_stride,
        use_gdc,
        num_warps=NUM_WARPS,
        num_ctas=NUM_CTAS,
        num_stages=NUM_STAGES,
        launch_pdl=use_gdc,
        lora_ptr_1=lora_ptr_1,
        ls1_d0=ls1_d0,
        ls1_d1=ls1_d1,
        ls1_d2=ls1_d2,
        slice1_start=slice1_start,
        slice0_n=slice0_n,
        slice1_n=slice1_n,
        **rocm_kwargs,
    )

    return


try:
    direct_register_custom_op(
        op_name="lora_expand",
        op_func=_lora_expand,
        mutates_args=["output_tensor"],
    )
    lora_expand = torch.ops.vllm.lora_expand

except AttributeError:
    lora_expand = _lora_expand
