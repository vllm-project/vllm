# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm._custom_ops import (
    merge_attn_states as merge_attn_states_native,
)
from vllm._custom_ops import (
    scaled_fp8_quant,
)
from vllm.platforms import current_platform
from vllm.v1.attention.ops.merge_attn_states import (
    merge_attn_states as merge_attn_states_dispatch,
)
from vllm.v1.attention.ops.triton_merge_attn_states import (
    merge_attn_states as merge_attn_states_triton,
)

DEVICE = current_platform.device_type

pytestmark = [
    pytest.mark.skip_global_cleanup,
    pytest.mark.skipif(
        not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
        reason="merge_attn_states kernels require CUDA, ROCm or XPU.",
    ),
]


# Naive PyTorch Implements section 2.2 of https://www.arxiv.org/pdf/2501.01005
# can be used to combine partial attention results (in the split-KV case)
def merge_attn_states_torch(
    output: torch.Tensor,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE]
    prefix_output: torch.Tensor,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE]
    prefix_lse: torch.Tensor,  # [NUM_HEADS, NUM_TOKENS]
    suffix_output: torch.Tensor,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE]
    suffix_lse: torch.Tensor,  # [NUM_HEADS, NUM_TOKENS]
    output_lse: torch.Tensor | None = None,  # [NUM_HEADS, NUM_TOKENS]
    prefill_tokens_with_context: int | None = None,
    output_scale: torch.Tensor | None = None,  # scalar, per-tensor FP8 scale
):
    # Apply prefill_tokens_with_context mask if needed
    if prefill_tokens_with_context is None:
        prefill_tokens_with_context = output.shape[0]
    p_lse = prefix_lse
    s_lse = suffix_lse
    # inf -> -inf
    p_lse[p_lse == torch.inf] = -torch.inf
    s_lse[s_lse == torch.inf] = -torch.inf
    # max_lse [NUM_HEADS, NUM_TOKENS]
    max_lse = torch.maximum(p_lse, s_lse)

    mask = torch.ones((prefix_lse.shape[1], 1, 1), device=p_lse.device)
    mask[prefill_tokens_with_context:].fill_(0)
    p_lse = p_lse - max_lse
    s_lse = s_lse - max_lse
    p_lse_exp = torch.exp(p_lse)
    s_lse_exp = torch.exp(s_lse)
    out_se = p_lse_exp + s_lse_exp
    if output_lse is not None:
        output_lse = torch.log(out_se) + max_lse
        output_lse[prefill_tokens_with_context:] = suffix_lse[
            prefill_tokens_with_context:
        ]
    p_scale = p_lse_exp / out_se  # [NUM_HEADS, NUM_TOKENS]
    s_scale = s_lse_exp / out_se  # [NUM_HEADS, NUM_TOKENS]
    p_scale = torch.transpose(p_scale, 0, 1).unsqueeze(2)  # [NUM_TOKENS, NUM_HEADS, 1]
    s_scale = torch.transpose(s_scale, 0, 1).unsqueeze(2)  # [NUM_TOKENS, NUM_HEADS, 1]
    output = prefix_output * p_scale * mask + suffix_output * (
        s_scale * mask + (1 - mask)
    )
    if output_scale is not None:
        shape = output.shape
        output, _ = scaled_fp8_quant(output.float().view(-1, shape[-1]), output_scale)
        output = output.view(shape)
    return output, output_lse


NUM_BATCH_TOKENS = [256, 512, 613, 1024, 1536, 4096]
NUM_QUERY_HEADS = [4, 8, 16, 32, 48, 64]
HEAD_SIZES = [32, 48, 64, 96, 128, 256]
DTYPES = [torch.float32, torch.half, torch.bfloat16]

all_case_info: list[tuple] = []


@pytest.mark.parametrize(
    "merge_fn", [merge_attn_states_native, merge_attn_states_triton]
)
@pytest.mark.parametrize("output_dtype", [torch.float32, torch.half, torch.bfloat16])
def test_merge_attn_states_both_empty(merge_fn, output_dtype) -> None:
    """When a token is empty on both sides (both LSE -inf), the 0/0 softmax
    scales must not surface as NaN in the merged output."""
    num_tokens, num_heads, head_size = 6, 8, 128
    prefix_output = torch.zeros(
        num_tokens, num_heads, head_size, device=DEVICE, dtype=output_dtype
    )
    prefix_lse = torch.randn(num_heads, num_tokens, device=DEVICE)
    suffix_output = torch.zeros(
        num_tokens, num_heads, head_size, device=DEVICE, dtype=output_dtype
    )
    suffix_lse = torch.randn(num_heads, num_tokens, device=DEVICE)

    # Tokens 2 and 3 are empty on both sides.
    empty = slice(2, 4)
    prefix_lse[:, empty] = float("-inf")
    suffix_lse[:, empty] = float("-inf")

    output = torch.empty_like(prefix_output)
    merge_fn(output, prefix_output, prefix_lse, suffix_output, suffix_lse)

    assert not output.isnan().any()


def generate_markdown_table():
    global all_case_info
    table_header = (
        "| tokens | heads | headsize | dtype "
        "| device | torch | triton | native | speedup |"
    )
    table_separator = "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"

    def shortly_dtype(dtype: torch.dtype) -> str:
        return str(dtype).removeprefix("torch.")

    def shortly_device(device: str) -> str:
        return device.removeprefix("NVIDIA").strip()

    print(table_header)
    print(table_separator)
    for info in all_case_info:
        (
            num_tokens,
            num_heads,
            head_size,
            dtype,
            device,
            avg_time_torch_kernel,
            avg_time_triton_kernel,
            avg_time_native_kernel,
            performance_improved,
        ) = info
        dtype = shortly_dtype(dtype)
        device = shortly_device(device)
        print(
            f"| {num_tokens} | {num_heads} | {head_size} "
            f"| {dtype} | {device} | {avg_time_torch_kernel:.5f}ms "
            f"| {avg_time_triton_kernel:.5f}ms "
            f"| {avg_time_native_kernel:.5f}ms "
            f"| {performance_improved:.4f}x |"
        )


@pytest.mark.parametrize("use_fp8", [False, True])
@pytest.mark.parametrize("prefill_tokens_with_context", [None, 128])
@pytest.mark.parametrize("num_tokens", NUM_BATCH_TOKENS)
@pytest.mark.parametrize("num_query_heads", NUM_QUERY_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("input_dtype", DTYPES)
@torch.inference_mode()
def test_merge_attn_states(
    prefill_tokens_with_context: int | None,
    num_tokens: int,
    num_query_heads: int,
    head_size: int,
    input_dtype: torch.dtype,
    use_fp8: bool,
):
    NUM_TOKENS = num_tokens
    NUM_HEADS = num_query_heads
    HEAD_SIZE = head_size

    # When use_fp8 is set, inputs stay as input_dtype (bf16/fp16/fp32)
    # and output becomes FP8.
    output_dtype = input_dtype
    output_scale = None
    if use_fp8:
        output_dtype = current_platform.fp8_dtype()
        output_scale = torch.tensor([0.05], dtype=torch.float32, device=DEVICE)

    print(
        f"\nNUM_TOKENS:{NUM_TOKENS}, NUM_HEADS:{NUM_HEADS}, "
        f"HEAD_SIZE:{HEAD_SIZE}, input_dtype: {input_dtype}, "
        f"output_dtype: {output_dtype}, use_fp8: {use_fp8}, "
        f"prefill_tokens_with_context: {prefill_tokens_with_context}, "
        f"Device: {current_platform.get_device_name()}"
    )

    # prefix_lse and suffix_lse contain inf and normal values
    prefix_lse = torch.randn(NUM_HEADS, NUM_TOKENS, dtype=torch.float32, device=DEVICE)
    suffix_lse = torch.randn(NUM_HEADS, NUM_TOKENS, dtype=torch.float32, device=DEVICE)

    # Generate boolean masks
    mask_prefix = torch.rand(NUM_HEADS, NUM_TOKENS) < 0.1
    mask_suffix = torch.rand(NUM_HEADS, NUM_TOKENS) < 0.1
    # Ensure that the same position is not True at the same time
    combined_mask = torch.logical_and(mask_prefix, mask_suffix)
    mask_prefix = torch.logical_and(mask_prefix, ~combined_mask)
    mask_suffix = torch.logical_and(mask_suffix, ~combined_mask)

    prefix_lse[mask_prefix] = float("inf")
    suffix_lse[mask_suffix] = float("inf")

    # Other input tensors (need to be initialized but
    # no actual calculation needed)
    output = torch.zeros(
        (NUM_TOKENS, NUM_HEADS, HEAD_SIZE), dtype=output_dtype, device=DEVICE
    )
    output_lse = torch.zeros(
        (NUM_HEADS, NUM_TOKENS), dtype=torch.float32, device=DEVICE
    )
    prefix_output = torch.randn(
        (NUM_TOKENS, NUM_HEADS, HEAD_SIZE), dtype=input_dtype, device=DEVICE
    )
    suffix_output = torch.randn(
        (NUM_TOKENS, NUM_HEADS, HEAD_SIZE), dtype=input_dtype, device=DEVICE
    )

    warmup_times = 2
    repeat_times = 20

    output_torch = output.clone()
    output_lse_torch = output_lse.clone()
    total_time_torch_kernel = 0
    start = torch.Event(enable_timing=True)
    end = torch.Event(enable_timing=True)

    # 0. Run the Torch kernel
    prefix_lse_torch = prefix_lse.clone()
    suffix_lse_torch = suffix_lse.clone()
    for _ in range(warmup_times):
        output_torch, output_lse_torch = merge_attn_states_torch(
            output_torch,
            prefix_output,
            prefix_lse_torch,
            suffix_output,
            suffix_lse_torch,
            output_lse_torch,
            prefill_tokens_with_context,
            output_scale,
        )
    torch.accelerator.synchronize()

    for _ in range(repeat_times):
        start.record()
        output_torch, output_lse_torch = merge_attn_states_torch(
            output_torch,
            prefix_output,
            prefix_lse_torch,
            suffix_output,
            suffix_lse_torch,
            output_lse_torch,
            prefill_tokens_with_context,
            output_scale,
        )
        end.record()
        torch.accelerator.synchronize()
        total_time_torch_kernel += start.elapsed_time(end)

    avg_time_torch_kernel = total_time_torch_kernel / repeat_times

    # 1. Run the Triton kernel
    output_ref_triton = output.clone()
    output_lse_ref_triton = output_lse.clone()

    total_time_triton_kernel = 0
    start = torch.Event(enable_timing=True)
    end = torch.Event(enable_timing=True)

    for _ in range(warmup_times):
        merge_attn_states_triton(
            output_ref_triton,
            prefix_output,
            prefix_lse,
            suffix_output,
            suffix_lse,
            output_lse_ref_triton,
            prefill_tokens_with_context,
            output_scale,
        )
    torch.accelerator.synchronize()

    for _ in range(repeat_times):
        start.record()
        merge_attn_states_triton(
            output_ref_triton,
            prefix_output,
            prefix_lse,
            suffix_output,
            suffix_lse,
            output_lse_ref_triton,
            prefill_tokens_with_context,
            output_scale,
        )
        end.record()
        torch.accelerator.synchronize()
        total_time_triton_kernel += start.elapsed_time(end)

    avg_time_triton_kernel = total_time_triton_kernel / repeat_times

    # 2. Run the native (CUDA/XPU) kernel
    total_time_native_kernel = 0
    output_native = output.clone()
    output_lse_native = output_lse.clone()

    for _ in range(warmup_times):
        merge_attn_states_native(
            output_native,
            prefix_output,
            prefix_lse,
            suffix_output,
            suffix_lse,
            output_lse_native,
            prefill_tokens_with_context,
            output_scale,
        )
    torch.accelerator.synchronize()

    for _ in range(repeat_times):
        start.record()
        merge_attn_states_native(
            output_native,
            prefix_output,
            prefix_lse,
            suffix_output,
            suffix_lse,
            output_lse_native,
            prefill_tokens_with_context,
            output_scale,
        )
        end.record()
        torch.accelerator.synchronize()
        total_time_native_kernel += start.elapsed_time(end)

    avg_time_native_kernel = total_time_native_kernel / repeat_times

    # 3. Performance compare
    performance_improved = avg_time_triton_kernel / avg_time_native_kernel
    print(f" Torch time: {avg_time_torch_kernel:.6f}ms")
    print(f"Triton time: {avg_time_triton_kernel:.6f}ms")
    print(
        f"Native time: {avg_time_native_kernel:.6f}ms, "
        f"Performance: {performance_improved:.5f}x"
    )
    print("-" * 100)

    # 4. Correctness compare
    # Liger Kernel: Efficient Triton Kernels for LLM Training
    # https://arxiv.org/pdf/2410.10989, 3.3 Correctness
    # use rtol = 1e-2 for bfloat16.
    if use_fp8:
        # Compare in dequantized space (multiply back by scale) so that
        # absolute differences reflect real precision, not amplified FP8
        # quantization steps.
        atol, rtol = 1e-1, 1e-1
        assert output_scale is not None
        scale = output_scale.item()
    elif output_dtype == torch.bfloat16:
        atol, rtol = 1e-3, 1e-2
        scale = 1.0
    else:
        atol, rtol = 1e-3, 1e-3
        scale = 1.0

    def diff(a: torch.Tensor, b: torch.Tensor):
        max_diff = torch.max(torch.abs(a.float() - b.float()))
        return max_diff

    # Use Triton output as reference because we want to replace
    # the Triton kernel with the custom native kernel for merge attn
    # states operation.
    output_ref = output_ref_triton
    output_lse_ref = output_lse_ref_triton
    torch.testing.assert_close(
        output_native.float() * scale,
        output_ref.float() * scale,
        atol=atol,
        rtol=rtol,
    )
    print(
        "Output all match, max abs diff (dequantized):"
        if use_fp8
        else "Output all match, max abs diff:"
    )
    _diff = diff(output_ref.float() * scale, output_torch.float() * scale)
    print(f"(Triton vs Torch) : {_diff}")
    _diff = diff(output_torch.float() * scale, output_native.float() * scale)
    print(f"(Native vs Torch) : {_diff}")
    _diff = diff(output_ref.float() * scale, output_native.float() * scale)
    print(f"(Native vs Triton): {_diff}")
    print("-" * 100)

    torch.testing.assert_close(
        output_lse_native.float(), output_lse_ref.float(), atol=atol, rtol=rtol
    )
    print("Output LSE all match, max abs diff:")
    print(f"(Triton vs Torch) : {diff(output_lse_torch, output_lse_ref)}")
    print(f"(Native vs Torch) : {diff(output_lse_torch, output_lse_native)}")
    print(f"(Native vs Triton): {diff(output_lse_ref, output_lse_native)}")
    print("-" * 100)

    print(
        "All output values test passed! All inf values "
        "are correctly replaced with -inf."
    )
    print("-" * 100)

    device = current_platform.get_device_name()
    all_case_info.append(
        (
            NUM_TOKENS,
            NUM_HEADS,
            HEAD_SIZE,
            output_dtype,
            device,
            avg_time_torch_kernel,
            avg_time_triton_kernel,
            avg_time_native_kernel,
            performance_improved,
        )
    )
    if len(all_case_info) == (
        len(NUM_BATCH_TOKENS) * len(HEAD_SIZES) * len(NUM_QUERY_HEADS) * len(DTYPES)
    ):
        generate_markdown_table()


def _reference_merge_attn_states(
    prefix_output: torch.Tensor,
    prefix_lse: torch.Tensor,
    suffix_output: torch.Tensor,
    suffix_lse: torch.Tensor,
    prefill_tokens_with_context: int | None = None,
    output_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact fp32 reference matching merge_attn_states semantics."""
    num_tokens = prefix_output.shape[0]
    if prefill_tokens_with_context is None:
        prefill_tokens_with_context = num_tokens
    p_lse = torch.where(
        torch.isinf(prefix_lse), torch.full_like(prefix_lse, float("-inf")), prefix_lse
    ).float()
    s_lse = torch.where(
        torch.isinf(suffix_lse), torch.full_like(suffix_lse, float("-inf")), suffix_lse
    ).float()
    max_lse = torch.maximum(p_lse, s_lse)
    p_exp = torch.exp(p_lse - max_lse)
    s_exp = torch.exp(s_lse - max_lse)
    out_se = p_exp + s_exp
    both_empty = max_lse == float("-inf")

    out_lse = torch.log(out_se) + max_lse
    out_lse = torch.where(both_empty, torch.full_like(out_lse, float("-inf")), out_lse)
    if prefill_tokens_with_context < num_tokens:
        out_lse[:, prefill_tokens_with_context:] = suffix_lse[
            :, prefill_tokens_with_context:
        ]

    p_scale = (p_exp / out_se).transpose(0, 1).unsqueeze(-1)
    s_scale = (s_exp / out_se).transpose(0, 1).unsqueeze(-1)
    merged = (
        prefix_output.float() * p_scale + suffix_output.float() * s_scale
    ).masked_fill(both_empty.transpose(0, 1).unsqueeze(-1), 0.0)
    if prefill_tokens_with_context < num_tokens:
        merged[prefill_tokens_with_context:] = suffix_output[
            prefill_tokens_with_context:
        ].float()

    if output_scale is not None:
        shape = merged.shape
        out_fp8, _ = scaled_fp8_quant(merged.reshape(-1, shape[-1]), output_scale)
        return out_fp8.reshape(shape), out_lse
    return merged.to(prefix_output.dtype), out_lse


@pytest.mark.parametrize("prefill_tokens_with_context", [None, 1, 2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "merge_fn", [merge_attn_states_native, merge_attn_states_triton]
)
def test_merge_attn_states_head_sliced_views(
    merge_fn, prefill_tokens_with_context: int | None, dtype: torch.dtype
):
    """Regression for #69130: head-sliced prefix/suffix/output views have
    stride(0) > num_heads * stride(1), so both Triton and native CUDA kernels
    must index tokens with each tensor's own stride(0)."""
    device = torch.device(current_platform.device_type)
    num_tokens, visible_heads, total_heads, head_size = 4, 1, 3, 128

    prefix_storage = torch.full(
        (num_tokens, total_heads, head_size), 11.0, dtype=dtype, device=device
    )
    suffix_storage = torch.full(
        (num_tokens, total_heads, head_size), 17.0, dtype=dtype, device=device
    )
    prefix = prefix_storage[:, 1 : 1 + visible_heads, :]
    suffix = suffix_storage[:, :visible_heads, :]
    for t in range(num_tokens):
        prefix[t].fill_(float(t + 1))
        suffix[t].fill_(float(t + 5))

    prefix_lse = torch.linspace(
        -0.5, 0.7, visible_heads * num_tokens, dtype=torch.float32, device=device
    ).reshape(visible_heads, num_tokens)
    suffix_lse = torch.linspace(
        0.2, -0.4, visible_heads * num_tokens, dtype=torch.float32, device=device
    ).reshape(visible_heads, num_tokens)

    out_ref, out_lse_ref = _reference_merge_attn_states(
        prefix,
        prefix_lse,
        suffix,
        suffix_lse,
        prefill_tokens_with_context=prefill_tokens_with_context,
    )

    out_storage = torch.full(
        (num_tokens, total_heads, head_size), -31.0, dtype=dtype, device=device
    )
    out = out_storage[:, 1 : 1 + visible_heads, :]
    out_lse = torch.empty_like(prefix_lse)
    merge_fn(
        out,
        prefix,
        prefix_lse,
        suffix,
        suffix_lse,
        out_lse,
        prefill_tokens_with_context=prefill_tokens_with_context,
    )
    torch.testing.assert_close(out.float(), out_ref.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out_lse, out_lse_ref, atol=1e-4, rtol=1e-4)
    # Ensure untouched head slices in out_storage were not clobbered.
    assert torch.all(out_storage[:, :1, :] == -31.0)
    assert torch.all(out_storage[:, 1 + visible_heads :, :] == -31.0)


@pytest.mark.parametrize("prefill_tokens_with_context", [None, 1])
@pytest.mark.parametrize(
    "merge_fn",
    [merge_attn_states_dispatch, merge_attn_states_native, merge_attn_states_triton],
)
def test_merge_attn_states_different_head_strides(
    merge_fn, prefill_tokens_with_context: int | None
) -> None:
    """Prefix, suffix, and output may mix token-major and head-major layouts."""
    device = torch.device(current_platform.device_type)
    num_tokens, num_heads, head_size = 3, 2, 128

    prefix = torch.randn(
        (num_tokens, num_heads, head_size), dtype=torch.bfloat16, device=device
    )
    suffix = torch.randn(
        (num_heads, num_tokens, head_size), dtype=torch.bfloat16, device=device
    ).transpose(0, 1)
    output_backing = torch.empty(
        (num_heads, num_tokens, head_size), dtype=torch.bfloat16, device=device
    )
    output = output_backing.transpose(0, 1)

    prefix_lse = torch.randn(
        (num_heads, num_tokens), dtype=torch.float32, device=device
    )
    suffix_lse = torch.randn(
        (num_heads, num_tokens), dtype=torch.float32, device=device
    )
    out_ref, out_lse_ref = _reference_merge_attn_states(
        prefix,
        prefix_lse,
        suffix,
        suffix_lse,
        prefill_tokens_with_context=prefill_tokens_with_context,
    )
    out_lse = torch.empty_like(prefix_lse)
    merge_fn(
        output,
        prefix,
        prefix_lse,
        suffix,
        suffix_lse,
        out_lse,
        prefill_tokens_with_context=prefill_tokens_with_context,
    )
    torch.testing.assert_close(output.float(), out_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out_lse, out_lse_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("use_fp8", [False, True])
@pytest.mark.parametrize("prefill_tokens_with_context", [None, 2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "merge_fn", [merge_attn_states_native, merge_attn_states_triton]
)
def test_merge_attn_states_unaligned_strides_and_fp8(
    merge_fn,
    dtype: torch.dtype,
    prefill_tokens_with_context: int | None,
    use_fp8: bool,
) -> None:
    """Non-16-byte-aligned head/token strides and offsets must not trigger
    misaligned memory accesses in the CUDA kernel (including FP8 output)."""
    device = torch.device(current_platform.device_type)
    num_tokens, num_heads, head_size = 4, 3, 64
    padded_head_dim = head_size + 3  # intentionally not a multiple of 4 or 8

    prefix_storage = torch.randn(
        (num_tokens, num_heads, padded_head_dim), dtype=dtype, device=device
    )
    suffix_storage = torch.randn(
        (num_tokens, num_heads, padded_head_dim), dtype=dtype, device=device
    )
    # Slice starting at offset 1 so both data_ptr and head/token strides are unaligned.
    prefix = prefix_storage[:, :, 1 : 1 + head_size]
    suffix = suffix_storage[:, :, 1 : 1 + head_size]

    output_dtype = current_platform.fp8_dtype() if use_fp8 else dtype
    output_scale = (
        torch.tensor([0.1], dtype=torch.float32, device=device) if use_fp8 else None
    )
    out_storage = torch.zeros(
        (num_tokens, num_heads, padded_head_dim), dtype=output_dtype, device=device
    )
    output = out_storage[:, :, 1 : 1 + head_size]

    prefix_lse = torch.randn(
        (num_heads, num_tokens), dtype=torch.float32, device=device
    )
    suffix_lse = torch.randn(
        (num_heads, num_tokens), dtype=torch.float32, device=device
    )
    out_ref, out_lse_ref = _reference_merge_attn_states(
        prefix,
        prefix_lse,
        suffix,
        suffix_lse,
        prefill_tokens_with_context=prefill_tokens_with_context,
        output_scale=output_scale,
    )
    out_lse = torch.empty_like(prefix_lse)
    merge_fn(
        output,
        prefix,
        prefix_lse,
        suffix,
        suffix_lse,
        out_lse,
        prefill_tokens_with_context=prefill_tokens_with_context,
        output_scale=output_scale,
    )
    atol = 0.25 if use_fp8 else 2e-2
    rtol = 0.25 if use_fp8 else 2e-2
    torch.testing.assert_close(output.float(), out_ref.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(out_lse, out_lse_ref, atol=1e-4, rtol=1e-4)
