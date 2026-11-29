# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Correctness of one-launch copies into padded, resident LoRA storage."""

import pytest
import torch

from vllm.lora.slot_copy import LoRASlotCopyPlan, copy_lora_slot_weights
from vllm.platforms import current_platform

requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="LoRA slot copies require a GPU"
)


def test_cpu_inputs_are_refused_without_writes():
    target = torch.full((3, 5), -1.0, device="cpu")
    with pytest.raises(ValueError, match="CUDA device"):
        copy_lora_slot_weights([target], [torch.ones_like(target)])
    torch.testing.assert_close(target, torch.full_like(target, -1.0))


def test_empty_batch_and_mismatched_lengths():
    copy_lora_slot_weights([], [])
    empty = LoRASlotCopyPlan([], [])
    empty.copy()
    with pytest.raises(ValueError, match="same number"):
        copy_lora_slot_weights([torch.empty(0)], [])


@requires_cuda
def test_mixed_strided_factors_preserve_unselected_storage():
    device = "cuda"

    def values(shape, dtype):
        return (
            (torch.arange(torch.Size(shape).numel(), device=device) / 7)
            .to(dtype)
            .reshape(shape)
        )

    buffers = [
        torch.full((12603,), -123.5, device=device, dtype=torch.bfloat16),
        torch.full((17, 33), -123.5, device=device, dtype=torch.float16),
        torch.full((3, 19, 17), -123.5, device=device, dtype=torch.float32),
        torch.full((2, 3, 11, 7), -123.5, device=device, dtype=torch.bfloat16),
    ]

    def views(backing):
        return [
            backing[0][1::3],
            backing[1][:, :9],
            backing[2][:, 2:15:2, 1:9],
            backing[3][:, 1:, :, 1::2],
        ]

    sources = [
        values((8402,), torch.float16)[::2],
        values((9, 17), torch.float32).T,
        values((3, 8, 7), torch.bfloat16).transpose(-1, -2),
        values((2, 2, 11, 6), torch.float16)[..., ::2],
    ]
    expected = [t.clone() for t in buffers]
    for destination, source in zip(views(expected), sources):
        destination.copy_(source)
    pointers = [t.data_ptr() for t in buffers]
    copy_lora_slot_weights(views(buffers), sources)
    assert [t.data_ptr() for t in buffers] == pointers
    for actual, reference in zip(buffers, expected):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize(
    "invalid", ["self", "cross_alias", "duplicate", "expanded", "shape", "dtype"]
)
@requires_cuda
def test_invalid_batches_are_rejected_before_any_write(invalid):
    first = torch.full((4, 8), -2.0, device="cuda")
    second = torch.full_like(first, -3.0)
    destinations = [first, second]
    sources = [torch.ones_like(first), torch.ones_like(second)]
    if invalid == "self":
        sources[1] = second
    elif invalid == "cross_alias":
        sources[1] = first
    elif invalid == "duplicate":
        destinations[1] = first
    elif invalid == "expanded":
        destinations[1] = second[:1].expand_as(second)
    elif invalid == "shape":
        sources[1] = sources[1][:2]
    elif invalid == "dtype":
        sources[1] = sources[1].double()
    with pytest.raises(ValueError, match="overlap|shape|float16"):
        copy_lora_slot_weights(destinations, sources)
    torch.testing.assert_close(first, torch.full_like(first, -2.0))
    torch.testing.assert_close(second, torch.full_like(second, -3.0))


@requires_cuda
def test_disjoint_views_can_share_storage():
    backing = torch.arange(256, device="cuda", dtype=torch.float32)
    expected = backing.clone()
    expected[64:96] = expected[:32]
    expected[128:160] = expected[16:48]
    copy_lora_slot_weights(
        [backing[64:96], backing[128:160]], [backing[:32], backing[16:48]]
    )
    torch.testing.assert_close(backing, expected, rtol=0, atol=0)


@requires_cuda
def test_singleton_axis_supports_strides_larger_than_int32():
    source = torch.arange(26, device="cuda", dtype=torch.float32).as_strided(
        (1, 13), (2**31, 2)
    )
    backing = torch.full((1, 39), -1.0, device="cuda", dtype=torch.bfloat16)
    expected = backing.clone()
    expected[:, ::3].copy_(source)
    copy_lora_slot_weights([backing[:, ::3]], [source])
    torch.testing.assert_close(backing, expected, rtol=0, atol=0)


@pytest.mark.parametrize("overlap", [False, True])
@requires_cuda
def test_shared_row_columns_are_checked_for_actual_overlap(overlap):
    backing = torch.arange(8 * 19, device="cuda", dtype=torch.float32).reshape(8, 19)
    expected = backing.clone()
    destinations = [backing[:, 7:11], backing[:, 12:16]]
    sources = [backing[:, :4], backing[:, 4:8] if overlap else backing[:, 1:5]]
    if overlap:
        with pytest.raises(ValueError, match="overlapping"):
            copy_lora_slot_weights(destinations, sources)
    else:
        expected[:, 7:11] = backing[:, :4]
        expected[:, 12:16] = backing[:, 1:5]
        copy_lora_slot_weights(destinations, sources)
    torch.testing.assert_close(backing, expected, rtol=0, atol=0)


@requires_cuda
def test_reused_plan_follows_current_stream_without_cpu_sync():
    source = torch.ones((5, 13), device="cuda", dtype=torch.float16)
    backing = torch.full((5, 17), -1.0, device="cuda", dtype=torch.bfloat16)
    destination = backing[:, :13]
    previous_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        # A GPU default device must not move the pinned descriptor to CUDA.
        with torch.device("cuda"):
            plan = LoRASlotCopyPlan([destination], [source])
        plan.copy()
        source.fill_(3.0)
        other_stream = torch.cuda.Stream()
        other_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(other_stream):
            plan.copy()
        torch.cuda.current_stream().wait_stream(other_stream)
    finally:
        torch.cuda.set_sync_debug_mode(previous_mode)
    torch.testing.assert_close(destination, source.to(destination), rtol=0, atol=0)
    torch.testing.assert_close(backing[:, 13:], torch.full_like(backing[:, 13:], -1))


@requires_cuda
@pytest.mark.parametrize("prepared", [False, True])
def test_copy_preserves_float_bits_and_row_padding(prepared):
    def bit_values(shape, dtype, patterns):
        bits_dtype = torch.int32 if dtype == torch.float32 else torch.int16
        count = torch.Size(shape).numel()
        bits = torch.tensor(patterns, device="cuda", dtype=bits_dtype)
        return (
            bits.repeat(count // len(patterns) + 1)[:count].view(dtype).reshape(shape)
        )

    # Include signed zero, infinities and quiet/signaling NaN payloads, with
    # irregular widths and unaligned starts in source and destination storage.
    sources = [
        bit_values((7, 19), torch.float16, [0, -32768, 31744, -1024, 32257, 31745])[
            :, 3:14
        ],
        bit_values((3, 13), torch.bfloat16, [0, -32768, 32640, -128, 32705, 32641]),
        bit_values(
            (2, 5, 13),
            torch.float32,
            [0, -2147483648, 2139095040, -8388608, 2143289345, 2139095041],
        )[..., 2:9],
    ]
    buffers = [
        torch.full((7, 21), -7.0, device="cuda", dtype=torch.float16),
        torch.full((7, 13), -7.0, device="cuda", dtype=torch.bfloat16),
        torch.full((2, 5, 17), -7.0, device="cuda", dtype=torch.float32),
    ]

    def views(backing):
        return [backing[0][:, 1:12], backing[1][:3], backing[2][..., 1:8]]

    expected = [t.clone() for t in buffers]
    plan = LoRASlotCopyPlan(views(buffers), sources) if prepared else None
    for actual, reference in zip(buffers, expected):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    for destination, source in zip(views(expected), sources):
        destination.copy_(source)
    if plan is None:
        copy_lora_slot_weights(views(buffers), sources)
    else:
        plan.copy()
    for actual, reference in zip(buffers, expected):
        bits_dtype = torch.int32 if actual.dtype == torch.float32 else torch.int16
        torch.testing.assert_close(
            actual.view(bits_dtype), reference.view(bits_dtype), rtol=0, atol=0
        )


@requires_cuda
def test_prepared_copy_preserves_values_and_stream_order():
    source = torch.ones((7, 11), device="cuda", dtype=torch.float16)
    backing = torch.full((7, 19), -1.0, device="cuda", dtype=torch.bfloat16)
    destination = backing[:, :11]
    plan = LoRASlotCopyPlan([destination], [source])
    torch.testing.assert_close(backing, torch.full_like(backing, -1), rtol=0, atol=0)
    torch.testing.assert_close(source, torch.ones_like(source), rtol=0, atol=0)
    source.fill_(3)
    plan.copy()
    torch.testing.assert_close(destination, source.to(destination), rtol=0, atol=0)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        source.fill_(7)
        plan.copy()
        source.fill_(9)
        plan.copy()
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(
        destination, torch.full_like(destination, 9), rtol=0, atol=0
    )
    torch.testing.assert_close(backing[:, 11:], torch.full_like(backing[:, 11:], -1))


@requires_cuda
def test_prebuilt_plan_can_be_captured_and_replayed():
    source = torch.ones((3, 7, 11), device="cuda", dtype=torch.float32)
    destination = torch.empty_like(source, dtype=torch.bfloat16)
    plan = LoRASlotCopyPlan([destination], [source])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        plan.copy()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        plan.copy()
    source.fill_(7.0)
    graph.replay()
    torch.testing.assert_close(destination, source.to(destination), rtol=0, atol=0)
