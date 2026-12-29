# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MambaPrefillCheckpointExporter, called the way each of its callers calls it.

Every Mamba layer that exports internal prefill checkpoints shares this kernel,
so a change for one layer must leave the others' exports intact.
"""

from dataclasses import dataclass

import pytest
import torch

from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointExporter,
    MambaPrefillCheckpointMetadata,
)
from vllm.model_executor.layers.mamba.kda_checkpoint import (
    FlashKDAPrefillCheckpointExporter,
)
from vllm.models.kimi_k3.amd.ops.kda_checkpoint import (
    KimiK3ROCmKDAPrefillCheckpointExporter,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

QUERY_LENS = [1, 160, 96, 200]
# A decode row, two checkpoints, and one whose block was not allocated.
OFFSETS = [0, 64, 64, 128]
STATE_SLOTS = [NULL_BLOCK_ID, 5, NULL_BLOCK_ID, 3]
NUM_SLOTS = 8
# Per-checkpoint recurrent state. "wide" is far wider than every conv window
# here, so the launch has programs past the conv window that only store state.
RECURRENT_SHAPES = {"narrow": (2, 16, 16), "wide": (4, 64, 128)}


@dataclass(frozen=True, slots=True)
class _Caller:
    exporter: MambaPrefillCheckpointExporter
    width: int
    conv_window: int
    num_spec: int = 0
    # "none", "per_row" (row i holds checkpoint i), or "rows" (a row map).
    recurrent: str = "none"
    # SSM cache dtype; the emitted states are FP32.
    recurrent_dtype: torch.dtype = torch.float32
    token_map: bool = False
    # The inputs are a column slice of a wider projection, as in the Mamba2 mixer.
    sliced_qkv: bool = False


CALLERS = {
    "mamba2": _Caller(
        MambaPrefillCheckpointExporter(state_len=3),
        width=96,
        conv_window=3,
        recurrent="rows",
        sliced_qkv=True,
    ),
    # Qwen3.5 and Qwen4Exp default to an FP32 SSM cache, Qwen3-Next to BF16.
    "gdn-flashinfer-fp32-ssm": _Caller(
        MambaPrefillCheckpointExporter(state_len=3),
        width=96,
        conv_window=3,
        num_spec=2,
        recurrent="rows",
    ),
    "gdn-flashinfer-bf16-ssm": _Caller(
        MambaPrefillCheckpointExporter(state_len=3),
        width=96,
        conv_window=3,
        num_spec=2,
        recurrent="rows",
        recurrent_dtype=torch.bfloat16,
    ),
    # Leaves state_len unset: its conv cache has no spec slots.
    "kimi-k3-flashkda": _Caller(
        FlashKDAPrefillCheckpointExporter(),
        width=96,
        conv_window=3,
        recurrent="per_row",
    ),
    "glm5next-flashkda": _Caller(
        FlashKDAPrefillCheckpointExporter(state_len=3),
        width=96,
        conv_window=3,
        num_spec=2,
        recurrent="per_row",
    ),
    "kimi-k3-rocm": _Caller(
        KimiK3ROCmKDAPrefillCheckpointExporter(state_len=3),
        width=96,
        conv_window=3,
        num_spec=2,
    ),
    "qwen4exp-ple": _Caller(
        MambaPrefillCheckpointExporter(state_len=9),
        width=640,
        conv_window=9,
        num_spec=3,
        token_map=True,
    ),
}


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="needs a GPU")
@pytest.mark.parametrize("state_layout", ["DS", "SD"])
@pytest.mark.parametrize("recurrent_shape", list(RECURRENT_SHAPES))
@pytest.mark.parametrize("caller", list(CALLERS))
def test_exporter_stores_each_callers_checkpoints(
    caller: str, state_layout: str, recurrent_shape: str
):
    """Each checkpoint gets the inputs before its offset as its conv window and
    its emitted recurrent state; nothing else in either cache changes."""
    c = CALLERS[caller]
    state_shape = RECURRENT_SHAPES[recurrent_shape]
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(0)
    cu_seqlens = torch.tensor(
        [0, *torch.tensor(QUERY_LENS).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    num_tokens = sum(QUERY_LENS)
    # The token map interleaves other rows' tokens, as in a mixed spec batch.
    num_inputs = 2 * num_tokens if c.token_map else num_tokens
    lead, trail = (16, 24) if c.sliced_qkv else (0, 0)
    projection = torch.randn(
        num_inputs,
        lead + c.width + trail,
        device=device,
        dtype=torch.bfloat16,
        generator=gen,
    )
    raw_qkv = projection[:, lead : lead + c.width]
    token_indices = (
        torch.randperm(num_inputs, device=device, generator=gen)[:num_tokens]
        if c.token_map
        else torch.arange(num_tokens, device=device)
    )

    state_width = c.conv_window + c.num_spec
    if state_layout == "DS":
        conv_state = torch.randn(
            NUM_SLOTS, c.width, state_width, device=device, dtype=torch.bfloat16
        )
    else:
        conv_state = torch.randn(
            NUM_SLOTS, state_width, c.width, device=device, dtype=torch.bfloat16
        ).transpose(-1, -2)
    recurrent_state = torch.randn(
        NUM_SLOTS, *state_shape, device=device, dtype=c.recurrent_dtype
    )
    # FP32 like the kernels emit, with values the cache dtype holds exactly.
    emitted = (
        torch.randn(2 * len(OFFSETS), *state_shape, device=device, generator=gen)
        .bfloat16()
        .float()
    )
    rows = torch.randperm(emitted.shape[0], device=device, generator=gen)[
        : len(OFFSETS)
    ]
    expected_conv = conv_state.clone()
    expected_recurrent = recurrent_state.clone()
    for i, (offset, slot) in enumerate(zip(OFFSETS, STATE_SLOTS)):
        if offset == 0 or slot == NULL_BLOCK_ID:
            continue
        end = int(cu_seqlens[i]) + offset
        window = token_indices[end - c.conv_window : end]
        expected_conv[slot, :, : c.conv_window] = raw_qkv[window].T
        if c.recurrent != "none":
            row = rows[i] if c.recurrent == "rows" else i
            expected_recurrent[slot] = emitted[row].to(c.recurrent_dtype)

    checkpoint = MambaPrefillCheckpointMetadata(
        torch.tensor(OFFSETS, dtype=torch.int32, device=device),
        torch.tensor(STATE_SLOTS, dtype=torch.int32, device=device),
    )
    kwargs: dict = {}
    if c.recurrent != "none":
        kwargs.update(recurrent_checkpoint=emitted, recurrent_state=recurrent_state)
    if c.recurrent == "rows":
        kwargs.update(recurrent_rows=rows)
    if c.token_map:
        kwargs.update(token_indices=token_indices)
    c.exporter.export(
        checkpoint,
        raw_qkv=raw_qkv,
        conv_state=conv_state,
        cu_seqlens=cu_seqlens,
        **kwargs,
    )

    assert torch.equal(conv_state, expected_conv)
    assert torch.equal(recurrent_state, expected_recurrent)


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="needs a GPU")
def test_exporter_int64_token_offset():
    """Conv windows of rows past 2^31 // row stride need int64 input offsets.

    Qwen3.5 passes `raw_qkv` as the qkv slice of the packed qkvz projection,
    so its row stride is wider than its width.
    """
    width, row_stride, state_len, slot = 8192, 12288, 3, 5
    num_tokens = 2**31 // row_stride + 64
    free, _ = current_platform.mem_get_info()
    if free < num_tokens * row_stride * 2 + (1 << 30):
        pytest.skip("not enough free device memory")

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(0)
    qkvz = torch.randn(
        num_tokens, row_stride, device=device, dtype=torch.bfloat16, generator=gen
    )
    raw_qkv = qkvz[:, :width]
    cu_seqlens = torch.tensor([0, num_tokens], dtype=torch.int32, device=device)
    conv_state = torch.zeros(
        NUM_SLOTS, width, state_len, device=device, dtype=torch.bfloat16
    )
    offset = num_tokens - 16
    expected_conv = conv_state.clone()
    expected_conv[slot] = raw_qkv[offset - state_len : offset].T

    checkpoint = MambaPrefillCheckpointMetadata(
        torch.tensor([offset], dtype=torch.int32, device=device),
        torch.tensor([slot], dtype=torch.int32, device=device),
    )
    MambaPrefillCheckpointExporter(state_len=state_len).export(
        checkpoint, raw_qkv=raw_qkv, conv_state=conv_state, cu_seqlens=cu_seqlens
    )

    assert torch.equal(conv_state, expected_conv)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA Triton GDN")
def test_dual_checkpoint_mixed_rows():
    """The second sibling has no fallback but still uses its own conv window."""
    device = torch.device("cuda")
    starts = torch.tensor([0, 192, 384], dtype=torch.int32, device=device)
    offsets = torch.tensor([128, 64, 128, 0], dtype=torch.int32, device=device)
    slots = torch.tensor([1, 2, 3, NULL_BLOCK_ID], dtype=torch.int32, device=device)
    checkpoint = MambaPrefillCheckpointMetadata(offsets, slots, slots_per_sequence=2)
    qkv = torch.arange(384 * 16, device=device, dtype=torch.float32).view(384, 16)
    conv = torch.zeros(4, 16, 3, device=device)
    emitted = torch.randn(4, 2, 16, 16, device=device)
    state = torch.zeros_like(emitted)
    MambaPrefillCheckpointExporter(state_len=3).export(
        checkpoint,
        raw_qkv=qkv,
        conv_state=conv,
        cu_seqlens=starts,
        recurrent_checkpoint=emitted,
        recurrent_state=state,
    )
    for slot, end in enumerate((128, 64, 320), start=1):
        assert torch.equal(conv[slot], qkv[end - 3 : end].T)
        assert torch.equal(state[slot], emitted[slot - 1])
    assert not conv[0].any()
    assert not state[0].any()


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="needs a GPU")
def test_exporter_clears_replayssm_trackers():
    """Valid detached checkpoints zero both tracker columns without touching
    skipped rows or surrounding page bytes."""
    device = torch.device("cuda")
    width, state_len = 96, 3
    state_shape = RECURRENT_SHAPES["wide"]
    # Non-null slot 2 has offset 0; slot 0 is NULL_BLOCK_ID with offset > 0.
    offsets = [0, 64, 64, 128]
    state_slots = [2, 5, NULL_BLOCK_ID, 3]
    cu_seqlens = torch.tensor(
        [0, *torch.tensor(QUERY_LENS).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    gen = torch.Generator(device=device).manual_seed(0)
    raw_qkv = torch.randn(
        sum(QUERY_LENS), width, device=device, dtype=torch.bfloat16, generator=gen
    )
    conv_state = torch.randn(
        NUM_SLOTS, width, state_len, device=device, dtype=torch.bfloat16, generator=gen
    )
    recurrent_state = torch.randn(
        NUM_SLOTS, *state_shape, device=device, dtype=torch.float32, generator=gen
    )
    emitted = torch.randn(
        len(offsets), *state_shape, device=device, dtype=torch.float32, generator=gen
    )
    # Page-strided, 4-byte-aligned view matching in-page ReplaySSM kv_cache[-1].
    backing = torch.full(
        (NUM_SLOTS, 4096), 0x12345678, dtype=torch.int32, device=device
    )
    trackers = backing[:, 101:103]
    initial_trackers = torch.tensor(
        [
            [7, 11],
            [0, 9],
            [-1075363957, 1065729925],
            [-1148863648, -1150797041],
            [9, 0],
            [0, 9],
            [3, 5],
            [-1, -2],
        ],
        dtype=torch.int32,
        device=device,
    )
    trackers.copy_(initial_trackers)
    expected_backing = backing.clone()
    expected_backing[5, 101:103] = 0
    expected_backing[3, 101:103] = 0

    checkpoint = MambaPrefillCheckpointMetadata(
        torch.tensor(offsets, dtype=torch.int32, device=device),
        torch.tensor(state_slots, dtype=torch.int32, device=device),
    )
    MambaPrefillCheckpointExporter(state_len=state_len).export(
        checkpoint,
        raw_qkv=raw_qkv,
        conv_state=conv_state,
        recurrent_checkpoint=emitted,
        recurrent_state=recurrent_state,
        cu_seqlens=cu_seqlens,
        trackers=trackers,
    )

    assert torch.equal(backing, expected_backing)
