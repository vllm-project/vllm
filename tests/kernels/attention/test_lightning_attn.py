# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.lightning_attn import linear_decode_forward_triton
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

DEVICE = current_platform.device_type

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="Lightning attention Triton kernels require CUDA/ROCm or XPU.",
)

NUM_HEADS = [4, 8]
HEAD_SIZES = [64]
BATCH_SIZES = [1, 2]
SEQ_LENGTHS = [16]
DTYPES = [torch.float32]


def reference_lightning_attention(q, k, v, ed, block_size, kv_history):
    """Reference implementation of lightning attention core algorithm.

    The difference from the main implementation is that this processes
    each step sequentially, instead of using parallelized triton kernels
    """
    B, H, S, D = q.shape
    E = v.shape[-1]
    dtype = q.dtype
    output = torch.zeros((B, H, S, E), dtype=dtype, device=q.device)

    # Use clone() to ensure an independent copy
    if kv_history is None:
        kv_cache = torch.zeros((B, H, D, E), dtype=dtype, device=q.device)
    else:
        kv_cache = kv_history.clone()

    # More efficient implementation
    # Convert decay factors to matrix form
    decay = torch.exp(-ed).view(1, -1, 1, 1) if ed.dim() == 1 else torch.exp(-ed)

    for b in range(B):
        for step in range(S):
            # Process all heads at once for this position
            q_bs = q[b, :, step]  # [H, D]
            k_bs = k[b, :, step]  # [H, D]
            v_bs = v[b, :, step]  # [H, E]

            # Calculate KV outer products for all heads
            for h in range(H):
                # Calculate KV outer product
                kv_outer = torch.outer(k_bs[h], v_bs[h])

                # Update KV cache with decay
                # Note: Using the same order as in the Triton kernel
                kv_cache[b, h] = decay[0, h, 0, 0] * kv_cache[b, h] + kv_outer

                # Calculate attention output
                output[b, h, step] = torch.matmul(q_bs[h], kv_cache[b, h])

    # Match the shape returned by the actual implementation
    # The actual implementation returns a tensor of shape [B, H, 2, D, E]
    # where dimension 2 contains both KV and KV history
    kv_reshaped = kv_cache.unsqueeze(2)  # [B, H, 1, D, E]
    final_kv_cache = torch.cat([kv_reshaped, kv_reshaped], dim=2)  # [B, H, 2, D, E]

    return output, final_kv_cache


def reference_linear_decode(q, k, v, kv_caches, slope_rate, slot_idx):
    """Reference implementation: linear attention decode function."""
    B, H, _, D = q.shape
    output = torch.zeros(B, H * D, dtype=q.dtype, device=q.device)

    # Calculate decay factors once (more efficient)
    decay = torch.exp(-slope_rate).view(-1, 1, 1)  # [H, 1, 1]

    # Process each batch
    for b in range(B):
        slot_id = slot_idx[b].item()

        # Skip padding positions
        if slot_id == -1:
            continue

        # Process all heads at once for this batch
        q_b = q[b, :, 0]  # [H, D]
        k_b = k[b, :, 0]  # [H, D]
        v_b = v[b, :, 0]  # [H, D]

        # Process each attention head
        for h in range(H):
            # Get current query, key and value
            q_bh = q_b[h]
            k_bh = k_b[h]
            v_bh = v_b[h]

            # Get cache
            kv_cache_old = kv_caches[b, h]

            # Calculate new key-value outer product
            kv_outer = torch.outer(k_bh, v_bh)

            # Apply decay and update cache
            kv_new = kv_outer + decay[h, 0, 0] * kv_cache_old

            # Calculate output
            out_h = torch.matmul(q_bh, kv_new)

            # Update output and cache
            output[b, h * D : (h + 1) * D] = out_h
            kv_caches[b, h] = kv_new

    return output


@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_linear_decode_forward_triton(
    batch_size: int,
    num_heads: int,
    head_size: int,
    dtype: torch.dtype,
):
    torch.set_default_device(DEVICE)
    set_random_seed(42)
    base = 0.01
    q = base * torch.randn(batch_size, num_heads, 1, head_size, dtype=dtype)
    k = base * torch.randn(batch_size, num_heads, 1, head_size, dtype=dtype)
    v = base * torch.randn(batch_size, num_heads, 1, head_size, dtype=dtype)

    kv_caches = base * torch.randn(
        batch_size, num_heads, head_size, head_size, dtype=dtype, device=DEVICE
    )

    kv_caches_copy = kv_caches.clone()

    slope_rate = torch.zeros(num_heads, device=DEVICE)
    for h in range(num_heads):
        slope_rate[h] = 0.1 * (h + 1)

    slot_idx = torch.arange(batch_size, device=DEVICE)

    triton_output = linear_decode_forward_triton(
        q, k, v, kv_caches, slope_rate, slot_idx
    )

    reference_output = reference_linear_decode(
        q, k, v, kv_caches_copy, slope_rate, slot_idx
    )
    torch.testing.assert_close(triton_output, reference_output, rtol=1e-1, atol=1e-1)
    torch.testing.assert_close(kv_caches, kv_caches_copy, rtol=1e-1, atol=1e-1)

    assert triton_output.shape == (batch_size, num_heads * head_size)


@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_linear_decode_forward_triton_with_padding(
    num_heads: int,
    head_size: int,
    dtype: torch.dtype,
):
    torch.set_default_device(DEVICE)
    set_random_seed(42)

    batch_size = 4
    base = 0.01
    q = base * torch.randn(batch_size, num_heads, 1, head_size, dtype=dtype)
    k = base * torch.randn(batch_size, num_heads, 1, head_size, dtype=dtype)
    v = base * torch.randn(batch_size, num_heads, 1, head_size, dtype=dtype)

    kv_caches = base * torch.randn(
        batch_size, num_heads, head_size, head_size, dtype=dtype, device=DEVICE
    )

    kv_caches_copy = kv_caches.clone()

    slope_rate = torch.zeros(num_heads, device=DEVICE)
    for h in range(num_heads):
        slope_rate[h] = 0.1 * (h + 1)

    slot_idx = torch.tensor([0, 1, -1, 2], device=DEVICE)

    triton_output = linear_decode_forward_triton(
        q, k, v, kv_caches, slope_rate, slot_idx
    )

    reference_output = reference_linear_decode(
        q, k, v, kv_caches_copy, slope_rate, slot_idx
    )

    padding_mask = (slot_idx != -1).unsqueeze(1).expand(-1, num_heads * head_size)

    triton_masked = triton_output[padding_mask]
    reference_masked = reference_output[padding_mask]

    atol, rtol = 1.5e-1, 1.5e-1

    valid_indices = slot_idx != -1

    for i in range(batch_size):
        if valid_indices[i] > 0:
            torch.testing.assert_close(
                kv_caches[i], kv_caches_copy[i], rtol=rtol, atol=atol
            )

    torch.testing.assert_close(triton_masked, reference_masked, rtol=rtol, atol=atol)

    assert triton_output.shape == (batch_size, num_heads * head_size)


@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("seq_len", SEQ_LENGTHS)
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_lightning_attention_reference(
    batch_size: int,
    num_heads: int,
    head_size: int,
    seq_len: int,
    dtype: torch.dtype,
):
    torch.set_default_device(DEVICE)
    set_random_seed(42)

    base = 0.01
    q = base * torch.randn(batch_size, num_heads, seq_len, head_size, dtype=dtype)
    k = base * torch.randn(batch_size, num_heads, seq_len, head_size, dtype=dtype)
    v = base * torch.randn(batch_size, num_heads, seq_len, head_size, dtype=dtype)

    ed = torch.zeros(num_heads, device=DEVICE)
    for h in range(num_heads):
        ed[h] = 0.1 * (h + 1)

    kv_history = base * torch.randn(
        batch_size, num_heads, head_size, head_size, dtype=dtype, device=DEVICE
    )

    kv_history_clone = kv_history.clone()

    ref_output, ref_kv_cache = reference_lightning_attention(
        q, k, v, ed, 256, kv_history
    )

    from vllm.model_executor.layers.lightning_attn import lightning_attention

    actual_output, actual_kv_cache = lightning_attention(
        q, k, v, ed, 256, kv_history_clone
    )

    atol, rtol = 1.5e-1, 1.5e-1
    torch.testing.assert_close(ref_output, actual_output, rtol=rtol, atol=atol)
    torch.testing.assert_close(ref_kv_cache, actual_kv_cache, rtol=rtol, atol=atol)

    assert ref_output.shape == (batch_size, num_heads, seq_len, head_size)
    assert ref_kv_cache.shape == actual_kv_cache.shape


@torch.inference_mode()
def test_bailing_prefill_exports_state_at_checkpoint():
    """A checkpoint holds the state of the prefill stopped at its offset.

    One offset is on the kernel's 256-token block grid and one is not. A decode
    leads the batch, and nothing else in the cache changes, including the null
    block of a row whose checkpoint block was not reserved.
    """
    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointMetadata,
    )
    from vllm.model_executor.layers.mamba.linear.bailing_linear_attn import (
        jit_linear_forward_prefix,
        linear_attention_prefill_and_mix,
    )
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    torch.set_default_device(DEVICE)
    set_random_seed(0)
    heads, dim = 4, 64
    slope = 0.1 * torch.arange(1, heads + 1, dtype=torch.float32)
    initial = 0.01 * torch.randn(8, heads, dim, dim)
    kv_cache = initial.clone()

    def run(qkv, num_decodes, prefill_lens, slots, checkpoint=None):
        kv_cache.copy_(initial)
        lens = [1] * num_decodes + prefill_lens
        metadata = SimpleNamespace(
            num_decodes=num_decodes,
            num_prefills=len(prefill_lens),
            num_decode_tokens=num_decodes,
            query_start_loc=torch.tensor([0, *lens]).cumsum(0),
            state_indices_tensor_p=torch.tensor(slots[num_decodes:]),
            checkpoint=checkpoint,
        )
        q, k, v = qkv
        out = linear_attention_prefill_and_mix(
            q,
            k,
            v,
            kv_cache,
            torch.tensor(slots),
            metadata,
            slope,
            256,
            decode_fn=lambda q, *_: q.new_zeros(num_decodes, heads * dim),
            prefix_fn=jit_linear_forward_prefix,
        )
        return out[num_decodes:], kv_cache.clone()

    prefill_lens, offsets = [600, 300, 400], [512, 100, 256]
    slots, ckpt_slots = [1, 2, 3, 4], [5, 6, NULL_BLOCK_ID]
    qkv = [0.1 * torch.randn(1 + sum(prefill_lens), heads, dim) for _ in range(3)]
    checkpoint = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=torch.tensor(offsets, dtype=torch.int32),
        state_indices=torch.tensor(ckpt_slots, dtype=torch.int32),
        offsets=offsets,
    )
    out, without_checkpoint = run(qkv, 1, prefill_lens, slots)
    out_ckpt, with_checkpoint = run(qkv, 1, prefill_lens, slots, checkpoint)

    starts = [1 + sum(prefill_lens[:i]) for i in range(len(prefill_lens))]
    for start, offset, slot, ckpt_slot in zip(starts, offsets, slots[1:], ckpt_slots):
        if ckpt_slot == NULL_BLOCK_ID:
            continue
        part = [x[start : start + offset] for x in qkv]
        _, stopped = run(part, 0, [offset], [slot])
        torch.testing.assert_close(
            with_checkpoint[ckpt_slot], stopped[slot], rtol=0, atol=0
        )
        with_checkpoint[ckpt_slot] = without_checkpoint[ckpt_slot]
    torch.testing.assert_close(with_checkpoint, without_checkpoint)

    # Splitting changes the kernel's tiling, so the outputs differ by its
    # rounding; the split must be no less accurate than the single pass.
    ref = []
    for start, n, slot in zip(starts, prefill_lens, slots[1:]):
        q, k, v = (x[start : start + n].transpose(0, 1)[None].double() for x in qkv)
        out_ref, _ = reference_lightning_attention(
            q, k, v, slope.double(), 256, initial[slot][None].double()
        )
        ref.append(out_ref[0].transpose(0, 1).reshape(n, -1))
    error = lambda o: (o.double() - torch.cat(ref)).abs().max()
    assert error(out_ckpt) <= 2 * error(out)


_BAILING_NULL_CKPT_GPU_VMM_SCRIPT = r"""
import ctypes
from types import SimpleNamespace
import torch
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata
from vllm.model_executor.layers.mamba.linear.bailing_linear_attn import (
    jit_linear_forward_prefix,
    linear_attention_prefill_and_mix,
)
from vllm.utils.extensible_tensor import (
    _VirtualBuffer,
    granule_size,
    uint8_tensor_from_ptr,
)
from vllm.utils.vmm_driver import _MEM_LOCATION_TYPE_DEVICE, _MemAccessDesc
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

torch.cuda.init()
dev = 0
gran = granule_size(dev)
num_slots = 6
buf = _VirtualBuffer(num_slots * gran, device_index=dev)
try:
    # Map slot 0 (NULL_BLOCK_ID) with hardware PROT_READ: any write to slot 0
    # (even rewriting the same value) faults with CUDA_ERROR_ILLEGAL_ADDRESS.
    buf._map_chunk_at(0, gran)
    desc = _MemAccessDesc()
    desc.location.type = _MEM_LOCATION_TYPE_DEVICE
    desc.location.id = dev
    desc.flags = 1  # CU_MEM_ACCESS_FLAGS_PROT_READ
    buf._driver._check(
        buf._driver._fns["set_access"](buf.base_ptr, gran, ctypes.byref(desc), 1)
    )
    buf.ensure_committed_range(gran, num_slots * gran)
    raw = uint8_tensor_from_ptr(buf.base_ptr, num_slots * gran, dev)

    heads, dim = 4, 64
    kv_cache = torch.as_strided(
        raw.view(torch.float32),
        size=(num_slots, heads, dim, dim),
        stride=(gran // 4, dim * dim, dim, 1),
    )
    torch.manual_seed(0)
    kv_cache[1:].copy_(
        0.01 * torch.randn(num_slots - 1, heads, dim, dim, device="cuda")
    )
    slope = 0.1 * torch.arange(1, heads + 1, dtype=torch.float32, device="cuda")

    prefill_lens = [128, 128]
    offsets = [64, 64]
    slots = [1, 2]
    ckpt_slots = [4, NULL_BLOCK_ID]
    qkv = [
        0.1 * torch.randn(sum(prefill_lens), heads, dim, device="cuda")
        for _ in range(3)
    ]
    checkpoint = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=torch.tensor(offsets, dtype=torch.int32, device="cuda"),
        state_indices=torch.tensor(ckpt_slots, dtype=torch.int32, device="cuda"),
        offsets=offsets,
    )
    metadata = SimpleNamespace(
        num_decodes=0,
        num_prefills=len(prefill_lens),
        num_decode_tokens=0,
        query_start_loc=torch.tensor([0, 128, 256], dtype=torch.int32, device="cuda"),
        state_indices_tensor_p=torch.tensor(slots, dtype=torch.int32, device="cuda"),
        checkpoint=checkpoint,
    )
    out = linear_attention_prefill_and_mix(
        qkv[0],
        qkv[1],
        qkv[2],
        kv_cache,
        torch.tensor(slots, dtype=torch.int32, device="cuda"),
        metadata,
        slope,
        64,
        decode_fn=lambda *_: torch.empty((0, heads * dim), device="cuda"),
        prefix_fn=jit_linear_forward_prefix,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    assert torch.isfinite(kv_cache[4]).all()
    print("BAILING_VMM_OK")
finally:
    buf.free()
"""

_BAILING_NULL_CKPT_CPU_MPROTECT_SCRIPT = r"""
import ctypes
import mmap
from types import SimpleNamespace
import torch
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata
from vllm.model_executor.layers.mamba.linear.bailing_linear_attn import (
    linear_attention_prefill_and_mix,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

ps = mmap.PAGESIZE
num_slots, heads, dim = 5, 4, 32  # 4*32*32*4 = 16384 bytes = 4 pages per slot
slot_bytes = heads * dim * dim * 4
assert slot_bytes % ps == 0
mm = mmap.mmap(-1, num_slots * slot_bytes, prot=mmap.PROT_READ | mmap.PROT_WRITE)
addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
kv_cache = torch.frombuffer(mm, dtype=torch.float32).view(num_slots, heads, dim, dim)
torch.manual_seed(0)
kv_cache[1:].copy_(torch.randn(num_slots - 1, heads, dim, dim))

# Mark slot 0 (NULL_BLOCK_ID) PROT_NONE: any read OR write triggers SIGSEGV.
libc = ctypes.CDLL("libc.so.6", use_errno=True)
assert libc.mprotect(ctypes.c_void_p(addr), ctypes.c_size_t(slot_bytes), 0) == 0


def stub_prefix(q, k, v, state, slope_rate, block_size, layer_idx=None):
    state.add_(0.5)
    return q.transpose(0, 1).reshape(q.shape[1], -1)


q = torch.randn(16, heads, dim)
checkpoint = MambaPrefillCheckpointMetadata(
    checkpoint_offsets=torch.tensor([4, 4], dtype=torch.int32),
    state_indices=torch.tensor([3, NULL_BLOCK_ID], dtype=torch.int32),
    offsets=[4, 4],
)
metadata = SimpleNamespace(
    num_decodes=0,
    num_prefills=2,
    num_decode_tokens=0,
    query_start_loc=torch.tensor([0, 8, 16], dtype=torch.int32),
    state_indices_tensor_p=torch.tensor([1, 2], dtype=torch.int32),
    checkpoint=checkpoint,
)
out = linear_attention_prefill_and_mix(
    q,
    q,
    q,
    kv_cache,
    torch.tensor([1, 2], dtype=torch.int32),
    metadata,
    torch.ones(heads),
    4,
    decode_fn=lambda *_: torch.empty((0, heads * dim)),
    prefix_fn=stub_prefix,
)
assert out.shape == (16, heads * dim)
print("BAILING_MPROTECT_OK")
_ = mm
"""


def test_bailing_prefill_null_checkpoint_zero_write_gpu_vmm():
    """Writing back the same value to NULL_BLOCK_ID violates true NO-OP.

    With slot 0 mapped hardware PROT_READ via CUDA VMM, a checkpoint row whose
    state_index is NULL_BLOCK_ID must perform zero stores to slot 0.
    """
    import subprocess
    import sys

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from vllm.utils.vmm_driver import get_vmm_driver

    reason = get_vmm_driver().unusable_runtime_reason(0)
    if reason is not None:
        pytest.skip(f"CUDA VMM unavailable: {reason}")

    proc = subprocess.run(
        [sys.executable, "-c", _BAILING_NULL_CKPT_GPU_VMM_SCRIPT],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"Expected zero GPU writes to PROT_READ NULL_BLOCK_ID slot 0:\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_bailing_prefill_null_checkpoint_zero_access_cpu_mprotect():
    """On CPU with slot 0 marked PROT_NONE, exporting a NULL_BLOCK_ID checkpoint
    must neither read nor write slot 0 (no SIGSEGV)."""
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-c", _BAILING_NULL_CKPT_CPU_MPROTECT_SCRIPT],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"Expected zero CPU access to PROT_NONE NULL_BLOCK_ID slot 0 "
        f"(rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


@pytest.mark.parametrize("seq_len", [1, 63, 64, 65, 255, 256, 257, 300, 512, 769])
@pytest.mark.parametrize("with_history", [False, True])
@torch.inference_mode()
def test_lightning_attention_prefill_decay(seq_len, with_history):
    """Prefill must decay prior state once before attending to each token."""
    from vllm.model_executor.layers.lightning_attn import lightning_attention

    set_random_seed(42)
    shape = (2, 4, seq_len, 64)
    q, k, v = [
        torch.nn.functional.silu(torch.randn(shape, device=DEVICE)) for _ in range(3)
    ]
    slopes = torch.tensor([0.0, 0.01, 0.5, 0.917], device=DEVICE)
    history = torch.randn(2, 4, 64, 64, device=DEVICE) if with_history else None
    original_history = history.clone() if history is not None else None

    # Evaluate the causal recurrence in closed form, in double precision.
    q64, k64, v64 = [x.double() for x in (q, k, v)]
    positions = torch.arange(seq_len, device=DEVICE)
    distance = positions[:, None] - positions[None, :]
    weights = torch.exp(-slopes.double()[:, None, None] * distance.clamp(min=0))
    weights = weights * (distance >= 0)
    expected = ((q64 @ k64.transpose(-1, -2)) * weights) @ v64
    decay = torch.exp(-slopes.double()[:, None, None] * (positions[:, None] + 1))
    if history is not None:
        expected += (q64 @ history.double()) * decay
    final_weights = torch.exp(-slopes.double()[:, None] * positions.flip(0))
    expected_state = (k64.transpose(-1, -2) * final_weights[:, None, :]) @ v64
    if history is not None:
        expected_state += torch.exp(-slopes.double()[:, None, None] * seq_len) * history

    output, states = lightning_attention(q, k, v, slopes, kv_history=history)

    # Allow TF32 rounding, while keeping errors relative to each head's scale.
    output_scale = expected.square().mean(dim=(-2, -1), keepdim=True).sqrt()
    state_scale = expected_state.square().mean(dim=(-2, -1), keepdim=True).sqrt()
    torch.testing.assert_close(
        output.double() / output_scale, expected / output_scale, atol=0.03, rtol=0.01
    )
    torch.testing.assert_close(
        states[:, :, -1].double() / state_scale,
        expected_state / state_scale,
        atol=0.03,
        rtol=0.01,
    )
    if history is not None:
        torch.testing.assert_close(history, original_history, atol=0, rtol=0)
