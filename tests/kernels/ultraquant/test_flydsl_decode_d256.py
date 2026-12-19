# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for the production UltraQuant D=256 FlyDSL decode."""

import pytest
import torch

from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.ops.flydsl_ultraquant_decode import (
    flydsl_ultraquant_decode_attention,
    is_ultraquant_flydsl_available,
    ultraquant_flydsl_decode_eligible,
)
from vllm.v1.attention.ops.ultraquant.format import slot_size
from vllm.v1.attention.ops.ultraquant.reference import (
    hadamard_matrix,
    reference_ultraquant_attention,
)
from vllm.v1.attention.ops.ultraquant.triton_store import ultraquant_store

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA/HIP device"
)


def _build_paged_cache(key, value, block_size):
    batch_size, seq_len, num_kv_heads, head_size = key.shape
    blocks_per_seq = (seq_len + block_size - 1) // block_size
    kv_cache = torch.zeros(
        batch_size * blocks_per_seq,
        block_size,
        num_kv_heads,
        slot_size(head_size),
        dtype=torch.uint8,
        device=key.device,
    )
    block_table = torch.arange(
        batch_size * blocks_per_seq,
        dtype=torch.int32,
        device=key.device,
    ).view(batch_size, blocks_per_seq)
    slot_mapping = torch.arange(
        batch_size * blocks_per_seq * block_size,
        dtype=torch.int64,
        device=key.device,
    ).view(batch_size, -1)[:, :seq_len]
    ultraquant_store(
        key.reshape(-1, num_kv_heads, head_size),
        value.reshape(-1, num_kv_heads, head_size),
        kv_cache,
        slot_mapping.reshape(-1),
    )
    return kv_cache, block_table


@pytest.mark.parametrize(
    ("batch_size", "query_group_size", "block_size", "contiguous_query"),
    [
        (1, 8, 32, True),
        (8, 8, 64, True),
        (9, 8, 256, True),
        (1, 16, 32, True),
        (1, 6, 16, True),
        (1, 6, 32, True),
        (2, 6, 64, True),
        (1, 6, 128, True),
        (1, 6, 256, True),
        (1, 6, 32, False),
    ],
)
def test_flydsl_decode_matches_reference(
    batch_size,
    query_group_size,
    block_size,
    contiguous_query,
):
    if not ultraquant_flydsl_decode_eligible(
        head_size=256,
        num_kv_groups=query_group_size,
        has_sinks=False,
        sliding_window=None,
        flydsl_loaded=is_ultraquant_flydsl_available(),
    ):
        pytest.skip("UltraQuant D=256 FlyDSL kernel is unavailable")

    set_random_seed(0x57A1D + batch_size + block_size + query_group_size)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_kv_heads = 1
    head_size = 256
    seq_len = 2048
    scale = head_size**-0.5

    key = torch.randn(
        batch_size,
        seq_len,
        num_kv_heads,
        head_size,
        dtype=dtype,
        device=device,
    )
    value = torch.randn_like(key)
    if contiguous_query:
        qkv = torch.randn(
            batch_size,
            query_group_size + 2 * num_kv_heads,
            head_size,
            dtype=dtype,
            device=device,
        )
        query = qkv[:, :query_group_size]
    else:
        query_storage = torch.randn(
            batch_size,
            query_group_size,
            head_size * 2,
            dtype=dtype,
            device=device,
        )
        query = query_storage[..., ::2]
    kv_cache, block_table = _build_paged_cache(key, value, block_size)
    seq_lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)
    hadamard = hadamard_matrix(head_size, device)

    actual = flydsl_ultraquant_decode_attention(
        query=query,
        kv_cache=kv_cache,
        block_table=block_table,
        seq_lens=seq_lens,
        scale=scale,
        PiT=hadamard,
        max_seq_len=seq_len,
    )
    expected = reference_ultraquant_attention(
        query=query,
        key=key,
        value=value,
        scale=scale,
    )

    actual_f32 = actual.float()
    expected_f32 = expected.float()
    cosine = torch.nn.functional.cosine_similarity(
        actual_f32.flatten(), expected_f32.flatten(), dim=0
    )
    error = (actual_f32 - expected_f32).abs()
    assert cosine > 0.995
    assert error.mean() < 0.05
    assert error.max() < 0.8


def _cosine(actual, expected) -> float:
    return torch.nn.functional.cosine_similarity(
        actual.float().reshape(-1),
        expected.float().reshape(-1),
        dim=0,
    ).item()


def test_flydsl_verify_ragged_and_padded_matches_reference():
    """One KV read scores a ragged verify, including CUDA-graph padding rows."""
    if not ultraquant_flydsl_decode_eligible(
        head_size=256,
        num_kv_groups=6,
        has_sinks=False,
        sliding_window=None,
        flydsl_loaded=is_ultraquant_flydsl_available(),
    ):
        pytest.skip("UltraQuant D=256 FlyDSL kernel is unavailable")

    device = torch.device("cuda")
    dtype = torch.bfloat16
    Hk, Hq, D = 1, 6, 256
    block_size = 64
    seq_len = 128
    query_lens = [2, 4]
    scale = D**-0.5
    hadamard = hadamard_matrix(D, device)

    for repeat in range(20):
        set_random_seed(0x71A0 + repeat)
        key = torch.randn(len(query_lens), seq_len, Hk, D, dtype=dtype, device=device)
        value = torch.randn_like(key)
        kv_cache, block_table = _build_paged_cache(key, value, block_size)
        seq_lens = torch.full(
            (len(query_lens),), seq_len, dtype=torch.int32, device=device
        )
        real_rows = sum(query_lens)
        pad_rows = 2
        num_rows = real_rows + pad_rows
        query = torch.randn(num_rows, Hq, D, dtype=dtype, device=device)
        query_start_loc = torch.tensor(
            [0, query_lens[0], real_rows], dtype=torch.int32, device=device
        )
        actual = flydsl_ultraquant_decode_attention(
            query=query,
            kv_cache=kv_cache,
            block_table=block_table,
            seq_lens=seq_lens,
            scale=scale,
            PiT=hadamard,
            max_seq_len=seq_len,
            query_start_loc=query_start_loc,
            num_verify_tokens=max(query_lens),
        )
        row = 0
        for req, q_len in enumerate(query_lens):
            for j in range(q_len):
                ctx = seq_len - q_len + 1 + j
                expected = reference_ultraquant_attention(
                    query=query[row : row + 1],
                    key=key[req : req + 1, :ctx],
                    value=value[req : req + 1, :ctx],
                    scale=scale,
                )
                cos = _cosine(actual[row], expected)
                assert cos > 0.995, (repeat, req, j, cos)
                row += 1
        assert row == real_rows


def _require_verify_kernel():
    if not ultraquant_flydsl_decode_eligible(
        head_size=256,
        num_kv_groups=6,
        has_sinks=False,
        sliding_window=None,
        flydsl_loaded=is_ultraquant_flydsl_available(),
    ):
        pytest.skip("UltraQuant D=256 FlyDSL kernel is unavailable")


@pytest.mark.parametrize("query_lens", [[2, 4], [1, 3, 6], [5, 5, 2, 6]])
def test_flydsl_verify_wider_width_is_bit_identical(query_lens):
    """A batch narrower than the configured width gives the same bits.

    The serve path always launches the configured width and relies on the kernel
    masking each request with query_start_loc.
    """
    _require_verify_kernel()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    Hk, Hq, D = 1, 6, 256
    block_size, seq_len = 64, 256
    scale = D**-0.5
    hadamard = hadamard_matrix(D, device)
    set_random_seed(0x5EED)
    num_reqs = len(query_lens)
    key = torch.randn(num_reqs, seq_len, Hk, D, dtype=dtype, device=device)
    kv_cache, block_table = _build_paged_cache(key, torch.randn_like(key), block_size)
    seq_lens = torch.full((num_reqs,), seq_len, dtype=torch.int32, device=device)
    rows = sum(query_lens)
    query = torch.randn(rows, Hq, D, dtype=dtype, device=device)
    qsl = torch.tensor(
        [0, *torch.tensor(query_lens).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )

    def run(width):
        return flydsl_ultraquant_decode_attention(
            query=query,
            kv_cache=kv_cache,
            block_table=block_table,
            seq_lens=seq_lens,
            scale=scale,
            PiT=hadamard,
            max_seq_len=seq_len,
            query_start_loc=qsl,
            num_verify_tokens=width,
        )[:rows].clone()

    exact = run(max(query_lens))
    for width in range(max(max(query_lens), 2), 9):
        assert torch.equal(run(width), exact), width


def test_flydsl_verify_warmup_builds_every_kernel_a_serve_can_launch():
    _require_verify_kernel()
    from vllm.v1.attention.ops import flydsl_ultraquant_decode as ops

    device = torch.device("cuda")
    dtype = torch.bfloat16
    Hk, Hq, D, block_size, width = 4, 24, 256, 128, 6
    blocks_per_seq = 2064  # the block table of a 262144-token model
    hadamard = hadamard_matrix(D, device)
    key = torch.randn(1, block_size, Hk, D, dtype=dtype, device=device)
    kv_cache, _ = _build_paged_cache(key, torch.randn_like(key), block_size)
    block_table = torch.zeros(1, blocks_per_seq, dtype=torch.int32, device=device)
    # A strided query, as a fused qkv projection hands over.
    qkv = torch.randn(64 * width, (Hq + 2 * Hk) * D, dtype=dtype, device=device)
    query = qkv[:, : Hq * D].view(-1, Hq, D)

    assert ops.warmup_ultraquant_verify_kernels(
        query=query[:width],
        kv_cache=kv_cache,
        block_table=block_table,
        scale=D**-0.5,
        PiT=hadamard,
        buf_holder=None,
        max_num_kv_splits=4,
        num_verify_tokens=width,
        max_reqs=256,
        pool_rows=512,
    )
    keys = set(ops._KERN_CACHE)
    caps = {k[1] for k in keys if k[-1] == width}
    assert {64, 128, 256} <= caps

    for reqs in (1, 2, 3, 4, 5, 8, 9, 16, 33, 64):
        rows = reqs * width
        flydsl_ultraquant_decode_attention(
            query=query[:rows],
            kv_cache=kv_cache,
            block_table=block_table.expand(reqs, -1).contiguous(),
            seq_lens=torch.full((reqs,), width, dtype=torch.int32, device=device),
            scale=D**-0.5,
            PiT=hadamard,
            max_seq_len=0,
            query_start_loc=torch.arange(
                0, rows + 1, width, dtype=torch.int32, device=device
            ),
            num_verify_tokens=width,
            pool_rows=512,
        )
    assert set(ops._KERN_CACHE) == keys, "a launch built a kernel after warmup"


@pytest.mark.parametrize("query_group_size", [6, 8, 16])
@pytest.mark.parametrize("width", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize(("num_reqs", "seq_len"), [(1, 1024), (4, 8192), (12, 4096)])
def test_flydsl_verify_matches_single_token_launches(
    query_group_size, width, num_reqs, seq_len
):
    """One verify launch scores the same values as one launch per token.

    The shipping split launches the single-token kernel once per verify token.
    Both read the same cache, so the verify kernel must agree with it row by row.
    """
    if not ultraquant_flydsl_decode_eligible(
        head_size=256,
        num_kv_groups=query_group_size,
        has_sinks=False,
        sliding_window=None,
        flydsl_loaded=is_ultraquant_flydsl_available(),
    ):
        pytest.skip("UltraQuant D=256 FlyDSL kernel is unavailable")

    device = torch.device("cuda")
    dtype = torch.bfloat16
    Hk, D = 1, 256
    Hq = Hk * query_group_size
    block_size = 64
    scale = D**-0.5
    hadamard = hadamard_matrix(D, device)

    for repeat in range(3):
        set_random_seed(0xC0DE + width * 31 + num_reqs + repeat)
        key = torch.randn(num_reqs, seq_len, Hk, D, dtype=dtype, device=device)
        value = torch.randn_like(key)
        kv_cache, block_table = _build_paged_cache(key, value, block_size)
        seq_lens = torch.full((num_reqs,), seq_len, dtype=torch.int32, device=device)
        # A peaked softmax exposes score errors that a flat one hides.
        query = 4 * torch.randn(num_reqs * width, Hq, D, dtype=dtype, device=device)
        query_start_loc = torch.arange(
            0, (num_reqs + 1) * width, width, dtype=torch.int32, device=device
        )
        # The launcher returns a pooled buffer, so copy before the next launch.
        verify = flydsl_ultraquant_decode_attention(
            query=query,
            kv_cache=kv_cache,
            block_table=block_table,
            seq_lens=seq_lens,
            scale=scale,
            PiT=hadamard,
            max_seq_len=seq_len,
            query_start_loc=query_start_loc,
            num_verify_tokens=width,
        ).clone()
        for j in range(width):
            rows = torch.arange(num_reqs, device=device) * width + j
            single = flydsl_ultraquant_decode_attention(
                query=query[rows],
                kv_cache=kv_cache,
                block_table=block_table,
                seq_lens=(seq_lens - width + 1 + j).to(torch.int32),
                scale=scale,
                PiT=hadamard,
                max_seq_len=seq_len,
            )
            assert _cosine(verify[rows], single) > 0.9999, (repeat, j)
            assert (verify[rows].float() - single.float()).abs().max() < 0.05, (
                repeat,
                j,
            )


def test_flydsl_verify_cache_past_4gib():
    """A block id past 4 GiB must not wrap the 32-bit cache offset."""
    if not ultraquant_flydsl_decode_eligible(
        head_size=256,
        num_kv_groups=6,
        has_sinks=False,
        sliding_window=None,
        flydsl_loaded=is_ultraquant_flydsl_available(),
    ):
        pytest.skip("UltraQuant D=256 FlyDSL kernel is unavailable")

    device = torch.device("cuda")
    free_bytes, _total = torch.accelerator.get_memory_info()
    slot = slot_size(256)
    block_size = 64
    stride = block_size * slot
    blocks_needed = (1 << 32) // stride + 2
    nbytes = blocks_needed * stride
    if free_bytes < nbytes + (1 << 30):
        pytest.skip("need a KV cache larger than 4 GiB")

    set_random_seed(0x46B)
    dtype = torch.bfloat16
    Hk, Hq, D = 1, 6, 256
    seq_len = 64
    scale = D**-0.5
    key = torch.randn(1, seq_len, Hk, D, dtype=dtype, device=device)
    value = torch.randn_like(key)
    kv_cache = torch.zeros(
        blocks_needed, block_size, Hk, slot, dtype=torch.uint8, device=device
    )
    phys = blocks_needed - 1
    block_table = torch.tensor([[phys]], dtype=torch.int32, device=device)
    slot_mapping = torch.arange(seq_len, dtype=torch.int64, device=device) + (
        phys * block_size
    )
    ultraquant_store(
        key.reshape(-1, Hk, D),
        value.reshape(-1, Hk, D),
        kv_cache,
        slot_mapping,
    )
    query = torch.randn(1, Hq, D, dtype=dtype, device=device)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    actual = flydsl_ultraquant_decode_attention(
        query=query,
        kv_cache=kv_cache,
        block_table=block_table,
        seq_lens=seq_lens,
        scale=scale,
        PiT=hadamard_matrix(D, device),
        max_seq_len=seq_len,
    )
    expected = reference_ultraquant_attention(
        query=query, key=key, value=value, scale=scale
    )
    assert _cosine(actual, expected) > 0.995


@pytest.mark.parametrize("variant", ["turboquant", "ultraquant"])
def test_reduce_partitions_past_int32(variant):
    """Token offset past INT32_MAX elements must not wrap in _reduce_partitions."""
    from vllm.v1.attention.ops.flydsl_turboquant_decode import (
        _reduce_partitions as tq_reduce,
    )
    from vllm.v1.attention.ops.flydsl_ultraquant_decode import (
        _reduce_partitions as uq_reduce,
    )

    n_tokens, hk, parts, qg, head_size = 4097, 8, 64, 8, 128
    hq = hk * qg
    # Per-token element stride is 524,288, so n=4096 reaches element offset 2^31.
    # uint8 exercises the same >INT32_MAX element offset in ~2.2 GiB of device memory.
    nbytes = n_tokens * hk * parts * qg * head_size + (256 << 20)
    free_bytes, _total = torch.accelerator.get_memory_info()
    if free_bytes < nbytes + (512 << 20):
        pytest.skip("need ~2.8 GiB free device memory")

    device = torch.device("cuda")
    segm_out = torch.ones(
        (n_tokens, hk, parts, qg, head_size), dtype=torch.uint8, device=device
    )
    segm_out[-1] = 3
    segm_max = torch.zeros(
        (n_tokens, hk, parts, qg), dtype=torch.float32, device=device
    )
    segm_sum = torch.ones((n_tokens, hk, parts, qg), dtype=torch.float32, device=device)
    out = torch.empty((n_tokens, hq, head_size), dtype=torch.bfloat16, device=device)

    if variant == "turboquant":
        tq_reduce[(n_tokens, hq)](
            out,
            segm_out,
            segm_max,
            segm_sum,
            out.stride(0),
            out.stride(1),
            NUM_KV_HEADS=hk,
            QG=qg,
            NUM_PARTS=parts,
            HEAD_SIZE=head_size,
        )
    else:
        block_d = 64
        uq_reduce[(n_tokens, hq, head_size // block_d)](
            out,
            segm_out,
            segm_max,
            segm_sum,
            out.stride(0),
            out.stride(1),
            NUM_KV_HEADS=hk,
            QG=qg,
            NUM_PARTS=parts,
            HEAD_SIZE=head_size,
            BLOCK_D=block_d,
        )
    torch.accelerator.synchronize()
    assert torch.equal(out[0], torch.ones_like(out[0]))
    assert torch.equal(out[-1], torch.full_like(out[-1], 3.0))
