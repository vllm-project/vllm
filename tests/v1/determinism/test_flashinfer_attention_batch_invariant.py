# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The FLASHINFER attention backend under `VLLM_BATCH_INVARIANT=1`: the
configurations it takes, and the wrapper calls the mode adds, against FlashInfer's
eager batch-invariant wrappers."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils.flashinfer import has_flashinfer_batch_invariant_attention

pytest.importorskip("flashinfer")

from vllm.v1.attention.backends.flashinfer import FlashInferBackend  # noqa: E402

DEVICE_TYPE = current_platform.device_type

requires_flashinfer_attention = pytest.mark.skipif(
    not has_flashinfer_batch_invariant_attention(),
    reason="needs FlashInfer's batch-invariant attention wrappers on SM100 / SM103 / "
    "SM107",
)

# (num_qo_heads, num_kv_heads, head_dim): Qwen3-8B, a Llama-3.2-1B-class
# model and a Gemma-3-class model
ATTENTION_SHAPES = [(32, 8, 128), (32, 8, 64), (8, 4, 256)]
PAGE_SIZE = 16


@pytest.mark.parametrize(
    ("overrides", "supported"),
    [
        ({}, True),
        ({"head_size": 64}, True),
        ({"head_size": 256, "kv_cache_dtype": "bfloat16"}, True),
        ({"head_size": 512}, False),
        ({"dtype": torch.float16}, False),
        ({"kv_cache_dtype": "fp8"}, False),
        ({"kv_cache_dtype": "nvfp4"}, False),
        ({"has_sink": True}, False),
        ({"use_mm_prefix": True}, False),
    ],
)
def test_batch_invariant_attention_class_limits(overrides, supported):
    """Outside FlashInfer's batch-invariant class the backend rejects the layer,
    so the selector falls back to FLASH_ATTN."""
    layer = dict(
        head_size=128,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        has_sink=False,
        use_mm_prefix=False,
    )
    layer.update(overrides)
    reason = FlashInferBackend.supports_combination(
        block_size=16,
        use_mla=False,
        use_sparse=False,
        device_capability=DeviceCapability(10, 3),
        **layer,
    )
    assert (reason is None) == supported, reason


def _paged_cache(num_pages, num_kv_heads, head_dim, seed=0):
    """A layer's KV cache as the backend hands it over: the K and V halves of an
    HND (num_pages, num_kv_heads, page_size, 2 * head_dim) block."""
    torch.manual_seed(seed)
    cache = torch.randn(
        (num_pages, num_kv_heads, PAGE_SIZE, 2 * head_dim),
        dtype=torch.bfloat16,
        device=DEVICE_TYPE,
    )
    return cache.split(head_dim, dim=-1)


def _page_table(kv_lens, first_pages):
    """CPU page-table offsets and last-page lengths, and device page indices."""
    num_pages = [(n + PAGE_SIZE - 1) // PAGE_SIZE for n in kv_lens]
    indptr = torch.tensor([0] + num_pages, dtype=torch.int32).cumsum(0).int()
    indices = torch.cat(
        [
            torch.arange(first, first + n, dtype=torch.int32)
            for first, n in zip(first_pages, num_pages)
        ]
    ).to(DEVICE_TYPE)
    last_page_len = torch.tensor(
        [(n - 1) % PAGE_SIZE + 1 for n in kv_lens], dtype=torch.int32
    )
    return indptr, indices, last_page_len


def _decode(wrapper, q, kv_cache, kv_lens, first_pages, heads):
    """BatchDecodeWithPagedKVCacheWrapper as FlashInferMetadataBuilder plans it
    and FlashInferImpl runs it under VLLM_BATCH_INVARIANT=1."""
    num_qo_heads, num_kv_heads, head_dim = heads
    indptr, indices, last_page_len = _page_table(kv_lens, first_pages)
    wrapper.plan(
        indptr=indptr,
        indices=indices,
        last_page_len=last_page_len,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=PAGE_SIZE,
        pos_encoding_mode="NONE",
        sm_scale=head_dim**-0.5,
        window_left=-1,
        logits_soft_cap=0.0,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        o_data_type=torch.bfloat16,
    )
    out = torch.empty_like(q)
    wrapper.run(q, kv_cache, out=out)
    return out


def _prefill(wrapper, q, kv_cache, q_lens, kv_lens, first_pages, heads):
    num_qo_heads, num_kv_heads, head_dim = heads
    indptr, indices, last_page_len = _page_table(kv_lens, first_pages)
    qo_indptr = torch.tensor([0] + q_lens, dtype=torch.int32).cumsum(0).int()
    wrapper.plan(
        qo_indptr=qo_indptr,
        paged_kv_indptr=indptr,
        paged_kv_indices=indices,
        paged_kv_last_page_len=last_page_len,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim_qk=head_dim,
        page_size=PAGE_SIZE,
        causal=True,
        sm_scale=head_dim**-0.5,
        window_left=-1,
        logits_soft_cap=0.0,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        o_data_type=torch.bfloat16,
    )
    assert wrapper._causal is True
    out = torch.empty_like(q)
    wrapper.run(q, kv_cache, out=out)
    return out


@requires_flashinfer_attention
@pytest.mark.parametrize("heads", ATTENTION_SHAPES)
def test_flashinfer_attention_graph_decode_matches_eager(heads):
    """A graph-mode decode wrapper, planned once and then replanned through
    fast_decode_plan as fast_plan_decode does, replays the eager wrapper's bits,
    with zero-length requests padding the batch."""
    from flashinfer import BatchDecodeWithPagedKVCacheWrapper
    from flashinfer.decode import fast_decode_plan

    num_qo_heads, num_kv_heads, head_dim = heads
    batch, padding, pages_per_req = 12, 4, 80
    kv_cache = _paged_cache(batch * pages_per_req, num_kv_heads, head_dim)
    first_pages = [i * pages_per_req for i in range(batch)]
    workspace = torch.zeros(256 << 20, dtype=torch.uint8, device=DEVICE_TYPE)
    eager = BatchDecodeWithPagedKVCacheWrapper(
        workspace, "HND", backend="auto", batch_invariant=True
    )
    slots = batch + padding
    indptr_buf = torch.zeros(slots + 1, dtype=torch.int32, device=DEVICE_TYPE)
    indices_buf = torch.zeros(
        batch * pages_per_req, dtype=torch.int32, device=DEVICE_TYPE
    )
    last_page_len_buf = torch.zeros(slots, dtype=torch.int32, device=DEVICE_TYPE)
    graph_wrapper = BatchDecodeWithPagedKVCacheWrapper(
        workspace,
        "HND",
        use_cuda_graph=True,
        paged_kv_indptr_buffer=indptr_buf,
        paged_kv_indices_buffer=indices_buf,
        paged_kv_last_page_len_buffer=last_page_len_buf,
        use_tensor_cores=True,
        backend="auto",
        batch_invariant=True,
    )
    q = torch.zeros(
        (slots, num_qo_heads, head_dim), dtype=torch.bfloat16, device=DEVICE_TYPE
    )
    out = torch.empty_like(q)
    plan_args = dict(
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=PAGE_SIZE,
        pos_encoding_mode="NONE",
        window_left=-1,
        logits_soft_cap=0.0,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        sm_scale=head_dim**-0.5,
        fixed_split_size=2048,
        disable_split_kv=True,
        q_len_per_req=1,
    )
    graph = None
    for step in range(3):
        torch.manual_seed(step)
        kv_lens = torch.randint(1, pages_per_req * PAGE_SIZE + 1, (batch,)).tolist()
        q[:batch] = torch.randn_like(q[:batch])
        indptr, indices, last_page_len = _page_table(kv_lens, first_pages)
        # The padded requests have no pages and no keys.
        indptr = torch.cat([indptr, indptr[-1:].expand(padding)])
        last_page_len = torch.cat(
            [last_page_len, torch.zeros(padding, dtype=torch.int32)]
        )
        if graph is None:
            graph_wrapper.plan(
                indptr=indptr,
                indices=indices,
                last_page_len=last_page_len,
                o_data_type=torch.bfloat16,
                **plan_args,
            )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_wrapper.run(q, kv_cache, out=out)
        else:
            fast_decode_plan(
                graph_wrapper,
                indptr=indptr,
                indices=indices,
                last_page_len=last_page_len,
                **plan_args,
            )
        graph.replay()
        expected = _decode(eager, q[:batch], kv_cache, kv_lens, first_pages, heads)
        assert torch.equal(out[:batch], expected), f"step {step}"


@requires_flashinfer_attention
@pytest.mark.parametrize("heads", ATTENTION_SHAPES)
def test_flashinfer_attention_fixed_slot_prefill_matches_eager(heads):
    """A fixed-slot prefill wrapper, replanned for batches of other sizes and
    padded with empty slots as the metadata builder does, computes the eager
    wrappers' bits, with the regular wrapper arguments vLLM passes. The first
    two requests are decodes of a mixed batch, planned as one-token prefills."""
    from flashinfer import (
        BatchDecodeWithPagedKVCacheWrapper,
        BatchPrefillWithPagedKVCacheWrapper,
    )

    num_qo_heads, num_kv_heads, head_dim = heads
    num_slots, max_rows, pages_per_req = 8, 512, 40
    kv_cache = _paged_cache(num_slots * pages_per_req, num_kv_heads, head_dim)
    workspace = torch.zeros(256 << 20, dtype=torch.uint8, device=DEVICE_TYPE)
    eager_decode = BatchDecodeWithPagedKVCacheWrapper(
        workspace, "HND", backend="auto", batch_invariant=True
    )
    eager_prefill = BatchPrefillWithPagedKVCacheWrapper(
        workspace, "HND", backend="auto", batch_invariant=True
    )
    indices_buf = torch.zeros(
        num_slots * pages_per_req, dtype=torch.int32, device=DEVICE_TYPE
    )

    def device_buffer(size):
        return torch.zeros(size, dtype=torch.int32, device=DEVICE_TYPE)

    fixed = BatchPrefillWithPagedKVCacheWrapper(
        workspace,
        "HND",
        use_cuda_graph=True,
        qo_indptr_buf=device_buffer(num_slots + 1),
        paged_kv_indptr_buf=device_buffer(num_slots + 1),
        paged_kv_indices_buf=indices_buf,
        paged_kv_last_page_len_buf=device_buffer(num_slots),
        backend="auto",
        max_total_num_rows=max_rows,
        batch_invariant=True,
    )
    num_decodes = 2
    for step, num_reqs in enumerate((5, 8, 3)):
        torch.manual_seed(step)
        kv_lens = torch.randint(1, pages_per_req * PAGE_SIZE + 1, (num_reqs,)).tolist()
        q_lens = [1] * num_decodes + [
            min(n, 1 + (7 * i + step) % 60) for i, n in enumerate(kv_lens[num_decodes:])
        ]
        first_pages = [i * pages_per_req for i in range(num_reqs)]
        indptr, indices, last_page_len = _page_table(kv_lens, first_pages)
        indices_buf[: indptr[-1]] = indices
        q = torch.randn(
            (sum(q_lens), num_qo_heads, head_dim),
            dtype=torch.bfloat16,
            device=DEVICE_TYPE,
        )
        expected = torch.cat(
            [
                _decode(
                    eager_decode,
                    q[:num_decodes],
                    kv_cache,
                    kv_lens[:num_decodes],
                    first_pages,
                    heads,
                ),
                _prefill(
                    eager_prefill,
                    q[num_decodes:],
                    kv_cache,
                    q_lens[num_decodes:],
                    kv_lens[num_decodes:],
                    first_pages[num_decodes:],
                    heads,
                ),
            ]
        )

        padding = num_slots - num_reqs
        qo_indptr = torch.tensor([0] + q_lens, dtype=torch.int32).cumsum(0).int()
        fixed.plan(
            qo_indptr=torch.cat([qo_indptr, qo_indptr[-1:].expand(padding)]),
            paged_kv_indptr=torch.cat([indptr, indptr[-1:].expand(padding)]),
            paged_kv_indices=indices_buf[: indptr[-1]],
            paged_kv_last_page_len=torch.cat(
                [last_page_len, torch.zeros(padding, dtype=torch.int32)]
            ),
            seq_lens=torch.tensor(kv_lens + [0] * padding, dtype=torch.int32),
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim_qk=head_dim,
            page_size=PAGE_SIZE,
            causal=True,
            sm_scale=head_dim**-0.5,
            window_left=-1,
            logits_soft_cap=None,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
            o_data_type=torch.bfloat16,
            fixed_split_size=4096,
            disable_split_kv=True,
        )
        assert fixed._logits_soft_cap == 0.0
        assert fixed._causal is True
        out = torch.empty_like(q)
        fixed.run(
            q,
            kv_cache,
            q_scale=1.0,
            k_scale=1.0,
            v_scale=1.0,
            out=out,
            kv_cache_sf=None,
        )
        assert torch.equal(out, expected), f"step {step}"
