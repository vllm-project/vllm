# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer DCP prefill with an NVFP4 KV cache."""

from types import SimpleNamespace

import pytest

from vllm.platforms import current_platform

if not current_platform.is_cuda() or not current_platform.is_device_capability_family(
    100
):
    pytest.skip(
        "The NVFP4 trtllm-gen path requires SM10x.", allow_module_level=True
    )

import torch
import torch.nn.functional as F

from vllm import _custom_ops  # noqa: F401
from vllm.utils.flashinfer import supports_trtllm_attention
from vllm.v1.attention.backends import flashinfer as fi

if not supports_trtllm_attention(is_prefill=True):
    pytest.skip("trtllm-gen attention is unavailable.", allow_module_level=True)


class _OneRankGroup:
    world_size = 1
    rank_in_group = 0
    rank = 0

    def all_gather(self, x, dim=-1):
        return x


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("context_lens", [(96, 0, 37), (0, 0, 0)])
def test_dcp_prefill_reads_nvfp4_kv_cache(monkeypatch, head_dim, context_lens):
    torch.manual_seed(0)
    monkeypatch.setattr(fi, "get_dcp_group", lambda: _OneRankGroup())

    device = torch.device("cuda")
    num_qo_heads, num_kv_heads, page_size = 8, 2, 16
    batch, new_len, pages = len(context_lens), 24, 8
    sm_scale = head_dim**-0.5

    # Context K/V, written to the paged NVFP4 cache as the engine does.
    full_dim = fi.nvfp4_kv_cache_full_dim(head_dim)
    kv_cache = torch.zeros(
        (batch * pages, 2 * num_kv_heads, page_size, full_dim),
        dtype=torch.uint8,
        device=device,
    )
    keys = [
        torch.randn(n, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16)
        for n in context_lens
    ]
    values = [torch.randn_like(k) + 1.0 for k in keys]
    if sum(context_lens):
        slots = torch.cat(
            [
                torch.arange(n, device=device) + i * pages * page_size
                for i, n in enumerate(context_lens)
            ]
        )
        k_cache, v_cache = kv_cache.transpose(1, 2).split(num_kv_heads, dim=-2)
        one = torch.ones((), device=device)
        torch.ops._C_cache_ops.reshape_and_cache_flash(
            torch.cat(keys),
            torch.cat(values),
            k_cache,
            v_cache,
            slots,
            "nvfp4",
            one,
            one,
        )
    data, scales, _ = fi._nvfp4_kv_views(kv_cache, num_kv_heads, head_dim)

    num_new = batch * new_len
    query = torch.randn(
        num_new, num_qo_heads, head_dim, device=device, dtype=torch.bfloat16
    )
    new_key = torch.randn(
        num_new, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16
    )
    new_value = torch.randn_like(new_key) + 1.0

    qo_indptr = torch.arange(0, num_new + 1, new_len, dtype=torch.int32)
    block_tables = torch.arange(
        batch * pages, dtype=torch.int32, device=device
    ).view(batch, pages)
    used_pages = [-(-n // page_size) for n in context_lens]
    kv_indptr = torch.tensor(
        [sum(used_pages[:i]) for i in range(batch + 1)], dtype=torch.int32
    )
    page_indices = torch.cat(
        [block_tables[i, :n] for i, n in enumerate(used_pages)]
    )
    last_page_len = torch.tensor(
        [(n - 1) % page_size + 1 if n else 0 for n in context_lens],
        dtype=torch.int32,
    )

    wrapper = fi.BatchDCPPrefillWrapper(
        kv_layout="HND",
        workspace_buffer=torch.empty(
            512 * 1024 * 1024, dtype=torch.uint8, device=device
        ),
        is_kvcache_nvfp4=True,
    )
    wrapper.plan(
        qo_indptr_cpu=qo_indptr,
        paged_kv_indptr_cpu=kv_indptr,
        paged_kv_indices=page_indices,
        paged_kv_last_page_len_cpu=last_page_len,
        kv_lens_cpu=torch.tensor(context_lens, dtype=torch.int32),
        page_size=page_size,
        num_qo_heads=num_qo_heads,
        dcp_world_size=1,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        sm_scale=sm_scale,
        window_left=-1,
        logits_soft_cap=None,
        q_data_type=torch.float8_e4m3fn,
        model_dtype=torch.bfloat16,
        kv_cache_dtype="nvfp4",
        prefill_fixed_split_size=-1,
        disable_split_kv=False,
        block_tables=block_tables,
    )
    # One rank has nothing to combine; the helper returns no LSE in that case.
    wrapper._dcp_combine = lambda out, lse, group, return_lse: (out, lse)
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
    out = torch.empty_like(query)
    wrapper.run(
        layer,
        query.to(torch.float8_e4m3fn),
        query,
        1.0,
        data,
        new_key,
        new_value,
        out=out,
        kv_cache_sf=scales,
    )

    for i, n in enumerate(context_lens):
        rows = slice(i * new_len, (i + 1) * new_len)
        k = torch.cat([keys[i], new_key[rows]]).transpose(0, 1).float()
        v = torch.cat([values[i], new_value[rows]]).transpose(0, 1).float()
        group = num_qo_heads // num_kv_heads
        mask = torch.ones(new_len, n + new_len, dtype=torch.bool, device=device)
        mask[:, n:] = mask[:, n:].tril()
        expected = F.scaled_dot_product_attention(
            query[rows].transpose(0, 1).float(),
            k.repeat_interleave(group, dim=0),
            v.repeat_interleave(group, dim=0),
            attn_mask=mask,
        ).transpose(0, 1)
        similarity = F.cosine_similarity(out[rows].float(), expected, dim=-1)
        assert similarity.mean() > 0.95, (i, n, similarity.mean())
