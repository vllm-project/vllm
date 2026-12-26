# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FA4's dense JIT warmup on SM90 at head size 512 compiles the SplitKV combine
kernel that a split-key call of the layer then runs."""

import json
import time
from itertools import accumulate
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch

from vllm.platforms import current_platform

requires_sm90 = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(90),
    reason="FA4's SplitKV warmup covers head size 512 on SM90",
)


def _config(is_diffusion=None, max_model_len=8192):
    """The parts of a VllmConfig the dense FA4 warmup reads."""
    model_attrs = {} if is_diffusion is None else {"is_diffusion": is_diffusion}
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=32),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            max_model_len=max_model_len,
            rswa_window=None,
            **model_attrs,
            hf_text_config=SimpleNamespace(attn_logit_softcapping=None),
        ),
    )


@requires_sm90
@pytest.mark.parametrize("num_heads,num_kv_heads", [(8, 1), (16, 2)])
def test_warmup_compiles_the_combine_of_split_calls(num_heads, num_kv_heads):
    """From an empty combine cache, the warmup's compiles cover the combine of
    a split-key decode over a long context, which keys on the query heads, and
    every width the combine picks from the split and row counts."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from vllm.utils.math_utils import cdiv
    from vllm.v1.attention.backends.fa_utils import is_fa_version_supported
    from vllm.v1.attention.backends.flash_attn import _FA4_DENSE_ATTENTION_KERNEL
    from vllm.v1.kv_cache_interface import AttentionSpec
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    if not is_fa_version_supported(4):
        pytest.skip("FA4 is not available")
    from vllm.vllm_flash_attn.cute import interface
    from vllm.vllm_flash_attn.cute.cute_dsl_utils import get_num_sms_for_selection
    from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd_combine

    head_size, page_size, num_keys = 512, 64, 8192
    spec = AttentionSpec(
        block_size=page_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=torch.bfloat16,
    )
    cache = cast(Any, _flash_attn_fwd_combine).compile_cache
    saved = dict(cache.cache)
    try:
        cache.cache.clear()
        _FA4_DENSE_ATTENTION_KERNEL.warmup(
            vllm_config=_config(),
            kv_cache_spec=spec,
            num_qo_heads=num_heads,
            window_size=(-1, -1),
        )
        compiled = set(cache.cache)
        assert compiled

        torch.manual_seed(0)
        num_blocks = num_keys // page_size
        k = torch.randn(
            num_blocks, page_size, num_kv_heads, head_size, dtype=torch.bfloat16
        ).cuda()
        v = torch.randn_like(k)
        q = torch.randn(1, num_heads, head_size, dtype=torch.bfloat16).cuda()
        args = dict(
            q=q,
            k=k,
            v=v,
            max_seqlen_q=1,
            cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32).cuda(),
            max_seqlen_k=num_keys,
            seqused_k=torch.tensor([num_keys], dtype=torch.int32).cuda(),
            block_table=torch.arange(num_blocks, dtype=torch.int32).cuda()[None],
            softmax_scale=head_size**-0.5,
            causal=True,
            fa_version=4,
        )
        # A decode over 8K keys splits the keys (the kernel's own count), so it
        # runs the combine, which reads its cache through the module's name.
        combines: list[int] = []

        def counted(*a, **kw):
            combines.append(1)
            return _flash_attn_fwd_combine(*a, **kw)

        counted.compile_cache = cache  # type: ignore[attr-defined]
        with patch.object(interface, "_flash_attn_fwd_combine", counted):
            split = flash_attn_varlen_func(**args, num_splits=0)

        # The combine calls of split calls with more rows, at split counts on
        # each edge of the standard, one-wave and two-wave combines, up to past
        # the most rows two waves take.
        capability = current_platform.get_device_capability()
        assert capability is not None
        num_sms = get_num_sms_for_selection(
            torch.accelerator.current_device_index(), capability.to_int()
        )
        with FakeTensorMode():
            for num_splits in (2, 8, 9, 32, 33, 64, 65, 99, 100, 128, 129, 256):
                for rows in range(1, cdiv((num_sms // 4 + 2) * 8, num_heads)):
                    _flash_attn_fwd_combine(
                        torch.empty(
                            (num_splits, rows, num_heads, head_size),
                            dtype=torch.float32,
                            device="cuda",
                        ),
                        torch.empty(
                            (num_splits, rows, num_heads),
                            dtype=torch.float32,
                            device="cuda",
                        ),
                        torch.empty(
                            (rows, num_heads, head_size),
                            dtype=torch.bfloat16,
                            device="cuda",
                        ),
                        cu_seqlens=torch.empty((2,), dtype=torch.int32, device="cuda"),
                        hd512_combine=True,
                    )
        new = set(cache.cache) - compiled
    finally:
        cache.cache.clear()
        cache.cache.update(saved)
    assert combines == [1]
    assert new == set()
    unsplit = flash_attn_varlen_func(**args, num_splits=1)
    torch.testing.assert_close(split, unsplit, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("major", [9, 10, 11])
@pytest.mark.parametrize(
    "head_dim,window", [(128, (-1, -1)), (256, (1023, 0)), (512, (-1, -1))]
)
def test_diffusion_warmup_keys(monkeypatch, major, head_dim, window):
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.backends.flash_attn import _FA4_DENSE_ATTENTION_KERNEL
    from vllm.v1.kv_cache_interface import AttentionSpec

    monkeypatch.setattr(
        current_platform, "get_device_capability", lambda: DeviceCapability(major, 0)
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    spec = AttentionSpec(
        block_size=64, num_kv_heads=2, head_size=head_dim, dtype=torch.bfloat16
    )
    args = dict(kv_cache_spec=spec, num_qo_heads=16, window_size=window)
    get_keys = _FA4_DENSE_ATTENTION_KERNEL.get_warmup_keys
    assert get_keys(vllm_config=_config(False), **args) == get_keys(
        vllm_config=_config(), **args
    )
    keys = get_keys(vllm_config=_config(True), **args)
    if major == 9:
        assert {key.mask for key in keys} == {"dynamic"}
        assert {key.num_splits for key in keys} == {1, 32, 64, 128, 256}
        assert {key.has_window_right for key in keys} == {window[0] >= 0}
        if head_dim == 512:
            from vllm.vllm_flash_attn.cute import cute_dsl_utils

            monkeypatch.setattr(
                cute_dsl_utils, "get_l2_cache_bytes", lambda *_: 50 * 1024 * 1024
            )
            short_keys = get_keys(vllm_config=_config(True, max_model_len=8192), **args)
            long_keys = get_keys(vllm_config=_config(True, max_model_len=32768), **args)
            low_gqa_keys = get_keys(
                vllm_config=_config(True, max_model_len=8192),
                kv_cache_spec=spec,
                num_qo_heads=4,
                window_size=window,
            )
            assert {key.variant for key in short_keys} == {""}
            assert [
                key.num_splits for key in long_keys if key.variant == "kv_cluster"
            ] == [1]
            assert [
                key.num_splits for key in low_gqa_keys if key.variant == "kv_cluster"
            ] == [1]
    else:
        assert keys == []  # CuTeDSL accepts per-sequence causal masks on SM90.


def _serving_cases():
    for batch in (1, 2, 4):
        for length in (512, 2048):
            yield [(length, length, 1)] * batch
        for length in (512, 2048, 8192, 16384):
            yield [(256, length, 0)] * batch
        if batch > 1:
            yield [(512, 512, 1), (256, 16384, 0)] * (batch // 2)


def _reference_chunks(q, kv_cache, table, lengths, window, scale):
    # Chunk the query dimension to bound the FP32 score matrix for long KV.
    offset = 0
    for batch_id, (qlen, klen, causal) in enumerate(lengths):
        pages = kv_cache[table[batch_id]].transpose(1, 2).flatten(0, 1)[:klen]
        k, v = pages.float().chunk(2, dim=-1)
        columns = torch.arange(klen, device=q.device)
        for start in range(0, qlen, 64):
            end = min(start + 64, qlen)
            rows = torch.arange(start, end, device=q.device)
            chunk = slice(offset + start, offset + end)
            q_rows = q[chunk].float().unflatten(1, (k.shape[1], -1))
            logits = torch.einsum("qhrd,khd->hrqk", q_rows, k) * scale
            distance = rows[:, None] + klen - qlen - columns
            valid = (
                distance >= 0 if causal else torch.ones_like(distance, dtype=torch.bool)
            )
            if window is not None:
                valid &= distance.abs() < window
            probabilities = logits.masked_fill(~valid, -torch.inf).softmax(dim=-1)
            ref = torch.einsum("hrqk,khd->qhrd", probabilities, v).flatten(1, 2)
            yield chunk, ref, causal
        offset += qlen


@requires_sm90
@pytest.mark.parametrize(
    "head_dim,num_heads,num_kv_heads,window",
    [
        (512, 16, 2, None),
        (512, 8, 1, None),
        (256, 16, 8, 1024),
        (256, 8, 4, 1024),
    ],
)
def test_diffusion_warmup_covers_serving(
    monkeypatch,
    record_property,
    head_dim,
    num_heads,
    num_kv_heads,
    window,
):
    from vllm.v1.attention.backends import flash_attn
    from vllm.v1.attention.backends.fa_utils import is_fa_version_supported
    from vllm.v1.kv_cache_interface import AttentionSpec

    if not is_fa_version_supported(4):
        pytest.skip("FA4 is not available")
    from vllm.vllm_flash_attn.cute.interface import (
        _flash_attn_fwd,
        _flash_attn_fwd_combine,
    )

    monkeypatch.setattr(flash_attn, "get_flash_attn_version", lambda **kwargs: 4)
    scale = head_dim**-0.5
    impl = flash_attn.FlashAttentionImpl(
        num_heads, head_dim, scale, num_kv_heads, None, window, "auto"
    )
    unit_scale = torch.ones((), device="cuda")
    layer = SimpleNamespace(
        _q_scale=unit_scale,
        _k_scale=unit_scale,
        _v_scale=unit_scale,
        _q_scale_float=1.0,
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )
    page_size = 64
    spec = AttentionSpec(
        block_size=page_size,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        dtype=torch.bfloat16,
    )
    args = dict(
        vllm_config=_config(True, max_model_len=32768),
        kv_cache_spec=spec,
        num_qo_heads=num_heads,
        window_size=impl.sliding_window,
    )
    kernel = flash_attn._FA4_DENSE_ATTENTION_KERNEL
    caches = [
        _flash_attn_fwd.compile_cache.cache,
        _flash_attn_fwd_combine.compile_cache.cache,
    ]
    saved = [dict(cache) for cache in caches]
    measurements = []
    cold_caches = [{}, {}]
    allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        for cache in caches:
            cache.clear()
        t = time.perf_counter()
        kernel.warmup(**args)
        record_property("warmup_seconds", time.perf_counter() - t)
        record_property("warmup_keys", len(kernel.get_warmup_keys(**args)))
        record_property(
            "warmup_cache_entries", json.dumps([len(cache) for cache in caches])
        )

        torch.manual_seed(0)
        for lengths in _serving_cases():
            qlens, klens, causal = map(list, zip(*lengths))
            batch, max_k = len(klens), max(klens)
            pages_per_seq = max_k // page_size
            n_pages = batch * pages_per_seq
            q = torch.randn(
                sum(qlens), num_heads, head_dim, device="cuda", dtype=torch.bfloat16
            )
            kv = torch.randn(
                n_pages,
                num_kv_heads,
                page_size,
                2 * head_dim,
                device="cuda",
                dtype=q.dtype,
            )
            table = torch.randperm(n_pages, device="cuda", dtype=torch.int32).view(
                batch, -1
            )
            out = torch.empty_like(q)
            metadata = flash_attn.FlashAttentionMetadata(
                num_actual_tokens=q.shape[0],
                max_query_len=max(qlens),
                query_start_loc=torch.tensor(
                    [0, *accumulate(qlens)], device="cuda", dtype=torch.int32
                ),
                max_seq_len=max_k,
                seq_lens=torch.tensor(klens, device="cuda", dtype=torch.int32),
                block_table=table,
                slot_mapping=torch.empty(0, device="cuda", dtype=torch.int64),
                causal=torch.tensor(causal, device="cuda", dtype=torch.int32),
            )
            before = [set(cache) for cache in caches]
            torch.accelerator.synchronize()
            t = time.perf_counter()
            impl.forward(layer, q, q, q, kv, metadata, out)
            torch.accelerator.synchronize()
            wall_ms = (time.perf_counter() - t) * 1000
            added = [list(set(cache) - old) for cache, old in zip(caches, before)]
            row = dict(
                lengths=lengths, wall_ms=wall_ms, misses=[len(keys) for keys in added]
            )
            if any(added):
                row["miss_keys"] = [sorted(map(repr, keys)) for keys in added]
            measurements.append(row)

            # Keep cold and unsplit calls out of the warmed cache state.
            runtime = [dict(cache) for cache in caches]
            for cache, values in zip(caches, cold_caches):
                cache.clear()
                cache.update(values)

            cold = torch.empty_like(q)
            torch.accelerator.synchronize()
            start = time.perf_counter()
            impl.forward(layer, q, q, q, kv, metadata, cold)
            torch.accelerator.synchronize()
            row["cold_wall_ms"] = (time.perf_counter() - start) * 1000
            row["cold_misses"] = [
                len(set(cache) - set(values))
                for cache, values in zip(caches, cold_caches)
            ]
            cold_caches = [dict(cache) for cache in caches]
            row["cold_bitwise"] = torch.equal(
                out.view(torch.int16), cold.view(torch.int16)
            )
            metadata.max_num_splits = 1
            unsplit = torch.empty_like(q)
            impl.forward(layer, q, q, q, kv, metadata, unsplit)
            for cache, values in zip(caches, runtime):
                cache.clear()
                cache.update(values)

            row["unsplit_parity"] = (
                torch.isclose(out, unsplit, atol=1e-2, rtol=1e-2).all().item()
            )
            row["fp32_parity"] = True
            row["unsplit_fp32_parity"] = True
            row["bidirectional_fp32_parity"] = True
            row["fp32_max_abs"] = 0.0
            for chunk, ref, is_causal in _reference_chunks(
                q, kv, table, lengths, window, scale
            ):
                got = out[chunk].float()
                row["fp32_max_abs"] = max(
                    row["fp32_max_abs"], (got - ref).abs().max().item()
                )
                parity = torch.isclose(got, ref, atol=1e-2, rtol=1e-2).all().item()
                row["fp32_parity"] &= parity
                row["unsplit_fp32_parity"] &= (
                    torch.isclose(unsplit[chunk].float(), ref, atol=1e-2, rtol=1e-2)
                    .all()
                    .item()
                )
                if not is_causal:
                    row["bidirectional_fp32_parity"] &= parity
    finally:
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        record_property("serving_measurements", json.dumps(measurements))
        for cache, values in zip(caches, saved):
            cache.clear()
            cache.update(values)

    assert len(measurements) == 20
    assert all(row["misses"] == [0, 0] for row in measurements)
    assert all(row["cold_bitwise"] for row in measurements)
    assert all(
        row["unsplit_parity"] and row["fp32_parity"] and row["unsplit_fp32_parity"]
        for row in measurements
    )
