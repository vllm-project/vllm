# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Inkling2's dedicated BF16 ShortConv ring pool."""

import contextlib
import json
import os
import tempfile
from typing import Any

import pytest
import torch
from torch import nn

from vllm.config import (
    CacheConfig,
    CompilationConfig,
    ModelConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.config.speculative import SpeculativeConfig
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.models.inkling.nvidia.ops.sconv import (
    sconv_commit_tail,
    sconv_dedicated_metadata,
)
from vllm.models.inkling.nvidia.sconv_swa_attn import (
    InklingConvModelState,
    InklingConvState,
)
from vllm.models.inkling2.nvidia.ops.sconv import short_conv
from vllm.platforms import current_platform
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.worker.utils import clear_layer_kv_caches


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("stream_offset,stream_width", [(0, 128), (256, 288)])
def test_dedicated_sconv_ring_pool_full_chunked_decode_parity(
    stream_offset: int, stream_width: int
) -> None:
    """Full prefill, chunked prefill, and token-by-token decode must match
    bit-for-bit on the dedicated [max_reqs + 1, H, W, D_raw] BF16 ring pool."""
    device = torch.device("cuda")
    torch.manual_seed(42)

    num_heads = 8
    d_raw = 832
    ring_n = 4
    dim = num_heads * stream_width
    max_reqs = 8

    # Two requests of lengths that exercise ring wrap-around & odd chunk boundaries.
    lens = [19, 13]
    total_tokens = sum(lens)
    x_full = torch.randn(total_tokens, dim, dtype=torch.bfloat16, device=device)
    w = torch.randn(dim, ring_n, dtype=torch.bfloat16, device=device) * 0.25

    def _run_step(
        x_step: torch.Tensor,
        positions: torch.Tensor,
        qsl: torch.Tensor,
        idx_map: torch.Tensor,
        cache: torch.Tensor,
        inline_write: bool,
        pad_to: int = 0,
    ) -> torch.Tensor:
        num_reqs = int(idx_map.numel())
        num_actual = int(x_step.shape[0])
        num_padded = max(num_actual, pad_to)
        max_reqs_bound = min(max(num_padded, num_reqs, 1), max_reqs)
        if num_padded > num_actual:
            x_in = torch.zeros(
                num_padded, dim, dtype=torch.bfloat16, device=device
            )
            x_in[:num_actual] = x_step
            pos_in = torch.zeros(num_padded, dtype=torch.int64, device=device)
            pos_in[:num_actual] = positions
        else:
            x_in = x_step
            pos_in = positions

        bt = torch.zeros((max_reqs_bound, 1), dtype=torch.int32, device=device)
        qsl_out = torch.zeros(max_reqs_bound + 1, dtype=torch.int32, device=device)
        sm = torch.full((num_padded,), -1, dtype=torch.int64, device=device)
        si = torch.zeros(num_padded, dtype=torch.int32, device=device)
        qs = torch.zeros(num_padded, dtype=torch.int32, device=device)

        sconv_dedicated_metadata(
            qsl,
            idx_map,
            pos_in,
            bt.view(-1),
            sm,
            si,
            qs,
            num_reqs,
            num_actual,
            num_padded,
            block_size=ring_n,
            inline_write=inline_write,
            qsl_out=None if inline_write else qsl_out,
            num_reqs_padded=max_reqs_bound,
        )
        out = short_conv(
            x_in,
            w,
            cache,
            pos_in,
            bt,
            si,
            sm,
            qs,
            stream_offset,
            stream_width,
        )
        if not inline_write:
            sconv_commit_tail(
                x_in,
                pos_in,
                qsl_out,
                bt,
                cache,
                max_reqs_bound,
                stream_offset,
                stream_width,
            )
        return out[:num_actual]

    # 1. Full prefill in one shot
    cache_full = torch.zeros(
        (max_reqs + 1, num_heads, ring_n, d_raw),
        dtype=torch.bfloat16,
        device=device,
    )
    qsl_full = torch.tensor(
        [0, lens[0], total_tokens], dtype=torch.int32, device=device
    )
    idx_full = torch.tensor([2, 5], dtype=torch.int32, device=device)
    pos_full = torch.cat(
        [torch.arange(l, dtype=torch.int64, device=device) for l in lens]
    )
    out_full = _run_step(
        x_full, pos_full, qsl_full, idx_full, cache_full, inline_write=False
    )

    # 2. Chunked prefill (mixed chunk sizes: 5, 2, 1, 7, rest) + CUDA graph padding
    cache_chunk = torch.zeros_like(cache_full)
    req_slices = [x_full[: lens[0]], x_full[lens[0] :]]
    req_pos = [0, 0]
    chunk_outs: list[list[torch.Tensor]] = [[], []]
    for step_chunks in [(5, 3), (2, 4), (1, 1), (7, 5), (4, 0)]:
        xs, poss, qsls, idxs, active_r = [], [], [0], [], []
        for r_i, c_len in enumerate(step_chunks):
            if c_len <= 0 or req_pos[r_i] >= lens[r_i]:
                continue
            p0 = req_pos[r_i]
            p1 = min(p0 + c_len, lens[r_i])
            xs.append(req_slices[r_i][p0:p1])
            poss.append(torch.arange(p0, p1, dtype=torch.int64, device=device))
            qsls.append(qsls[-1] + (p1 - p0))
            idxs.append(int(idx_full[r_i]))
            active_r.append((r_i, p1 - p0))
            req_pos[r_i] = p1
        if not xs:
            continue
        max_q = max(n for _, n in active_r)
        out_c = _run_step(
            torch.cat(xs, dim=0),
            torch.cat(poss, dim=0),
            torch.tensor(qsls, dtype=torch.int32, device=device),
            torch.tensor(idxs, dtype=torch.int32, device=device),
            cache_chunk,
            inline_write=(max_q == 1),
            pad_to=qsls[-1] + 4,
        )
        off = 0
        for r_i, n in active_r:
            chunk_outs[r_i].append(out_c[off : off + n])
            off += n
    out_chunk = torch.cat([torch.cat(c, dim=0) for c in chunk_outs], dim=0)

    # 3. Token-by-token pure decode (exercises IS_UNIFORM_DECODE=True fast path)
    cache_dec = torch.zeros_like(cache_full)
    dec_outs: list[list[torch.Tensor]] = [[], []]
    for t in range(max(lens)):
        xs, poss, idxs, active_r = [], [], [], []
        for r_i in range(2):
            if t < lens[r_i]:
                xs.append(req_slices[r_i][t : t + 1])
                poss.append(torch.tensor([t], dtype=torch.int64, device=device))
                idxs.append(int(idx_full[r_i]))
                active_r.append(r_i)
        qsl_d = torch.arange(len(active_r) + 1, dtype=torch.int32, device=device)
        out_d = _run_step(
            torch.cat(xs, dim=0),
            torch.cat(poss, dim=0),
            qsl_d,
            torch.tensor(idxs, dtype=torch.int32, device=device),
            cache_dec,
            inline_write=True,
            pad_to=len(active_r) + 2,
        )
        for j, r_i in enumerate(active_r):
            dec_outs[r_i].append(out_d[j : j + 1])
    out_dec = torch.cat([torch.cat(d, dim=0) for d in dec_outs], dim=0)

    assert torch.equal(out_full, out_chunk)
    assert torch.equal(out_full, out_dec)
    # Final active ring slots (for the last W-1=3 positions) must also match.
    for r_i, l in enumerate(lens):
        slot = int(idx_full[r_i]) + 1
        for p in range(max(0, l - 3), l):
            ring = p & (ring_n - 1)
            sl = slice(stream_offset, stream_offset + stream_width)
            assert torch.equal(
                cache_full[slot, :, ring, sl], cache_chunk[slot, :, ring, sl]
            )
            assert torch.equal(
                cache_full[slot, :, ring, sl], cache_dec[slot, :, ring, sl]
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "max_reqs,graph_tokens",
    [
        # capture_tokens <= max_reqs: dummy batch has 1 token/req at capture,
        # replayed on fewer requests with max_query_len > 1 + token padding.
        (8, 8),
        # capture_tokens > max_reqs: dummy batch has >1 token/req at capture,
        # temporary idx_mapping poisoned after capture, replayed on varied splits.
        (4, 16),
    ],
)
def test_dedicated_sconv_piecewise_cudagraph_replay_parity(
    max_reqs: int, graph_tokens: int
) -> None:
    """Captured PIECEWISE-style CUDA graphs must neither skip tail commits when
    captured at 1 token/req nor retain a dangling pointer to temporary
    `idx_mapping` tensors."""
    device = torch.device("cuda")
    torch.manual_seed(123)

    num_heads = 8
    d_raw = 832
    ring_n = 4
    stream_offset, stream_width = 256, 288
    dim = num_heads * stream_width
    max_reqs_bound = min(graph_tokens, max_reqs)

    w = torch.randn(dim, ring_n, dtype=torch.bfloat16, device=device) * 0.25
    cache_graph = torch.zeros(
        (max_reqs + 1, num_heads, ring_n, d_raw), dtype=torch.bfloat16, device=device
    )

    # Persistent fixed-address buffers (mirroring InklingConvModelState).
    x_buf = torch.zeros(graph_tokens, dim, dtype=torch.bfloat16, device=device)
    pos_buf = torch.zeros(graph_tokens, dtype=torch.int64, device=device)
    out_buf = torch.zeros(graph_tokens, dim, dtype=torch.bfloat16, device=device)
    bt_buf = torch.zeros((max_reqs_bound, 1), dtype=torch.int32, device=device)
    qsl_buf = torch.zeros(max_reqs_bound + 1, dtype=torch.int32, device=device)
    sm_buf = torch.full((graph_tokens,), -1, dtype=torch.int64, device=device)
    si_buf = torch.zeros(graph_tokens, dtype=torch.int32, device=device)
    qs_buf = torch.zeros(graph_tokens, dtype=torch.int32, device=device)

    # Build capture metadata from a temporary dummy batch, just like
    # prepare_inputs_to_capture -> InputBatch.make_dummy.
    dummy_reqs = min(graph_tokens, max_reqs)
    base_q = graph_tokens // dummy_reqs
    extra_q = graph_tokens % dummy_reqs
    dummy_lens = [
        base_q + (1 if i >= dummy_reqs - extra_q else 0) for i in range(dummy_reqs)
    ]
    dummy_qsl = torch.tensor(
        [0, *torch.tensor(dummy_lens).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    temp_dummy_idx = torch.arange(dummy_reqs, dtype=torch.int64, device=device)

    sconv_dedicated_metadata(
        dummy_qsl,
        temp_dummy_idx,
        pos_buf,
        bt_buf.view(-1),
        sm_buf,
        si_buf,
        qs_buf,
        dummy_reqs,
        graph_tokens,
        graph_tokens,
        block_size=ring_n,
        inline_write=False,
        qsl_out=qsl_buf,
        num_reqs_padded=max_reqs_bound,
    )

    def _in_graph_body() -> None:
        short_conv(
            x_buf,
            w,
            cache_graph,
            pos_buf,
            bt_buf,
            si_buf,
            sm_buf,
            qs_buf,
            stream_offset,
            stream_width,
            out=out_buf,
        )
        sconv_commit_tail(
            x_buf,
            pos_buf,
            qsl_buf,
            bt_buf,
            cache_graph,
            max_reqs_bound,
            stream_offset,
            stream_width,
        )

    # Warmup + capture CUDA graph.
    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        _in_graph_body()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=s):
            _in_graph_body()
    torch.cuda.current_stream(device).wait_stream(s)

    # Poison the temporary dummy idx_mapping storage to catch any dangling pointer,
    # and clear dummy writes from cache_graph (mirroring capture_inner_cudagraphs).
    temp_dummy_idx.fill_(0x3FFFFFFF)
    del temp_dummy_idx
    cache_graph.zero_()

    # Replay two chunked steps for 2 requests with token padding (< graph_tokens).
    lens = [8, 5]
    x_reqs = [
        torch.randn(l, dim, dtype=torch.bfloat16, device=device) for l in lens
    ]
    req_slots = [1, max_reqs - 1]
    c0_first, c1_first = min(5, lens[0]), min(2, lens[1])
    step_splits = [
        (c0_first, c1_first),
        (lens[0] - c0_first, lens[1] - c1_first),
    ]

    cursors = [0, 0]
    replay_outs: list[list[torch.Tensor]] = [[], []]
    # Pre-populate padded tail of sm_buf with non--1 values to verify padded
    # rows [num_actual : graph_tokens] are properly reset to -1 before replay.
    sm_buf.fill_(2)

    for c0, c1 in step_splits:
        xs, poss, qsls, idxs, counts = [], [], [0], [], []
        for r_i, clen in enumerate((c0, c1)):
            if clen <= 0:
                continue
            p0, p1 = cursors[r_i], cursors[r_i] + clen
            xs.append(x_reqs[r_i][p0:p1])
            poss.append(torch.arange(p0, p1, dtype=torch.int64, device=device))
            qsls.append(qsls[-1] + clen)
            idxs.append(req_slots[r_i])
            counts.append((r_i, clen))
            cursors[r_i] = p1
        num_actual = qsls[-1]
        assert num_actual < graph_tokens, "must exercise padded rows"
        x_buf.zero_()
        x_buf[:num_actual] = torch.cat(xs, dim=0)
        # Put garbage in padded x rows to ensure padded rows never corrupt state.
        x_buf[num_actual:] = 100.0
        pos_buf.zero_()
        pos_buf[:num_actual] = torch.cat(poss, dim=0)

        step_idx_temp = torch.tensor(idxs, dtype=torch.int64, device=device)
        sconv_dedicated_metadata(
            torch.tensor(qsls, dtype=torch.int32, device=device),
            step_idx_temp,
            pos_buf,
            bt_buf.view(-1),
            sm_buf,
            si_buf,
            qs_buf,
            len(idxs),
            num_actual,
            graph_tokens,
            block_size=ring_n,
            inline_write=False,
            qsl_out=qsl_buf,
            num_reqs_padded=max_reqs_bound,
        )
        step_idx_temp.fill_(0x3FFFFFFF)
        del step_idx_temp

        graph.replay()

        off = 0
        for r_i, clen in counts:
            replay_outs[r_i].append(out_buf[off : off + clen].clone())
            off += clen

    # Reference eager single-shot prefill.
    cache_ref = torch.zeros_like(cache_graph)
    x_all = torch.cat(x_reqs, dim=0)
    pos_all = torch.cat(
        [torch.arange(l, dtype=torch.int64, device=device) for l in lens]
    )
    qsl_all = torch.tensor([0, lens[0], sum(lens)], dtype=torch.int32, device=device)
    idx_all = torch.tensor(req_slots, dtype=torch.int64, device=device)
    bt_ref = torch.zeros((2, 1), dtype=torch.int32, device=device)
    qsl_ref = torch.zeros(3, dtype=torch.int32, device=device)
    sm_ref = torch.full((sum(lens),), -1, dtype=torch.int64, device=device)
    si_ref = torch.zeros(sum(lens), dtype=torch.int32, device=device)
    qs_ref = torch.zeros(sum(lens), dtype=torch.int32, device=device)
    sconv_dedicated_metadata(
        qsl_all,
        idx_all,
        pos_all,
        bt_ref.view(-1),
        sm_ref,
        si_ref,
        qs_ref,
        2,
        sum(lens),
        sum(lens),
        block_size=ring_n,
        inline_write=False,
        qsl_out=qsl_ref,
        num_reqs_padded=2,
    )
    out_ref = short_conv(
        x_all,
        w,
        cache_ref,
        pos_all,
        bt_ref,
        si_ref,
        sm_ref,
        qs_ref,
        stream_offset,
        stream_width,
    )
    sconv_commit_tail(
        x_all, pos_all, qsl_ref, bt_ref, cache_ref, 2, stream_offset, stream_width
    )

    out_replay = torch.cat([torch.cat(parts, dim=0) for parts in replay_outs], dim=0)
    assert torch.equal(out_replay, out_ref)
    sl = slice(stream_offset, stream_offset + stream_width)
    for r_i, l in enumerate(lens):
        slot = req_slots[r_i] + 1
        for p in range(max(0, l - 3), l):
            ring = p & (ring_n - 1)
            assert torch.equal(
                cache_graph[slot, :, ring, sl], cache_ref[slot, :, ring, sl]
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dedicated_sconv_gating_and_profiling_rebind(tmp_path) -> None:
    """Dedicated pool must turn off for prefix caching, speculative decoding,
    DBO, and context parallelism, and re-bind cleanly after profiling teardown."""
    from tests.models.inkling2.test_model import TINY_CONFIG

    (tmp_path / "config.json").write_text(json.dumps(TINY_CONFIG))
    fd, dist_file = tempfile.mkstemp()
    os.close(fd)

    def _make_vllm_cfg(
        *,
        enable_prefix_caching: bool = False,
        cudagraph_mode: CUDAGraphMode = CUDAGraphMode.FULL_AND_PIECEWISE,
        spec_tokens: int = 0,
    ) -> VllmConfig:
        model_cfg = ModelConfig(
            model=str(tmp_path),
            dtype="bfloat16",
            skip_tokenizer_init=True,
            tokenizer_mode="hf",
            max_model_len=2048,
            limit_mm_per_prompt={"image": 0},
        )
        cache_cfg = CacheConfig(enable_prefix_caching=enable_prefix_caching)
        comp_cfg = CompilationConfig(cudagraph_mode=cudagraph_mode)
        par_cfg = ParallelConfig()
        spec_cfg = (
            SpeculativeConfig(
                method="ngram",
                num_speculative_tokens=spec_tokens,
                prompt_lookup_max=4,
            )
            if spec_tokens > 0
            else None
        )
        return VllmConfig(
            model_config=model_cfg,
            cache_config=cache_cfg,
            compilation_config=comp_cfg,
            parallel_config=par_cfg,
            speculative_config=spec_cfg,
        )

    def _build_owner(cfg: VllmConfig) -> InklingConvState:
        with set_current_vllm_config(cfg):
            return InklingConvState(
                num_kv_heads=2,
                head_dim=128,
                hidden_size=512,
                kernel_size=4,
                prefix="model.layers.0.conv_state",
                replicate_hidden=True,
                dedicated_pool=True,
            )

    try:
        with set_current_vllm_config(_make_vllm_cfg()):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{dist_file}",
                local_rank=0,
                backend=current_platform.dist_backend,
            )
            initialize_model_parallel(1, 1)

        # Enabled across all CUDA graph modes when prefix caching & spec decode are off.
        for cg_mode in (
            CUDAGraphMode.FULL_AND_PIECEWISE,
            CUDAGraphMode.PIECEWISE,
            CUDAGraphMode.FULL_DECODE_ONLY,
            CUDAGraphMode.NONE,
        ):
            cfg = _make_vllm_cfg(cudagraph_mode=cg_mode)
            owner = _build_owner(cfg)
            assert owner.use_dedicated_pool is True
            assert owner.head_size == 2 * 128 + 2 * (512 // 2)  # 768 raw, unpadded
            assert (
                "model.layers.0.conv_state"
                not in cfg.compilation_config.static_forward_context
            )

        # Disabled when prefix caching, speculative decoding, DBO, or CP is active.
        assert (
            _build_owner(_make_vllm_cfg(enable_prefix_caching=True)).use_dedicated_pool
            is False
        )
        assert _build_owner(_make_vllm_cfg(spec_tokens=3)).use_dedicated_pool is False
        cfg_dbo = _make_vllm_cfg()
        cfg_dbo.parallel_config.enable_dbo = True
        assert _build_owner(cfg_dbo).use_dedicated_pool is False
        cfg_pcp = _make_vllm_cfg()
        cfg_pcp.parallel_config.prefill_context_parallel_size = 2
        assert _build_owner(cfg_pcp).use_dedicated_pool is False
        cfg_dcp = _make_vllm_cfg()
        cfg_dcp.parallel_config.decode_context_parallel_size = 2
        assert _build_owner(cfg_dcp).use_dedicated_pool is False
        cfg_pp = _make_vllm_cfg()
        cfg_pp.parallel_config.pipeline_parallel_size = 2
        assert _build_owner(cfg_pp).use_dedicated_pool is False
        cfg_kvt = _make_vllm_cfg()
        cfg_kvt.kv_transfer_config = object()  # type: ignore[assignment]
        assert _build_owner(cfg_kvt).use_dedicated_pool is False

        # Profiling teardown (`clear_layer_kv_caches`) wipes submodule `owner.kv_cache`;
        # `InklingConvModelState.initialize_kv_cache` must restore it, and
        # `get_additional_cg_support` must report UNIFORM_BATCH.
        cfg_rebind = _make_vllm_cfg()
        with set_current_vllm_config(cfg_rebind):
            owner_rebind = InklingConvState(
                num_kv_heads=2,
                head_dim=128,
                hidden_size=512,
                kernel_size=4,
                prefix="model.layers.0.conv_state",
                replicate_hidden=True,
                dedicated_pool=True,
            )

            class _DummyModel(nn.Module):
                def __init__(self, conv: InklingConvState) -> None:
                    super().__init__()
                    self.conv_state = conv

                def embed_input_ids(self, x: torch.Tensor) -> torch.Tensor:
                    return torch.zeros(
                        (x.shape[0], 512), dtype=torch.bfloat16, device=x.device
                    )

            dummy_model = _DummyModel(owner_rebind)
            state = InklingConvModelState(
                cfg_rebind, dummy_model, None, torch.device("cuda")
            )
            assert state.get_additional_cg_support() == (
                AttentionCGSupport.UNIFORM_BATCH,
                "INKLING_SCONV_SWA",
            )
            assert owner_rebind.kv_cache.numel() > 0
            expected_ptr = owner_rebind.kv_cache.data_ptr()

            clear_layer_kv_caches(dummy_model.modules())
            assert owner_rebind.kv_cache.numel() == 0

            state.initialize_kv_cache(None, None)  # type: ignore[arg-type]
            assert owner_rebind.kv_cache.numel() > 0
            assert owner_rebind.kv_cache.data_ptr() == expected_ptr
    finally:
        cleanup_dist_env_and_memory()
        with contextlib.suppress(OSError):
            os.unlink(dist_file)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("inline_write", [False, True])
def test_dedicated_sconv_dp_dummy_and_negative_idx_preserve_live_state(
    inline_write: bool,
) -> None:
    """DP dummy steps (`attn_slot_mapping == -1` with dummy `idx_mapping = [0..N-1]`)
    and `-1` request sentinels must never overwrite paused requests' ring slots."""
    device = torch.device("cuda")
    torch.manual_seed(777)

    max_reqs = 4
    num_heads, ring_n, d_raw = 8, 4, 832
    stream_offset, stream_width = 256, 288
    dim = num_heads * stream_width

    cache = torch.randn(
        (max_reqs + 1, num_heads, ring_n, d_raw),
        dtype=torch.bfloat16,
        device=device,
    )
    saved_live = cache[1:].clone()
    w = torch.randn(dim, ring_n, dtype=torch.bfloat16, device=device) * 0.25

    # 1. Simulate a DP dummy run: InputBatch.make_dummy sets idx_mapping=[0,1,2,3],
    #    while prepare_dummy_attn fills attn_slot_mapping with -1.
    num_tokens = 4 if inline_write else 8
    x_dummy = torch.full((num_tokens, dim), 42.0, dtype=torch.bfloat16, device=device)
    pos_dummy = torch.arange(num_tokens, dtype=torch.int64, device=device)
    qsl_dummy = (
        torch.arange(5, dtype=torch.int32, device=device)
        if inline_write
        else torch.tensor([0, 2, 4, 6, 8], dtype=torch.int32, device=device)
    )
    idx_dummy = torch.arange(4, dtype=torch.int64, device=device)
    attn_slot_dummy = torch.full((num_tokens,), -1, dtype=torch.int64, device=device)

    bt = torch.ones((max_reqs, 1), dtype=torch.int32, device=device)
    qsl_out = torch.zeros(max_reqs + 1, dtype=torch.int32, device=device)
    sm = torch.zeros((num_tokens,), dtype=torch.int64, device=device)
    si = torch.zeros(num_tokens, dtype=torch.int32, device=device)
    qs = torch.zeros(num_tokens, dtype=torch.int32, device=device)

    sconv_dedicated_metadata(
        qsl_dummy,
        idx_dummy,
        pos_dummy,
        bt.view(-1),
        sm,
        si,
        qs,
        4,
        num_tokens,
        num_tokens,
        block_size=ring_n,
        inline_write=inline_write,
        qsl_out=None if inline_write else qsl_out,
        num_reqs_padded=max_reqs,
        attn_slot_mapping=attn_slot_dummy,
    )
    assert torch.all(bt == 0)
    assert torch.all(sm == -1)

    short_conv(
        x_dummy, w, cache, pos_dummy, bt, si, sm, qs, stream_offset, stream_width
    )
    if not inline_write:
        sconv_commit_tail(
            x_dummy,
            pos_dummy,
            qsl_out,
            bt,
            cache,
            max_reqs,
            stream_offset,
            stream_width,
        )
    assert torch.equal(cache[1:], saved_live)

    # 2. Simulate an idx_mapping == -1 sentinel alongside one real request (idx=2).
    qsl_mix = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    idx_mix = torch.tensor([-1, 2], dtype=torch.int64, device=device)
    attn_slot_mix = torch.tensor([-1, 64], dtype=torch.int64, device=device)
    pos_mix = torch.tensor([3, 3], dtype=torch.int64, device=device)
    x_mix = torch.full((2, dim), 7.0, dtype=torch.bfloat16, device=device)

    sconv_dedicated_metadata(
        qsl_mix,
        idx_mix,
        pos_mix,
        bt.view(-1),
        sm,
        si,
        qs,
        2,
        2,
        2,
        block_size=ring_n,
        inline_write=inline_write,
        qsl_out=None if inline_write else qsl_out,
        num_reqs_padded=max_reqs,
        attn_slot_mapping=attn_slot_mix,
    )
    assert int(bt[0].item()) == 0
    assert int(bt[1].item()) == 3
    assert int(sm[0].item()) == -1
    assert int(sm[1].item()) >= 0

    short_conv(
        x_mix,
        w,
        cache,
        pos_mix,
        bt,
        si[:2],
        sm[:2],
        qs[:2],
        stream_offset,
        stream_width,
    )
    if not inline_write:
        sconv_commit_tail(
            x_mix,
            pos_mix,
            qsl_out,
            bt,
            cache,
            max_reqs,
            stream_offset,
            stream_width,
        )
    # Slots 1, 2, 4 untouched; slot 3 (idx=2) updated at ring=3.
    assert torch.equal(cache[1], saved_live[0])
    assert torch.equal(cache[2], saved_live[1])
    assert torch.equal(cache[4], saved_live[3])


@pytest.mark.skipif(
    not (
        current_platform.is_device_capability_family(100)
        or current_platform.is_device_capability(90)
        or current_platform.is_device_capability_family(120)
    ),
    reason="Inkling2 requires Hopper or Blackwell",
)
def test_tiny_looped_dedicated_pool_piecewise_and_spec_decode_e2e(
    tmp_path,
) -> None:
    """End-to-end verification on default FULL_AND_PIECEWISE CUDA graphs (both
    `capture_tokens <= max_num_seqs` and `capture_tokens > max_num_seqs` with
    queued prompts) and speculative decoding fallback."""
    from tests.models.inkling2.test_model import TINY_LOOP_CONFIG
    from vllm import LLM, SamplingParams
    from vllm.distributed import cleanup_dist_env_and_memory

    (tmp_path / "config.json").write_text(json.dumps(TINY_LOOP_CONFIG))
    prompts: list[list[int]] = [
        list(range(2, 2 + 19 + (i * 11) % 97)) for i in range(12)
    ]

    def _run_llm(**kwargs: Any) -> list[tuple[int, ...]]:
        llm = LLM(
            model=str(tmp_path),
            load_format="dummy",
            skip_tokenizer_init=True,
            tokenizer_mode="hf",
            gpu_memory_utilization=0.08,
            max_model_len=2048,
            max_num_batched_tokens=256,
            enable_prefix_caching=False,
            limit_mm_per_prompt={"image": 0},
            seed=0,
            **kwargs,
        )
        try:
            outs = llm.generate(
                [{"prompt_token_ids": p} for p in prompts],
                SamplingParams(
                    max_tokens=16,
                    temperature=0,
                    ignore_eos=True,
                    detokenize=False,
                ),
            )
            return [tuple(o.outputs[0].token_ids) for o in outs]
        finally:
            del llm
            cleanup_dist_env_and_memory()

    # 1. Reference eager run.
    eager_tokens = _run_llm(max_num_seqs=16, enforce_eager=True)
    # 2. Default FULL_AND_PIECEWISE at max_num_seqs=16 (exercises T <= max_num_seqs).
    pw_16_tokens = _run_llm(max_num_seqs=16)
    # 3. Default FULL_AND_PIECEWISE at max_num_seqs=4 < 12 prompts & < 256 tokens
    #    (exercises T > max_num_seqs capture + queued multi-wave execution).
    pw_4_tokens = _run_llm(max_num_seqs=4)

    assert pw_16_tokens == eager_tokens
    assert pw_4_tokens == eager_tokens

    # 4. Explicit cudagraph_mode="FULL" must cleanly downgrade to
    #    FULL_AND_PIECEWISE via get_additional_cg_support() == UNIFORM_BATCH.
    full_downgraded_tokens = _run_llm(
        max_num_seqs=4,
        compilation_config={"cudagraph_mode": "FULL"},
    )
    assert full_downgraded_tokens == eager_tokens

    # 5. Speculative decoding with enable_prefix_caching=False must fall back to
    #    SlidingWindowManager and match greedy target-only generation.
    spec_tokens = _run_llm(
        max_num_seqs=4,
        speculative_config={
            "method": "dspark",
            "num_speculative_tokens": 7,
            "draft_sample_method": "greedy",
        },
    )
    assert spec_tokens == eager_tokens
