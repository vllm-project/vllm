# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split-KV sliding-window attention used by the ROCm Beam DFlash2 drafter."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")


@pytest.mark.parametrize(
    ("max_num_reqs", "num_query_tokens", "max_num_batched_tokens", "expected"),
    [
        (128, 6, 4096, 16384),
        (512, 40, 32768, 20480),
        (512, 40, 18432, 18432),
    ],
)
def test_workspace_rows_uses_dflash_query_width(
    max_num_reqs, num_query_tokens, max_num_batched_tokens, expected
):
    from vllm.models.beam.amd.dflash2_attention import _get_workspace_rows

    assert (
        _get_workspace_rows(
            max_num_reqs,
            num_query_tokens,
            max_num_batched_tokens,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("backend", "backend_per_kind", "expected"),
    [
        (None, {}, False),
        ("ROCM_ATTN", {}, True),
        (None, {"sliding_window": "ROCM_ATTN"}, True),
        (None, {"full_attention": "ROCM_ATTN"}, False),
    ],
)
def test_explicit_dflash_backend_respects_per_kind_precedence(
    backend, backend_per_kind, expected
):
    from vllm.config import AttentionConfig
    from vllm.models.beam.amd.dflash2 import (
        _has_explicit_dflash_attention_backend,
    )

    attention_config = AttentionConfig(
        backend=backend,
        backend_per_kind=backend_per_kind,
    )
    assert _has_explicit_dflash_attention_backend(attention_config) is expected


@pytest.mark.parametrize(
    ("major", "minor", "selected"),
    [(9, 4, False), (9, 5, True), (11, 0, False)],
)
def test_default_dflash_backend_is_selected_for_beam_configuration(
    monkeypatch, major, minor, selected
):
    from vllm.config import (
        AttentionConfig,
        CacheConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.models.beam.amd.dflash2 import _default_dflash_attention_backend
    from vllm.models.beam.amd.dflash2_attention import (
        BeamDFlash2AttentionBackend,
    )
    from vllm.platforms.interface import DeviceCapability
    from vllm.utils.torch_utils import set_default_torch_dtype

    capability = DeviceCapability(major, minor)
    monkeypatch.setattr(current_platform, "get_device_capability", lambda: capability)
    cache_config = CacheConfig(cache_dtype="auto")
    vllm_config = VllmConfig(
        attention_config=AttentionConfig(use_non_causal=True),
        cache_config=cache_config,
    )
    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(torch.bfloat16),
    ):
        backend = _default_dflash_attention_backend(128, cache_config)
    assert backend is (BeamDFlash2AttentionBackend if selected else None)


def test_dflash_metadata_builder_can_be_constructed():
    from vllm.config import VllmConfig
    from vllm.models.beam.amd.dflash2_attention import (
        BeamDFlash2AttentionBackend,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec

    spec = AttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
    )
    config = VllmConfig()
    builder_cls = BeamDFlash2AttentionBackend.get_builder_cls()

    builder = builder_cls(
        spec, ["model.layers.0.self_attn"], config, torch.device("cuda")
    )

    assert builder.kv_cache_spec is spec
    assert builder.vllm_config is config


def test_dflash_workspace_is_reused_after_manager_lock():
    from vllm.models.beam.amd.dflash2_attention import _workspace
    from vllm.v1.worker import workspace

    device = torch.device("cpu")
    workspace.init_workspace_manager(device)
    try:
        buffers = _workspace(16, 5, 128, device)
        workspace.lock_workspace()
        assert _workspace(16, 5, 128, device) is buffers
    finally:
        workspace.reset_workspace_manager()


def _reference(q, kv, query_start_loc, seq_lens, block_table, scale, window, causal):
    num_heads, head_size = q.shape[1], q.shape[2]
    page_size, num_kv_heads = kv.shape[2], kv.shape[1]
    out = torch.zeros_like(q, dtype=torch.float32)
    for seq in range(seq_lens.numel()):
        start, end = int(query_start_loc[seq]), int(query_start_loc[seq + 1])
        seq_len = int(seq_lens[seq])
        pos = torch.arange(seq_len, device=q.device)
        pages = block_table[seq, pos // page_size].long()
        rows = kv[pages, :, pos % page_size].float()  # [seq_len, Hkv, 2D]
        rep = num_heads // num_kv_heads
        k = rows[..., :head_size].repeat_interleave(rep, 1)
        v = rows[..., head_size:].repeat_interleave(rep, 1)
        q_pos = seq_len - (end - start) + torch.arange(end - start, device=q.device)
        dist = q_pos[:, None] - pos[None, :]
        visible = torch.ones_like(dist, dtype=torch.bool)
        if causal:
            visible &= dist >= 0
        if window:
            visible &= dist.abs() < window
        s = torch.einsum("qhd,khd->hqk", q[start:end].float(), k) * scale
        s = s.masked_fill(~visible[None], float("-inf"))
        out[start:end] = torch.einsum("hqk,khd->qhd", s.softmax(-1), v)
    return out


def _inputs(query_lens, heads, page_size, hnd):
    torch.manual_seed(0)
    device = torch.device("cuda")
    (num_heads, num_kv_heads), head_size = heads, 128
    context_lens = [9000, 30, 5000, 0][: len(query_lens)]
    seq_lens = [c + q for c, q in zip(context_lens, query_lens)]
    max_pages = (max(seq_lens) + page_size - 1) // page_size
    num_blocks = len(seq_lens) * max_pages + 1
    shape = (num_blocks, page_size, num_kv_heads, 2 * head_size)
    kv = torch.randn(shape, device=device, dtype=torch.bfloat16).transpose(1, 2)
    if hnd:
        kv = kv.contiguous()
    block_table = (
        (torch.randperm(num_blocks - 1, device=device)[: len(seq_lens) * max_pages] + 1)
        .view(len(seq_lens), max_pages)
        .int()
    )
    lens = torch.tensor(query_lens, device=device)
    query_start_loc = torch.zeros(len(query_lens) + 1, device=device, dtype=torch.int32)
    query_start_loc[1:] = lens.cumsum(0)
    seq_lens_t = torch.tensor(seq_lens, device=device, dtype=torch.int32)
    q = torch.randn(
        sum(query_lens), num_heads, head_size, device=device, dtype=torch.bfloat16
    )
    return q, kv, query_start_loc, seq_lens_t, block_table


def _run(q, kv, query_start_loc, seq_lens, block_table, window, causal, **scales):
    from vllm.models.beam.amd.dflash2_attention_ops import (
        dflash2_split_kv_attention,
        split_kv_workspace,
    )

    num_heads, head_size = q.shape[1], q.shape[2]
    out = torch.full_like(q, float("nan"))
    dflash2_split_kv_attention(
        q,
        kv,
        out,
        query_start_loc,
        seq_lens,
        block_table,
        seq_lens.numel(),
        int((query_start_loc[1:] - query_start_loc[:-1]).max()),
        head_size**-0.5,
        window,
        causal,
        split_kv_workspace(4096, num_heads, head_size, q.device),
        512,
        **scales,
    )
    return out


def test_fused_insert_and_split_kv_with_large_head_stride():
    from vllm.models.beam.amd.attention_ops import beam_qk_norm_rope

    device = torch.device("cuda")
    if torch.accelerator.get_memory_info(device)[0] < 5 * 2**30:
        pytest.skip("needs free memory for the >4 GiB strided BF16 cache")

    torch.manual_seed(0)
    head_size, page_size = 128, 16
    num_heads, num_kv_heads = 6, 3
    token_stride = 2 * head_size
    block_stride = page_size * token_stride
    head_stride = 2**30 + block_stride
    # Each stride fits int32, but the third head's offset does not.
    # Leave the padding untouched; only one token per head is read and written.
    kv = torch.empty_strided(
        (1, num_kv_heads, page_size, token_stride),
        (block_stride, head_stride, token_stride, 1),
        dtype=torch.bfloat16,
        device=device,
    )
    q = torch.randn((1, num_heads * head_size), dtype=kv.dtype, device=device)
    k = torch.randn((1, num_kv_heads * head_size), dtype=kv.dtype, device=device)
    v = torch.randn_like(k)
    weight = torch.ones(head_size, dtype=kv.dtype, device=device)
    slot = torch.zeros(1, dtype=torch.int64, device=device)
    q_out, k_out = beam_qk_norm_rope(
        q,
        k,
        weight,
        weight,
        1e-6,
        slot,
        None,
        head_size,
        value=v,
        kv_cache=kv,
        slot_mapping=slot,
    )
    torch.testing.assert_close(
        kv[0, :, 0, :head_size], k_out.view(num_kv_heads, head_size)
    )
    torch.testing.assert_close(kv[0, :, 0, head_size:], v.view(num_kv_heads, head_size))

    out = _run(
        q_out.view(1, num_heads, head_size),
        kv,
        torch.tensor([0, 1], dtype=torch.int32, device=device),
        torch.ones(1, dtype=torch.int32, device=device),
        torch.zeros((1, 1), dtype=torch.int32, device=device),
        window=4096,
        causal=False,
    )
    # Single-key attention must return the value, broadcast over its GQA group.
    expected = v.view(1, num_kv_heads, head_size).repeat_interleave(2, dim=1)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("window", [0, 4096, 37])
@pytest.mark.parametrize("query_lens", [[6, 6, 6], [1, 16, 3, 40]])
@pytest.mark.parametrize("hnd", [True, False])
# Per-rank drafter heads at TP8 and TP4.
@pytest.mark.parametrize("heads", [(5, 1), (10, 2)])
# 64 is vLLM's default block size.
@pytest.mark.parametrize("page_size", [16, 64])
def test_split_kv_matches_reference(causal, window, query_lens, hnd, heads, page_size):
    q, kv, query_start_loc, seq_lens, block_table = _inputs(
        query_lens, heads, page_size, hnd
    )
    out = _run(q, kv, query_start_loc, seq_lens, block_table, window, causal)
    expected = _reference(
        q,
        kv,
        query_start_loc,
        seq_lens,
        block_table,
        q.shape[2] ** -0.5,
        window,
        causal,
    )
    torch.testing.assert_close(out.float(), expected, rtol=2e-2, atol=2e-2)


def test_split_kv_graph_replay():
    """One captured graph replayed with new device inputs: lengths, block
    table, Q and KV change, and a request turns into padding. The host-side
    launch parameters (num_seqs, max_query_len) stay as captured."""
    from vllm.models.beam.amd.dflash2_attention_ops import (
        dflash2_split_kv_attention,
        split_kv_workspace,
    )

    torch.manual_seed(0)
    device = torch.device("cuda")
    num_heads, num_kv_heads, head_size, page_size = 5, 1, 128, 64
    num_seqs, q_len, max_pages, window = 4, 6, 160, 4096
    num_blocks = num_seqs * max_pages + 1
    scale = head_size**-0.5
    kv = torch.empty(
        num_blocks,
        num_kv_heads,
        page_size,
        2 * head_size,
        device=device,
        dtype=torch.bfloat16,
    )
    q = torch.empty(
        num_seqs * q_len, num_heads, head_size, device=device, dtype=torch.bfloat16
    )
    out = torch.empty_like(q)
    query_start_loc = torch.empty(num_seqs + 1, device=device, dtype=torch.int32)
    seq_lens = torch.empty(num_seqs, device=device, dtype=torch.int32)
    block_table = torch.empty(num_seqs, max_pages, device=device, dtype=torch.int32)
    workspace = split_kv_workspace(4096, num_heads, head_size, device)

    def fill(context_lens, query_lens):
        kv.normal_()
        q.normal_()
        out.fill_(float("nan"))
        query_start_loc.copy_(torch.tensor([0, *query_lens]).cumsum(0))
        seq_lens.copy_(torch.tensor([c + n for c, n in zip(context_lens, query_lens)]))
        pages = torch.randperm(num_blocks - 1, device=device)[: num_seqs * max_pages]
        block_table.copy_((pages + 1).view(num_seqs, max_pages))

    def run():
        dflash2_split_kv_attention(
            q,
            kv,
            out,
            query_start_loc,
            seq_lens,
            block_table,
            num_seqs,
            q_len,
            scale,
            window,
            False,
            workspace,
            512,
        )

    fill([9000, 30, 5000, 700], [q_len] * num_seqs)
    run()  # compile outside capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    for context_lens, query_lens in [
        ([9000, 30, 5000, 700], [q_len] * num_seqs),
        ([4100, 10000, 70, 0], [q_len, q_len, q_len, 0]),
    ]:
        fill(context_lens, query_lens)
        graph.replay()
        torch.accelerator.synchronize()
        num_tokens = sum(query_lens)
        expected = _reference(
            q, kv, query_start_loc, seq_lens, block_table, scale, window, False
        )
        torch.testing.assert_close(
            out[:num_tokens].float(), expected[:num_tokens], rtol=2e-2, atol=2e-2
        )


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("window", [0, 4096])
@pytest.mark.parametrize("page_size", [16, 64])
def test_split_kv_fp8_cache_matches_reference(causal, window, page_size):
    q, kv, query_start_loc, seq_lens, block_table = _inputs(
        [6, 6, 6], (5, 1), page_size, hnd=True
    )
    head_size = q.shape[2]
    fp8 = current_platform.fp8_dtype()
    k_scale = torch.tensor([0.05], device=q.device)
    v_scale = torch.tensor([0.02], device=q.device)
    kv_fp8 = torch.cat(
        [
            (kv[..., :head_size].float() / k_scale).to(fp8),
            (kv[..., head_size:].float() / v_scale).to(fp8),
        ],
        dim=-1,
    )
    dequant = torch.cat(
        [
            kv_fp8[..., :head_size].float() * k_scale,
            kv_fp8[..., head_size:].float() * v_scale,
        ],
        dim=-1,
    )

    out = _run(
        q,
        kv_fp8,
        query_start_loc,
        seq_lens,
        block_table,
        window,
        causal,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    expected = _reference(
        q,
        dequant,
        query_start_loc,
        seq_lens,
        block_table,
        head_size**-0.5,
        window,
        causal,
    )
    torch.testing.assert_close(out.float(), expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("with_beam_drafter", [False, True])
def test_impl_rejects_non_draft_use(monkeypatch, with_beam_drafter):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.models.beam.amd.dflash2_attention import BeamDFlash2AttentionImpl

    config = VllmConfig()
    if with_beam_drafter:
        monkeypatch.setattr(
            config,
            "speculative_config",
            SimpleNamespace(
                draft_model_config=SimpleNamespace(
                    architectures=["DFlash2BeamDraftModel"]
                ),
            ),
        )
    with (
        set_current_vllm_config(config),
        pytest.raises(ValueError, match="requires a Beam DFlash2 draft layer"),
    ):
        BeamDFlash2AttentionImpl(num_heads=5, head_size=128, scale=128**-0.5)


def test_impl_fp8_cache_update_and_forward_matches_reference(monkeypatch):
    from vllm.compilation.backends import set_model_tag
    from vllm.config import SchedulerConfig, VllmConfig, set_current_vllm_config
    from vllm.models.beam.amd.dflash2_attention import (
        BeamDFlash2AttentionImpl,
        BeamDFlash2AttentionMetadata,
    )

    query_lens = [6, 6, 6]
    page_size = 64
    q, kv, query_start_loc, seq_lens, block_table = _inputs(
        query_lens, (5, 1), page_size, hnd=True
    )
    num_heads, head_size = q.shape[1:]
    fp8 = current_platform.fp8_dtype()
    k_scale = torch.tensor([0.05], device=q.device)
    v_scale = torch.tensor([0.02], device=q.device)
    cache = torch.cat(
        [
            (kv[..., :head_size].float() / k_scale).to(fp8),
            (kv[..., head_size:].float() / v_scale).to(fp8),
        ],
        dim=-1,
    )

    slots = []
    for seq, query_len in enumerate(query_lens):
        positions = torch.arange(
            int(seq_lens[seq]) - query_len,
            int(seq_lens[seq]),
            device=q.device,
        )
        pages = block_table[seq, positions // page_size].long()
        slots.append(pages * page_size + positions % page_size)
    slot_mapping = torch.cat(slots)
    key = torch.randn(q.shape[0], 1, head_size, device=q.device, dtype=torch.bfloat16)
    value = torch.randn_like(key)
    layer = SimpleNamespace(_k_scale=k_scale, _v_scale=v_scale)

    config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=128,
            max_num_batched_tokens=32768,
            max_model_len=32768,
            is_encoder_decoder=False,
        )
    )
    monkeypatch.setattr(
        config, "model_config", SimpleNamespace(architectures=["BeamForCausalLM"])
    )
    monkeypatch.setattr(
        config,
        "speculative_config",
        SimpleNamespace(
            draft_model_config=SimpleNamespace(architectures=["DFlash2BeamDraftModel"]),
            speculator_config=SimpleNamespace(num_lookahead_tokens=6),
        ),
    )
    with set_current_vllm_config(config), set_model_tag("dflash_head"):
        impl = BeamDFlash2AttentionImpl(
            num_heads=num_heads,
            num_kv_heads=1,
            head_size=head_size,
            scale=head_size**-0.5,
            sliding_window=4096,
            kv_cache_dtype="fp8",
        )
    impl.do_kv_cache_update(layer, key, value, cache, slot_mapping)

    pages, offsets = slot_mapping // page_size, slot_mapping % page_size
    written = cache[pages, :, offsets]
    expected_key = (key.float() / k_scale).to(fp8).float() * k_scale
    expected_value = (value.float() / v_scale).to(fp8).float() * v_scale
    torch.testing.assert_close(written[..., :head_size].float() * k_scale, expected_key)
    torch.testing.assert_close(
        written[..., head_size:].float() * v_scale, expected_value
    )

    metadata = BeamDFlash2AttentionMetadata(
        num_actual_tokens=q.shape[0],
        num_reqs=len(query_lens),
        max_query_len=max(query_lens),
        max_seq_len=int(seq_lens.max()),
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        block_table=block_table,
        slot_mapping=slot_mapping,
        causal=False,
    )
    out = torch.full_like(q, float("nan"))
    impl.forward(layer, q, key, value, cache, metadata, out)
    dequant = torch.cat(
        [
            cache[..., :head_size].float() * k_scale,
            cache[..., head_size:].float() * v_scale,
        ],
        dim=-1,
    )
    expected = _reference(
        q,
        dequant,
        query_start_loc,
        seq_lens,
        block_table,
        head_size**-0.5,
        4096,
        False,
    )
    torch.testing.assert_close(out.float(), expected, rtol=2e-2, atol=2e-2)
