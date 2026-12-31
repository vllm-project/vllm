# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.platforms import current_platform

if current_platform.is_rocm():
    pytest.skip(
        reason="FlashInfer GDN prefill is not supported on ROCm.",
        allow_module_level=True,
    )

import flashinfer.gdn_prefill  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from vllm.model_executor.layers.mamba.checkpoint import (  # noqa: E402
    MambaPrefillCheckpointExporter,
    MambaPrefillCheckpointMetadata,
)
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    fi_chunk_gated_delta_rule,
)  # noqa: E402
from vllm.model_executor.layers.mamba.ops.gdn_prefill_conv import (
    gdn_prefill_conv,
)  # noqa: E402
from vllm.v1.attention.backends.gdn_attn import (  # noqa: E402
    plan_flashinfer_checkpoints,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID  # noqa: E402


@pytest.mark.skipif(
    not (
        current_platform.is_device_capability(90)
        or current_platform.is_device_capability_family(100)
    ),
    reason="Unified varlen GDN FULL graph path requires SM90 or SM100.",
)
@pytest.mark.parametrize("ssm_dtype", [torch.float32, torch.bfloat16])
def test_varlen_conv_and_gdn_graph_replays_changed_state_slots(ssm_dtype):
    """One captured bucket must observe new QSL, slots and initial-state flags."""
    torch.manual_seed(0)
    device = "cuda"
    tokens, heads, value_heads, dim, blocks = 64, 2, 4, 128, 8
    channels = (2 * heads + value_heads) * dim
    x = torch.randn(tokens, channels, device=device, dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device=device, dtype=torch.bfloat16) * 0.1
    a = torch.randn(tokens, value_heads, device=device, dtype=torch.bfloat16)
    b = torch.randn_like(a)
    a_log = torch.zeros(value_heads, device=device)
    dt_bias = torch.zeros(value_heads, device=device)
    qsl = torch.tensor([0, 16, 32, 48, 64], dtype=torch.int32, device=device)
    slots = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device)
    has_state = torch.ones(4, dtype=torch.bool, device=device)
    conv = torch.randn(blocks, channels, 3, device=device, dtype=torch.bfloat16)
    recurrent = (
        torch.randn(blocks, value_heads, dim, dim, device=device, dtype=ssm_dtype)
        * 0.01
    )
    conv[NULL_BLOCK_ID] = float("nan")
    recurrent[NULL_BLOCK_ID] = float("nan")
    output = torch.empty(tokens, value_heads, dim, device=device, dtype=x.dtype)

    def forward(conv_state, ssm_state, out):
        out.fill_(float("nan"))
        q, k, v, g, beta = gdn_prefill_conv(
            x,
            weight,
            conv_state,
            qsl,
            slots,
            has_state,
            a,
            b,
            a_log,
            dt_bias,
            heads,
            dim,
            output_g_exp=True,
        )
        # The fused conv leaves the graph bucket's unused rows unwritten;
        # poison them on both SM90 and SM100 to verify tail isolation.
        padding = (torch.arange(tokens, device=device) >= qsl[-1]).view(-1, 1, 1)
        k.masked_fill_(padding, float("nan"))
        v.masked_fill_(padding, float("nan"))
        fi_chunk_gated_delta_rule(
            q=q.unsqueeze(0),
            k=k.unsqueeze(0),
            v=v.unsqueeze(0),
            g=g.unsqueeze(0),
            beta=beta.unsqueeze(0),
            initial_state=ssm_state,
            output_final_state=True,
            cu_seqlens=qsl,
            use_qk_l2norm_in_kernel=False,
            use_cp=False,
            state_indices=torch.where(has_state, slots, -1),
            output_state_indices=slots.masked_fill(slots == NULL_BLOCK_ID, -1),
            output=out,
            padded_varlen=True,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward(conv, recurrent, output)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        forward(conv, recurrent, output)

    # Prefill, decode, mixed and a completely idle DP rank share this bucket.
    for lengths, state_slots, initial in [
        ([13, 21, 17, 0], [5, 2, 7, 0], [False, False, True, False]),
        ([1, 1, 1, 0], [7, 5, 2, 0], [True, True, True, False]),
        ([1, 31, 0, 1], [2, 6, 0, 5], [True, False, False, True]),
        ([0, 0, 0, 0], [0, 0, 0, 0], [False] * 4),
    ]:
        qsl[1:] = torch.tensor(lengths, device=device).cumsum(0)
        slots.copy_(torch.tensor(state_slots, device=device))
        has_state.copy_(torch.tensor(initial, device=device))
        ref_conv, ref_recurrent = conv.clone(), recurrent.clone()
        ref_out = torch.empty_like(output)
        forward(ref_conv, ref_recurrent, ref_out)
        graph.replay()
        torch.testing.assert_close(output, ref_out, rtol=0, atol=0)
        torch.testing.assert_close(conv, ref_conv, rtol=0, atol=0, equal_nan=True)
        torch.testing.assert_close(
            recurrent, ref_recurrent, rtol=0, atol=0, equal_nan=True
        )
        assert torch.isfinite(output).all()
        assert torch.isfinite(conv[1:]).all()
        assert torch.isfinite(recurrent[1:]).all()
        assert torch.isnan(conv[NULL_BLOCK_ID]).all()
        assert torch.isnan(recurrent[NULL_BLOCK_ID]).all()
        assert torch.count_nonzero(output[sum(lengths) :]) == 0


@pytest.mark.skipif(
    not (
        current_platform.is_device_capability(90)
        or current_platform.is_device_capability_family(100)
    ),
    reason="In-graph varlen GDN checkpoint path requires SM90 or SM100.",
)
@pytest.mark.parametrize("ssm_dtype", [torch.float32, torch.bfloat16])
def test_varlen_gdn_graph_exports_checkpoints_in_place(ssm_dtype):
    """Captured varlen FULL graph must export APC checkpoints directly into pools."""
    torch.manual_seed(1)
    device = "cuda"
    tokens, heads, value_heads, dim, blocks = 256, 2, 4, 128, 16
    every_n = 64
    max_slots = tokens // every_n
    channels = (2 * heads + value_heads) * dim
    x = torch.randn(tokens, channels, device=device, dtype=torch.bfloat16) * 0.2
    weight = torch.randn(channels, 4, device=device, dtype=torch.bfloat16) * 0.1
    a = torch.randn(tokens, value_heads, device=device, dtype=torch.bfloat16)
    b = torch.randn_like(a)
    a_log = torch.zeros(value_heads, device=device)
    dt_bias = torch.zeros(value_heads, device=device)

    qsl = torch.tensor([0, 64, 128, 192, 256], dtype=torch.int32, device=device)
    slots = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device)
    has_state = torch.zeros(4, dtype=torch.bool, device=device)
    ckpt_cu_starts = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64, device=device)
    ckpt_slots = torch.full((max_slots,), -1, dtype=torch.int64, device=device)
    ckpt_offsets = torch.zeros(4, dtype=torch.int32, device=device)
    ckpt_state_idx = torch.full((4,), NULL_BLOCK_ID, dtype=torch.int32, device=device)

    conv = torch.randn(blocks, channels, 3, device=device, dtype=torch.bfloat16)
    recurrent = (
        torch.randn(blocks, value_heads, dim, dim, device=device, dtype=ssm_dtype)
        * 0.01
    )
    conv[NULL_BLOCK_ID] = float("nan")
    recurrent[NULL_BLOCK_ID] = float("nan")
    output = torch.empty(tokens, value_heads, dim, device=device, dtype=x.dtype)
    exporter = MambaPrefillCheckpointExporter(state_len=3)
    ckpt_meta = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=ckpt_offsets,
        state_indices=ckpt_state_idx,
    )

    def forward(conv_state, ssm_state, out):
        out.fill_(float("nan"))
        q, k, v, g, beta = gdn_prefill_conv(
            x,
            weight,
            conv_state,
            qsl,
            slots,
            has_state,
            a,
            b,
            a_log,
            dt_bias,
            heads,
            dim,
            output_g_exp=True,
        )
        padding = (torch.arange(tokens, device=device) >= qsl[-1]).view(-1, 1, 1)
        k.masked_fill_(padding, float("nan"))
        v.masked_fill_(padding, float("nan"))
        fi_chunk_gated_delta_rule(
            q=q.unsqueeze(0),
            k=k.unsqueeze(0),
            v=v.unsqueeze(0),
            g=g.unsqueeze(0),
            beta=beta.unsqueeze(0),
            initial_state=ssm_state,
            output_final_state=True,
            cu_seqlens=qsl,
            use_qk_l2norm_in_kernel=False,
            use_cp=False,
            state_checkpoints=ssm_state,
            checkpoint_cu_starts=ckpt_cu_starts,
            checkpoint_every_n_tokens=every_n,
            checkpoint_state_indices=ckpt_slots,
            state_indices=torch.where(has_state, slots, -1),
            output_state_indices=slots.masked_fill(slots == NULL_BLOCK_ID, -1),
            output=out,
            padded_varlen=True,
        )
        exporter.export(
            ckpt_meta,
            raw_qkv=x,
            conv_state=conv_state,
            cu_seqlens=qsl,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward(conv, recurrent, output)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        forward(conv, recurrent, output)

    for lengths, state_slots, initial, ckpts in [
        ([150, 70, 0, 0], [5, 6, 0, 0], [False, False, False, False], {0: (128, 10)}),
        (
            [80, 90, 20, 0],
            [7, 8, 9, 0],
            [True, False, True, False],
            {0: (64, 11), 1: (64, 12)},
        ),
        ([17, 23, 0, 0], [5, 6, 0, 0], [True, True, False, False], {}),
        ([0, 0, 0, 0], [0, 0, 0, 0], [False] * 4, {}),
    ]:
        qsl[1:] = torch.tensor(lengths, device=device, dtype=torch.int32).cumsum(0)
        slots.copy_(torch.tensor(state_slots, device=device, dtype=torch.int32))
        has_state.copy_(torch.tensor(initial, device=device, dtype=torch.bool))
        cu = [0]
        for length in lengths:
            cu.append(cu[-1] + length // every_n)
        c_slots = [-1] * max_slots
        c_offs = [0] * 4
        c_idx = [NULL_BLOCK_ID] * 4
        for row, (off, blk) in ckpts.items():
            c_slots[cu[row] + off // every_n - 1] = blk
            c_offs[row] = off
            c_idx[row] = blk
            conv[blk].fill_(float("nan"))
            recurrent[blk].fill_(float("nan"))
        ckpt_cu_starts.copy_(torch.tensor(cu, device=device, dtype=torch.int64))
        ckpt_slots.copy_(torch.tensor(c_slots, device=device, dtype=torch.int64))
        ckpt_offsets.copy_(torch.tensor(c_offs, device=device, dtype=torch.int32))
        ckpt_state_idx.copy_(torch.tensor(c_idx, device=device, dtype=torch.int32))

        ref_conv, ref_recurrent = conv.clone(), recurrent.clone()
        ref_out = torch.empty_like(output)
        forward(ref_conv, ref_recurrent, ref_out)
        graph.replay()

        torch.testing.assert_close(output, ref_out, rtol=0, atol=0)
        torch.testing.assert_close(conv, ref_conv, rtol=0, atol=0, equal_nan=True)
        torch.testing.assert_close(
            recurrent, ref_recurrent, rtol=0, atol=0, equal_nan=True
        )
        assert torch.isfinite(output).all()
        assert torch.count_nonzero(output[sum(lengths) :]) == 0
        for _, (_, blk) in ckpts.items():
            assert torch.isfinite(conv[blk]).all()
            assert torch.isfinite(recurrent[blk]).all()
        assert torch.isnan(conv[NULL_BLOCK_ID]).all()
        assert torch.isnan(recurrent[NULL_BLOCK_ID]).all()


def test_flashinfer_gdn_prefill_passes_cu_seqlens_through(monkeypatch):
    """FlashInfer accepts int32 cu_seqlens; the wrapper must not cast them."""
    captured_cu_seqlens = None

    def fake_chunk_gated_delta_rule(**kwargs):
        nonlocal captured_cu_seqlens
        captured_cu_seqlens = kwargs["cu_seqlens"]
        return kwargs["q"]

    monkeypatch.setattr(
        flashinfer.gdn_prefill,
        "chunk_gated_delta_rule",
        fake_chunk_gated_delta_rule,
    )
    q = torch.zeros(1, 2, 1, 2)
    cu_seqlens = torch.tensor([0, 2], dtype=torch.int32)

    output, final_state = fi_chunk_gated_delta_rule(
        q=q,
        k=q,
        v=q,
        g=torch.zeros(1, 2, 1),
        beta=torch.zeros(1, 2, 1),
        initial_state=torch.zeros(1, 1, 2, 2),
        output_final_state=False,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=False,
    )

    assert captured_cu_seqlens is not None
    assert captured_cu_seqlens is cu_seqlens
    assert output.shape == q.shape
    assert final_state is None


@pytest.mark.skipif(
    not (
        current_platform.is_device_capability_family(80)
        or current_platform.is_device_capability(90)
        or current_platform.is_device_capability_family(100)
        or current_platform.is_device_capability_family(120)
    ),
    reason="FlashInfer GDN prefill checkpoints need SM8.x, SM90, SM100 or SM120.",
)
@pytest.mark.parametrize(
    ("offsets", "query_lens"),
    [
        ([0, 128, 0, 192], [200, 50, 300]),  # 2 of 7 states used: slots
        ([0, 128, 0, 128], [200, 50, 200]),  # all used: no slots
    ],
)
@pytest.mark.parametrize("use_cp", [True, False])
@pytest.mark.parametrize("ssm_dtype", [torch.float32, torch.bfloat16])
def test_flashinfer_checkpoints_export_the_state_at_each_offset(
    use_cp, ssm_dtype, offsets, query_lens
):
    """Each exported checkpoint is the state of the prefill stopped there, and
    each prefill leaves its final state in its slot of the cache.

    As in serving, the prefill reads and writes its states in place in the
    cache: the CP route at the slots, which a fresh sequence has zeroed, and
    the other route with separate write rows, where a fresh sequence reads
    row -1 (its slot holds a stale state). The leading decode row is outside
    the prefill kernel and the second prefill, here fresh, takes no
    checkpoint. Both FlashInfer routes are covered because `use_cp="auto"`
    may take either (slots: non-CP only). The conv cache has MTP's spec slots
    after the window, which the conv kernels leave alone.
    """
    torch.manual_seed(0)
    device = "cuda"
    num_qk_heads, num_v_heads, head_dim, conv_dim, state_len = 2, 4, 128, 16, 3
    num_spec = 2
    state_indices = [NULL_BLOCK_ID, 3, NULL_BLOCK_ID, 5]
    prefill_slots = [1, 2, 6]
    fresh = 1
    num_blocks = 8

    num_tokens = sum(query_lens)
    q = F.normalize(
        torch.randn(1, num_tokens, num_qk_heads, head_dim, device=device), dim=-1
    ).bfloat16()
    k = F.normalize(
        torch.randn(1, num_tokens, num_qk_heads, head_dim, device=device), dim=-1
    ).bfloat16()
    v = torch.randn(1, num_tokens, num_v_heads, head_dim, device=device).bfloat16()
    g = F.logsigmoid(torch.randn(1, num_tokens, num_v_heads, device=device)).exp()
    beta = torch.sigmoid(torch.randn(1, num_tokens, num_v_heads, device=device))
    ssm_state = torch.zeros(
        num_blocks, num_v_heads, head_dim, head_dim, device=device, dtype=ssm_dtype
    )
    ssm_state[prefill_slots] = (
        0.1 * torch.randn(len(query_lens), num_v_heads, head_dim, head_dim)
    ).to(device, ssm_dtype)
    write_indices = torch.tensor(prefill_slots, device=device, dtype=torch.int32)
    read_indices = write_indices.clone()
    if use_cp:
        ssm_state[prefill_slots[fresh]] = 0
    else:
        read_indices[fresh] = -1
    initial_state = ssm_state[prefill_slots].float()
    initial_state[fresh] = 0
    prefill_cu = [0]
    for query_len in query_lens:
        prefill_cu.append(prefill_cu[-1] + query_len)

    every_n_tokens, cu_starts, rows, slots = plan_flashinfer_checkpoints(
        offsets, query_lens
    )
    if slots is not None and use_cp:
        pytest.skip("FlashInfer takes checkpoint slots on the non-CP route only.")
    # NaN, so a missing write fails.
    state_checkpoints = torch.full(
        (2, num_v_heads, head_dim, head_dim), float("nan"), device=device
    ).to(ssm_dtype)
    fi_chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=ssm_state,
        output_final_state=True,
        cu_seqlens=torch.tensor(prefill_cu, device=device),
        use_qk_l2norm_in_kernel=False,
        state_checkpoints=state_checkpoints,
        checkpoint_cu_starts=torch.tensor(cu_starts, device=device),
        checkpoint_every_n_tokens=every_n_tokens,
        use_cp=use_cp,
        checkpoint_state_indices=(
            None if slots is None else torch.tensor(slots, device=device)
        ),
        state_indices=read_indices,
        output_state_indices=None if use_cp else write_indices,
    )

    # The exporter sees the decode row's token in front of the prefills.
    raw_qkv = torch.randn(1 + num_tokens, conv_dim, device=device).bfloat16()
    cu_seqlens = torch.tensor([0] + [1 + n for n in prefill_cu], device=device)
    conv_state = torch.zeros(
        num_blocks,
        state_len + num_spec,
        conv_dim,
        device=device,
        dtype=torch.bfloat16,
    ).transpose(-1, -2)
    MambaPrefillCheckpointExporter(state_len=state_len).export(
        MambaPrefillCheckpointMetadata(
            checkpoint_offsets=torch.tensor(offsets, device=device, dtype=torch.int32),
            state_indices=torch.tensor(state_indices, device=device),
        ),
        raw_qkv=raw_qkv,
        conv_state=conv_state,
        recurrent_checkpoint=state_checkpoints,
        recurrent_state=ssm_state,
        cu_seqlens=cu_seqlens,
        recurrent_rows=torch.tensor(rows, device=device),
    )

    def expected_state(seq: int, num_tokens: int) -> torch.Tensor:
        start = prefill_cu[seq]
        _, state = fi_chunk_gated_delta_rule(
            q=q[:, start : start + num_tokens],
            k=k[:, start : start + num_tokens],
            v=v[:, start : start + num_tokens],
            g=g[:, start : start + num_tokens],
            beta=beta[:, start : start + num_tokens],
            initial_state=initial_state[seq : seq + 1],
            output_final_state=True,
            cu_seqlens=torch.tensor([0, num_tokens], device=device),
            use_qk_l2norm_in_kernel=False,
        )
        return state[0]

    written = []
    for row, (offset, block) in enumerate(zip(offsets, state_indices)):
        if not offset:
            continue
        written.append(block)
        torch.testing.assert_close(
            ssm_state[block].float(),
            expected_state(row - 1, offset),
            atol=2e-2,
            rtol=2e-2,
        )
        end = cu_seqlens[row].item() + offset
        torch.testing.assert_close(
            conv_state[block, :, :state_len],
            raw_qkv[end - state_len : end].T,
            atol=0,
            rtol=0,
        )
        assert not conv_state[block, :, state_len:].any()
    for seq, slot in enumerate(prefill_slots):
        torch.testing.assert_close(
            ssm_state[slot].float(),
            expected_state(seq, query_lens[seq]),
            atol=2e-2,
            rtol=2e-2,
        )

    untouched = [i for i in range(num_blocks) if i not in written]
    assert not ssm_state[[i for i in untouched if i not in prefill_slots]].any()
    assert not conv_state[untouched].any()
