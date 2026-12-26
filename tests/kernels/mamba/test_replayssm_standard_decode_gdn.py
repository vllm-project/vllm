# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standard (autoregressive) decode correctness for the GDN ReplaySSM kernel.

GDN ReplaySSM caches the per-step delta-rule inputs (the corrected value `u`,
the key, and the gate) in a small ring buffer and reconstructs the recurrent
state on the fly, writing it back to HBM only when the buffer flushes. This
checks the cached decode kernel `fused_recurrent_gated_delta_rule_replayssm`
against the upstream baseline `fused_recurrent_gated_delta_rule_packed_decode`
over a multi-step decode, across the flush boundaries and with sparse
(continuous-batching) state allocation including padding rows.

GDN uses only the state-reconstruction route (it reads the state at both k and
q, so there is no output-only variant). State precision and activation/buffer
precision are swept independently; Qwen3.5 defaults to fp32 SSM state, though
bf16 state is also supported. `g_cache` is always fp32.
"""

import pytest
import torch

from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator
from vllm.model_executor.layers.mamba.ops.replayssm_config import (
    GDN_DECODE_TIERS,
    _is_blackwell,
)
from vllm.third_party.flash_linear_attention.ops import (
    fused_recurrent_gated_delta_rule_packed_decode,
    fused_recurrent_gated_delta_rule_replayssm,
)
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Need CUDA device")
@pytest.mark.parametrize("act_dtype", [torch.bfloat16, torch.float16])
def test_replayssm_flush_keeps_beta_in_fp32(act_dtype):
    """A one-token flush must not round beta to the activation dtype."""
    device = "cuda"
    k_dim = 64
    mixed_qkv = torch.zeros(1, 2 * k_dim + 1, device=device, dtype=act_dtype)
    mixed_qkv[0, 0] = 1
    mixed_qkv[0, k_dim] = 1
    mixed_qkv[0, -1] = 1
    a = torch.zeros(1, 1, device=device, dtype=act_dtype)
    b = torch.full_like(a, 0.25)
    state = torch.zeros(2, 1, 1, k_dim, device=device, dtype=torch.float32)
    fused_recurrent_gated_delta_rule_replayssm(
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        A_log=torch.zeros(1, device=device),
        dt_bias=torch.zeros(1, device=device),
        scale=1.0,
        initial_state=state,
        d_cache=torch.zeros(2, 1, 16, 1, device=device, dtype=torch.float16),
        k_cache=torch.zeros(2, 1, 16, k_dim, device=device, dtype=torch.float16),
        g_cache=torch.zeros(2, 1, 16, device=device),
        out=torch.empty(1, 1, 1, 1, device=device, dtype=act_dtype),
        ssm_state_indices=torch.ones(1, device=device, dtype=torch.int32),
        ring_indices=torch.zeros(1, device=device, dtype=torch.int64),
        write_pos=torch.zeros(1, device=device, dtype=torch.int32),
        is_flush=torch.ones(1, device=device, dtype=torch.int8),
        use_qk_l2norm_in_kernel=False,
    )
    torch.testing.assert_close(
        state[1, 0, 0, 0], torch.sigmoid(b.float()).squeeze(), rtol=1e-6, atol=1e-6
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Need CUDA device")
@pytest.mark.parametrize(
    ("defect", "error"),
    [
        ("short_state_indices", "ssm_state_indices"),
        ("short_write_pos", "decode rows"),
        ("slot_major_ring", "contiguous ring"),
    ],
)
def test_replayssm_rejects_misaddressed_inputs(defect, error):
    """Inputs the kernel would misaddress must be rejected before it runs."""
    device = "cuda"
    batch, num_slots, H, HV, K, V, L = 2, 3, 1, 2, 64, 16, 4
    inputs = dict(
        mixed_qkv=torch.zeros(batch, 2 * H * K + HV * V, device=device),
        a=torch.zeros(batch, HV, device=device),
        b=torch.zeros(batch, HV, device=device),
        A_log=torch.zeros(HV, device=device),
        dt_bias=torch.zeros(HV, device=device),
        initial_state=torch.zeros(num_slots, HV, V, K, device=device),
        d_cache=torch.zeros(num_slots, HV, L, V, device=device),
        k_cache=torch.zeros(num_slots, H, L, K, device=device),
        g_cache=torch.zeros(num_slots, HV, L, device=device),
        out=torch.empty(batch, 1, HV, V, device=device),
        ssm_state_indices=torch.tensor([1, 2], device=device, dtype=torch.int32),
        ring_indices=torch.arange(batch, device=device),
        write_pos=torch.zeros(batch, device=device, dtype=torch.int32),
        is_flush=torch.zeros(batch, device=device, dtype=torch.int8),
    )
    if defect == "short_state_indices":
        inputs["ssm_state_indices"] = inputs["ssm_state_indices"][:1]
    elif defect == "short_write_pos":
        inputs["write_pos"] = inputs["write_pos"][:1]
    else:
        inputs["d_cache"] = torch.zeros(num_slots, L, HV, V, device=device).transpose(
            1, 2
        )
    with pytest.raises(ValueError, match=error):
        fused_recurrent_gated_delta_rule_replayssm(scale=K**-0.5, **inputs)


def _output_tolerances(act_dtype: torch.dtype) -> tuple[float, float]:
    if act_dtype == torch.float32:
        return 1e-5, 1e-5
    return 1e-2, 2e-2


def _state_tolerances(
    act_dtype: torch.dtype, state_dtype: torch.dtype
) -> tuple[float, float]:
    if state_dtype == torch.bfloat16:
        # The baseline rounds state every token; ReplaySSM rounds at flushes.
        return 2e-2, 2e-2
    # An fp32 state gets fp32 rings and tf32x3 dots, so fp16 rings or a TF32
    # regression fail here.
    if state_dtype == torch.float32:
        return 1e-5, 1e-5
    return 1e-2, 2e-2


def _run_gdn_standard_decode(
    *,
    state_dtype: torch.dtype,
    act_dtype: torch.dtype,
    batch: int,
    num_q_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    max_cache_len: int,
    num_steps: int,
    n_pad: int,
    strided: bool = False,
    forced_flush_prob: float = 0.0,
    seed: int = 0,
) -> None:
    """Drive `num_steps` decode steps; check the ReplaySSM kernel matches the
    baseline packed decode each step (and the checkpoint state at flushes).
    State follows `state_dtype`; the rings use the serving ring dtype.

    With `forced_flush_prob`, each row also flushes with that probability
    before its ring is full, as prefix caching forces on block completion."""
    device = "cuda"
    o_rtol, o_atol = _output_tolerances(act_dtype)
    s_rtol, s_atol = _state_tolerances(act_dtype, state_dtype)
    set_random_seed(seed)
    scale = head_k_dim**-0.5
    qkv_dim = 2 * (num_q_heads * head_k_dim) + num_v_heads * head_v_dim
    padded_batch = batch + n_pad
    num_state_slots = batch + n_pad + 1  # +1 reserves a null block at slot 0

    A_log = torch.randn(num_v_heads, device=device, dtype=act_dtype)
    dt_bias = torch.randn(num_v_heads, device=device, dtype=act_dtype)

    # Sparse state allocation: active rows map to a random permutation of slots
    # 1.., padding rows map to the null block, as the metadata builder pads.
    state_indices = (torch.randperm(num_state_slots - 1, device=device)[:batch] + 1).to(
        torch.int32
    )
    ssm_state_indices = torch.cat(
        [
            state_indices,
            torch.full((n_pad,), NULL_BLOCK_ID, dtype=torch.int32, device=device),
        ]
    )
    unused = torch.ones(num_state_slots, dtype=torch.bool, device=device)
    unused[state_indices] = False

    state0 = torch.randn(
        num_state_slots,
        num_v_heads,
        head_v_dim,
        head_k_dim,
        device=device,
        dtype=state_dtype,
    )
    state_packed = state0.clone()
    state_cached = state0.clone()
    state_before = state0.clone()

    cache_dtype = MambaStateDtypeCalculator.gdn_replay_dtypes(state_dtype)[0]
    d_cache = torch.zeros(
        num_state_slots,
        num_v_heads,
        max_cache_len,
        head_v_dim,
        device=device,
        dtype=cache_dtype,
    )
    k_cache = torch.zeros(
        num_state_slots,
        num_q_heads,
        max_cache_len,
        head_k_dim,
        device=device,
        dtype=cache_dtype,
    )
    g_cache = torch.zeros(
        num_state_slots, num_v_heads, max_cache_len, device=device, dtype=torch.float32
    )

    write_pos = torch.zeros(padded_batch, device=device, dtype=torch.int32)
    for _ in range(num_steps):
        if strided:
            proj = torch.randn(
                padded_batch, qkv_dim + 64, device=device, dtype=act_dtype
            )
            mixed_qkv = proj[:, :qkv_dim]
        else:
            mixed_qkv = torch.randn(
                padded_batch, qkv_dim, device=device, dtype=act_dtype
            )
        a = torch.randn(padded_batch, num_v_heads, device=device, dtype=act_dtype)
        b = torch.randn(padded_batch, num_v_heads, device=device, dtype=act_dtype)
        forced = torch.rand(padded_batch, device=device) < forced_flush_prob
        is_flush = ((write_pos == max_cache_len - 1) | forced).to(torch.int8)

        out_packed = torch.empty(
            padded_batch, 1, num_v_heads, head_v_dim, device=device, dtype=act_dtype
        )
        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=state_packed,
            out=out_packed,
            ssm_state_indices=ssm_state_indices,
            use_qk_l2norm_in_kernel=True,
        )

        out_cached = torch.empty(
            padded_batch, 1, num_v_heads, head_v_dim, device=device, dtype=act_dtype
        )
        fused_recurrent_gated_delta_rule_replayssm(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=state_cached,
            d_cache=d_cache,
            k_cache=k_cache,
            g_cache=g_cache,
            out=out_cached,
            ssm_state_indices=ssm_state_indices,
            ring_indices=ssm_state_indices,
            write_pos=write_pos,
            is_flush=is_flush,
            use_qk_l2norm_in_kernel=True,
        )

        torch.testing.assert_close(
            out_cached[:batch], out_packed[:batch], rtol=o_rtol, atol=o_atol
        )
        flushed = state_indices[is_flush[:batch].bool()]
        torch.testing.assert_close(
            state_cached[flushed], state_packed[flushed], rtol=s_rtol, atol=s_atol
        )
        write_pos = torch.where(is_flush.bool(), 0, write_pos + 1)

    # Padding / unused state slots are never written.
    assert torch.equal(state_cached[unused], state_before[unused])


# State/activation precisions. fp32 state is the default; bf16/fp16 are the
# reduced-footprint configs. fp16 appears as an activation dtype (sfp16_afp16,
# s32_afp16) and as a state dtype under bf16 activations (sfp16_a16): fp16 has a
# finer mantissa than bf16 at the same 2 bytes, so it is a more accurate state at
# no extra footprint. We skip fp16 state under fp32 activations.
_PRECISIONS = [
    pytest.param((torch.float32, torch.float32), id="s32_a32"),
    pytest.param((torch.float32, torch.bfloat16), id="s32_a16"),
    pytest.param((torch.bfloat16, torch.bfloat16), id="s16_a16"),
    pytest.param((torch.float32, torch.float16), id="s32_afp16"),
    pytest.param((torch.float16, torch.float16), id="sfp16_afp16"),
    pytest.param((torch.float16, torch.bfloat16), id="sfp16_a16"),
]
_GEOMETRIES = [
    # (num_q_heads, num_v_heads, head_k_dim, head_v_dim)
    pytest.param((2, 4, 64, 64), id="small"),
    pytest.param((16, 32, 128, 128), id="qwen4b"),
    pytest.param((16, 64, 128, 128), id="qwen122b"),
    # Qwen4Exp: three value heads per key head.
    pytest.param((16, 48, 128, 128), id="qwen4exp"),
]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Need CUDA device")
@pytest.mark.parametrize("precision", _PRECISIONS)
@pytest.mark.parametrize("geometry", _GEOMETRIES)
@pytest.mark.parametrize("max_cache_len", [4, 16])
@pytest.mark.parametrize("strided", [False, True])
def test_replayssm_standard_decode_gdn_matches_packed(
    precision: tuple[torch.dtype, torch.dtype],
    geometry: tuple[int, int, int, int],
    max_cache_len: int,
    strided: bool,
):
    state_dtype, act_dtype = precision
    num_q_heads, num_v_heads, head_k_dim, head_v_dim = geometry
    _run_gdn_standard_decode(
        state_dtype=state_dtype,
        act_dtype=act_dtype,
        batch=4,
        num_q_heads=num_q_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        max_cache_len=max_cache_len,
        num_steps=2 * max_cache_len + 1,
        n_pad=2,
        strided=strided,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Need CUDA device")
@pytest.mark.parametrize("precision", _PRECISIONS)
@pytest.mark.parametrize("geometry", _GEOMETRIES[1:])
def test_replayssm_standard_decode_gdn_forced_flush(
    precision: tuple[torch.dtype, torch.dtype],
    geometry: tuple[int, int, int, int],
):
    """Prefix caching flushes a partly filled ring on block completion."""
    state_dtype, act_dtype = precision
    num_q_heads, num_v_heads, head_k_dim, head_v_dim = geometry
    _run_gdn_standard_decode(
        state_dtype=state_dtype,
        act_dtype=act_dtype,
        batch=8,
        num_q_heads=num_q_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        max_cache_len=16,
        num_steps=40,
        n_pad=2,
        forced_flush_prob=0.2,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Need CUDA device")
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tier", range(4))
def test_replayssm_standard_decode_gdn_batch_tiers(tier: int, state_dtype: torch.dtype):
    """The launch config is picked by decode rows x value heads, per GPU family
    and ring width; run the smallest batch of each tier at the Qwen3.5-4B
    shape."""
    num_v_heads = 32
    tiers = GDN_DECODE_TIERS[(_is_blackwell(), state_dtype == torch.float32)]
    if tier >= len(tiers):
        pytest.skip(f"only {len(tiers)} tiers")
    lower = tiers[tier - 1][0] if tier else 0
    assert lower is not None
    batch = lower // num_v_heads + 1
    _run_gdn_standard_decode(
        state_dtype=state_dtype,
        act_dtype=torch.bfloat16,
        batch=batch,
        num_q_heads=16,
        num_v_heads=num_v_heads,
        head_k_dim=128,
        head_v_dim=128,
        max_cache_len=16,
        num_steps=17,
        n_pad=0,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Need CUDA device")
@pytest.mark.parametrize("precision", _PRECISIONS)
def test_replayssm_standard_decode_gdn_per_row_write_pos(
    precision: tuple[torch.dtype, torch.dtype],
):
    # Each row is built up to a different prefix length, so when the batch runs
    # together the rows sit at different ring positions. This validates that the
    # kernel reads a per-row write_pos (independent cache cursors per sequence --
    # the continuous-batching case the main test's uniform write_pos misses).
    state_dtype, act_dtype = precision
    device = "cuda"
    o_rtol, o_atol = _output_tolerances(act_dtype)
    set_random_seed(1)

    batch = 4
    num_q_heads, num_v_heads, head_k_dim, head_v_dim = 2, 4, 64, 64
    max_cache_len = 4
    num_state_slots = 7
    scale = head_k_dim**-0.5
    qkv_dim = 2 * (num_q_heads * head_k_dim) + num_v_heads * head_v_dim

    A_log = torch.randn(num_v_heads, device=device, dtype=act_dtype)
    dt_bias = torch.randn(num_v_heads, device=device, dtype=act_dtype)
    ssm_state_indices = torch.tensor([4, 2, 6, 1], device=device, dtype=torch.int32)
    prefix_lens = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.int32)

    state0 = torch.randn(
        num_state_slots,
        num_v_heads,
        head_v_dim,
        head_k_dim,
        device=device,
        dtype=state_dtype,
    )
    state_packed = state0.clone()
    state_cached = state0.clone()
    cache_dtype = MambaStateDtypeCalculator.gdn_replay_dtypes(state_dtype)[0]
    d_cache = torch.zeros(
        num_state_slots,
        num_v_heads,
        max_cache_len,
        head_v_dim,
        device=device,
        dtype=cache_dtype,
    )
    k_cache = torch.zeros(
        num_state_slots,
        num_q_heads,
        max_cache_len,
        head_k_dim,
        device=device,
        dtype=cache_dtype,
    )
    g_cache = torch.zeros(
        num_state_slots, num_v_heads, max_cache_len, device=device, dtype=torch.float32
    )

    def decode_step(mixed_qkv, a, b, idx, write_pos):
        is_flush = (write_pos == max_cache_len - 1).to(torch.int8)
        out_p = torch.empty(
            mixed_qkv.shape[0],
            1,
            num_v_heads,
            head_v_dim,
            device=device,
            dtype=act_dtype,
        )
        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=state_packed,
            out=out_p,
            ssm_state_indices=idx,
            use_qk_l2norm_in_kernel=True,
        )
        out_c = torch.empty_like(out_p)
        fused_recurrent_gated_delta_rule_replayssm(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=state_cached,
            d_cache=d_cache,
            k_cache=k_cache,
            g_cache=g_cache,
            out=out_c,
            ssm_state_indices=idx,
            ring_indices=idx,
            write_pos=write_pos,
            is_flush=is_flush,
            use_qk_l2norm_in_kernel=True,
        )
        return out_p, out_c

    # Build each row up independently to its prefix length.
    for row, prefix_len in enumerate(prefix_lens.tolist()):
        idx = ssm_state_indices[row : row + 1]
        for s in range(prefix_len):
            mixed_qkv = torch.randn(1, qkv_dim, device=device, dtype=act_dtype)
            a = torch.randn(1, num_v_heads, device=device, dtype=act_dtype)
            b = torch.randn(1, num_v_heads, device=device, dtype=act_dtype)
            decode_step(
                mixed_qkv,
                a,
                b,
                idx,
                torch.tensor([s], device=device, dtype=torch.int32),
            )

    # Run the whole batch with per-row write_pos = prefix_lens.
    mixed_qkv = torch.randn(batch, qkv_dim, device=device, dtype=act_dtype)
    a = torch.randn(batch, num_v_heads, device=device, dtype=act_dtype)
    b = torch.randn(batch, num_v_heads, device=device, dtype=act_dtype)
    out_packed, out_cached = decode_step(
        mixed_qkv, a, b, ssm_state_indices, prefix_lens
    )
    torch.testing.assert_close(out_cached, out_packed, rtol=o_rtol, atol=o_atol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Need CUDA device")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("align_block_size", [0, 128])
def test_gdn_request_slots_follow_decode_reordering(dtype, align_block_size):
    from vllm.model_executor.layers.mamba.ops.gdn_replayssm import (
        reset_gdn_replay_cursors,
    )
    from vllm.model_executor.layers.mamba.ops.ssu_dispatch import plan_replayssm_decode
    from vllm.platforms import current_platform

    set_random_seed(42)
    device = current_platform.device_type
    pages = torch.tensor([5, 2, 0, 0], device=device, dtype=torch.int32)
    requests = torch.tensor([0, 2, 1, -1], device=device)
    order = [5, 0, 2]
    state = torch.randn(6, 1, 32, 32, device=device, dtype=dtype)
    detached = state.clone()
    rings = [
        torch.randn(6, 1, 4, 32, device=device, dtype=dtype),
        torch.randn(6, 1, 4, 32, device=device, dtype=dtype),
        torch.randn(6, 1, 4, device=device),
        torch.zeros(6, 2, device=device, dtype=torch.int32),
    ]
    for ring, stale in zip(rings[:3], (torch.nan, torch.inf, -torch.inf), strict=True):
        ring[5].fill_(stale)
    local = [t[order] for t in rings]
    cursors = local[-1][:, 0]
    cursors.fill_(3)
    reset_gdn_replay_cursors[(4,)](cursors, pages, requests, 1, cursors.stride(0))
    assert cursors.tolist() == [0, 3, 0]
    for step in range(12):
        if step % 2:
            pages, requests = pages.flip(0), requests.flip(0)
        qkv = torch.randn(4, 96, device=device, dtype=torch.bfloat16)
        gate = torch.randn(4, 1, device=device, dtype=torch.bfloat16)
        bias = torch.zeros(1, device=device)
        seq_lens = torch.full_like(pages, 126 + step) if align_block_size else None
        outputs = []
        for pool, cache, indices in (
            (state, rings, pages),
            (detached, local, requests),
        ):
            # A filtered request must be skipped even with a non-null page.
            slots = torch.where(indices < 0, 1, pages)
            pos = torch.empty_like(pages)
            flush = torch.empty_like(pages, dtype=torch.int8)
            plan_replayssm_decode(
                cache[-1][:, 0],
                slots,
                pos,
                flush,
                4,
                seq_lens=seq_lens,
                align_block_size=align_block_size,
                ring_indices=indices,
            )
            out = qkv.new_empty(4, 1, 1, 32)
            fused_recurrent_gated_delta_rule_replayssm(
                qkv,
                gate,
                gate,
                bias,
                bias,
                32**-0.5,
                pool,
                *cache[:3],
                out,
                slots,
                pos,
                flush,
                use_qk_l2norm_in_kernel=True,
                ring_indices=indices,
            )
            outputs.append(out)
        assert outputs[0].equal(outputs[1]) and outputs[1].isfinite().all()
        assert detached.equal(state)
        # At token 128 the aligned run flushes early and restarts its ring.
        cursor = (step - 2 if align_block_size and step >= 2 else step + 1) % 4
        assert cursors.tolist() == [cursor, 3, cursor]
        for a, b in zip(rings[:3], local[:3], strict=True):
            assert a[order].view(torch.uint8).equal(b.view(torch.uint8))
