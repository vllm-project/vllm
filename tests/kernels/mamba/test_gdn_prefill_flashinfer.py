# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm import envs
from vllm.platforms import current_platform

if current_platform.is_rocm():
    pytest.skip(
        reason="FlashInfer GDN prefill is not supported on ROCm.",
        allow_module_level=True,
    )

import flashinfer.gdn_prefill  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as gdn_attn_mod  # noqa: E402
from vllm.model_executor.layers.mamba.checkpoint import (  # noqa: E402
    MambaPrefillCheckpointExporter,
    MambaPrefillCheckpointMetadata,
)
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (  # noqa: E402
    QwenGatedDeltaNetAttention,
    _should_use_flashinfer_sm8x_cp,
    _should_warmup_flashinfer_sm8x_cp,
    fi_chunk_gated_delta_rule,
)
from vllm.v1.attention.backends.gdn_attn import (  # noqa: E402
    GDNFlashInferCheckpointPlan,
    plan_flashinfer_checkpoints,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID  # noqa: E402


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


@pytest.mark.parametrize(
    (
        "num_seqs",
        "num_tokens",
        "num_heads",
        "num_sms",
        "dtype",
        "has_checkpoint_slots",
        "batch_invariant",
        "expected",
    ),
    [
        # RTX 4090 (128 SMs): H=16 single-seq >= 4096 enables CP.
        (1, 4096, 16, 128, torch.bfloat16, False, False, True),
        (1, 8192, 16, 128, torch.float16, False, False, True),
        # Reject below cutoff, multi-seq, too many heads, slots, dtype, or invariance.
        (1, 4095, 16, 128, torch.bfloat16, False, False, False),
        (2, 8192, 8, 128, torch.bfloat16, False, False, False),
        (1, 8192, 32, 128, torch.bfloat16, False, False, False),
        (1, 8192, 16, 128, torch.bfloat16, True, False, False),
        (1, 8192, 16, 128, torch.float32, False, False, False),
        (1, 8192, 16, 128, torch.bfloat16, False, True, False),
        # RTX 3090 (82 SMs) and A100 (108 SMs): H=8 passes, H=16 stays on regular route.
        (1, 4096, 8, 82, torch.bfloat16, False, False, True),
        (1, 8192, 16, 82, torch.bfloat16, False, False, False),
        (1, 4096, 8, 108, torch.bfloat16, False, False, True),
        (1, 8192, 16, 108, torch.bfloat16, False, False, False),
        # L40S (142 SMs): H=16 passes.
        (1, 4096, 16, 142, torch.bfloat16, False, False, True),
    ],
)
def test_should_use_flashinfer_sm8x_cp(
    monkeypatch,
    num_seqs,
    num_tokens,
    num_heads,
    num_sms,
    dtype,
    has_checkpoint_slots,
    batch_invariant,
    expected,
):
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", batch_invariant)
    assert (
        _should_use_flashinfer_sm8x_cp(
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            num_heads=num_heads,
            num_sms=num_sms,
            dtype=dtype,
            has_checkpoint_slots=has_checkpoint_slots,
        )
        is expected
    )


@pytest.mark.parametrize(
    (
        "num_heads",
        "num_sms",
        "dtype",
        "max_num_batched_tokens",
        "max_model_len",
        "batch_invariant",
        "expected",
    ),
    [
        (16, 128, torch.bfloat16, 8192, 16384, False, True),
        (16, 128, torch.bfloat16, 4096, 4096, False, True),
        (16, 128, torch.bfloat16, None, None, False, True),
        (16, 128, torch.bfloat16, 2048, 16384, False, False),
        (16, 128, torch.bfloat16, 8192, 2048, False, False),
        (32, 128, torch.bfloat16, 8192, 16384, False, False),
        (16, 82, torch.bfloat16, 8192, 16384, False, False),
        (8, 82, torch.bfloat16, 8192, 16384, False, True),
        (16, 128, torch.float32, 8192, 16384, False, False),
        (16, 128, torch.bfloat16, 8192, 16384, True, False),
    ],
)
def test_should_warmup_flashinfer_sm8x_cp(
    monkeypatch,
    num_heads,
    num_sms,
    dtype,
    max_num_batched_tokens,
    max_model_len,
    batch_invariant,
    expected,
):
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", batch_invariant)
    assert (
        _should_warmup_flashinfer_sm8x_cp(
            num_heads=num_heads,
            num_sms=num_sms,
            dtype=dtype,
            max_num_batched_tokens=max_num_batched_tokens,
            max_model_len=max_model_len,
        )
        is expected
    )


@pytest.mark.parametrize(
    (
        "is_sm8x",
        "num_sms",
        "num_heads",
        "cu_seqlens_list",
        "has_slots",
        "expected_use_cp",
        "expected_write_indices",
    ),
    [
        # SM8x single-seq >= 4096 with 8 * H <= SMs -> explicit use_cp=True.
        (True, 128, 16, [0, 4096], False, True, False),
        # SM8x multi-seq -> regular path even when total tokens >= 8192.
        (True, 128, 8, [0, 4096, 8192], False, False, True),
        # SM8x checkpoint slots -> regular path.
        (True, 128, 16, [0, 4096], True, False, True),
        # SM8x 8 * H > SMs -> regular path.
        (True, 128, 32, [0, 8192], False, False, True),
        # Non-SM8x (e.g. SM90) keeps use_cp="auto" at >= 8192 tokens.
        (False, 132, 16, [0, 8192], False, "auto", False),
    ],
)
def test_forward_flashinfer_prefill_sm8x_cp_routing(
    monkeypatch,
    is_sm8x,
    num_sms,
    num_heads,
    cu_seqlens_list,
    has_slots,
    expected_use_cp,
    expected_write_indices,
):
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(
        current_platform,
        "is_device_capability_family",
        lambda major: is_sm8x and major == 80,
    )
    monkeypatch.setattr(
        current_platform, "num_compute_units", lambda _idx=None: num_sms
    )

    captured: dict[str, object] = {}

    def fake_fi_rule(**kwargs):
        captured.update(kwargs)
        if kwargs["use_cp"] is not False:
            # Simulate a dummy row writing NaN into the null block on CP.
            kwargs["initial_state"][NULL_BLOCK_ID].fill_(float("nan"))
        return kwargs["q"], None

    monkeypatch.setattr(gdn_attn_mod, "fi_chunk_gated_delta_rule", fake_fi_rule)

    total_tokens = cu_seqlens_list[-1]
    num_seqs = len(cu_seqlens_list) - 1
    q = torch.zeros(1, total_tokens, 4, 128, dtype=torch.bfloat16)
    k = torch.zeros(1, total_tokens, 4, 128, dtype=torch.bfloat16)
    v = torch.zeros(1, total_tokens, num_heads, 128, dtype=torch.bfloat16)
    g = torch.ones(1, total_tokens, num_heads, dtype=torch.float32)
    beta = torch.ones(1, total_tokens, num_heads, dtype=torch.float32)
    ssm_state = torch.ones(num_seqs + 2, num_heads, 128, 128, dtype=torch.float32)
    state_indices = torch.arange(1, num_seqs + 1, dtype=torch.int32)
    has_initial_state = torch.zeros(num_seqs, dtype=torch.bool)
    cu_seqlens = torch.tensor(cu_seqlens_list, dtype=torch.int32)

    plan = None
    if has_slots:
        plan = GDNFlashInferCheckpointPlan(
            every_n_tokens=576,
            num_checkpoints=1,
            cu_starts=torch.tensor([0, 2], dtype=torch.int64),
            rows=torch.tensor([0], dtype=torch.int64),
            slots=torch.tensor([0, -1], dtype=torch.int64),
        )
        fake_ws = SimpleNamespace(
            get_simultaneous=lambda _spec: (
                torch.zeros(2, num_heads, 128, 128, dtype=torch.float32),
            )
        )
        monkeypatch.setattr(gdn_attn_mod, "current_workspace_manager", lambda: fake_ws)

    attn_metadata = SimpleNamespace(
        prefill_has_initial_state=has_initial_state,
        prefill_state_indices=state_indices,
        flashinfer_checkpoint_plan=plan,
        prefill_query_start_loc=cu_seqlens,
        num_prefill_tokens=total_tokens,
        num_prefills=num_seqs,
        checkpoint=object() if has_slots else None,
        non_spec_query_start_loc=cu_seqlens,
    )
    dummy_layer = SimpleNamespace(
        _checkpoint_buffer_spec=None,
        _checkpoint_exporter=SimpleNamespace(export=lambda *a, **kw: None),
    )

    QwenGatedDeltaNetAttention._forward_flashinfer_prefill(
        dummy_layer,
        q,
        k,
        v,
        g,
        beta,
        attn_metadata,
        ssm_state=ssm_state,
        conv_state=torch.zeros(1),
        conv_input=torch.zeros(1),
        output=None,
    )

    assert captured["use_cp"] == expected_use_cp
    assert (captured["output_state_indices"] is not None) is expected_write_indices
    if expected_use_cp is not False:
        # Fresh prefill slot was zeroed before CP, and null block is cleared after CP.
        assert torch.all(ssm_state[state_indices] == 0)
        assert torch.all(ssm_state[NULL_BLOCK_ID] == 0)
    else:
        # Regular path uses read row -1 instead of zeroing ssm_state, and leaves
        # the null block untouched.
        assert torch.all(ssm_state[state_indices] == 1)
        assert torch.all(ssm_state[NULL_BLOCK_ID] == 1)
        read_indices = captured["state_indices"]
        assert isinstance(read_indices, torch.Tensor)
        assert torch.all(read_indices == -1)


@pytest.mark.parametrize(
    (
        "is_sm8x",
        "num_heads",
        "num_sms",
        "max_batched",
        "exports_checkpoints",
        "expected_calls",
    ),
    [
        # SM8x CP-eligible without checkpoints: explicit CP + regular with write rows.
        (
            True,
            16,
            128,
            8192,
            False,
            [(True, False, False, False), (False, True, False, False)],
        ),
        # SM8x CP-eligible with checkpoints: CP skips slotted checkpoints.
        (
            True,
            16,
            128,
            8192,
            True,
            [
                (True, False, False, False),
                (True, False, True, False),
                (False, True, False, False),
                (False, True, True, False),
                (False, True, True, True),
            ],
        ),
        # SM8x H=32 (8 * H > SMs): skip CP warmup entirely.
        (True, 32, 128, 8192, False, [(False, True, False, False)]),
        # SM8x max_num_batched_tokens < 4096: skip CP warmup entirely.
        (
            True,
            16,
            128,
            2048,
            True,
            [
                (False, True, False, False),
                (False, True, True, False),
                (False, True, True, True),
            ],
        ),
        # Non-SM8x keeps the original ("auto", None), (False, None), (False, indices).
        (
            False,
            16,
            132,
            8192,
            False,
            [
                ("auto", False, False, False),
                (False, False, False, False),
                (False, True, False, False),
            ],
        ),
    ],
)
def test_warmup_flashinfer_prefill_variants_sm8x_gating(
    monkeypatch,
    is_sm8x,
    num_heads,
    num_sms,
    max_batched,
    exports_checkpoints,
    expected_calls,
):
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(
        current_platform,
        "is_device_capability_family",
        lambda major: is_sm8x and major == 80,
    )
    monkeypatch.setattr(
        current_platform, "num_compute_units", lambda _idx=None: num_sms
    )

    calls: list[tuple[object, bool, bool, bool]] = []

    def fake_fi_rule(**kwargs):
        calls.append(
            (
                kwargs["use_cp"],
                kwargs["output_state_indices"] is not None,
                kwargs["state_checkpoints"] is not None,
                kwargs["checkpoint_state_indices"] is not None,
            )
        )
        return kwargs["q"], None

    monkeypatch.setattr(gdn_attn_mod, "fi_chunk_gated_delta_rule", fake_fi_rule)
    if exports_checkpoints:
        fake_ws = SimpleNamespace(
            get_simultaneous=lambda _spec: (
                torch.zeros(1, num_heads, 128, 128, dtype=torch.float32),
            )
        )
        monkeypatch.setattr(gdn_attn_mod, "current_workspace_manager", lambda: fake_ws)

    q = torch.zeros(1, 64, 4, 128, dtype=torch.bfloat16)
    k = torch.zeros(1, 64, 4, 128, dtype=torch.bfloat16)
    v = torch.zeros(1, 64, num_heads, 128, dtype=torch.bfloat16)
    g = torch.zeros(1, 64, num_heads, dtype=torch.float32)
    beta = torch.ones(1, 64, num_heads, dtype=torch.float32)
    state = torch.zeros(1, num_heads, 128, 128, dtype=torch.float32)

    dummy_layer = SimpleNamespace(
        _exports_checkpoints=exports_checkpoints,
        _checkpoint_buffer_spec=None,
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_batched_tokens=max_batched),
            model_config=SimpleNamespace(max_model_len=16384),
        ),
    )

    QwenGatedDeltaNetAttention._warmup_flashinfer_prefill_variants(
        dummy_layer, q, k, v, g, beta, state
    )

    assert calls == expected_calls
