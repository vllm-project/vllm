# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The XPU KDA wrappers must match the recurrence of the Triton functions
they replace, and fall back to Triton for inputs the SYCL ops do not cover
(except a bounded-gate prefill, which raises). Routing without the SYCL ops is
covered by test_xpu_kda_dispatch.py.
The reference transcribes the Triton kernels' per-token math in PyTorch,
because the Triton bounded-gate chunk kernel does not run on XPU."""

import importlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tests.models.kimi_k3.xpu_kda_utils import (
    KDA_INTERFACE,
    KDA_OPS,
    require_kda_ops,
    skip_unless,
)
from vllm.platforms import current_platform

H, D = 4, 128
DTYPE = torch.bfloat16
DEVICE = current_platform.device_type


def _xpu_kda():
    """The wrapper module, skipping (failing with VLLM_XPU_KDA_REQUIRE_OPS=1)
    unless the SYCL ops are present."""
    require_kda_ops()
    from vllm.models.kimi_k3.xpu.ops import kda

    return kda


def test_sycl_kda_ops_registered():
    """Under VLLM_XPU_KDA_REQUIRE_OPS=1 this fails rather than skips, so the
    SYCL tests below cannot pass by skipping."""
    require_kda_ops()
    assert importlib.import_module(KDA_INTERFACE) is not None
    for op in KDA_OPS:
        assert hasattr(torch.ops._xpu_C, op), op
    kda = _xpu_kda()
    assert kda.xpu_kda_prefill_available() and kda.xpu_kda_recurrent_available()


@pytest.fixture
def no_fallback(monkeypatch):
    """Fail if a wrapper falls back to Triton."""
    xpu_kda = _xpu_kda()

    def fail():
        raise AssertionError("fell back to Triton")

    monkeypatch.setattr(xpu_kda, "_triton_kda", fail)
    return xpu_kda


@pytest.fixture
def triton_calls(monkeypatch):
    """Record Triton fallbacks instead of running them."""
    xpu_kda = _xpu_kda()
    calls: list[str] = []

    def entry(name):
        def run(*args, **kwargs):
            calls.append(name)

        return run

    names = (
        "chunk_kda_with_fused_gate",
        "fused_recurrent_kda",
        "fused_recurrent_kda_packed_decode",
    )
    module = SimpleNamespace(**{name: entry(name) for name in names})
    monkeypatch.setattr(xpu_kda, "_triton_kda", lambda: module)
    return xpu_kda, calls


def _gate_params() -> tuple[torch.Tensor, torch.Tensor]:
    A_log = torch.rand(H, device=DEVICE) * 2
    dt_bias = torch.randn(H * D, device=DEVICE) * 0.5
    return A_log, dt_bias


def _beta(num_tokens: int, strided: bool) -> torch.Tensor:
    if strided:
        # A bf16 view into a wider projection, like the model's beta.
        return torch.randn(1, num_tokens, H + 5, device=DEVICE, dtype=DTYPE)[..., :H]
    return torch.randn(1, num_tokens, H, device=DEVICE)


def _reference(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """KDA over one sequence: q/k/v/raw_g [T, H, D], raw_beta [T, H] and an
    fp32 state [H, V, K]. Returns the outputs and the state after each token."""
    q, k, v, g = (x.float() for x in (q, k, v, raw_g))
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * D**-0.5
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    a = A_log.exp()[:, None]
    g = g + dt_bias.view(H, D)
    gate = lower_bound * torch.sigmoid(a * g) if lower_bound else -a * F.softplus(g)
    beta = raw_beta.float().sigmoid()
    outs, states = [], []
    for t in range(q.shape[0]):
        state = state * gate[t].exp()[:, None, :]
        u = (v[t] - (state * k[t][:, None, :]).sum(-1)) * beta[t][:, None]
        state = state + u[:, :, None] * k[t][:, None, :]
        outs.append((state * q[t][:, None, :]).sum(-1))
        states.append(state)
    return torch.stack(outs), states


def _close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=2e-2)


def _cu_seqlens(seq_lens: list[int], dtype=torch.int32) -> torch.Tensor:
    starts = [0, *torch.tensor(seq_lens).cumsum(0).tolist()]
    return torch.tensor(starts, dtype=dtype, device=DEVICE)


# The long batch (average >= 128 tokens) takes the Xe2 chunked kernel; its
# second sequence saturates the gate, which the kernel hands back to the
# token-serial path on the device.
@pytest.mark.parametrize(
    "seq_lens,saturated", [([37, 100, 128], None), ([200, 300, 130], 1)]
)
@pytest.mark.parametrize("state_dtype", [torch.float32, DTYPE])
@pytest.mark.parametrize("lower_bound", [None, -5.0])
@pytest.mark.parametrize("strided", [False, True])
@torch.inference_mode()
def test_chunk_kda_with_fused_gate(
    no_fallback, seq_lens, saturated, state_dtype, lower_bound, strided
) -> None:
    torch.manual_seed(0)
    num_seqs, num_tokens = len(seq_lens), sum(seq_lens)
    cu_seqlens = _cu_seqlens(seq_lens)
    starts = cu_seqlens.tolist()
    # Strided Q/K/V are token-strided views of one packed projection.
    q, k, v = torch.randn(1, num_tokens, 3, H, D, device=DEVICE, dtype=DTYPE).unbind(2)
    if not strided:
        q, k, v = (x.contiguous() for x in (q, k, v))
    raw_g = torch.randn(1, num_tokens, H, D, device=DEVICE, dtype=DTYPE)
    if saturated is not None:
        raw_g[:, starts[saturated] : starts[saturated + 1]] = 8.0
    raw_beta = _beta(num_tokens, strided)
    A_log, dt_bias = _gate_params()
    initial_state = (0.1 * torch.randn(num_seqs, H, D, D, device=DEVICE)).to(
        state_dtype
    )
    offsets = [64 * (n % 2) for n in range(num_seqs)]
    checkpoint_state = torch.zeros_like(initial_state)

    out, final_state = no_fallback.chunk_kda_with_fused_gate(
        q=q,
        k=k,
        v=v,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        g_bias=dt_bias,
        lower_bound=lower_bound,
        initial_state=initial_state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=torch.tensor(offsets, dtype=torch.int32, device=DEVICE),
    )

    assert final_state is not None
    for n, (start, end) in enumerate(zip(starts, starts[1:])):
        tokens = slice(start, end)
        expected, states = _reference(
            initial_state[n].float(),
            q[0, tokens],
            k[0, tokens],
            v[0, tokens],
            raw_g[0, tokens],
            raw_beta[0, tokens],
            A_log,
            dt_bias,
            lower_bound,
        )
        _close(out[0, tokens], expected)
        _close(final_state[n], states[-1])
        if offsets[n]:
            _close(checkpoint_state[n], states[offsets[n] - 1])


def _state_pool(num_slots: int, state_dtype: torch.dtype) -> torch.Tensor:
    return (0.1 * torch.randn(num_slots, H, D, D, device=DEVICE)).to(state_dtype)


@pytest.mark.parametrize("state_dtype", [torch.float32, DTYPE])
@pytest.mark.parametrize("lower_bound", [None, -5.0])
@pytest.mark.parametrize("num_spec", [0, 2])
@torch.inference_mode()
def test_fused_recurrent_kda(no_fallback, state_dtype, lower_bound, num_spec) -> None:
    torch.manual_seed(0)
    num_seqs, seq_len = 5, 1 + num_spec
    num_tokens = num_seqs * seq_len
    cu_seqlens = torch.arange(
        0, num_tokens + 1, seq_len, dtype=torch.int32, device=DEVICE
    )
    # Slot 0 and negative slots are padding: zero output, no state update.
    slots = (torch.randperm(32, device=DEVICE)[:num_tokens] + 1).to(torch.int32)
    if not num_spec:
        slots[1], slots[3] = 0, -1
    state_indices = slots.view(num_seqs, seq_len) if num_spec else slots
    num_accepted_tokens = (
        torch.randint(1, seq_len + 1, (num_seqs,), dtype=torch.int32, device=DEVICE)
        if num_spec
        else None
    )
    q, k, v = torch.randn(3, 1, num_tokens, H, D, device=DEVICE, dtype=DTYPE)
    raw_g = torch.randn(1, num_tokens, H, D, device=DEVICE, dtype=DTYPE)
    raw_beta = _beta(num_tokens, strided=True)
    A_log, dt_bias = _gate_params()
    pool = _state_pool(40, state_dtype)
    initial_pool = pool.clone()

    out, _ = no_fallback.fused_recurrent_kda(
        q=q,
        k=k,
        v=v,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        initial_state=pool,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=state_indices,
        num_accepted_tokens=num_accepted_tokens,
    )

    indices = state_indices.view(num_seqs, seq_len).tolist()
    accepted = num_accepted_tokens.tolist() if num_spec else [1] * num_seqs
    for n in range(num_seqs):
        tokens = slice(n * seq_len, (n + 1) * seq_len)
        # Spec decode resumes from the last accepted token's slot and stores
        # the state after each token in that token's slot.
        read = indices[n][accepted[n] - 1]
        if read <= 0:
            assert not out[0, tokens].any()
            continue
        expected, states = _reference(
            initial_pool[read].float(),
            q[0, tokens],
            k[0, tokens],
            v[0, tokens],
            raw_g[0, tokens],
            raw_beta[0, tokens],
            A_log,
            dt_bias,
            lower_bound,
        )
        _close(out[0, tokens], expected)
        for slot, state in zip(indices[n], states):
            _close(pool[slot], state)
    torch.testing.assert_close(pool[0], initial_pool[0], atol=0, rtol=0)


@pytest.mark.parametrize("lower_bound", [None, -5.0])
@torch.inference_mode()
def test_fused_recurrent_kda_packed_decode(no_fallback, lower_bound) -> None:
    torch.manual_seed(0)
    num_tokens = 6
    # Post-conv QKV is a row-strided view of a wider buffer.
    mixed_qkv = torch.randn(num_tokens, 3 * H * D + 64, device=DEVICE, dtype=DTYPE)[
        :, : 3 * H * D
    ]
    raw_g = torch.randn(1, num_tokens, H, D, device=DEVICE, dtype=DTYPE)
    raw_beta = _beta(num_tokens, strided=True)
    A_log, dt_bias = _gate_params()
    slots = (torch.randperm(16, device=DEVICE)[:num_tokens] + 1).to(torch.int32)
    pool = _state_pool(20, torch.float32)
    initial_pool = pool.clone()

    out, _ = no_fallback.fused_recurrent_kda_packed_decode(
        mixed_qkv=mixed_qkv,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        initial_state=pool,
        state_indices=slots,
    )

    q, k, v = mixed_qkv.unflatten(-1, (3, H, D)).unbind(1)
    for t, slot in enumerate(slots.tolist()):
        expected, states = _reference(
            initial_pool[slot],
            q[t : t + 1],
            k[t : t + 1],
            v[t : t + 1],
            raw_g[0, t : t + 1],
            raw_beta[0, t : t + 1],
            A_log,
            dt_bias,
            lower_bound,
        )
        _close(out[0, t], expected[0])
        _close(pool[slot], states[0])


@torch.inference_mode()
def test_int64_metadata_matches_int32(no_fallback) -> None:
    """int64 index tensors are normalized, not rejected."""
    torch.manual_seed(0)
    seq_lens = [3, 3]
    num_tokens = sum(seq_lens)
    q, k, v = torch.randn(3, 1, num_tokens, H, D, device=DEVICE, dtype=DTYPE)
    raw_g = torch.randn(1, num_tokens, H, D, device=DEVICE, dtype=DTYPE)
    raw_beta = _beta(num_tokens, strided=False)
    A_log, dt_bias = _gate_params()
    pool = _state_pool(8, torch.float32)
    state_indices = torch.tensor([[1, 2, 3], [4, 5, 6]], device=DEVICE)
    num_accepted_tokens = torch.tensor([2, 3], device=DEVICE)

    results = []
    for dtype in (torch.int32, torch.int64):
        prefill, _ = no_fallback.chunk_kda_with_fused_gate(
            q, k, v, raw_g, raw_beta, A_log, dt_bias,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=_cu_seqlens(seq_lens, dtype),
        )  # fmt: skip
        state = pool.clone()
        spec, _ = no_fallback.fused_recurrent_kda(
            q, k, v, raw_g, raw_beta, A_log, dt_bias, None, state,
            _cu_seqlens(seq_lens, dtype),
            state_indices.to(dtype),
            num_accepted_tokens.to(dtype),
        )  # fmt: skip
        results.append((prefill, spec, state))
    for actual, expected in zip(*results):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@torch.inference_mode()
def test_unsupported_inputs_fall_back_to_triton(monkeypatch) -> None:
    """Non-square heads (K != V) run on Triton instead of failing."""
    xpu_kda = _xpu_kda()
    from vllm.models.kimi_k3.nvidia.ops.third_party import kda as triton_kda

    calls = []

    def counted(fn):
        def wrapper(*args, **kwargs):
            calls.append(fn.__name__)
            return fn(*args, **kwargs)

        return wrapper

    monkeypatch.setattr(
        xpu_kda,
        "_triton_kda",
        lambda: SimpleNamespace(
            chunk_kda_with_fused_gate=counted(triton_kda.chunk_kda_with_fused_gate),
            fused_recurrent_kda=counted(triton_kda.fused_recurrent_kda),
        ),
    )
    torch.manual_seed(0)
    num_tokens, V = 4, D // 2
    # Triton needs one token stride for Q/K/V: views of a packed projection.
    qkv = torch.randn(1, num_tokens, H * (2 * D + V), device=DEVICE, dtype=DTYPE)
    q, k, v = (
        x.unflatten(-1, (H, -1)) for x in qkv.split([H * D, H * D, H * V], dim=-1)
    )
    raw_g = torch.randn(1, num_tokens, H, D, device=DEVICE, dtype=DTYPE)
    raw_beta = _beta(num_tokens, strided=False)
    A_log, dt_bias = _gate_params()
    cu_seqlens = _cu_seqlens([num_tokens])
    xpu_kda.chunk_kda_with_fused_gate(
        q, k, v.clone(), raw_g, raw_beta, A_log, dt_bias, cu_seqlens=cu_seqlens
    )
    pool = torch.zeros(4, H, V, D, device=DEVICE)
    xpu_kda.fused_recurrent_kda(
        q, k, v, raw_g, raw_beta, A_log, dt_bias, None, pool,
        _cu_seqlens([1] * num_tokens),
        torch.arange(num_tokens, device=DEVICE, dtype=torch.int32),
    )  # fmt: skip
    assert calls == ["chunk_kda_with_fused_gate", "fused_recurrent_kda"]


def _non_square_prefill_args(V: int) -> tuple[tuple, dict]:
    num_tokens = 4
    qkv = torch.randn(1, num_tokens, H * (2 * D + V), device=DEVICE, dtype=DTYPE)
    q, k, v = (
        x.unflatten(-1, (H, -1)) for x in qkv.split([H * D, H * D, H * V], dim=-1)
    )
    raw_g = torch.randn(1, num_tokens, H, D, device=DEVICE, dtype=DTYPE)
    A_log, dt_bias = _gate_params()
    args = (q, k, v, raw_g, _beta(num_tokens, strided=False), A_log, dt_bias)
    return args, dict(cu_seqlens=_cu_seqlens([num_tokens]))


@torch.inference_mode()
def test_bounded_gate_prefill_never_runs_triton(triton_calls) -> None:
    """With the SYCL op present, a bounded-gate prefill it does not cover
    (K=128, V=64) raises instead of running the Triton bounded-gate chunk
    prefill, which does not run on XPU."""
    xpu_kda, calls = triton_calls
    args, kwargs = _non_square_prefill_args(V=D // 2)
    with pytest.raises(RuntimeError, match="non-square heads") as e:
        xpu_kda.chunk_kda_with_fused_gate(*args, lower_bound=-5.0, **kwargs)
    assert "lower_bound=-5.0" in str(e.value)
    assert "v=[1, 4, 4, 64] torch.bfloat16" in str(e.value)
    assert not calls


@torch.inference_mode()
def test_sycl_backend_does_not_fall_back(triton_calls) -> None:
    xpu_kda, calls = triton_calls
    ops = xpu_kda.get_kda_ops("sycl")
    args, kwargs = _non_square_prefill_args(V=D // 2)
    with pytest.raises(RuntimeError, match="backend 'sycl' does not fall back"):
        ops.chunk_kda_with_fused_gate(*args, **kwargs)
    assert not calls


@torch.inference_mode()
def test_rejected_inputs_reach_triton_untouched(triton_calls) -> None:
    """Extra keyword arguments and a state pool with non-dense rows go to
    Triton without the SYCL op touching the state."""
    xpu_kda, calls = triton_calls
    args, kwargs = _non_square_prefill_args(V=D)
    xpu_kda.chunk_kda_with_fused_gate(*args, **kwargs, chunk_indices=None)
    q, k, v, raw_g, raw_beta, A_log, dt_bias = args
    pool = torch.zeros(4, H, D, D + 8, device=DEVICE)[..., :D]
    xpu_kda.fused_recurrent_kda(
        q, k, v, raw_g, raw_beta, A_log, dt_bias, None, pool,
        _cu_seqlens([1] * 4),
        torch.arange(4, device=DEVICE, dtype=torch.int32),
    )  # fmt: skip
    assert calls == ["chunk_kda_with_fused_gate", "fused_recurrent_kda"]
    assert not pool.any()


@torch.inference_mode()
def test_fused_rms_norm_gated_xpu(default_vllm_config) -> None:
    skip_unless(
        current_platform.is_xpu() and hasattr(torch.ops._C, "fused_rms_norm_gated"),
        "Requires XPU and the SYCL fused_rms_norm_gated op",
    )
    from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

    torch.manual_seed(0)
    num_tokens = 9
    norm = FusedRMSNormGated(D, activation="sigmoid", device=DEVICE, dtype=DTYPE)
    norm.weight.data.normal_(1.0, 0.1)
    x = torch.randn(1, num_tokens, H, D, device=DEVICE, dtype=DTYPE)
    # The model's output gate is a row-strided slice of its projection.
    g = torch.randn(num_tokens, H * D + 16, device=DEVICE, dtype=DTYPE)[:, : H * D]
    g = g.unflatten(-1, (H, D))
    expected = norm.forward_native(x, g)
    # Like the Triton kernel, it normalizes `x` in place.
    assert norm.forward_xpu(x, g) is x
    _close(x, expected)
