# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    ChunkGatedDeltaRule,
    _resolve_gdn_prefill_backend,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="AITER FlyDSL GDN prefill is ROCm-only",
)


def _make_config(
    *,
    backend: str = "aiter_flydsl",
    head_k_dim: int | None = 128,
    head_v_dim: int | None = 128,
    dtype: torch.dtype = torch.bfloat16,
):
    return SimpleNamespace(
        additional_config={"gdn_prefill_backend": backend},
        model_config=SimpleNamespace(
            dtype=dtype,
            hf_text_config=SimpleNamespace(
                linear_key_head_dim=head_k_dim,
                linear_value_head_dim=head_v_dim,
            ),
        ),
    )


def _resolve_on_rocm(config, *, kernels_available: bool = True, mi3xx: bool = True):
    with (
        patch.object(
            qwen_gdn_linear_attn.current_platform, "is_rocm", return_value=True
        ),
        patch.object(
            qwen_gdn_linear_attn.rocm_aiter_ops,
            "is_gdn_flydsl_prefill_available",
            return_value=kernels_available,
        ),
        patch("vllm.platforms.rocm.on_mi3xx", return_value=mi3xx),
        patch("vllm.platforms.rocm.on_gfx1151", return_value=False),
    ):
        return _resolve_gdn_prefill_backend(config)


@pytest.mark.parametrize(
    "head_k_dim,head_v_dim,dtype,expected",
    [
        (128, 128, torch.bfloat16, "aiter_flydsl"),
        (64, 128, torch.bfloat16, "triton"),
        (128, 64, torch.bfloat16, "triton"),
        (128, 128, torch.float16, "triton"),
    ],
)
def test_resolve_aiter_flydsl_gdn_prefill_backend(
    head_k_dim: int,
    head_v_dim: int,
    dtype: torch.dtype,
    expected: str,
):
    config = _make_config(head_k_dim=head_k_dim, head_v_dim=head_v_dim, dtype=dtype)

    requested, active = _resolve_on_rocm(config)

    assert requested == "aiter_flydsl"
    assert active == expected


@pytest.mark.parametrize(
    "mi3xx,kernels_available,head_k_dim,expected",
    [
        (True, True, 128, "aiter_flydsl"),
        (False, True, 128, "triton"),
        (True, False, 128, "triton"),
        (True, True, 64, "triton"),
    ],
)
def test_auto_defaults_to_aiter_flydsl(
    mi3xx: bool, kernels_available: bool, head_k_dim: int, expected: str
):
    """Under auto, FlyDSL is the default only where it was validated and the
    model and build can serve it; everything else stays on Triton."""
    config = _make_config(backend="auto", head_k_dim=head_k_dim)

    assert _resolve_on_rocm(
        config, kernels_available=kernels_available, mi3xx=mi3xx
    ) == ("auto", expected)


@pytest.mark.parametrize("backend", ["aiter_flydsl", "auto"])
def test_kda_style_model_cannot_select_flydsl(backend: str):
    """Kimi K3 KDA reports head dims through linear_attn_config, not these.

    Its builder overrides _build_chunk_metadata, which the AITER path skips,
    so this pins the reason the two never meet: the resolver turns the model
    down before the builder is ever constructed.
    """
    config = _make_config(backend=backend, head_k_dim=None, head_v_dim=None)

    assert _resolve_on_rocm(config) == (backend, "triton")


@pytest.mark.parametrize("on_rocm", [True, False], ids=["kernels_missing", "not_rocm"])
def test_explicit_aiter_flydsl_fails_closed(on_rocm: bool):
    """An explicit request that cannot be honoured is a configuration error.

    Falling back silently would report the run as healthy while the requested
    kernels were never used.
    """
    config = _make_config()
    if on_rocm:
        with pytest.raises(RuntimeError, match="not importable"):
            _resolve_on_rocm(config, kernels_available=False)
        return
    with (
        patch.object(
            qwen_gdn_linear_attn.current_platform, "is_rocm", return_value=False
        ),
        patch.object(
            qwen_gdn_linear_attn.current_platform, "is_cuda", return_value=True
        ),
        pytest.raises(RuntimeError, match="aiter_flydsl"),
    ):
        _resolve_gdn_prefill_backend(config)


def _flydsl_prefill_unavailable() -> bool:
    if not current_platform.is_rocm():
        return True
    from vllm.platforms.rocm import on_mi3xx

    return not on_mi3xx() or not rocm_aiter_ops.is_gdn_flydsl_prefill_available()


@pytest.mark.skipif(
    _flydsl_prefill_unavailable(),
    reason="needs gfx942/gfx950 with the AITER FlyDSL GDN prefill kernels installed",
)
@pytest.mark.parametrize(
    "state_dtype", [torch.float32, torch.bfloat16], ids=["fp32_state", "bf16_state"]
)
@pytest.mark.parametrize("in_place", [False, True], ids=["alloc", "in_place"])
def test_aiter_flydsl_prefill_matches_triton_reference(
    state_dtype: torch.dtype, in_place: bool
):
    """Run both prefill paths on device and compare.

    The reference is the same AITER entry point with the FlyDSL prepare and K5
    kernels switched off, so the only thing that differs between the two calls
    is the kernels this backend exists to select. The state dtype follows
    --mamba-ssm-cache-dtype, which may be float32 or bfloat16.

    With in_place the output goes into a leading slice of a larger buffer, as
    the model's core_attn_out does, and the rows past it must stay untouched.
    """
    from aiter.ops.triton.gated_delta_net import chunk_gated_delta_rule_opt_vk

    torch.manual_seed(0)
    device = torch.device("cuda")
    seq_lens = [70, 130]
    total_tokens = sum(seq_lens)
    num_k_heads, num_v_heads, head_dim = 2, 4, 128

    # use_qk_l2norm_in_kernel=False matches the prefill path, where the model
    # has already normalised q and k. Feeding raw normals instead lets the
    # delta rule run away to NaN, which says nothing about either kernel.
    q = torch.nn.functional.normalize(
        torch.randn(1, total_tokens, num_k_heads, head_dim, device=device), dim=-1
    ).to(torch.bfloat16)
    k = torch.nn.functional.normalize(
        torch.randn(1, total_tokens, num_k_heads, head_dim, device=device), dim=-1
    ).to(torch.bfloat16)
    v = torch.randn(
        1, total_tokens, num_v_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    # g is a log-domain decay, so keep it negative or the recurrence diverges
    # and the comparison stops saying anything about the kernels.
    g = -torch.rand(1, total_tokens, num_v_heads, dtype=torch.float32, device=device)
    beta = torch.rand(1, total_tokens, num_v_heads, dtype=torch.float32, device=device)
    cu_seqlens = torch.tensor([0, 70, 200], dtype=torch.int32, device=device)
    initial_state = torch.randn(
        len(seq_lens),
        num_v_heads,
        head_dim,
        head_dim,
        device=device,
    ).to(state_dtype)

    shared = {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "beta": beta,
        "output_final_state": True,
        "cu_seqlens": cu_seqlens,
        "use_qk_l2norm_in_kernel": False,
    }

    reference_out, reference_state = chunk_gated_delta_rule_opt_vk(
        initial_state=initial_state.clone(),
        state_dtype=state_dtype,
        use_chunk_flydsl=False,
        use_prepare_flydsl=False,
        **shared,
    )
    out_buffer = torch.full(
        (total_tokens + 16, num_v_heads, head_dim),
        float("nan"),
        dtype=torch.bfloat16,
        device=device,
    )
    flydsl_out, flydsl_state = ChunkGatedDeltaRule.forward_aiter_flydsl(
        None,
        initial_state=initial_state.clone(),
        aiter_prefill_metadata=rocm_aiter_ops.build_gdn_flydsl_prefill_metadata(
            seq_lens, cu_seqlens=cu_seqlens
        ),
        core_attn_out=out_buffer[:total_tokens] if in_place else None,
        **shared,
    )

    if in_place:
        assert flydsl_out.data_ptr() == out_buffer.data_ptr()
        # Padding past the slice. A store there overwrites the NaN with a
        # bf16 value; the written prefix is checked against the reference.
        assert out_buffer[total_tokens:].isnan().all()
        alloc_out, alloc_state = ChunkGatedDeltaRule.forward_aiter_flydsl(
            None,
            initial_state=initial_state.clone(),
            aiter_prefill_metadata=rocm_aiter_ops.build_gdn_flydsl_prefill_metadata(
                seq_lens, cu_seqlens=cu_seqlens
            ),
            **shared,
        )
        # Writing in place changes where the output goes, not a single bit.
        torch.testing.assert_close(flydsl_out, alloc_out, rtol=0, atol=0)
        torch.testing.assert_close(flydsl_state, alloc_state, rtol=0, atol=0)
    assert flydsl_state.dtype == state_dtype
    torch.testing.assert_close(
        flydsl_out.float(), reference_out.float(), rtol=2e-2, atol=2e-2
    )
    torch.testing.assert_close(
        flydsl_state.float(), reference_state.float(), rtol=2e-2, atol=2e-2
    )


def _fused_prefill_unavailable() -> bool:
    if not current_platform.is_rocm():
        return True
    from vllm.platforms.rocm import get_cdna_version

    return (
        get_cdna_version() != 4
        or qwen_gdn_linear_attn._aiter_gdn_fused_prefill_fn() is None
    )


@pytest.mark.skipif(
    _fused_prefill_unavailable(),
    reason="needs gfx950 with AITER's fused FlyDSL GDN prefill",
)
def test_fused_prefill_tracks_checkpoint_states():
    """Tracking checkpoints leaves the output and final states bit for bit,
    and stores each tracked row's state at its chunk start, i.e. the final
    state of a prefill cut there."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    num_k_heads, num_v_heads, head_dim = 16, 32, 128
    query_lens = [1300, 70, 1152, 200]
    chunk_indices = [18, -1, 17, 2]
    starts = [0, 1300, 1370, 2522, 2722]

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device=device, dtype=torch.bfloat16)

    def ints(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device=device)

    q = randn(1, starts[-1], num_k_heads, head_dim)
    k = randn(1, starts[-1], num_k_heads, head_dim)
    v = randn(1, starts[-1], num_v_heads, head_dim)
    g = -torch.rand(1, starts[-1], num_v_heads, device=device)
    beta = torch.rand(1, starts[-1], num_v_heads, device=device)
    initial = 0.1 * randn(len(query_lens), num_v_heads, head_dim, head_dim)
    fused_prefill = qwen_gdn_linear_attn._aiter_gdn_fused_prefill(
        q, k, v, g, beta, initial
    )
    assert fused_prefill is not None

    def run(pool, cu_seqlens, end=starts[-1], start=0, **track):
        def cut(t):
            return t[:, start:end].contiguous()

        return qwen_gdn_linear_attn._run_gdn_fused_prefill(
            fused_prefill,
            cut(q),
            cut(k),
            cut(v),
            cut(g),
            cut(beta),
            pool,
            ints(cu_seqlens),
            **track,
        )

    reference_state = initial.clone()
    reference_out = run(reference_state, starts)
    sentinel = 7.0
    track_state = torch.full(
        (len(query_lens), num_v_heads, head_dim, head_dim), sentinel, device=device
    )
    state = initial.clone()
    out = run(
        state, starts, track_state=track_state, track_chunk_idx=ints(chunk_indices)
    )
    torch.testing.assert_close(out, reference_out, rtol=0, atol=0)
    torch.testing.assert_close(state, reference_state, rtol=0, atol=0)

    for i, chunk in enumerate(chunk_indices):
        if chunk < 0:
            assert torch.all(track_state[i] == sentinel)
            continue
        head_state = initial[i : i + 1].clone()
        run(head_state, [0, 64 * chunk], starts[i] + 64 * chunk, starts[i])
        torch.testing.assert_close(
            track_state[i].to(torch.bfloat16), head_state[0], rtol=0, atol=0
        )
