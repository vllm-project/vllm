# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F
from einops import rearrange, repeat

from vllm.model_executor.layers.mamba.ops import (
    ssd_bmm,
    ssd_chunk_scan,
    ssd_chunk_state,
    ssd_state_passing,
)
from vllm.model_executor.layers.mamba.ops.ssd_chunk_scan import (
    _chunk_scan_fwd,
    _chunk_scan_fwd_kernel,
)
from vllm.model_executor.layers.mamba.ops.ssd_combined import (
    mamba_chunk_scan_combined_varlen,
)
from vllm.model_executor.layers.mamba.ops.triton_helpers import _autotuned_configs
from vllm.platforms import current_platform
from vllm.triton_utils import tl
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.mamba2_attn import compute_varlen_chunk_metadata

# All kernels exercised here are pure Triton, so they run on any backend
# that the vLLM platform layer treats as a CUDA-alike device or as XPU.
DEVICE = current_platform.device_type

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="Mamba2 SSD Triton kernels require a CUDA-alike or XPU device.",
)

# Added by the IBM Team, 2024

# Adapted from https://github.com/state-spaces/mamba/blob/v2.2.4/mamba_ssm/modules/ssd_minimal.py


# this is the segsum implementation taken from above
def segsum(x):
    """Calculates segment sum."""
    T = x.size(-1)
    x = repeat(x, "... d -> ... d e", e=T)
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=bool), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    x_segsum = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=bool), diagonal=0)
    x_segsum = x_segsum.masked_fill(~mask, -torch.inf)
    return x_segsum


def ssd_minimal_discrete(X, A, B, C, block_len, initial_states=None):
    """Arguments:
        X: (batch, length, n_heads, d_head)
        A: (batch, length, n_heads)
        B: (batch, length, n_heads, d_state)
        C: (batch, length, n_heads, d_state)

    Return:
        Y: (batch, length, n_heads, d_head)

    """
    assert X.dtype == A.dtype == B.dtype == C.dtype
    assert X.shape[1] % block_len == 0

    # Rearrange into blocks/chunks
    X, A, B, C = (
        rearrange(x, "b (c l) ... -> b c l ...", l=block_len) for x in (X, A, B, C)
    )

    A = rearrange(A, "b c l h -> b h c l")
    A_cumsum = torch.cumsum(A, dim=-1)

    # 1. Compute the output for each intra-chunk (diagonal blocks)
    L = torch.exp(segsum(A))
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, L, X)

    # 2. Compute the state for each intra-chunk
    # (right term of low-rank factorization of off-diagonal blocks; B terms)
    decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_states, X)

    # 3. Compute the inter-chunk SSM recurrence; produces correct SSM states at
    #    chunk boundaries
    # (middle term of factorization of off-diag blocks; A terms)
    if initial_states is None:
        initial_states = torch.zeros_like(states[:, :1])
    states = torch.cat([initial_states, states], dim=1)
    decay_chunk = torch.exp(segsum(F.pad(A_cumsum[:, :, :, -1], (1, 0))))
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    # 4. Compute state -> output conversion per chunk
    # (left term of low-rank factorization of off-diagonal blocks; C terms)
    state_decay_out = torch.exp(A_cumsum)
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, states, state_decay_out)

    # Add output of intra-chunk and inter-chunk terms
    # (diagonal and off-diagonal blocks)
    Y = rearrange(Y_diag + Y_off, "b c l h p -> b (c l) h p")
    return Y, final_state


def generate_random_inputs(batch_size, seqlen, n_heads, d_head, itype, device=DEVICE):
    set_random_seed(0)
    A = -torch.exp(torch.rand(n_heads, dtype=itype, device=device))
    dt = F.softplus(
        torch.randn(batch_size, seqlen, n_heads, dtype=itype, device=device) - 4
    )
    X = torch.randn((batch_size, seqlen, n_heads, d_head), dtype=itype, device=device)
    B = torch.randn((batch_size, seqlen, n_heads, d_head), dtype=itype, device=device)
    C = torch.randn((batch_size, seqlen, n_heads, d_head), dtype=itype, device=device)

    return A, dt, X, B, C


@pytest.mark.parametrize("itype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n_heads", [4, 16, 32])
@pytest.mark.parametrize("d_head", [5, 8, 32, 128])
@pytest.mark.parametrize("seq_len_chunk_size", [(112, 16), (128, 32)])
def test_mamba_chunk_scan_single_example(d_head, n_heads, seq_len_chunk_size, itype):
    # this tests the kernels on a single example (bs=1)

    # TODO: the bfloat16 case requires higher thresholds. To be investigated

    if itype == torch.bfloat16:
        atol, rtol = 5e-2, 5e-2
    else:
        atol, rtol = 8e-3, 5e-3

    # set seed
    batch_size = 1  # batch_size
    # ssd_minimal_discrete requires chunk_size divide seqlen
    # - this is only required for generating the reference seqs,
    #   it is not an operational limitation.
    seqlen, chunk_size = seq_len_chunk_size

    A, dt, X, B, C = generate_random_inputs(batch_size, seqlen, n_heads, d_head, itype)

    Y_min, final_state_min = ssd_minimal_discrete(
        X * dt.unsqueeze(-1), A * dt, B, C, chunk_size
    )

    cu_seqlens = torch.tensor((0, seqlen), device=DEVICE).cumsum(dim=0)
    cu_chunk_seqlens, last_chunk_indices, seq_idx_chunks = (
        compute_varlen_chunk_metadata(cu_seqlens, chunk_size)
    )
    # varlen has implicit batch=1
    X = X.squeeze(0)
    dt = dt.squeeze(0)
    A = A.squeeze(0)
    B = B.squeeze(0)
    C = C.squeeze(0)
    Y = torch.empty_like(X)
    final_state = mamba_chunk_scan_combined_varlen(
        X,
        dt,
        A,
        B,
        C,
        chunk_size,
        cu_seqlens=cu_seqlens.to(torch.int32),
        cu_chunk_seqlens=cu_chunk_seqlens,
        last_chunk_indices=last_chunk_indices,
        seq_idx=seq_idx_chunks,
        out=Y,
        D=None,
    )

    # just test the last in sequence
    torch.testing.assert_close(Y[-1], Y_min[0, -1], atol=atol, rtol=rtol)

    # just test the last head
    # NOTE, in the kernel we always cast states to fp32
    torch.testing.assert_close(
        final_state[:, -1].to(torch.float32),
        final_state_min[:, -1].to(torch.float32),
        atol=atol,
        rtol=rtol,
    )


# TD path of the SSD scan/state kernels: run TD and the pointer path at pinned
# tiles and compare them; a launch spy asserts which path ran.

requires_td = pytest.mark.skipif(
    not hasattr(tl, "make_tensor_descriptor")
    or not (
        current_platform.is_xpu()
        or (current_platform.is_cuda() and current_platform.has_device_capability(90))
    ),
    reason="SSD TD path is tested on XPU and on CUDA sm90+ (TMA) only; it needs "
    "tl.make_tensor_descriptor",
)


def _ssd_pins(scan_cfg, state_cfg):
    """(kernel, kwargs, (num_stages, num_warps) or None) for each autotuned SSD
    kernel; scan_cfg and state_cfg are (M, N, K, num_stages, num_warps)."""

    def tile(m, n, k):
        return {"BLOCK_SIZE_M": m, "BLOCK_SIZE_N": n, "BLOCK_SIZE_K": k}

    return [
        (ssd_chunk_scan._chunk_scan_fwd_kernel, tile(*scan_cfg[:3]), scan_cfg[3:]),
        (ssd_chunk_state._chunk_state_fwd_kernel, tile(*state_cfg[:3]), state_cfg[3:]),
        (ssd_bmm._bmm_chunk_fwd_kernel, tile(64, 64, 32), (4, 2)),
        (ssd_chunk_state._chunk_cumsum_fwd_kernel, {"BLOCK_SIZE_H": 8}, None),
        (ssd_state_passing._state_passing_fwd_kernel, {"BLOCK_SIZE": 256}, None),
    ]


def _find_config(kernel, kwargs, stages_warps):
    """The matching config of `kernel`, or None if this platform drops it
    (e.g. `_drop_racy_wgmma_configs` on sm90)."""
    matches = [
        c
        for c in kernel.configs
        if c.kwargs == kwargs and stages_warps in (None, (c.num_stages, c.num_warps))
    ]
    assert len(matches) <= 1, matches
    return matches[0] if matches else None


def _dropped_pins(scan_cfg, state_cfg) -> list[str]:
    return [
        kernel.fn.__name__
        for kernel, kwargs, stages_warps in _ssd_pins(scan_cfg, state_cfg)
        if _find_config(kernel, kwargs, stages_warps) is None
    ]


# Exist on every platform; sm90 keeps the one-stage scan config.
DEFAULT_SCAN_CFG = (64, 64, 32, 1, 4)
DEFAULT_STATE_CFG = (64, 64, 32, 4, 2)


def _pin_ssd_configs(
    monkeypatch, scan_cfg=DEFAULT_SCAN_CFG, state_cfg=DEFAULT_STATE_CFG
):
    """Pin each autotuned SSD kernel to one config."""
    for kernel, kwargs, stages_warps in _ssd_pins(scan_cfg, state_cfg):
        config = _find_config(kernel, kwargs, stages_warps)
        assert config is not None, (kernel.fn.__name__, kwargs, stages_warps)
        monkeypatch.setattr(kernel, "configs", [config])


@pytest.fixture(autouse=True)
def clear_autotuned_configs():
    """`launch_autotuned` reuses the config it picked first for a given key, so
    a config pinned (or monkeypatched) by one test would leak into the next."""
    _autotuned_configs.clear()
    yield
    _autotuned_configs.clear()


@pytest.fixture
def pin_ssd_configs(monkeypatch):
    _pin_ssd_configs(monkeypatch)


def _spy_use_td(monkeypatch) -> dict[str, list[bool]]:
    """Record the USE_TD constexpr of every launch of both kernels.

    Spies on `launch_autotuned`: once a config is cached it launches
    `kernel.fn` directly, so a spy on `kernel.run` would miss those launches.
    """
    calls: dict[str, list[bool]] = {"scan": [], "state": []}
    for name, module, kernel in (
        ("scan", ssd_chunk_scan, ssd_chunk_scan._chunk_scan_fwd_kernel),
        ("state", ssd_chunk_state, ssd_chunk_state._chunk_state_fwd_kernel),
    ):

        def spy(
            k,
            *args,
            _launch=module.launch_autotuned,
            _kernel=kernel,
            _calls=calls[name],
            **kwargs,
        ):
            if k is _kernel:
                _calls.append(kwargs["USE_TD"])
            return _launch(k, *args, **kwargs)

        monkeypatch.setattr(module, "launch_autotuned", spy)
    return calls


def _misaligned(t: torch.Tensor) -> torch.Tensor:
    """Copy of `t` with data_ptr one element off 16 B alignment."""
    out = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)[1:]
    return out.view(t.shape).copy_(t)


def _make_td_inputs(
    nheads, headdim, dstate, ngroups, seqlens, dtype, *, z, hdim_D, state_dtype
):
    """Inputs as in the mixer2 prefill call: x, B, C are views of one buffer."""
    set_random_seed(0)
    T = sum(seqlens)
    xBC = torch.randn(
        T, nheads * headdim + 2 * ngroups * dstate, device=DEVICE, dtype=dtype
    )
    x, B, C = torch.split(
        xBC, [nheads * headdim, ngroups * dstate, ngroups * dstate], dim=-1
    )
    D_shape = (nheads, headdim) if hdim_D else (nheads,)
    return dict(
        x=x.view(T, nheads, headdim),
        B=B.view(T, ngroups, dstate),
        C=C.view(T, ngroups, dstate),
        dt=torch.randn(T, nheads, device=DEVICE, dtype=dtype) * 0.5,
        A=-torch.exp(torch.rand(nheads, device=DEVICE, dtype=torch.float32)),
        D=torch.rand(D_shape, device=DEVICE, dtype=torch.float32),
        z=torch.randn(T, nheads, headdim, device=DEVICE, dtype=dtype) if z else None,
        dt_bias=torch.rand(nheads, device=DEVICE, dtype=torch.float32),
        state_dtype=state_dtype,
    )


def _run_ssd(inputs, seqlens, chunk_size, initial_states, misaligned_out=False):
    cu_seqlens = torch.tensor((0, *seqlens), device=DEVICE).cumsum(0).to(torch.int32)
    cu_chunk_seqlens, last_chunk_indices, seq_idx = compute_varlen_chunk_metadata(
        cu_seqlens, chunk_size
    )
    out = torch.empty_like(inputs["x"])
    if misaligned_out:
        out = _misaligned(out)
    final_states = mamba_chunk_scan_combined_varlen(
        **inputs,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
        cu_chunk_seqlens=cu_chunk_seqlens,
        last_chunk_indices=last_chunk_indices,
        seq_idx=seq_idx,
        out=out,
        initial_states=initial_states,
        dt_softplus=True,
    )
    return out, final_states


def _run_both_paths(monkeypatch, *run_args, **run_kwargs):
    results, calls = {}, {}
    for use_td in (False, True):
        monkeypatch.setenv("VLLM_TRITON_USE_TD", "1" if use_td else "0")
        with monkeypatch.context() as m:
            calls[use_td] = _spy_use_td(m)
            results[use_td] = _run_ssd(*run_args, **run_kwargs)
    assert calls[False]["scan"] and not any(calls[False]["scan"])
    assert calls[False]["state"] and not any(calls[False]["state"])
    return results, calls


def _assert_same_result(results):
    # Same tiles on both paths: allow rounding-level differences only.
    for got, want in zip(results[True], results[False]):
        torch.testing.assert_close(got, want)


# Ragged: a 1-token sequence, partial and exact chunks.
TD_SEQLENS = (300, 1, 127, 256, 17)


@requires_td
@pytest.mark.parametrize(
    "nheads, headdim, dstate, ngroups, chunk_size",
    [
        # headdim not a multiple of BLOCK_SIZE_N
        (8, 80, 128, 8, 256),
        # 8 heads per B/C group
        (8, 64, 128, 1, 128),
        # dstate > 128: K-looped prev_states branch
        (4, 64, 256, 2, 128),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "variant",
    [
        # fresh prefill, per-head D, no gate
        "fresh",
        # chunked prefill / prefix hit, fp32 states (NemotronH)
        "cont_fp32_state",
        # states in the input dtype, gate z, per-headdim D
        "cont_state_in_dtype_z_hdim_D",
    ],
)
def test_ssd_td_matches_pointer(
    nheads,
    headdim,
    dstate,
    ngroups,
    chunk_size,
    dtype,
    variant,
    pin_ssd_configs,
    monkeypatch,
):
    """TD matches the pointer path at the same config."""
    full = variant == "cont_state_in_dtype_z_hdim_D"
    state_dtype = dtype if full else torch.float32
    inputs = _make_td_inputs(
        nheads,
        headdim,
        dstate,
        ngroups,
        TD_SEQLENS,
        dtype,
        z=full,
        hdim_D=full,
        state_dtype=state_dtype,
    )
    initial_states = None
    if variant != "fresh":
        initial_states = 0.1 * torch.randn(
            len(TD_SEQLENS), nheads, headdim, dstate, device=DEVICE
        ).to(state_dtype)

    results, calls = _run_both_paths(
        monkeypatch, inputs, TD_SEQLENS, chunk_size, initial_states
    )

    assert all(calls[True]["scan"]) and all(calls[True]["state"]), calls[True]
    _assert_same_result(results)


@requires_td
@pytest.mark.parametrize(
    "dstate, scan_cfg, state_cfg",
    [
        # (M, N, K, num_stages, num_warps). Scan tiles (chunk, headdim, dstate),
        # state tiles (headdim, dstate, chunk). sm90 drops the multi-stage
        # m128, n256 and k64 scan configs; the -sm90 cases are the nearest
        # configs it keeps.
        pytest.param(128, (32, 64, 32, 1, 4), (32, 64, 32, 5, 2), id="e2e-tiles"),
        # M=128: taller than the ragged chunks and headdim
        pytest.param(128, (128, 32, 32, 4, 4), (128, 32, 32, 4, 4), id="m128"),
        pytest.param(128, (128, 64, 32, 1, 4), (128, 32, 32, 4, 4), id="m128-sm90"),
        # N=256: wider than headdim (scan), all of dstate in one tile (state)
        pytest.param(256, (64, 256, 32, 4, 4), (64, 256, 32, 4, 4), id="n256"),
        pytest.param(256, DEFAULT_SCAN_CFG, (64, 256, 32, 4, 4), id="n256-sm90"),
        # K=64: K-looped prev_states step
        pytest.param(256, (128, 64, 64, 4, 4), (64, 128, 64, 2, 4), id="k64"),
        pytest.param(256, (64, 64, 64, 1, 4), (64, 128, 64, 2, 4), id="k64-sm90"),
    ],
)
def test_ssd_td_matches_pointer_across_tiles(dstate, scan_cfg, state_cfg, monkeypatch):
    """Same check at other tile shapes."""
    if dropped := _dropped_pins(scan_cfg, state_cfg):
        pytest.skip(f"this platform drops the pinned config of {dropped}")
    _pin_ssd_configs(monkeypatch, scan_cfg, state_cfg)
    nheads, headdim, chunk_size = 4, 80, 128
    inputs = _make_td_inputs(
        nheads,
        headdim,
        dstate,
        2,
        TD_SEQLENS,
        torch.bfloat16,
        z=True,
        hdim_D=True,
        state_dtype=torch.bfloat16,
    )
    initial_states = 0.1 * torch.randn(
        len(TD_SEQLENS),
        nheads,
        headdim,
        dstate,
        device=DEVICE,
        dtype=torch.bfloat16,
    )

    results, calls = _run_both_paths(
        monkeypatch, inputs, TD_SEQLENS, chunk_size, initial_states
    )

    assert all(calls[True]["scan"]) and all(calls[True]["state"]), calls[True]
    _assert_same_result(results)


@requires_td
@pytest.mark.parametrize(
    "case, scan_td, state_td",
    [
        # 16 B aligned but rows under the 64 B 2D block minimum
        ("headdim_16", False, False),
        ("chunk_size_8", False, True),
        # one operand off 16 B alignment
        ("x", False, False),
        ("B", True, False),
        ("C", False, True),
        ("z", False, True),
        ("initial_states", False, True),
        ("out", False, True),
    ],
)
def test_ssd_td_falls_back_per_operand(
    case, scan_td, state_td, pin_ssd_configs, monkeypatch
):
    """A kernel with an operand a descriptor cannot cover falls back to the
    pointer path; the result still matches."""
    seqlens = (300, 17, 500)
    headdim = 16 if case == "headdim_16" else 64
    chunk_size = 8 if case == "chunk_size_8" else 128
    inputs = _make_td_inputs(
        4,
        headdim,
        128,
        1,
        seqlens,
        torch.bfloat16,
        z=True,
        hdim_D=False,
        state_dtype=torch.bfloat16,
    )
    initial_states = 0.1 * torch.randn(
        len(seqlens), 4, headdim, 128, device=DEVICE, dtype=torch.bfloat16
    )
    if case == "initial_states":
        initial_states = _misaligned(initial_states)
    elif case in inputs:
        inputs[case] = _misaligned(inputs[case])

    results, calls = _run_both_paths(
        monkeypatch,
        inputs,
        seqlens,
        chunk_size,
        initial_states,
        misaligned_out=case == "out",
    )

    assert calls[True]["scan"] and all(v is scan_td for v in calls[True]["scan"])
    assert calls[True]["state"] and all(v is state_td for v in calls[True]["state"])
    _assert_same_result(results)


@requires_td
@pytest.mark.parametrize(
    "d_head, uses_td",
    [
        (128, True),
        # rows under the 64 B minimum
        (8, False),
    ],
)
@pytest.mark.parametrize("itype", [torch.float32, torch.bfloat16])
def test_ssd_td_single_example_vs_reference(
    d_head, uses_td, itype, pin_ssd_configs, monkeypatch
):
    """TD and the pointer fallback both match the torch reference."""
    monkeypatch.setenv("VLLM_TRITON_USE_TD", "1")
    calls = _spy_use_td(monkeypatch)

    test_mamba_chunk_scan_single_example(d_head, 16, (128, 32), itype)

    assert calls["scan"] and all(v is uses_td for v in calls["scan"])
    assert calls["state"] and all(v is uses_td for v in calls["state"])


def test_chunk_scan_fwd_every_config_matches(monkeypatch):
    """The autotuner picks a config by speed only, so every config in the list
    must give the same finite output. On sm90, configs that pipeline a wgmma
    with `cb` in registers wrote NaN into whole rows (#61603)."""
    from triton.runtime.errors import OutOfResources

    set_random_seed(0)
    nheads, headdim, ngroups, dstate, chunk_size = 64, 64, 8, 128, 128
    cu_chunk_seqlens = torch.tensor([0, 128, 181], dtype=torch.int32, device=DEVICE)
    seqlen, nchunks = 181, 2
    x = torch.randn(seqlen, nheads, headdim, dtype=torch.bfloat16, device=DEVICE)
    C = torch.randn(seqlen, ngroups, dstate, dtype=torch.bfloat16, device=DEVICE)
    cb = torch.randn(nchunks, ngroups, chunk_size, chunk_size, device=DEVICE)
    dt = torch.rand(nheads, nchunks, chunk_size, device=DEVICE) * 0.1
    dA_cumsum = -torch.rand(nheads, nchunks, chunk_size, device=DEVICE).cumsum(-1)
    states = torch.randn(nchunks, nheads, headdim, dstate, device=DEVICE) * 0.1
    seq_idx = torch.zeros(nchunks, dtype=torch.int32, device=DEVICE)
    D = torch.randn(nheads, headdim, device=DEVICE) * 0.1

    ref = None
    for config in list(_chunk_scan_fwd_kernel.configs):
        monkeypatch.setattr(_chunk_scan_fwd_kernel, "configs", [config])
        for _ in range(10):
            out = torch.empty_like(x)
            try:
                _chunk_scan_fwd(
                    cb, x, dt, dA_cumsum, C, states, cu_chunk_seqlens, out, seq_idx, D
                )
            except OutOfResources:
                # The autotuner skips configs that do not fit this device.
                break
            assert torch.isfinite(out).all(), f"non-finite output with {config}"
            if ref is None:
                ref = out
            torch.testing.assert_close(
                out,
                ref,
                atol=2e-2,
                rtol=2e-2,
                msg=lambda m, config=config: f"{config}: {m}",
            )
