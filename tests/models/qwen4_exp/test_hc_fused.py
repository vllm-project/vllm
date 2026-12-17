# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the fused HyperConnection kernels.

Covers float16 and bfloat16 on every supported device: bfloat16 uses the
tensor-core WMMA path on compute capability 8.0+ and the scalar fallback
below it. `VLLM_QWEN4_HC_FORCE_SCALAR` forces the scalar fallback on devices
with the MMA path so parity tests exercise it in CI.
"""

import os
import sys
import tempfile
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.models.qwen4_exp.nvidia.ops import hc as hc_ops
from vllm.platforms import current_platform

requires_hc_fused_ops = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not torch.cuda.is_available()
    or not hc_ops.hc_fused_available(),
    reason="fused HC kernels require a supported build and device",
)

K = 8192
HIDDEN = 2048
RANK = 256
HC = 4
TOL = dict(atol=6e-3, rtol=4e-3)
BF16_TOL = dict(atol=1e-2, rtol=1e-2)
DTYPES = [torch.float16, torch.bfloat16]


def _tol(dtype: torch.dtype) -> dict[str, float]:
    return BF16_TOL if dtype == torch.bfloat16 else TOL


class _WrappedLinear(torch.nn.Module):
    """Minimal LoRA-like wrapper that is not a plain linear layer."""

    def __init__(self, linear: torch.nn.Module, delta_seed: int) -> None:
        super().__init__()
        self.weight = linear.weight
        self.delta = torch.nn.Parameter(torch.empty_like(linear.weight))
        delta_gen = torch.Generator(device=linear.weight.device).manual_seed(delta_seed)
        with torch.no_grad():
            self.delta.normal_(0.0, 0.05, generator=delta_gen)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return F.linear(input_tensor, self.weight) + F.linear(input_tensor, self.delta)


def _disable_specialized_paths(module: torch.nn.Module) -> None:
    """Route tests through the fused kernels regardless of device family."""
    for name in (
        "_use_hc_down_silu",
        "_use_hc_down_silu_sm100",
        "_use_hc_down_silu_triton",
        "_use_hc_up_gate_mix_small_m",
        "_use_hc_up_gate_mix_tcgen05",
        "_use_hc_up_gate_mix_triton",
    ):
        setattr(module, name, False)


def _fake_platform(
    capability: tuple[int, int],
    *,
    is_cuda: bool = True,
    calls: list[tuple[tuple[int, int], int]] | None = None,
) -> SimpleNamespace:
    def as_int(cap: tuple[int, int] | int) -> int:
        return cap if isinstance(cap, int) else cap[0] * 10 + cap[1]

    def has_device_capability(
        required: tuple[int, int] | int, device_id: int = 0
    ) -> bool:
        if calls is not None:
            calls.append((required, device_id))
        return as_int(capability) >= as_int(required)

    return SimpleNamespace(
        is_cuda=lambda: is_cuda,
        has_device_capability=has_device_capability,
        get_device_capability=lambda device_id=0: capability,
        is_device_capability_family=lambda family: capability[0] * 10 == family,
        is_device_capability=lambda cap: capability == (cap // 10, cap % 10),
        is_arch_support_pdl=lambda: False,
    )


@pytest.fixture
def qwen4_dist():
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )

    fd, temp_file = tempfile.mkstemp()
    os.close(fd)
    try:
        with set_current_vllm_config(VllmConfig()):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{temp_file}",
                local_rank=0,
                backend=current_platform.dist_backend,
            )
            initialize_model_parallel(1, 1)
            yield
    finally:
        if os.path.exists(temp_file):
            os.unlink(temp_file)


def _reference_mix(
    module: torch.nn.Module,
    hidden: torch.Tensor,
    *,
    down_weight: torch.Tensor | None = None,
    up_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Independent PyTorch reference for `GatedResidual.mix`."""
    dtype = hidden.dtype
    xn = module.hc_norm(hidden)
    if module.use_combine:
        weight = (
            down_weight
            if down_weight is not None
            else module.input_mix_weight_down_block_inject.weight
        )
        down = F.linear(xn, weight[: RANK + HC])
        lowrank = F.silu(down[:, :RANK].float() / HC).to(dtype)
        injection = down[:, RANK : RANK + HC]
    else:
        weight = (
            down_weight
            if down_weight is not None
            else module.input_mix_weight_down.weight
        )
        down = F.linear(xn, weight)
        lowrank = F.silu(down.float() / HC).to(dtype)
        injection = None
    up = up_weight if up_weight is not None else module.input_mix_weight_up.weight
    gate = torch.sigmoid(F.linear(lowrank, up).float()).unflatten(
        -1, (HC, module.hidden_size)
    )
    streams = xn.float().unflatten(-1, (HC, module.hidden_size))
    block_input = (gate * streams).mean(dim=-2).to(dtype)
    return hidden, block_input, injection


def _make_gated_residual(
    *, use_combine: bool = True, seed: int = 0, dtype: torch.dtype = torch.float16
) -> torch.nn.Module:
    from vllm.models.qwen4_exp.common.hyperconnection import (
        HyperConnectionConfig,
    )
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

    config = HyperConnectionConfig(
        hc_count=HC,
        hidden_size=HIDDEN,
        params_dtype=dtype,
        hc_lowrank=RANK,
        rms_norm_eps=1e-6,
        hc_per_branch_norm=True,
    )
    with torch.device("cuda"):
        module = GatedResidual(config, use_combine=use_combine)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.normal_(0.0, 0.02, generator=gen)
        if use_combine:
            weight = module.input_mix_weight_down_block_inject.weight
            weight[RANK + HC :] = float("nan")
    return module


def test_hc_fused_available_requires_capability(monkeypatch) -> None:
    monkeypatch.setattr(hc_ops, "_hc_fused_ops_available", lambda: True)
    monkeypatch.setattr(hc_ops.torch.accelerator, "current_device_index", lambda: 1)
    calls: list[tuple[tuple[int, int], int]] = []
    monkeypatch.setattr(hc_ops, "current_platform", _fake_platform((7, 5), calls=calls))
    assert hc_ops.hc_fused_available()
    assert calls == [((7, 5), 1)]
    calls.clear()
    assert hc_ops.hc_fused_available(3)
    assert calls == [((7, 5), 3)]
    calls.clear()
    assert not hc_ops.hc_fused_available(-1)
    assert calls == []
    for capability in ((7, 0), (6, 1)):
        monkeypatch.setattr(hc_ops, "current_platform", _fake_platform(capability))
        assert not hc_ops.hc_fused_available()
    for capability in ((7, 5), (8, 0), (9, 0)):
        monkeypatch.setattr(hc_ops, "current_platform", _fake_platform(capability))
        assert hc_ops.hc_fused_available()
    monkeypatch.setattr(
        hc_ops, "current_platform", _fake_platform((8, 0), is_cuda=False)
    )
    assert not hc_ops.hc_fused_available()
    monkeypatch.setattr(hc_ops, "current_platform", _fake_platform((8, 0)))
    monkeypatch.setattr(hc_ops, "_hc_fused_ops_available", lambda: False)
    assert not hc_ops.hc_fused_available()

    monkeypatch.setattr(hc_ops, "_hc_fused_ops_available", lambda: True)
    monkeypatch.setattr(
        hc_ops.torch.accelerator,
        "current_device_index",
        lambda: (_ for _ in ()).throw(RuntimeError("No CUDA GPUs are available")),
    )
    assert not hc_ops.hc_fused_available()


@requires_hc_fused_ops
def test_hc_fused_supported_rejects_unsupported_device(monkeypatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA tensors for layout checks")
    xn = torch.zeros(4, K, dtype=torch.float16, device="cuda")
    w_down = torch.zeros(272, K, dtype=torch.float16, device="cuda")
    lowrank = torch.zeros(4, RANK, dtype=torch.float16, device="cuda")
    w_up = torch.zeros(K, RANK, dtype=torch.float16, device="cuda")
    calls: list[tuple[tuple[int, int], int]] = []
    monkeypatch.setattr(hc_ops, "current_platform", _fake_platform((7, 0), calls=calls))
    assert not hc_ops.hc_down_silu_fused_supported(xn, w_down, RANK, HC, combine=True)
    assert not hc_ops.hc_up_gate_mix_fused_supported(lowrank, xn, w_up, HC, HIDDEN)
    xn_large = torch.zeros(64, K, dtype=torch.float16, device="cuda")
    lowrank_large = torch.zeros(64, RANK, dtype=torch.float16, device="cuda")
    assert not hc_ops.hc_up_gate_mix_large_fused_supported(
        lowrank_large, xn_large, w_up, HC, HIDDEN
    )
    for capability in ((8, 0), (9, 0)):
        calls.clear()
        monkeypatch.setattr(
            hc_ops, "current_platform", _fake_platform(capability, calls=calls)
        )
        assert hc_ops.hc_down_silu_fused_supported(xn, w_down, RANK, HC, combine=True)
        assert hc_ops.hc_up_gate_mix_fused_supported(lowrank, xn, w_up, HC, HIDDEN)
        assert hc_ops.hc_up_gate_mix_large_fused_supported(
            lowrank_large, xn_large, w_up, HC, HIDDEN
        )
        assert calls == [((7, 5), xn.get_device())] * 3


@requires_hc_fused_ops
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("num_tokens", [1, 2, 16, 17, 24, 25, 32])
@pytest.mark.parametrize("combine", [True, False])
def test_hc_down_silu_fused(num_tokens: int, combine: bool, dtype: torch.dtype) -> None:
    gen = torch.Generator(device="cuda").manual_seed(num_tokens + int(combine))
    kwargs = dict(dtype=dtype, device="cuda", generator=gen)
    xn = torch.randn(num_tokens, K, **kwargs)
    w_down = torch.randn(272, K, **kwargs) * K**-0.5
    # Padding rows must never contribute to the outputs.
    w_down[RANK + HC :] = float("nan")

    lowrank, injection = hc_ops.hc_down_silu_fused(
        xn, w_down, RANK, HC, combine=combine
    )

    n_eff = RANK + HC if combine else RANK
    down = F.linear(xn, w_down[:n_eff])
    expected_lowrank = hc_ops.hc_silu(down[:, :RANK], HC)
    torch.testing.assert_close(lowrank, expected_lowrank, **_tol(dtype))
    if combine:
        assert injection is not None
        torch.testing.assert_close(injection, down[:, RANK : RANK + HC], **_tol(dtype))
    else:
        assert injection is None


@requires_hc_fused_ops
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("num_tokens", [1, 2, 16, 17, 24, 32])
def test_hc_up_gate_mix_fused(num_tokens: int, dtype: torch.dtype) -> None:
    gen = torch.Generator(device="cuda").manual_seed(num_tokens)
    kwargs = dict(dtype=dtype, device="cuda", generator=gen)
    lowrank = torch.randn(num_tokens, RANK, **kwargs)
    xn = torch.randn(num_tokens, K, **kwargs)
    w_up = torch.randn(K, RANK, **kwargs) * RANK**-0.5

    actual = hc_ops.hc_up_gate_mix_fused(lowrank, xn, w_up, HC, HIDDEN)
    expected = hc_ops.hc_gate_mix(xn, F.linear(lowrank, w_up), HC)
    torch.testing.assert_close(actual, expected, **_tol(dtype))


@requires_hc_fused_ops
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "num_tokens",
    [33, 34, 63, 64, 65, 96, 127, 128, 129, 192, 193, 256, 257, 287, 288, 300, 512],
)
def test_hc_up_gate_mix_large_fused(num_tokens: int, dtype: torch.dtype) -> None:
    gen = torch.Generator(device="cuda").manual_seed(num_tokens)
    kwargs = dict(dtype=dtype, device="cuda", generator=gen)
    lowrank = torch.randn(num_tokens, RANK, **kwargs)
    xn = torch.randn(num_tokens, K, **kwargs)
    w_up = torch.randn(K, RANK, **kwargs) * RANK**-0.5

    actual = hc_ops.hc_up_gate_mix_large_fused(lowrank, xn, w_up, HC, HIDDEN)
    expected = hc_ops.hc_gate_mix(xn, F.linear(lowrank, w_up), HC)
    torch.testing.assert_close(actual, expected, **_tol(dtype))


@requires_hc_fused_ops
@pytest.mark.parametrize("num_tokens", [1, 17, 32])
def test_hc_bf16_scalar_fallback_small_m(num_tokens: int, monkeypatch) -> None:
    monkeypatch.setenv("VLLM_QWEN4_HC_FORCE_SCALAR", "1")
    gen = torch.Generator(device="cuda").manual_seed(num_tokens + 11)
    kwargs = dict(dtype=torch.bfloat16, device="cuda", generator=gen)
    xn = torch.randn(num_tokens, K, **kwargs)
    w_down = torch.randn(272, K, **kwargs) * K**-0.5
    w_down[RANK + HC :] = float("nan")
    lowrank = torch.randn(num_tokens, RANK, **kwargs)
    w_up = torch.randn(K, RANK, **kwargs) * RANK**-0.5

    kernel_names: set[str] = set()
    for combine in (True, False):
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            actual_lowrank, injection = hc_ops.hc_down_silu_fused(
                xn, w_down, RANK, HC, combine=combine
            )
            torch.accelerator.synchronize()
        kernel_names.update(event.key for event in prof.key_averages())
        n_eff = RANK + HC if combine else RANK
        down = F.linear(xn, w_down[:n_eff])
        expected_lowrank = hc_ops.hc_silu(down[:, :RANK], HC)
        torch.testing.assert_close(actual_lowrank, expected_lowrank, **BF16_TOL)
        if combine:
            torch.testing.assert_close(injection, down[:, RANK : RANK + HC], **BF16_TOL)
        else:
            assert injection is None

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        actual = hc_ops.hc_up_gate_mix_fused(lowrank, xn, w_up, HC, HIDDEN)
        torch.accelerator.synchronize()
    kernel_names.update(event.key for event in prof.key_averages())
    assert any("hc_down_splitk_bfloat16_kernel" in name for name in kernel_names)
    assert any("hc_up_bfloat16_kernel" in name for name in kernel_names)
    assert not any("_wmma_kernel" in name for name in kernel_names)
    expected = hc_ops.hc_gate_mix(xn, F.linear(lowrank, w_up), HC)
    torch.testing.assert_close(actual, expected, **BF16_TOL)


@requires_hc_fused_ops
@pytest.mark.parametrize("num_tokens", [33, 64, 288])
def test_hc_bf16_scalar_fallback_large_m(num_tokens: int, monkeypatch) -> None:
    monkeypatch.setenv("VLLM_QWEN4_HC_FORCE_SCALAR", "1")
    gen = torch.Generator(device="cuda").manual_seed(num_tokens + 13)
    kwargs = dict(dtype=torch.bfloat16, device="cuda", generator=gen)
    lowrank = torch.randn(num_tokens, RANK, **kwargs)
    xn = torch.randn(num_tokens, K, **kwargs)
    w_up = torch.randn(K, RANK, **kwargs) * RANK**-0.5

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        actual = hc_ops.hc_up_gate_mix_large_fused(lowrank, xn, w_up, HC, HIDDEN)
        torch.accelerator.synchronize()
    kernel_names = [event.key for event in prof.key_averages()]
    assert any("hc_up_gate_mix_bfloat16_kernel" in name for name in kernel_names)
    assert not any("_wmma_kernel" in name for name in kernel_names)
    expected = hc_ops.hc_gate_mix(xn, F.linear(lowrank, w_up), HC)
    torch.testing.assert_close(actual, expected, **BF16_TOL)


@requires_hc_fused_ops
@pytest.mark.parametrize("dtype", DTYPES)
def test_hc_up_gate_mix_large_fused_strided_xn(dtype: torch.dtype) -> None:
    gen = torch.Generator(device="cuda").manual_seed(7)
    kwargs = dict(dtype=dtype, device="cuda", generator=gen)
    num_tokens = 64
    lowrank = torch.randn(num_tokens, RANK, **kwargs)
    # Row-padded input: still 16-byte aligned rows, as in a sliced activation.
    padded = torch.randn(num_tokens, K + 8, **kwargs)
    xn = padded[:, :K]
    w_up = torch.randn(K, RANK, **kwargs) * RANK**-0.5

    assert hc_ops.hc_up_gate_mix_large_fused_supported(lowrank, xn, w_up, HC, HIDDEN)
    actual = hc_ops.hc_up_gate_mix_large_fused(lowrank, xn, w_up, HC, HIDDEN)
    expected = hc_ops.hc_gate_mix(xn, F.linear(lowrank, w_up), HC)
    torch.testing.assert_close(actual, expected, **_tol(dtype))


@requires_hc_fused_ops
def test_hc_fused_supported_boundaries(monkeypatch) -> None:
    k_kwargs = dict(dtype=torch.float16, device="cuda")
    w_down = torch.zeros(272, K, **k_kwargs)
    w_up = torch.zeros(K, RANK, **k_kwargs)

    def check_down(m: int, combine: bool = True) -> bool:
        xn = torch.zeros(m, K, **k_kwargs)
        return hc_ops.hc_down_silu_fused_supported(
            xn, w_down, RANK, HC, combine=combine
        )

    assert not check_down(0)
    assert check_down(1)
    assert check_down(32)
    assert not check_down(33)

    def check_small(m: int) -> bool:
        xn = torch.zeros(m, K, **k_kwargs)
        lowrank = torch.zeros(m, RANK, **k_kwargs)
        return hc_ops.hc_up_gate_mix_fused_supported(lowrank, xn, w_up, HC, HIDDEN)

    def check_large(m: int) -> bool:
        xn = torch.zeros(m, K, **k_kwargs)
        lowrank = torch.zeros(m, RANK, **k_kwargs)
        return hc_ops.hc_up_gate_mix_large_fused_supported(
            lowrank, xn, w_up, HC, HIDDEN
        )

    assert not check_small(0)
    assert check_small(32)
    assert not check_small(33)
    for m in (32, 33, 64, 112, 128, 256, 257, 288):
        assert check_large(m) is (m >= 33)

    # Shape, dtype, layout and contiguity checks.
    bf16_xn = torch.zeros(4, K, dtype=torch.bfloat16, device="cuda")
    bf16_w_down = torch.zeros(272, K, dtype=torch.bfloat16, device="cuda")
    bf16_w_up = torch.zeros(K, RANK, dtype=torch.bfloat16, device="cuda")
    assert hc_ops.hc_down_silu_fused_supported(
        bf16_xn, bf16_w_down, RANK, HC, combine=True
    )
    assert hc_ops.hc_up_gate_mix_fused_supported(
        torch.zeros(4, RANK, dtype=torch.bfloat16, device="cuda"),
        bf16_xn,
        bf16_w_up,
        HC,
        HIDDEN,
    )
    assert not hc_ops.hc_down_silu_fused_supported(
        bf16_xn, w_down, RANK, HC, combine=True
    )
    assert not hc_ops.hc_up_gate_mix_fused_supported(
        torch.zeros(4, RANK, dtype=torch.float16, device="cuda"),
        bf16_xn,
        bf16_w_up,
        HC,
        HIDDEN,
    )
    assert hc_ops.hc_down_silu_fused_supported(
        torch.zeros(4, K, **k_kwargs), w_down, RANK, HC, combine=True
    )
    bad_rows = torch.zeros(259, K, **k_kwargs)
    assert not hc_ops.hc_down_silu_fused_supported(
        torch.zeros(4, K, **k_kwargs), bad_rows, RANK, HC, combine=True
    )
    assert hc_ops.hc_down_silu_fused_supported(
        torch.zeros(4, K, **k_kwargs),
        torch.zeros(RANK, K, **k_kwargs),
        RANK,
        HC,
        combine=False,
    )
    padded_xn = torch.zeros(64, K + 8, **k_kwargs)[:, :K]
    lowrank = torch.zeros(64, RANK, **k_kwargs)
    # Padded rows keep stride(0) % 8 == 0 and 16-byte alignment.
    assert hc_ops.hc_up_gate_mix_large_fused_supported(
        lowrank, padded_xn, w_up, HC, HIDDEN
    )
    noncontig_lowrank = torch.zeros(64, RANK + 8, **k_kwargs)[:, :RANK]
    assert not hc_ops.hc_up_gate_mix_large_fused_supported(
        noncontig_lowrank, torch.zeros(64, K, **k_kwargs), w_up, HC, HIDDEN
    )
    padded_small_xn = torch.zeros(4, K + 8, **k_kwargs)[:, :K]
    assert not hc_ops.hc_up_gate_mix_fused_supported(
        torch.zeros(4, RANK, **k_kwargs), padded_small_xn, w_up, HC, HIDDEN
    )
    assert not hc_ops.hc_up_gate_mix_fused_supported(
        torch.zeros(4, RANK, **k_kwargs),
        torch.zeros(4, K, **k_kwargs),
        w_up,
        2,
        K // 2,
    )
    assert not hc_ops.hc_up_gate_mix_large_fused_supported(
        torch.zeros(64, RANK, **k_kwargs),
        torch.zeros(64, K, **k_kwargs),
        w_up,
        8,
        HIDDEN // 2,
    )

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    assert not check_down(4)
    assert not check_small(4)
    assert not check_large(64)


@requires_hc_fused_ops
def test_hc_fused_wrappers_validate_inputs() -> None:
    k_kwargs = dict(dtype=torch.float16, device="cuda")
    with pytest.raises(ValueError):
        hc_ops.hc_down_silu_fused(
            torch.zeros(33, K, **k_kwargs),
            torch.zeros(272, K, **k_kwargs),
            RANK,
            HC,
            combine=True,
        )
    with pytest.raises(ValueError):
        hc_ops.hc_up_gate_mix_fused(
            torch.zeros(33, RANK, **k_kwargs),
            torch.zeros(33, K, **k_kwargs),
            torch.zeros(K, RANK, **k_kwargs),
            HC,
            HIDDEN,
        )
    with pytest.raises(ValueError):
        hc_ops.hc_up_gate_mix_large_fused(
            torch.zeros(32, RANK, **k_kwargs),
            torch.zeros(32, K, **k_kwargs),
            torch.zeros(K, RANK, **k_kwargs),
            HC,
            HIDDEN,
        )
    with pytest.raises(ValueError):
        hc_ops.hc_down_silu_fused(
            torch.zeros(4, K, dtype=torch.bfloat16, device="cuda"),
            torch.zeros(272, K, **k_kwargs),
            RANK,
            HC,
            combine=True,
        )
    with pytest.raises(ValueError):
        hc_ops.hc_up_gate_mix_fused(
            torch.zeros(4, RANK, **k_kwargs),
            torch.zeros(4, K, dtype=torch.bfloat16, device="cuda"),
            torch.zeros(K, RANK, **k_kwargs),
            HC,
            HIDDEN,
        )


@requires_hc_fused_ops
def test_hc_fused_rejects_misaligned_partial_workspace() -> None:
    kwargs = dict(dtype=torch.float16, device="cuda")
    xn = torch.zeros(4, K, **kwargs)
    w_down = torch.zeros(272, K, **kwargs)
    lowrank = torch.empty(4, RANK, **kwargs)
    injection = torch.empty(4, HC, **kwargs)
    storage = torch.empty(
        hc_ops._HC_FUSED_PARTIAL_FLOATS + 8, dtype=torch.float32, device="cuda"
    )
    assert storage.data_ptr() % 32 == 0
    misaligned = storage[1:]
    assert misaligned.data_ptr() % 32 != 0
    with pytest.raises(RuntimeError, match="32-byte aligned"):
        torch.ops._C.qwen4_exp_hc_down_silu_fused(
            lowrank, injection, xn, w_down, misaligned
        )


@requires_hc_fused_ops
def test_hc_fused_workspace_is_per_stream() -> None:
    device_index = torch.accelerator.current_device_index()
    stream_a = torch.cuda.Stream(device=device_index)
    stream_b = torch.cuda.Stream(device=device_index)
    workspace_a = hc_ops._hc_fused_partial_workspace(device_index, stream_a.cuda_stream)
    workspace_b = hc_ops._hc_fused_partial_workspace(device_index, stream_b.cuda_stream)
    assert workspace_a is not workspace_b
    assert workspace_a.data_ptr() % 32 == 0
    assert workspace_b.data_ptr() % 32 == 0
    assert (
        hc_ops._hc_fused_partial_workspace(device_index, stream_a.cuda_stream)
        is workspace_a
    )
    current = hc_ops._hc_fused_partial_workspace(device_index)
    assert current is hc_ops._hc_fused_partial_workspace(
        device_index, hc_ops._hc_fused_stream_id(device_index)
    )
    assert current is not workspace_a
    assert current is not workspace_b


@requires_hc_fused_ops
def test_hc_fused_stream_workspace_cache_is_bounded(monkeypatch) -> None:
    device_index = torch.accelerator.current_device_index()
    allocated: list[int] = []

    def new_partial(device: int) -> object:
        assert device == device_index
        allocated.append(device)
        return object()

    cache = hc_ops._hc_fused_stream_workspace
    cache.cache_clear()
    monkeypatch.setattr(hc_ops, "_hc_fused_new_partial", new_partial)
    try:
        maxsize = cache.cache_info().maxsize
        assert maxsize is not None
        for stream_id in range(maxsize + 2):
            cache(device_index, stream_id)
        assert cache.cache_info().currsize == maxsize
        assert len(allocated) == maxsize + 2
        # The oldest entry was evicted and is allocated again.
        cache(device_index, 0)
        assert len(allocated) == maxsize + 3
    finally:
        cache.cache_clear()


@requires_hc_fused_ops
@pytest.mark.parametrize("dtype", DTYPES)
def test_hc_fused_concurrent_streams(dtype: torch.dtype) -> None:
    device_index = torch.accelerator.current_device_index()
    streams = [
        torch.cuda.Stream(device=device_index),
        torch.cuda.Stream(device=device_index),
    ]
    gen = torch.Generator(device="cuda").manual_seed(17)
    inputs = []
    for _ in range(2):
        xn = torch.randn(32, K, dtype=dtype, device="cuda", generator=gen)
        w_down = torch.randn(272, K, dtype=dtype, device="cuda", generator=gen)
        inputs.append((xn, w_down))
    expected = [
        hc_ops.hc_down_silu_fused(xn, w_down, RANK, HC, combine=True)
        for xn, w_down in inputs
    ]
    torch.accelerator.synchronize()

    results: list[list[tuple[torch.Tensor, torch.Tensor]]] = [[], []]
    for stream_index, stream in enumerate(streams):
        xn, w_down = inputs[stream_index]
        with torch.cuda.stream(stream):
            for _ in range(6):
                results[stream_index].append(
                    hc_ops.hc_down_silu_fused(xn, w_down, RANK, HC, combine=True)
                )
    torch.accelerator.synchronize()

    for stream_index in range(2):
        exp_lowrank, exp_injection = expected[stream_index]
        for lowrank, injection in results[stream_index]:
            assert torch.equal(lowrank, exp_lowrank)
            assert torch.equal(injection, exp_injection)


@requires_hc_fused_ops
def test_hc_fused_kernels_reject_matching_dtype_violations() -> None:
    xn_bf16 = torch.zeros(4, K, dtype=torch.bfloat16, device="cuda")
    lowrank_bf16 = torch.zeros(4, RANK, dtype=torch.bfloat16, device="cuda")
    w_up_fp16 = torch.zeros(K, RANK, dtype=torch.float16, device="cuda")
    out_bf16 = torch.empty(4, HIDDEN, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError):
        torch.ops._C.qwen4_exp_hc_up_gate_mix_fused(
            out_bf16, lowrank_bf16, xn_bf16, w_up_fp16
        )
    with pytest.raises(RuntimeError):
        torch.ops._C.qwen4_exp_hc_up_gate_mix_fused(
            out_bf16.to(torch.float16), lowrank_bf16, xn_bf16, w_up_fp16
        )
    w_down_fp16 = torch.zeros(272, K, dtype=torch.float16, device="cuda")
    partial = hc_ops._hc_fused_partial_workspace(xn_bf16.get_device())
    with pytest.raises(RuntimeError):
        torch.ops._C.qwen4_exp_hc_down_silu_fused(
            lowrank_bf16, None, xn_bf16, w_down_fp16, partial
        )
    out_fp16 = torch.empty(4, HIDDEN, dtype=torch.float16, device="cuda")
    with pytest.raises(RuntimeError):
        torch.ops._C.qwen4_exp_hc_up_gate_mix_fused(
            out_fp16, lowrank_bf16.to(torch.float16), xn_bf16, w_up_fp16
        )


@requires_hc_fused_ops
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("num_tokens", [1, 17, 32])
def test_hc_fused_cuda_graph_small_m(
    num_tokens: int, dtype: torch.dtype, monkeypatch
) -> None:
    hc_ops.warmup_hc_fused()
    new_partial = hc_ops._hc_fused_new_partial
    capture_partials: list[int] = []

    def track_capture_partial(device: int) -> torch.Tensor:
        partial = new_partial(device)
        if torch.cuda.is_current_stream_capturing():
            capture_partials.append(partial.data_ptr())
        return partial

    monkeypatch.setattr(hc_ops, "_hc_fused_new_partial", track_capture_partial)

    gen = torch.Generator(device="cuda").manual_seed(100 + num_tokens)
    kwargs = dict(dtype=dtype, device="cuda", generator=gen)
    xn = torch.randn(num_tokens, K, **kwargs)
    w_down = torch.randn(272, K, **kwargs) * K**-0.5
    w_up = torch.randn(K, RANK, **kwargs) * RANK**-0.5

    lowrank, injection = hc_ops.hc_down_silu_fused(xn, w_down, RANK, HC, combine=True)
    out = hc_ops.hc_up_gate_mix_fused(lowrank, xn, w_up, HC, HIDDEN)
    torch.accelerator.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_lowrank, graph_injection = hc_ops.hc_down_silu_fused(
            xn, w_down, RANK, HC, combine=True
        )
        graph_out = hc_ops.hc_up_gate_mix_fused(graph_lowrank, xn, w_up, HC, HIDDEN)
    assert capture_partials
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(graph_lowrank, lowrank)
    assert torch.equal(graph_injection, injection)
    assert torch.equal(graph_out, out)


@requires_hc_fused_ops
@pytest.mark.parametrize("dtype", DTYPES)
def test_hc_fused_cuda_graphs_use_separate_workspaces(
    dtype: torch.dtype, monkeypatch
) -> None:
    hc_ops.warmup_hc_fused()
    gen = torch.Generator(device="cuda").manual_seed(314)
    kwargs = dict(dtype=dtype, device="cuda")
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    graphs = []
    capture_ptr_sets: list[set[int]] = []
    for _ in range(2):
        xn = torch.randn(32, K, generator=gen, **kwargs)
        w_down = torch.randn(272, K, generator=gen, **kwargs) * K**-0.5
        w_up = torch.randn(K, RANK, generator=gen, **kwargs) * RANK**-0.5
        lowrank, injection = hc_ops.hc_down_silu_fused(
            xn, w_down, RANK, HC, combine=True
        )
        out = hc_ops.hc_up_gate_mix_fused(lowrank, xn, w_up, HC, HIDDEN)
        torch.accelerator.synchronize()

        capture_ptrs: set[int] = set()
        new_partial = hc_ops._hc_fused_new_partial

        def track_partial(
            device: int, _ptrs=capture_ptrs, _new_partial=new_partial
        ) -> torch.Tensor:
            partial = _new_partial(device)
            if torch.cuda.is_current_stream_capturing():
                _ptrs.add(partial.data_ptr())
            return partial

        with monkeypatch.context() as patch:
            patch.setattr(hc_ops, "_hc_fused_new_partial", track_partial)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_lowrank, graph_injection = hc_ops.hc_down_silu_fused(
                    xn, w_down, RANK, HC, combine=True
                )
                graph_out = hc_ops.hc_up_gate_mix_fused(
                    graph_lowrank, xn, w_up, HC, HIDDEN
                )
        assert capture_ptrs
        capture_ptr_sets.append(capture_ptrs)
        graphs.append(
            (
                graph,
                graph_lowrank,
                graph_injection,
                graph_out,
                lowrank,
                injection,
                out,
                xn,
                w_down,
                w_up,
            )
        )
    assert capture_ptr_sets[0].isdisjoint(capture_ptr_sets[1])
    for _ in range(10):
        for stream, graph_tuple in zip(streams, graphs):
            graph = graph_tuple[0]
            with torch.cuda.stream(stream):
                graph.replay()
        torch.accelerator.synchronize()
        for graph_tuple in graphs:
            (
                _,
                graph_lowrank,
                graph_injection,
                graph_out,
                lowrank,
                injection,
                out,
                *_,
            ) = graph_tuple
            assert torch.equal(graph_lowrank, lowrank)
            assert torch.equal(graph_injection, injection)
            assert torch.equal(graph_out, out)


@requires_hc_fused_ops
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("num_tokens", [64, 128, 192, 256, 288])
def test_hc_fused_cuda_graph_large_m(num_tokens: int, dtype: torch.dtype) -> None:
    hc_ops.warmup_hc_fused()
    gen = torch.Generator(device="cuda").manual_seed(200 + num_tokens)
    kwargs = dict(dtype=dtype, device="cuda", generator=gen)
    lowrank = torch.randn(num_tokens, RANK, **kwargs)
    xn = torch.randn(num_tokens, K, **kwargs)
    w_up = torch.randn(K, RANK, **kwargs) * RANK**-0.5

    out = hc_ops.hc_up_gate_mix_large_fused(lowrank, xn, w_up, HC, HIDDEN)
    torch.accelerator.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = hc_ops.hc_up_gate_mix_large_fused(lowrank, xn, w_up, HC, HIDDEN)
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(graph_out, out)


@requires_hc_fused_ops
@pytest.mark.parametrize("dtype", DTYPES)
def test_gated_residual_fused_matches_reference(
    monkeypatch, qwen4_dist, dtype: torch.dtype
) -> None:
    from vllm.models.qwen4_exp.nvidia import hyperconnection

    module = _make_gated_residual(dtype=dtype)
    _disable_specialized_paths(module)
    assert module.input_mix_weight_down_block_inject.weight.dtype == dtype
    assert module.input_mix_weight_up.weight.dtype == dtype
    tol = _tol(dtype)

    small_calls: list[str] = []
    large_calls: list[str] = []
    original_down = hyperconnection.hc_down_silu_fused
    original_up = hyperconnection.hc_up_gate_mix_fused
    original_large = hyperconnection.hc_up_gate_mix_large_fused

    def spy_down(*args, **kwargs):
        small_calls.append("down")
        return original_down(*args, **kwargs)

    def spy_up(*args, **kwargs):
        small_calls.append("up")
        return original_up(*args, **kwargs)

    def spy_large(*args, **kwargs):
        large_calls.append("large")
        return original_large(*args, **kwargs)

    monkeypatch.setattr(hyperconnection, "hc_down_silu_fused", spy_down)
    monkeypatch.setattr(hyperconnection, "hc_up_gate_mix_fused", spy_up)
    monkeypatch.setattr(hyperconnection, "hc_up_gate_mix_large_fused", spy_large)

    gen = torch.Generator(device="cuda").manual_seed(3)
    for num_tokens in (1, 4, 32):
        small_calls.clear()
        large_calls.clear()
        x = torch.randn(num_tokens, K, dtype=dtype, device="cuda", generator=gen)
        hidden, block_input, injection = module.mix(x)
        assert small_calls == ["down", "up"]
        assert not large_calls
        ref_hidden, ref_block, ref_injection = _reference_mix(module, x)
        assert torch.equal(hidden, ref_hidden)
        torch.testing.assert_close(block_input, ref_block, **tol)
        torch.testing.assert_close(injection, ref_injection, **tol)

    for num_tokens in (33, 64, 96, 128, 193, 256, 288):
        small_calls.clear()
        large_calls.clear()
        x = torch.randn(num_tokens, K, dtype=dtype, device="cuda", generator=gen)
        _, block_input, injection = module.mix(x)
        assert not small_calls
        assert large_calls == ["large"]
        _, ref_block, ref_injection = _reference_mix(module, x)
        torch.testing.assert_close(block_input, ref_block, **tol)
        torch.testing.assert_close(injection, ref_injection, **tol)

    # M=257 has a narrow tail and must fall back to eager.
    small_calls.clear()
    large_calls.clear()
    x = torch.randn(257, K, dtype=dtype, device="cuda", generator=gen)
    _, block_input, injection = module.mix(x)
    assert not small_calls
    assert not large_calls
    _, ref_block, ref_injection = _reference_mix(module, x)
    torch.testing.assert_close(block_input, ref_block, **tol)
    torch.testing.assert_close(injection, ref_injection, **tol)


@requires_hc_fused_ops
@pytest.mark.parametrize("dtype", DTYPES)
def test_gated_residual_fused_separate_combine(
    monkeypatch, qwen4_dist, dtype: torch.dtype
) -> None:
    from vllm.models.qwen4_exp.nvidia import hyperconnection

    module = _make_gated_residual(use_combine=False, dtype=dtype)
    _disable_specialized_paths(module)
    calls: list[str] = []
    original_down = hyperconnection.hc_down_silu_fused
    original_up = hyperconnection.hc_up_gate_mix_fused
    original_large = hyperconnection.hc_up_gate_mix_large_fused

    def spy_down(*args, **kwargs):
        calls.append("down")
        return original_down(*args, **kwargs)

    def spy_up(*args, **kwargs):
        calls.append("up")
        return original_up(*args, **kwargs)

    def spy_large(*args, **kwargs):
        calls.append("large")
        return original_large(*args, **kwargs)

    monkeypatch.setattr(hyperconnection, "hc_down_silu_fused", spy_down)
    monkeypatch.setattr(hyperconnection, "hc_up_gate_mix_fused", spy_up)
    monkeypatch.setattr(hyperconnection, "hc_up_gate_mix_large_fused", spy_large)

    gen = torch.Generator(device="cuda").manual_seed(4)
    for num_tokens in (1, 17, 32, 64):
        calls.clear()
        x = torch.randn(num_tokens, K, dtype=dtype, device="cuda", generator=gen)
        hidden, block_input, injection = module.mix(x)
        assert injection is None
        if num_tokens <= 32:
            assert calls == ["down", "up"]
        else:
            assert calls == ["large"]
        ref_hidden, ref_block, ref_injection = _reference_mix(module, x)
        assert torch.equal(hidden, ref_hidden)
        assert ref_injection is None
        torch.testing.assert_close(block_input, ref_block, **_tol(dtype))


@pytest.mark.parametrize("device_type", ["meta", "cpu"])
def test_gated_residual_init_does_not_probe_fused_device(
    monkeypatch, qwen4_dist, device_type: str
) -> None:
    from vllm.models.qwen4_exp.common.hyperconnection import (
        HyperConnectionConfig,
    )
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

    def fail_if_probed(*args, **kwargs):
        raise AssertionError("fused device capability probed during __init__")

    monkeypatch.setattr(hc_ops, "hc_fused_available", fail_if_probed)
    config = HyperConnectionConfig(
        hc_count=HC,
        hidden_size=HIDDEN,
        params_dtype=torch.float16,
        hc_lowrank=RANK,
        rms_norm_eps=1e-6,
        hc_per_branch_norm=True,
    )
    with torch.device(device_type):
        module = GatedResidual(config)
    assert module.input_mix_weight_up.weight.device.type == device_type


@pytest.mark.parametrize(
    ("dtype", "expected_triton"),
    [
        (torch.float32, False),
        (torch.float16, True),
        (torch.bfloat16, True),
    ],
)
def test_gated_residual_down_triton_requires_half_dtype(
    monkeypatch, qwen4_dist, dtype: torch.dtype, expected_triton: bool
) -> None:
    from vllm.models.qwen4_exp.common.hyperconnection import (
        HyperConnectionConfig,
    )
    from vllm.models.qwen4_exp.nvidia import hyperconnection

    fake_platform = _fake_platform((8, 0))
    monkeypatch.setattr(hyperconnection, "current_platform", fake_platform)
    monkeypatch.setattr(hc_ops, "current_platform", fake_platform)
    monkeypatch.setattr(
        hyperconnection, "hc_up_gate_mix_small_m_supported", lambda *_: False
    )
    config = HyperConnectionConfig(
        hc_count=HC,
        hidden_size=HIDDEN,
        params_dtype=dtype,
        hc_lowrank=RANK,
        rms_norm_eps=1e-6,
        hc_per_branch_norm=True,
    )
    with torch.device("meta"):
        module = hyperconnection.GatedResidual(config)
    assert module._use_hc_down_silu_triton is expected_triton


@requires_hc_fused_ops
def test_gated_residual_fused_lora_and_batch_invariant_fallbacks(
    monkeypatch, qwen4_dist
) -> None:
    from vllm.models.qwen4_exp.nvidia import hyperconnection

    calls: list[str] = []
    original_down = hyperconnection.hc_down_silu_fused
    original_up = hyperconnection.hc_up_gate_mix_fused
    original_large = hyperconnection.hc_up_gate_mix_large_fused

    def spy_down(*args, **kwargs):
        calls.append("down")
        return original_down(*args, **kwargs)

    def spy_up(*args, **kwargs):
        calls.append("up")
        return original_up(*args, **kwargs)

    def spy_large(*args, **kwargs):
        calls.append("large")
        return original_large(*args, **kwargs)

    def fail_triton(*args, **kwargs):
        raise AssertionError("legacy Triton down kernel skipped the LoRA delta")

    monkeypatch.setattr(hyperconnection, "hc_down_silu_fused", spy_down)
    monkeypatch.setattr(hyperconnection, "hc_up_gate_mix_fused", spy_up)
    monkeypatch.setattr(hyperconnection, "hc_up_gate_mix_large_fused", spy_large)
    monkeypatch.setattr(hyperconnection, "hc_down_silu_triton", fail_triton)

    module = _make_gated_residual()
    _disable_specialized_paths(module)
    gen = torch.Generator(device="cuda").manual_seed(5)
    x = torch.randn(4, K, dtype=torch.float16, device="cuda", generator=gen)

    # LoRA (non-plain Linear wrapper) disables the fused and Triton paths and
    # must apply the adapter delta through the wrapped module.
    original_up_linear = module.input_mix_weight_up
    original_down_linear = module.input_mix_weight_down_block_inject
    # Simulate a device where the legacy Triton down path would be eligible.
    module._use_hc_down_silu_triton = True
    wrapped_up = _WrappedLinear(original_up_linear, 7)
    wrapped_down = _WrappedLinear(original_down_linear, 9)
    module.input_mix_weight_up = wrapped_up
    module.input_mix_weight_down_block_inject = wrapped_down
    _, block_input, injection = module.mix(x)
    assert not calls
    down_eff = wrapped_down.weight + wrapped_down.delta
    up_eff = wrapped_up.weight + wrapped_up.delta
    _, ref_block, ref_injection = _reference_mix(
        module, x, down_weight=down_eff, up_weight=up_eff
    )
    torch.testing.assert_close(block_input, ref_block, **TOL)
    torch.testing.assert_close(injection, ref_injection, **TOL)
    _, base_block, _ = _reference_mix(
        module,
        x,
        down_weight=original_down_linear.weight,
        up_weight=original_up_linear.weight,
    )
    assert not torch.allclose(block_input, base_block, **TOL)
    module.input_mix_weight_up = original_up_linear
    module.input_mix_weight_down_block_inject = original_down_linear
    _disable_specialized_paths(module)
    calls.clear()

    # Batch invariant mode disables the fused path.
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    _, block_input, injection = module.mix(x)
    assert not calls
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")

    # Missing ops disable selection at runtime.
    monkeypatch.setattr(hc_ops, "_hc_fused_ops_available", lambda: False)
    _, block_input, injection = module.mix(x)
    assert not calls
    monkeypatch.setattr(hc_ops, "_hc_fused_ops_available", lambda: True)

    # Unsupported capability disables selection at runtime.
    monkeypatch.setattr(hc_ops, "current_platform", _fake_platform((7, 0)))
    _, block_input, injection = module.mix(x)
    assert not calls


@requires_hc_fused_ops
def test_gated_residual_separate_combine_lora_fallback(monkeypatch, qwen4_dist) -> None:
    from vllm.models.qwen4_exp.nvidia import hyperconnection

    calls: list[str] = []

    def fail_fused(*args, **kwargs):
        calls.append("fused")
        raise AssertionError("legacy Triton down kernel skipped the LoRA delta")

    monkeypatch.setattr(hyperconnection, "hc_down_silu_fused", fail_fused)
    monkeypatch.setattr(hyperconnection, "hc_up_gate_mix_fused", fail_fused)
    monkeypatch.setattr(hyperconnection, "hc_up_gate_mix_large_fused", fail_fused)

    module = _make_gated_residual(use_combine=False)
    _disable_specialized_paths(module)
    original_up_linear = module.input_mix_weight_up
    original_down_linear = module.input_mix_weight_down
    wrapped_up = _WrappedLinear(original_up_linear, 11)
    wrapped_down = _WrappedLinear(original_down_linear, 13)
    module.input_mix_weight_up = wrapped_up
    module.input_mix_weight_down = wrapped_down

    gen = torch.Generator(device="cuda").manual_seed(6)
    x = torch.randn(4, K, dtype=torch.float16, device="cuda", generator=gen)
    _, block_input, injection = module.mix(x)
    assert not calls
    assert injection is None
    down_eff = wrapped_down.weight + wrapped_down.delta
    up_eff = wrapped_up.weight + wrapped_up.delta
    _, ref_block, ref_injection = _reference_mix(
        module, x, down_weight=down_eff, up_weight=up_eff
    )
    assert ref_injection is None
    torch.testing.assert_close(block_input, ref_block, **TOL)
    _, base_block, _ = _reference_mix(
        module,
        x,
        down_weight=original_down_linear.weight,
        up_weight=original_up_linear.weight,
    )
    assert not torch.allclose(block_input, base_block, **TOL)


def test_warmup_hc_fused_skips_without_cuda(monkeypatch) -> None:
    monkeypatch.setattr(
        hc_ops, "current_platform", _fake_platform((8, 0), is_cuda=False)
    )
    monkeypatch.setattr(
        hc_ops.torch.accelerator,
        "current_device_index",
        lambda: (_ for _ in ()).throw(
            AssertionError("device index queried without CUDA")
        ),
    )
    hc_ops.warmup_hc_fused()


@requires_hc_fused_ops
def test_hc_up_gate_mix_large_fused_op_validates_inputs() -> None:
    kwargs = dict(dtype=torch.float16, device="cuda")
    num_tokens = 64
    lowrank = torch.zeros(num_tokens, RANK, **kwargs)
    xn = torch.zeros(num_tokens, K, **kwargs)
    w_up = torch.zeros(K, RANK, **kwargs)
    out = torch.empty(num_tokens, HIDDEN, **kwargs)
    op = torch.ops._C.qwen4_exp_hc_up_gate_mix_large_fused

    with pytest.raises(RuntimeError, match="must have the same dtype"):
        op(out, lowrank.to(torch.bfloat16), xn, w_up)
    with pytest.raises(RuntimeError, match="must be a CUDA tensor"):
        op(out, lowrank, xn.cpu(), w_up)
    with pytest.raises(RuntimeError, match="num_tokens must be >= 33"):
        op(
            torch.empty(32, HIDDEN, **kwargs),
            torch.zeros(32, RANK, **kwargs),
            torch.zeros(32, K, **kwargs),
            w_up,
        )
    with pytest.raises(RuntimeError, match="expected xn"):
        op(out, lowrank, xn, torch.zeros(K, RANK + 1, **kwargs))
    with pytest.raises(RuntimeError, match="expected xn"):
        op(torch.empty(num_tokens, HIDDEN + 1, **kwargs), lowrank, xn, w_up)

    # Non-contiguous lowrank/w_up/out and invalid xn strides.
    with pytest.raises(RuntimeError, match="contiguous with 16-byte aligned xn rows"):
        op(
            out,
            torch.zeros(num_tokens, RANK + 8, **kwargs)[:, :RANK],
            xn,
            w_up,
        )
    with pytest.raises(RuntimeError, match="contiguous with 16-byte aligned xn rows"):
        op(
            out,
            lowrank,
            xn,
            torch.zeros(K, RANK + 8, **kwargs)[:, :RANK],
        )
    with pytest.raises(RuntimeError, match="contiguous with 16-byte aligned xn rows"):
        op(
            torch.empty(num_tokens, HIDDEN * 2, **kwargs)[:, :HIDDEN],
            lowrank,
            xn,
            w_up,
        )
    with pytest.raises(RuntimeError, match="contiguous with 16-byte aligned xn rows"):
        op(out, lowrank, torch.zeros(K, num_tokens, **kwargs).t(), w_up)
    with pytest.raises(RuntimeError, match="contiguous with 16-byte aligned xn rows"):
        op(out, lowrank, torch.zeros(num_tokens, K + 1, **kwargs)[:, :K], w_up)

    # 16-byte alignment: slicing a flat buffer by one element misaligns rows.
    storage = torch.zeros(num_tokens * K + 1, **kwargs)
    misaligned_xn = storage[1:].view(num_tokens, K)
    assert misaligned_xn.is_contiguous()
    assert misaligned_xn.data_ptr() % 16 != 0
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        op(out, lowrank, misaligned_xn, w_up)

    if torch.accelerator.device_count() >= 2:
        with pytest.raises(RuntimeError, match="same device"):
            op(out, lowrank.to("cuda:1"), xn, w_up)


def _record_gated_residual(monkeypatch, module):
    records: list[tuple[object, dict]] = []

    class _RecordingGatedResidual(torch.nn.Module):
        def __init__(self, config, **kwargs) -> None:
            super().__init__()
            records.append((config, kwargs))

    monkeypatch.setattr(module, "GatedResidual", _RecordingGatedResidual)
    return records


def _fake_qwen4_vllm_config(
    *, dtype: torch.dtype, text_config: object | None = None
) -> SimpleNamespace:
    config = text_config or SimpleNamespace(
        hidden_size=HIDDEN,
        hc_count=HC,
        hc_lowrank=RANK,
        rms_norm_eps=1e-6,
        vocab_size=128,
        ple_layer_ids=[],
        layer_types=[],
        num_hidden_layers=1,
    )
    parallel_config = SimpleNamespace(
        tensor_parallel_size=1,
        use_sequence_parallel_moe=False,
        enable_hc_sp=False,
        enable_eplb=False,
        all2all_backend="allgather_reducescatter",
        eplb_config=SimpleNamespace(num_redundant_experts=0),
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=config, dtype=dtype),
        quant_config=None,
        parallel_config=parallel_config,
        kernel_config=SimpleNamespace(moe_backend="triton"),
        speculative_config=None,
    )


def _dummy_module(*args, **kwargs) -> torch.nn.Module:
    return torch.nn.Module()


def test_decoder_layer_hyper_connection_uses_model_dtype(monkeypatch) -> None:
    from vllm.models.qwen4_exp.nvidia import model as model_module

    vllm_config = _fake_qwen4_vllm_config(dtype=torch.float16)
    records = _record_gated_residual(monkeypatch, model_module)
    monkeypatch.setattr(model_module, "QwenGatedDeltaNetAttention", _dummy_module)
    monkeypatch.setattr(model_module, "Qwen4ExpSparseMoeBlock", _dummy_module)

    layer = model_module.Qwen4ExpDecoderLayer(
        vllm_config, layer_type="linear_attention", prefix="model.layers.0"
    )

    assert layer.attn_hyper_connection is not None
    assert [config.params_dtype for config, _ in records] == [
        torch.float16,
        torch.float16,
    ]


def test_model_hyper_connection_uses_model_dtype(monkeypatch) -> None:
    from vllm.models.qwen4_exp.nvidia import model as model_module

    vllm_config = _fake_qwen4_vllm_config(dtype=torch.float16)
    records = _record_gated_residual(monkeypatch, model_module)
    monkeypatch.setattr(
        model_module,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(model_module, "VocabParallelEmbedding", _dummy_module)
    monkeypatch.setattr(
        model_module,
        "make_layers",
        lambda *args, **kwargs: (0, 0, torch.nn.ModuleList()),
    )
    monkeypatch.setattr(
        model_module,
        "get_fused_shared_expert_layers",
        lambda *args, **kwargs: frozenset(),
    )
    monkeypatch.setattr(
        model_module,
        "make_empty_intermediate_tensors_factory",
        lambda *args, **kwargs: None,
    )

    model_module.Qwen4ExpModel(vllm_config=vllm_config, prefix="model")

    assert [config.params_dtype for config, _ in records] == [torch.float16]
    assert records[0][1]["use_combine"] is False


def test_mtp_hyper_connection_uses_draft_dtype(monkeypatch) -> None:
    import contextlib

    from vllm.models.qwen4_exp.nvidia import mtp as mtp_module

    target_config = _fake_qwen4_vllm_config(dtype=torch.float16)
    draft_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=target_config.model_config.hf_text_config,
            dtype=torch.bfloat16,
        ),
        quant_config=None,
        parallel_config=target_config.parallel_config,
    )
    records = _record_gated_residual(monkeypatch, mtp_module)
    monkeypatch.setattr(
        mtp_module, "_make_draft_vllm_config", lambda *args, **kwargs: draft_config
    )
    monkeypatch.setattr(
        mtp_module,
        "set_current_vllm_config",
        lambda *args, **kwargs: contextlib.nullcontext(),
    )
    monkeypatch.setattr(mtp_module, "ColumnParallelLinear", _dummy_module)
    monkeypatch.setattr(mtp_module, "Qwen4ExpDecoderLayer", _dummy_module)
    monkeypatch.setattr(mtp_module, "GemmaRMSNorm", _dummy_module)
    monkeypatch.setattr(
        mtp_module,
        "get_fused_shared_expert_layers",
        lambda *args, **kwargs: frozenset(),
    )
    monkeypatch.setattr(
        mtp_module,
        "make_empty_intermediate_tensors_factory",
        lambda *args, **kwargs: None,
    )

    mtp_module.Qwen4ExpMultiTokenPredictor(vllm_config=target_config, prefix="mtp")

    assert [config.params_dtype for config, _ in records] == [torch.bfloat16]
    assert records[0][1]["use_combine"] is False


def test_warmup_hook_reads_nested_text_config(monkeypatch) -> None:
    import vllm.model_executor.warmup.qwen4_exp_qsa_warmup as warmup_module
    import vllm.models.qwen4_exp.nvidia.hyperconnection  # noqa: F401
    import vllm.models.qwen4_exp.nvidia.ops.hc as hc_ops

    calls: list[tuple[int | None, torch.dtype | None, dict]] = []
    monkeypatch.setattr(
        hc_ops,
        "warmup_hc_fused",
        lambda device_index=None, *, model_dtype=None, **model_shape: calls.append(
            (device_index, model_dtype, model_shape)
        ),
    )
    text_config = SimpleNamespace(hidden_size=HIDDEN, hc_lowrank=RANK, hc_count=HC)
    config_cases = [
        SimpleNamespace(
            hf_config=SimpleNamespace(text_config=text_config),
        ),
        SimpleNamespace(
            hf_config=SimpleNamespace(hidden_size=HIDDEN, hc_lowrank=RANK, hc_count=HC),
            hf_text_config=text_config,
        ),
    ]
    for model_config in config_cases:
        calls.clear()
        warmup_module.qwen4_hc_fused_warmup(
            device_index=2, model_dtype=torch.float16, model_config=model_config
        )
        assert calls == [
            (
                2,
                torch.float16,
                {"hidden_size": HIDDEN, "hc_lowrank": RANK, "hc_count": HC},
            )
        ]


@requires_hc_fused_ops
def test_warmup_hook_and_workspace(monkeypatch) -> None:
    import vllm.model_executor.warmup.qwen4_exp_qsa_warmup as warmup_module
    import vllm.models.qwen4_exp.nvidia.hyperconnection  # noqa: F401

    device_index = torch.accelerator.current_device_index()
    original_warmup = hc_ops.warmup_hc_fused
    original_warmup(device_index=device_index)
    workspace = hc_ops._hc_fused_partial_workspace(
        device_index, hc_ops._hc_fused_stream_id(device_index)
    )
    assert workspace.dtype == torch.float32
    assert workspace.numel() == 24 * 32 * 272
    assert workspace.data_ptr() % 32 == 0
    assert (
        hc_ops._hc_fused_partial_workspace(
            device_index, hc_ops._hc_fused_stream_id(device_index)
        )
        is workspace
    )

    calls: list[tuple[int | None, torch.dtype | None, dict]] = []
    monkeypatch.setattr(
        hc_ops,
        "warmup_hc_fused",
        lambda device_index=None, *, model_dtype=None, **model_shape: calls.append(
            (device_index, model_dtype, model_shape)
        ),
    )
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(hidden_size=HIDDEN, hc_lowrank=RANK, hc_count=HC)
    )
    warmup_module.qwen4_hc_fused_warmup(
        device_index=2, model_dtype=torch.float16, model_config=model_config
    )
    assert calls == [
        (
            2,
            torch.float16,
            {"hidden_size": HIDDEN, "hc_lowrank": RANK, "hc_count": HC},
        )
    ]
    calls.clear()
    # The QSA warmup skips work when its modules are not imported.
    monkeypatch.setitem(sys.modules, "vllm.models.qwen4_exp.nvidia.qsa_indexer", None)
    monkeypatch.setitem(sys.modules, "vllm.models.qwen4_exp.nvidia.qsa", None)
    warmup_module.qwen4_exp_qsa_triton_warmup(worker=object())
    assert calls == []

    # Batch-invariant mode skips the fused kernels without raising, allocating
    # the eager workspace, or launching any specialized kernel.
    partial_calls: list[tuple[object, ...]] = []
    kernel_calls: list[str] = []
    with monkeypatch.context() as m:
        m.setenv("VLLM_BATCH_INVARIANT", "1")
        m.setattr(
            hc_ops,
            "_hc_fused_stream_workspace",
            lambda *args: partial_calls.append(args),
        )
        for name in (
            "hc_down_silu_fused",
            "hc_up_gate_mix_fused",
            "hc_up_gate_mix_large_fused",
        ):
            m.setattr(
                hc_ops, name, lambda *a, _name=name, **k: kernel_calls.append(_name)
            )
        original_warmup(device_index=device_index)
    assert partial_calls == []
    assert kernel_calls == []


@requires_hc_fused_ops
def test_warmup_hc_fused_filters_model_dtype(monkeypatch) -> None:
    device_index = torch.accelerator.current_device_index()
    warmed: list[torch.dtype] = []
    original_down = hc_ops.hc_down_silu_fused
    original_up = hc_ops.hc_up_gate_mix_fused
    original_large = hc_ops.hc_up_gate_mix_large_fused

    def record(dtype: torch.dtype, fn, *args, **kwargs):
        warmed.append(dtype)
        return fn(*args, **kwargs)

    monkeypatch.setattr(
        hc_ops,
        "hc_down_silu_fused",
        lambda *a, **k: record(a[0].dtype, original_down, *a, **k),
    )
    monkeypatch.setattr(
        hc_ops,
        "hc_up_gate_mix_fused",
        lambda *a, **k: record(a[0].dtype, original_up, *a, **k),
    )
    monkeypatch.setattr(
        hc_ops,
        "hc_up_gate_mix_large_fused",
        lambda *a, **k: record(a[0].dtype, original_large, *a, **k),
    )
    hc_ops.warmup_hc_fused(device_index=device_index, model_dtype=torch.float16)
    assert warmed
    assert set(warmed) == {torch.float16}

    warmed.clear()
    monkeypatch.setattr(
        hc_ops,
        "hc_fused_available",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("unsupported configuration should skip warmup")
        ),
    )
    hc_ops.warmup_hc_fused(device_index=device_index, model_dtype=torch.float8_e4m3fn)
    hc_ops.warmup_hc_fused(device_index=device_index, hidden_size=4096)
    hc_ops.warmup_hc_fused(device_index=device_index, hc_lowrank=128)
    hc_ops.warmup_hc_fused(device_index=device_index, hc_count=2)
    assert warmed == []
