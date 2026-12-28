# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks that AMD AttnRes does not import ROCm platform code off ROCm."""

import importlib
import subprocess
import sys
import textwrap
import types

import pytest
import torch

pytestmark = pytest.mark.cpu_test

_ATTN_RES = "vllm.models.kimi_k3.amd.ops.attn_res"
_LINEAR = "vllm.models.kimi_k3.amd.linear"
_ROCM = "vllm.platforms.rocm"


def test_import_attn_res_and_linear_skips_rocm_platform() -> None:
    # Fresh interpreter: pytest collection may already have imported ROCm.
    script = textwrap.dedent(
        f"""
        import sys
        import torch

        def _raise(*_args, **_kwargs):
            raise AssertionError("Torch not compiled with CUDA enabled")

        torch.cuda.get_device_properties = _raise

        import {_ATTN_RES}  # noqa: F401
        import {_LINEAR}  # noqa: F401

        assert {_ROCM!r} not in sys.modules
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_is_gfx950_false_on_non_rocm_without_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attn_res_mod = importlib.import_module(_ATTN_RES)
    monkeypatch.setattr(attn_res_mod.current_platform, "is_rocm", lambda: False)
    monkeypatch.delitem(sys.modules, _ROCM, raising=False)

    assert attn_res_mod._is_gfx950() is False
    assert _ROCM not in sys.modules


@pytest.mark.parametrize("on_gfx950", [True, False])
def test_is_gfx950_delegates_on_rocm(
    monkeypatch: pytest.MonkeyPatch, on_gfx950: bool
) -> None:
    attn_res_mod = importlib.import_module(_ATTN_RES)
    monkeypatch.setattr(attn_res_mod.current_platform, "is_rocm", lambda: True)
    fake_rocm = types.ModuleType(_ROCM)
    fake_rocm.on_gfx950 = lambda: on_gfx950
    monkeypatch.setitem(sys.modules, _ROCM, fake_rocm)

    assert attn_res_mod._is_gfx950() is on_gfx950


class _CaptureKernel:
    def __init__(self) -> None:
        self.kwargs: dict[str, object] = {}

    def __getitem__(self, _grid: tuple[int, ...]):
        def _launch(*_args: object, **kwargs: object) -> None:
            self.kwargs = kwargs

        return _launch


def _prefill_inputs(num_tokens: int = 256, hidden_size: int = 16):
    prefix = torch.zeros(num_tokens, hidden_size)
    blocks = torch.zeros(num_tokens, 2, hidden_size)
    weight = torch.ones(hidden_size)
    return prefix, blocks, weight


def _run_prefill(attn_res_mod, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    kernel = _CaptureKernel()
    monkeypatch.setattr(attn_res_mod, "_attn_res_kernel", kernel)
    monkeypatch.setattr(
        attn_res_mod.triton,
        "next_power_of_2",
        lambda n: 1 << (n - 1).bit_length(),
        raising=False,
    )
    prefix, blocks, weight = _prefill_inputs()
    attn_res_mod.attn_res(
        prefix,
        None,
        blocks,
        weight,
        weight,
        None,
        num_blocks=1,
        block_write_idx=-1,
        eps=1e-5,
        output_norm_eps=1e-5,
    )
    return kernel.kwargs


def test_attn_res_prefill_stream_false_on_non_rocm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attn_res_mod = importlib.import_module(_ATTN_RES)
    monkeypatch.setattr(attn_res_mod.current_platform, "is_rocm", lambda: False)
    monkeypatch.delitem(sys.modules, _ROCM, raising=False)

    kwargs = _run_prefill(attn_res_mod, monkeypatch)

    assert kwargs["STREAM"] is False
    assert _ROCM not in sys.modules


def test_attn_res_prefill_stream_true_on_rocm_gfx950(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attn_res_mod = importlib.import_module(_ATTN_RES)
    monkeypatch.setattr(attn_res_mod.current_platform, "is_rocm", lambda: True)
    fake_rocm = types.ModuleType(_ROCM)
    fake_rocm.on_gfx950 = lambda: True
    monkeypatch.setitem(sys.modules, _ROCM, fake_rocm)

    kwargs = _run_prefill(attn_res_mod, monkeypatch)

    assert kwargs["STREAM"] is True
