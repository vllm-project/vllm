# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which ROCm architectures and KV cache dtypes HYV4 Flash accepts."""

import pytest

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="HYV4 Flash ROCm path requires ROCm"
)


def _validate(monkeypatch, arch: str, cache_dtype: str) -> None:
    import vllm.platforms.rocm as rocm
    from vllm.models.hy_v4_flash.amd.attention import validate_rocm_kv_cache_dtype

    monkeypatch.setattr(rocm, "on_gfx942", lambda: arch == "gfx942")
    monkeypatch.setattr(rocm, "on_gfx950", lambda: arch == "gfx950")
    validate_rocm_kv_cache_dtype(cache_dtype)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("cache_dtype", ["auto", "bfloat16"])
def test_bf16_kv_cache_is_accepted(monkeypatch, arch, cache_dtype):
    _validate(monkeypatch, arch, cache_dtype)


def test_fp8_ds_mla_is_accepted_on_gfx950(monkeypatch):
    _validate(monkeypatch, "gfx950", "fp8_ds_mla")


def test_fp8_ds_mla_is_rejected_on_gfx942(monkeypatch):
    with pytest.raises(NotImplementedError, match="fp8_ds_mla requires gfx950"):
        _validate(monkeypatch, "gfx942", "fp8_ds_mla")


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("cache_dtype", ["fp8", "fp8_e4m3"])
def test_per_tensor_fp8_kv_cache_is_rejected(monkeypatch, arch, cache_dtype):
    with pytest.raises(ValueError, match="BF16 or fp8_ds_mla"):
        _validate(monkeypatch, arch, cache_dtype)


@pytest.mark.parametrize("cache_dtype", ["auto", "fp8_ds_mla"])
def test_other_rocm_archs_are_rejected(monkeypatch, cache_dtype):
    with pytest.raises(NotImplementedError, match="requires gfx942 or gfx950"):
        _validate(monkeypatch, "gfx90a", cache_dtype)
