# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KDA prefill core selection (CPU): the `MambaConfig.prefill_backend` values,
which cores the KDA layer may run (explicitly or inside the Kimi K3
`sm107_specialized` prefill backend), the decode-only role policy, the
persistent core's checkpoint precondition and the shipped extension sources."""

import os
from types import SimpleNamespace

import pytest
import torch

from vllm.config.mamba import KDA_PREFILL_CORES, MambaBackendEnum, MambaConfig

ALL_CORES = frozenset({"cudnn_frost", "kda_persistent", "flashkda_segscan"})


@pytest.fixture
def sm10x(monkeypatch):
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda family: True
    )


@pytest.fixture
def not_sm10x(monkeypatch):
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda family: False
    )


def test_default_prefill_backend_is_stock():
    assert MambaConfig().prefill_backend == MambaBackendEnum.TRITON
    assert MambaConfig().prefill_backend not in KDA_PREFILL_CORES


@pytest.mark.parametrize("value", sorted(ALL_CORES))
def test_kda_core_values_parse(sm10x, value):
    config = MambaConfig(prefill_backend=value)
    assert config.prefill_backend.value == value
    assert config.prefill_backend in KDA_PREFILL_CORES


@pytest.mark.parametrize("value", sorted(ALL_CORES))
def test_kda_core_values_need_sm10x(not_sm10x, value):
    with pytest.raises(ValueError, match="SM10x"):
        MambaConfig(prefill_backend=value)


@pytest.mark.parametrize("value", sorted(ALL_CORES))
def test_kda_core_is_not_an_ssu_backend(value):
    with pytest.raises(ValueError, match="--mamba-prefill-backend"):
        MambaConfig(backend=value)


def _vllm_config(prefill_backend=MambaBackendEnum.TRITON, kv_role=None):
    kv_transfer_config = None
    if kv_role is not None:
        kv_transfer_config = SimpleNamespace(
            is_kv_consumer=kv_role in ("kv_consumer", "kv_both"),
            is_kv_producer=kv_role in ("kv_producer", "kv_both"),
        )
    return SimpleNamespace(
        mamba_config=SimpleNamespace(prefill_backend=prefill_backend),
        kv_transfer_config=kv_transfer_config,
    )


@pytest.mark.parametrize(
    ("kv_role", "wanted"),
    [
        (None, True),
        ("kv_producer", True),
        ("kv_both", True),
        ("kv_consumer", False),
    ],
)
def test_segscan_wanted_by_role(kv_role, wanted):
    from vllm.models.kimi_k3.nvidia.ops import kda_segscan

    assert kda_segscan.wanted(_vllm_config(kv_role=kv_role)) is wanted


def test_cores_off_by_default():
    from vllm.models.kimi_k3.nvidia.kda import resolve_kda_prefill_cores

    assert resolve_kda_prefill_cores(_vllm_config(), "flashkda", 128, False) == (
        frozenset(),
        False,
    )


def test_specialized_prefill_selects_every_core():
    from vllm.models.kimi_k3.nvidia.kda import resolve_kda_prefill_cores

    assert resolve_kda_prefill_cores(_vllm_config(), "flashkda", 128, True) == (
        ALL_CORES,
        False,
    )


@pytest.mark.parametrize("backend", ["triton", "flashinfer"])
def test_specialized_prefill_keeps_other_kda_backends(backend):
    from vllm.models.kimi_k3.nvidia.kda import resolve_kda_prefill_cores

    assert resolve_kda_prefill_cores(_vllm_config(), backend, 128, True) == (
        frozenset(),
        False,
    )


def test_specialized_prefill_decode_only_instance_runs_flashkda():
    from vllm.models.kimi_k3.nvidia.kda import resolve_kda_prefill_cores

    config = _vllm_config(kv_role="kv_consumer")
    assert resolve_kda_prefill_cores(config, "flashkda", 128, True) == (
        frozenset(),
        False,
    )


@pytest.mark.parametrize("core", KDA_PREFILL_CORES)
@pytest.mark.parametrize("specialized", [False, True])
def test_explicit_core(core, specialized):
    from vllm.models.kimi_k3.nvidia.kda import resolve_kda_prefill_cores

    # Explicit: that core only, also on a decode-only instance.
    config = _vllm_config(prefill_backend=core, kv_role="kv_consumer")
    assert resolve_kda_prefill_cores(config, "flashkda", 128, specialized) == (
        frozenset({core.value}),
        True,
    )


@pytest.mark.parametrize("core", KDA_PREFILL_CORES)
def test_explicit_core_needs_flashkda(core):
    from vllm.models.kimi_k3.nvidia.kda import resolve_kda_prefill_cores

    config = _vllm_config(prefill_backend=core)
    with pytest.raises(ValueError, match="FlashKDA"):
        resolve_kda_prefill_cores(config, "triton", 128, False)
    with pytest.raises(ValueError, match="head_dim 64"):
        resolve_kda_prefill_cores(config, "flashkda", 64, False)


@pytest.mark.parametrize(
    ("lens", "cuts", "ok"),
    [
        ([300, 1029], None, True),
        ([300, 1029], [0, 0], True),
        ([300, 1029], [16, 1024], True),
        ([300, 1029], [300, 0], False),  # at the sequence end
        ([300, 1029], [16], False),  # one offset per sequence
    ],
)
def test_persistent_checkpoint_cuts_supported(lens, cuts, ok):
    from vllm.models.kimi_k3.nvidia.specialized_prefill import kda as sp_kda

    cu = torch.tensor([0, *lens], dtype=torch.int32).cumsum(0)
    assert sp_kda.checkpoint_cuts_supported(cu, cuts) is ok


@pytest.mark.parametrize(
    ("lower_bound", "ok"), [(None, False), (-5.0, True), (-1.0, True), (-6.0, False)]
)
def test_persistent_needs_bounded_gate(monkeypatch, lower_bound, ok):
    from vllm.models.kimi_k3.nvidia.specialized_prefill import kda as sp_kda

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
    if ok:
        pytest.importorskip("cutlass")
    assert sp_kda.persistent_supported(torch.device("cuda"), lower_bound) is ok


def test_frost_unavailable_off_sm10x(monkeypatch):
    from vllm.models.kimi_k3.nvidia.specialized_prefill import kda as sp_kda

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    assert not sp_kda.frost_available(torch.device("cuda"))
    with pytest.raises(RuntimeError, match="SM10x"):
        sp_kda.require_frost(torch.device("cuda"))


def test_split_build_sources_ship():
    """Every source and header the split FlashKDA build compiles is in the tree,
    and nothing else under csrc is (the build digests exactly these)."""
    from vllm.models.kimi_k3.nvidia.ops import kda_segscan

    listed = {*kda_segscan._SOURCES, *kda_segscan._HEADERS}
    present = set()
    for root, _, files in os.walk(os.path.join(kda_segscan._SRC, "csrc")):
        for name in files:
            rel = os.path.relpath(os.path.join(root, name), kda_segscan._SRC)
            present.add(rel.replace(os.sep, "/"))
    assert listed == present
    assert os.path.isfile(os.path.join(kda_segscan._SRC, "LICENSE.FlashKDA"))
