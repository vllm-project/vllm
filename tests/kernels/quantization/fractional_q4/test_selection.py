# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from itertools import pairwise

import pytest
import torch

from vllm.model_executor.kernels.linear.fractional_q4.amd.config import (
    select_schedule,
    validate_schedule,
    weight_layout,
)
from vllm.model_executor.kernels.linear.fractional_q4.amd.dispatch import resolve_arch
from vllm.model_executor.kernels.linear.fractional_q4.amd.rdna3.types import (
    DotConfig,
    Iu4Config,
    Iu8ActivationConfig,
    Iu8KSplitConfig,
    Iu8WeightLdsConfig,
    W4A16WmmaConfig,
    WmmaConfig,
)
from vllm.model_executor.kernels.linear.fractional_q4.amd.rdna4.types import (
    DecodeWmmaConfig,
    StagedConfig,
    WeightLdsConfig,
)
from vllm.model_executor.kernels.linear.fractional_q4.amd.schedule import Schedule
from vllm.model_executor.kernels.linear.fractional_q4.amd.selectors import (
    gfx1100,
    gfx1151,
    rdna4,
)
from vllm.model_executor.kernels.linear.fractional_q4.amd.types import Layout, Operation


def _pick(arch, m, n, k, bits, tp_size=1):
    return select_schedule(
        arch,
        m,
        n,
        k,
        bits,
        num_cu=40,
        operation=Operation.LINEAR,
        tp_size=tp_size,
        dtype=torch.bfloat16,
        layout=weight_layout(arch, n, k, bits),
        alignment=16,
    ).config


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1151", "gfx1201"])
@pytest.mark.parametrize("bits", [8, 16])
def test_packed_layout_covers_decode_and_prefill(arch, bits):
    for n, k in (
        (6656, 4096),
        (6656, 19968),
        (6656, 9984),
        (8704, 6656),
        (39936, 6656),
        (6144, 6656),
    ):
        for m in (1, 2, 3, 5, 16, 17, 32, 64, 96, 128, 257, 449, 511, 512, 2049):
            assert _pick(arch, m, n, k, bits) is not None
    assert _pick(arch, 1, 40, 4096, bits) is None
    assert _pick(arch, 1, 128, 4095, bits) is None


def test_unsupported_device_uses_checkpoint_layout():
    assert resolve_arch("gfx900:xnack-") == ""
    assert _pick("", 1, 8704, 6656, 8) is None


def test_gfx1100_midrange_pins_are_specific_to_measured_rows():
    for rows, family in ((32, Iu8ActivationConfig), (64, Iu8KSplitConfig)):
        schedule = _pick("gfx1100", rows, 6656, 4096, 8)
        assert type(schedule) is family
        for adjacent in (rows - 1, rows + 1):
            assert _pick("gfx1100", adjacent, 6656, 4096, 8) != schedule


def test_iu8_activation_loads():
    assert _pick("gfx1100", 32, 6656, 4096, 8) == Iu8ActivationConfig(
        tiles_m=2, waves_n=1
    )
    assert _pick("gfx1100", 15, 39936, 6656, 8) == Iu8ActivationConfig(
        tiles_m=1, waves_n=8, stage_x=True
    )
    with pytest.raises(ValueError, match="IU8 activation"):
        Iu8ActivationConfig(tiles_m=1, waves_n=2, weight_load="bulk")
    with pytest.raises(ValueError, match="IU8 activation"):
        Iu8ActivationConfig(tiles_m=1, waves_n=2, stage_x=True)


def test_strix_prefetch_residency_is_shape_specific():
    assert _pick("gfx1151", 16, 8704, 6656, 8) == Iu8ActivationConfig(
        tiles_m=1, waves_n=4, stage_x=True, weight_load="bulk"
    )
    assert _pick("gfx1151", 16, 39936, 6656, 8).lds_cap_kb == 48


def test_strix_prefill_uses_one_accumulation_chain():
    for k in (4096, 19968):
        for m in (512, 513, 1024, 2048):
            cfg = _pick("gfx1151", m, 6656, k, 8)
            assert isinstance(cfg, Iu8KSplitConfig)
            assert cfg.single_segment and cfg.split_k == 1


def test_missing_flydsl_preserves_checkpoint_layout(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "flydsl.compiler", None)
    assert resolve_arch("gfx1100:xnack-:sramecc-") == ""


def test_incompatible_precision_rejected_before_launch():
    schedule = Schedule(config=WmmaConfig(tiles_m=1, split=4, waves_n=1, bits=16))
    with pytest.raises(ValueError, match="precision"):
        validate_schedule(schedule, "gfx1100", Layout.RDNA, 8)


def test_gfx11_selectors_share_layout_and_keep_distinct_pins():
    a = _pick("gfx1100", 1, 6656, 4096, 8)
    b = _pick("gfx1151", 1, 6656, 4096, 8)
    assert type(a) is DotConfig
    assert b.persistent_wgs == 80
    assert weight_layout("gfx1100", 6656, 4096, 16) is Layout.CENTERED
    assert weight_layout("gfx1151", 6656, 4096, 16) is Layout.CENTERED


def test_unvalidated_rdna4_uses_checkpoint_layout():
    assert resolve_arch("gfx1200:xnack-") == ""
    assert weight_layout("gfx1200", 6656, 4096, 8) is Layout.CHECKPOINT


def test_r9700_tp_tile_requires_tp2():
    def pick(tp):
        return select_schedule(
            "gfx1201",
            128,
            6656,
            9984,
            8,
            num_cu=64,
            operation=Operation.LINEAR,
            tp_size=tp,
            dtype=torch.bfloat16,
            layout=Layout.RDNA,
            alignment=16,
        )

    assert type(pick(2).config) is WeightLdsConfig
    assert type(pick(1).config) is not WeightLdsConfig
    assert pick(2) is pick(2)


def test_invalid_tile_is_rejected_at_construction():
    with pytest.raises(ValueError, match="WmmaConfig"):
        WmmaConfig(tiles_m=1, split=4, waves_n=1, stage_k=0)


def test_unregistered_subclass_cannot_reuse_parent_launcher():
    class UnknownDot(DotConfig):
        pass

    schedule = Schedule(config=UnknownDot(rows=4, split=4))
    with pytest.raises(ValueError, match="compatible kernel"):
        validate_schedule(schedule, "gfx1100", Layout.RDNA, 8)


def test_gfx1100_pins_are_reachable():
    # Identity matters here. An earlier rule may produce an equal tile.
    for bits, table in (
        (8, gfx1100._PINNED_W4),
        (16, gfx1100._W4A16_PINS),
    ):
        for (n, k), entries in table.items():
            for (_, end, left), (start, _, right) in pairwise(entries):
                assert end < start and (end + 1 < start or left != right)
            for lo, hi, config in entries:
                assert any(
                    _pick("gfx1100", m, n, k, bits) is config for m in range(lo, hi + 1)
                ), (bits, n, k, lo, hi)
    for (n, k), config in gfx1100._LARGE_PREFILL.items():
        assert _pick("gfx1100", 2049, n, k, 8) is config


def test_gfx1151_pins_are_reachable():
    for (m, n, k), config in gfx1151.DRAFTER_PINS.items():
        assert _pick("gfx1151", m, n, k, 16) is config
    for (n, k, m), config in gfx1151._STRIX_K2_WINNERS.items():
        assert _pick("gfx1151", m, n, k, 8) is config
    for (n, k), entries in gfx1151._TILES.items():
        for (lo, left), (hi, right) in pairwise(entries):
            assert lo < hi and left != right, (n, k, lo, hi)
        for bound, config in entries:
            assert _pick("gfx1151", bound, n, k, 8) is config


@pytest.mark.parametrize(
    "n, k, expected",
    [
        (6656, 4096, DecodeWmmaConfig(waves_n=4, stage_x=True, prefetch_depth=2)),
        (6656, 19968, DecodeWmmaConfig(waves_n=2)),
        (8704, 6656, DecodeWmmaConfig(waves_n=2)),
    ],
)
def test_gfx1201_decode_wmma_boundaries(n, k, expected):
    assert expected.bn == 64
    for m in (3, 16):
        assert _pick("gfx1201", m, n, k, 8) == expected
        assert _pick("gfx1201", m, n, k, 8, tp_size=2) == expected
        assert not isinstance(_pick("gfx1201", m, n, k, 8, tp_size=3), DecodeWmmaConfig)
    for m in (2, 17):
        assert not isinstance(_pick("gfx1201", m, n, k, 8), DecodeWmmaConfig)


def test_gfx1201_decode_wmma_rejects_incompatible_loads():
    with pytest.raises(ValueError, match="staged"):
        DecodeWmmaConfig(waves_n=4, stage_x=True)
    with pytest.raises(ValueError, match="register"):
        DecodeWmmaConfig(waves_n=2, prefetch_depth=2)


def test_gfx1201_measured_tiles_are_reachable():
    for (n, k), tiles in rdna4._R9700_MEASURED_TILES.items():
        for m, config in tiles.items():
            assert _pick("gfx1201", m, n, k, 8) is config
    for (n, k), m in rdna4._TP2_FIRST_K3_ROW.items():
        assert _pick("gfx1201", m, n, k, 8, tp_size=2) == rdna4.pick_weight_lds(m, n, k)


def test_gfx1201_prefill_preserves_default_and_overridden_tiles():
    for m in (128, 256, 1024):
        assert _pick("gfx1201", m, 39936, 6656, 8) == rdna4.pick_weight_lds(
            m, 39936, 6656
        )
    assert _pick("gfx1201", 512, 39936, 6656, 8) == WeightLdsConfig(
        bm=128, bn=128, waves_m=8, waves_n=2, group_n=4
    )


def test_gfx1201_staged_fallback_depends_on_tp_and_rows():
    assert isinstance(_pick("gfx1201", 64, 8704, 6656, 8), WeightLdsConfig)
    for tp in (2, 3):
        assert _pick("gfx1201", 64, 8704, 6656, 8, tp) == StagedConfig(
            tiles=8, rows=32, bands=1, double_buffer=False
        )
    for m in (767, 768, 1535, 1536):
        expected = StagedConfig if 768 <= m < 1536 else WeightLdsConfig
        assert type(_pick("gfx1201", m, 19968, 6656, 8, 2)) is expected


@pytest.mark.parametrize(
    "arch, m, n, expected",
    [
        ("gfx1100", 16, 10240, (16, 112)),
        ("gfx1100", 32, 10240, (32, 64)),
        ("gfx1100", 48, 19968, (64, 64)),
        ("gfx1151", 16, 10240, (16, 64)),
        ("gfx1151", 32, 10240, (32, 128)),
    ],
)
def test_drafter_tile_geometry(arch, m, n, expected):
    config = _pick(arch, m, n, 6656, 16)
    assert (config.bm, config.bn) == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(stage_k=64),
        dict(stage_k=128, tiles_m=2, prefetch_depth=3),
        dict(stage_k=256, tiles_m=2),
        dict(weight_load="bulk", prefetch_depth=3),
        dict(weight_load="bulk", stage_k=64, waves_m=2, tiles_m=2),
    ],
)
def test_invalid_staged_wmma(kwargs):
    with pytest.raises(ValueError):
        W4A16WmmaConfig(waves_n=4, **kwargs)


def test_drafter_weight_policy():
    assert _pick("gfx1100", 8, 6144, 6656, 16) == W4A16WmmaConfig(
        waves_n=8, prefetch_depth=3, w_hint=1
    )
    assert _pick("gfx1151", 32, 10240, 6656, 16) == W4A16WmmaConfig(
        waves_n=8, tiles_m=2, stage_k=128, weight_load="bulk"
    )
    for m in (48, 64):
        assert _pick("gfx1151", m, 10240, 6656, 16) == W4A16WmmaConfig(
            waves_n=4, waves_m=2, tiles_m=2, tiles_n=2, stage_k=64
        )
    assert _pick("gfx1151", 1, 6656, 4096, 16).lds_cap_kb == 0
    assert _pick("gfx1151", 1, 6656, 19968, 16).lds_cap_kb == 32


def test_strix_w4a8_prefill():
    assert _pick("gfx1151", 511, 8704, 6656, 8) == _pick("gfx1151", 448, 8704, 6656, 8)
    assert _pick("gfx1151", 512, 8704, 6656, 8) == Iu8WeightLdsConfig(
        bm=128, bn=64, waves_m=2, waves_n=2, k_stage=128, group_n=8, single_segment=True
    )
    assert _pick("gfx1151", 512, 10240, 6656, 8) == Iu4Config(
        tiles_m=3, waves_n=8, lead=2, packed_metadata=True
    )
    assert _pick("gfx1151", 513, 8704, 6656, 8) == _pick("gfx1151", 2049, 8704, 6656, 8)


def test_invalid_w4a8_wave_geometry():
    with pytest.raises(ValueError, match="IU4"):
        Iu4Config(tiles_m=2, waves_n=8, lead=1)
    with pytest.raises(ValueError, match="IU8"):
        Iu8WeightLdsConfig(bm=64, bn=32, waves_m=4, waves_n=2, k_stage=64, group_n=2)
