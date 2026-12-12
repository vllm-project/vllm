# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One die-local decision per EP group for the SM107 MegaMoE (``die_local``).

The SM -> die probe runs per rank. Its result's presence picks the MegaMoE kernel
variant and the symmetric-arena layout (die-split streams on the full grid vs the
SM-capped die-oblivious form), so a probe miss on one rank would build a different
layout there and fail ``SymmetricArena.verify_layout`` on every rank at start (seen
as "no clear near / far gap on smids [81]" on one GPU only). Every rank goes
die-oblivious when any EP rank has no trusted map; per-GPU mask
values may still differ (floorsweeping). The probe's clear-gap rule is a latency
ratio (clock invariant) with retries.
CPU only (fake EP group and probe results)."""

from types import SimpleNamespace

import pytest

from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107 import config as C
from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107 import die_local as D
from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107 import experts as X

MASKS = {  # rank -> local probe result (rank 2: no trusted map)
    0: (0x0F0F0F0F,) * 7,
    1: (0x00FF00FF,) * 7,
    2: None,
    3: (0x0F0F0F0F,) * 7,
}


@pytest.fixture(autouse=True)
def _clear_agreed():
    D._AGREED.clear()
    yield
    D._AGREED.clear()


def test_agree_die_mask_rule():
    m = (1, 2)
    assert D.agree_die_mask(m, None) == m  # no EP group: local decision
    assert D.agree_die_mask(m, [1, 1, 1, 1]) == m
    assert D.agree_die_mask(m, [1, 1, 0, 1]) is None
    assert D.agree_die_mask(None, [1, 1, 0, 1]) is None
    assert D.agree_die_mask(None, [0, 0]) is None


def _as_rank(monkeypatch, rank, flags, world=4):
    group = SimpleNamespace(world_size=world, rank_in_group=rank)
    monkeypatch.setattr(D, "_ep_group", lambda: group)
    monkeypatch.setattr(D, "current_die_sm_mask32", lambda: MASKS[rank])
    calls = []

    def gather(g, flag):
        assert g is group and flag == int(MASKS[rank] is not None)
        calls.append(flag)
        return list(flags)

    monkeypatch.setattr(D, "_gather_flags", gather)
    D._AGREED.clear()
    return calls


def test_ep_agreed_collective_once_and_cached(monkeypatch):
    calls = _as_rank(monkeypatch, 0, [1, 1, 1, 1])
    assert D.ep_agreed_die_sm_mask32() == MASKS[0]
    assert D.ep_agreed_die_sm_mask32() == MASKS[0]  # cached: one collective
    assert calls == [1]


def test_ep_agreed_without_group_is_local(monkeypatch):
    monkeypatch.setattr(D, "_ep_group", lambda: None)
    monkeypatch.setattr(D, "current_die_sm_mask32", lambda: MASKS[1])
    assert D.ep_agreed_die_sm_mask32() == MASKS[1]
    assert not D._AGREED  # no collective, nothing cached


def _ep_flags():
    return [int(MASKS[r] is not None) for r in sorted(MASKS)]


def _reserve_as_rank(monkeypatch, rank, agree=True):
    _as_rank(monkeypatch, rank, _ep_flags())
    if not agree:  # the old per-rank decision
        monkeypatch.setattr(D, "ep_agreed_die_sm_mask32", D.current_die_sm_mask32)
    X.select_rubin_bucket.cache_clear()
    problem = C.RubinMoeProblem(quant_kind=X.rubin_quant_kind(2048))
    buckets, _ = X.select_rubin_buckets(problem, 16, 2048, prefill_worker=False)
    module = SimpleNamespace(
        bucket=buckets[-1],
        buckets=buckets,
        kernel_weights=None,
        prefix="layer",
        prefill_worker=False,
    )
    X.Sm107MegaMoEExperts.reserve_sms_for_shared_expert(module)
    return module


def _layout(module):
    """What the arena layout tag depends on, per bucket (the kernel name says
    whether the die split is on and the grid / cluster count)."""
    return [
        (
            b.variant,
            b.max_tokens,
            b.max_sm_count,
            b.die_sm_mask32 is not None,
            repr(b.knobs),
        )
        for b in module.buckets
    ]


def test_one_rank_probe_miss_gives_one_layout(monkeypatch):
    layouts = {r: _layout(_reserve_as_rank(monkeypatch, r)) for r in MASKS}
    assert len({repr(v) for v in layouts.values()}) == 1
    module = _reserve_as_rank(monkeypatch, 0)
    assert all(b.die_sm_mask32 is None for b in module.buckets)
    assert all(b.max_sm_count == X.RUBIN_SHARED_OVERLAP_MAX_SMS for b in module.buckets)


def test_old_per_rank_rule_diverged(monkeypatch):
    """The failure this fixes: the per-rank rule builds rank 2 differently."""
    layouts = {r: _layout(_reserve_as_rank(monkeypatch, r, agree=False)) for r in MASKS}
    assert repr(layouts[2]) != repr(layouts[0])
    assert repr(layouts[0]) == repr(layouts[3])


def test_all_trusted_keeps_per_gpu_masks(monkeypatch):
    masks = {0: (1,) * 7, 1: (2,) * 7}
    for rank, mask in masks.items():
        monkeypatch.setitem(MASKS, rank, mask)
    out = {}
    for rank in masks:
        group = SimpleNamespace(world_size=2, rank_in_group=rank)
        monkeypatch.setattr(D, "_ep_group", lambda g=group: g)
        monkeypatch.setattr(D, "current_die_sm_mask32", lambda m=masks[rank]: m)
        monkeypatch.setattr(D, "_gather_flags", lambda g, f: [1, 1])
        D._AGREED.clear()
        out[rank] = D.ep_agreed_die_sm_mask32()
    assert out == masks


def test_one_gpu_probe_miss(monkeypatch):
    """A probe miss on one GPU (no clear gap) leaves that GPU die-oblivious only;
    the EP agreement above then turns the split off everywhere."""

    class _Dies:
        def domain_count(self, device):
            return 2

        def sm_domains(self, device):
            if device == 2:
                raise RuntimeError("die probe: no clear near / far gap on smids [81]")
            return (0, 1) * 106

        def stream_check(self, device):
            return ()

    monkeypatch.setattr(D, "_TOPOLOGY", _Dies())
    D.die_sm_mask32.cache_clear()
    try:
        assert D.die_sm_mask32(2) is None
        assert D.die_sm_mask32(1) is not None
    finally:
        D.die_sm_mask32.cache_clear()


# -- the probe's clear-gap rule (needs the CuTe DSL import of ``dies``) -------------


@pytest.fixture
def dies():
    return pytest.importorskip(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.dies"
    )


def _medians(scale):
    """Full-clock medians like VR200's (near ~700, far ~1050 cycles; the tightest
    SMs ~697 / 1035), times ``scale`` (a lower SM clock: fewer cycles per ns)."""
    out = []
    for s in range(212):
        near, far = (697.0, 1035.0) if s % 7 == 0 else (700.0, 1100.0)
        a, b = (near, far) if s % 2 == 0 else (far, near)  # even SMs on die 0
        out.append((a * scale, b * scale))
    return out


@pytest.mark.parametrize("scale", [1.0, 0.6, 0.4, 0.25])
def test_classify_is_clock_invariant(dies, scale):
    seen = list(range(212))
    table = dies._classify(seen, _medians(scale), 212)
    assert table == [s % 2 for s in seen]
    # an absolute rule (150 cycles) would lose the tight SMs at a low clock
    tight = [s for s, (a, b) in zip(seen, _medians(scale)) if abs(a - b) < 150]
    assert bool(tight) == (scale <= 0.4)


def test_classify_rejects_unclear_and_lopsided(dies):
    seen = list(range(212))
    med = _medians(1.0)
    med[81] = (900.0, 950.0)  # within 1.2x: unclear
    with pytest.raises(RuntimeError, match=r"smids \[81\]"):
        dies._classify(seen, med, 212)
    lopsided = [(700.0, 1100.0)] * 212
    with pytest.raises(RuntimeError, match="SMs per die"):
        dies._classify(seen, lopsided, 212)


def test_sm_domains_retries_a_transient(dies, monkeypatch):
    attempts = []

    def measure(device, sms, memory):
        attempts.append(1)
        if len(attempts) < dies.PROBE_ATTEMPTS:
            raise RuntimeError("die probe: no clear near / far gap on smids [81]")
        return [s % 2 for s in range(sms)]

    monkeypatch.setattr(dies, "domain_count", lambda device: 2)
    monkeypatch.setattr(dies, "_probe_memory", lambda device: ())
    monkeypatch.setattr(dies, "_measure_domains", measure)
    monkeypatch.setattr(
        dies.torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=212),
    )
    dies.sm_domains.cache_clear()
    try:
        assert dies.sm_domains(0) == tuple(s % 2 for s in range(212))
        assert len(attempts) == dies.PROBE_ATTEMPTS
        attempts.clear()
        dies.sm_domains.cache_clear()

        def never(device, sms, memory):
            attempts.append(1)
            raise RuntimeError("die probe: no clear near / far gap on smids [81]")

        monkeypatch.setattr(dies, "_measure_domains", never)
        with pytest.raises(RuntimeError, match="no clear"):
            dies.sm_domains(0)
        assert len(attempts) == dies.PROBE_ATTEMPTS  # then gives up
    finally:
        dies.sm_domains.cache_clear()
