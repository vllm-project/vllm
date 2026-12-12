# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Kimi K3 NVIDIA code selects its paths in code, not through environment
switches (CPU).

- No source under `vllm/models/kimi_k3/nvidia` reads an environment variable other
  than stock vLLM settings (declared in `vllm/envs.py`, honoured with their stock
  meaning) and infrastructure ones (`env_lint.INFRA_ALLOWED`). The allowlist below is
  what truly remains, each entry with its reason: upstream's own Kimi K3 switches
  only (see `ALLOWED`); no K3.1 switch.
- Every switch of the dev branch's served decode renders (the head v5.2 set, the
  v5.3-v5.5 additions and the later B1 options) is accounted for in
  `specialized_decode.tuning` (folded into a table, a config field, deferred with an
  owner, kept at its default, or dropped) and is read nowhere in `vllm/`.
- Each folded table holds the served value (`tuning.FOLDS`).
- Every switch of the dev branch's specialized prefill (`PREFILL_FOLDS`) is folded
  into the `sm107_specialized` prefill backend's code (always on there, chosen by
  shape) or dropped, and is read nowhere in `vllm/`.

The generic form of this lint, over every specialized backend package, is
`tests/v1/specialized_backend/test_env_lint.py`.
"""

import importlib

import pytest

from tests.v1.specialized_backend.env_lint import (
    REPO_ROOT,
    env_switches,
    scan_env_reads,
)

pytestmark = pytest.mark.cpu_test

ROOT = REPO_ROOT / "vllm" / "models" / "kimi_k3" / "nvidia"
DECODE = "vllm.models.kimi_k3.nvidia.specialized_decode"

# Reads allowed under ROOT beyond stock vLLM settings and infrastructure variables
# (name -> reason). Only upstream's own switches (declared in vllm/envs.py by
# upstream, so the lint already passes them; listed here to record why they stay):
# every former K3.1 switch is a table, a config field or gone, and no new read may
# be added. A new entry needs a reason and an owner that removes it.
ALLOWED: dict[str, str] = {
    # Upstream #69998: the opt-in TP8 x DCP8 low-latency decode tables (default
    # off). Upstream behaviour, kept as upstream wrote it; no frontier render sets it.
    "VLLM_KIMI_K3_LOW_LATENCY_DECODE": "upstream #69998 opt-in TP8 x DCP8 decode",
    # Upstream #69998: the opt-in hybrid DEP MoE schedule (KimiMoE._hybrid_ep_layer,
    # default off). Upstream behaviour; no frontier render sets it.
    "VLLM_KIMI_K3_HYBRID_EP_MOE": "upstream #69998 opt-in hybrid EpMoe schedule",
}

# Vendored kernel sources whose reads are upstream's byte for byte (MegaMoE's
# FlashInfer sources, if a later feature vendors them under ROOT).
VENDORED = (ROOT / "megamoe_rubin" / "src", ROOT / "megamoe_rubin" / "src_gp")

# The dev branch's served decode environment (low-latency c1 / c2 / c16 and
# mid renders at head v5.5, identical on every point), and the B1 options added after
# it; the upstream reads of main this port folded.
SHIPPED_V52 = (
    "K31_SPIN_GUARD",
    "K31EX_W2_DENSE",
    "K31CH_FRONT_TMEM",
    "K31PL_FOLD_ROWS",
    "K31DSC_CORE_SPREAD",
    "K31PL_LOOP4",
    "K31PL_SHARED_EARLY",
    "K31CH_QUERY_OVERLAP",
    "K31CH_WAVE_POLL",
    "K31CH_CONSUMER_CARVEOUT",
    "K31DSC_WIDE_SCORER",
    "K31E2_POLL64",
    "K31E2_POLL64_REL",
    "K31E2_TAIL_REARM",
    "K31PL_MULTI_TILE",
    "K31PL_MULTI_OWN_CONV",
    "K31PL_VERIFY_COLS",
    "K31PL_FOLD_FA_PUBLISH",
    "K31PL_FOLD_LIVE_PUSH",
    "K31_DCPPATH_CUBIN_WARMUP",
)
SHIPPED_V53_V55 = (
    "K31E2_EX8_GRAIN",
    "K31PL_DFINAL_LATE",
    "K31CH_OPROJ_WARP_PUSH",
    "K31CH_WS_XPOLL",
    "K31DSC_FRONT_EARLY",
    "K31E2_EX8_EARLYIDS",
    "K31CH_AUX_INPLACE",
)
LATER = ("K31PL_SCORE_EARLY", "K31PL_DV_SPREAD")
# The dev branch's served decode tables up to an earlier head: the low-latency
# DCP16 table and the high-throughput DP x DCP4 EP16 table (`tuning.VERSION`).
SHIPPED_DEV_1203 = (
    "K31DSC_SSC",
    "K31EXH_FC2",
    "K31CH_FRONT_LIVE",
    "K31CH_FRONT_N32",
    "K31B9_WQB",
    "VLLM_K31_KDAFLOW_ROLL",
    "VLLM_K31_SV_SCAN_CTAS",
    "VLLM_K31_MOE_SORT_SCORE_PRELOAD",
    "VLLM_K31_WSG_T112",
    "VLLM_K31_WSG_EPI",
    "K31_TOPK_LR",
    "VLLM_K31_NVJET1_PINS",
    "K31_FRONT_ROWS112",
    "K31_ROWPIPE",
    "VLLM_K31_MOE_REFINE_ONESTORE",
    "VLLM_K31_MOE_WARP_SEEK",
    "K31_ROWPIPE_TK",
)
# The dev branch's bitwise decode landings up to a later head,
# served through its renders' environment or on by default.
SHIPPED_DEV_1204 = ("VLLM_K31_WIDE_EARLY_DEP", "K31EX_WIDE_FC1_UNIFORM")
UPSTREAM = ("VLLM_KIMI_K3_DSA_LL64", "VLLM_K3_SHARDED_MARKOV")

# The dev branch's specialized prefill switches (its env-lint allowlist), each with
# where its served value now lives. Prefill switches other features own (the
# prefill MoE sub-call buckets and compact-scale auto: MegaMoE; the ShardQ and
# prefill CP knobs: DCP ShardQ / PFCP) are listed by those features.
PREFILL_FOLDS: dict[str, str] = {
    # One PUBLISH group over all rows when the indexer scratch budget splits a
    # long-context step (bitwise): always on (specialized_prefill/indexer_step.py).
    "K31_PIDX_ONE_PUBLISH": "indexer_step: one-publish layout, always",
    # Served sparse MLA form, 3 cp.async gather warps (bitwise): the fixed served
    # knob tuple (specialized_prefill/sparse_mla.py _SERVED_KNOBS); the 8-warp
    # v4.4 form and other counts are dropped. g3sf (the not-bitwise sink-first
    # order) is the opt-in additional_config key of specialized_prefill/mla.py.
    "K31_SMLA_FORM": "sparse_mla._SERVED_KNOBS (3 gather warps); g3sf: "
    "additional_config kimi_k3_prefill_sparse_mla_sink_first",
    # The fused KDA conv in_proj defers to the eager break under a breakable
    # capture (served default): always (specialized_prefill/kda_conv_in_proj.py).
    "K31_KDA_CONV_DEFER": "kda_conv_in_proj.defer_to_break, always",
    # Measurement only (vllm bench forward): dropped.
    "K31_KDA_CONV_ONE_SHOT_CAPTURE": "dropped (measurement only)",
    # Bitmap-free tie ranking of long rows (bitwise): the code
    # default (specialized_prefill/indexer.py TIE_SEG = 1).
    "K31_PIDX_TIESEG": "indexer.TIE_SEG = 1",
    # Context-scaled PUBLISH threshold sampling: "auto", the code
    # default (specialized_prefill/indexer.py SAMPLES_FIXED = None).
    "K31_PIDX_SAMPLES": "indexer.samples_for (auto)",
}


def _tuning():
    return importlib.import_module(f"{DECODE}.tuning")


def test_no_env_switches():
    switches, scanned = env_switches(ROOT, allowed=ALLOWED, exclude=VENDORED)
    assert scanned > 100, f"only {scanned} sources under {ROOT}"
    assert not switches, switches


def test_every_served_switch_accounted_for():
    names = _tuning().switch_names()
    shipped = (
        SHIPPED_V52
        + SHIPPED_V53_V55
        + LATER
        + SHIPPED_DEV_1203
        + SHIPPED_DEV_1204
        + UPSTREAM
    )
    assert len(set(shipped)) == len(shipped)
    assert not set(shipped) - names, sorted(set(shipped) - names)


def test_former_switches_read_nowhere():
    """None of the recorded switch names is read anywhere in `vllm/` (a fold that
    left a read behind would make the table and the render disagree)."""
    reads, scanned = scan_env_reads(REPO_ROOT / "vllm", exclude=VENDORED)
    assert scanned > 1000
    left = {k: sorted(v) for k, v in reads.items() if k in _tuning().switch_names()}
    assert not left, left


def test_prefill_switches_read_nowhere():
    """The specialized prefill's former switches are read nowhere in `vllm/`
    (and none of them is also on the decode record)."""
    reads, scanned = scan_env_reads(REPO_ROOT / "vllm", exclude=VENDORED)
    assert scanned > 1000
    left = {k: sorted(v) for k, v in reads.items() if k in PREFILL_FOLDS}
    assert not left, left
    assert not set(PREFILL_FOLDS) & _tuning().switch_names()


def test_prefill_folds_hold_served_values():
    """The folded prefill sparse MLA form is the served one (3 gather warps)."""
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_prefill import sparse_mla

    assert sparse_mla._SERVED_KNOBS == (0,) * 36 + (3,)


def test_ledger_is_consistent():
    tuning = _tuning()
    folded = [f.env for f in tuning.FOLDS]
    assert len(set(folded)) == len(folded)
    groups = (
        set(folded),
        set(tuning.CONFIG),
        set(tuning.DEFERRED),
        set(tuning.DEFAULTS),
        set(tuning.DROPPED),
    )
    seen: set[str] = set()
    for group in groups:
        assert not seen & group, sorted(seen & group)
        seen |= group
    for fold in tuning.FOLDS:
        path = fold.table.split(":")[0].split(" ")[0]
        module = ROOT / "specialized_decode" / path
        assert module.is_file(), (fold.env, module)
        assert fold.served and fold.gate, fold.env


def _table(spec: str):
    """The object a `Fold.table` names ("dir/module.py:NAME")."""
    path, _, name = spec.partition(":")
    name = name.split("[")[0]
    module = DECODE + "." + path.removesuffix(".py").replace("/", ".")
    return getattr(importlib.import_module(module), name)


def test_folded_tables_hold_served_values():
    """Each folded table holds its switch's served value, at its Rubin key where the
    table is keyed by device."""
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.policy import (
        batch_table,
    )

    def rows(spec: str) -> dict:
        return dict(batch_table(spec))

    def covers(table: dict, served: str) -> bool:
        return all(table.get(b) == v for b, v in rows(served).items())

    tuning = _tuning()
    rubin = tuning.RUBIN
    checks = {
        "K31CH_FRONT_TMEM": lambda t: covers(rows(t[288]), "33-63:1"),
        "K31DSC_CORE_SPREAD": lambda t: {24, 40, 48} <= set(t),
        "K31PL_LOOP4": lambda t: t[rubin][8][6] == "9-23:1",
        "K31PL_SHARED_EARLY": lambda t: covers(rows(t["*"]), "97-128:3"),
        "K31CH_WAVE_POLL": lambda t: covers(rows(t[16]), "9-32:1"),
        "K31CH_CONSUMER_CARVEOUT": lambda t: covers(rows(t[16]), "17-40:100"),
        "K31DSC_WIDE_SCORER": lambda t: covers(rows(t), "65-128:1"),
        "K31E2_POLL64": lambda t: rows(t[16]) == rows("9-63:1"),
        "K31E2_POLL64_REL": lambda t: dict(t) == rows("9-16:2,17-32:1,33-63:2"),
        "K31E2_TAIL_REARM": lambda t: rows(t[16]) == rows("9-16:2"),
        "K31PL_MULTI_TILE": lambda t: t[2, 8] == (8, 15, 21),
        "K31PL_MULTI_OWN_CONV": lambda t: t is True,
        "K31PL_VERIFY_COLS": lambda t: rows(t[rubin])[8] == 7,
        "K31PL_FOLD_FA_PUBLISH": lambda t: t is True,
        "K31PL_FOLD_LIVE_PUSH": lambda t: t is True,
        "VLLM_K31_KDAFLOW_WARM2_MAX": lambda t: t == 120,
        "K31E2_EX8_GRAIN": lambda t: t == 4,
        "K31E2_EX8_EARLYIDS": lambda t: t is True,
        "K31EX_W2_DENSE": lambda t: t[16] is True,
        "K31PL_DFINAL_LATE": lambda t: t == frozenset({7}),
        "K31CH_OPROJ_WARP_PUSH": lambda t: rows(t[rubin][16]) == rows("8-16:1"),
        "K31CH_WS_XPOLL": lambda t: rows(t[288]) == {8: 1},
        "K31DSC_FRONT_EARLY": lambda t: rows(t[rubin]) == rows("8-24:3,32-48:1"),
        "K31PL_SCORE_EARLY": lambda t: rows(t[rubin]) == {8: 3},
        "K31PL_DV_SPREAD": lambda t: dict(t) == {8: 1},
        "K31PL_FOLD_ROWS": lambda t: t[rubin][16] == "24-56:1" and len(t) == 1,
        "VLLM_KIMI_K3_DSA_LL64": lambda t: t is True,
        "K31DSC_SSC": lambda t: dict(t) == rows("1-16:1"),
        "K31EXH_FC2": lambda t: rows(t[16]) == rows("33-64:3"),
        "K31CH_FRONT_LIVE": lambda t: dict(t) == rows("16-32:1"),
        "K31CH_FRONT_N32": lambda t: dict(t) == rows("16-32:1"),
        "K31B9_WQB": lambda t: set(t) == set(range(65, 97)),
        "VLLM_K31_KDAFLOW_ROLL": lambda t: t == 7,
        "VLLM_K31_SV_SCAN_CTAS": lambda t: t == {4: 1024},
        "VLLM_K31_WSG_T112": lambda t: t is True,
        "VLLM_K31_WSG_EPI": lambda t: t == 2,
        "K31_FRONT_ROWS112": lambda t: covers(rows(t["*"]), "105-112:64.112.2.4"),
        "VLLM_K31_NVJET1_PINS": lambda t: len(t) == 4,
        "VLLM_K31_WIDE_EARLY_DEP": lambda t: t is True,
        "K31EX_WIDE_FC1_UNIFORM": lambda t: t is True,
    }
    for fold in tuning.FOLDS:
        if fold.env == "K31CH_QUERY_OVERLAP":
            overlap = _table("cutedsl/dsa/overlap.py:QUERY_OVERLAP")
            assert overlap["dcp_rubin"] == "1-48:front,49-320:fork"
            continue
        if fold.env not in checks:  # no single table (layout / always-tried paths)
            assert ":" not in fold.table, fold.env
            continue
        assert checks[fold.env](_table(fold.table)), (fold.env, fold.table)


def test_spin_guard_is_a_fixed_debug_option(monkeypatch):
    """K31_SPIN_GUARD=0 (served) is the default: `spin_tick` traces nothing and
    returns its counters unchanged; the setting cannot change once a poll loop has
    been traced (the compile caches do not key on it)."""
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia import k31_spin_guard as guard

    monkeypatch.setattr(guard, "_GUARDED", False)
    monkeypatch.setattr(guard, "_TRACED", False)
    assert not guard.spin_guard_enabled()
    guard.set_spin_guard(True)
    assert guard.spin_guard_enabled()
    guard.set_spin_guard(False)
    n, t0 = object(), object()
    assert guard.spin_tick(n, t0) == (n, t0)
    with pytest.raises(RuntimeError, match="before any kernel"):
        guard.set_spin_guard(True)
    guard.set_spin_guard(False)  # the same setting stays accepted
