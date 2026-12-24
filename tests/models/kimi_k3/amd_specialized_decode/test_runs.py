# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3's specialized decode, KDA runs (``VLLM_KIMI_SD_RUN``) on CPU: the
grouping, the switches, the descriptor tables' deferred write, the launch of a
run and its fallbacks. The run kernel itself is launched by a recorder."""

from types import SimpleNamespace

import pytest
import torch
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig

from vllm.models.kimi_k3.amd.specialized_decode.runtime import (
    FFN,
    WHOLE,
    layer_kinds,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime import runs as runs_mod
from vllm.models.kimi_k3.amd.specialized_decode.runtime.decode import (
    SpecializedDecode,
    Step,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime.runs import (
    KdaRun,
    RunMember,
    RunTables,
    build_overrides,
    run_groups,
    run_limit,
)


def _k31_kinds():
    """Kimi-K3.1's kernel layers: layer 0 stock, K K D, 22 x K K K D, D."""
    dsa = {i for i in range(93) if i % 4 == 3} | {92}
    config = KimiLinearConfig(
        num_hidden_layers=93,
        attn_res_block_size=12,
        num_experts=896,
        first_k_dense_replace=1,
        linear_attn_config={
            "kda_layers": [i + 1 for i in range(93) if i not in dsa],
            "full_attn_layers": [i + 1 for i in sorted(dsa)],
        },
    )
    return layer_kinds(config)


WRITES = set(range(12, 93, 12))


def test_runs_follow_the_k31_pattern():
    kinds = _k31_kinds()
    assert sum(k == WHOLE for k in kinds.values()) == 68
    runs = run_groups(kinds, 3, WRITES, write_first=True)
    assert runs[0] == (1, 2) and runs[1] == (4, 5, 6) and runs[-1] == (88, 89, 90)
    assert len(runs) == 23 and sum(map(len, runs)) == 68
    # a block-write layer starts its run
    assert all(r[0] in WRITES for r in runs if WRITES & set(r))
    assert (12, 13, 14) in runs


def test_block_write_layers_keep_their_launches_without_the_prefix_restart():
    runs = run_groups(_k31_kinds(), 3, WRITES)
    assert len(runs) == 23 and sum(map(len, runs)) == 61
    assert not WRITES & {i for r in runs for i in r}
    assert (13, 14) in runs and (4, 5, 6) in runs


@pytest.mark.parametrize(
    "limit, runs, layers",
    [(0, 0, 0), (1, 0, 0), (2, 23, 46), (3, 23, 68), (16, 23, 68)],
)
def test_run_length_follows_the_switch(limit, runs, layers):
    got = run_groups(_k31_kinds(), limit, WRITES, write_first=True)
    assert len(got) == runs and sum(map(len, got)) == layers
    assert all(2 <= len(r) <= max(limit, 2) for r in got)


def test_a_long_stretch_splits_at_the_limit():
    kinds = {i: WHOLE for i in range(1, 8)}
    assert run_groups(kinds, 3) == [(1, 2, 3), (4, 5, 6)]
    assert run_groups(kinds, 4) == [(1, 2, 3, 4), (5, 6, 7)]


def test_runs_end_where_the_stream_is_read_and_where_builds_differ():
    kinds = {1: WHOLE, 2: WHOLE, 3: WHOLE, 4: FFN, 5: WHOLE, 6: WHOLE, 7: WHOLE}
    # an aux hidden state after layer 2: it ends its run
    assert run_groups(kinds, 3, breaks={2}) == [(1, 2), (5, 6, 7)]
    assert run_groups(kinds, 3, breaks={1}) == [(2, 3), (5, 6, 7)]
    # layers 6 and 7 run another build than layer 5
    assert run_groups(kinds, 3, same=lambda i, j: (i < 6) == (j < 6)) == [
        (1, 2, 3),
        (6, 7),
    ]


def test_the_switch(monkeypatch):
    monkeypatch.delenv("VLLM_KIMI_SD_RUN", raising=False)
    assert run_limit() == 0
    for value, want in (("0", 0), ("1", 0), ("2", 2), ("3", 3)):
        monkeypatch.setenv("VLLM_KIMI_SD_RUN", value)
        assert run_limit() == want


def test_build_overrides(monkeypatch):
    names = {"late", "tail", "cflag"}
    monkeypatch.delenv("VLLM_KIMI_SD_RUN_BUILD", raising=False)
    assert build_overrides(names) == {}
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "late=2, tail=1")
    assert build_overrides(names) == {"late": 2, "tail": 1}
    for bad in ("nope=1", "late", "late=x"):
        monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", bad)
        with pytest.raises(ValueError, match="VLLM_KIMI_SD_RUN_BUILD"):
            build_overrides(names)
    # the step's shape and the checks-only fields are not build knobs
    for shape in ("tokens=8", "nblocks=3", "dbg=1", "timeline=1", "bw=1"):
        monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", shape)
        with pytest.raises(ValueError, match="VLLM_KIMI_SD_RUN_BUILD"):
            build_overrides(names | {"tokens", "nblocks", "dbg", "timeline", "bw"})


@pytest.fixture
def capturing(monkeypatch):
    """Whether the stream is in a capture (a CPU stand-in)."""
    state = SimpleNamespace(on=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.on)
    return state


def test_tables_of_a_capture_are_written_after_it(capturing):
    tables = RunTables(torch.device("cpu"), 4, 6)
    eager = tables.take()
    tables.write(eager, [[1] * 6])
    assert eager[0].tolist() == [1] * 6 and not tables.pending
    capturing.on = True
    a, b = tables.take(), tables.take()
    assert a.data_ptr() not in (b.data_ptr(), eager.data_ptr())
    tables.defer(a, [[2] * 6, [3] * 6])
    tables.defer(b, [[4] * 6])
    # nothing is written inside the capture
    assert tables.flush() == 0 and len(tables.pending) == 2
    assert not a.any() and not b.any()
    capturing.on = False
    assert tables.flush() == 2 and not tables.pending
    assert a[:2].tolist() == [[2] * 6, [3] * 6] and b[0].tolist() == [4] * 6
    assert tables.flush() == 0


def test_tables_never_run_out(capturing):
    tables = RunTables(torch.device("cpu"), 2, 3)
    seen = set()
    for i in range(3 * RunTables.CHUNK):
        capturing.on = i % 2 == 0
        t = tables.take()
        assert t.shape == (2, 3) and t.dtype == torch.int64
        seen.add(t.data_ptr())
        del t  # a captured launch keeps the address only
    assert len(seen) == 3 * RunTables.CHUNK


class _Whole:
    """A layer's own kernel (``layers.WholeLayer``): records its launch."""

    def __init__(self, idx, log, state_len=10):
        self.layer = SimpleNamespace(layer_idx=idx)
        self.runner = SimpleNamespace(
            step_begin=lambda: log.append("epoch"),
            launch_args=lambda: {},
            peer_args=lambda: {},
        )
        self.width, self.first, self.log = 8, idx == 1, log
        self.state = torch.zeros(4, 6, state_len)

    def builds(self):
        return [("k1", self.layer.layer_idx), ("k2", self.layer.layer_idx)]

    def caches(self):
        return self.state, None

    def launch(self, step, positions, prefix, blocks, delta):
        self.log.append(("sep", self.layer.layer_idx))
        return prefix, blocks, ("out", self.layer.layer_idx)


def _run(monkeypatch, log, layers=(1, 2, 3), stub=False):
    """A run over ``layers`` whose rows and kernel launch are recorded."""
    pytest.importorskip("flydsl")
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    owner = SimpleNamespace(
        tables=RunTables(torch.device("cpu"), run.MAX_LAYERS, run.ROW_WORDS),
        k1s=torch.zeros(8, dtype=torch.uint8),
        stub=stub,
        engaged=lambda width: log.append(("engaged", width)),
    )
    kernels = [_Whole(i, log) for i in layers]
    head = KdaRun(owner, kernels, SimpleNamespace(state_len=10))  # type: ignore
    monkeypatch.setattr(
        KdaRun,
        "rows",
        lambda self, step, prefix, blocks, delta, out, every=None: [
            [
                k.layer.layer_idx,
                id(prefix),
                id(out) if out is not None and k is self.layers[-1] else 0,
            ]
            + [0] * (run.ROW_WORDS - 3)
            for k in self.layers
        ],
    )
    monkeypatch.setattr(
        run,
        "run_launch",
        lambda key, *, table, nlayers, k1s, **kw: log.append(("run", table, nlayers)),
    )
    members = [RunMember(head, k) for k in kernels[1:]]
    return head, members, owner


def test_a_run_is_one_launch_and_its_other_layers_pass_through(monkeypatch, capturing):
    log: list = []
    head, members, owner = _run(monkeypatch, log)
    prefix, blocks, delta = torch.zeros(8, 4), torch.zeros(8, 2, 4), torch.ones(8, 4)
    got = head.launch(None, None, prefix, blocks, delta)
    assert got[0] is prefix and got[1] is blocks and got[2].shape == prefix.shape
    for m in members:
        # nothing between a run's layers exists outside the kernel
        assert m.launch(None, None, *got) == got
    assert [e[0] if isinstance(e, tuple) else e for e in log] == [
        "engaged",
        "epoch",
        "run",
    ]
    _, table, n = log[-1]
    assert n == 3 and table is head.table
    # an eager launch wrote its rows at once
    assert table[:3, 0].tolist() == [1, 2, 3] and not owner.tables.pending
    assert table[2, 2].item() == id(got[2]) and table[0, 2].item() == 0
    # the separate launches' builds stay compiled (a step the run does not serve)
    assert head.builds() == [(k, i) for i in (1, 2, 3) for k in ("k1", "k2")]
    assert all(m.builds() == [] for m in members)


def test_a_captured_run_takes_its_own_table(monkeypatch, capturing):
    log: list = []
    head, _, owner = _run(monkeypatch, log)
    prefix, blocks, delta = torch.zeros(8, 4), torch.zeros(8, 2, 4), torch.ones(8, 4)
    capturing.on = True
    tabs = []
    for _ in range(2):  # two graphs
        head.launch(None, None, prefix, blocks, delta)
        tabs.append(log[-1][1])
    assert tabs[0] is not tabs[1]
    assert all(t is not head.table for t in tabs)
    assert len(owner.tables.pending) == 2 and not tabs[0].any()
    capturing.on = False
    decode = object.__new__(SpecializedDecode)
    decode.runs = owner  # type: ignore[assignment]
    decode.before_step()
    assert not owner.tables.pending
    assert all(t[:3, 0].tolist() == [1, 2, 3] for t in tabs)


def test_an_eager_run_rewrites_its_table_when_a_row_changed(monkeypatch, capturing):
    log: list = []
    head, _, owner = _run(monkeypatch, log)
    writes = []
    write = owner.tables.write
    owner.tables.write = lambda t, rows: (writes.append(1), write(t, rows))
    prefix, blocks, delta = torch.zeros(8, 4), torch.zeros(8, 2, 4), torch.ones(8, 4)
    monkeypatch.setattr(torch, "empty_like", lambda t: prefix)
    for _ in range(3):
        head.launch(None, None, prefix, blocks, delta)
    assert len(writes) == 1
    head.launch(None, None, torch.zeros(8, 4), blocks, delta)
    assert len(writes) == 2


@pytest.mark.parametrize("why", ["delta", "state"])
def test_a_step_the_run_does_not_serve_keeps_the_separate_launches(
    monkeypatch, capturing, why
):
    log: list = []
    head, members, _ = _run(monkeypatch, log)
    prefix, blocks = torch.zeros(8, 4), torch.zeros(8, 2, 4)
    delta = None if why == "delta" else torch.ones(8, 4)
    if why == "state":
        head.layers[0].state = torch.zeros(4, 6, 7)
    got = head.launch(None, None, prefix, blocks, delta)
    for m in members:
        got = m.launch(None, None, *got)
    assert log == [("sep", 1), ("sep", 2), ("sep", 3)]
    assert got[2] == ("out", 3)


def test_step_layers_route_through_the_run(monkeypatch, capturing):
    log: list = []
    head, members, _ = _run(monkeypatch, log, layers=(4, 5, 6))
    step = Step(8, {}, {4: head, 5: members[0], 6: members[1]})  # type: ignore
    x = (torch.zeros(8, 4), torch.zeros(8, 2, 4), torch.ones(8, 4))
    for i in (4, 5, 6):
        x = step.layer(i)(None, *x)  # type: ignore[misc]
    assert [e[0] for e in log if isinstance(e, tuple)] == ["engaged", "run"]
    assert step.layer(7) is None


def _install(monkeypatch, limit, fail=(), reasons=(), stub=False, aux=(), restart=True):
    """``runs.install`` over a 16-layer model (K K K D ...; block-write layer
    12) with recorded compiles; returns (runs, kernels by layer, log lines).
    ``restart``: the run kernel takes a block-write layer as a run's first."""
    pytest.importorskip("flydsl")
    import vllm.distributed as distributed

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run as run_mod
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import layers as layers_mod

    monkeypatch.setattr(run_mod, "BLOCK_WRITE", restart, raising=False)

    monkeypatch.setenv("VLLM_KIMI_SD_RUN", str(limit))
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_STUB", "1" if stub else "0")
    monkeypatch.setattr(
        distributed, "get_tp_group", lambda: SimpleNamespace(cpu_group=None)
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    class Whole(_Whole):
        pass

    monkeypatch.setattr(layers_mod, "WholeLayer", Whole)
    log: list = []
    kinds = {i: FFN if i % 4 == 3 else WHOLE for i in range(1, 16)}
    kernels = {i: Whole(i, log) for i, k in kinds.items() if k == WHOLE}
    for i, k in kernels.items():
        k.layer.is_block_write_layer = i % 12 == 0
        k.layer.prev_valid_blocks = -(-i // 12)
    compiled = []

    def compile_run(run, key):
        compiled.append(key)
        if key.nblocks in fail:
            raise RuntimeError("no build")

    monkeypatch.setattr(runs_mod, "compile_run", compile_run)
    monkeypatch.setattr(
        runs_mod,
        "run_key",
        lambda run, kernel, width, over, bw=False: run.RunBuild(
            tokens=width,
            qlen=8,
            nblocks=kernel.layer.prev_valid_blocks + (1 if bw else 0),
            state_len=10,
            **({"bw": 1} if bw else {}),
        ),
    )
    monkeypatch.setattr(
        runs_mod, "deployment_reasons", lambda runner, kernels: list(reasons)
    )
    lines: list = []
    monkeypatch.setattr(runs_mod.logger, "info", lambda msg, *a: lines.append(msg % a))
    decode = SimpleNamespace(
        runner=SimpleNamespace(scratch=torch.zeros(1), fault={}),
        backbone=SimpleNamespace(aux_hidden_state_layers=aux),
        config=SimpleNamespace(widths=(8,)),
        kernels={8: dict(kernels)},
    )
    return runs_mod.install(decode, kinds), decode.kernels[8], lines, compiled


def test_a_block_write_layer_starts_its_run(monkeypatch):
    runs, by, lines, compiled = _install(monkeypatch, 3)
    assert runs is not None and not lines
    heads = {i for i, k in by.items() if isinstance(k, KdaRun)}
    members = {i for i, k in by.items() if isinstance(k, RunMember)}
    assert heads == {1, 4, 8, 12} and members == {2, 5, 6, 9, 10, 13, 14}
    assert runs.stats[8] == (4, 11, 11, ())
    # layer 12's run: the build of the layers behind it (2 blocks), its first
    # row a block-write row
    assert sorted((k.nblocks, k.bw) for k in compiled) == [(1, 0), (2, 1)]
    assert by[12].key.bw == 1 and by[12].key.nblocks == 2 and by[8].key.bw == 0


def test_install_replaces_the_layers_of_a_run(monkeypatch):
    runs, by, lines, compiled = _install(monkeypatch, 3, restart=False)
    assert runs is not None and not lines
    heads = {i for i, k in by.items() if isinstance(k, KdaRun)}
    members = {i for i, k in by.items() if isinstance(k, RunMember)}
    # a kernel without the prefix restart: layer 12 keeps its launches
    assert heads == {1, 4, 8, 13} and members == {2, 5, 6, 9, 10, 14}
    assert runs.stats[8] == (4, 10, 11, (12,))
    assert sorted(k.nblocks for k in compiled) == [1, 2]
    assert runs.k1s is not None and runs.k1s.numel() > 0
    once: list = []
    monkeypatch.setattr(
        runs_mod.logger, "info_once", lambda msg, *a, **k: once.append(msg % a)
    )
    runs.engaged(8)
    assert once[0].startswith(
        runs_mod.ON + ": 4 runs, 10 layers of 11 KDA layers at width 8, 1 in "
        "their own launches [12] (VLLM_KIMI_SD_RUN=3, build RunBuild("
    )


def test_install_off_is_untouched(monkeypatch):
    runs, by, lines, compiled = _install(monkeypatch, 0)
    assert runs is None and not lines and not compiled
    assert not any(isinstance(k, KdaRun | RunMember) for k in by.values())


def test_a_build_that_does_not_compile_falls_back_with_one_line(monkeypatch):
    runs, by, lines, _ = _install(monkeypatch, 3, fail={2})
    assert runs is not None
    assert {i for i, k in by.items() if isinstance(k, KdaRun)} == {1, 4, 8}
    assert not any(isinstance(by[i], KdaRun | RunMember) for i in (12, 13, 14))
    assert len(lines) == 1 and lines[0].startswith(runs_mod.OFF + " at width 8")
    assert "nblocks 2" in lines[0] and "RuntimeError: no build" in lines[0]


def test_no_build_at_all_is_off_with_its_lines(monkeypatch):
    runs, by, lines, _ = _install(monkeypatch, 3, fail={1, 2})
    assert runs is None
    assert not any(isinstance(k, KdaRun | RunMember) for k in by.values())
    assert len(lines) == 3 and all(line.startswith(runs_mod.OFF) for line in lines)


def test_an_excluded_deployment_is_off_with_one_line(monkeypatch):
    runs, by, lines, compiled = _install(monkeypatch, 3, reasons=["the ReplaySSM ring"])
    assert runs is None and not compiled
    assert lines == [runs_mod.OFF + ": the ReplaySSM ring; separate launches"]


def test_the_stub_compiles_no_run_build(monkeypatch):
    runs, by, lines, compiled = _install(monkeypatch, 3, stub=True)
    assert runs is not None and runs.stub and not compiled and not lines
    assert {i for i, k in by.items() if isinstance(k, KdaRun)} == {1, 4, 8, 12}


def test_an_aux_hidden_state_ends_a_run(monkeypatch):
    runs, by, _, _ = _install(monkeypatch, 3, aux=(6,))
    # the stock loop reads the stream after layer 5 (aux layer 6)
    assert isinstance(by[4], KdaRun) and isinstance(by[5], RunMember)
    assert not isinstance(by[6], KdaRun | RunMember)
    assert runs is not None and runs.stats[8][:2] == (4, 10)


def test_dsa_final_handoff_requires_matching_consumer(monkeypatch, capturing):
    """Auxiliary capture, an uncompiled partner or a stale slot blocks handoff."""
    pytest.importorskip("flydsl")
    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import dsa, layers

    head, _, _ = _run(monkeypatch, [], layers=(4, 5, 6))
    head.key.handoff = 1
    prev = object.__new__(dsa.DsaM1Layer)
    prev.layer = SimpleNamespace(layer_idx=3)
    prev.runner = SimpleNamespace(dcp=1)
    prev.q = prev.width = 8
    prev.pre = True
    prev.key = SimpleNamespace(standalone=False)
    prev.chunks = [(0, 8, 3)]
    prev.front = prev.next_run = None
    key = k2.K2Build(tokens=8, nblocks=4, dsa=2)
    monkeypatch.setattr(layers, "_k2_key", lambda *args, **kwargs: key)
    compiled: list = []
    monkeypatch.setattr(layers, "compile_build", compiled.append)
    runs_mod._link_handoffs({3: prev}, [head], {4}, None)
    assert prev.next_run is None and not compiled
    runs_mod._link_handoffs({3: prev}, [head], set(), None)
    assert (
        id(prev.next_run) == id(head) and len(compiled) == 1 and not compiled[0].reduce
    )

    seen = []
    monkeypatch.setattr(
        dsa, "_k2", lambda *args, **kwargs: seen.append(kwargs["defer_final"])
    )
    prefix, blocks = torch.zeros(8, 4), torch.zeros(8, 2, 4)
    head.key.state_len = 9
    assert prev.post(None, prefix, blocks, None, None) is None and seen == [False]
    head.key.state_len = 10
    marker = prev.post(None, prefix, blocks, None, None)
    assert seen == [False, True] and marker == runs_mod.PendingFinal(3, head)
    rows = head.rows

    def record(step, prefix, blocks, delta, out):
        assert delta is None and out is not None
        return rows(step, prefix, blocks, delta, out)

    monkeypatch.setattr(head, "rows", record)
    assert head.launch(None, None, prefix, blocks, marker)[2].shape == prefix.shape
    with pytest.raises(RuntimeError, match="consumer changed"):
        head.launch(None, None, prefix, blocks, runs_mod.PendingFinal(2, head))
