# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the recorder and DRS replay paths on CPU with fake events."""

from __future__ import annotations

import ast
import sys
import threading
import time
from collections import Counter, namedtuple
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch


def funcs(src, path, names, **scope):
    found = {}
    tree = ast.parse(src)
    if path == "cg":
        tree = next(
            c
            for c in tree.body
            if isinstance(c, ast.ClassDef) and c.name == "CudaGraphManager"
        )
    for item in ast.walk(tree):
        if isinstance(item, ast.FunctionDef) and item.name in names:
            item.decorator_list = []
            assert item.name not in found
            found[item.name] = item
    assert set(found) == set(names)
    tree = ast.Module(body=list(found.values()), type_ignores=[])
    exec(compile(tree, path, "exec"), scope)  # noqa: S102 - selected local engine methods only
    return NS(**scope)


def exercise(src):
    ops = Counter()
    tls = threading.local()
    log = Mock()

    class Event:
        def __init__(self, **kw):
            ops["event"] += 1

        def record(self):
            ops["record"] += 1

        def query(self):
            ops["query"] += 1
            if tls.splice:
                raise RuntimeError("event.query during capture")
            return True

        def elapsed_time(self, other):
            return 7.25

    state = {
        "arm": "A",
        "seq": 0,
        "epoch": 1,
        "pend": [],
        "cur": None,
        "t_flush": float("inf"),
        "rows": [],
    }
    names = ["tick", "after", "graph_for", "untick", "is_target_manager", "_resolve"]
    names.append("skip_composite")
    ab = funcs(
        src["k31_ab.py"],
        "k31_ab",
        names,
        _S=state,
        _AG={"pg": None, "error": None},
        _poll=lambda: ops.update(["poll"]),
        _arm_for=lambda n: "A",
        time=time,
        logger=log,
        ENABLED=True,
        VARIANTS={},
        TOKENS={16},
    )
    drs = funcs(
        src["drs.py"],
        "drs",
        ["splicing", "replay_or_splice", "create", "defer", "run"],
        DUMP=None,
        _TLS=tls,
        splice=lambda g: ops.update(["splice:" + g.label]),
        drs_env_on=lambda: True,
        logger=log,
        k31_ab=ab,
        sg_flags_for=lambda req: frozenset(),
        _uva_sig=lambda: (),
        time=time,
    )
    cg = funcs(
        src["cudagraph_utils.py"],
        "cg",
        ["run_fullgraph"],
        CUDAGraphMode=NS(FULL=1),
        get_offloader=lambda: NS(sync_prev_onload=lambda: None),
        drs_replay_or_splice=drs.replay_or_splice,
        drs_splicing=drs.splicing,
        k31_ab=ab,
    )
    desc = namedtuple("Desc", "cg_mode num_tokens")(1, 16)
    mgr = type("ModelCudaGraphManager", (), {})()
    mgr.graphs = {desc: NS(label="target", replay=lambda: ops.update(["replay"]))}
    draft = NS(graphs={desc: NS(label="draft", replay=lambda: ops.update(["draft"]))})
    with patch.dict(sys.modules, torch=NS(cuda=NS(Event=Event))):
        tls.splice = False
        cg.run_fullgraph(mgr, desc)
        assert state["seq"] == 1 and len(state["pend"]) == 1
        tls.splice = True
        before = ops.copy()
        cg.run_fullgraph(mgr, desc)
        cg.run_fullgraph(draft, desc)
        assert ops - before == Counter({"splice:target": 1, "splice:draft": 1})
        assert state["seq"] == 1 and len(state["pend"]) == 1
        tls.splice = False

        def replay_drs(tokens):
            entry = NS(
                steps=0, tensors=(), graph=NS(replay=lambda: ops.update(["composite"]))
            )
            model = NS(
                _drs_pending={
                    "key": (),
                    "so": None,
                    "brs": None,
                    "bd": desc._replace(num_tokens=tokens),
                    "entry": entry,
                    "capture": False,
                    "nreq": tokens // 8,
                    "t0": time.perf_counter(),
                },
                main_stream=Mock(),
                _sg_flags=frozenset(),
                output_copy_stream=Mock(),
                _np1=NS(_input_batch=lambda *args: None, stats=Counter()),
                block_tables=NS(),
                kv_connector=Mock(),
            )
            driver = NS(
                _host_tail=lambda *a: 42,
                stats=Counter(),
                host_us=0.0,
                host_n=0,
                _last_log=0,
                log_every=2000,
                capture_ms=[],
            )
            assert drs.run(driver, model, None) == 42
            assert entry.steps == 1

        replay_drs(8)
        assert state["seq"] == 2  # T8 outside K31_AB_TOKENS still breaks the period.
        replay_drs(16)
        cg.run_fullgraph(mgr, desc)
        assert state["seq"] == 4
        assert state["rows"][0].split(",")[6] == "-1.0000"
        cg.run_fullgraph(mgr, desc)
        assert state["rows"][1].split(",")[6] == "7.2500"
        # No instrumentation in normal stock serving.
        ab.ENABLED = False
        before = ops.copy()
        cg.run_fullgraph(mgr, desc)
        assert ops - before == Counter({"replay": 1})
        replay_drs(16)
        assert state["seq"] == 5
        # A normal enabled variant still replays its selected graph.
        ab.ENABLED = True
        ab.VARIANTS = {"X": {"switch": "1"}}
        ab.tick.__globals__["_arm_for"] = lambda seq: "X"
        mgr._k31_ab_graphs = {"X": {desc: NS(replay=lambda: ops.update(["variant"]))}}
        cg.run_fullgraph(mgr, desc)
        assert ops["variant"] == 1 and state["pend"][-1][3] == 1

    # Run the original eligibility checks at the real DP, PP and DRS boundaries.
    for dp, pp in ((4, 1), (1, 2)):
        runner = NS(
            parallel_config=NS(data_parallel_size=dp, pipeline_parallel_size=pp)
        )
        assert drs.create(lambda: True, runner) is None
    runner = NS(parallel_config=NS(data_parallel_size=1, pipeline_parallel_size=1))
    assert drs.create(lambda: True, runner) is True
    runner = NS(
        _np1=NS(
            current_mode=lambda: "on", layout=NS(maxr=8), _eligible=lambda *a: True
        ),
        dp_size=1,
        pcp_manager=None,
        use_pp=False,
        is_last_pp_rank=True,
        speculator=NS(early_ctx_join=True),
        batch_sharder=None,
        aux_output_connector=None,
        masked_token_ids=None,
        uses_inputs_embeds=False,
        num_speculative_steps=7,
        decode_query_len=8,
        block_tables=NS(_num_dirty_rows=0),
        _drs_pending=None,
    )
    so = NS(
        num_scheduled_tokens={"x": 8, "y": 8},
        has_structured_output_requests=False,
        has_sync_kv_loads=False,
        has_pending_kv_transfers=False,
        skip_drafts=False,
        num_spec_tokens_to_schedule=7,
        scheduled_encoder_inputs=[],
    )
    brs = NS(req_ids=["x", "y"], idx_mapping_np=[0, 1])

    def setup():
        return NS(
            req_mode={},
            current_mode=lambda: "on",
            skip=0,
            stats=Counter(),
            disabled_reason=None,
            _sampler_ok=lambda *a: True,
            _near=lambda *a: (),
            _sampling_sig=lambda *a: (),
            per_request=False,
            cache={},
            failed=set(),
            seen_stock=0,
            _pending_verify={},
            warm=0,
            xverify=False,
            verify_after=0,
        )

    def defer(driver):
        return drs.defer(driver, runner, so, brs, desc, None, ())

    driver = setup()
    assert not defer(driver) and driver.disabled_reason and runner._drs_pending is None
    assert not defer(driver)
    # Requests that were never eligible are unaffected, even with variants.
    driver = setup()
    so.skip_drafts = True
    assert not defer(driver) and driver.disabled_reason is None
    so.skip_drafts = False
    for enabled in (True, False):
        driver = setup()
        ab.ENABLED = enabled
        ab.VARIANTS = {}
        assert defer(driver) and runner._drs_pending["capture"]
        driver.cache[runner._drs_pending["key"]] = object()
        assert defer(driver) and not runner._drs_pending["capture"]


def test_drs_ab_capture():
    """From any tests/ subfolder in the engine checkout, with no CUDA library."""
    base = next(
        p
        for p in Path(__file__).resolve().parents
        if (p / "vllm/v1/worker/gpu/drs.py").is_file()
    )
    folder = base / "vllm/v1/worker/gpu"
    files = {
        name: (folder / name).read_text()
        for name in ("k31_ab.py", "drs.py", "cudagraph_utils.py")
    }
    exercise(files)
