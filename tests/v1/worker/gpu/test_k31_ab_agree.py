# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K31_AB P14 rank agreement (CPU only, gloo): every rank must switch arms on the
same target step, also when the ranks' polls of the control file straddle steps.

N rank processes tick in lockstep (a gloo barrier per step stands in for the GPU
collectives) with random host jitter before each tick, while the parent rewrites
the control file with random schedules (dwell 1-4, cycle and schedule modes).
Per-(seq, rank) arms are compared across ranks. Self-test: the legacy per-rank poll
(K31_AB_AGREE=0) must show mixed-arm steps under the same load, or the check is
blind. Also checks the step pin (P14 b).

Run: python3 test_k31_ab_agree.py [--ranks 8] [--epochs 40]  (or pytest)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sys
import tempfile
import time

import torch
import torch.multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get(
    "K31_AB_SRC",
    os.path.join(HERE, "..", "..", "..", "..", "vllm", "v1", "worker", "gpu", "k31_ab.py"),
)
ARMS = ["A", "B", "C", "N"]


class _Ev:
    def __init__(self, **kw):
        pass

    def record(self, *a):
        pass

    def query(self):
        return True

    def elapsed_time(self, o):
        return 0.0


class _Desc:
    def __init__(self, n):
        self.num_tokens = n


def _load(ctl: str, agree: str):
    os.environ["K31_AB_CTL"] = ctl
    os.environ["K31_AB_VARIANTS"] = "B:X=1;C:X=2;N:Y=1"
    os.environ["K31_AB_TOKENS"] = "24"
    os.environ["K31_AB_AGREE"] = agree
    os.environ["K31_AB_AGREE_TIMEOUT"] = "60"
    spec = importlib.util.spec_from_file_location("k31_ab_ut", SRC)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    torch.cuda.Event = _Ev  # CPU test: the per-step CUDA events are stubs
    return m


def _rank_main(rank, world, initf, ctl, agree, steps, out, seed):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method="file://" + initf, rank=rank, world_size=world)
    ab = _load(ctl, agree)
    ab.setup_agreement()  # the target capture's call (collective)
    lock = dist.new_group(backend="gloo")
    rng = random.Random(seed * 1000 + rank)
    d = _Desc(24)
    rows = []
    t_ag = []
    for _ in range(steps):
        time.sleep(rng.random() * 0.004)  # host jitter: polls straddle steps
        ab.step_start()
        t0 = time.perf_counter()
        ab.tick(d)
        dt = time.perf_counter() - t0
        if ab._AGREE_EVERY and ab._S["seq"] % ab._AGREE_EVERY == 0:
            t_ag.append(dt)
        # (b): the eager read of this step after a later tick of another step
        arm = ab.step_arm()
        rows.append((ab._S["seq"], ab._S["epoch"], arm, ab.env("X", "0"), ab.env("Y", "0")))
        dist.barrier(group=lock)  # lockstep (GPU collectives in the server)
    with open(f"{out}.{rank}.json", "w") as f:
        json.dump({"rows": rows, "ag": dict((k, v) for k, v in ab._AG.items() if k in ("n", "seq_spread", "split", "applied", "error")),
                   "t_ag_ms": [1e3 * x for x in t_ag]}, f)
    dist.destroy_process_group()


def _writer(ctl, epochs, period, seed, stop_at):
    rng = random.Random(seed)
    n = 0
    for e in range(1, epochs + 1):
        if time.time() > stop_at:
            break
        if rng.random() < 0.5:
            k = rng.randint(4, 10)
            c = {"epoch": e, "schedule": [rng.choice(ARMS) for _ in range(k)], "dwell": rng.choice([1, 2, 4]),
                 "align": rng.choice([1, 4, 16]), "after": rng.choice(ARMS)}
        else:
            c = {"epoch": e, "cycle": rng.sample(ARMS, rng.randint(2, 4)), "dwell": rng.choice([1, 4]), "skew": 0,
                 "align": rng.choice([1, 4])}
        tmp = ctl + ".tmp"
        with open(tmp, "w") as f:
            json.dump(c, f)
        os.replace(tmp, ctl)
        n += 1
        time.sleep(period * (0.5 + rng.random()))
    return n


def run(world=8, epochs=40, agree="16", steps=1500, seed=1):
    tdir = tempfile.mkdtemp(prefix="k31ab_")
    ctl = os.path.join(tdir, "ctl.json")
    initf = os.path.join(tdir, "init")
    out = os.path.join(tdir, "rows")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_rank_main, args=(r, world, initf, ctl, agree, steps, out, seed)) for r in range(world)]
    for p in ps:
        p.start()
    time.sleep(3.0)  # group setup
    nep = _writer(ctl, epochs, 0.12, seed, time.time() + steps * 0.004)
    for p in ps:
        p.join(300)
        assert p.exitcode == 0, f"rank exit {p.exitcode}"
    R = [json.load(open(f"{out}.{r}.json")) for r in range(world)]
    by = {}
    for r, d in enumerate(R):
        for seq, ep, arm, x, y in d["rows"]:
            by.setdefault(seq, {})[r] = (arm, x, y)
    mixed = [s for s, v in by.items() if len(v) == world and len(set(v.values())) > 1]
    arms = [by[s][0][0] for s in sorted(by) if 0 in by[s]]
    switches = sum(1 for a, b in zip(arms, arms[1:]) if a != b)
    t_ag = [x for d in R for x in d["t_ag_ms"]]
    return dict(world=world, agree=agree, epochs_written=nep, steps=len(by), switches=switches, mixed=len(mixed),
                first_mixed=sorted(mixed)[:5], ag=R[0]["ag"], seq_spread=max(d["ag"]["seq_spread"] for d in R),
                t_ag_ms_p50=sorted(t_ag)[len(t_ag) // 2] if t_ag else None, t_ag_ms_max=max(t_ag) if t_ag else None)


def test_pin_and_step_arm():
    tdir = tempfile.mkdtemp(prefix="k31ab_pin_")
    ctl = os.path.join(tdir, "ctl.json")
    with open(ctl, "w") as f:
        json.dump({"epoch": 1, "schedule": ["B", "C"], "dwell": 1, "align": 1}, f)
    ab = _load(ctl, "0")  # legacy poll, single process: the pin API only
    d = _Desc(24)
    ab.tick(d)  # seq 1: applies epoch at seq 0 -> s0 1
    ab.step_start()
    ab.tick(d)  # seq 2
    a2 = ab.step_arm()
    ab.tick(d)  # seq 3 ticks before step 2 is sampled (async order)
    a3 = ab._S["arm"]
    assert a2 != a3, (a2, a3)
    ab.pin(a2)
    assert ab.env("X") == ab.VARIANTS[a2]["X"], "eager read must follow the pinned forward arm"
    ab.tick(d)
    assert ab._S["pin"] is None, "a new tick clears the pin"
    ab.step_start()
    assert ab.step_arm() == "A", "a step with no target replay runs A"


def test_agreement_8ranks():
    r = run(world=8, epochs=40, agree="16", steps=1500)
    print(r)
    assert r["mixed"] == 0 and r["seq_spread"] == 0 and r["switches"] >= 50, r


def test_legacy_poll_mixes():
    r = run(world=8, epochs=40, agree="0", steps=1500)
    print(r)
    assert r["mixed"] > 0, f"self-test: the legacy per-rank poll should mix arms under jitter: {r}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=1500)
    a = ap.parse_args()
    test_pin_and_step_arm()
    print("pin: PASS")
    ok = True
    for agree in ("16", "0"):
        r = run(world=a.ranks, epochs=a.epochs, agree=agree, steps=a.steps)
        good = (r["mixed"] == 0 and r["seq_spread"] == 0 and r["switches"] >= 50) if agree != "0" else r["mixed"] > 0
        ok &= good
        print(("PASS " if good else "FAIL ") + json.dumps(r))
    sys.exit(0 if ok else 1)
