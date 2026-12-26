# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K31_AB (opt-in; inert unless K31_AB_CTL is set): same-server A/B of switches that
are read at build or graph-capture time, toggled at run time through the engine
core by a watched switch file (never an HTTP route: a Rust frontend would not
mount one).

Variants. "A" is the process environment. Others come from
  K31_AB_VARIANTS = "B:K31_MARKOV_PSTEP=1,K31_MBX_ONEROUND=1;C:K31_MARKOV_WAVE_VB=1"
Code that consults such a switch calls `env(name, default)` (the active variant's
override, else os.environ) at the Python point where it decides, and `values(name,
default)` where it must provision for every variant (buffers, JIT modules). With
K31_AB_CTL unset both are plain os.environ reads, so the served path is unchanged.

Graph sets. After the stock capture, every CudaGraphManager captures each FULL
descriptor whose num_tokens is in K31_AB_TOKENS (target manager, default "18,48" =
DEP b3 / b8 at k5) or K31_AB_DTOKENS (drafter managers, default "15,40") once more
per variant, with `env` returning that variant's values. Switching is then a choice
of graph per step (no recapture, no device flag): the target manager's replay of a
target size ticks a per-rank step counter and picks the variant; the drafter
managers replay the variant chosen by the target tick of the same step. A variant
set whose capture recorded no `note()` from a variant code path is dropped and
logged (a no-op arm never runs as "B"), unless the variant sets K31_AB_KEEP=1
(a declared null arm, or an eager-only arm proven by its run-time notes).

DRS. Graph splicing during capture does not advance the schedule. A composite
replays one fixed graph, so supplying variants disables composite replay for every
arm of this runner. With the recorder alone, DRS may run but its replays produce
no target-only timing rows. A period spanning such replays is -1. For complete
target-only comparisons, use K31_DRS=0 consistently across arms.

Schedule (control file, JSON, polled by mtime every 0.25 s; a new "epoch" applies):
  {"epoch": n, "schedule": ["A","B","A","B","A"], "dwell": 400, "align": 256, "after": "A"}
     blocks start at s0 = the first multiple of `align` at or after (seq at poll +
     align); every rank counts the same target replays in DEP lockstep, so all ranks
     switch on the same step (checked from the acks and the per-step rows).
  {"epoch": n, "cycle": ["A","B"], "dwell": 1, "skew": 1}
     rank r runs cycle[((seq - s0) // dwell + r * skew) % len]: mixed variants
     across ranks on the same step (hang test).
Per rank ($K31_AB_DIR, default dirname(K31_AB_CTL)):
  ab.<host>.r<rank>.<pid>.csv  seq,epoch,arm,alt,tokens,t_ns,period_ms,fwd_ms
     (alt 1 = the variant graph replayed; 0 = the stock graph; period = GPU
     e0(n) -> e0(n+1) of consecutive target replays, CUDA events, never synced)
  ack.<host>.r<rank>.<pid>.json  {"epoch", "s0", "seq_poll", "t"} at each epoch
  cap.<host>.r<rank>.<pid>.json  per manager and variant: descs, notes, kept
and one log line per rank and variant: "K31_AB engaged: <manager> variant B ...".

Rank agreement (P14; default on, K31_AB_AGREE=0 restores the per-rank poll).
  (a) Agreed epochs. No rank applies a new control file on its own poll. Every
      K31_AB_AGREE target ticks (default 32) all ranks read the control file and
      all-reduce (MAX, a dedicated CPU gloo group created at the target capture)
      [crc, -crc, seq, -seq] of what they read. A new file is applied only when
      every rank read the same bytes, and then from the same base seq on every
      rank: s0 = the first multiple of `align` at or after (agreed seq + align)
      (cycle mode with align 1: agreed seq + 1). A straddled poll can no longer
      give ranks s0 values one `align` apart. A rank count mismatch in seq is
      logged and counted (agree.* in the ack); it means the precondition "every
      rank ticks the same target replays" is broken (e.g. DP dummy steps).
      The gloo group carries a timeout (K31_AB_AGREE_TIMEOUT, default 120 s): on
      any agreement error the rank stops switching (arm "A" from the next step,
      no further agreements; the error is in the ack and the log).
  (b) Step-pinned eager reads. execute_model records the arm of the target
      replay it launched (A when the step ran no FULL target replay) with its
      ExecuteModelState; sample_tokens pins that arm (`pin`), so eager readers of
      the step (HeadGather in compute_logits, the drafter context fork) and the
      drafter graph replays follow the forward's arm even if another target tick
      ran in between. The next tick clears the pin.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from collections.abc import Callable, Iterable
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

_CTL = os.environ.get("K31_AB_CTL", "")
ENABLED = bool(_CTL)
_DIR = os.environ.get("K31_AB_DIR") or (os.path.dirname(_CTL) if _CTL else "")


def _parse_variants(s: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for part in s.split(";"):
        part = part.strip()
        if not part:
            continue
        name, _, kvs = part.partition(":")
        ov: dict[str, str] = {}
        for kv in kvs.split(","):
            k, sep, v = kv.strip().partition("=")
            if sep and k:
                ov[k] = v
        out[name.strip()] = ov
    return out


VARIANTS: dict[str, dict[str, str]] = (
    _parse_variants(os.environ.get("K31_AB_VARIANTS", "")) if ENABLED else {}
)
VARIANTS.pop("A", None)


def _toks(name: str, default: str) -> set[int]:
    return {int(x) for x in os.environ.get(name, default).split(",") if x.strip()}


TOKENS = _toks("K31_AB_TOKENS", "18,48")
DTOKENS = _toks("K31_AB_DTOKENS", "15,40")

_S: dict[str, Any] = {
    "cap": None,  # variant being captured (None: stock capture / run time)
    "arm": "A",  # variant of the current step
    "notes": {},  # tag -> count during a variant capture
    "seq": 0,
    "epoch": None,
    "mode": "schedule",
    "arms": ["A"],
    "dwell": 1 << 30,
    "after": "A",
    "s0": 1 << 62,
    "skew": 0,
    "pre_arm": "A",
    "t_poll": 0.0,
    "mtime": None,
    "cur": None,
    "pend": [],
    "rows": [],
    "f": None,
    "t_flush": 0.0,
    "err": 0,
    "rank": None,
    "capinfo": {},
    "rt": {},
    "pin": None,  # (b) arm pinned by sample_tokens for the step it samples
    "ticked": False,  # a target replay ticked/unticked since step_start()
}
# (a) rank agreement state
_AGREE_EVERY = max(0, int(os.environ.get("K31_AB_AGREE", "32") or 0))
_AG: dict[str, Any] = {
    "pg": None,
    "tried": False,
    "error": None,
    "crc_applied": None,
    "raw": None,
    "crc": 0,
    "mtime": None,
    "n": 0,
    "seq_spread": 0,
    "split": 0,
    "applied": 0,
}
_LOCK = threading.Lock()


# ---------------------------------------------------------------- switch reads
def env(name: str, default: str | None = None) -> str | None:
    """The active variant's value of a switch, else os.environ. Active = the variant
    being captured; outside a capture, the current step's arm (eager code paths of
    a step follow its arm too)."""
    if not ENABLED:
        return os.environ.get(name, default)
    v = _S["cap"] if _S["cap"] is not None else _eff_arm()
    if v != "A":
        ov = VARIANTS.get(v, {})
        if name in ov:
            return ov[name]
    return os.environ.get(name, default)


def _eff_arm() -> str:
    """Run-time arm for eager reads and non-target graph replays: the pinned arm of
    the step being sampled, else the latest target tick's arm."""
    p = _S["pin"]
    return p if p is not None else _S["arm"]


def values(name: str, default: str | None = None) -> set[str | None]:
    """Every value a switch takes over A and the variants (provision for all)."""
    out = {os.environ.get(name, default)}
    for ov in VARIANTS.values():
        if name in ov:
            out.add(ov[name])
    return out


def note(tag: str) -> None:
    """A variant code path ran: counted per capture (drops no-op variant sets) and,
    at run time, per arm (eager paths; dumped to rt.<host>.r<rank>.<pid>.json)."""
    if not ENABLED:
        return
    if _S["cap"] is not None:
        n = _S["notes"]
    else:
        n = _S["rt"].setdefault(_eff_arm(), {})
    n[tag] = n.get(tag, 0) + 1


def capturing() -> str | None:
    return _S["cap"]


# ---------------------------------------------------------------- rank / files
def _rank() -> int:
    if _S["rank"] is None:
        try:
            import torch.distributed as dist

            _S["rank"] = dist.get_rank() if dist.is_initialized() else -1
        except Exception:
            _S["rank"] = -1
    return _S["rank"]


def _path(kind: str, ext: str) -> str:
    return os.path.join(_DIR, f"{kind}.{socket.gethostname()}.r{_rank()}.{os.getpid()}.{ext}")


def _dump(kind: str, obj: Any) -> None:
    try:
        os.makedirs(_DIR, exist_ok=True)
        p = _path(kind, "json")
        with open(p + ".tmp", "w") as f:
            json.dump(obj, f, indent=1)
        os.replace(p + ".tmp", p)
    except Exception as e:  # never break serving
        logger.warning("K31_AB %s dump failed: %r", kind, e)


# ---------------------------------------------------------------- capture
def capture_variants(
    mgr: Any,
    full_mode: Any,
    stock_capture: Callable[[], None],
    is_target: bool,
) -> None:
    """Called by CudaGraphManager.capture after the stock capture: one extra graph
    per variant for the selected FULL descriptors (`stock_capture` re-runs the
    capture loop over `mgr._capture_descs`, warmup included)."""
    if not ENABLED or not VARIANTS:
        return
    name = type(mgr).__name__
    if is_target:
        setup_agreement()
    toks = TOKENS if is_target else DTOKENS
    sel = [
        d
        for d in list(mgr.graphs)
        if d.cg_mode == full_mode and d.num_tokens in toks and d.num_ubatches == 1
    ]
    rec = _S["capinfo"].setdefault(name, {})
    if not sel:
        rec["_none"] = {
            "tokens": sorted(toks),
            "full_descs": sorted(
                {d.num_tokens for d in mgr.graphs if d.cg_mode == full_mode}
            )[:64],
        }
        logger.info("K31_AB %s: no FULL desc with tokens in %s", name, sorted(toks))
        _dump("cap", _S["capinfo"])
        return
    saved_g, saved_d = mgr.graphs, mgr._capture_descs
    alt: dict[str, dict] = {}
    try:
        for v in VARIANTS:
            mgr.graphs, mgr._capture_descs = {}, {full_mode: sel}
            _S["cap"], _S["notes"] = v, {}
            t0 = time.time()
            try:
                stock_capture()
            except Exception as e:
                # Never drop a variant silently: in DEP the other ranks would wait in
                # the next capture's collectives (a hang). Fail the boot loudly.
                logger.error("K31_AB %s variant %s capture FAILED: %r", name, v, e)
                rec[v] = {"failed": repr(e)[:300]}
                _dump("cap", _S["capinfo"])
                raise
            notes = dict(_S["notes"])
            # K31_AB_KEEP=1 in a variant keeps its set without a capture note: a pure
            # null arm (separately captured graph of identical code) or an eager-only
            # arm whose engagement is a run-time note (rt.*.json), e.g. K31_DRF_CTX_EARLY.
            keep = VARIANTS.get(v, {}).get("K31_AB_KEEP", "0") == "1"
            kept = bool(notes) or keep
            if keep and not notes:
                notes = {"_keep": 1}
            rec[v] = {
                "descs": [[d.num_tokens, d.num_reqs] for d in sel],
                "notes": notes,
                "kept": kept,
                "capture_s": round(time.time() - t0, 1),
            }
            if kept:
                alt[v] = dict(mgr.graphs)
                logger.info(
                    "K31_AB engaged: %s variant %s rank %d tokens %s notes %s",
                    name,
                    v,
                    _rank(),
                    sorted({d.num_tokens for d in sel}),
                    notes,
                )
            else:
                logger.info(
                    "K31_AB %s variant %s: no variant code path in the capture; set dropped",
                    name,
                    v,
                )
    finally:
        _S["cap"] = None
        mgr.graphs, mgr._capture_descs = saved_g, saved_d
    mgr._k31_ab_graphs = alt
    _dump("cap", _S["capinfo"])


# ---------------------------------------------------------------- run time
def _apply(c: dict, seq: int, how: str) -> None:
    """Install control `c` read at target seq `seq` (the same seq on every rank in
    agreed mode)."""
    _S["epoch"] = c.get("epoch")
    _S["pre_arm"] = _arm_for(seq + 1)  # old epoch parameters (still in _S here)
    if "cycle" in c:
        _S["mode"] = "cycle"
        _S["arms"] = list(c["cycle"]) or ["A"]
        _S["skew"] = int(c.get("skew", 0))
        al = max(1, int(c.get("align", 1)))
        _S["s0"] = -(-(seq + al) // al) * al if al > 1 else seq + 1
    else:
        _S["mode"] = "schedule"
        _S["arms"] = list(c.get("schedule") or ["A"])
        al = max(1, int(c.get("align", 256)))
        _S["s0"] = -(-(seq + al) // al) * al
        _S["skew"] = 0
    _S["dwell"] = max(1, int(c.get("dwell", 1 << 30)))
    _S["after"] = c.get("after", "A")
    ack = {"epoch": _S["epoch"], "s0": _S["s0"], "seq_poll": seq, "t": time.time(),
           "mode": _S["mode"], "arms": _S["arms"], "dwell": _S["dwell"], "how": how}
    if how == "agreed":
        ack["agree"] = {k: _AG[k] for k in ("n", "seq_spread", "split", "applied")}
    _dump("ack", ack)
    logger.info("K31_AB epoch %s at seq %d (%s): s0 %d %s", _S["epoch"], seq, how, _S["s0"], c)


def _poll() -> None:
    """Legacy per-rank poll (K31_AB_AGREE=0): each rank applies at its own seq."""
    now = time.monotonic()
    if now - _S["t_poll"] < 0.25:
        return
    _S["t_poll"] = now
    try:
        st = os.stat(_CTL)
    except OSError:
        return
    if st.st_mtime == _S["mtime"]:
        return
    try:
        with open(_CTL) as f:
            c = json.load(f)
    except Exception:
        return  # partial write: next poll
    _S["mtime"] = st.st_mtime
    if c.get("epoch") == _S["epoch"]:
        return
    _apply(c, _S["seq"], "poll")


def agreed() -> bool:
    return _AG["pg"] is not None and _AG["error"] is None


def setup_agreement() -> None:
    """Create the agreement group (collective over the default group: called on
    every rank at the same point, the target manager's K31_AB capture)."""
    if _AG["tried"] or not ENABLED or _AGREE_EVERY <= 0:
        return
    _AG["tried"] = True
    try:
        import datetime

        import torch.distributed as dist

        if not dist.is_initialized():
            logger.warning("K31_AB agreement off: torch.distributed not initialized")
            return
        to = float(os.environ.get("K31_AB_AGREE_TIMEOUT", "120"))
        _AG["pg"] = dist.new_group(backend="gloo", timeout=datetime.timedelta(seconds=to))
        logger.info("K31_AB rank agreement on: every %d target ticks, world %d, timeout %.0f s",
                    _AGREE_EVERY, dist.get_world_size(), to)
    except Exception as e:
        _AG["error"] = f"group: {e!r}"[:300]
        logger.error("K31_AB agreement group FAILED (%r): switching stays at A", e)


def _crc(b: bytes | None) -> int:
    import zlib

    return (zlib.crc32(b) + 1) if b else 0  # 0 = no file


def _read_ctl() -> tuple[int, bytes | None]:
    try:
        st = os.stat(_CTL)
    except OSError:
        return 0, None
    if st.st_mtime != _AG["mtime"]:
        try:
            with open(_CTL, "rb") as f:
                raw = f.read()
        except OSError:
            return _AG["crc"], _AG["raw"]
        _AG["mtime"], _AG["raw"], _AG["crc"] = st.st_mtime, raw, _crc(raw)
    return _AG["crc"], _AG["raw"]


def _agree(seq: int) -> None:
    """(a): all ranks agree on the control bytes and the base seq, then apply."""
    import torch
    import torch.distributed as dist

    crc, raw = _read_ctl()
    t = torch.tensor([crc, -crc, seq, -seq], dtype=torch.int64)
    try:
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=_AG["pg"])
    except Exception as e:
        _AG["error"] = f"all_reduce at seq {seq}: {e!r}"[:300]
        logger.error("K31_AB agreement FAILED at seq %d (%r): switching stops (arm A)", seq, e)
        _stop_switching(seq)
        return
    _AG["n"] += 1
    cmax, cmin, smax, smin = int(t[0]), -int(t[1]), int(t[2]), -int(t[3])
    if smax != smin:
        _AG["seq_spread"] += 1
        if _AG["seq_spread"] <= 5:
            logger.warning("K31_AB agreement: target seq differs across ranks (%d..%d)", smin, smax)
    if cmax != cmin:
        _AG["split"] += 1  # ranks read different bytes (mid-write): next window
        return
    if cmax == 0 or cmax == _AG["crc_applied"]:
        return
    try:
        c = json.loads(raw)  # identical bytes on every rank (crc agreed)
    except Exception:
        return  # partial write read alike everywhere: next window
    _AG["crc_applied"] = cmax
    if c.get("epoch") == _S["epoch"]:
        return
    _AG["applied"] += 1
    _apply(c, smax, "agreed")


def _stop_switching(seq: int) -> None:
    _S.update(mode="schedule", arms=["A"], after="A", s0=seq + 1, pre_arm="A", skew=0)
    _dump("ack", {"epoch": _S["epoch"], "s0": _S["s0"], "seq_poll": seq, "t": time.time(),
                  "how": "stopped", "error": _AG["error"]})


def _arm_for(seq: int) -> str:
    if seq < _S["s0"]:
        return _S["pre_arm"]  # the previous epoch's arm until this epoch's first block
    k = (seq - _S["s0"]) // _S["dwell"]
    arms = _S["arms"]
    if _S["mode"] == "cycle":
        r = max(0, _rank())
        return arms[(k + r * _S["skew"]) % len(arms)]
    if k < len(arms):
        return arms[k]
    return _S["after"]


def tick(desc: Any) -> None:
    """Target-size replay of the model manager: advance the step, pick the arm."""
    import torch

    if _AG["pg"] is None or _AG["error"] is not None:
        if _AG["error"] is None:
            _poll()
        _S["seq"] += 1
    else:
        _S["seq"] += 1
        if _S["seq"] % _AGREE_EVERY == 0:
            _agree(_S["seq"])
    seq = _S["seq"]
    arm = _arm_for(seq)
    _S["arm"] = arm
    _S["pin"] = None
    _S["ticked"] = True
    e0 = torch.cuda.Event(enable_timing=True)
    e0.record()
    _S["cur"] = [seq, _S["epoch"], arm, 0, desc.num_tokens, time.time_ns(), e0, None]


def skip_composite() -> None:
    """A-only DRS replay. A full composite has no target-only timing events.

    Leave a sequence gap so _resolve marks any period spanning one or more
    composites as -1. Never charge those steps to the previous target replay.
    """
    _S["seq"] += 1
    logger.warning_once(
        "K31_AB skips DRS composites. Set K31_DRS=0 for target-only event timing."
    )


def untick() -> None:
    """A target replay of a size outside TOKENS (or an eager step): the stock arm."""
    _S["arm"] = "A"
    _S["pin"] = None
    _S["ticked"] = True


def step_start() -> None:
    """execute_model entry: no target replay of this step yet."""
    _S["ticked"] = False


def step_arm() -> str:
    """The arm of this step's forward (execute_model end): the target tick's arm, or
    "A" when the step ran no FULL target replay (eager / piecewise steps)."""
    return _S["arm"] if _S["ticked"] else "A"


def pin(arm: str | None) -> None:
    """(b) sample_tokens: eager reads and drafter replays follow `arm` until the
    next target tick."""
    _S["pin"] = arm


def graph_for(mgr: Any, desc: Any) -> Any:
    """The variant graph of this step's arm for `desc`, or None (stock graph). The
    target manager follows its tick; the other managers (drafter) the pinned arm."""
    arm = _S["arm"] if is_target_manager(mgr) else _eff_arm()
    if arm == "A":
        return None
    g = (getattr(mgr, "_k31_ab_graphs", None) or {}).get(arm, {}).get(desc)
    cur = _S["cur"]
    if g is not None and cur is not None and cur[7] is None and cur[4] == desc.num_tokens:
        cur[3] = 1
    return g


def after(desc: Any) -> None:
    import torch

    cur = _S["cur"]
    if cur is None or cur[7] is not None or desc.num_tokens != cur[4]:
        return
    e1 = torch.cuda.Event(enable_timing=True)
    e1.record()
    cur[7] = e1
    _S["pend"].append(cur)
    _S["cur"] = None
    _resolve()


def _resolve() -> None:
    pend = _S["pend"]
    out = []
    while len(pend) >= 2 and pend[1][6].query() and pend[0][7].query():
        a, b = pend[0], pend[1]
        per = a[6].elapsed_time(b[6]) if b[0] == a[0] + 1 else -1.0
        fwd = a[6].elapsed_time(a[7])
        out.append(f"{a[0]},{a[1]},{a[2]},{a[3]},{a[4]},{a[5]},{per:.4f},{fwd:.4f}\n")
        pend.pop(0)
    if len(pend) > 4096:
        del pend[:-64]
    if out:
        _S["rows"].extend(out)
    now = time.time()
    if now - _S["t_flush"] > 2.0 and _S["rows"]:
        _S["t_flush"] = now
        try:
            if _S["f"] is None:
                os.makedirs(_DIR, exist_ok=True)
                _S["f"] = open(_path("ab", "csv"), "w")
                _S["f"].write("seq,epoch,arm,alt,tokens,t_ns,period_ms,fwd_ms\n")
            _S["f"].write("".join(_S["rows"]))
            _S["f"].flush()
            _S["rows"] = []
            if _S["rt"]:
                _dump("rt", {"seq": _S["seq"], "notes": _S["rt"]})
        except Exception as e:
            _S["err"] += 1
            if _S["err"] < 5:
                logger.warning("K31_AB row write failed: %r", e)


def is_target_manager(mgr: Any) -> bool:
    return type(mgr).__name__ == "ModelCudaGraphManager"


def wants(tokens: Iterable[int], desc: Any) -> bool:
    return desc.num_tokens in tokens
