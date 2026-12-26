# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DEGEN-RC2 boot self-test of NIXL GPU registrations over RDMA (opt-in, diagnostics).

`K31_NIXL_REG_SELFTEST=<modes>` (comma list; unset = off):
  whole   register every KV storage range as ONE MR (the pre-int-61 registration) in a private probe agent and RDMA-READ
          a sentinel page at every K31_NIXL_REG_SELFTEST_STEP_MB (default 1024) offset plus the last page of each MR;
          an affected process (DEGEN-RC root cause: a >= 4 GiB GPU MR whose RDMA translation is right only for its
          first 2^32 / 2^35 bytes) shows bad probes past the edge. This is the per-process control: it tells whether
          THIS process's memory placement would have been hit by the old registration.
  pieces  the same for the registration actually served (the <= REG_CHUNK pieces); every piece must be clean.
The probes READ from the probed MR (remote side) into a small, separately registered buffer, so the probed memory is
only read over RDMA; the sentinel pages are written locally (cudaMemcpy) and the original bytes are restored after.
The probe agents use UCX with K31_NIXL_REG_SELFTEST_TLS (default rc,cuda_copy: NIC loopback, never cuda_ipc), set only
while they are created. A probe that does not finish within K31_NIXL_REG_SELFTEST_TIMEOUT_S (default 120) is abandoned
(boot continues). Bad probes are decoded: alias=<j> when the READ returned probe j's sentinel (offset aliasing, e.g.
x -> x mod 2^32), zero, or other. One log line per mode ("K31_NIXL_REG_SELFTEST mode=..."), and one JSON record per
process in K31_NIXL_REG_SELFTEST_DIR (default $K31_XV_DIR) as selftest_<host>_<pid>.json.
K31_NIXL_REG_SELFTEST_FAIL=1: raise at boot when a SERVED piece (mode pieces) is bad."""
import json
import os
import socket
import threading
import time

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

MODES = [m.strip() for m in os.environ.get("K31_NIXL_REG_SELFTEST", "").split(",") if m.strip()]
STEP = int(float(os.environ.get("K31_NIXL_REG_SELFTEST_STEP_MB", "1024")) * (1 << 20))
PROBE = int(os.environ.get("K31_NIXL_REG_SELFTEST_PROBE_KB", "64")) * 1024
TLS = os.environ.get("K31_NIXL_REG_SELFTEST_TLS", "rc,cuda_copy")
TIMEOUT = float(os.environ.get("K31_NIXL_REG_SELFTEST_TIMEOUT_S", "120"))
FAIL = os.environ.get("K31_NIXL_REG_SELFTEST_FAIL", "0") == "1"
# rig-only kill test of the detector: READ offset x of an MR from x mod 2^SIM_ALIAS instead (the observed fault)
SIM_ALIAS = int(os.environ.get("K31_NIXL_REG_SELFTEST_SIM_ALIAS", "0") or 0)
MAGIC = 0x5E1F7E57 << 32  # high word of every sentinel int64; low word = probe index * 2^16 + word index (mod 2^16)
_ENV_LOCK = threading.Lock()


def enabled() -> bool:
    return bool(MODES)


def _view(ptr: int, nbytes: int, dev: int) -> torch.Tensor:
    from vllm.utils.extensible_tensor import uint8_tensor_from_ptr

    return uint8_tensor_from_ptr(int(ptr), int(nbytes), int(dev))


def probe_offsets(length: int, step: int = STEP, probe: int = PROBE) -> list[int]:
    """Probe page offsets inside one MR: every `step` bytes, plus the MR's last page (probe-aligned)."""
    last = (length - probe) // probe * probe
    offs = list(range(0, max(last, 0) + 1, step))
    if last >= 0 and (not offs or offs[-1] != last):
        offs.append(last)
    return offs


def _sentinel(i: int, words: int, dev) -> torch.Tensor:
    w = torch.arange(words, dtype=torch.int64, device=dev) & 0xFFFF
    return w + (MAGIC + ((i & 0xFFFF) << 16))


def _decode(got: torch.Tensor, n_probes: int) -> str:
    """Classify a bad probe page: alias=<j> (probe j's sentinel came back), zero, or other."""
    w = got.view(torch.int64)
    if not bool(w.any()):
        return "zero"
    w0 = int(w[0])
    if (w0 >> 32) & 0xFFFFFFFF == (MAGIC >> 32):
        j = (w0 >> 16) & 0xFFFF
        if j < n_probes and bool(torch.equal(w, _sentinel(j, w.numel(), w.device))):
            return f"alias={j}"
        return "sentinel-other"
    return "other"


def _make_agent(name: str):
    from vllm.distributed.nixl_utils import NixlWrapper, nixl_agent_config

    with _ENV_LOCK:
        old = os.environ.get("UCX_TLS")
        os.environ["UCX_TLS"] = TLS
        try:
            cfg = nixl_agent_config(backends=["UCX"]) if nixl_agent_config is not None else None
            return NixlWrapper(name, cfg)
        finally:
            if old is None:
                os.environ.pop("UCX_TLS", None)
            else:
                os.environ["UCX_TLS"] = old


def _probe_mode(mode: str, mrs: list[tuple[int, int, int]], dev: int, res: dict) -> None:
    """READ sentinel pages from every MR in `mrs` [(start, length, device)] through a fresh agent pair."""
    t0 = time.time()
    tag = f"k31st-{mode}-{socket.gethostname()}-{os.getpid()}"
    probes = []  # (mr index, offset in MR, absolute address)
    for k, (start, length, _) in enumerate(mrs):
        for off in probe_offsets(length):
            probes.append((k, off, start + off))
    n = len(probes)
    words = PROBE // 8
    d = torch.device("cuda", dev)
    saved = torch.empty((n, PROBE), dtype=torch.uint8, device=d)
    out = torch.zeros((n, PROBE), dtype=torch.uint8, device=d)
    views = [_view(addr, PROBE, dev) for _, _, addr in probes]
    planted = False
    src = dst = src_descs = dst_descs = h = remote = None
    try:
        src = _make_agent(tag + "-src")
        dst = _make_agent(tag + "-dst")
        t_agents = time.time()
        # save the original bytes, then plant probe i's sentinel at its page
        for i, v in enumerate(views):
            saved[i].copy_(v)
        planted = True
        for i, v in enumerate(views):
            v.copy_(_sentinel(i, words, d).view(torch.uint8))
        torch.cuda.synchronize(d)
        src_descs = src.get_reg_descs([(s, ln, dv, "") for s, ln, dv in mrs], "VRAM")
        src.register_memory(src_descs)
        t_reg = time.time()
        dst_descs = dst.get_reg_descs([(out.data_ptr(), out.numel(), dev, "")], "VRAM")
        dst.register_memory(dst_descs)
        remote = dst.add_remote_agent(src.get_agent_metadata())
        local = dst.get_xfer_descs([(out.data_ptr() + i * PROBE, PROBE, dev) for i in range(n)], "VRAM")
        rem_addrs = [addr if not SIM_ALIAS else mrs[k][0] + (off % (1 << SIM_ALIAS)) for k, off, addr in probes]
        rem = src.get_xfer_descs([(a_, PROBE, dev) for a_ in rem_addrs], "VRAM")
        h = dst.initialize_xfer("READ", local, rem, remote, b"k31st")
        st = dst.transfer(h)
        while st not in ("DONE", "ERR"):
            if time.time() - t_reg > TIMEOUT:
                st = "TIMEOUT"
                break
            time.sleep(0.001)
            st = dst.check_xfer_state(h)
        t_x = time.time()
        res["state"] = st
        bad = []
        if st == "DONE":
            torch.cuda.synchronize(d)
            for i in range(n):
                exp = _sentinel(i, words, d).view(torch.uint8)
                if not torch.equal(out[i], exp):
                    bad.append(i)
        res.update(
            probes=n,
            bad=len(bad),
            mrs=len(mrs),
            gib=sum(m[1] for m in mrs) / (1 << 30),
            max_mr_gib=max(m[1] for m in mrs) / (1 << 30),
            agents_s=round(t_agents - t0, 3),
            reg_s=round(t_reg - t_agents, 3),
            xfer_s=round(t_x - t_reg, 4),
            bad_list=[
                {"mr": probes[i][0], "off_gib": round(probes[i][1] / (1 << 30), 4),
                 "mr_gib": round(mrs[probes[i][0]][1] / (1 << 30), 3), "got": _decode(out[i], n),
                 "got_off_gib": None}
                for i in bad[:64]
            ],
        )
        for b in res["bad_list"]:
            if b["got"].startswith("alias="):
                j = int(b["got"].split("=")[1])
                b["got_off_gib"] = round(probes[j][1] / (1 << 30), 4) if probes[j][0] == b["mr"] else \
                    f"mr{probes[j][0]}+{probes[j][1] / (1 << 30):.4f}"
        if bad:
            first = min(probes[i][1] for i in bad)
            res["first_bad_off_gib"] = round(first / (1 << 30), 4)
            ok_hi = [probes[i][1] for i in range(n) if i not in set(bad)]
            res["max_ok_off_gib"] = round(max(ok_hi) / (1 << 30), 4) if ok_hi else None
    finally:
        # restore the original bytes before anything else uses the KV memory
        if planted:
            for i, v in enumerate(views):
                v.copy_(saved[i])
            torch.cuda.synchronize(d)
        for fn in (
            lambda: h is not None and dst.release_xfer_handle(h),
            lambda: remote is not None and dst.remove_remote_agent(remote),
            lambda: dst_descs is not None and dst.deregister_memory(dst_descs),
            lambda: src_descs is not None and src.deregister_memory(src_descs),
        ):
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                res.setdefault("cleanup_errors", []).append(repr(e)[:200])
        res["total_s"] = round(time.time() - t0, 3)


def run(whole: list[tuple[int, int, int, str]], pieces: list[tuple[int, int, int, str]], rank: int) -> dict:
    """Probe the requested modes; returns {mode: result}. Never raises unless FAIL and a served piece is bad."""
    if not MODES:
        return {}
    out = {}
    by_mode = {"whole": whole, "pieces": pieces}
    for mode in MODES:
        mrs = [(int(s), int(ln), int(dv)) for s, ln, dv, *_ in by_mode.get(mode) or []]
        if not mrs:
            continue
        dev = mrs[0][2]
        res: dict = {"mode": mode}
        th = threading.Thread(target=_guard, args=(mode, mrs, dev, res), daemon=True, name=f"k31st-{mode}")
        th.start()
        th.join(TIMEOUT + 60)
        if th.is_alive():
            res["state"] = "ABANDONED"
        verdict = ("AFFECTED" if res.get("bad") else "CLEAN") if res.get("state") == "DONE" else \
            f"INCONCLUSIVE({res.get('state') or res.get('error', '?')[:80]})"
        res["verdict"] = verdict
        out[mode] = res
        logger.warning(
            "K31_NIXL_REG_SELFTEST mode=%s rank=%d host=%s pid=%d VERDICT=%s mrs=%s gib=%.2f max_mr_gib=%.3f probes=%s "
            "bad=%s first_bad_off_gib=%s max_ok_off_gib=%s agents_s=%s reg_s=%s xfer_s=%s total_s=%s bad_list=%s",
            mode, rank, socket.gethostname(), os.getpid(), verdict, res.get("mrs"), res.get("gib", 0.0),
            res.get("max_mr_gib", 0.0), res.get("probes"), res.get("bad"), res.get("first_bad_off_gib"),
            res.get("max_ok_off_gib"), res.get("agents_s"), res.get("reg_s"), res.get("xfer_s"), res.get("total_s"),
            json.dumps(res.get("bad_list", [])[:8]),
        )
    d = os.environ.get("K31_NIXL_REG_SELFTEST_DIR") or os.environ.get("K31_XV_DIR")
    if d:
        try:
            os.makedirs(d, exist_ok=True)
            p = os.path.join(d, f"selftest_{socket.gethostname()}_{os.getpid()}.json")
            with open(p + ".tmp", "w") as f:
                json.dump({"host": socket.gethostname(), "pid": os.getpid(), "rank": rank, "t": time.time(),
                           "step": STEP, "probe": PROBE, "tls": TLS, "modes": out,
                           "whole": [(int(s), int(ln)) for s, ln, *_ in whole],
                           "pieces": [(int(s), int(ln)) for s, ln, *_ in pieces]}, f)
            os.replace(p + ".tmp", p)
        except Exception as e:  # noqa: BLE001
            logger.warning("K31_NIXL_REG_SELFTEST: record write failed: %r", e)
    if FAIL and (out.get("pieces") or {}).get("verdict") == "AFFECTED":
        raise RuntimeError(f"K31_NIXL_REG_SELFTEST: a served NIXL registration piece is bad: {out['pieces']}")
    return out


def _guard(mode, mrs, dev, res):
    try:
        torch.cuda.set_device(dev)
        _probe_mode(mode, mrs, dev, res)
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)[:300]
        res.setdefault("state", "ERROR")
