# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL GPU KV registration in pieces (Kimi K3.1 GB300 max-throughput port).

Root cause this guards against: on some
processes a GPU memory registration (MR) of 4 GiB or more is translated over
RDMA in >= 4 GiB units, and every unit after the first aliases onto the first
(offset x -> x mod 2^k). It hits the READ source (P) and the WRITE destination
(D) alike and corrupts transferred KV; NVLink / cuda_ipc is unaffected. Static
predictor: an MR whose start address is 2^k-aligned with k >= 32 and that is
longer than 2^k.

- `VLLM_K31_NIXL_REG_CHUNK_GB=<g>` (default 2, "0" = off):
  register each VRAM KV storage as regions of at most g GiB, cut only at points
  no transfer page straddles. NIXL needs a strided descriptor to lie in one
  registered region, so every strided (Nx5) descriptor list handed to NIXL is
  split at the piece starts (`split_strided`); the flattened descriptor order,
  hence every descriptor id, is unchanged. Peers learn the cuts from
  `NixlAgentMetadata.k31_reg_cuts`.
- `VLLM_K31_NIXL_REG_ALIGN_CHECK=fail|warn|off` (default fail): refuse (or warn
  about) a VRAM registration region predicted to alias.

Bit-exact: only how the memory is registered changes.
"""

import os

import numpy as np

from vllm.logger import init_logger

logger = init_logger(__name__)

REG_CHUNK = int(
    float(os.environ.get("VLLM_K31_NIXL_REG_CHUNK_GB", "2") or 0) * (1 << 30)
)
REG_ALIGN_CHECK = (
    os.environ.get("VLLM_K31_NIXL_REG_ALIGN_CHECK", "fail").strip().lower()
)


def alias_risk(start: int, length: int) -> int:
    """log2 of the aliasing unit if the MR [start, start + length) is predicted
    to alias over RDMA, else 0."""
    start, length = int(start), int(length)
    if start <= 0 or length <= (1 << 32):
        return 0
    k = (start & -start).bit_length() - 1
    return k if k >= 32 and length > (1 << k) else 0


def check_registration(ranges, what: str = "KV") -> None:
    """Refuse (or warn about) registration regions predicted to alias."""
    if REG_ALIGN_CHECK == "off" or not ranges:
        return
    risky = [(int(r[0]), int(r[1]), alias_risk(r[0], r[1])) for r in ranges]
    risky = [r for r in risky if r[2]]
    ctz = [((int(r[0]) & -int(r[0])).bit_length() - 1) for r in ranges if int(r[0]) > 0]
    logger.info(
        "VLLM_K31_NIXL_REG_ALIGN_CHECK(%s): %s %d regions, max %.3f GiB, "
        "max start ctz %s, %d predicted to alias",
        REG_ALIGN_CHECK,
        what,
        len(ranges),
        max(int(r[1]) for r in ranges) / (1 << 30),
        max(ctz or [0]),
        len(risky),
    )
    if not risky:
        return
    msg = (
        f"VLLM_K31_NIXL_REG_ALIGN_CHECK: {what} registration region(s) predicted "
        "to alias over RDMA (start 2^k-aligned, k >= 32, longer than 2^k: "
        "offsets >= 2^k would map to x mod 2^k): "
        + ", ".join(
            f"0x{s:x}+{ln / (1 << 30):.2f}GiB(k={k})" for s, ln, k in risky[:8]
        )
        + "; register in pieces (VLLM_K31_NIXL_REG_CHUNK_GB, default 2)"
    )
    if REG_ALIGN_CHECK == "fail":
        raise RuntimeError(msg)
    logger.warning(msg)


def split_strided(descs, cuts):
    """Split Nx5 strided descs (addr, len, dev, stride, count) so that no row
    has elements in two registration pieces (pieces start at `cuts`).

    The flattened element order is unchanged, so descriptor ids are too.
    `cuts` None / fewer than 2 pieces: returned unchanged. Raises if a single
    element straddles a cut (the registration was cut inside a transfer page),
    instead of letting NIXL reject it later or transfer through two MRs.
    """
    if cuts is None or len(cuts) < 2:
        return descs
    d = np.asarray(descs, dtype=np.uint64)
    if d.ndim != 2 or d.shape[1] != 5 or len(d) == 0:
        return descs
    c = np.asarray(sorted(int(x) for x in cuts), dtype=np.int64)
    # Padded sub-blocks produce one row per remote block. Most rows
    # lie entirely inside one MR. Check both ends in bulk, then split
    # only rows spanning a registration boundary in the original order.
    if len(d) >= 64:
        a, ln, _, st, n = d.T
        first = np.searchsorted(c.view(np.uint64), a, side="right")
        end = a + (np.maximum(n, 1) - 1) * st + (np.maximum(ln, 1) - 1)
        last = np.searchsorted(c.view(np.uint64), end, side="right")
        crossing = np.flatnonzero(first != last)
        if not len(crossing):
            return d.copy()
        # For dense crossings keep the linear pass over the whole array.
        # For sparse crossings reuse the sorted cuts and copy unchanged runs.
        if len(crossing) * 4 < len(d):
            parts = []
            start = 0
            for i in crossing:
                if i > start:
                    parts.append(d[start:i])
                parts.append(_split_rows(d[i : i + 1], c))
                start = i + 1
            if start < len(d):
                parts.append(d[start:])
            return np.concatenate(parts)
    return _split_rows(d, c)


def _split_rows(d: np.ndarray, c: np.ndarray) -> np.ndarray:
    out = []
    for a, ln, dev, st, n in d.astype(np.int64).tolist():
        if n <= 1 or st == 0:
            starts = np.asarray([a], dtype=np.int64)
            pieces = np.searchsorted(c, starts, side="right")
            last = np.searchsorted(c, starts + max(ln, 1) - 1, side="right")
            if np.any(pieces != last):
                _straddle(a, ln)
            out.append((a, ln, dev, st, n))
            continue
        k = np.arange(n, dtype=np.int64)
        starts = a + k * st
        piece = np.searchsorted(c, starts, side="right")
        last = np.searchsorted(c, starts + max(ln, 1) - 1, side="right")
        if np.any(piece != last):
            _straddle(int(starts[np.argmax(piece != last)]), ln)
        brk = (np.flatnonzero(np.diff(piece)) + 1).tolist()
        for k0, k1 in zip([0, *brk], [*brk, n]):
            out.append((a + k0 * st, ln, dev, st, k1 - k0))
    return np.array(out, dtype=np.uint64).reshape(-1, 5)


def _straddle(addr: int, length: int) -> None:
    raise RuntimeError(
        "VLLM_K31_NIXL_REG_CHUNK_GB: a NIXL transfer descriptor "
        f"(0x{addr:x}+{length}) straddles a registration piece boundary; "
        "the KV layout has pages the piece planner does not know. Set "
        "VLLM_K31_NIXL_REG_CHUNK_GB=0 to register whole storages (then RDMA "
        "transfers past 4 GiB into a storage may alias on affected processes)."
    )


def chunk_registration(ranges, bases, lens, strides, counts, chunk=None):
    """Split registration ranges [(start, length, device, meta)] into pieces of
    at most `chunk` bytes whose cuts fall where no region page
    (base + b * stride, length len) of the given regions is strictly inside.
    A range with no such cut within `chunk` keeps its next valid cut (pieces
    may then exceed `chunk`)."""
    chunk = chunk or REG_CHUNK
    starts, ends = [], []
    for base, length, stride, n in zip(bases, lens, strides, counts):
        b = np.arange(int(n), dtype=np.int64) * int(stride) + int(base)
        starts.append(b)
        ends.append(b + int(length))
    if not starts:
        return ranges
    s = np.concatenate(starts)
    e = np.concatenate(ends)
    order = np.argsort(s, kind="stable")
    s, e = s[order], e[order]
    # A cut at p is valid unless some page has s < p < e: the running max end
    # of the pages starting before p must be <= p. Candidate cuts: page ends.
    run_end = np.maximum.accumulate(e)
    out = []
    for start, length, dev, meta in ranges:
        end = start + length
        lo, hi = np.searchsorted(s, start), np.searchsorted(s, end)
        cands = []
        for i in range(lo, hi):
            p = int(e[i])
            if p >= end:
                continue
            j = np.searchsorted(s, p, side="left")  # pages starting before p
            if j == 0 or int(run_end[j - 1]) <= p:
                cands.append(p)
        cands = sorted(set(cands))
        pos, k = start, 0
        while end - pos > chunk:
            best = None
            while k < len(cands) and cands[k] <= pos + chunk:
                if cands[k] > pos:
                    best = cands[k]
                k += 1
            if best is None:
                best = next((c for c in cands[k:] if c > pos), None)
                if best is None:
                    break
            out.append((pos, best - pos, dev, meta))
            pos = best
        out.append((pos, end - pos, dev, meta))
    sizes = [o[1] for o in out] or [0]
    if max(sizes) >= 1 << 32:
        logger.warning(
            "VLLM_K31_NIXL_REG_CHUNK_GB: a registration piece is %.3f GiB "
            "(>= 4 GiB): no valid cut within the chunk; RDMA transfers past 2^32 "
            "into it may land wrong",
            max(sizes) / (1 << 30),
        )
    logger.info(
        "VLLM_K31_NIXL_REG_CHUNK_GB: %d storage ranges (%.2f GiB) -> %d "
        "registration regions (max %.3f GiB, min %.3f GiB)",
        len(ranges),
        sum(r[1] for r in ranges) / (1 << 30),
        len(out),
        max(sizes) / (1 << 30),
        min(sizes) / (1 << 30),
    )
    return out


def merge_cuts(cuts: list[int] | None, ranges) -> list[int] | None:
    """Record registration piece starts (None while there is one piece)."""
    if len(ranges) < 2 and cuts is None:
        return [int(r[0]) for r in ranges] or None
    return sorted({*(cuts or []), *(int(r[0]) for r in ranges)})
