# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NF12: lossless 12-bit packing of the TP8 shared-down (SD) and latent-up
(UP) BF16 rank shards for the joined decode kernel. Load time, per rank; the
BF16 originals stay untouched (prefill and the stock kernel keep reading them).

Fragment = the 8 BF16 values one lane feeds one MFMA (``gemv.loads`` /
``runtime.tiled.pack`` order): in 16-row task t and 128-column chunk c, lane
l = 16 g + r, step q holds row 16 t + r, columns 128 c + 32 q + 8 g .. + 8.

Value code (as runtime/nf12_head): sign, 3-bit offset h of the 7-bit high
magnitude byte (exponent >> 1) above the task's base, literal low byte (the
exponent LSB and 7 mantissa bits). A fragment is three dwords: z (the eight
4-bit codes, values 0..3 at bits 8k + {0..2, 7}, values 4..7 rotated left by
4), lo (low bytes of values 0..3), hi (low bytes of values 4..7). The decoder
rebuilds the original four dwords exactly:

    p = (z & 0x87878787) + db,  q = (rotr(z, 4) & 0x87878787) + db
    w0 = perm(p, lo, 0x05010400)  w1 = perm(p, lo, 0x07030602)
    w2 = perm(q, hi, 0x05010400)  w3 = perm(q, hi, 0x07030602)
with db = base * 0x01010101 (h + base <= 127: no carry into the sign bit).

Escapes: a fragment with a high byte outside [base, base + 7], or whose z
would be 0, stores z = 0, lo = escape index, hi = 0; its four original dwords
are entry ``lo`` of the task's side block.

Layout of one packed matrix (``layout``):

    payload  [task][chunk][plane z/lo/hi][lane][q]  int32 (3 KiB a chunk: one
             coalesced dwordx4 a lane and plane, as runtime.tiled)
    side     [task][64 * width] int32: escape entries 0 .. cap - 1 (4 dwords
             each), then [db, escape count, 0, 0]. Lane l of every wave loads
             dwords width * l ..: entry e, dword d sits in lane
             (4 e + d) // width, component (4 e + d) % width (ds_bpermute).
    SD: 448 tasks x 6 chunks, cap 15, width 1 (256 B a task): 8,372,224 B
    UP:  56 tasks x 28 chunks, cap 31, width 2 (512 B a task): 4,845,568 B
    O:  448 tasks x 12 chunks, cap 31, width 2 (512 B a task): 16,744,448 B
        (K31_NF12_O; payload in ``back.o_loads`` fragment order)

NF13 ("sd13", "o13"): the same codes with a 4-bit offset (16-unit
window, base 0..112): a fourth plane ``e`` (one dword a lane and chunk) holds
offset bit 3 of the chunk's 32 fragment values: for fragment q, bit 8 k + 2 q
is value k's bit 3 (k = 0..3, values 0..3) and bit 8 k + 2 q + 1 value 4 + k's.
The decoder shifts that bit to bit 3 of byte k and ``v_bfi``-merges it into
the masked code dword; z, lo, hi, side block and escapes are as NF12. A chunk
is 832 dwords (3328 B, 13 bits a value) in place of 768:

    SD13: 448 x 6 chunks, 9,060,352 B (vs 8,372,224 NF12, 11,010,048 BF16)
    O13: 448 x 12 chunks, 18,120,704 B (vs 16,744,448 NF12, 22,020,096 BF16)
"""

from typing import NamedTuple

import torch

# kind -> (rows, K, escape capacity a task, side dwords a lane)
KINDS = {
    "sd": (7168, 768, 15, 1),
    "up": (896, 3584, 31, 2),
    "o": (7168, 1536, 31, 2),  # K31_NF12_O, class NF12O
    "sd13": (7168, 768, 15, 1),  # NF13: 4-bit offset, plane e
    "o13": (7168, 1536, 31, 2),
}
WIDE = ("sd13", "o13")
CHUNK = {"sd": 768, "up": 768, "o": 768, "sd13": 832, "o13": 832}
MASK = 0x87878787
_SHIFT = (0, 8, 16, 24, 4, 12, 20, 28)


def layout(kind):
    """(tasks, chunks, cap, width, payload bytes, total bytes)."""
    rows, k, cap, width = KINDS[kind]
    tasks, n = rows // 16, k // 128
    payload = tasks * n * CHUNK[kind] * 4
    return tasks, n, cap, width, payload, payload + tasks * 256 * width


def _u32(x):
    """int64 holding 0 .. 2^32 - 1 -> int32 bits."""
    return torch.where(x >= 2**31, x - 2**32, x).to(torch.int32)


def fragments(x, kind):
    """(rows, K) BF16 -> int64 (tasks, chunks, 64 lanes, 4 q, 8 values), 16-bit."""
    tasks, n = layout(kind)[:2]
    v = x.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    v = v.view(tasks, 16, n, 4, 4, 8)  # t, r, c, q, g, e
    return v.permute(0, 2, 4, 1, 3, 5).reshape(tasks, n, 64, 4, 8)


def _dwords(f):
    """Fragments -> their four original dwords (low value in the low half)."""
    return f[..., 0::2] | (f[..., 1::2] << 16)


def _best_base(h, tasks, window=8):
    """The base covering the most fragments of each task: ``window`` units
    wide (8: NF12 offsets 0..7, 16: NF13 offsets 0..15), base + window <= 128."""
    lo = (h.amax(-1) - (window - 1)).clamp(min=0).view(tasks, -1)
    hi = h.amin(-1).view(tasks, -1)
    ok = (lo <= hi).to(torch.int32)
    cover = torch.zeros(tasks, 130, dtype=torch.int32, device=h.device)
    cover.scatter_add_(1, lo, ok)
    cover.scatter_add_(1, (hi + 1).clamp(max=129), -ok)
    return cover.cumsum(1)[:, : 129 - window].argmax(1)


def _e_shift(device):
    """(4 q, 8 values) bit position of value v's offset bit 3 in plane e."""
    return torch.tensor(
        [[8 * (v % 4) + 2 * q + v // 4 for v in range(8)] for q in range(4)],
        dtype=torch.int64,
        device=device,
    )


def pack(x, kind):
    """-> (uint8 buffer, per-task escape counts, per-task bases) or (None, counts,
    bases) when some task needs more than ``cap`` escapes (BF16 fallback)."""
    tasks, n, cap, width, payload_bytes, total = layout(kind)
    rows, k = KINDS[kind][:2]
    if not (
        x.dtype == torch.bfloat16 and tuple(x.shape) == (rows, k) and x.is_contiguous()
    ):
        raise ValueError(f"expected a contiguous BF16 {kind} shard {rows}x{k}")
    dev = x.device
    wide = kind in WIDE
    top = 15 if wide else 7
    f = fragments(x, kind)
    h = (f >> 8) & 127
    base = _best_base(h, tasks, top + 1)
    off = h - base.view(tasks, 1, 1, 1, 1)
    inside = ((off >= 0) & (off <= top)).all(-1)
    off = off.clamp(0, top)
    code = (off & 7) | ((f >> 8) & 128)
    sh = torch.tensor(_SHIFT, dtype=torch.int64, device=dev)
    z = (((code << sh) | (code >> (32 - sh))) & 0xFFFFFFFF).sum(-1)  # disjoint bits
    lob = f & 255
    lo = (lob[..., :4] << sh[:4]).sum(-1)
    hi = (lob[..., 4:] << sh[:4]).sum(-1)
    esc = ~inside | (z == 0)
    flat = esc.view(tasks, -1)
    count = flat.sum(1)
    if int(count.max()) > cap:
        return None, count, base
    idx = (flat.to(torch.int64).cumsum(1) - 1).view_as(z)
    z = torch.where(esc, torch.zeros_like(z), z)
    lo = torch.where(esc, idx, lo)
    hi = torch.where(esc, torch.zeros_like(hi), hi)
    buf = torch.zeros(total, dtype=torch.uint8, device=dev)
    words = buf.view(torch.int32)
    chunk = CHUNK[kind]
    pay = words[: payload_bytes // 4].view(tasks, n, chunk)
    planes = _u32(torch.stack([z, lo, hi], 2))
    pay[:, :, :768].copy_(planes.view(tasks, n, 768))
    if wide:
        e = ((off >> 3) << _e_shift(dev)).sum((-1, -2))  # disjoint bits
        pay[:, :, 768:].copy_(_u32(e))
    side = torch.zeros(tasks, 64 * width, dtype=torch.int64, device=dev)
    where = esc.nonzero()
    if len(where):
        t = where[:, 0]
        ent = idx[esc]
        orig = _dwords(f)[esc]
        for d in range(4):
            side[t, 4 * ent + d] = orig[:, d]
    side[:, 4 * cap] = base * 0x01010101
    side[:, 4 * cap + 1] = count
    words[payload_bytes // 4 :].view(tasks, 64 * width).copy_(_u32(side))
    return buf, count, base


def _perm(a, b, sel):
    """v_perm_b32: byte i = byte sel_i of {a (bytes 4..7), b (bytes 0..3)}."""
    out = torch.zeros_like(a)
    for i in range(4):
        s = (sel >> (8 * i)) & 255
        src = (b >> (8 * s)) & 255 if s < 4 else (a >> (8 * (s - 4))) & 255
        out |= src << (8 * i)
    return out


def decode(buf, kind):
    """The kernel's decoder on the whole matrix -> int64 dwords (tasks, chunks,
    64, 4 q, 4): planes, side block, ds_bpermute lane, masks exactly as
    gemv.nf12_decode."""
    tasks, n, cap, width, payload_bytes, total = layout(kind)
    if buf.dtype != torch.uint8 or buf.numel() != total:
        raise ValueError("NF12 buffer size")
    words = buf.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    wide = kind in WIDE
    chunk = CHUNK[kind]
    pay = words[: payload_bytes // 4].view(tasks, n, chunk)
    side = words[payload_bytes // 4 :].view(tasks, 64 * width)
    db = side[:, 4 * cap].view(tasks, 1, 1, 1)
    z, lo, hi = (
        pay[:, :, 256 * i : 256 * (i + 1)].view(tasks, n, 64, 4) for i in range(3)
    )
    rz = ((z >> 4) | (z << 28)) & 0xFFFFFFFF
    zm, rm = z & MASK, rz & MASK
    if wide:
        # offset bit 3: bit 8 k + 2 q (+ 1) of plane e to bit 8 k + 3
        ev = pay[:, :, 768:].view(tasks, n, 64, 1)
        for j in range(4):
            lo_s, hi_s = 2 * j - 3, 2 * j - 2
            xl = (ev >> lo_s) if lo_s >= 0 else (ev << -lo_s)
            xh = (ev >> hi_s) if hi_s >= 0 else (ev << -hi_s)
            zm[..., j : j + 1] = zm[..., j : j + 1] | (xl & 0x08080808)
            rm[..., j : j + 1] = rm[..., j : j + 1] | (xh & 0x08080808)
    p = (zm + db) & 0xFFFFFFFF
    q = (rm + db) & 0xFFFFFFFF
    out = torch.stack(
        [
            _perm(p, lo, 0x05010400),
            _perm(p, lo, 0x07030602),
            _perm(q, hi, 0x05010400),
            _perm(q, hi, 0x07030602),
        ],
        -1,
    )
    # Lane 4 e + d (width 1) or lane 2 e + d // 2, component d % 2 (width 2)
    # holds side dword 4 e + d: the bpermute source of entry e, dword d.
    e = lo & (16 * width - 1)
    t = torch.arange(tasks, device=buf.device).view(tasks, 1, 1, 1).expand_as(e)
    entry = torch.stack([side[t, 4 * e + d] for d in range(4)], -1)
    return torch.where((z == 0).unsqueeze(-1), entry, out)


def verify(buf, x, kind):
    """Bit-exact: every lane's decoded operand equals the original dwords."""
    return bool(torch.equal(decode(buf, kind), _dwords(fragments(x, kind))))


def _identity(t):
    return (
        t.data_ptr(),
        t.untyped_storage().data_ptr(),
        t.dtype,
        tuple(t.shape),
        tuple(t.stride()),
        t._version,
    )


class NF12Moe(NamedTuple):
    """Packed SD / UP of one four-layer join on one rank (``mode`` bit 0: SD,
    bit 1: UP, bit 2: SD in NF13). ``data[i]`` = (SD buffer or None, UP
    buffer or None)."""

    first: int
    mode: int
    sources: tuple
    data: tuple
    counts: tuple
    bases: tuple
    identities: tuple

    @classmethod
    def pack(cls, first, sources, mode, work_device=None):
        """``sources``: four (w_sd, w_up) local BF16 shards. -> (NF12Moe or None,
        per kind the layers that need the BF16 fallback). ``work_device`` (e.g.
        the CPU) packs and verifies a copy there; payloads land on the source's
        device, so only the packed bytes take device memory."""
        if len(sources) != 4 or mode not in (1, 2, 3, 4, 6):
            raise ValueError("Expected four layers and mode 1, 2, 3, 4 or 6")
        data: list = []
        counts: list = []
        bases: list = []
        unfit: dict[str, list[int]] = {"sd": [], "up": []}
        for i, (sd, up) in enumerate(sources):
            row: list = []
            crow: list = []
            brow: list = []
            for bit, kind, x in (
                (1 | 4, "sd13" if mode & 4 else "sd", sd),
                (2, "up", up),
            ):
                if not mode & bit:
                    row.append(None)
                    crow.append(None)
                    brow.append(None)
                    continue
                xw = x if work_device is None else x.to(work_device)
                buf, count, base = pack(xw, kind)
                if buf is None:
                    unfit[kind].append(first + i)
                elif not verify(buf, xw, kind):
                    raise RuntimeError(
                        f"NF12 {kind} layer {first + i} does not decode bit-exactly"
                    )
                elif buf.device != x.device:
                    host = buf
                    buf = host.to(x.device)
                    if not torch.equal(buf.cpu(), host.cpu()):
                        raise RuntimeError(f"NF12 {kind} layer {first + i} copy failed")
                row.append(buf)
                crow.append(count)
                brow.append(base)
            data.append(tuple(row))
            counts.append(tuple(crow))
            bases.append(tuple(brow))
        if unfit["sd"] or unfit["up"]:
            return None, unfit
        ids = tuple(_identity(t) for pair in sources for t in pair) + tuple(
            _identity(t) for row in data for t in row if t is not None
        )
        return cls(
            first,
            mode,
            tuple(tuple(p) for p in sources),
            tuple(data),
            tuple(counts),
            tuple(bases),
            ids,
        ), unfit

    def check(self):
        ids = tuple(_identity(t) for pair in self.sources for t in pair) + tuple(
            _identity(t) for row in self.data for t in row if t is not None
        )
        if ids != self.identities:
            raise RuntimeError("NF12 SD/UP sources or payload changed")

    def redirect(self, rows, mode, at, up_addresses=None):
        """Rewrite only private copies of the four scored join rows."""
        self.check()
        if mode != self.mode or len(rows) != 4:
            raise RuntimeError("NF12 SD/UP mode or group changed")
        for i, (row, (sd, up), (psd, pup)) in enumerate(
            zip(rows, self.sources, self.data)
        ):
            if row[at("slot")] != self.first + i or row[at("skip_k1")] != int(i == 0):
                raise RuntimeError("NF12 SD/UP descriptor order changed")
            if row[at("w_sd")] != sd.data_ptr():
                raise RuntimeError("NF12 SD source changed")
            if up_addresses is not None and row[at("w_up")] != up_addresses[i]:
                raise RuntimeError("NF12 UP source changed")
            if psd is not None:
                row[at("w_sd")] = psd.data_ptr()
            if pup is not None:
                row[at("w_up")] = pup.data_ptr()


class NF12O(NamedTuple):
    """K31_NF12_O: packed o_proj of one four-layer join on one rank.
    ``data[i]`` the NF12 buffer of layer first + i (kind "o"), ``sources[i]``
    its BF16 rank shard [7168, 1536] (kept: prefill and every other path read
    it). Fragment order = ``back.o_loads``: in 16-row task t and 128-column
    chunk c, lane l = 16 g + r, step q holds row 16 t + r, columns
    128 c + 32 q + 8 g .. + 8 (the half-line row-major loads' operands)."""

    first: int
    sources: tuple
    data: tuple
    counts: tuple
    bases: tuple
    identities: tuple

    @classmethod
    def pack(cls, first, sources, work_device=None, wide=False):
        """``sources``: four local BF16 O shards. -> (NF12O or None, the layers
        that need the BF16 fallback). ``work_device`` (e.g. the CPU) packs and
        verifies a copy there; payloads land on the source's device, so only
        the packed bytes take device memory. ``wide``: NF13 (kind
        "o13", 4-bit offsets; RunBuild.nf_o = 2)."""
        if len(sources) != 4:
            raise ValueError("Expected four layers")
        kind = "o13" if wide else "o"
        data, counts, bases, unfit = [], [], [], []
        for i, x in enumerate(sources):
            xw = x if work_device is None else x.to(work_device)
            buf, count, base = pack(xw, kind)
            if buf is None:
                unfit.append(first + i)
                continue
            if not verify(buf, xw, kind):
                raise RuntimeError(
                    f"NF12 O layer {first + i} does not decode bit-exactly"
                )
            if buf.device != x.device:
                host = buf
                buf = host.to(x.device)
                if not torch.equal(buf.cpu(), host.cpu()):
                    raise RuntimeError(f"NF12 O layer {first + i} copy failed")
            if buf.device.type != "cpu" and buf.data_ptr() % 256:
                raise RuntimeError("NF12 O payload not 256 B aligned")
            data.append(buf)
            counts.append(count)
            bases.append(base)
        if unfit:
            return None, unfit
        ids = tuple(_identity(t) for t in sources) + tuple(_identity(t) for t in data)
        return cls(
            first, tuple(sources), tuple(data), tuple(counts), tuple(bases), ids
        ), unfit

    def check(self):
        ids = tuple(_identity(t) for t in self.sources) + tuple(
            _identity(t) for t in self.data
        )
        if ids != self.identities:
            raise RuntimeError("NF12 O sources or payload changed")

    def redirect(self, rows, at):
        """Rewrite only private copies of the four scored join rows."""
        self.check()
        if len(rows) != 4:
            raise RuntimeError("NF12 O group changed")
        for i, (row, src, packed) in enumerate(zip(rows, self.sources, self.data)):
            if row[at("slot")] != self.first + i or row[at("skip_k1")] != int(i == 0):
                raise RuntimeError("NF12 O descriptor order changed")
            if row[at("w_o")] != src.data_ptr():
                raise RuntimeError("NF12 O source changed")
            row[at("w_o")] = packed.data_ptr()
