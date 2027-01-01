# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``K31_STACK_NF12=1``: lossless NF12 copies of the DSpark stack's gate/up.

The paired BF16 stack (draft/stack.py, ``build_stack(..., nf12=True)``) gives each of
the 224 worker CTAs one 16-row task of the interleaved (3584, 7168) gate/up matrix
(rows 8 t .. 8 t + 7 of gate, then of up) and walks K in 56 chunks of 128 columns,
wave w taking chunks w, w + 8, ... A fragment is the 8 BF16 values one lane feeds one
MFMA (runtime.tiled.pack order): task t, chunk c, lane l = 16 g + r, step q holds row
16 t + r, columns 128 c + 32 q + 8 g .. + 8.

Value code (as runtime/nf12moe): sign, 3-bit offset of the 7-bit high magnitude byte
(exponent >> 1) above the ROW's base, literal low byte (exponent LSB, 7 mantissa
bits). A fragment is three dwords: z (the eight 4-bit codes, values 0..3 at bits
8k + {0..2, 7}, values 4..7 rotated left by 4), lo (low bytes of values 0..3), hi (low
bytes of values 4..7). The kernel (gemv.nf12_frag) rebuilds the four dwords:

    p = (z & 0x87878787) + db,  q = (rotr(z, 4) & 0x87878787) + db
    w0 = perm(p, lo, 0x05010400)  w1 = perm(p, lo, 0x07030602)
    w2 = perm(q, hi, 0x05010400)  w3 = perm(q, hi, 0x07030602)
with db = base * 0x01010101 of the lane's row (base + 7 <= 127: no carry).

One base a row: 5-31% of the 1792 intermediate channels a rank are dead (every gate
and up value ~1e-8, high byte 47..55 against 56..62 for live rows). One base a task
(nf12moe) escapes 5-29% of the fragments; one base a row escapes ~0.1%.

Escapes: a fragment with a high byte outside [base, base + 7], or whose z would be 0,
stores z = 0, lo = escape index, hi = 0; its four original dwords are entry ``lo`` of
the task's side block.

Layout of one packed layer (int32):

    payload [task 224][chunk 56][plane z/lo/hi][lane 64][q 4] (3 KiB a chunk, one
            dwordx4 a lane and plane, as runtime.tiled)
    side    [task 224][lane 64][4]: lane e < 48 = escape entry e (4 dwords); lanes
            48..63 dword 0 = db of row lane - 48, lane 63 dword 1 = the escape count.
"""

import torch

from vllm.models.kimi_k3.amd.specialized_decode.runtime.tiled import pack

TASKS, CHUNKS = 224, 56
CAP = 48  # escape entries a task (side lanes 0..47)
SIDE = 4  # side dwords a lane (1 KiB a task)
MASK = 0x87878787
_SHIFT = (0, 8, 16, 24, 4, 12, 20, 28)


def sizes(rows=TASKS * 16, k=CHUNKS * 128):
    """(tasks, chunks, payload dwords, total bytes) of a packed (rows, k)
    matrix. The codec is shape-generic; the stack packs (3584, 7168), the
    layer-zero dense gate/up (K31_DENSE_NF12) packs (8448, 7168)."""
    if rows % 16 or k % 128:
        raise ValueError(f"expected a 16 x 128 aligned matrix: {rows} x {k}")
    tasks, chunks = rows // 16, k // 128
    payload = tasks * chunks * 768
    return tasks, chunks, payload, (payload + tasks * 64 * SIDE) * 4


def untile(t):
    """runtime.tiled.pack's inverse: (R, K) tiled BF16 -> the row-major matrix."""
    r, k = t.shape
    return t.reshape(r // 16, k // 32, 4, 16, 8).permute(0, 3, 1, 2, 4).reshape(r, k)


def fragments(x):
    """(R, K) BF16 -> int64 (tasks, chunks, 64 lanes, 4 q, 8 values), 16-bit each."""
    r, k = x.shape
    v = x.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    v = v.view(r // 16, 16, k // 128, 4, 4, 8)  # t, r, c, q, g, e
    return v.permute(0, 2, 4, 1, 3, 5).reshape(r // 16, k // 128, 64, 4, 8)


def _dwords(f):
    return f[..., 0::2] | (f[..., 1::2] << 16)


def _u32(x):
    return torch.where(x >= 2**31, x - 2**32, x).to(torch.int32)


def _best_base(hmin, hmax):
    """(groups, m) fragment high-byte min / max -> the base in 0..120 covering the
    most fragments of each group."""
    groups = hmin.shape[0]
    lo = (hmax - 7).clamp(min=0)
    ok = (lo <= hmin).to(torch.int32)
    cover = torch.zeros(groups, 130, dtype=torch.int32, device=hmin.device)
    cover.scatter_add_(1, lo, ok)
    cover.scatter_add_(1, (hmin + 1).clamp(max=129), -ok)
    return cover.cumsum(1)[:, :121].argmax(1)


def _row_lanes(x, tasks):
    """(tasks, 16) per-row values -> (tasks, 64) per lane (l = 16 g + r)."""
    return x.view(tasks, 1, 16).expand(tasks, 4, 16).reshape(tasks, 64)


def _by_row(x, tasks, n):
    """(tasks, n, 64, 4) per fragment -> (tasks * 16, -1): every fragment of a row."""
    return x.view(tasks, n, 4, 16, 4).permute(0, 3, 1, 2, 4).reshape(tasks * 16, -1)


def pack_gu(tiled, shape=(3584, 7168)):
    """Tiled ``shape`` BF16 gate/up -> (uint8 NF12 buffer, escape counts, row
    bases), or (None, counts, bases) when a task needs more than CAP escapes."""
    if not (tiled.dtype == torch.bfloat16 and tuple(tiled.shape) == tuple(shape)):
        raise ValueError(f"expected the tiled {shape} BF16 gate/up: {tiled.shape}")
    total = sizes(*shape)[3]
    dev = tiled.device
    f = fragments(untile(tiled))  # t c l q e
    tasks, n = f.shape[:2]
    h = (f >> 8) & 127
    # One base a (task, row) over the row's fragments (lanes r, 16 + r, 32 + r, 48 + r).
    base = _best_base(_by_row(h.amin(-1), tasks, n), _by_row(h.amax(-1), tasks, n))
    base = base.view(tasks, 16)
    off = h - _row_lanes(base, tasks).view(tasks, 1, 64, 1, 1)
    inside = ((off >= 0) & (off <= 7)).all(-1)
    code = off.clamp(0, 7) | ((f >> 8) & 128)
    sh = torch.tensor(_SHIFT, dtype=torch.int64, device=dev)
    z = (((code << sh) | (code >> (32 - sh))) & 0xFFFFFFFF).sum(-1)  # disjoint bits
    lob = f & 255
    lo = (lob[..., :4] << sh[:4]).sum(-1)
    hi = (lob[..., 4:] << sh[:4]).sum(-1)
    esc = ~inside | (z == 0)
    flat = esc.reshape(tasks, -1)
    count = flat.sum(1)
    if int(count.max()) > CAP:
        return None, count, base
    idx = (flat.to(torch.int64).cumsum(1) - 1).view_as(z)
    z = torch.where(esc, torch.zeros_like(z), z)
    lo = torch.where(esc, idx, lo)
    hi = torch.where(esc, torch.zeros_like(hi), hi)
    payload = _u32(torch.stack([z, lo, hi], 2))  # t c plane l q
    side = torch.zeros(tasks, 64, SIDE, dtype=torch.int64, device=dev)
    dw = _dwords(f).reshape(tasks, -1, 4)
    t_idx, rest = flat.nonzero(as_tuple=True)
    side[t_idx, idx.reshape(tasks, -1)[t_idx, rest]] = dw[t_idx, rest]
    side[:, 48:, 0] = base * 0x01010101
    side[:, 63, 1] = count
    buf = torch.cat([payload.reshape(-1), _u32(side).reshape(-1)])
    assert buf.numel() * 4 == total
    return buf.view(torch.uint8), count, base


def decode_gu(buf, shape=(3584, 7168)):
    """The kernel's decode on the host: NF12 buffer -> tiled ``shape`` BF16."""
    tasks, chunks, payload_dwords, total = sizes(*shape)
    if buf.dtype != torch.uint8 or buf.numel() != total:
        raise ValueError("NF12 gate/up buffer size")
    w = buf.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    pay = w[:payload_dwords].view(tasks, chunks, 3, 64, 4)
    side = w[payload_dwords:].view(tasks, 64, SIDE)
    z, lo, hi = pay[:, :, 0], pay[:, :, 1], pay[:, :, 2]
    db = _row_lanes(side[:, 48:, 0], tasks).view(tasks, 1, 64, 1)
    p = ((z & MASK) + db) & 0xFFFFFFFF
    rz = ((z >> 4) | (z << 28)) & 0xFFFFFFFF
    q = ((rz & MASK) + db) & 0xFFFFFFFF

    def pair(low, high, i):
        """BF16 values 2 i, 2 i + 1 of a dword: low bytes from ``low``, high from
        ``high`` (byte i, i + 1 of each)."""
        b = 2 * (i % 2)
        return (
            ((low >> (8 * b)) & 255)
            | (((high >> (8 * b)) & 255) << 8)
            | (((low >> (8 * b + 8)) & 255) << 16)
            | (((high >> (8 * b + 8)) & 255) << 24)
        )

    dw = torch.stack(
        [pair(lo, p, 0), pair(lo, p, 1), pair(hi, q, 0), pair(hi, q, 1)], -1
    )
    at = (lo & 63).reshape(tasks, -1, 1).expand(-1, -1, SIDE)
    e = side.gather(1, at).view(tasks, chunks, 64, 4, 4)
    dw = torch.where((z == 0).unsqueeze(-1), e, dw)  # t c l q 4
    vals = torch.stack([dw & 0xFFFF, dw >> 16], -1)
    vals = vals.reshape(tasks, chunks, 4, 16, 4, 8)  # t c g r q e
    x = vals.permute(0, 3, 1, 4, 2, 5).reshape(tasks * 16, chunks * 128)
    x = torch.where(x >= 2**15, x - 2**16, x).to(torch.int16).view(torch.bfloat16)
    return pack(x)


def pack_layers(weights, device):
    """Every layer's tiled gate/up -> NF12 device buffers. Each rank packs its own
    shards on the CPU and checks that the kernel's decode (``decode_gu``) rebuilds
    every value bit-exactly. Raises ValueError when a task needs more than CAP
    escapes (the caller keeps the BF16 gate/up)."""
    bufs = []
    for i, w in enumerate(weights):
        src = w["w_gu"].detach().cpu()
        buf, count, _ = pack_gu(src)
        if buf is None:
            raise ValueError(
                f"layer {i}: a gate/up task has {int(count.max())} escapes"
            )
        if not torch.equal(decode_gu(buf).view(torch.int16), src.view(torch.int16)):
            raise AssertionError(f"layer {i}: NF12 gate/up decode differs from BF16")
        bufs.append(buf.to(device))
    return bufs
