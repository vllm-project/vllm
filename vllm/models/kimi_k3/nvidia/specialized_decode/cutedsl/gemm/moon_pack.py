# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact 13-bit BF16 field codec for 393 groups of 16 rows. CPU codec."""

import numpy as np
import torch

N, K, RAW, PACKED = 6288, 7168, 4096, 3328
U = np.uint32


def _map():
    w, lane, p, q, h = np.indices((4, 32, 4, 4, 2))
    row = lane // 4 + 8 * (q % 2)
    col = 64 * w + 16 * p + 8 * (q // 2) + 2 * (lane % 4) + h
    a = (row * 256 + col).reshape(4, 32, 32)
    assert np.array_equal(np.sort(a.ravel()), np.arange(RAW))
    return a


INDEX = _map()


def _layout(w, kind, num_tiles):
    if not (
        w.device.type == "cpu"
        and w.dtype == torch.bfloat16
        and w.shape == (N, K)
        and w.is_contiguous()
        and kind == "packed"
        and type(num_tiles) is int
        and 1 <= num_tiles <= 392
    ):
        raise ValueError("Expected CPU BF16 [6288,7168] with a packed prefix")
    return w.detach().view(torch.int16).numpy().view("<u2").reshape(393, 16, 28, 256)


def _payload_words(kind, num_tiles):
    return 28 * (393 * RAW - (num_tiles * (RAW - PACKED) if kind == "packed" else 0))


def _groups(num_tiles, kind):
    for i in range(393):
        compressed = kind == "packed" and i < num_tiles
        size = PACKED if compressed else RAW
        start = 28 * (
            i * RAW - min(i, num_tiles) * (RAW - PACKED)
            if kind == "packed"
            else i * RAW
        )
        yield i, compressed, slice(start, start + 28 * size)


def _bytes(z):
    return sum(z[..., k].astype(U) << (k * 8) for k in range(4))


def _pack_groups(w_cpu, kind, num_tiles):
    """Return full-size storage with packed suffix poison. Preserve tile order."""
    groups = _layout(w_cpu, kind, num_tiles)
    elig = ((groups & 0x7000) == 0x3000).all(axis=(1, 2, 3))
    if not np.array_equal(elig, np.arange(393) < num_tiles):
        raise ValueError("Every leading group and no other group must qualify")
    out = np.full(N * K, 0x7FC0, "<u2")
    for i, packed, dst in _groups(num_tiles, kind):
        if not packed:
            out[dst] = groups[i].reshape(-1)
            continue
        fr = groups[i].transpose(1, 0, 2).reshape(28, RAW)[:, INDEX]
        if packed:
            z = fr.reshape(28, 4, 32, 8, 4)
            low = _bytes(z & 255)
            high = _bytes(z >> 8)
            donors = (high[..., :4] & 0x8F8F8F8F) | ((high[..., 4:] & 0x07070707) << 4)
            aux = sum((high[..., 4 + j] & 0x88888888) >> j for j in range(4))
            bank = np.concatenate((low, donors), axis=-1)
        else:
            bank = fr[..., ::2].astype(U) | (fr[..., 1::2].astype(U) << 16)
        # Stripes 0..11 contain 3 vectors per lane (4 warps each).
        # Packed stripe 12 has 4x32 scalar auxiliaries. Raw adds 4 vector stripes.
        v = bank.reshape(28, 4, 32, -1, 4).transpose(0, 3, 1, 2, 4).reshape(28, -1)
        if packed:
            v = np.concatenate((v, aux.reshape(28, 128)), axis=1)
        out[dst] = v.astype("<u4", copy=False).reshape(-1).view("<u2")
    return torch.from_numpy(out.view("<i2")).view(torch.bfloat16).reshape(N, K)


def _unpack_groups(w_cpu, kind, num_tiles):
    z = _layout(w_cpu, kind, num_tiles).reshape(-1)
    if not np.all(z[_payload_words(kind, num_tiles) :] == 0x7FC0):
        raise ValueError("Unused bytes changed")
    out = np.empty((393, 16, 28, 256), dtype="<u2")
    for i, packed, dst in _groups(num_tiles, kind):
        if not packed:
            out[i] = z[dst].reshape(16, 28, 256)
            continue
        wire = z[dst].view("<u4").reshape(28, -1)
        vectors = 3 if packed else 4
        bank = (
            wire[:, : 512 * vectors]
            .reshape(28, vectors, 4, 32, 4)
            .transpose(0, 2, 3, 1, 4)
            .reshape(28, 4, 32, -1)
        )
        if packed:
            donors = bank[..., 8:12]
            aux = wire[:, 1536:].reshape(28, 4, 32, 1)
            other = ((donors >> 4) & 0x07070707) | (
                (aux << np.arange(4, dtype="u4")) & 0x88888888
            )
            high = np.concatenate((donors & 0x8F8F8F8F, other), axis=-1) | 0x30303030
            vals = bank[..., :8].copy().view("<u1").astype("<u2") | (
                high.view("<u1").astype("<u2") << 8
            )
        else:
            vals = bank.copy().view("<u2")
        m = np.empty((28, RAW), dtype="<u2")
        m[:, INDEX] = vals
        out[i] = m.reshape(28, 16, 256).transpose(1, 0, 2)
    return torch.from_numpy(out.view("<i2")).view(torch.bfloat16).reshape(N, K)


def eligible(w):
    u = w.view(torch.int16).numpy().view("u2").reshape(393, -1)
    return ((u & 0x7000) == 0x3000).all(1)


def carrier(w):
    mask = eligible(w)
    count = int(mask.sum())
    if not (1 <= count <= 392 and not mask[-1]):
        raise ValueError("ineligible")
    order = np.argsort(~mask, kind="stable")
    blocks = w.reshape(393, 16, 7168)
    z = blocks[torch.from_numpy(order)].reshape(6288, 7168)
    wire = _pack_groups(z, "packed", count)
    active = _payload_words("packed", count)
    if not (active == (6288 - 3 * count) * 7168):
        raise ValueError("packed inverse")
    wire.flatten()[active : active + 393] = torch.from_numpy(order - 196).bfloat16()
    return wire, count


def restore(wire, count):
    active = _payload_words("packed", count)
    if not (1 <= count <= 392 and wire.shape == (6288, 7168)):
        raise ValueError("invalid carrier")
    index = wire.flatten()[active : active + 393].float() + 196.0
    if not torch.equal(index.sort().values, torch.arange(393).float()):
        raise ValueError("bad index")
    tmp = wire.clone()
    tmp.view(torch.int16).view(-1)[active : active + 393] = 0x7FC0
    z = _unpack_groups(tmp, "packed", count).reshape(393, 16, 7168)
    w = z[torch.argsort(index)].reshape(6288, 7168)
    if not np.array_equal(index.numpy(), np.argsort(~eligible(w), kind="stable")):
        raise ValueError("unstable index")
    return w


def _pack(w, hashes):
    data = w.detach().cpu()
    if not torch.isfinite(data).all() or data[-4:].view(torch.int16).any():
        raise ValueError("Nonfinite source or unexpected padding")
    wire, n = carrier(data)
    if n < 331 or not torch.equal(
        data.view(torch.int16), restore(wire, n).view(torch.int16)
    ):
        raise ValueError("Insufficient density or invalid round trip")
    result = wire.to(w.device)
    if not torch.equal(result.cpu().view(torch.int16), wire.view(torch.int16)):
        raise ValueError("Carrier upload")
    if hashes is not None:
        import hashlib

        hashes.append(
            [
                hashlib.sha256(x.view(torch.int16).numpy()).hexdigest()
                for x in (data, wire)
            ]
        )
    return result, n


def pack(w, hashes=None):
    with torch.device("cpu"):
        return _pack(w, hashes)
