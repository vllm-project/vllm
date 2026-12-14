# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Independent BF16 visual computation for the FSDP and TP4 W0 diagnostics."""

import torch, torch.nn.functional as F


def layout(grid, dev):
    grids = grid.tolist() if torch.is_tensor(grid) else grid
    side = 48
    coords = []
    inds = []
    weights = []
    sizes = []
    for t, h, w in grids:
        assert h % 2 == 0 and w % 2 == 0 and t >= 1

        def merge(v):
            return (
                v.reshape(h // 2, 2, w // 2, 2, -1)
                .permute(0, 2, 1, 3, 4)
                .reshape(h * w, -1)
                .repeat(t, 1)
            )

        iy, ix = torch.meshgrid(
            torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij"
        )
        coords.append(merge(torch.stack([iy, ix], -1)))
        sizes.extend([h * w] * t)
        yy, xx = torch.meshgrid(
            torch.linspace(0, side - 1, h, device=dev, dtype=torch.float32),
            torch.linspace(0, side - 1, w, device=dev, dtype=torch.float32),
            indexing="ij",
        )
        l, r = yy.long(), xx.long()
        u, v = (l + 1).clamp_max(side - 1), (r + 1).clamp_max(side - 1)
        dh, dw = yy - l, xx - r
        z = dh * dw
        inds.append(
            merge(torch.stack([l * side + r, l * side + v, u * side + r, u * side + v], -1))
        )
        weights.append(merge(torch.stack([1 - dh - (dw - z), dw - z, dh - z, z], -1)))
    ids = torch.cat(coords)
    freq = 1 / (10000.0 ** (torch.arange(0, 36, 2, dtype=torch.float32, device=dev) / 36))
    rot = (ids.float().unsqueeze(-1) * freq).flatten(1).repeat(1, 2).unsqueeze(1)
    return (
        torch.cat(inds),
        torch.cat(weights).bfloat16(),
        rot.cos().bfloat16(),
        rot.sin().bfloat16(),
        sizes,
    )


def interp(module, meta):
    idx, w, *_ = meta
    return (module(idx).bfloat16() * w.unsqueeze(-1)).sum(1)


def norm(m, x):
    return F.layer_norm(
        x.float(), (x.shape[-1],), m.weight.float(), m.bias.float(), m.eps
    ).bfloat16()


def column(m, x):
    return F.linear(x.bfloat16(), m.weight.bfloat16(), m.bias.bfloat16())


def row(m, x, tp):
    w = m.weight.bfloat16()
    b = m.bias.bfloat16()
    if tp:
        from vllm.distributed import tensor_model_parallel_all_gather

        p = F.linear(x.contiguous(), w)
        parts = tensor_model_parallel_all_gather(p, dim=-1).chunk(4, -1)
    else:
        parts = [
            F.linear(a.contiguous(), b1.contiguous())
            for a, b1 in zip(x.chunk(4, -1), w.chunk(4, 1))
        ]
    return ((parts[0] + parts[2]) + (parts[1] + parts[3])) + b


def block(m, x, meta, tp):
    orig = x.shape
    x = x.reshape(-1, 1152).bfloat16()
    _, _, cs, sn, sizes = meta
    q, k, v = column(m.attn.qkv, norm(m.norm1, x)).view(len(x), 3, -1, 72).unbind(1)

    def rot(a):
        a = a.float()
        left, right = a.chunk(2, -1)
        return (a * cs + torch.cat([-right, left], -1) * sn).bfloat16()

    q, k = rot(q), rot(k)
    outs = []
    for qs, ks, vs in zip(q.split(sizes), k.split(sizes), v.split(sizes)):
        qh, kh, vh = [u.transpose(0, 1).contiguous() for u in (qs, ks, vs)]

        def query_block(q_rows, keys, values):
            # Split only query rows. Every softmax covers the complete frame.
            dots = torch.bmm(q_rows, keys.transpose(1, 2)).float() * (72**-0.5)
            return torch.bmm(torch.softmax(dots, -1).bfloat16(), values)

        chunks = []
        for rows in qh.split(1024, dim=1):
            if torch.is_grad_enabled() and len(qs) > 1024:
                from torch.utils.checkpoint import checkpoint

                chunks.append(
                    checkpoint(query_block, rows.contiguous(), kh, vh, use_reentrant=False)
                )
            else:
                chunks.append(query_block(rows.contiguous(), kh, vh))
        att = torch.cat(chunks, dim=1) if len(chunks) > 1 else chunks[0]
        outs.append(att.transpose(0, 1).reshape(len(qs), -1))
    x = x + row(m.attn.proj, torch.cat(outs), tp)
    x = x + row(
        m.mlp.linear_fc2, F.gelu(column(m.mlp.linear_fc1, norm(m.norm2, x)), approximate="tanh"), tp
    )
    return x.view(orig)


def merge(m, x, tp):
    assert not m.use_postshuffle_norm
    y = norm(m.norm, x.reshape(-1, 1152)).reshape(-1, 4608)
    return row(m.linear_fc2, F.gelu(column(m.linear_fc1, y)), tp)
