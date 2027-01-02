# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The index query a gfx942 launch writes against vLLM's quantizer, byte for byte.

On ROCm vLLM quantizes the indexer's query in the platform's FP8
(`amd.ops.kpool_compress.fwht128_quant_fp8`): on gfx942 E4M3FNUZ against 224,
where a component that rounds to zero is +0 whatever its sign (the byte 0x80 is
NaN there). The launch scores with those bytes: it must write the same ones, at
the same scale.

The comparison is exact because the launch runs on an index-query weight whose
rows hold at most one entry, a power of two. The query before the rotation is
then a signed selection of the launch's own normalized q_a (its `q_an`
mailbox), the same bf16 values whatever order a GEMM adds in, and vLLM's
quantizer is given that vector. The heads: 16 of 128 components of q_a with
random signs; 12 of the form [a, -a, d * 2^-e, 0 ..], whose rotation holds 32
components of -d' (e takes them from several FP8 steps down to zero, through
the smallest step and the components that round to -0); two of one entry (every
rotated component of one magnitude below 1e-4, the floor of the scale, half of
them negative); an empty head; a head of 128 small components (the floor
again).

The OCP quantizer of the NVIDIA directory is here only to find the components
that round to -0 (it writes the byte 0x80 for them); at those vLLM's quantizer
writes +0."""

import torch

from . import _dsa
from ._ffn import POLL_TIMEOUT_US, _Layer

DENSE = 16
EXPONENTS = tuple(range(14, 26))


def _selection(device) -> tuple[torch.Tensor, torch.Tensor]:
    """Per (head, dim) of the index query: the component of q_a it takes and the
    power of two it is scaled by (0: none)."""
    from vllm.models.glm5next.amd.specialized_decode.mono.config import (
        INDEX_DIM,
        INDEX_HEADS,
        Q_LORA,
    )

    g = torch.Generator().manual_seed(7)
    col = torch.zeros(INDEX_HEADS, INDEX_DIM, dtype=torch.long)
    val = torch.zeros(INDEX_HEADS, INDEX_DIM)

    def dense(h: int, scale: float) -> None:
        col[h] = torch.randperm(Q_LORA, generator=g)[:INDEX_DIM]
        val[h] = (torch.randint(0, 2, (INDEX_DIM,), generator=g) * 2 - 1) * scale

    for h in range(DENSE):
        dense(h, 1.0)
    for h, e in enumerate(EXPONENTS, DENSE):
        a, d = torch.randperm(Q_LORA, generator=g)[:2].tolist()
        col[h, :3] = torch.tensor([a, a, d])
        val[h, :3] = torch.tensor([1.0, -1.0, 2.0**-e])
    h = DENSE + len(EXPONENTS)
    for k, e in enumerate((30, 27)):
        col[h + k, 1] = int(torch.randint(Q_LORA, (1,), generator=g))
        val[h + k, 1] = 2.0**-e
    dense(INDEX_HEADS - 1, 2.0**-24)
    return col.to(device), val.to(device)


def _check(
    rank: int,
    tp: int,
    device,
    width: int,
    tpr: int,
    served: tuple[int, int] | None = None,
) -> None:
    """One sparse-attention step of `width` rows, `tpr` a request (1: plain
    decode, its last request pads; a verify step's requests are all real): the
    launch's index query and head weights against vLLM's quantizer on the
    launch's own q_a. `served` (launches a step, pool limit): the launch is
    built as the service builds it and issued that many times."""
    import torch.distributed as dist

    from vllm.distributed import get_tp_group
    from vllm.models.glm5next.amd.ops.kpool_compress import fwht128_quant_fp8
    from vllm.models.glm5next.amd.specialized_decode.mono.config import (
        HC_MULT,
        HIDDEN,
        INDEX_DIM,
        INDEX_HEADS,
        Q_LORA,
    )
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import (
        FlashFfnOp,
        FlashFfnRuntime,
    )
    from vllm.models.glm5next.nvidia.ops.kpool_compress import (
        fwht128_quant_fp8 as ocp_quant,
    )

    assert tpr in (1, 6), tpr
    fp8 = _dsa.FORMATS["bf16"]
    lay, dsa = _Layer(rank, tp, device), _dsa._Dsa(rank, tp, device, fp8)
    col, val = _selection(device)
    w_iq = torch.zeros(INDEX_HEADS, INDEX_DIM, Q_LORA, device=device)
    w_iq.scatter_(2, col[..., None], val[..., None])
    dsa.w_iq = w_iq.view(-1, Q_LORA).bfloat16()
    group = get_tp_group().cpu_group
    launches, max_pools = served or (1, _dsa.MAX_LEN // 4)
    rt = FlashFfnRuntime(
        width,
        rank,
        tp,
        group,
        2048 // tp,
        launches,
        POLL_TIMEOUT_US,
        served is not None,
        dsa=True,
        max_pools=max_pools,
        dsa_fp8=fp8,
        tpr=tpr,
    )
    w, dw = lay.weights(), dsa.weights()
    ops = [FlashFfnOp(rt, w, i, dsa=dw) for i in range(launches)]
    g = lay.g
    x = torch.randn(width, HIDDEN, generator=g, device=device).bfloat16()
    res = torch.randn(width, HC_MULT, HIDDEN, generator=g, device=device).bfloat16()
    post = torch.rand(width, HC_MULT, 1, generator=g, device=device) * 2
    comb = torch.softmax(
        torch.randn(width, HC_MULT, HC_MULT, generator=g, device=device), -1
    )
    cache = _dsa._Caches(width, device, seed=10 + width, tpr=tpr, pad=tpr == 1)
    rows = cache.rows
    dist.barrier(group)
    for op in ops:
        op.launch(
            x,
            res,
            post,
            comb,
            caches=cache.caches(),
            rows=rows,
            block_table=cache.bt,
            idx_block_table=cache.ibt,
        )
    torch.accelerator.synchronize()
    assert not rt.words.any(), f"expired waits {rt.words.tolist()}"
    live = rows[:, 0] >= 0
    q_an = _dsa._box(rt, "q_an", width * Q_LORA, packed=True).view(width, Q_LORA)
    pre = torch.where(val != 0, q_an.float()[:, col] * val, 0.0).bfloat16()
    pre = pre.view(-1, INDEX_DIM).contiguous()
    ref, ref_scale = fwht128_quant_fp8(pre)
    ref = ref.view(torch.uint8).view(width, INDEX_HEADS, INDEX_DIM)[live]
    ref_scale = ref_scale.view(width, INDEX_HEADS)[live]
    ocp = ocp_quant(pre)[0].view(torch.uint8).view(width, INDEX_HEADS, INDEX_DIM)[live]
    words = rt.scratch[rt.sc["iq8"] :].view(torch.int32)
    got = words[: width * INDEX_HEADS * INDEX_DIM // 2 : 2].contiguous()
    got = got.view(torch.uint8).view(width, INDEX_HEADS, INDEX_DIM)[live]
    iw = _dsa._box(rt, "iw", width * INDEX_HEADS).view(width, INDEX_HEADS)[live]
    iqw = _dsa._box(rt, "iqw", width * INDEX_HEADS).view(width, INDEX_HEADS)[live]

    diff = got != ref
    off = iqw != iw * ref_scale * (INDEX_DIM**-0.5 * INDEX_HEADS**-0.5)
    counts = dict(
        zeros=int((ocp == 0x80).sum()),
        small=int(((ref == 0x01) | (ref == 0x81)).sum()),
        kept=int((ref[ocp == 0x80] != 0).sum()),
        ocp=int((ref != ocp.masked_fill(ocp == 0x80, 0)).sum()),
        nan=int((ref == 0x80).sum()) + int((got == 0x80).sum()),
        diff=int(diff.sum()),
        off=int(off.sum()),
    )
    ranks = [None] * tp
    dist.barrier(group)
    dist.all_gather_object(ranks, counts, group=group)
    rt.close()

    if rank == 0:
        print(
            f"index query, {width} rows ({tpr} a request, {int(live.sum())} real): "
            f"{counts['zeros']} components round to -0 and {counts['small']} bytes "
            f"are of the smallest step among {ref.numel()}; vLLM's byte is not "
            f"0x00 at {counts['kept']} of those components; vLLM's bytes differ "
            f"from the OCP quantizer's past them in {counts['ocp']}; bytes 0x80: "
            f"{counts['nan']}; the launch's bytes differ from vLLM's in "
            f"{counts['diff']}; {counts['off']} of {off.numel()} head weights are "
            "not at vLLM's scale"
        )
    bad = []
    if any(c != counts for c in ranks):
        bad.append(f"the ranks count differently: {ranks}")
    if not counts["zeros"] or not counts["small"]:
        bad.append("the step holds no component that rounds to -0, or no smallest step")
    if counts["kept"]:
        bad.append(
            f"vLLM writes {counts['kept']} components that round to -0 not as +0"
        )
    if counts["nan"]:
        bad.append(f"{counts['nan']} bytes 0x80 in vLLM's query or the launch's")
    if diff.any():
        r, h, d = diff.nonzero()[0].tolist()
        heads = sorted(set(diff.nonzero()[:, 1].tolist()))
        first = f"row {r} head {h} dim {d}: {int(got[r, h, d]):#04x}"
        first += f" for {int(ref[r, h, d]):#04x}"
        bad.append(f"{counts['diff']} bytes differ, heads {heads}; first {first}")
    if off.any():
        r, h = off.nonzero()[0].tolist()
        bad.append(f"{counts['off']} head weights not at vLLM's scale; first {r}, {h}")
    assert not bad, f"index query of {width} rows ({tpr} a request) and vLLM's: {bad}"
