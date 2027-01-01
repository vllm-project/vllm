# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode relabel equivalence including the unsealed 4-token block."""

import pytest
import torch

from vllm.models.qwen4_exp.nvidia.qsa_hisparse import (
    QSADecodeRows,
    relabel_qsa_decode_rows,
)


@pytest.mark.parametrize("page", [64, 272])
@pytest.mark.parametrize("placement", ["gpu", "cpu", "mixed"])
@pytest.mark.parametrize("start", [1, 2047, 2048, 2049, 2052, 8191, 32761])
@pytest.mark.parametrize("shuffled", [True, False])
def test_qsa_residency(page: int, placement: str, start: int, shuffled: bool):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA required")
    n = 4
    device = torch.device("cuda")
    spec = dict(device=device, dtype=torch.int32)
    op = torch.ops._C_cache_ops.hisparse_resolve_residency
    rows = (32768 // 4 + page - 1) // page
    size = ((513 + page - 1) // page) * page
    width = 16
    host = torch.arange((1 + n * rows) * page * width, dtype=torch.float32)
    host = host.reshape(-1, width).pin_memory()
    host_bt = torch.arange(1, n * rows + 1, **spec).view(n, rows)
    dev_bt = host_bt.clone()
    if placement == "cpu":
        dev_bt.zero_()
    elif placement == "mixed":
        dev_bt[:, ::2] = 0
    reserved = n * rows + 1
    hot_bt = torch.arange(reserved, reserved + n * (size // page), **spec)
    hot_bt = hot_bt.reshape(n, -1)
    req = torch.arange(n, **spec)
    valid = torch.tensor([n], **spec)
    g = torch.Generator().manual_seed(17)
    reference = trial = None
    for step in range(3):
        lens = (torch.arange(start, start + n, **spec) + step).clamp(max=32768)
        # Token-to-request and request-to-slot maps are independent. Rotate
        # tokens between steps, keeping slots stable across the LRU updates.
        slot_map = req.roll(2) if shuffled else req
        order = req.roll(1 + step) if shuffled else req
        pos = lens[order.long()].long() - 1
        top = torch.full((n, 516), -1, **spec)[:, :512]
        for i, length in enumerate((pos + 1).tolist()):
            selection = torch.randperm(length // 4, generator=g)[:512]
            top[i, : len(selection)] = selection.to(device)
        # Contaminate masked columns for short prompts.
        top.masked_fill_(top < 0, 17)

        def resolve(
            fused,
            state,
            top=top,
            pos=pos,
            lens=lens,
            order=order,
            slot_map=slot_map,
            step=step,
        ):
            virtual = QSADecodeRows.empty(n, 512, device)
            hot = torch.full((n, 513), -1, **spec)
            attention = hot.clone()
            if state is None:
                dgi = torch.full((n, size), -1, **spec)
                lru = torch.arange(size, device=device, dtype=torch.int16)
                lru = lru.repeat(n, 1)
                cache = torch.zeros(
                    (reserved + n * (size // page), page, width),
                    device=device,
                    dtype=torch.float32,
                )
            else:
                dgi, lru, cache = state[:3]
            swaps = hot.clone(), hot.clone(), torch.zeros(n, **spec)
            stats = torch.zeros(2, device=device, dtype=torch.uint64)
            if fused:
                logical = top
                extra = (
                    pos,
                    lens,
                    virtual.block_indices,
                    virtual.positions,
                    virtual.seq_lens,
                )
            else:
                logical = torch.empty_like(hot)
                relabel_qsa_decode_rows(top, pos, order, lens, 4, logical, virtual)
                extra = ()
            args = (
                host,
                cache,
                hot_bt,
                logical,
                hot,
                dgi,
                lru,
                slot_map,
                size,
                513,
                stats,
                attention,
                page,
                order,
                host_bt,
                page,
                None,
                *swaps,
                dev_bt,
                page,
                valid,
            )
            if fused and step == 0 and start == 1:
                with pytest.raises(RuntimeError, match="all relabel tensors"):
                    op(*args, pos)
                with pytest.raises(RuntimeError, match="invalid QSA relabel buffer"):
                    op(*args, pos.int(), *extra[1:])
                with pytest.raises(RuntimeError, match="invalid QSA relabel shapes"):
                    op(*args, pos, lens, virtual.block_indices[:, 1:], *extra[3:])
            op(*args, *extra)
            torch.ops._C_cache_ops.hisparse_gather_compact(host, cache, *swaps)
            return (
                dgi,
                lru,
                cache,
                attention,
                hot,
                virtual.block_indices,
                virtual.positions,
                virtual.seq_lens,
                stats,
                swaps[-1],
                *swaps[:2],
            )

        reference = resolve(False, reference)
        trial = resolve(True, trial)
        for i, (a, b) in enumerate(zip(reference, trial)):
            if i >= 10:
                # Only the compact prefix of each swap list is initialized.
                mask = torch.arange(513, device=device) < reference[9][:, None]
                a, b = a[mask], b[mask]
            assert torch.equal(a, b), (step, i)
