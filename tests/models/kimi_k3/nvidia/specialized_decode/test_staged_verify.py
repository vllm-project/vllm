# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Indexed wide KDA verification. Include the unreachable scratch row in comparisons."""

from unittest.mock import patch

import pytest
import torch

from vllm.models.kimi_k3.nvidia.specialized_decode.recoverssm import (
    kernels,
    staged_verify,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.recoverssm.context import (
    allocate_records,
)


def _inputs(batch, device, *, stride=1, padding=0, window=6):
    t = batch * window
    bf16 = torch.bfloat16
    i32 = torch.int32
    mix = torch.empty(t, 4608, dtype=bf16, device=device)
    q, k, v = (x.view(1, t, 12, 128) for x in mix.split(1536, dim=-1))
    projection = torch.empty(t, 6288, dtype=bf16, device=device)
    return dict(
        q=q,
        k=k,
        v=v,
        raw_g=torch.empty_like(q, memory_format=torch.contiguous_format),
        raw_beta=projection[:, 6272:6284].unsqueeze(0),
        A_log=torch.empty(12, device=device, dtype=torch.float32),
        dt_bias=torch.empty(1536, device=device, dtype=torch.float32),
        lower_bound=-5.0,
        checkpoint_state=torch.empty_strided(
            (batch + 1, 12, 128, 128),
            (196608 + padding, 16384, 128, 1),
            device=device,
            dtype=torch.float32,
        ),
        records=allocate_records(batch + 3, 12, window, 128, bf16, device),
        query_start_loc=torch.empty(batch + 1, dtype=i32, device=device),
        state_indices=torch.empty(batch, stride, dtype=i32, device=device)[:, 0],
        record_indices=torch.empty(batch, dtype=i32, device=device),
        spec_query_len=window,
        out=torch.empty_like(q, memory_format=torch.contiguous_format),
    )


def test_staged_dispatch(monkeypatch):
    """Run the actual wrapper on metadata tensors, replacing only the GPU launchers."""
    calls = []

    class Kernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def launch(*args, **opts):
                calls.append((self.name, grid, args, opts))

            return launch

    monkeypatch.setattr(kernels, "_kda_recoverssm_verify_kernel", Kernel("stock"))
    monkeypatch.setattr(staged_verify, "_prepare_kernel", Kernel("prepare"))
    monkeypatch.setattr(staged_verify, "verify_kernel", Kernel("verify"))

    def check(data, *, staged=False):
        calls.clear()
        b = len(data["state_indices"])
        assert kernels.kda_recoverssm_verify(**data) is data["out"]
        if not staged:
            assert [(n, g) for n, g, *_ in calls] == [("stock", (4, b, 12))]
            assert "enable_fp_fusion" not in calls[0][3]
            return
        assert [(n, g) for n, g, *_ in calls] == [
            ("prepare", (6, 12, b)),
            ("verify", (4, 12, b)),
        ]
        scratch = calls[0][2][10]
        assert scratch.shape == (b * 6, 12, 388) and scratch.dtype == torch.float32
        assert "enable_fp_fusion" not in calls[0][3]
        args, opts = calls[1][2:]
        state, slots = data["checkpoint_state"], data["state_indices"]
        assert len(args) == 12
        for got, want in zip(
            args[:8],
            (
                data["v"],
                state,
                data["records"].correction,
                data["out"],
                data["query_start_loc"],
                slots,
                data["record_indices"],
                scratch,
            ),
        ):
            assert got is want
        assert args[8:] == (state.stride(0), slots.stride(0), 4608, 1536)
        assert opts == dict(num_warps=4, num_stages=2, enable_fp_fusion=False)

    base = _inputs(148, "meta")
    check(base)
    monkeypatch.setattr(staged_verify, "_supported_device", lambda _: True)
    for b in (100, 112, 128, 148, 210, 228):
        for stride in (1, 3):
            check(_inputs(b, "meta", stride=stride, padding=4096), staged=True)
    for b in (1, 80, 88, 96, 104, 120, 127, 129, 147, 149, 209, 211, 227, 229):
        check(_inputs(b, "meta"))
    check(_inputs(148, "meta", stride=2))
    check(_inputs(148, "meta", window=5))
    check(_inputs(148, "meta", padding=1))
    # Even at offset zero, an externally supplied base can be misaligned.
    with patch.object(torch.Tensor, "data_ptr", return_value=4):
        check(base)
    check(dict(base, record_indices=None))
    check(dict(base, lower_bound=None))
    check(dict(base, lower_bound=-4.0))
    check(dict(base, raw_beta=base["raw_beta"].contiguous()))
    check(dict(base, checkpoint_state=base["checkpoint_state"].bfloat16()))
    check(dict(base, raw_g=base["raw_g"].float()))
    check(
        dict(
            base, record_indices=torch.empty(149, device="meta", dtype=torch.int32)[1:]
        )
    )
    check(dict(base, records=allocate_records(147, 12, 6, 128, torch.bfloat16, "meta")))
    check(dict(base, state_indices=base["state_indices"].long()))


def _all_pages(x):
    return x.as_strided((len(x) + 1, *x.shape[1:]), x.stride(), storage_offset=0)


@pytest.mark.parametrize("batch", [100, 112, 128, 148, 210, 228])
@pytest.mark.parametrize(("stride", "padding"), [(1, 0), (3, 4096)])
@torch.inference_mode()
def test_staged_cuda_graph(batch, stride, padding):
    if not torch.cuda.is_available() or not staged_verify._supported_device(
        torch.empty(0, device="cuda")
    ):
        pytest.skip("requires GB300 with the qualified Triton code generator")

    torch.manual_seed(479 + batch)
    d = _inputs(batch, "cuda", stride=stride, padding=padding)
    for name in (
        "q",
        "k",
        "v",
        "raw_g",
        "raw_beta",
        "A_log",
        "dt_bias",
        "checkpoint_state",
    ):
        d[name].normal_(std=0.25)
    state = d["checkpoint_state"].clone()
    rec = d["records"]
    targets = (_all_pages(rec.correction), _all_pages(rec.key_gate), d["out"])
    rows = torch.arange(batch, dtype=torch.int32, device="cuda")

    def reset():
        for x, value in zip(targets, (17, 19, 23)):
            x.fill_(value)

    def select(mode, pad=0):
        d["record_indices"].copy_(batch - rows - 1)
        d["state_indices"].copy_(batch - rows)
        start = d["query_start_loc"]
        start[0] = 0
        if mode == "dummy":
            d["record_indices"].fill_(-1)
            d["state_indices"].copy_(rows)
            start[1:].copy_((rows + 1) * 6)
        elif mode == "padded":
            d["state_indices"][-pad:] = 0
            d["record_indices"][-pad:] = -1
            start[1:].copy_((rows + 1).clamp(max=batch - pad) * 6)
        elif mode == "packed":
            d["record_indices"][3] = -1
            d["state_indices"][::7] = 0
            start[1:].copy_(((rows + 1) % 7).cumsum(0, dtype=rows.dtype))
        else:
            start[1:].copy_((rows + 1) * 6)

    def verify():
        kernels.kda_recoverssm_verify(**d)

    select("full")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with patch.object(staged_verify, "_supported_device", return_value=False):
            verify()
        # Confirm actual dispatch. Never keep a reference to the capture's temporary.
        original = staged_verify.prepare
        taken = []

        def record(*args):
            tmp = original(*args)
            taken.append(tmp is not None)
            return tmp

        with patch.object(staged_verify, "prepare", record):
            verify()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                verify()
        assert taken == [True, True]

        # Replay every observed tail length with the same graph. Repeated
        # query ends must leave the inactive output and record rows intact.
        pads = {100: range(1, 15), 112: range(1, 19)}.get(batch, (8,))
        for mode, pad in (
            ("full", 0),
            ("packed", 0),
            ("dummy", 0),
            *(("padded", n) for n in pads),
            ("full", 0),
        ):
            select(mode, pad)
            d["q"].neg_()
            reset()
            with patch.object(staged_verify, "_supported_device", return_value=False):
                verify()
            expected = [t.clone().view(torch.uint8) for t in targets]
            reset()
            graph.replay()
            if mode == "padded":
                assert (d["out"][:, -6 * pad :] == 23).all()
            # Records are addressed by slot, including scratch at index -1.
            # Exclude only slots that actually receive a nonempty live query.
            live = (d["state_indices"] > 0) & (d["query_start_loc"].diff() > 0)
            spare = torch.ones(len(targets[0]), dtype=torch.bool, device=rows.device)
            spare[d["record_indices"][live].long().unique() + 1] = False
            assert (targets[0][spare] == 17).all()
            assert (targets[1][spare] == 19).all()
            if mode == "packed":
                assert (targets[0][0, :, 4:] == 17).all()
                assert (targets[1][0, :, 4:] == 19).all()
            for actual, reference in zip(targets, expected):
                # DCP capture dummies can all write to the unused page -1.
                if mode == "dummy" and actual is not targets[2]:
                    actual, reference = actual[1:], reference[1:]
                assert torch.equal(actual.view(torch.uint8), reference)
            assert torch.equal(
                state.view(torch.uint8), d["checkpoint_state"].view(torch.uint8)
            )
    torch.cuda.current_stream().wait_stream(stream)
