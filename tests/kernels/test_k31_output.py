# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent graph outputs for standalone Kimi k5 decode."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs require CUDA")
@pytest.mark.parametrize("batch", range(1, 10))
def test_k31_output_replay(batch):
    from vllm.v1.worker.gpu.k31_output import copy_k31_outputs

    rows = batch * 6
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        src = [
            torch.zeros((rows, 7168), device="cuda", dtype=torch.bfloat16)
            for _ in range(6)
        ]
        dst = [t.new_zeros((rows + 3, 7168)) for t in src]
        args = src[0], src[1:], dst[0], dst[1:]
        assert copy_k31_outputs(rows, *args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            assert copy_k31_outputs(rows, *args)
        for sentinel in (187, -1):
            for x, y in zip(src, dst):
                x.view(torch.int16).random_(-32768, 32768)
                y.view(torch.int16).fill_(sentinel)
            graph.replay()
            for x, y in zip(src, dst):
                bits = y.view(torch.int16)
                assert torch.equal(bits[:rows], x.view(torch.int16))
                assert (bits[rows:] == sentinel).all()
        assert not copy_k31_outputs(rows, src[0], src[1:4], dst[0], dst[1:])
        assert not copy_k31_outputs(rows, src[0].float(), src[1:], dst[0], dst[1:])
        assert not copy_k31_outputs(rows, src[0], src[1:], dst[0][: rows - 1], dst[1:])
        assert not copy_k31_outputs(rows, src[0].T.contiguous().T, src[1:], *args[2:])
