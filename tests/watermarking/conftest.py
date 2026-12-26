# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.config.vllm import VllmConfig
from vllm.v1.watermarking.gpu_sampler import GPUWatermarkSampler
from vllm.v1.watermarking.watermarker import Watermarker, WatermarkSample
from vllm.v1.worker.gpu import buffer_utils


class StubWatermarker(Watermarker):
    """Minimal watermarker: +10 on all logits, never greedy-capable."""

    context_width = 1
    supports_greedy = False

    def _sample_watermarked(self, logits, contexts):
        return WatermarkSample(torch.tensor([7, 7]), logits + 10)


@pytest.fixture
def make_gpu_watermark_sampler(monkeypatch):
    """Build real GPUWatermarkSampler instances on CPU.

    UvaBackedTensor's pinned-memory buffers are the only GPU-bound part of
    the sampler; substituting them with plain CPU tensors lets the real
    constructor run so tests exercise the production object graph.
    """

    class CPUUvaBuffer:
        def __init__(self, size, dtype):
            self.cpu = torch.zeros(size, dtype=dtype)
            self.np = self.cpu.numpy()

        def uva(self, n=None):
            return self.cpu[:n] if n is not None else self.cpu

    monkeypatch.setattr(buffer_utils, "UvaBuffer", CPUUvaBuffer)

    def make(watermarker, *, max_num_reqs=2, vocab_size=8, **kwargs):
        req_states = SimpleNamespace(
            max_num_reqs=max_num_reqs,
            vocab_size=vocab_size,
            device=torch.device("cpu"),
            all_token_ids=SimpleNamespace(gpu=torch.zeros(max_num_reqs, 1)),
            prompt_len=SimpleNamespace(
                np=np.zeros(max_num_reqs, dtype=np.int32),
                gpu=torch.zeros(max_num_reqs, dtype=torch.int32),
            ),
            prefill_len=SimpleNamespace(np=np.zeros(max_num_reqs, dtype=np.int32)),
            total_len=SimpleNamespace(
                np=np.zeros(max_num_reqs, dtype=np.int32),
                gpu=torch.zeros(max_num_reqs, dtype=torch.int32),
            ),
        )
        return GPUWatermarkSampler(
            watermarker,
            vllm_config=VllmConfig(),
            max_num_reqs=max_num_reqs,
            vocab_size=vocab_size,
            device=torch.device("cpu"),
            req_states=req_states,
            **kwargs,
        )

    return make
