# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The sampler and rejection sampler the DeepSeek-V4.1 ROCm model state hands
to the runner (`ModelState.custom_sampler`). On a step the fused LM head
served (`MonoLmHead.serve`, called from `compute_sample_logits`) they return
its tokens; on every other step they are vLLM's own sampler and rejection
sampler. They share the state of the samplers they wrap, so the runner's
request bookkeeping is unchanged."""

from vllm.models.deepseek_v41.amd.mono.lm_head.head import (
    MonoLmHead,
    new_request_flags,
    request_supported,
)
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler


def _output(served) -> SamplerOutput:
    return SamplerOutput(
        sampled_token_ids=served.sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=served.num_sampled,
        num_rejected=served.num_rejected,
    )


class MonoSampler(Sampler):
    def __init__(self, base: Sampler) -> None:
        # one object with the base sampler's state
        self.__dict__ = base.__dict__
        self.mono_req_ok = new_request_flags(base.sampling_states.max_num_reqs)
        self.mono_head: MonoLmHead | None = None

    def add_request(self, req_idx, sampling_params) -> None:
        super().add_request(req_idx, sampling_params)
        self.mono_req_ok[req_idx] = request_supported(self, req_idx, sampling_params)

    def __call__(self, logits, input_batch):
        head = self.mono_head
        served = head.take(input_batch) if head is not None else None
        if served is None:
            return super().__call__(logits, input_batch)
        return _output(served)


class MonoRejectionSampler(RejectionSampler):
    def __init__(self, base: RejectionSampler) -> None:
        self.__dict__ = base.__dict__
        self.mono_head: MonoLmHead | None = None

    def __call__(self, logits, input_batch, draft_logits=None):
        head = self.mono_head
        served = head.take(input_batch) if head is not None else None
        if served is None:
            return super().__call__(logits, input_batch, draft_logits)
        return _output(served)
