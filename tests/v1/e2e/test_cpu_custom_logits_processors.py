# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm import SamplingParams
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor

pytestmark = pytest.mark.skipif(not current_platform.is_cpu(), reason="CPU only")
FQCN = f"{__name__}:RepeatLastPromptToken"


class RepeatLastPromptToken(LogitsProcessor):
    def __init__(self, vllm_config, req_states):
        self.req_states = req_states
        self.staged = torch.zeros(req_states.max_num_reqs, dtype=torch.bool)
        self.enabled = self.staged.clone()

    def add_request(self, req_idx, sampling_params):
        self.staged[req_idx] = bool((sampling_params.extra_args or {}).get("repeat"))
        return True

    def apply_staged_writes(self):
        self.enabled.copy_(self.staged)

    def apply(self, logits, ctx):
        slots = ctx.expanded_idx_mapping.long()
        last = self.req_states.prompt_len.gpu[slots].long() - 1
        target = self.req_states.all_token_ids.gpu[slots, last].long()
        forced = torch.full_like(logits, float("-inf")).scatter_(1, target[:, None], 0)
        return torch.where(self.enabled[slots, None], forced, logits)


def test_custom_logits_processor(vllm_runner):
    """Applies only to requests that enable it via extra_args."""
    kw = {"temperature": 0.0, "max_tokens": 8}
    params = [SamplingParams(**kw, extra_args={"repeat": True}), SamplingParams(**kw)]
    with vllm_runner(
        "facebook/opt-125m",
        enforce_eager=True,
        kv_cache_memory_bytes=1 << 30,
        logits_processors=[FQCN],
    ) as runner:
        forced, plain = runner.llm.generate(["Hello, my name is", "Paris is"], params)
    assert list(forced.outputs[0].token_ids) == [forced.prompt_token_ids[-1]] * 8
    assert set(plain.outputs[0].token_ids) != {plain.prompt_token_ids[-1]}
