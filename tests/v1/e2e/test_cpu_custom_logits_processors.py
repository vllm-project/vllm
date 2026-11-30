# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib.metadata

import pytest
import torch

from vllm import SamplingParams
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor, loader

pytestmark = pytest.mark.skipif(not current_platform.is_cpu(), reason="CPU only")

FQCN = f"{__name__}:RepeatLastPromptToken"


class RepeatLastPromptToken(LogitsProcessor):
    def __init__(self, vllm_config, req_states):
        self.req_states = req_states
        self.enabled = torch.zeros(req_states.max_num_reqs, dtype=torch.bool)
        self.enabled_dev = self.enabled.to(req_states.device, copy=True)

    def add_request(self, req_idx, sampling_params):
        self.enabled[req_idx] = bool((sampling_params.extra_args or {}).get("repeat"))
        return bool(self.enabled[req_idx])

    def apply_staged_writes(self):
        self.enabled_dev.copy_(self.enabled)

    def apply(self, logits, ctx):
        slots = ctx.expanded_idx_mapping.long()
        rows = self.enabled_dev[slots].nonzero().squeeze(1)
        last = self.req_states.prompt_len.gpu[slots[rows]].long() - 1
        targets = self.req_states.all_token_ids.gpu[slots[rows], last].long()
        mask = torch.full_like(logits[rows], float("-inf"))
        mask[torch.arange(len(rows)), targets] = 0
        logits[rows] += mask
        return logits


@pytest.mark.parametrize("entry_point", [False, True])
def test_custom_logits_processor(vllm_runner, monkeypatch, entry_point):
    """Loaded by FQCN or entry point, it applies only to requests enabling it."""
    if entry_point:
        # Patched entry points are only visible to an in-process engine.
        monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        ep = importlib.metadata.EntryPoint("repeat", FQCN, loader.LOGITSPROCS_GROUP)
        monkeypatch.setattr(loader, "entry_points", lambda group: [ep])
    kw = {"temperature": 0.0, "max_tokens": 8}
    params = [SamplingParams(**kw, extra_args={"repeat": True}), SamplingParams(**kw)]
    with vllm_runner(
        "facebook/opt-125m",
        enforce_eager=True,
        kv_cache_memory_bytes=1 << 30,
        logits_processors=None if entry_point else [FQCN],
    ) as runner:
        forced, plain = runner.llm.generate(["Hello, my name is", "Paris is"], params)
    assert list(forced.outputs[0].token_ids) == [forced.prompt_token_ids[-1]] * 8
    assert set(plain.outputs[0].token_ids) != {plain.prompt_token_ids[-1]}
