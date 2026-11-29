# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Custom logits processors on CPU, including the standalone CPU model runner
that non-x86 hosts without Triton use."""

import os
from typing import Any

import pytest
import torch

from vllm import SamplingParams
from vllm.config import VllmConfig
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)
from vllm.v1.worker.gpu.sample.logits_processor import loader as logitsprocs_loader

pytestmark = pytest.mark.cpu_model

if not current_platform.is_cpu():
    pytest.skip("skipping CPU-only tests", allow_module_level=True)

os.environ.setdefault("VLLM_CPU_KVCACHE_SPACE", "1")

MODEL = "facebook/opt-125m"
REPEAT_ARG = "repeat_last_prompt_token"
MAX_TOKENS = 8


class RepeatLastPromptTokenProcessor(LogitsProcessor):
    """Forces every output token to the request's last prompt token for
    requests that set the `repeat_last_prompt_token` extra arg."""

    def __init__(self, vllm_config: VllmConfig, req_states: LogitsProcRequestState):
        self.all_token_ids = req_states.all_token_ids
        self.prompt_len = req_states.prompt_len
        self.enabled = torch.zeros(req_states.max_num_reqs, dtype=torch.bool)
        self.enabled_dev = torch.zeros(
            req_states.max_num_reqs, dtype=torch.bool, device=req_states.device
        )

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        enabled = bool((sampling_params.extra_args or {}).get(REPEAT_ARG))
        self.enabled[req_idx] = enabled
        return enabled

    def apply_staged_writes(self) -> None:
        self.enabled_dev.copy_(self.enabled)

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        slots = ctx.expanded_idx_mapping.long()
        rows = torch.nonzero(self.enabled_dev[slots]).squeeze(1)
        if rows.numel() == 0:
            return logits
        req_slots = slots[rows]
        last_prompt_pos = self.prompt_len.gpu[req_slots].long() - 1
        targets = self.all_token_ids.gpu[req_slots, last_prompt_pos].long()
        kept = logits[rows, targets].clone()
        logits[rows] = float("-inf")
        logits[rows, targets] = kept
        return logits


PROCESSOR_FQCN = f"{__name__}:{RepeatLastPromptTokenProcessor.__name__}"


class _EntryPoint:
    name = REPEAT_ARG
    value = PROCESSOR_FQCN

    def load(self) -> type[LogitsProcessor]:
        return RepeatLastPromptTokenProcessor


@pytest.mark.parametrize("source", ["fqcn", "entrypoint"])
def test_custom_logits_processor_forces_output(
    vllm_runner, monkeypatch: pytest.MonkeyPatch, source: str
):
    """A custom processor loaded by FQCN or from an installed entry point is
    applied to the requests that enable it, and only to those."""
    llm_kwargs: dict[str, Any] = {}
    if source == "fqcn":
        llm_kwargs["logits_processors"] = [PROCESSOR_FQCN]
    else:
        # The patched entry points are only visible to an in-process engine.
        monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        monkeypatch.setattr(
            logitsprocs_loader,
            "entry_points",
            lambda group: (
                [_EntryPoint()] if group == logitsprocs_loader.LOGITSPROCS_GROUP else []
            ),
        )

    forced = SamplingParams(
        temperature=0.0, max_tokens=MAX_TOKENS, extra_args={REPEAT_ARG: True}
    )
    plain = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS)
    prompts = ["Hello, my name is", "The capital of France is"]

    with vllm_runner(
        MODEL, max_model_len=256, enforce_eager=True, **llm_kwargs
    ) as runner:
        outputs = runner.llm.generate(prompts, [forced, plain])

    forced_out, plain_out = outputs
    assert list(forced_out.outputs[0].token_ids) == (
        [forced_out.prompt_token_ids[-1]] * MAX_TOKENS
    )
    assert set(plain_out.outputs[0].token_ids) != {plain_out.prompt_token_ids[-1]}
