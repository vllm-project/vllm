# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lfm3VlForD1Decision's whole-prompt attention against transformers, on a
random four-layer LFM3-VL model: its full-attention layers read the prompt both
ways, its conv and sliding-window layers causally."""

import json
import os
import shutil
from functools import partial
from pathlib import Path

import pytest
import torch

from vllm.platforms import current_platform
from vllm.transformers_utils.repo_utils import get_non_weight_snapshot_path

BASE = os.environ.get("D1_ATTN_BASE", "LiquidAI/LFM3-VL-2B")
NUM_SCORED = 256
# bf16 vLLM against an fp32 reference.
ATOL = 0.1

pytestmark = [
    pytest.mark.hybrid_model,
    pytest.mark.skipif(
        not current_platform.is_cuda(), reason="block attention needs a CUDA GPU"
    ),
]


def build_tiny_checkpoint(path: str) -> None:
    from transformers import Lfm3VlConfig, Lfm3VlForConditionalGeneration

    config = Lfm3VlConfig.from_pretrained(BASE)
    config.text_config.update({
        "hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 4,
        "layer_types": [
            "conv", "full_attention", "sliding_attention", "full_attention"
        ],
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
        "sliding_window": 64, "dtype": "float32",
    })  # fmt: skip
    config.vision_config.update({
        "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
        "layer_types": ["conv", "full_attention"], "num_attention_heads": 2,
        "num_key_value_heads": 2,
    })  # fmt: skip
    config.projector_hidden_size = 256
    torch.manual_seed(0)
    model = Lfm3VlForConditionalGeneration(config).to(torch.float32)
    # Sharper weights and stronger attention values/outputs make the mask move
    # the last token's logits well above bf16 noise.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.dim() > 1:
                strong = "self_attn.v_proj" in name or "self_attn.o_proj" in name
                param.normal_(0.0, 0.32 if strong else 0.08)
    model.save_pretrained(path)
    saved = Path(path) / "config.json"
    d1 = json.loads(saved.read_text())
    d1.pop("auto_map", None)
    saved.write_text(
        json.dumps({**d1, "architectures": ["D1Model"], "d1_attention": "prompt"})
    )
    # The processor and tokenizer files, without the base's remote code.
    base = Path(get_non_weight_snapshot_path(BASE))
    for f in base.iterdir():
        if f.suffix in (".json", ".jinja") and f.name != "config.json":
            shutil.copy(f, Path(path) / f.name)


def hf_logprobs(path: str, prompts: dict, device: str) -> list[dict]:
    """Last-position logprobs over the first NUM_SCORED tokens of each prompt,
    with the whole prompt one block on the full-attention layers, then causal."""
    from transformers import Lfm3VlForConditionalGeneration
    from transformers.models.lfm3 import modeling_lfm3 as hf

    model = Lfm3VlForConditionalGeneration.from_pretrained(
        path, dtype=torch.float32, attn_implementation="sdpa"
    ).to(device)
    mask = hf.create_causal_mask

    def run(prompt: list[int], blocked: bool) -> torch.Tensor:
        ids = torch.zeros(1, len(prompt), dtype=torch.long, device=device)
        patched = partial(mask, block_sequence_ids=ids if blocked else None)
        monkeypatch.setattr(hf, "create_causal_mask", patched)
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([prompt], device=device)).logits
        return torch.log_softmax(logits[0, -1].float(), -1)[:NUM_SCORED].cpu()

    with pytest.MonkeyPatch.context() as monkeypatch:
        return [{q: run(p, b) for q, p in prompts.items()} for b in (True, False)]


@pytest.mark.parametrize("enforce_eager", [True, False])
def test_whole_prompt_attention_matches_transformers(
    vllm_runner, tmp_path, enforce_eager
):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    checkpoint = str(tmp_path)
    build_tiny_checkpoint(checkpoint)
    g = torch.Generator().manual_seed(1)

    def tokens(n: int) -> list[int]:
        return torch.randint(1000, 100000, (n,), generator=g).tolist()

    # Longer than the sliding window, so its layers' causality shows.
    prompts = {"long": tokens(300), "short": tokens(90)}
    expected, causal = hf_logprobs(checkpoint, prompts, "cuda")
    torch.accelerator.empty_cache()
    for q in prompts:
        # The mask must matter, or the comparison proves nothing.
        assert (causal[q] - expected[q]).abs().max() > 5 * ATOL, q

    def params(prefix_len: int | None) -> SamplingParams:
        return SamplingParams(
            max_tokens=1,
            temperature=0.0,
            logprob_token_ids=list(range(NUM_SCORED)),
            extra_args=None if prefix_len is None else {"prefix_lm_len": prefix_len},
        )

    with vllm_runner(
        checkpoint,
        dtype="bfloat16",
        max_model_len=1024,
        enforce_eager=enforce_eager,
        gpu_memory_utilization=0.4,
        limit_mm_per_prompt={"image": 0, "video": 0},
    ) as runner:
        llm = runner.llm
        assert llm.llm_engine.vllm_config.model_config.architecture == (
            "Lfm3VlForD1Decision"
        )
        # Each prompt as one block, then "long" without a prefix length, which
        # is read causally.
        outputs = llm.generate(
            [
                TokensPrompt(prompt_token_ids=p)
                for p in [*prompts.values(), prompts["long"]]
            ],
            [params(len(p)) for p in prompts.values()] + [params(None)],
            use_tqdm=False,
        )
        references = [*expected.values(), causal["long"]]
        for name, out, reference in zip([*prompts, "long causal"], outputs, references):
            logprobs = out.outputs[0].logprobs[0]
            got = torch.tensor([logprobs[t].logprob for t in range(NUM_SCORED)])
            error = (got - reference).abs().max().item()
            assert error < ATOL, (name, error)
