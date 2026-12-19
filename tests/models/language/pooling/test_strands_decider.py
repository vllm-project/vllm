# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check Strands Decider code scores against Transformers on a random four-layer
checkpoint, with and without the state's prefix length."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from tests.models.language.generation.test_block_bidirectional import save_checkpoint
from tests.models.test_gemma4_slot import tiny_gemma4_config
from vllm import PoolingParams
from vllm.inputs import TokensPrompt
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="PrefixLM blocks need a CUDA GPU"
)

# A published checkpoint, for its tokenizer and processor.
PROCESSOR = "StrandsAgents/strands-decider-E2B-gemma4-v2-2611"
CODES = [chr(ord("A") + i) for i in range(8)]
SOFTCAP = 30.0
TEMPERATURE = 1.5
# fp32 vLLM against an fp32 reference.
ATOL = 0.1


def build_checkpoint(path: str) -> None:
    from transformers import Gemma4ForConditionalGeneration

    torch.manual_seed(0)
    config = tiny_gemma4_config(False, overrides=None)
    model = Gemma4ForConditionalGeneration(config).to(torch.float32)
    save_checkpoint(model, PROCESSOR, path)
    hidden_size = config.get_text_config().hidden_size
    readout = torch.randn(len(CODES), hidden_size) * 0.3
    save_file({"weight": readout}, f"{path}/readout.safetensors")
    decision = {
        "interface": "strands-decider",
        "format_version": 1,
        "codes": CODES,
        "temperature": TEMPERATURE,
        "final_logit_softcapping": SOFTCAP,
        "max_length_validated": 2048,
    }
    with open(f"{path}/decision_config.json", "w") as f:
        json.dump(decision, f)


def reference_scores(path: str, prompts: dict, prefix_len: int) -> list[dict]:
    """Code scores at each prompt's last token under the PrefixLM mask on every
    layer, then causally. Under the mask the state and the question each attend to
    themselves in both directions, and the question also attends to the state."""
    from transformers import Gemma4ForConditionalGeneration
    from transformers.masking_utils import create_causal_mask

    model = Gemma4ForConditionalGeneration.from_pretrained(
        path, dtype=torch.float32, attn_implementation="sdpa"
    ).to("cuda")
    readout = load_file(f"{path}/readout.safetensors")["weight"].to("cuda")

    def run(prompt: list[int], prefix_lm: bool) -> torch.Tensor:
        input_ids = torch.tensor([prompt], device="cuda")
        positions = torch.arange(len(prompt), device="cuda")[None]
        # The state is block 0 and the question block 1.
        blocks = torch.where(positions < prefix_len, 0, 1)
        mask = create_causal_mask(
            config=model.config.get_text_config(),
            inputs_embeds=model.get_input_embeddings()(input_ids),
            attention_mask=None,
            past_key_values=None,
            position_ids=positions,
            block_sequence_ids=blocks if prefix_lm else None,
        )
        # The sliding-window layers read without their window, as trained.
        masks = {"full_attention": mask, "sliding_attention": mask}
        with torch.inference_mode():
            out = model.model(input_ids=input_ids, attention_mask=masks)
        z = readout @ out.last_hidden_state[0, -1]
        return (torch.tanh(z / SOFTCAP) * SOFTCAP / TEMPERATURE).cpu()

    return [
        {q: run(p, prefix_lm) for q, p in prompts.items()}
        for prefix_lm in (True, False)
    ]


def test_scores_match_transformers(vllm_runner, tmp_path):
    path = str(tmp_path)
    build_checkpoint(path)
    g = torch.Generator().manual_seed(1)

    def tokens(n: int) -> list[int]:
        return torch.randint(1000, 100000, (n,), generator=g).tolist()

    state = tokens(700)
    prompts = {"q0": state + tokens(30), "q1": state + tokens(50)}
    expected, causal = reference_scores(path, prompts, len(state))
    torch.accelerator.empty_cache()
    for q in prompts:
        # The mask must move the scores, or the comparison proves nothing.
        assert (causal[q] - expected[q]).abs().max() > 5 * ATOL, q

    with vllm_runner(
        path,
        # This checkpoint amplifies bf16 rounding, as in test_block_bidirectional.
        dtype="float32",
        max_model_len=None,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.4,
    ) as runner:
        llm = runner.llm
        vllm_config = llm.llm_engine.vllm_config
        assert vllm_config.model_config.max_model_len == 2048
        block_size = vllm_config.cache_config.block_size

        def read(q: str, prefix_len: int | None) -> tuple[torch.Tensor, int]:
            extra = None if prefix_len is None else {"prefix_lm_len": prefix_len}
            (out,) = llm.encode(
                [TokensPrompt(prompt_token_ids=prompts[q])],
                pooling_params=PoolingParams(task="classify", extra_kwargs=extra),
                pooling_task="classify",
                use_tqdm=False,
            )
            return out.outputs.data.float().cpu(), out.num_cached_tokens

        first, _ = read("q0", len(state))
        # q1 reads the state's full blocks from the prefix cache.
        second, cached = read("q1", len(state))
        llm.reset_prefix_cache()
        unmasked, _ = read("q0", None)

    assert cached == len(state) // block_size * block_size
    for name, got, reference in [
        ("q0", first, expected["q0"]),
        ("q1 from the cache", second, expected["q1"]),
        ("q0 without prefix_lm_len", unmasked, causal["q0"]),
    ]:
        error = (got - reference).abs().max().item()
        assert error < ATOL, (name, error)
