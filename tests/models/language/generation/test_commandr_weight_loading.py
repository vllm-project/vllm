# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import CohereConfig, CohereForCausalLM

from vllm import SamplingParams

_WARNING = "Row-parallel checkpoint weight: expected 4 rows, got 6"


@pytest.mark.core_model
@pytest.mark.parametrize("extra_rows", [0, 2])
def test_commandr_checkpoint_row_warning(tmp_path, vllm_runner, capfd, extra_rows):
    config = CohereConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        use_qk_norm=True,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        CohereForCausalLM(config).half().save_pretrained(tmp_path)

    if extra_rows:
        path = tmp_path / "model.safetensors"
        weights = load_file(path)
        name = "model.layers.0.self_attn.q_norm.weight"
        weight = weights[name]
        weights[name] = torch.cat((weight, torch.zeros_like(weight[:extra_rows])))
        save_file(weights, path, metadata={"format": "pt"})

    with vllm_runner(
        str(tmp_path),
        dtype="float16",
        max_model_len=64,
        enforce_eager=True,
        skip_tokenizer_init=True,
        max_num_seqs=1,
        max_num_batched_tokens=64,
        kv_cache_memory_bytes=16 << 20,
    ) as runner:
        results = runner.get_llm().generate(
            [{"prompt_token_ids": [1, 36, 19, 27]}],
            SamplingParams(temperature=0, max_tokens=1, ignore_eos=True),
            use_tqdm=False,
        )
        assert len(results[0].outputs[0].token_ids) == 1
        capture = capfd.readouterr()
        assert (_WARNING in capture.out + capture.err) == bool(extra_rows)
