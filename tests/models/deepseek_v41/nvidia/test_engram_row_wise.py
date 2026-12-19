# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm import ModelRegistry, SamplingParams
from vllm.config.engram import _NGRAM_LAYER_FIELDS
from vllm.inputs import TokensPrompt
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.models.deepseek_v41.common.engram import Engram
from vllm.platforms import current_platform


class TinyEngramForCausalLM(nn.Module):
    def __init__(self, *, vllm_config, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        layout = SimpleNamespace(
            num_embeddings=(97,),
            head_dim=64,
            max_ngram_size=2,
            n_heads=1,
            primes=(((97,),),),
            packed_fp4=False,
        )
        engram_config = SimpleNamespace(
            hidden_size=config.hidden_size,
            hc_mult=4,
            rms_norm_eps=1e-6,
        )
        self.engram = Engram(engram_config, None, layout, 0, False, f"{prefix}.engram")
        self.lm_head = ParallelLMHead(
            config.vocab_size, config.hidden_size, prefix=f"{prefix}.lm_head"
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def embed_input_ids(self, input_ids):
        return self.embed_tokens(input_ids)

    def forward(self, input_ids, positions, **kwargs):
        hidden = self.embed_tokens(input_ids)
        hash_ids = input_ids.remainder(97).to(torch.int32).unsqueeze(1)
        expanded = hidden.unsqueeze(1).expand(-1, 4, -1)
        self.engram.prepare_embeddings(hash_ids)
        return hidden + self.engram(expanded, hash_ids).mean(1)

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights):
        return AutoWeightsLoader(self).load_weights(weights)


ModelRegistry.register_model(
    "TinyEngramForCausalLM",
    f"{__name__}:TinyEngramForCausalLM",
)
_NGRAM_LAYER_FIELDS["TinyEngramForCausalLM"] = "engram_layer_ids"


class EngramWorker:
    """Import this module and register the test model in engine workers."""


def _tiny_config(config):
    config.architectures = ["TinyEngramForCausalLM"]
    config.vocab_size = 1024
    config.hidden_size = 512
    config.num_hidden_layers = 1
    config.num_attention_heads = 4
    config.num_key_value_heads = 1
    config.engram_layer_ids = [0]
    return config


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_engram_row_wise_tp2_engine(vllm_runner):
    """A one-head Engram table loads and generates with two TP row shards."""
    with vllm_runner(
        "Qwen/Qwen2.5-0.5B",
        tensor_parallel_size=2,
        load_format="dummy",
        hf_overrides=_tiny_config,
        skip_tokenizer_init=True,
        worker_extension_cls=f"{__name__}.EngramWorker",
        engram_config={"cpu_offload": True},
        max_model_len=16,
        max_num_batched_tokens=16,
        max_num_seqs=1,
        enable_prefix_caching=False,
        enforce_eager=True,
    ) as runner:
        outputs = runner.llm.generate(
            TokensPrompt(prompt_token_ids=[2, 3, 4]),
            SamplingParams(temperature=0, max_tokens=2, ignore_eos=True),
        )
    assert len(outputs) == 1
    assert len(outputs[0].outputs[0].token_ids) == 2
