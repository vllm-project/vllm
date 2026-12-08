# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Qwen4Exp MTP drafter uses the target's embed_tokens and lm_head, so it
must not build or load its own full-vocabulary copies: they only add to peak
memory before the KV cache is sized."""

import pytest
import torch
from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig

from vllm.config import set_current_vllm_config
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.model_loader import get_model
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Qwen4Exp MTP needs CUDA or ROCm"
)

VOCAB, HIDDEN = 512, 256


@pytest.fixture
def draft(tmp_path, dist_init):
    text_config = Qwen4ExpTextConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=32,
        num_hidden_layers=1,
        layer_types=["indexed_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        hc_count=4,
        hc_lowrank=32,
        ple_layer_ids=[],
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=32,
        indexer_compress_ratio=4,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
        mtp_num_hidden_layers=1,
        max_position_embeddings=256,
    )
    Qwen4ExpConfig(
        architectures=["Qwen4ExpForConditionalGeneration"],
        text_config=text_config.to_dict(),
    ).save_pretrained(tmp_path)
    vllm_config = EngineArgs(
        model=str(tmp_path),
        load_format="dummy",
        dtype="bfloat16",
        language_model_only=True,
        skip_tokenizer_init=True,
        enforce_eager=True,
        max_model_len=256,
        max_num_seqs=2,
        speculative_config={"method": "mtp", "num_speculative_tokens": 1},
    ).create_engine_config()
    with set_current_vllm_config(vllm_config):
        yield get_model(
            vllm_config=vllm_config,
            model_config=vllm_config.speculative_config.draft_model_config,
        )


def test_draft_builds_no_vocab_tables(draft):
    names = [name for name, _ in draft.named_parameters()]
    assert "model.fc_embedding.weight" in names
    assert not [n for n in names if n.startswith(("lm_head.", "model.embed_tokens."))]


def test_draft_skips_shared_checkpoint_tensors(draft):
    fc = torch.randn(HIDDEN, HIDDEN, dtype=torch.bfloat16)
    loaded = draft.load_weights(
        [
            ("model.language_model.embed_tokens.weight", torch.randn(VOCAB, HIDDEN)),
            ("lm_head.weight", torch.randn(VOCAB, HIDDEN)),
            ("mtp.fc_embedding.weight", fc),
        ]
    )
    assert loaded == {"model.fc_embedding.weight"}
    torch.testing.assert_close(
        draft.model.fc_embedding.weight.cpu(), fc, rtol=0, atol=0
    )
