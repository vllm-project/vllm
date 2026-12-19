# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from transformers import Qwen2Config

from vllm.config import SpeculativeConfig, set_current_vllm_config
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.models.mimo import MiMoForCausalLM
from vllm.model_executor.models.mimo_mtp import MiMoMTP
from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    maybe_share_target_embed,
    share_target_lm_head,
)


@torch.inference_mode()
def test_mimo_mtp_shared_vocab_on_load_and_reload(tmp_path, dist_init, workspace_init):
    hf_config = Qwen2Config(
        architectures=["MiMoForCausalLM"],
        hidden_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=256,
        vocab_size=256,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    hf_config.update({"num_nextn_predict_layers": 1})
    hf_config.save_pretrained(tmp_path)
    config = EngineArgs(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="float16",
        load_format="dummy",
        max_model_len=128,
        enforce_eager=True,
    ).create_engine_config()
    # Exercise model loading independently of the serving backend.
    spec = SpeculativeConfig(
        method="mtp",
        num_speculative_tokens=1,
        target_model_config=config.model_config,
        target_parallel_config=config.parallel_config,
    )
    with set_current_vllm_config(config):
        target = get_model(vllm_config=config)
        draft = get_model(vllm_config=config, model_config=spec.draft_model_config)

    assert isinstance(target, MiMoForCausalLM)
    assert isinstance(draft, MiMoMTP)
    assert draft.model.embed_tokens is None
    assert draft.lm_head is None

    embed, head = target.model.embed_tokens, target.lm_head
    assert isinstance(embed.weight, torch.Tensor)
    assert isinstance(head.weight, torch.Tensor)
    before_embed = embed.weight.clone()
    before_head = head.weight.clone()
    proj = draft.model.mtp_layers["1"].input_proj.weight

    def load(value):
        weights = [
            ("model.embed_tokens.weight", torch.full_like(before_embed, 2.0)),
            ("lm_head.weight", torch.full_like(before_head, 3.0)),
            ("model.mtp_layers.0.input_proj.weight", torch.full_like(proj, value)),
        ]
        assert draft.load_weights(iter(weights)) == {
            "model.mtp_layers.1.input_proj.weight"
        }
        torch.testing.assert_close(proj, torch.full_like(proj, value), rtol=0, atol=0)

    load(0.25)
    maybe_share_target_embed(draft, draft.model, target.model)
    share_target_lm_head(draft, head, quantization=None)
    assert draft.model.embed_tokens is embed and draft.lm_head is head
    load(0.5)
    assert draft.model.embed_tokens is embed and draft.lm_head is head
    torch.testing.assert_close(embed.weight, before_embed, rtol=0, atol=0)
    torch.testing.assert_close(head.weight, before_head, rtol=0, atol=0)
