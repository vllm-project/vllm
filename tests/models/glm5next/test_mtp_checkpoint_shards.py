# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import Glm5NextConfig, Glm5NextTextConfig

from vllm.config import (
    LoadConfig,
    ModelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.model_loader import runai_streamer_loader as runai
from vllm.models.glm5next.common.mtp import Glm5NextMTP
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype


def test_runai_skips_target_only_glm5next_shard(
    dist_init, workspace_init, tmp_path, monkeypatch
):
    text_config = Glm5NextTextConfig(
        vocab_size=64,
        pad_token_id=0,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_nextn_predict_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        layer_types=["deepseek_sparse_attention"],
        mlp_layer_types=["dense"],
        index_topk=16,
        indexer_rope_interleave=True,
        mla_use_nope=True,
        mhc=False,
    )
    Glm5NextConfig(
        text_config=text_config, architectures=["Glm5NextForConditionalGeneration"]
    ).save_pretrained(tmp_path)
    target_config = ModelConfig(
        model=str(tmp_path),
        dtype="bfloat16",
        max_model_len=32,
        skip_tokenizer_init=True,
    )
    spec_config = SpeculativeConfig(
        method="mtp",
        num_speculative_tokens=1,
        target_model_config=target_config,
        target_parallel_config=ParallelConfig(),
    )
    config = VllmConfig(
        model_config=spec_config.draft_model_config, speculative_config=spec_config
    )
    with (
        set_current_vllm_config(config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device(current_platform.device_type),
    ):
        model = Glm5NextMTP(vllm_config=config)

    save_file(
        {"model.layers.0.input_layernorm.weight": torch.zeros(32)},
        tmp_path / "target.safetensors",
    )
    draft_name = "model.language_model.layers.1.shared_head.norm.weight"
    embed_name = "model.layers.1.embed_tokens.weight"
    draft_weight = torch.full((32,), 2, dtype=torch.bfloat16)
    embed_weight = torch.full((64, 32), 3, dtype=torch.bfloat16)
    save_file({draft_name: draft_weight}, tmp_path / "draft.safetensors")
    save_file({embed_name: embed_weight}, tmp_path / "shared.safetensors")

    streamed = []
    stream_weights = runai.runai_safetensors_weights_iterator

    def record_shards(files, *args, **kwargs):
        streamed.extend(Path(file).name for file in files)
        return stream_weights(files, *args, **kwargs)

    monkeypatch.setattr(runai, "runai_safetensors_weights_iterator", record_shards)
    loader = get_model_loader(LoadConfig(load_format="runai_streamer"))
    weights = dict(loader.get_all_weights(config.model_config, model))
    assert sorted(streamed) == ["draft.safetensors", "shared.safetensors"]
    assert weights.keys() == {draft_name, embed_name}

    norm = "model.layers.1.shared_head.norm.weight"
    embed = "model.embed_tokens.weight"
    assert model.load_weights(weights.items()) == {norm, embed}
    torch.testing.assert_close(model.get_parameter(norm).cpu(), draft_weight)
    torch.testing.assert_close(model.get_parameter(embed).cpu(), embed_weight)
