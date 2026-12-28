# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Serve a local Cosmos4/DSpec checkpoint pair with a known target distribution."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from tests.conftest import VllmRunner
from tests.models.cosmos4_utils import write_dspec_configs, write_dspec_weights
from tests.v1.e2e.spec_decode.utils import get_spec_decode_metric_value
from vllm import SamplingParams
from vllm.config import CompilationConfig


def _write_target(target: Path) -> None:
    # Identity residual blocks preserve the sign of each input. A negative
    # input predicts 31, a positive one predicts 17. Mask rows are positive,
    # so the mixed batch exercises rejection as well as acceptance.
    embeddings = torch.ones(256, 128, dtype=torch.bfloat16)
    embeddings[[7, 31]] = -1
    head = torch.zeros_like(embeddings)
    head[17], head[31] = 1, -1
    weights = {
        "model.embed_tokens.weight": embeddings,
        "lm_head.weight": head,
        "model.norm.weight": embeddings.new_ones(128),
    }
    for i in range(2):
        prefix = f"model.layers.{i}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            weights[prefix + name + ".weight"] = embeddings.new_ones(128)
        for name in ("q_norm", "k_norm"):
            weights[prefix + f"self_attn.{name}.weight"] = embeddings.new_ones(64)
        for name, rows in (("q", 128), ("k", 64), ("v", 64), ("o", 128)):
            weights[prefix + f"self_attn.{name}_proj.weight"] = embeddings.new_zeros(
                rows, 128
            )
        weights[prefix + "mlp.gate_up_proj.weight"] = embeddings.new_zeros(512, 128)
        weights[prefix + "mlp.down_proj.weight"] = embeddings.new_zeros(128, 256)
    save_file(weights, target / "model.safetensors", metadata={"format": "pt"})


@pytest.mark.parametrize("adaptive", [False, True])
def test_cosmos4_dspec_generation(
    tmp_path: Path, vllm_runner: type[VllmRunner], adaptive: bool
) -> None:
    target, draft = write_dspec_configs(tmp_path)
    _write_target(target)
    write_dspec_weights(draft)
    with vllm_runner(
        str(target),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        disable_log_stats=False,
        max_model_len=128,
        max_num_seqs=2,
        max_num_batched_tokens=256,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        enforce_eager=not adaptive,
        compilation_config=CompilationConfig(),
        speculative_config={
            "method": "dspark",
            "model": str(draft),
            "num_speculative_tokens": 8,
            "draft_sample_method": "probabilistic" if adaptive else "greedy",
            "rejection_sample_method": "standard",
            "enable_adaptive_verification": adaptive,
        },
    ) as runner:
        outputs = runner.llm.generate(
            [{"prompt_token_ids": [1, 3]}, {"prompt_token_ids": [1, 4, 7]}],
            SamplingParams(
                max_tokens=24,
                temperature=1.0 if adaptive else 0.0,
                seed=13,
                detokenize=False,
            ),
        )
        metrics = runner.llm.get_metrics()
    for output, token in zip(outputs, (17, 31), strict=True):
        assert list(output.outputs[0].token_ids) == [token] * 24
    drafted = get_spec_decode_metric_value(metrics, "vllm:spec_decode_num_draft_tokens")
    accepted = get_spec_decode_metric_value(
        metrics, "vllm:spec_decode_num_accepted_tokens"
    )
    assert 0 < accepted <= drafted
    if not adaptive:
        assert accepted < drafted
