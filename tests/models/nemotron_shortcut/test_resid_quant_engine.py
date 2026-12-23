# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The residual / quant folds through the engine on a tiny random-weight model."""

import pytest

from tests.models.nemotron_shortcut.utils import make_config, save_checkpoint_config
from vllm import SamplingParams

VOCAB = 32


def _split_finish_layers(model) -> list[bool]:
    """For each shortcut layer under the folds: whether its MoE ends in the
    split finish."""
    return [
        layer._rq_moe_split
        for module in model.modules()
        if getattr(module, "resid_quant", False)
        for layer in module.layers
        if hasattr(layer, "moe")
    ]


# Outside CI, torch only warns when a compiled custom op returns its input.
@pytest.mark.filterwarnings("error:.*may not alias any inputs")
def test_tp1_engine_runs_the_compiled_split_moe_finish(
    tmp_path, monkeypatch, vllm_runner
):
    """With TP 1 the shared experts' output is not all-reduced, so the split
    MoE finish must copy it."""
    # In process, so the warning filter sees the engine.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    text = make_config(
        # A hybrid model needs a GDP (state) layer. The MoE layer has shared
        # experts and no post norm, so the folds split its finish.
        layer_types=["linear_attention", "shortcut_moe_attn", "mlp"],
        vocab_size=VOCAB,
        hidden_size=1024,  # the folds' kernels need 1024 or more
        num_attention_heads=8,
        head_dim=128,
        # GDP's kernels take 64-dim heads and 128-dim keys.
        gdp_num_heads=8,
        gdp_num_groups=8,
        gdp_head_dim=64,
        gdp_key_head_dim=128,
        moe_latent_size=128,
        moe_intermediate_size=128,
        moe_shared_expert_intermediate_size=128,
        max_position_embeddings=1024,
        tie_word_embeddings=False,
        wide_residual_num_streams=3,
        residual_in_fp32=True,
    )
    # The last token id is the image token, so the prompts do not use it.
    save_checkpoint_config(tmp_path, text, image_token_id=VOCAB - 1)
    with vllm_runner(
        str(tmp_path),
        trust_remote_code=True,  # the checkpoint's config is remote code
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        block_size=None,  # the hybrid model picks it
        limit_mm_per_prompt={"image": 0, "video": 0},
    ) as vllm:
        assert vllm.llm.apply_model(_split_finish_layers) == [[True]]
        outputs = vllm.llm.generate(
            [{"prompt_token_ids": [1, 2, 3]}, {"prompt_token_ids": [4, 5]}],
            SamplingParams(temperature=0, max_tokens=8, ignore_eos=True),
        )
    assert [len(output.outputs[0].token_ids) for output in outputs] == [8, 8]
