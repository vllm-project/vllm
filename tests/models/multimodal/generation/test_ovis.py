# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.transformers_utils.configs.ovis import OvisConfig


@pytest.mark.core_model
@pytest.mark.parametrize("model_type", ["qwen2", "llama", "gemma2"])
def test_ovis_decoder_config_round_trip(model_type):
    config = OvisConfig(llm_config={"model_type": model_type, "vocab_size": 1234})
    restored = OvisConfig.from_dict(config.to_dict())
    assert restored.get_text_config().model_type == model_type
    assert restored.get_text_config().vocab_size == 1234


def test_ovis2_generate_with_saved_config(vllm_runner, image_assets, tmp_path):
    from vllm import SamplingParams

    model = "ATH-MaaS/Ovis2-1B"
    OvisConfig.from_pretrained(model).save_pretrained(tmp_path)
    with vllm_runner(
        model,
        hf_config_path=str(tmp_path),
        max_model_len=4096,
        max_num_seqs=1,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 1},
    ) as runner:
        output = runner.llm.generate(
            {
                "prompt": (
                    "<|im_start|>user\n<image>\nDescribe.<|im_end|>\n"
                    "<|im_start|>assistant\n"
                ),
                "multi_modal_data": {"image": image_assets[0].pil_image},
            },
            SamplingParams(temperature=0, max_tokens=1),
        )[0]
        # Ovis2 uses Qwen2's image padding token.
        assert output.prompt_token_ids is not None
        assert output.prompt_token_ids.count(151655) > 1
        assert len(output.outputs[0].token_ids) == 1
