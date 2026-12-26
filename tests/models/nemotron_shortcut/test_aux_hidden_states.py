# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.config import ModelConfig, SchedulerConfig, VllmConfig
from vllm.model_executor.model_loader.utils import initialize_model
from vllm.models.nemotron_shortcut.nvidia import resid_fast
from vllm.utils.torch_utils import set_default_torch_dtype

from .utils import build, make_config, save_checkpoint_config


@pytest.mark.parametrize(
    "width,limit",
    [(256, 2048), (1024, resid_fast.SMALLT_MAX + 1), (1024, 2048)],
    ids=["plain", "resid_fast", "resid_quant"],
)
@torch.inference_mode()
def test_aux_states_are_post_block_stream_means(dist_init, tmp_path, width, limit):
    text = make_config(
        layer_types=["mlp"] * 3,
        hidden_size=width,
        wide_residual_num_streams=3,
        wide_residual_retention_max_forget=0.5,
        residual_in_fp32=True,
        tie_word_embeddings=False,
    )
    save_checkpoint_config(tmp_path, text, image_token_id=127)
    config = VllmConfig(
        model_config=ModelConfig(
            str(tmp_path),
            trust_remote_code=True,
            dtype="bfloat16",
            enforce_eager=True,
            limit_mm_per_prompt={"image": 0, "video": 0},
        ),
        scheduler_config=SchedulerConfig.default_factory(max_num_batched_tokens=limit),
    )
    with set_default_torch_dtype(torch.bfloat16):
        model = build(lambda: initialize_model(config))

    # With zero MLP updates each block retains 1/2, 3/4 and 1 of the three streams.
    for layer in model.language_model.model.layers:
        layer.mlp.down_proj.weight.zero_()
        layer.residual_connection.retention_logit.copy_(torch.tensor([-100, 0, 100]))
        layer.residual_connection.process_weights_after_loading()
    model.language_model.model.residual_readout.process_weights_after_loading()

    ids = torch.arange(4, device="cuda")
    reference = model(ids, ids)
    model.set_aux_hidden_state_layers((0, 1, 3))
    output, taps = model(ids, ids)

    x = model.embed_input_ids(ids)
    expected = [x, x * 0.75, x * ((0.5**3 + 0.75**3 + 1) / 3)]
    torch.testing.assert_close(taps, expected, rtol=0, atol=0)
    torch.testing.assert_close(output, reference, rtol=0, atol=0)
