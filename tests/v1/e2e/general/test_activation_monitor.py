# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM

from vllm import SamplingParams
from vllm.platforms import current_platform

MODEL = "Qwen/Qwen3-0.6B"
pytestmark = pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="GPU")


def test_activation_monitor_scores(vllm_runner, tmp_path):
    cfg = AutoConfig.from_pretrained(MODEL).get_text_config()
    taps, gen = (4, cfg.num_hidden_layers - 8), torch.Generator().manual_seed(0)
    tensors = {"bias": torch.randn(2, generator=gen)}
    for layer in taps:
        w = torch.randn(2, cfg.hidden_size, generator=gen) / cfg.hidden_size**0.5
        tensors[f"layers.{layer}.weight"] = w
    save_file(tensors, str(tmp_path / "probe.safetensors"))
    spec = {
        "weights": "probe.safetensors",
        "tap_ids": [f"layer.{layer}.input" for layer in taps],
        "outputs": [{"name": f"s{i}", "score_type": "logit"} for i in range(2)],
    }
    (tmp_path / "config.json").write_text(json.dumps(spec))
    sp = [
        SamplingParams(temperature=0, max_tokens=8, return_activation_scores=True),
        SamplingParams(temperature=0, max_tokens=8),
    ]
    # fp32 on both sides: this checks the probe math and tap placement, not
    # bf16 drift between vLLM kernels and HF at deep layers.
    kw = {
        "activation_monitor_config": {"model": str(tmp_path)},
        "max_model_len": 256,
        "dtype": "float32",
    }
    with vllm_runner(MODEL, gpu_memory_utilization=0.5, **kw) as runner:
        outs = runner.llm.generate(["The capital of France is", "Hello world"], sp)

    scored, unscored = outs[0].outputs[0], outs[1].outputs[0]
    assert unscored.activation_scores is None
    assert scored.activation_scores.shape == (len(scored.token_ids), 2)
    p_ids = list(outs[0].prompt_token_ids)
    ids = torch.tensor([p_ids + list(scored.token_ids)[:-1]], device="cuda")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).cuda()
    with torch.inference_mode():
        hs = model(ids, output_hidden_states=True).hidden_states
    exp = tensors["bias"].cuda().expand(len(scored.token_ids), -1).clone()
    for layer in taps:
        exp += hs[layer][0, len(p_ids) - 1 :].float() @ (
            tensors[f"layers.{layer}.weight"].cuda().T
        )
    del model
    torch.accelerator.empty_cache()
    actual = torch.from_numpy(scored.activation_scores)
    torch.testing.assert_close(actual, exp.cpu(), atol=5e-2, rtol=5e-2)
