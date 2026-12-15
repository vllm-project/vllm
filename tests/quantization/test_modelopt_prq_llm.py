# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end PRQ generation through vLLM on SM12x."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from tests.models.utils import check_logprobs_close
from tests.quantization.test_modelopt_prq import _b12x_gpu


def _prq_checkpoint(path: Path) -> None:
    """Write a tiny PRQ2 Nemotron-H checkpoint with routed and shared experts."""
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "NemotronHForCausalLM"):
        pytest.skip("transformers has no NemotronH")
    config = transformers.NemotronHConfig(
        vocab_size=1024,
        hidden_size=512,
        num_hidden_layers=3,
        hybrid_override_pattern="M*E",  # hybrid runner needs a Mamba layer
        mamba_num_heads=8,
        mamba_head_dim=64,
        ssm_state_size=64,
        n_groups=1,
        conv_kernel=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=256,
        moe_shared_expert_intermediate_size=256,
        n_shared_experts=1,
        mlp_hidden_act="relu2",
        max_position_embeddings=512,
        n_group=1,
        topk_group=1,
    )
    torch.manual_seed(0)
    model = transformers.NemotronHForCausalLM(config).to(torch.bfloat16)
    # Transformers exports the routed projections as separate per-expert weights.
    src = path.parent / "bf16"
    model.save_pretrained(src, safe_serialization=True)
    tensors = load_file(src / "model.safetensors")
    recipe = {"quant_algo": "PRQ2", "group_size": 256}
    layers = {}
    generator = torch.Generator().manual_seed(0)
    for key in list(tensors):
        if not key.endswith("_proj.weight"):
            continue
        module = key.removesuffix(".weight")
        if ".mixer.experts." in module:
            prefix = module.split(".experts.", 1)[0] + ".experts"
        elif ".mixer.shared_experts." in module:
            prefix = module
        else:
            continue
        layers[prefix] = recipe
        n, k = tensors[key].shape
        tensors[key] = torch.randint(
            256, (n, k // 4), dtype=torch.uint8, generator=generator
        )
        signs = (
            2 * torch.randint(2, (n, k // recipe["group_size"]), generator=generator)
            - 1
        )
        scales = (signs / (2.64 * k**0.5)).to(torch.float8_e4m3fn)
        tensors[f"{module}.weight_scale"] = scales
        saved_range = (6.0 * scales.float().abs().max() * 2.1).bfloat16()
        tensors[f"{module}.prefill_global"] = saved_range.float() / 2688
        tensors[f"{module}.input_scale"] = torch.tensor(0.25 / 2688)
    config.quantization_config = {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": layers,
    }
    config.save_pretrained(path)
    save_file(tensors, path / "model.safetensors")


@pytest.mark.skipif(not _b12x_gpu(), reason="requires PRQ support on SM12x")
def test_llm_compiled_cuda_graphs_match_eager(tmp_path, vllm_runner, monkeypatch):
    """Compare eager and graph execution with shared expert overlap enabled."""
    monkeypatch.setenv("VLLM_DISABLE_SHARED_EXPERTS_STREAM", "0")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")  # apply_model callback
    model = tmp_path / "prq"
    _prq_checkpoint(model)
    prompts = [
        [(7 * i + 3 * n) % 1000 + 1 for i in range(length)]
        for n, length in enumerate((5, 100, 17, 150))
    ]

    def check_shared_workspace(model):
        shared = model.model.layers[2].mixer.shared_experts
        scratch = shared.up_proj.quant_method.runtime.shared_workspace
        assert scratch is not None
        assert scratch is shared.down_proj.quant_method.runtime.shared_workspace

    outputs = []
    for eager in (True, False):
        with vllm_runner(
            str(model),
            enforce_eager=eager,
            compilation_config=None
            if eager
            else {"cudagraph_mode": "FULL_AND_PIECEWISE"},
            max_model_len=256,
            max_num_seqs=4,
            max_num_batched_tokens=64,
            enable_chunked_prefill=True,
            kernel_config={"enable_jit_warmup": True},
            gpu_memory_utilization=0.2,
            skip_tokenizer_init=True,
        ) as llm:
            llm.apply_model(check_shared_workspace)
            outputs.append(
                llm.generate_greedy_logprobs(prompts, max_tokens=8, num_logprobs=5)
            )
    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="eager",
        name_1="compiled",
    )
