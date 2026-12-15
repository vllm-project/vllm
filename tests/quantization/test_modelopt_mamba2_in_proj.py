# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end check of per-slice Mamba2 in_proj quantization in Nemotron-H.

Run `pytest tests/quantization/test_modelopt_mamba2_in_proj.py`.
"""

import gc
import json
import shutil
from pathlib import Path

import pytest
import torch

from tests.kernels.quantization.nvfp4_utils import break_fp4_bytes
from tests.models.utils import check_logprobs_close
from vllm.platforms import current_platform

# End to end: a tiny Nemotron-H whose Mamba2 layers store in_proj per slice:
# - layer 0: z in BF16, non-adjacent x and C in FP8 (two weight scales,
#   requantized to max), non-adjacent B and dt in W4A16 NVFP4;
# - layer 2: z in BF16, x/B/C/dt in W4A16 NVFP4 (zero-copy x_B_C_dt_proj path).
# Weights lie on their grids, so only FP8 activations differ from fused BF16.
E2E_HEADS, E2E_HEAD_DIM, E2E_STATE = 64, 16, 64
E2E_SIZES = dict(
    zip(
        ("z", "x", "B", "C", "dt"),
        (
            E2E_HEADS * E2E_HEAD_DIM,
            E2E_HEADS * E2E_HEAD_DIM,
            E2E_STATE,
            E2E_STATE,
            E2E_HEADS,
        ),
    )
)
FP8_SCALES, NVFP4_SCALE = {"x": 2.0**-7, "C": 2.0**-6}, 2.0**-8


def _tiny_nemotron_h(path: Path) -> None:
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "NemotronHForCausalLM"):
        pytest.skip("transformers has no NemotronH")
    config = transformers.NemotronHConfig(
        vocab_size=1024,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=4,
        hybrid_override_pattern="M*M-",
        mamba_num_heads=E2E_HEADS,
        mamba_head_dim=E2E_HEAD_DIM,
        ssm_state_size=E2E_STATE,
        n_groups=1,
        conv_kernel=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        mlp_hidden_act="relu2",
        max_position_embeddings=512,
    )
    torch.manual_seed(0)
    model = transformers.NemotronHForCausalLM(config).to(torch.bfloat16)
    model.save_pretrained(path, safe_serialization=True)


def _three_format_checkpoints(src: Path, split: Path, fused: Path) -> None:
    from safetensors.torch import load_file, save_file

    shutil.copytree(src, split)
    shutil.copytree(src, fused)
    tensors = load_file(src / "model.safetensors")
    generator = torch.Generator().manual_seed(0)
    split_tensors, fused_tensors, layers = dict(tensors), dict(tensors), {}
    for idx, key in enumerate(
        sorted(k for k in tensors if k.endswith(".mixer.in_proj.weight"))
    ):
        mixer = key.removesuffix(".in_proj.weight")
        z = split_tensors.pop(key).split(list(E2E_SIZES.values()))[0]
        hidden = z.shape[1]
        split_tensors[f"{mixer}.z_proj.weight"] = z
        dequantized = {"z": z.float()}
        if idx == 0:
            for name, scale in FP8_SCALES.items():
                rows = E2E_SIZES[name]
                q = torch.randint(-4, 5, (rows, hidden), generator=generator).float()
                dequantized[name] = q * scale
                split_tensors[f"{mixer}.{name}_proj.weight"] = q.to(torch.float8_e4m3fn)
                split_tensors[f"{mixer}.{name}_proj.weight_scale"] = torch.tensor(scale)
                split_tensors[f"{mixer}.{name}_proj.input_scale"] = torch.tensor(
                    2.0**-5
                )
                layers[f"{mixer}.{name}_proj"] = {"quant_algo": "FP8"}
            nvfp4_slices: tuple[str, ...] = ("B", "dt")
        else:
            nvfp4_slices = ("x", "B", "C", "dt")
        nvfp4_sizes = [E2E_SIZES[name] for name in nvfp4_slices]
        codes = torch.randint(
            0,
            256,
            (sum(nvfp4_sizes), hidden // 2),
            dtype=torch.uint8,
            generator=generator,
        )
        for name, part in zip(nvfp4_slices, codes.split(nvfp4_sizes)):
            dequantized[name] = break_fp4_bytes(part, torch.float32) * NVFP4_SCALE
            split_tensors[f"{mixer}.{name}_proj.weight"] = part
            split_tensors[f"{mixer}.{name}_proj.weight_scale"] = torch.ones(
                part.shape[0], hidden // 16
            ).to(torch.float8_e4m3fn)
            split_tensors[f"{mixer}.{name}_proj.weight_scale_2"] = torch.tensor(
                NVFP4_SCALE
            )
            layers[f"{mixer}.{name}_proj"] = {
                "quant_algo": "W4A16_NVFP4",
                "group_size": 16,
            }
        fused_tensors[key] = torch.cat([dequantized[s] for s in E2E_SIZES]).bfloat16()
    for path, tensors in ((split, split_tensors), (fused, fused_tensors)):
        save_file(tensors, path / "model.safetensors")
        index = {"weight_map": dict.fromkeys(tensors, "model.safetensors")}
        (path / "model.safetensors.index.json").write_text(json.dumps(index))
    config = json.loads((split / "config.json").read_text())
    config["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": layers,
    }
    (split / "config.json").write_text(json.dumps(config))


def _greedy(model: Path, prompts: list[list[int]], **engine_kwargs):
    from vllm import LLM, SamplingParams
    from vllm.distributed import cleanup_dist_env_and_memory

    llm = LLM(
        str(model),
        max_model_len=256,
        max_num_seqs=4,
        gpu_memory_utilization=0.2,
        skip_tokenizer_init=True,
        **engine_kwargs,
    )
    try:
        outputs = llm.generate(
            [{"prompt_token_ids": prompt} for prompt in prompts],
            SamplingParams(max_tokens=8, temperature=0.0, logprobs=5),
        )
        return [(o.outputs[0].token_ids, "", o.outputs[0].logprobs) for o in outputs]
    finally:
        del llm
        gc.collect()
        cleanup_dist_env_and_memory()


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(89),
    reason="FP8 needs CUDA SM89+",
)
def test_llm_three_slice_formats_match_fused_in_proj(tmp_path):
    src, split, fused = tmp_path / "src", tmp_path / "split", tmp_path / "fused"
    _tiny_nemotron_h(src)
    _three_format_checkpoints(src, split, fused)
    prompts = [
        [(7 * i + j) % 1000 + 1 for i in range(n)] for j, n in enumerate((60, 9))
    ]
    reference = _greedy(fused, prompts, enforce_eager=True)
    for enforce_eager in (True, False):  # eager, then compiled with CUDA graphs
        check_logprobs_close(
            outputs_0_lst=reference,
            outputs_1_lst=_greedy(split, prompts, enforce_eager=enforce_eager),
            name_0="fused bf16",
            name_1=f"per-slice, enforce_eager={enforce_eager}",
        )
