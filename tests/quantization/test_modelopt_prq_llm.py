# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end PRQ tests through vLLM's LLM engine on SM12x."""

import gc
import json
import shutil
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

from tests.quantization.test_modelopt_prq import _GPU_SKIP

RECIPE = {"quant_algo": "PRQ2", "group_size": 128}


def _tiny_nemotron_h(path: Path) -> None:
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
    model.save_pretrained(path, safe_serialization=True)
    index = path / "model.safetensors.index.json"
    if not index.exists():
        from safetensors import safe_open

        with safe_open(path / "model.safetensors", "pt") as f:
            keys = list(f.keys())
        index.write_text(
            json.dumps({"weight_map": dict.fromkeys(keys, "model.safetensors")})
        )


def _prq_checkpoint(src: Path, dst: Path, patterns: list[str]) -> None:
    """Create a MIXED_PRECISION PRQ2 G128 checkpoint from `src`."""
    from fnmatch import fnmatch

    from safetensors.torch import load_file, save_file

    shutil.copytree(src, dst)
    tensors = load_file(dst / "model.safetensors")

    def recipe_key(module):
        head, sep, _ = module.partition(".experts.")
        return head + ".experts" if sep else module

    modules = [k.removesuffix(".weight") for k in tensors if k.endswith("_proj.weight")]
    chosen = {recipe_key(m) for m in modules if any(fnmatch(m, p) for p in patterns)}
    generator = torch.Generator().manual_seed(0)
    for module in modules:
        if recipe_key(module) not in chosen:
            continue
        n, k = tensors[f"{module}.weight"].shape
        seeds = torch.randint(0, 65536, (n, k // 8), generator=generator)
        tensors[f"{module}.weight"] = (
            seeds.to(torch.int32).to(torch.uint16).view(torch.uint8)
        )
        signs = torch.randint(0, 2, (n, k // 128), generator=generator) * 2 - 1
        scales = signs.float() / (2.64 * k**0.5)
        tensors[f"{module}.weight_scale"] = scales.to(torch.float8_e4m3fn)
    save_file(tensors, dst / "model.safetensors")
    index = {"weight_map": dict.fromkeys(tensors, "model.safetensors")}
    (dst / "model.safetensors.index.json").write_text(json.dumps(index))
    config = json.loads((dst / "config.json").read_text())
    config["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": dict.fromkeys(sorted(chosen), RECIPE),
    }
    (dst / "config.json").write_text(json.dumps(config))


def _with_scales(base: Path, dst: Path, kinds: tuple[str, ...]) -> None:
    """Copy `base` and add optional `<module>.<kind>` tensors for PRQ experts."""
    from b12x._lib.prq_codec import w2s_global
    from safetensors import safe_open
    from safetensors.torch import save_file

    shutil.copytree(base, dst)
    index_path = dst / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    extra = {}
    for key, shard in index["weight_map"].items():
        if not key.endswith("_proj.weight_scale") or ".mixer." not in key:
            continue
        module = key.removesuffix(".weight_scale")
        if "prefill_global" in kinds:
            with safe_open(dst / shard, "pt") as f:
                g = f.get_tensor(key).float().abs().max()
            extra[f"{module}.prefill_global"] = w2s_global(
                (6.0 * g * 2.1).reshape(()).bfloat16()
            ).reshape(())
        if "input_scale" in kinds:
            extra[f"{module}.input_scale"] = torch.tensor(0.25 / 2688.0)
    save_file(extra, dst / "extra_scales.safetensors")
    index["weight_map"].update(dict.fromkeys(extra, "extra_scales.safetensors"))
    index_path.write_text(json.dumps(index))


@contextmanager
def _open_llm(model: Path, **kwargs):
    from vllm import LLM
    from vllm.distributed import cleanup_dist_env_and_memory

    defaults = dict(
        enforce_eager=True,
        max_model_len=256,
        max_num_seqs=1,
        gpu_memory_utilization=0.2,
        skip_tokenizer_init=True,
    )
    llm = LLM(str(model), **(defaults | kwargs))
    try:
        yield llm
    finally:
        del llm
        gc.collect()
        cleanup_dist_env_and_memory()


def _prompt_logprobs(model: Path, prompt: list[int]) -> torch.Tensor:
    from vllm import SamplingParams

    with _open_llm(model) as llm:
        out = llm.generate(
            [{"prompt_token_ids": prompt}],
            SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0),
        )[0]
        logprobs = out.prompt_logprobs
        assert logprobs is not None
        return torch.tensor(
            [entry[tok].logprob for entry, tok in zip(logprobs[1:], prompt[1:])]
        )


def _greedy(model: Path, prompts: list[list[int]], enforce_eager: bool):
    from vllm import SamplingParams

    with _open_llm(
        model,
        enforce_eager=enforce_eager,
        compilation_config=(
            None if enforce_eager else {"cudagraph_mode": "FULL_AND_PIECEWISE"}
        ),
        max_num_seqs=4,
        max_num_batched_tokens=64,
    ) as llm:
        outs = llm.generate(
            [{"prompt_token_ids": p} for p in prompts],
            SamplingParams(max_tokens=8, temperature=0.0, logprobs=5),
        )
        return [(list(o.outputs[0].token_ids), "", o.outputs[0].logprobs) for o in outs]


@_GPU_SKIP
def test_llm_compiled_cuda_graphs_match_eager(tmp_path):
    """Compiled + FULL_AND_PIECEWISE graphs match eager across mixed steps."""
    from tests.models.utils import check_logprobs_close

    src, w1 = tmp_path / "src", tmp_path / "w1"
    _tiny_nemotron_h(src)
    _prq_checkpoint(src, w1, ["*.mixer.experts.0.up_proj", "*.mixer.shared_experts.*"])
    prompts = [
        [(7 * i + 3 * n) % 1000 + 1 for i in range(length)]
        for n, length in enumerate((5, 100, 17, 150))
    ]
    check_logprobs_close(
        outputs_0_lst=_greedy(w1, prompts, enforce_eager=True),
        outputs_1_lst=_greedy(w1, prompts, enforce_eager=False),
        name_0="eager",
        name_1="compiled",
    )


@_GPU_SKIP
def test_llm_w2s_and_static_scales_change_prefill(tmp_path):
    """Optional prefill_global and input_scale tensors load and change A4 logprobs."""
    src, w1, scaled = tmp_path / "src", tmp_path / "w1", tmp_path / "scaled"
    _tiny_nemotron_h(src)
    _prq_checkpoint(src, w1, ["*.mixer.experts.0.up_proj", "*.mixer.shared_experts.*"])
    _with_scales(w1, scaled, ("prefill_global", "input_scale"))

    prompt = [(7 * i + 3) % 1000 + 1 for i in range(100)]
    base = _prompt_logprobs(w1, prompt)
    with_opt = _prompt_logprobs(scaled, prompt)
    assert torch.isfinite(base).all() and torch.isfinite(with_opt).all()
    assert not torch.allclose(base, with_opt, atol=1e-4)


@_GPU_SKIP
def test_llm_refuses_prq_with_sleep_mode(tmp_path, monkeypatch):
    """PRQ layers refuse weight reloads, so LLM fails at load with sleep mode."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    src, dst = tmp_path / "src", tmp_path / "prq"
    _tiny_nemotron_h(src)
    _prq_checkpoint(src, dst, ["*.mixer.shared_experts.*"])
    with (
        pytest.raises(Exception, match="PRQ does not support sleep mode"),
        _open_llm(dst, enable_sleep_mode=True),
    ):
        pass
