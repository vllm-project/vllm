# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End to end through LLM: a tiny NemotronH MoE checkpoint with PRQ2 routed and
shared experts, without and with W2-s prefill globals and static input scales.
The optional tensors load and change the A4 (prefill) numerics."""

import gc
import json
import shutil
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
        hybrid_override_pattern="M*E",  # the hybrid runner needs a Mamba layer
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
    """A copy of `src` with random PRQ2 G128 seeds and signed E4M3 scales for
    every projection that matches a pattern (a routed expert selects its whole
    experts module, which has one recipe), and a ModelOpt MIXED_PRECISION
    config. Random seeds are valid PRQ2 data: they test loading and numerics
    paths, not quality."""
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
        # Checkpoints store the uint16 seeds as their little-endian bytes.
        seeds = seeds.to(torch.int32).to(torch.uint16).view(torch.uint8)
        tensors[f"{module}.weight"] = seeds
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


def _with_scales(base: Path, dst: Path, kind: str, routed_only: bool = False) -> None:
    """A copy of `base` with one extra file of `<module>.<kind>` scalars for
    every PRQ expert projection (W2-s globals G = A_w / 2688, or input scales);
    with `routed_only`, for the routed experts only."""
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
        if routed_only and ".shared_experts." in key:
            continue
        module = key.removesuffix(".weight_scale")
        if kind == "prefill_global":
            with safe_open(dst / shard, "pt") as f:
                g = f.get_tensor(key).float().abs().max()
            extra[f"{module}.prefill_global"] = w2s_global(
                (6.0 * g * 2.1).reshape(()).bfloat16()
            ).reshape(())
        else:  # one value per layer projection (A_x / 2688)
            extra[f"{module}.input_scale"] = torch.tensor(0.25 / 2688.0)
    save_file(extra, dst / f"{kind}.safetensors")
    index["weight_map"].update(dict.fromkeys(extra, f"{kind}.safetensors"))
    index_path.write_text(json.dumps(index))


def _prompt_logprobs(model: Path, prompt: list[int]) -> torch.Tensor:
    from vllm import LLM, SamplingParams
    from vllm.distributed import cleanup_dist_env_and_memory

    llm = LLM(
        str(model),
        enforce_eager=True,
        max_model_len=256,
        max_num_seqs=1,
        gpu_memory_utilization=0.2,
        skip_tokenizer_init=True,
    )
    try:
        out = llm.generate(
            [{"prompt_token_ids": prompt}],
            SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0),
        )[0]
        logprobs = out.prompt_logprobs
        assert logprobs is not None
        values = []
        for entry, token in zip(logprobs[1:], prompt[1:]):
            assert entry is not None
            values.append(entry[token].logprob)
        return torch.tensor(values)
    finally:
        del llm
        gc.collect()
        cleanup_dist_env_and_memory()


def _greedy(model: Path, prompts: list[list[int]], enforce_eager: bool):
    """Greedy outputs with top-5 logprobs. Small token budgets make steps that
    mix decode rows of one request with a prompt chunk of another."""
    from vllm import LLM, SamplingParams
    from vllm.distributed import cleanup_dist_env_and_memory

    llm = LLM(
        str(model),
        enforce_eager=enforce_eager,
        compilation_config=(
            None if enforce_eager else {"cudagraph_mode": "FULL_AND_PIECEWISE"}
        ),
        max_model_len=256,
        max_num_seqs=4,
        max_num_batched_tokens=64,
        gpu_memory_utilization=0.2,
        skip_tokenizer_init=True,
    )
    try:
        outs = llm.generate(
            [{"prompt_token_ids": p} for p in prompts],
            SamplingParams(max_tokens=8, temperature=0.0, logprobs=5),
        )
        return [(list(o.outputs[0].token_ids), "", o.outputs[0].logprobs) for o in outs]
    finally:
        del llm
        gc.collect()
        cleanup_dist_env_and_memory()


@_GPU_SKIP
def test_llm_compiled_cuda_graphs_match_eager(tmp_path):
    """Compiled runs with CUDA graphs (PRQ splitting ops, FULL decode graphs
    after the b12x warm-up, the A16/A4 choice from real attention metadata)
    decode as eager runs do, also on mixed decode and prefill steps."""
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
def test_llm_w2s_and_static_scales_change_prefill(tmp_path, monkeypatch):
    src, w1 = tmp_path / "src", tmp_path / "w1"
    _tiny_nemotron_h(src)
    _prq_checkpoint(src, w1, ["*.mixer.experts.0.up_proj", "*.mixer.shared_experts.*"])
    w2s, ax, routed = tmp_path / "w2s", tmp_path / "ax", tmp_path / "routed"
    _with_scales(w1, w2s, "prefill_global")
    _with_scales(w1, routed, "prefill_global", routed_only=True)
    _with_scales(w2s, ax, "input_scale")

    prompt = [(7 * i + 3) % 1000 + 1 for i in range(100)]  # one A4 prefill call
    out = {
        name: _prompt_logprobs(path, prompt)
        for name, path in (("w1", w1), ("w2s", w2s), ("ax", ax), ("routed", routed))
    }
    for logprobs in out.values():
        assert torch.isfinite(logprobs).all()
    # Each optional tensor set loads and changes the prefill numerics.
    assert not torch.allclose(out["w1"], out["w2s"], atol=1e-4)
    assert not torch.allclose(out["w2s"], out["ax"], atol=1e-4)
    # The routed experts alone honor their W2-s globals.
    assert not torch.allclose(out["w1"], out["routed"], atol=1e-4)


@_GPU_SKIP
def test_llm_loads_the_old_nrv_quant_algo_name(tmp_path, monkeypatch):
    """A checkpoint exported before the rename names the format NRV2: the same
    tensors load through the alias and give the same prompt logprobs."""
    src, new, old = tmp_path / "src", tmp_path / "prq2", tmp_path / "prq2"
    _tiny_nemotron_h(src)
    _prq_checkpoint(src, new, ["*.mixer.experts.0.up_proj", "*.mixer.shared_experts.*"])
    shutil.copytree(new, old)
    config = json.loads((old / "config.json").read_text())
    layers = config["quantization_config"]["quantized_layers"]
    for recipe in layers.values():
        recipe["quant_algo"] = "NRV2"
    (old / "config.json").write_text(json.dumps(config))

    prompt = [(7 * i + 3) % 1000 + 1 for i in range(100)]
    torch.testing.assert_close(
        _prompt_logprobs(old, prompt), _prompt_logprobs(new, prompt), atol=1e-4, rtol=0
    )


@_GPU_SKIP
@pytest.mark.parametrize(
    "engine_kwargs,reason",
    [
        ({"enable_sleep_mode": True}, "sleep mode"),
        ({"weight_transfer_config": {"backend": "ipc"}}, "weight transfer"),
    ],
)
def test_llm_refuses_prq_with_weight_updates(
    tmp_path, monkeypatch, engine_kwargs, reason
):
    """PRQ layers refuse weight reloads, so LLM fails at load with the engine
    features that update weights (sleep mode, a weight transfer engine)."""
    from vllm import LLM

    # In-process engine core: the load error reaches this process unchanged.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    src, dst = tmp_path / "src", tmp_path / "prq"
    _tiny_nemotron_h(src)
    _prq_checkpoint(src, dst, ["*.mixer.shared_experts.*"])
    with pytest.raises(Exception, match=f"PRQ does not support {reason}"):
        LLM(
            str(dst),
            enforce_eager=True,
            max_model_len=256,
            max_num_seqs=1,
            gpu_memory_utilization=0.2,
            skip_tokenizer_init=True,
            **engine_kwargs,
        )


@_GPU_SKIP
def test_llm_loads_a_repacked_uint16_checkpoint(tmp_path, monkeypatch):
    """A checkpoint with uint16 seeds (the old layout), re-packed by
    `prq_repack`, loads and gives the same prompt logprobs as the uint8
    checkpoint it came from."""
    from safetensors.torch import load_file, save_file

    from vllm.model_executor.layers.quantization.utils.prq_repack import repack

    src, new = tmp_path / "src", tmp_path / "prq2"
    old, repacked = tmp_path / "uint16", tmp_path / "repacked"
    _tiny_nemotron_h(src)
    _prq_checkpoint(src, new, ["*.mixer.experts.0.up_proj", "*.mixer.shared_experts.*"])
    shutil.copytree(new, old)
    tensors = load_file(old / "model.safetensors")
    seeds = [k for k in tensors if k + "_scale" in tensors]
    for key in seeds:
        tensors[key] = tensors[key].view(torch.uint16)
    save_file(tensors, old / "model.safetensors")
    assert repack(old, repacked) == len(seeds) > 0

    prompt = [(7 * i + 3) % 1000 + 1 for i in range(100)]
    expected = _prompt_logprobs(new, prompt)
    assert torch.equal(_prompt_logprobs(repacked, prompt), expected)
