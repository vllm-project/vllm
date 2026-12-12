# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, ErgoConfig, GptOssConfig, Qwen3MoeConfig

from vllm import SamplingParams
from vllm.lora.lora_model import LoRAModel, MoEEPLoadSpec
from vllm.lora.peft_helper import PEFTHelper
from vllm.lora.request import LoRARequest
from vllm.lora.utils import parse_fine_tuned_lora_name
from vllm.model_executor.models.gemma4 import Gemma4ForCausalLM
from vllm.model_executor.models.utils import WeightsMapper
from vllm.models.ergo.nvidia.model import ErgoForCausalLM
from vllm.platforms import current_platform

lora_lst = ["baichuan7B", "baichuan7B-zero", "baichuan7B-zero-regex", "chatglm3-6b"]
BAICHUAN_LORA_MODULES = [
    "W_pack",
    "o_proj",
    "gate_up_proj",
    "down_proj",
]

MOCK_PACKED_MAPPING = {
    "W_pack": ["W_pack"],
    "gate_up_proj": [
        "gate_proj",
        "up_proj",
    ],
}


@pytest.mark.parametrize("lora_name", lora_lst)
def test_load_checkpoints(
    lora_name,
    baichuan_lora_files,
    baichuan_zero_lora_files,
    baichuan_regex_lora_files,
    chatglm3_lora_files,
):
    expected_lora_lst: list[str] = []
    for module in BAICHUAN_LORA_MODULES:
        if module in MOCK_PACKED_MAPPING:
            expected_lora_lst.extend(MOCK_PACKED_MAPPING[module])
        else:
            expected_lora_lst.append(module)
    expected_lora_modules = set(expected_lora_lst)
    if lora_name == "baichuan7B":
        peft_helper = PEFTHelper.from_local_dir(
            baichuan_lora_files, max_position_embeddings=4096
        )
        # For the baichuan7B model, load it's LoRA,
        # and the test should pass.
        LoRAModel.from_local_checkpoint(
            baichuan_lora_files,
            expected_lora_modules,
            peft_helper=peft_helper,
            lora_model_id=1,
            device="cpu",
            model_vocab_size=64000,
        )
    elif lora_name == "baichuan7B-zero":
        # Test that the target_modules contain prefix
        # such as "model.layers.0.self_atten.W_pack", and
        # the test should pass.
        peft_helper = PEFTHelper.from_local_dir(
            baichuan_zero_lora_files, max_position_embeddings=4096
        )
        LoRAModel.from_local_checkpoint(
            baichuan_zero_lora_files,
            expected_lora_modules,
            peft_helper=peft_helper,
            lora_model_id=1,
            device="cpu",
            model_vocab_size=64000,
        )
    elif lora_name == "baichuan7B-zero-regex":
        # Test that the `target_modules` in the form of regular expressions,
        # such as `model\\..*(W_pack|o_proj)`, and the test should pass.
        peft_helper = PEFTHelper.from_local_dir(
            baichuan_regex_lora_files, max_position_embeddings=4096
        )
        LoRAModel.from_local_checkpoint(
            baichuan_regex_lora_files,
            expected_lora_modules,
            peft_helper=peft_helper,
            lora_model_id=1,
            device="cpu",
            model_vocab_size=64000,
        )
    else:
        # For the baichuan7B model, load chatglm3-6b's LoRA,
        # and the test should raise the following error.
        expected_error = "Please verify that the loaded LoRA module is correct"  # noqa: E501
        peft_helper = PEFTHelper.from_local_dir(
            chatglm3_lora_files, max_position_embeddings=4096
        )
        with pytest.raises(ValueError, match=expected_error):
            LoRAModel.from_local_checkpoint(
                chatglm3_lora_files,
                expected_lora_modules,
                peft_helper=peft_helper,
                lora_model_id=1,
                device="cpu",
                model_vocab_size=64000,
            )


def test_lora_weights_mapping(baichuan_lora_files):
    expected_lora_lst: list[str] = []
    for module in BAICHUAN_LORA_MODULES:
        if module in MOCK_PACKED_MAPPING:
            expected_lora_lst.extend(MOCK_PACKED_MAPPING[module])
        else:
            expected_lora_lst.append(module)
    expected_lora_modules = set(expected_lora_lst)
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.": "language_model.model.",
        },
        orig_to_new_substr={
            ".layers.": ".baichuan_layers.",
        },
    )
    peft_helper = PEFTHelper.from_local_dir(
        baichuan_lora_files, max_position_embeddings=4096
    )
    lora_model = LoRAModel.from_local_checkpoint(
        baichuan_lora_files,
        expected_lora_modules,
        peft_helper=peft_helper,
        lora_model_id=1,
        device="cpu",
        model_vocab_size=64000,
        weights_mapper=hf_to_vllm_mapper,
    )
    for name in lora_model.loras:
        assert name.startswith(hf_to_vllm_mapper.orig_to_new_prefix["model."])
        assert ".baichuan_layers." in name


def test_gemma4_lora_weights_mapping():
    mapper = Gemma4ForCausalLM.hf_to_vllm_mapper
    name = "base_model.model.model.language_model.layers.9.mlp.down_proj.lora_A.weight"
    assert parse_fine_tuned_lora_name(name, mapper) == (
        "model.layers.9.mlp.down_proj",
        True,
    )


def test_gemma4_moe_lora_weights_mapping():
    mapper = Gemma4ForCausalLM.hf_to_vllm_mapper
    name = (
        "base_model.model.model.language_model.layers.9.experts."
        "gate_up_proj.lora_B.weight"
    )
    assert parse_fine_tuned_lora_name(name, mapper) == (
        "model.layers.9.experts.gate_up_proj",
        False,
    )


@pytest.mark.parametrize("ep_rank", [None, 0, 1])
def test_ergo_native_expert_adapter_loading(tmp_path, ep_rank):
    """Read native expert/shared adapters without rewriting their checkpoint."""
    modules = {
        "layers.0.attention.wqkv": (8, 24),
        "layers.0.attention.wo": (8, 8),
        "layers.0.feed_forward.up": (8, 16),
        "layers.0.feed_forward.down": (16, 8),
        "layers.1.feed_forward.shared.up": (8, 16),
        "layers.1.feed_forward.shared.down": (16, 8),
        **{
            f"layers.1.feed_forward.experts.{expert}.{projection}": shape
            for expert in range(4)
            for projection, shape in (("up", (8, 16)), ("down", (16, 8)))
        },
    }
    tensors = {}
    for index, (name, (n_in, n_out)) in enumerate(modules.items()):
        prefix = f"base_model.model.{name}"
        tensors[f"{prefix}.lora_A.weight"] = (
            torch.arange(4 * n_in).reshape(4, n_in).float() + index
        )
        tensors[f"{prefix}.lora_B.weight"] = (
            torch.arange(n_out * 4).reshape(n_out, 4).float() - index
        )
    save_file(tensors, tmp_path / "adapter_model.safetensors")
    (tmp_path / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": 4,
                "lora_alpha": 8,
                "target_modules": ["wqkv", "wo", "up", "down"],
            }
        )
    )
    expected_modules = {
        "wqkv",
        "wo",
        "up",
        "down",
        "up_proj",
        "down_proj",
        *(
            f"experts.{expert}.{projection}"
            for expert in range(4)
            for projection in ("up", "down")
        ),
    }
    adapter = LoRAModel.from_local_checkpoint(
        str(tmp_path),
        expected_modules,
        peft_helper=PEFTHelper.from_local_dir(str(tmp_path), 128),
        lora_model_id=1,
        device="cpu",
        weights_mapper=ErgoForCausalLM.hf_to_vllm_mapper.get_rename_mapper(),
        moe_ep_spec=None if ep_rank is None else MoEEPLoadSpec(ep_rank, 2, 4),
    )
    expected_names = set()
    for name in modules:
        if ".experts." in name and ep_rank is not None:
            expert = int(name.split(".experts.")[1].split(".")[0])
            if expert // 2 != ep_rank:
                continue
        mapped = "model." + name.replace(
            ".shared.up", ".shared_expert.up_proj"
        ).replace(".shared.down", ".shared_expert.down_proj")
        expected_names.add(mapped)
        lora = adapter.loras[mapped]
        assert lora.scaling == 2
        prefix = f"base_model.model.{name}"
        torch.testing.assert_close(lora.lora_a, tensors[f"{prefix}.lora_A.weight"])
        torch.testing.assert_close(lora.lora_b, tensors[f"{prefix}.lora_B.weight"])
    assert adapter.loras.keys() == expected_names


@pytest.fixture
def ergo_peft_checkpoint(tmp_path):
    torch.manual_seed(71679)
    config = ErgoConfig(
        vocab_size=128,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_experts=4,
        num_experts_per_tok=2,
        first_dense_intermediate_size=256,
        moe_intermediate_size=256,
        shared_intermediate_size=256,
        num_dense_blocks=1,
        max_position_embeddings=128,
        sliding_window=64,
        global_attention_every_n_layers=2,
        head_dim=64,
        local_attention_window=64,
        rope_theta=1_000_000.0,
        head_dtype="float32",
        tie_word_embeddings=False,
    )
    model = AutoModelForCausalLM.from_config(
        config, dtype=torch.bfloat16, attn_implementation="eager"
    ).eval()
    base, adapter, merged = (tmp_path / name for name in ("base", "adapter", "merged"))
    model.save_pretrained(base, save_original_format=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["qkv_proj", "o_proj", "up_proj", "down_proj"],
        ),
    )
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.normal_(std=0.08)
    model.save_pretrained(adapter)
    model.merge_and_unload().save_pretrained(merged, save_original_format=True)
    return base, adapter, merged


def test_ergo_public_peft_adapter_loading(ergo_peft_checkpoint):
    """Public PEFT factors retain their values, scaling and native destinations."""
    _, path, _ = ergo_peft_checkpoint
    adapter = LoRAModel.from_local_checkpoint(
        str(path),
        {"wqkv", "wo", "up", "down", "up_proj", "down_proj"},
        peft_helper=PEFTHelper.from_local_dir(str(path), 128),
        lora_model_id=1,
        device="cpu",
        weights_mapper=ErgoForCausalLM.hf_to_vllm_mapper.get_rename_mapper(),
    )
    modules = {
        **{
            f"model.layers.{layer}.self_attn.{hf}": (
                f"model.layers.{layer}.attention.{native}"
            )
            for layer in range(2)
            for hf, native in (("qkv_proj", "wqkv"), ("o_proj", "wo"))
        },
        "model.layers.0.mlp.up_proj": "model.layers.0.feed_forward.up",
        "model.layers.0.mlp.down_proj": "model.layers.0.feed_forward.down",
        "model.layers.1.mlp.shared_experts.up_proj": (
            "model.layers.1.feed_forward.shared_expert.up_proj"
        ),
        "model.layers.1.mlp.shared_experts.down_proj": (
            "model.layers.1.feed_forward.shared_expert.down_proj"
        ),
    }
    tensors = load_file(path / "adapter_model.safetensors")
    assert adapter.loras.keys() == set(modules.values())
    for hf_name, native_name in modules.items():
        lora = adapter.loras[native_name]
        assert lora.scaling == 2
        for suffix, actual in (("A", lora.lora_a), ("B", lora.lora_b)):
            torch.testing.assert_close(
                actual,
                tensors[f"base_model.model.{hf_name}.lora_{suffix}.weight"],
                rtol=0,
                atol=0,
            )


@pytest.fixture
def ergo_routed_peft_checkpoint(ergo_peft_checkpoint, tmp_path, request):
    base_path, _, _ = ergo_peft_checkpoint
    model = AutoModelForCausalLM.from_pretrained(base_path, dtype=torch.bfloat16)
    projections = getattr(request, "param", ["up_proj", "down_proj"])
    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            target_modules=[],
            target_parameters=[f"mlp.experts.{name}" for name in projections],
        ),
    )
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.normal_(std=0.08)
    path = tmp_path / "routed-adapter"
    model.save_pretrained(path)
    return base_path, path


@pytest.mark.parametrize(
    "ergo_routed_peft_checkpoint",
    [["up_proj"], ["down_proj"], ["up_proj", "down_proj"]],
    indirect=True,
)
def test_ergo_routed_peft_adapter_rejected(ergo_routed_peft_checkpoint):
    _, path = ergo_routed_peft_checkpoint
    with pytest.raises(ValueError, match="HF-format routed-expert LoRA"):
        LoRAModel.from_local_checkpoint(
            str(path),
            {"experts"},
            peft_helper=PEFTHelper.from_local_dir(str(path), 128),
            lora_model_id=1,
            device="cpu",
            weights_mapper=ErgoForCausalLM.hf_to_vllm_mapper.get_rename_mapper(),
        )


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Exercises the native NVIDIA Ergo model."
)
def test_ergo_routed_peft_engine_rejected(ergo_routed_peft_checkpoint, vllm_runner):
    """Unsupported adapters fail to load instead of silently serving base output."""
    base_path, adapter_path = ergo_routed_peft_checkpoint
    with vllm_runner(
        str(base_path),
        skip_tokenizer_init=True,
        enforce_eager=True,
        max_model_len=128,
        max_num_batched_tokens=128,
        max_num_seqs=2,
        kv_cache_memory_bytes=64 * 1024 * 1024,
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=8,
        enable_prefix_caching=False,
        kernel_config={"moe_backend": "triton"},
        attention_config={"backend": "TRITON_ATTN"},
    ) as runner:
        prompts = [{"prompt_token_ids": [3, 11, 17, 23]}]
        sampling = SamplingParams(temperature=0, max_tokens=1, detokenize=False)
        expected = runner.llm.generate(prompts, sampling)[0].outputs[0].token_ids
        # The engine utility RPC wraps worker exceptions in Exception.
        with pytest.raises(Exception, match="HF-format routed-expert LoRA"):
            runner.llm.llm_engine.add_lora(
                LoRARequest("unsupported-routed-peft", 1, str(adapter_path))
            )
        actual = runner.llm.generate(prompts, sampling)[0].outputs[0].token_ids
        assert actual == expected


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Exercises the native NVIDIA Ergo model."
)
def test_ergo_public_peft_generation(ergo_peft_checkpoint, vllm_runner):
    """An unchanged PEFT adapter matches merged weights and restores base output."""
    base_path, adapter_path, merged_path = ergo_peft_checkpoint
    prompts = [{"prompt_token_ids": ids} for ids in ([3, 11, 17, 23], [7, 13, 19])]
    sampling = SamplingParams(
        temperature=0, max_tokens=2, logprobs=128, ignore_eos=True, detokenize=False
    )
    engine_args = dict(
        skip_tokenizer_init=True,
        enforce_eager=True,
        max_model_len=128,
        max_num_batched_tokens=128,
        max_num_seqs=2,
        kv_cache_memory_bytes=64 * 1024 * 1024,
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=8,
        enable_prefix_caching=False,
        kernel_config={"moe_backend": "triton"},
        attention_config={"backend": "TRITON_ATTN"},
        max_logprobs=128,
    )

    def generate(llm, request=None):
        outputs = llm.generate(prompts, sampling, lora_request=request)
        result = []
        for output in outputs:
            logprobs = output.outputs[0].logprobs
            assert len(logprobs) == 2
            values = torch.tensor(
                [[step[token].logprob for token in range(128)] for step in logprobs]
            )
            assert torch.isfinite(values).all()
            result.append(values[0])
        return torch.stack(result)

    request = LoRARequest("public-peft", 1, str(adapter_path))
    with vllm_runner(str(base_path), **engine_args) as runner:
        base = generate(runner.llm)
        adapted = generate(runner.llm, request)
        assert (adapted - base).abs().max() > 0.05
        runner.llm.llm_engine.remove_lora(1)
        torch.testing.assert_close(generate(runner.llm), base, rtol=0, atol=1e-6)
        torch.testing.assert_close(
            generate(runner.llm, request), adapted, rtol=0, atol=1e-6
        )
    with vllm_runner(str(merged_path), **engine_args) as runner:
        # BF16 merged weights round the update before the projection.
        torch.testing.assert_close(generate(runner.llm), adapted, rtol=0, atol=0.02)


@pytest.mark.parametrize("source", ["memory", "disk"])
@pytest.mark.parametrize("unsupported", [False, True])
def test_tensor_adapter_module_validation(tmp_path, source, unsupported):
    """Both sources reject unknown or unwrapped target modules."""
    tensors = {
        f"base_model.model.model.pooler.dense.lora_{ab}.weight": torch.ones(4, 4)
        for ab in ("A", "B")
    }
    peft_helper = PEFTHelper(r=4, lora_alpha=4, target_modules=["dense"])
    expected = {"dense"} if unsupported else {"q_proj"}
    kwargs = dict(
        peft_helper=peft_helper,
        device="cpu",
        unsupported_lora_modules={"model.pooler.dense"} if unsupported else set(),
    )
    with pytest.raises(ValueError, match="Please verify that the loaded LoRA"):
        if source == "memory":
            LoRAModel.from_lora_tensors(
                1, tensors, expected_lora_modules=expected, **kwargs
            )
        else:
            save_file(tensors, tmp_path / "adapter_model.safetensors")
            LoRAModel.from_local_checkpoint(str(tmp_path), expected, **kwargs)


@pytest.mark.parametrize("ep_rank", [0, 1])
def test_tensor_adapter_matches_checkpoint(tmp_path, ep_rank):
    """Memory loading preserves mapping, skips, EP ownership and tensor values."""
    weight = torch.arange(16).reshape(4, 4).float()
    prefix = "base_model.model.model.layers.0.mlp.experts"
    tensors = {
        f"{prefix}.{expert}.{proj}.lora_{ab}.weight": weight + expert
        for expert in range(4)
        for proj in ("gate_proj", "up_proj", "down_proj")
        for ab in ("A", "B")
    }
    tensors["base_model.model.mtp.ignored.lora_A.weight"] = torch.ones(4, 4)
    save_file(tensors, tmp_path / "adapter_model.safetensors")
    peft_helper = PEFTHelper(r=4, lora_alpha=8, target_modules=["gate_proj"])
    expected = {
        f"experts.{expert}.{proj}"
        for expert in range(4)
        for proj in ("gate_proj", "up_proj", "down_proj")
    }
    kwargs = dict(
        peft_helper=peft_helper,
        device="cpu",
        weights_mapper=WeightsMapper(orig_to_new_prefix={"model.": "language_model."}),
        skip_prefixes=["mtp."],
        moe_ep_spec=MoEEPLoadSpec(ep_rank, 2, 4),
    )
    disk = LoRAModel.from_local_checkpoint(str(tmp_path), expected, **kwargs)
    memory = LoRAModel.from_lora_tensors(
        2, tensors, expected_lora_modules=expected, **kwargs
    )
    assert memory.loras.keys() == disk.loras.keys()
    assert len(memory.loras) == 6
    for name, weights in memory.loras.items():
        assert name.startswith("language_model.")
        expert = int(name.split(".experts.")[1].split(".")[0])
        assert expert // 2 == ep_rank
        torch.testing.assert_close(
            weights.lora_a, disk.loras[name].lora_a, rtol=0, atol=0
        )
        torch.testing.assert_close(
            weights.lora_b, disk.loras[name].lora_b, rtol=0, atol=0
        )
        assert weights.scaling == disk.loras[name].scaling


def _write_expert_adapter(
    path: Path, config: Qwen3MoeConfig | GptOssConfig, expert_rank: int
) -> LoRARequest:
    prefix = "base_model.model.model.layers.0.mlp.experts"
    hidden = config.hidden_size
    is_3d = isinstance(config, GptOssConfig)
    if is_3d:
        # Fused PEFT stores experts along the rank axis before packing.
        rank_dim = config.num_local_experts * expert_rank
        projections = [
            (f"{prefix}.base_layer", hidden, 2 * config.intermediate_size),
            (prefix, config.intermediate_size, hidden),
        ]
    else:
        rank_dim = expert_rank
        inter = config.moe_intermediate_size
        projections = [
            (f"{prefix}.{expert}.{proj}", input_dim, output_dim)
            for expert in range(config.num_experts)
            for proj, input_dim, output_dim in (
                ("gate_proj", hidden, inter),
                ("up_proj", hidden, inter),
                ("down_proj", inter, hidden),
            )
        ]
    weights = {}
    for module, input_dim, output_dim in projections:
        weights[f"{module}.lora_A.weight"] = torch.ones(rank_dim, input_dim)
        weights[f"{module}.lora_B.weight"] = torch.ones(output_dim, rank_dim)
    path.mkdir()
    save_file(weights, path / "adapter_model.safetensors")
    # Both adapters declare the same global rank. Only the expert tensors differ.
    (path / "adapter_config.json").write_text(
        json.dumps({"r": 16, "lora_alpha": 16, "target_modules": ["experts"]})
    )
    return LoRARequest(path.name, expert_rank, str(path), is_3d_lora_weight=is_3d)


@pytest.mark.parametrize("is_3d", [False, True], ids=["qwen3moe-2d", "gptoss-3d"])
def test_expert_lora_slot_rank_admission(tmp_path, vllm_runner, is_3d):
    common = dict(
        num_hidden_layers=1,
        vocab_size=256,
        hidden_size=128,
        intermediate_size=128,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=64,
        num_experts_per_tok=2,
    )
    if is_3d:
        config = GptOssConfig(
            architectures=["GptOssForCausalLM"], num_local_experts=8, **common
        )
    else:
        config = Qwen3MoeConfig(
            architectures=["Qwen3MoeForCausalLM"],
            num_experts=8,
            moe_intermediate_size=128,
            **common,
        )
    model_dir = tmp_path / "model"
    config.save_pretrained(model_dir)
    valid = _write_expert_adapter(tmp_path / "valid", config, 4)
    oversized = _write_expert_adapter(tmp_path / "oversized", config, 8)
    with vllm_runner(
        str(model_dir),
        load_format="dummy",
        skip_tokenizer_init=True,
        enforce_eager=True,
        max_model_len=64,
        max_num_batched_tokens=64,
        max_num_seqs=2,
        gpu_memory_utilization=0.3,
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=16,
        max_expert_lora_rank=4,
    ) as runner:
        engine = runner.llm.llm_engine
        with pytest.raises(
            Exception, match=r"model\.layers\.0\.mlp\.experts has rank 8, .*slot rank 4"
        ):
            engine.add_lora(oversized)
        assert oversized.lora_int_id not in engine.list_loras()
        assert engine.add_lora(valid)
        assert set(engine.list_loras()) == {valid.lora_int_id}
