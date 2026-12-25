# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from vllm.config import (
    AttentionConfig,
    DeviceConfig,
    KernelConfig,
    LoadConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe import (
    TrtLlmBf16ExpertsMonolithic,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_mxint4_moe import (
    is_flashinfer_mxint4_moe_available,
)
from vllm.model_executor.model_loader import get_model_loader
from vllm.v1.attention.backends.registry import AttentionBackendEnum


def _moe_sparsity_config(retained_per_layer):
    """The `quantization_config.moe_sparsity_config` novice format."""
    return {
        "config_groups": {},
        "format": "fakequant",
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "moe_sparsity_config": {
            "method": "novice",
            "num_experts": retained_per_layer,
        },
    }


def _novices(layer: int) -> str:
    return f"model.layers.{layer}.mlp.experts.novices"


def _load_mone_model(model_dir: Path):
    model_config = ModelConfig(
        model=str(model_dir),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=32,
        enforce_eager=True,
    )
    load_config = LoadConfig(load_format="safetensors", use_tqdm_on_load=False)
    config = VllmConfig(
        model_config=model_config,
        device_config=DeviceConfig(device="cuda"),
        load_config=load_config,
        attention_config=AttentionConfig(backend=AttentionBackendEnum.FLASH_ATTN),
        kernel_config=KernelConfig(moe_backend="flashinfer_trtllm"),
    )
    return config, get_model_loader(load_config).load_model(config, model_config)


def _write_tiny_qwen3_mone_checkpoint(
    model_dir: Path,
    *,
    head_dim: int = 8,
    hidden_size: int = 16,
    intermediate_size: int = 8,
    dtype: torch.dtype = torch.float16,
) -> dict[str, torch.Tensor]:
    """One MoE layer of 4 experts that retains experts 0-2 and collapses 3."""
    config = Qwen3MoeConfig(
        architectures=["Qwen3MoeForCausalLM"],
        vocab_size=32,
        hidden_size=hidden_size,
        intermediate_size=32,
        moe_intermediate_size=intermediate_size,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=head_dim,
        max_position_embeddings=32,
        decoder_sparse_step=1,
        num_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        tie_word_embeddings=False,
        dtype=str(dtype).removeprefix("torch."),
    )
    config.quantization_config = _moe_sparsity_config([3])

    experts = "model.layers.0.mlp.experts"
    hf_weights = Qwen3MoeForCausalLM(config).to(dtype).state_dict()
    weights = {}
    for name, value in hf_weights.items():
        if name.startswith(f"{experts}."):
            continue
        weights[name] = value.contiguous()
    # Retained experts 0-2 are left-shifted into stacked tensors; the router
    # keeps its full width and expert 3 collapses into one novice row.
    weights[f"{experts}.gate_up_proj"] = hf_weights[f"{experts}.gate_up_proj"][
        :3
    ].contiguous()
    weights[f"{experts}.down_proj"] = hf_weights[f"{experts}.down_proj"][
        :3
    ].contiguous()
    weights[f"{experts}.novices"] = torch.arange(hidden_size, dtype=dtype).reshape(
        1, hidden_size
    )

    config.save_pretrained(model_dir)
    save_file(weights, model_dir / "model.safetensors")
    return weights


def _write_quantized_mone_checkpoint(model_dir: Path, quant_format: str):
    """Compact CT export with exactly representable, nonzero retained MLPs."""
    weights = _write_tiny_qwen3_mone_checkpoint(
        model_dir, head_dim=64, hidden_size=1024, intermediate_size=1024
    )
    config = Qwen3MoeConfig.from_pretrained(model_dir)
    experts = "model.layers.0.mlp.experts"
    quant = _moe_sparsity_config([2])
    weight_args: dict[str, object] = dict(
        num_bits=8, type="float", strategy="tensor", symmetric=True
    )
    input_args: dict[str, object] | None = None
    if quant_format.startswith("fp8"):
        input_args = dict(weight_args, dynamic=quant_format == "fp8_block")
    quant["format"] = "float-quantized"
    if quant_format == "fp8_block":
        weight_args.update(strategy="block", block_structure=[128, 128])
    elif quant_format == "nvfp4":
        weight_args.update(
            num_bits=4,
            strategy="tensor_group",
            group_size=16,
            scale_dtype="torch.float8_e4m3fn",
        )
        input_args = dict(weight_args, dynamic="local")
        quant["format"] = "nvfp4-pack-quantized"
    elif quant_format in ("mxfp4", "mxint4"):
        weight_args.update(
            num_bits=4,
            strategy="group",
            group_size=32,
            type="int" if quant_format == "mxint4" else "float",
        )
        input_args = None
        quant["format"] = "pack-quantized"
    quant["config_groups"] = {
        "group_0": {
            "weights": weight_args,
            "input_activations": input_args,
            "targets": [f"{experts}.gate_up_proj", f"{experts}.down_proj"],
        }
    }
    config.quantization_config = quant
    config.save_pretrained(model_dir)
    gate_up = torch.zeros(2, 2048, 1024, dtype=torch.bfloat16)
    down = torch.zeros(2, 1024, 1024, dtype=torch.bfloat16)
    gate_up[:, 0, 0], gate_up[:, 1024, 0] = 16, 1
    down[0, :, 0], down[1, :, 0] = 1 / 16, 1 / 8
    for projection, canonical in (("gate_up_proj", gate_up), ("down_proj", down)):
        del weights[f"{experts}.{projection}"]
        prefix = f"{experts}.{projection}"
        if quant_format.startswith("fp8"):
            if quant_format == "fp8_block":
                scales = torch.ones(2, canonical.shape[1] // 128, 8)
                scales[1] = 2
                expanded = scales.repeat_interleave(128, 1).repeat_interleave(128, 2)
            else:
                scales = torch.tensor([0.5, 2.0])
                expanded = scales[:, None, None]
                weights[f"{prefix}.input_scale"] = (
                    torch.ones(2, 2) if projection == "gate_up_proj" else torch.ones(2)
                )
            weights[f"{prefix}.weight"] = (canonical / expanded).to(torch.float8_e4m3fn)
            weights[f"{prefix}.weight_scale"] = (
                scales[:, None].expand(-1, 2).contiguous()
                if quant_format == "fp8_tensor" and projection == "gate_up_proj"
                else scales
            )
        elif quant_format == "nvfp4":
            # Each nonzero block contains one value: FP4 code 2 means +1,
            # with the exact value carried by its FP8 block scale.
            codes = (canonical != 0).to(torch.uint8) * 2
            scales = canonical.abs().reshape(2, canonical.shape[1], -1, 16).amax(-1)
            weights[f"{prefix}.weight_packed"] = codes[..., ::2] | (
                codes[..., 1::2] << 4
            )
            weights[f"{prefix}.weight_scale"] = scales.to(torch.float8_e4m3fn)
            shards = 2 if projection == "gate_up_proj" else 1
            weights[f"{prefix}.weight_global_scale"] = torch.ones(2, shards)
            # 448 * 6 is NVFP4's largest scaled value. Inputs peak at 1
            # before FC1 and 16 before FC2, making both quantizations exact.
            peak = 1 if projection == "gate_up_proj" else 16
            weights[f"{prefix}.input_global_scale"] = torch.full(
                (2, shards), (448 * 6) / peak
            )
        elif quant_format == "mxfp4":
            from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
                mxfp4_quantize,
            )

            packed, scales = mxfp4_quantize(canonical.cuda())
            weights[f"{prefix}.weight_packed"] = packed.cpu()
            weights[f"{prefix}.weight_scale"] = scales.cpu().view(torch.uint8)
        else:
            # CT stores eight biased INT4 values per int32, with group scales.
            scales = torch.ones(2, canonical.shape[1], 32, dtype=torch.bfloat16)
            if projection == "gate_up_proj":
                scales[:, 0] = 8
                scales[:, 1024] = 0.5
            else:
                scales[0] = 1 / 32
                scales[1] = 1 / 16
            codes = (canonical / scales.repeat_interleave(32, -1)).to(torch.int64) + 8
            packed = (
                (codes.reshape(2, canonical.shape[1], -1, 8) << (4 * torch.arange(8)))
                .sum(-1)
                .to(torch.int32)
            )
            weights[f"{prefix}.weight_packed"] = packed
            weights[f"{prefix}.weight_scale"] = scales
    weights[_novices(0)] = torch.stack(
        [torch.full((1024,), 4), torch.full((1024,), 8)]
    ).to(torch.bfloat16)
    save_file(
        {name: value.contiguous() for name, value in weights.items()},
        model_dir / "model.safetensors",
    )
    return weights


@pytest.mark.skipif(
    not TrtLlmBf16ExpertsMonolithic._supports_current_device(),
    reason="requires FlashInfer TRTLLM on Blackwell",
)
@pytest.mark.usefixtures("dist_init", "workspace_init")
@pytest.mark.parametrize(
    "quant_format", ["fp8_block", "fp8_tensor", "nvfp4", "mxfp4", "mxint4"]
)
def test_loads_quantized_mone_and_preserves_logical_outputs(
    tmp_path: Path, quant_format, monkeypatch, request
):
    """Real compact weights/scales must survive loading, repacking and routing."""
    if quant_format == "mxint4":
        monkeypatch.setenv("VLLM_USE_FLASHINFER_MOE_INT4", "1")
        is_flashinfer_mxint4_moe_available.cache_clear()
        request.addfinalizer(is_flashinfer_mxint4_moe_available.cache_clear)
    weights = _write_quantized_mone_checkpoint(tmp_path, quant_format)
    # Gate inputs select retained-only, mixed, novice-only and mixed routes.
    pairs = torch.tensor([[0, 1], [0, 2], [2, 3], [3, 1]])
    # Leave probability mass on unselected experts to check renormalization.
    logits = torch.full((4, 4), -2.0).scatter_(1, pairs, 0)
    gate = weights["model.layers.0.mlp.gate.weight"]
    gate.zero_()
    gate[:, 1:5] = logits.T
    save_file(weights, tmp_path / "model.safetensors")
    config, model = _load_mone_model(tmp_path)
    layer = model.model.layers[0].mlp.experts
    routed = layer.routed_experts
    assert routed.quant_method.is_monolithic
    assert routed.w13_weight.shape[0] == routed.w2_weight.shape[0] == 2
    assert routed.w13_weight_scale.shape[0] == routed.w2_weight_scale.shape[0] == 2
    assert model.model.layers[0].mlp.gate.weight.shape[0] == 4
    torch.testing.assert_close(
        routed.expert_substitution.novices.cpu(), weights[_novices(0)]
    )
    hidden = torch.zeros(4, 1024, dtype=torch.bfloat16, device="cuda")
    hidden[:, 0] = 1
    hidden[:, 1:5] = torch.eye(4, device="cuda")
    # The stored MLPs return 1 and 2; novices return 4 and 8. Equal selected
    # logits give half of each contribution, including the novice's share.
    expected = torch.tensor([1.5, 2.5, 6, 5], device="cuda", dtype=torch.bfloat16)
    expected = expected[:, None].expand_as(hidden)
    scores = logits.cuda()
    with set_current_vllm_config(config), set_forward_context(None, config):
        get_forward_context().all_moe_layers = None
        torch.testing.assert_close(layer(hidden, scores), expected, atol=0, rtol=0)
        # An entire all-novice batch must also work with no retained MLP work.
        torch.testing.assert_close(
            layer(hidden[2:3], scores[2:3]), expected[2:3], atol=0, rtol=0
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = layer(hidden, scores)
        hidden[:, 1:5] = hidden[:, 1:5].flip(0)
        graph.replay()
        torch.testing.assert_close(output, expected.flip(0), atol=0, rtol=0)


@pytest.mark.parametrize(
    "backend",
    [
        "triton",
        pytest.param(
            "flashinfer_trtllm",
            marks=pytest.mark.skipif(
                not TrtLlmBf16ExpertsMonolithic._supports_current_device(),
                reason="requires FlashInfer TRTLLM BF16",
            ),
        ),
    ],
)
def test_mone_checkpoint_loading_and_generation(
    tmp_path: Path, vllm_runner, backend, monkeypatch
):
    """Load compact experts, update novices, and check generated tokens/logprobs.

    Duplicating the novice contribution still selects token 15; the full
    log-probability reference must catch that error independently.
    """
    from vllm import SamplingParams

    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monolithic = backend == "flashinfer_trtllm"
    weights = _write_tiny_qwen3_mone_checkpoint(
        tmp_path,
        head_dim=64,
        hidden_size=256 if monolithic else 16,
        intermediate_size=512 if monolithic else 8,
    )
    dtype = torch.bfloat16 if monolithic else torch.float16
    config = Qwen3MoeConfig.from_pretrained(tmp_path)
    config.num_experts_per_tok = 1
    config.save_pretrained(tmp_path)
    # Zero attention and retained MLPs leave only the embedding and novice
    # residual. The readout selects dimension 15 only when the novice is added.
    for weight in weights.values():
        weight.zero_()
    weights["model.embed_tokens.weight"].fill_(1)
    for name, weight in weights.items():
        if name.endswith("layernorm.weight") or name == "model.norm.weight":
            weight.fill_(1)
    weights["model.layers.0.mlp.gate.weight"][3].fill_(1)
    novice_row = weights[_novices(0)].shape[0] - 1
    weights[_novices(0)][novice_row, 15] = 4
    weights["lm_head.weight"][:16, :16] = torch.eye(16, dtype=torch.float16)
    weights["lm_head.weight"][0, 0] = 2
    save_file(weights, tmp_path / "model.safetensors")

    # Attention and retained MLPs are zero: compute the residual, final RMSNorm
    # and readout directly from the checkpoint, without invoking a vLLM model.
    residual = (
        weights["model.embed_tokens.weight"][1].double()
        + weights[_novices(0)][novice_row].double()
    )
    normalized = (
        residual * torch.rsqrt(residual.square().mean() + config.rms_norm_eps)
    ).to(dtype)
    expected_logprobs = torch.nn.functional.linear(
        normalized.float(), weights["lm_head.weight"].float()
    ).log_softmax(dim=-1)

    expected_novices = weights[_novices(0)].to(dtype)

    def check_loaded_model(model):
        moe = model.model.layers[0].mlp
        routed = moe.experts.routed_experts
        assert routed.w13_weight.shape[0] == routed.w2_weight.shape[0] == 3
        assert moe.gate.weight.shape[0] == 4
        assert routed.quant_method.is_monolithic == monolithic
        novices = routed.expert_substitution.novices
        torch.testing.assert_close(novices.cpu(), expected_novices)
        name = "model.layers.0.mlp.experts.novices"
        with pytest.raises(ValueError, match="has shape"):
            model.load_weights([(name, torch.zeros(2, novices.shape[1]))])
        model.load_weights([(name, expected_novices + 1)])
        torch.testing.assert_close(novices.cpu(), expected_novices + 1)
        model.load_weights([(name, expected_novices)])

    with vllm_runner(
        str(tmp_path),
        skip_tokenizer_init=True,
        dtype="bfloat16" if monolithic else "float16",
        max_model_len=32,
        max_num_seqs=1,
        max_logprobs=config.vocab_size,
        enforce_eager=not monolithic,
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL",
            "cudagraph_capture_sizes": [1],
        }
        if monolithic
        else None,
        kv_cache_memory_bytes=16 * 1024 * 1024,
        kernel_config={"moe_backend": backend, "enable_jit_warmup": False},
    ) as runner:
        runner.apply_model(check_loaded_model)
        outputs = runner.llm.generate(
            [{"prompt_token_ids": [1, 2]}],
            SamplingParams(
                temperature=0, max_tokens=2, ignore_eos=True, logprobs=config.vocab_size
            ),
            use_tqdm=False,
        )
    assert list(outputs[0].outputs[0].token_ids) == [15, 15]
    logprobs = outputs[0].outputs[0].logprobs
    assert logprobs is not None
    assert len(logprobs) == 2
    for step in logprobs:
        actual = torch.tensor(
            [step[token].logprob for token in range(config.vocab_size)]
        )
        torch.testing.assert_close(actual, expected_logprobs, atol=1e-6, rtol=0)
