# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify dynamic per-tensor FP8 drafters mask unwritten CUDA-graph padding."""

import json
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

import vllm.model_executor.layers.attention.attention as attn_mod
from tests.conftest import VllmRunner
from tests.utils import create_new_process_for_each_test, single_gpu_only
from tests.v1.e2e.spec_decode.utils import compute_acceptance_rate
from vllm import SamplingParams
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.model_executor.kernels.linear.fp8.pytorch import (
    PerTensorTorchFp8LinearKernel,
)
from vllm.model_executor.layers.quantization.online.fp8 import (
    Fp8PerTensorOnlineLinearMethod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTensorSym,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import vllm_lib

pytestmark = pytest.mark.skipif(
    not (
        current_platform.is_cuda_alike()
        and current_platform.supports_fp8()
        and PerTensorTorchFp8LinearKernel.is_supported()[0]
    ),
    reason="Requires CUDA or ROCm hardware with per-tensor FP8 scaled-MM support",
)

HIDDEN = 256
INTERMEDIATE = 512
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 64
VOCAB = 1024


def _write_qwen3_pair(root: Path) -> tuple[Path, Path]:
    cfg = Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=2,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        vocab_size=VOCAB,
        max_position_embeddings=512,
        tie_word_embeddings=False,
        torch_dtype=torch.bfloat16,
    )
    model = Qwen3ForCausalLM(cfg).to(torch.bfloat16)
    target_dir = root / "qwen3_target"
    draft_dir = root / "qwen3_draft"
    model.save_pretrained(target_dir)
    model.save_pretrained(draft_dir)
    return target_dir, draft_dir


def _write_llama_eagle3_pair(root: Path) -> tuple[Path, Path]:
    cfg = LlamaConfig(
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=3,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        vocab_size=VOCAB,
        max_position_embeddings=512,
        tie_word_embeddings=False,
        torch_dtype=torch.bfloat16,
    )
    target = LlamaForCausalLM(cfg).to(torch.bfloat16)
    target_dir = root / "llama_target"
    target.save_pretrained(target_dir)

    draft_dir = root / "llama_eagle3"
    draft_dir.mkdir()
    eagle3_cfg = {
        "architectures": ["Eagle3LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": 1,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "vocab_size": VOCAB,
        "draft_vocab_size": VOCAB,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    (draft_dir / "config.json").write_text(json.dumps(eagle3_cfg))

    def bf16(rows: int, cols: int, std: float = 0.02) -> torch.Tensor:
        return (torch.randn(rows, cols) * std).to(torch.bfloat16)

    ones = torch.ones(HIDDEN, dtype=torch.bfloat16)
    weights = {
        "fc.weight": bf16(HIDDEN, HIDDEN * 3),
        "norm.weight": ones,
        "lm_head.weight": target.lm_head.weight.detach().clone().to(torch.bfloat16),
        "midlayer.hidden_norm.weight": ones.clone(),
        "midlayer.input_layernorm.weight": ones.clone(),
        "midlayer.post_attention_layernorm.weight": ones.clone(),
        "midlayer.self_attn.q_proj.weight": bf16(HEADS * HEAD_DIM, HIDDEN * 2),
        "midlayer.self_attn.k_proj.weight": bf16(KV_HEADS * HEAD_DIM, HIDDEN * 2),
        "midlayer.self_attn.v_proj.weight": bf16(KV_HEADS * HEAD_DIM, HIDDEN * 2),
        "midlayer.self_attn.o_proj.weight": bf16(HIDDEN, HEADS * HEAD_DIM, std=1.5),
        "midlayer.mlp.gate_proj.weight": bf16(INTERMEDIATE, HIDDEN),
        "midlayer.mlp.up_proj.weight": bf16(INTERMEDIATE, HIDDEN),
        "midlayer.mlp.down_proj.weight": bf16(HIDDEN, INTERMEDIATE),
    }
    save_file(weights, draft_dir / "model.safetensors")
    return target_dir, draft_dir


@contextmanager
def _fill_unwritten_attention_padding(
    monkeypatch: pytest.MonkeyPatch, fill_value: float
):
    """Pre-fill `Attention`'s output buffer before running the kernel."""
    orig_fn = attn_mod.unified_attention_with_output
    dispatch_key = current_platform.dispatch_key

    @eager_break_during_capture
    def filled_uattn_with_output(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        *args,
        **kwargs,
    ) -> None:
        output.fill_(fill_value)
        orig_fn(query, key, value, output, *args, **kwargs)

    vllm_lib.impl(
        "unified_attention_with_output",
        filled_uattn_with_output,
        dispatch_key=dispatch_key,
        allow_override=True,
    )
    try:
        with monkeypatch.context() as mp:
            mp.setattr(
                attn_mod,
                "unified_attention_with_output",
                filled_uattn_with_output,
            )
            yield
    finally:
        vllm_lib.impl(
            "unified_attention_with_output",
            orig_fn,
            dispatch_key=dispatch_key,
            allow_override=True,
        )


@single_gpu_only
@pytest.mark.parametrize("method", ["draft_model", "eagle3"])
@create_new_process_for_each_test()
def test_per_tensor_fp8_drafter_ignores_cudagraph_padding_rows(
    tmp_path: Path,
    method: str,
) -> None:
    torch.manual_seed(42)
    if method == "draft_model":
        target_dir, draft_dir = _write_qwen3_pair(tmp_path)
    else:
        target_dir, draft_dir = _write_llama_eagle3_pair(tmp_path)

    # 7 requests pad across every captured drafter graph:
    # - prompt prefill PIECEWISE graph: 35 -> 48 (eagle3) / 42 -> 48 (draft_model)
    # - draft prefill FULL graph: 7 -> 8 requests (28 -> 32 / 35 -> 40 tokens)
    # - draft multi-step decode FULL graph: 7 -> 8 requests (7 is skipped in
    #   decode_cudagraph_capture_grid(8) = [1, 2, 3, 4, 5, 6, 8])
    prompts = [
        {"prompt_token_ids": [10, 20, 30, 40, 50]},
        {"prompt_token_ids": [11, 22, 33, 44, 55, 66]},
        {"prompt_token_ids": [12, 24, 36, 48]},
        {"prompt_token_ids": [13, 26, 39, 52, 65]},
        {"prompt_token_ids": [14, 28, 42, 56]},
        {"prompt_token_ids": [15, 30, 45, 60, 75, 90]},
        {"prompt_token_ids": [16, 32, 48, 64, 80]},
    ]
    greedy_params = SamplingParams(
        temperature=0.0,
        max_tokens=24,
        detokenize=False,
        ignore_eos=True,
    )

    with pytest.MonkeyPatch.context() as monkeypatch:
        # ROCm defaults to dynamic per-tensor FP8 activations; force the same key on
        # CUDA (where CUTLASS otherwise picks per-token) so both platforms exercise
        # QuantFP8._padding_masked_scale on the drafter.
        monkeypatch.setattr(
            Fp8PerTensorOnlineLinearMethod,
            "activation_quant_key",
            kFp8DynamicTensorSym,
        )
        # Run in-process inside this isolated child process so the custom-op hook
        # and monkeypatch apply directly to the worker.
        monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

        free_bytes, total_bytes = torch.accelerator.get_memory_info()
        gpu_mem_util = min(
            0.25,
            max(0.05, 0.8 * free_bytes / total_bytes),
        )
        stoch_params = SamplingParams(
            temperature=0.6,
            seed=42,
            max_tokens=24,
            detokenize=False,
            ignore_eos=True,
        )
        runner_kwargs = dict(
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=256,
            max_num_batched_tokens=256,
            max_num_seqs=8,
            gpu_memory_utilization=gpu_mem_util,
            kv_cache_memory_bytes=256 * 1024**2,
            disable_log_stats=False,
            compilation_config={
                "decode_cudagraph_capture_request_sizes": [4, 8],
                "prefill_cudagraph_capture_token_sizes": [16, 48],
            },
            speculative_config={
                "method": method,
                "model": str(draft_dir),
                "quantization": "fp8_per_tensor",
                "num_speculative_tokens": 3,
                "draft_sample_method": "probabilistic",
            },
        )

        # Compare identical speculative + CUDA-graph configurations differing
        # only in 0.0 vs NaN in unwritten padding rows (strictly batch-invariant).
        with (
            _fill_unwritten_attention_padding(monkeypatch, 0.0),
            VllmRunner(str(target_dir), **runner_kwargs) as clean_runner,
        ):
            clean_greedy = [
                list(out.outputs[0].token_ids)
                for out in clean_runner.llm.generate(prompts, greedy_params)
            ]
            clean_stoch = [
                list(out.outputs[0].token_ids)
                for out in clean_runner.llm.generate(prompts, stoch_params)
            ]

        with (
            _fill_unwritten_attention_padding(monkeypatch, float("nan")),
            VllmRunner(str(target_dir), **runner_kwargs) as runner,
        ):
            greedy_outputs = [
                list(out.outputs[0].token_ids)
                for out in runner.llm.generate(prompts, greedy_params)
            ]
            assert greedy_outputs == clean_greedy
            if method == "draft_model":
                acc_rate = compute_acceptance_rate(runner.llm.get_metrics())
                assert acc_rate >= 0.5, (
                    f"Expected nonzero draft acceptance rate with identical "
                    f"target/draft weights, got {acc_rate:.4f}"
                )

            stoch_outputs = [
                list(out.outputs[0].token_ids)
                for out in runner.llm.generate(prompts, stoch_params)
            ]
            assert stoch_outputs == clean_stoch
            for idx, token_ids in enumerate(stoch_outputs):
                assert len(token_ids) == 24
                assert any(t != 0 for t in token_ids[1:]), (
                    f"Request {idx} collapsed to all-zero tokens: {token_ids}"
                )
