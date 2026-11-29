# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from typing import TYPE_CHECKING

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

from vllm import SamplingParams, TokensPrompt
from vllm.lora.layers.fused_moe import FusedMoEWithLoRA
from vllm.lora.request import LoRARequest
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.lora.model_manager import PreparedLoRAWeightUpdate
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Requires CUDA or ROCm"
)


class SlotUpdateExtension:
    model_runner: "GPUModelRunner"
    _moe_b_update: "PreparedLoRAWeightUpdate"
    _moe_b_sources: list[torch.Tensor]
    _moe_b_originals: list[torch.Tensor]
    _moe_layers: list[FusedMoEWithLoRA]
    _moe_slot: int

    @torch.inference_mode()
    def prepare_moe_b(self, adapter_id: int) -> list[int]:
        manager = self.model_runner.lora_manager
        inner = manager._adapter_manager
        adapter = inner.get_adapter(adapter_id)
        assert adapter is not None
        self._moe_slot = inner.lora_index_to_id.index(adapter_id)
        self._moe_b_sources, self._moe_b_originals, self._moe_layers = [], [], []
        weights: dict[str, tuple[None, list[torch.Tensor]]] = {}
        for name, layer in inner.modules.items():
            if not isinstance(layer, FusedMoEWithLoRA):
                continue
            cached = inner._get_lora_layer_weights(adapter, name)
            assert cached is not None
            _, b = layer.slot_weights(self._moe_slot)
            # The producer prepares GPU sources; the API changes B only.
            originals = [t.to(device=b[0].device) for t in cached.lora_b]
            sources = [t.clone() for t in originals]
            weights[name] = (None, sources)
            self._moe_b_sources.extend(sources)
            self._moe_b_originals.extend(originals)
            self._moe_layers.append(layer)
        assert len(weights) == 2
        self._moe_b_update = manager.prepare_adapter_weight_update(adapter_id, weights)
        return self._moe_slot_addresses()

    @torch.inference_mode()
    def update_moe_b(self, adapter_id: int, zero: bool) -> list[int]:
        for source, original in zip(
            self._moe_b_sources, self._moe_b_originals, strict=True
        ):
            if zero:
                source.zero_()
            else:
                source.copy_(original)
        self.model_runner.lora_manager.update_adapter_weights(
            adapter_id, self._moe_b_update
        )
        return self._moe_slot_addresses()

    def _moe_slot_addresses(self) -> list[int]:
        return [
            tensor.data_ptr()
            for layer in self._moe_layers
            for side in layer.slot_weights(self._moe_slot)
            for tensor in side
        ]


@pytest.fixture
def tiny_moe_adapter(tmp_path):
    """A local, seeded checkpoint exercises the real loader without downloads."""
    model_dir, adapter_dir = tmp_path / "model", tmp_path / "adapter"
    config = Qwen2MoeConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=48,
        decoder_sparse_step=1,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    rank = 8
    targets = ["gate_proj", "up_proj", "down_proj"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        Qwen2MoeForCausalLM(config).eval().half().save_pretrained(model_dir)
        tensors = {}
        for layer in range(config.num_hidden_layers):
            for expert in range(config.num_experts):
                for target in targets:
                    inputs, outputs = (32, 64) if target == "down_proj" else (64, 32)
                    name = (
                        f"base_model.model.model.layers.{layer}.mlp.experts."
                        f"{expert}.{target}"
                    )
                    tensors[f"{name}.lora_A.weight"] = (
                        torch.randn(rank, inputs, dtype=torch.float16) * 0.12
                    )
                    tensors[f"{name}.lora_B.weight"] = (
                        torch.randn(outputs, rank, dtype=torch.float16) * 0.12
                    )
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "base_model_name_or_path": str(model_dir),
                "bias": "none",
                "inference_mode": True,
                "lora_alpha": rank,
                "lora_dropout": 0,
                "peft_type": "LORA",
                "r": rank,
                "target_modules": targets,
                "task_type": "CAUSAL_LM",
            }
        )
    )
    save_file(tensors, adapter_dir / "adapter_model.safetensors")
    return model_dir, adapter_dir


def test_moe_slot_update_changes_forward_and_restores_adapter(
    vllm_runner, tiny_moe_adapter, monkeypatch
):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    model_dir, adapter_dir = tiny_moe_adapter
    request = LoRARequest("probe", 1, str(adapter_dir))
    params = SamplingParams(
        temperature=0, max_tokens=8, logprobs=1, ignore_eos=True, detokenize=False
    )
    prompts = [TokensPrompt(prompt_token_ids=ids) for ids in ([1, 5, 11], [1, 19, 8])]
    with vllm_runner(
        str(model_dir),
        skip_tokenizer_init=True,
        dtype="float16",
        max_model_len=64,
        gpu_memory_utilization=0.1,
        enable_lora=True,
        max_loras=1,
        max_cpu_loras=1,
        max_lora_rank=16,
        max_num_seqs=2,
        max_num_batched_tokens=64,
        enable_prefix_caching=False,
        compilation_config={"cudagraph_capture_sizes": [1, 2]},
        worker_extension_cls=f"{__name__}.SlotUpdateExtension",
    ) as runner:
        llm = runner.get_llm()

        def generate(lora=None):
            outputs = llm.generate(prompts, params, lora_request=lora, use_tqdm=False)
            return [
                (
                    tuple(candidate.token_ids),
                    tuple(
                        scores[token].logprob
                        for token, scores in zip(
                            candidate.token_ids, candidate.logprobs, strict=True
                        )
                    ),
                )
                for output in outputs
                for candidate in output.outputs
            ]

        base, initial = generate(), generate(request)
        assert initial != base, "The loaded adapter must affect the forward"
        assert llm.llm_engine.pin_lora(1)
        addresses = llm.collective_rpc("prepare_moe_b", args=(1,))
        assert addresses and addresses[0]
        for zero in (True, False, True, False):
            current = llm.collective_rpc("update_moe_b", args=(1, zero))
            assert current == addresses
            actual, expected = generate(request), base if zero else initial
            for (tokens, scores), (ref_tokens, ref_scores) in zip(
                actual, expected, strict=True
            ):
                assert tokens == ref_tokens
                torch.testing.assert_close(scores, ref_scores, atol=1e-5, rtol=1e-5)
