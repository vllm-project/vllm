# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.config.lora import LoRAConfig
from vllm.lora.layers import LoRAMapping
from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU
from vllm.lora.punica_wrapper.utils import convert_mapping
from vllm.lora.utils import is_in_target_modules
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.platform_utils import is_uva_available


class TestIsInTargetModules:
    """Tests for is_in_target_modules (deployment-time filter)."""

    def test_none_allows_all(self):
        assert is_in_target_modules("model.layers.0.self_attn.o_proj", None)

    def test_suffix_in_target(self):
        assert is_in_target_modules(
            "model.layers.0.self_attn.o_proj", ["o_proj", "q_proj"]
        )

    def test_suffix_not_in_target(self):
        assert not is_in_target_modules(
            "model.layers.0.self_attn.o_proj", ["q_proj", "k_proj"]
        )

    def test_empty_target_modules(self):
        assert not is_in_target_modules("model.layers.0.self_attn.o_proj", [])

    def test_exact_name_match(self):
        assert is_in_target_modules("dense1", ["dense1", "dense2"])

    def test_exact_name_no_match(self):
        assert not is_in_target_modules("dense3", ["dense1", "dense2"])

    def test_packed_parent_matches_child_target_modules(self):
        assert is_in_target_modules(
            "model.layers.0.mlp.gate_up_proj",
            ["gate_proj", "up_proj"],
            {"gate_up_proj": ["gate_proj", "up_proj"]},
        )

    def test_packed_child_matches_parent_target_modules(self):
        assert is_in_target_modules(
            "model.layers.0.mlp.gate_proj",
            ["gate_up_proj"],
            {"gate_up_proj": ["gate_proj", "up_proj"]},
        )

    def test_fused_parent_matches_child_target_modules(self):
        assert is_in_target_modules(
            "model.layers.0.self_attn.fused_qkv_a_proj",
            ["q_a_proj", "kv_a_proj_with_mqa"],
            {"fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"]},
        )


def _reference_convert_mapping(
    mapping: LoRAMapping,
    lora_index_to_id: list[int | None],
    max_loras: int,
) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
    base = [
        lora_index_to_id.index(lid) if lid in lora_index_to_id else -1
        for lid in mapping.index_mapping
    ]
    embeddings = [0 if idx == -1 else idx for idx in base]
    sampler = [
        lora_index_to_id.index(lid) if lid in lora_index_to_id else -1
        for lid in mapping.prompt_mapping
    ]
    num_prompts = len(sampler)
    sampler_padded = [
        i + (max_loras - 1 if idx == -1 else idx) * num_prompts
        for i, idx in enumerate(sampler)
    ]
    indices_len = [len(base), num_prompts, num_prompts, len(base)]
    return base, sampler, sampler_padded, embeddings, indices_len


_CUDA_UVA_AVAILABLE = (
    torch.cuda.is_available()
    and current_platform.is_cuda()
    and is_uva_available()
    and HAS_TRITON
)


class TestConvertMappingAndUvaUpdate:
    """Tests for convert_mapping and LoRAMappingUvaUploader."""

    @pytest.mark.parametrize("max_loras", [1, 4, 8])
    @pytest.mark.parametrize(
        "index_mapping,prompt_mapping,lora_index_to_id",
        [
            ([], [], [1, None, 2]),
            ([1, -1, 2, 0, 1], [1, -1, 2], [None, 1, None, 2]),
            ([5] * 32 + [-1] * 11, [5, -1, 7], [5, 7]),
            ([3, 3, -1, 8], [3, -1], [8, None, 3]),
        ],
    )
    def test_convert_mapping_cpu(
        self,
        max_loras: int,
        index_mapping: list[int],
        prompt_mapping: list[int],
        lora_index_to_id: list[int | None],
    ):
        mapping = LoRAMapping(
            index_mapping=tuple(index_mapping),
            prompt_mapping=tuple(prompt_mapping),
        )
        base, sampler, sampler_padded, embeddings, indices_len = convert_mapping(
            mapping, lora_index_to_id, max_loras, torch.device("cpu")
        )
        ref_base, ref_sampler, ref_padded, ref_emb, ref_len = (
            _reference_convert_mapping(mapping, lora_index_to_id, max_loras)
        )
        assert base.tolist() == ref_base
        assert sampler.tolist() == ref_sampler
        assert sampler_padded.tolist() == ref_padded
        assert embeddings.tolist() == ref_emb
        assert indices_len == ref_len

    def test_unregistered_positive_lora_id_raises_key_error(self):
        mapping = LoRAMapping(
            index_mapping=(1, 99),
            prompt_mapping=(1,),
        )
        with pytest.raises(KeyError):
            convert_mapping(mapping, [None, 1], 2, torch.device("cpu"))

    @pytest.mark.skipif(not _CUDA_UVA_AVAILABLE, reason="CUDA UVA and Triton required")
    @pytest.mark.parametrize(
        "num_tokens,num_prompts,max_loras",
        [
            (0, 0, 4),
            (43, 1, 8),
            (257, 5, 1),
            (4096, 64, 8),
        ],
    )
    def test_punica_uva_matches_convert_mapping(
        self, num_tokens: int, num_prompts: int, max_loras: int
    ):
        device = "cuda:0"
        lora_index_to_id: list[int | None] = [
            None if i % 3 == 1 else (100 + i) for i in range(max_loras)
        ]
        valid_ids = [lid for lid in lora_index_to_id if lid is not None]
        index_mapping = tuple(
            -1 if i % 5 == 0 else valid_ids[i % len(valid_ids)]
            for i in range(num_tokens)
        )
        prompt_mapping = tuple(
            -1 if i % 4 == 0 else valid_ids[i % len(valid_ids)]
            for i in range(num_prompts)
        )
        mapping = LoRAMapping(
            index_mapping=index_mapping,
            prompt_mapping=prompt_mapping,
        )

        wrapper = PunicaWrapperGPU(
            max_num_batched_tokens=max(num_tokens, 64),
            max_batches=max(num_prompts, 8),
            device=device,
            lora_config=LoRAConfig(
                max_loras=max_loras,
                max_lora_rank=16,
                max_cpu_loras=max_loras,
            ),
        )
        assert wrapper._uva_mapping_uploader is not None

        wrapper._update_base_metadata(mapping, lora_index_to_id, max_loras)
        torch.accelerator.synchronize()

        ref_base, ref_sampler, ref_padded, ref_emb, ref_len = convert_mapping(
            mapping, lora_index_to_id, max_loras, torch.device(device)
        )
        assert wrapper.indices_len == ref_len
        assert torch.equal(wrapper._token_lora_indices[:num_tokens], ref_base)
        assert torch.equal(wrapper._embeddings_indices[:num_tokens], ref_emb)
        assert torch.equal(wrapper._sampler_indices[:num_prompts], ref_sampler)
        assert torch.equal(wrapper._sampler_indices_padded[:num_prompts], ref_padded)

    @pytest.mark.skipif(not _CUDA_UVA_AVAILABLE, reason="CUDA UVA and Triton required")
    def test_punica_uva_no_stream_sync_steady_state(self):
        device = torch.device("cuda:0")
        max_loras = 8
        lora_index_to_id: list[int | None] = [10, 20, None, 30, 40, 50, 60, 70]
        wrapper = PunicaWrapperGPU(
            max_num_batched_tokens=512,
            max_batches=16,
            device=device,
            lora_config=LoRAConfig(
                max_loras=max_loras,
                max_lora_rank=16,
                max_cpu_loras=max_loras,
            ),
        )
        m1 = LoRAMapping(
            index_mapping=tuple([10, -1, 30, 70] * 64),
            prompt_mapping=tuple([10, -1, 30, 70]),
        )
        m2 = LoRAMapping(
            index_mapping=tuple([20, 40, -1, 60] * 64),
            prompt_mapping=tuple([20, 40, -1, 60]),
        )

        # Warm up Triton kernel compilation before enabling strict sync checks.
        wrapper._update_base_metadata(m1, lora_index_to_id, max_loras)
        torch.accelerator.synchronize()

        torch.cuda.set_sync_debug_mode("error")
        try:
            wrapper._update_base_metadata(m2, lora_index_to_id, max_loras)
            wrapper._update_base_metadata(m1, lora_index_to_id, max_loras)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.accelerator.synchronize()

    @pytest.mark.skipif(not _CUDA_UVA_AVAILABLE, reason="CUDA UVA and Triton required")
    def test_punica_uva_rapid_slot_reuse_no_race(self):
        device = torch.device("cuda:0")
        max_loras = 8
        num_tokens = 1024
        num_prompts = 16
        num_updates = 12
        lora_index_to_id: list[int | None] = [
            100 + i if i != 3 else None for i in range(max_loras)
        ]
        valid_ids = [lid for lid in lora_index_to_id if lid is not None]
        wrapper = PunicaWrapperGPU(
            max_num_batched_tokens=num_tokens,
            max_batches=num_prompts,
            device=device,
            lora_config=LoRAConfig(
                max_loras=max_loras,
                max_lora_rank=16,
                max_cpu_loras=max_loras,
            ),
        )

        mappings = [
            LoRAMapping(
                index_mapping=tuple(
                    -1
                    if (i + step) % 7 == 0
                    else valid_ids[(i + step) % len(valid_ids)]
                    for i in range(num_tokens)
                ),
                prompt_mapping=tuple(
                    -1
                    if (i + step) % 5 == 0
                    else valid_ids[(i + step) % len(valid_ids)]
                    for i in range(num_prompts)
                ),
            )
            for step in range(num_updates)
        ]

        # Warm up Triton kernel compilation.
        wrapper._update_base_metadata(mappings[0], lora_index_to_id, max_loras)
        torch.accelerator.synchronize()

        out_base = torch.empty(
            (num_updates, num_tokens), dtype=torch.long, device=device
        )
        out_emb = torch.empty(
            (num_updates, num_tokens), dtype=torch.long, device=device
        )
        out_sampler = torch.empty(
            (num_updates, num_prompts), dtype=torch.long, device=device
        )
        out_padded = torch.empty(
            (num_updates, num_prompts), dtype=torch.long, device=device
        )

        for step, mapping in enumerate(mappings):
            wrapper._update_base_metadata(mapping, lora_index_to_id, max_loras)
            out_base[step].copy_(wrapper._token_lora_indices[:num_tokens])
            out_emb[step].copy_(wrapper._embeddings_indices[:num_tokens])
            out_sampler[step].copy_(wrapper._sampler_indices[:num_prompts])
            out_padded[step].copy_(wrapper._sampler_indices_padded[:num_prompts])

        torch.accelerator.synchronize()

        for step, mapping in enumerate(mappings):
            ref_base, ref_sampler, ref_padded, ref_emb, _ = convert_mapping(
                mapping, lora_index_to_id, max_loras, device
            )
            assert torch.equal(out_base[step], ref_base)
            assert torch.equal(out_emb[step], ref_emb)
            assert torch.equal(out_sampler[step], ref_sampler)
            assert torch.equal(out_padded[step], ref_padded)
