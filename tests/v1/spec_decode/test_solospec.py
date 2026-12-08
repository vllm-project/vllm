# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from types import SimpleNamespace

import pytest
import safetensors.torch
import torch
from transformers import NemotronHConfig, Qwen3Config

from tests.v1.attention.utils import create_vllm_config
from vllm.config import SpeculativeConfig
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import KVCacheSpecKind
from vllm.v1.worker.gpu.spec_decode.solospec.carry import SoloSpecCarry, blend_carry
from vllm.v1.worker.gpu.spec_decode.solospec.config import (
    SETTINGS_FILE,
    SoloSpecSettings,
    SoloSpecSpeculatorConfig,
    load_settings,
    unmet_requirements,
)

MASK = 3


def _top_k_reference(logits, mask_token_id, top_k):
    """torch.topk of each row, with a softmax that leaves out the mask token.
    A row whose only candidate is the mask stays a mask row."""
    values, token_ids = torch.topk(logits.float(), top_k, dim=-1)
    is_mask = token_ids == mask_token_id
    probs = torch.softmax(values.masked_fill(is_mask, float("-inf")), dim=-1)
    probs = torch.where(is_mask.all(dim=-1, keepdim=True), is_mask.float(), probs)
    return token_ids, probs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("top_k", "vocab_size"),
    [(1, Qwen3Config().vocab_size), (8, NemotronHConfig().vocab_size)],
)
@torch.no_grad()
def test_row_top_k_matches_torch_without_the_mask_token(top_k, vocab_size):
    """The carry takes each row's top k as torch.topk does, and leaves the
    mask token out of the softmax. In a row whose best token is the mask, far
    above the others, the other tokens' weights still sum to one."""
    # FP32, so that the top k has no ties, whose order torch.topk leaves open.
    logits = torch.randn(5, vocab_size, device="cuda")
    logits[1, MASK] = 30.0
    carry = SoloSpecCarry(top_k, MASK, True, 5, 0, 5, logits.device)

    carry.observe(logits)

    token_ids, probs = carry.token_ids, carry.probs
    ref_ids, ref_probs = _top_k_reference(logits, MASK, top_k)
    torch.testing.assert_close(token_ids, ref_ids)
    torch.testing.assert_close(probs, ref_probs, atol=1e-5, rtol=1e-5)
    # With top_k=1, row 1 has only the mask and stays a mask row (weight 1).
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(5, device="cuda"))

    # A row whose only finite logit is the mask is a mask row for every top_k.
    logits[2] = float("-inf")
    logits[2, MASK] = 0.0
    carry.observe(logits)
    assert (carry.token_ids[2] == MASK).all()
    assert carry.probs[2].tolist() == [1.0] + [0.0] * (top_k - 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("carry_last_verify_row", [True, False])
@torch.no_grad()
def test_carry_reads_the_verifier_rows_past_the_last_accepted_one(
    carry_last_verify_row,
):
    """Three requests: request 0 verified 3 drafts and rejected 2, request 1
    rejected none, request 2 was the last chunk of a prefill (one logits row).
    Draft rows 1 and 2 of request 0 carry its last two logits rows; without
    carry_last_verify_row only draft row 1 does. Nothing else carries."""
    num_steps, top_k = 3, 4
    cu_num_logits = torch.tensor([0, 4, 8, 9], dtype=torch.int32, device="cuda")
    num_rejected = torch.tensor([2, 0, 0], dtype=torch.int32, device="cuda")
    logits = torch.randn(9, NemotronHConfig().vocab_size, device="cuda")
    original = logits.clone()
    carry = SoloSpecCarry(top_k, MASK, carry_last_verify_row, 3, num_steps, 9, "cuda")

    carry.observe(logits)
    # The sampler's token masks change the logits in place after the carry.
    logits.fill_(float("-inf"))
    token_ids, probs, is_carry = carry.block_rows(cu_num_logits[1:], num_rejected)

    num_carried = 2 if carry_last_verify_row else 1
    expected = torch.zeros(3, num_steps, dtype=torch.bool)
    expected[0, :num_carried] = True
    assert torch.equal(is_carry.cpu(), expected)
    ref_ids, ref_probs = _top_k_reference(original[2:4], MASK, top_k)
    torch.testing.assert_close(token_ids[0, :2], ref_ids)
    torch.testing.assert_close(probs[0, :2], ref_probs, atol=1e-5, rtol=1e-5)
    # Every draft row, carried or not, reads the top k of its clamped row.
    steps = torch.arange(num_steps, device="cuda")
    rows = ((cu_num_logits[1:] - num_rejected)[:, None] + steps).clamp(0, 8)
    assert torch.equal(token_ids, carry.token_ids[rows])
    assert torch.equal(probs, carry.probs[rows])


def test_blend_replaces_the_carry_rows_only():
    """A carry row becomes the probability-weighted embedding of its tokens;
    the pending token's row and the mask rows keep their embeddings."""
    embedding = torch.nn.Embedding(5, 2)
    block = torch.randn(1, 3, 2)
    original = block.clone()
    carried = torch.softmax(torch.tensor([2.0, 1.0]), dim=-1)
    token_ids = torch.tensor([[MASK, 1, 2]]).expand(1, 2, 3)
    probs = torch.cat([torch.zeros(1), carried])[None].expand(1, 2, 3)

    with torch.no_grad():
        blend_carry(block, embedding, token_ids, probs, torch.tensor([[True, False]]))

    expected = carried[0] * embedding.weight[1] + carried[1] * embedding.weight[2]
    torch.testing.assert_close(block[0, 1], expected)
    torch.testing.assert_close(block[0, [0, 2]], original[0, [0, 2]])


def test_adapter_settings_keep_keys_of_other_draft_paths(tmp_path):
    """The settings file of an adapter tuned for shared draft routing loads,
    and keeps the keys that SoloSpec does not use, so that the speculator can
    name them when it ignores them."""
    (tmp_path / SETTINGS_FILE).write_text(
        json.dumps(
            {
                "mask_token_id": 18,
                "carry_last_verify_row": False,
                "moe_routing": "shared",
                "moe_shared_weight_power": 0.8,
            }
        )
    )
    settings = load_settings(str(tmp_path))
    assert settings.mask_token_id == 18
    assert settings.carry_top_k == 8
    assert not settings.carry_last_verify_row
    assert settings.model_extra == {
        "moe_routing": "shared",
        "moe_shared_weight_power": 0.8,
    }
    with pytest.raises(ValueError, match=SETTINGS_FILE):
        load_settings(str(tmp_path / "missing"))


def test_hash_factors_follow_the_adapter_factors_and_scale(tmp_path):
    """The compile hash changes with the names and shapes of the adapter's
    LoRA factors, which give the adapted layers and their ranks, and with the
    scale settings of its PEFT config. It does not change with the PEFT keys
    that the draft model does not read."""
    peft = {"r": 8, "lora_alpha": 16, "target_modules": ".*"}
    shapes = {"a.lora_A.weight": (8, 4), "a.lora_B.weight": (4, 8)}
    cases: list[tuple[dict, dict]] = [
        ({}, {}),
        ({"lora_alpha": 32}, {}),
        ({"alpha_pattern": {"a": 4}}, {}),
        ({"use_rslora": True}, {}),
        ({}, {"a.lora_A.weight": (2, 4), "a.lora_B.weight": (4, 2)}),
        ({}, {"b.lora_A.weight": (8, 4), "b.lora_B.weight": (4, 8)}),
        ({"target_modules": ["a"], "layers_to_transform": [0]}, {}),
    ]
    factors = []
    for i, (peft_change, shape_change) in enumerate(cases):
        folder = tmp_path / str(i)
        folder.mkdir()
        (folder / SETTINGS_FILE).write_text(json.dumps({"mask_token_id": MASK}))
        (folder / "adapter_config.json").write_text(json.dumps(peft | peft_change))
        tensors = {name: torch.zeros(s) for name, s in (shape_change or shapes).items()}
        safetensors.torch.save_file(tensors, folder / "adapter_model.safetensors")
        spec = SimpleNamespace(speculator_options={"adapter_path": str(folder)})
        factors.append(json.dumps(SoloSpecSpeculatorConfig(spec).hash_factors()))
    assert len(set(factors[:-1])) == len(cases) - 1
    assert factors[-1] == factors[0]


@pytest.mark.parametrize(
    ("backend", "refused"),
    [(AttentionBackendEnum.FLASH_ATTN, True), (AttentionBackendEnum.FLASHINFER, False)],
)
def test_full_attention_backend_of_its_kind_must_be_flashinfer(backend, refused):
    """A backend selected for the full-attention kind is the backend of the
    layers that the draft pass runs: SoloSpec refuses one that is not
    FlashInfer, which the model would otherwise replace without a word."""
    config = create_vllm_config()
    config.speculative_config = SpeculativeConfig(
        method="ngram", num_speculative_tokens=3
    )
    config.attention_config.backend_per_kind = {KVCacheSpecKind.FULL_ATTENTION: backend}
    unmet = unmet_requirements(config, SoloSpecSettings(mask_token_id=MASK))
    assert ("the FlashInfer attention backend" in unmet) == refused


def test_block_size_and_cpu_offloading_requirements(monkeypatch):
    """With the adapter's block_size, num_speculative_tokens must be below it.
    CPU weight offloading must use UVA."""
    config = create_vllm_config()
    config.speculative_config = SpeculativeConfig(
        method="ngram", num_speculative_tokens=3
    )
    block = "num_speculative_tokens below the adapter's block_size"
    for block_size, refused in ((None, False), (4, False), (3, True)):
        settings = SoloSpecSettings(mask_token_id=MASK, block_size=block_size)
        unmet = unmet_requirements(config, settings)
        assert any(name.startswith(block) for name in unmet) == refused

    offload = "CPU weight offloading through UVA only"
    config.offload_config.uva.cpu_offload_gb = 1
    monkeypatch.setenv("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", "1")
    assert offload in unmet_requirements(config, SoloSpecSettings(mask_token_id=MASK))
    config.offload_config.uva.cpu_offload_gb = 0
    assert offload not in unmet_requirements(
        config, SoloSpecSettings(mask_token_id=MASK)
    )
