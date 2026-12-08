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
from vllm.v1.worker.gpu.spec_decode.solospec.routing import (
    RESERVED_BONUS,
    SharedRouting,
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


def test_adapter_settings_load_with_unknown_keys(tmp_path):
    """The settings file of the Nemotron-3.5-Lightning adapter loads with its
    shared routing settings. Unknown keys are kept, so that the speculator can
    name them when it ignores them."""
    (tmp_path / SETTINGS_FILE).write_text(
        json.dumps(
            {
                "mask_token_id": 18,
                "carry_last_verify_row": False,
                "moe_routing": "shared",
                "moe_shared_reserved": [[1, 2], [0, 2], [2, 1], [3, 1]],
                "moe_shared_weight_power": 0.8,
                "tree_depth": 4,
            }
        )
    )
    settings = load_settings(str(tmp_path))
    assert settings.mask_token_id == 18
    assert settings.carry_top_k == 8
    assert not settings.carry_last_verify_row
    assert settings.moe_routing == "shared" and settings.moe_top_k is None
    assert settings.moe_shared_reserved == ((1, 2), (0, 2), (2, 1), (3, 1))
    assert settings.moe_shared_weight_power == 0.8
    assert settings.model_extra == {"tree_depth": 4}
    with pytest.raises(ValueError, match=SETTINGS_FILE):
        load_settings(str(tmp_path / "missing"))
    # A row weight and the weight power must be finite, a row weight
    # nonnegative.
    for bad in (
        {"moe_shared_row_weights": [1.0, -1.0]},
        {"moe_shared_row_weights": [1.0, float("nan")]},
        {"moe_shared_weight_power": float("inf")},
    ):
        (tmp_path / SETTINGS_FILE).write_text(json.dumps({"mask_token_id": 18, **bad}))
        with pytest.raises(ValueError, match=next(iter(bad))):
            load_settings(str(tmp_path))


# The shared routing of the Nemotron-3.5-Lightning adapter.
RESERVED = ((1, 2), (0, 2), (2, 1), (3, 1))
# The score bias of Nemotron-3.5-Lightning's routers: large, but it spreads
# little within a layer.
BIAS_OFFSET = 50.0


def select_shared_experts_torch(
    # [num_blocks * block_len, num_experts]
    logits: torch.Tensor,
    # [block_len]
    row_weights: torch.Tensor,
    # [num_experts]
    bias: torch.Tensor,
    # [num_pairs, 2] (row, count)
    reserved: torch.Tensor,
    top_k: int,
    weight_power: float,
    out_k: int,
    indices_dtype: torch.dtype,
    # [num_blocks * block_len]
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The shared routing rule (`routing.py`) in torch operations: the
    reference of the kernel."""
    block_len = row_weights.shape[0]
    logits = logits.float().view(-1, block_len, logits.shape[-1])
    probs = logits.sigmoid()
    bias = bias.float()
    score = (probs * row_weights[:, None]).sum(dim=1) + bias
    bonus = torch.zeros_like(score)
    pairs = reserved.tolist()
    # Lowest priority first, so that a higher one replaces it.
    for priority, (row, count) in reversed(list(enumerate(pairs))):
        own = (probs[:, row] + bias).topk(count).indices
        bonus.scatter_(1, own, RESERVED_BONUS * (len(pairs) - priority))
    ids = (score + bonus).topk(top_k).indices[:, None].expand(-1, block_len, -1)
    log_probs = torch.nn.functional.logsigmoid(logits.gather(2, ids))
    weights = torch.softmax(weight_power * log_probs, dim=-1)
    weights, ids = weights.reshape(-1, top_k), ids.reshape(-1, top_k)
    if is_padding is not None:
        weights = weights.masked_fill(is_padding[:, None], 0.0)
        ids = ids.masked_fill(is_padding[:, None], -1)
    weights = torch.nn.functional.pad(weights, (0, out_k - top_k), value=0.0)
    ids = torch.nn.functional.pad(ids, (0, out_k - top_k), value=-1)
    return weights, ids.to(indices_dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_shared_routing_keeps_the_reserved_experts_of_the_first_rows():
    """The first rows of a block decide how many drafts are accepted, so an
    adapter's settings can reserve places in the block's set for their own
    best experts. The set holds them even when the later rows outvote them,
    also with a large score bias. Each row then weights the set by its own
    scores."""
    device = torch.device("cuda")
    routing = SharedRouting(8, device, reserved=RESERVED)
    bias = torch.full((16,), BIAS_OFFSET, device=device)
    logits = torch.full((16, 16), -5.0, device=device)
    logits[:8, 8:] = torch.arange(8.0, 0.0, -1.0, device=device)
    logits[0, 2], logits[0, 3] = 9.0, 9.5
    logits[1, 0], logits[1, 1] = 9.5, 9.0
    logits[2, 8] = logits[3, 9] = 9.0
    # The second block has no preferences of its own.
    logits[8:] = torch.arange(16.0, 0.0, -1.0, device=device)
    is_padding = torch.zeros(16, dtype=torch.bool, device=device)

    weights, ids = routing.select(logits, bias, 6, 8, torch.int64, is_padding)

    assert ids.dtype == torch.int64 and ids.shape == (16, 8)
    # The order of experts with equal scores inside the set is not defined.
    assert ids[:8, :6].sort(dim=-1).values.tolist() == [[0, 1, 2, 3, 8, 9]] * 8
    assert ids[8:, :6].sort(dim=-1).values.tolist() == [[0, 1, 2, 3, 4, 5]] * 8
    # Slots past the set get expert -1 with weight 0.
    assert (ids[:, 6:] == -1).all() and not weights[:, 6:].any()
    torch.testing.assert_close(weights.sum(dim=-1).cpu(), torch.ones(16))
    assert ids[1, weights[1].argmax()] == 0 and ids[0, weights[0].argmax()] == 3

    # Without reserved places, the rows after the first two outvote them.
    plain = SharedRouting(8, device)
    _, ids = plain.select(logits, bias, 6, 6, torch.int64, is_padding)
    assert ids[:8].sort(dim=-1).values.tolist() == [[8, 9, 10, 11, 12, 13]] * 8

    # Equal scores give equal weights, also with a large weight power.
    flat = SharedRouting(8, device, weight_power=100.0)
    logits = torch.zeros(8, 16, device=device)
    weights, _ = flat.select(logits, bias, 6, 6, torch.int64, None)
    torch.testing.assert_close(weights.cpu(), torch.full((8, 6), 1 / 6))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("block_len", "num_experts", "top_k", "out_k", "reserved"),
    [
        # Nemotron-3.5-Lightning's experts and rule, 11 drafts.
        (12, 128, 6, 6, RESERVED),
        # 512 experts, a set of 8 for a kernel that takes 22 experts for each
        # token (the slots past the set get -1), 7 drafts.
        (8, 512, 8, 22, RESERVED),
        # One draft, no reserved places, an expert count that is not a power
        # of two.
        (2, 100, 6, 6, ()),
    ],
)
@torch.no_grad()
def test_shared_routing_kernel_matches_torch(
    block_len, num_experts, top_k, out_k, reserved
):
    """The Triton kernel computes the rule of `select_shared_experts_torch`."""
    torch.manual_seed(0)
    num_rows = 7 * block_len
    # A view at an offset into its buffer, with scores at both limits.
    logits = (2 * torch.randn(num_rows + 1, num_experts)).cuda()[1:]
    logits[:, 3], logits[:, 5] = 30.0, -100.0
    bias = (BIAS_OFFSET + 0.1 * torch.randn(num_experts)).cuda()
    is_padding = torch.zeros(num_rows, dtype=torch.bool, device="cuda")
    is_padding[-block_len:] = True
    routing = SharedRouting(
        block_len, logits.device, reserved=reserved, weight_power=0.8
    )

    weights, ids = routing.select(logits, bias, top_k, out_k, torch.int32, is_padding)

    expected_weights, expected_ids = select_shared_experts_torch(
        logits,
        routing.row_weights,
        bias,
        routing.reserved,
        top_k,
        0.8,
        out_k,
        torch.int32,
        is_padding,
    )
    assert torch.equal(ids, expected_ids)
    assert (ids[-block_len:] == -1).all() and not weights[-block_len:].any()
    blocks = ids[:-block_len].view(-1, block_len, out_k)
    assert (blocks == blocks[:, :1]).all()
    torch.testing.assert_close(weights, expected_weights)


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
