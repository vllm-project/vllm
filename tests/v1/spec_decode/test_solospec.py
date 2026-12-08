# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from types import SimpleNamespace

import pytest
import safetensors.torch
import torch
from transformers import NemotronHConfig, Qwen3Config

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from tests.v1.attention.utils import create_vllm_config
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptMixedPrecisionConfig,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from vllm.model_executor.models.lilicorr import LiLiCorrHead
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import KVCacheSpecKind
from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.solospec.carry import SoloSpecCarry, blend_carry
from vllm.v1.worker.gpu.spec_decode.solospec.config import (
    CORRELATOR_CONFIG_FILE,
    CORRELATOR_WEIGHTS_FILE,
    SETTINGS_FILE,
    SoloSpecSettings,
    SoloSpecSpeculatorConfig,
    load_settings,
    resolve_correlator_dir,
    unmet_correlator_requirements,
    unmet_requirements,
)
from vllm.v1.worker.gpu.spec_decode.solospec.correlator import CorrelatorHead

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


# A correlator for a Nemotron-H target that drafts 3 tokens in blocks of 4,
# with a small head.
CORRELATOR_CONFIG = {
    "block_size": 4,
    "hidden_size": NemotronHConfig().hidden_size,
    "rms_norm_eps": NemotronHConfig().layer_norm_epsilon,
    "lilicorr_hidden_size": 8,
    "lilicorr_candidate_topk": 4,
    "lilicorr_num_layers": 1,
    "lilicorr_num_heads": 2,
    "lilicorr_mlp_ratio": 2.0,
    "lilicorr_factor_dim": 4,
    "lilicorr_vector_eps": 1e-6,
    "lilicorr_logit_scale": 3.0,
}
NUM_STEPS = CORRELATOR_CONFIG["block_size"] - 1


def _eager_config() -> VllmConfig:
    """A config that builds the correlator's head uncompiled."""
    return VllmConfig(compilation_config=CompilationConfig(mode=CompilationMode.NONE))


@pytest.fixture
@override_parallel_groups(SingleRankGroup())
def correlator_folder(tmp_path):
    """A correlator folder with a random head. The tests build heads in
    parallel groups of one rank."""
    with set_current_vllm_config(_eager_config()):
        head = LiLiCorrHead(
            model_hidden_size=CORRELATOR_CONFIG["hidden_size"],
            block_size=CORRELATOR_CONFIG["block_size"],
            rms_norm_eps=CORRELATOR_CONFIG["rms_norm_eps"],
            config=CORRELATOR_CONFIG,
        )
    with torch.no_grad():
        for parameter in head.parameters():
            parameter.normal_(std=0.3)
    (tmp_path / CORRELATOR_CONFIG_FILE).write_text(json.dumps(CORRELATOR_CONFIG))
    safetensors.torch.save_file(
        {f"lilicorr.{name}": value for name, value in head.state_dict().items()},
        tmp_path / CORRELATOR_WEIGHTS_FILE,
    )
    yield tmp_path, head.state_dict()


def _correlator(folder, device="cpu", dtype=torch.bfloat16):
    """The loaded correlator of `folder`, for 4 requests."""
    correlator = CorrelatorHead(
        folder,
        num_steps=NUM_STEPS,
        max_num_reqs=4,
        hidden_size=CORRELATOR_CONFIG["hidden_size"],
        dtype=dtype,
        device=torch.device(device),
    )
    correlator.load(_eager_config())
    return correlator


def test_correlator_folder_must_fit_the_target(correlator_folder):
    """The correlator is a folder inside the adapter folder, also after links
    are resolved. SoloSpec names every requirement that it does not meet: its
    files, an unquantized head for the target's hidden states, and a trained
    block longer than the drafts. Loading refuses a missing or an unknown
    tensor, a tensor of another shape or dtype, and a tensor under two names."""
    folder, weights = correlator_folder
    (folder / "head").mkdir()
    (folder / "outside").symlink_to(folder.parent, target_is_directory=True)
    assert resolve_correlator_dir(str(folder), "head") == (folder / "head").resolve()
    for name in (".", "..", "/head", "outside"):
        with pytest.raises(ValueError, match="not a folder inside it"):
            resolve_correlator_dir(str(folder), name)
    hidden_size = CORRELATOR_CONFIG["hidden_size"]
    assert unmet_correlator_requirements(folder, hidden_size, NUM_STEPS) == []
    (unmet,) = unmet_correlator_requirements(folder / "x", hidden_size, NUM_STEPS)
    assert CORRELATOR_CONFIG_FILE in unmet and CORRELATOR_WEIGHTS_FILE in unmet

    config_file = folder / CORRELATOR_CONFIG_FILE
    quantized = {"quantization_config": {"quant_algo": "NVFP4"}}
    config_file.write_text(json.dumps(CORRELATOR_CONFIG | quantized))
    wide = 2 * hidden_size
    assert unmet_correlator_requirements(folder, wide, NUM_STEPS + 1) == [
        "an unquantized correlator",
        f"a correlator for hidden states of {wide} values, not {hidden_size}",
        f"num_speculative_tokens below the correlator's block_size {NUM_STEPS + 1}",
    ]

    config_file.write_text(json.dumps(CORRELATOR_CONFIG))
    for changed, match in (
        ({k: v for k, v in weights.items() if k != "slot_embedding"}, "slot_embedding"),
        (weights | {"output_norm.bias": torch.zeros(1)}, "output_norm.bias"),
        (weights | {"same_slot_bias": torch.zeros(3)}, "same_slot_bias"),
        (weights | {"same_slot_bias": torch.zeros(2, dtype=torch.int8)}, "same_slot"),
        (weights | {"lilicorr.same_slot_bias": torch.zeros(2)}, "two names"),
    ):
        safetensors.torch.save_file(changed, folder / CORRELATOR_WEIGHTS_FILE)
        with pytest.raises(ValueError, match=match):
            _correlator(folder)


# The correlator reads token embeddings through the target's embedding entry
# point only, so a small vocabulary stands for the target's.
VOCAB_SIZE = 512


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_correlator_scores_the_candidates_from_the_anchors(correlator_folder):
    """Two requests verified 4 rows each. The first rejected one draft, the
    second none, so the anchors are verifier rows 2 and 7. The head scores
    the top-4 candidates of each draft row (the mask token is at -inf in the
    logits) from their embeddings, their log probabilities, the draft rows
    and the anchors."""
    folder, _ = correlator_folder
    with torch.device("cuda"):
        correlator = _correlator(folder, "cuda")
        hidden_size = CORRELATOR_CONFIG["hidden_size"]
        embedding = torch.nn.Embedding(VOCAB_SIZE, hidden_size, dtype=torch.bfloat16)
        verifier_rows = torch.randn(8, hidden_size, dtype=torch.bfloat16)
        correlator.prepare_anchor(
            verifier_rows, torch.tensor([0, 4, 8]), torch.tensor([1, 0]), 2
        )
        assert torch.equal(correlator.anchor_hidden[:2], verifier_rows[[2, 7]])
        assert correlator.anchor_valid.tolist() == [True, True, False, False]

        rows = torch.randn(2 * NUM_STEPS, hidden_size, dtype=torch.bfloat16)
        logits = torch.randn(2 * NUM_STEPS, VOCAB_SIZE)
        logits[:, MASK] = float("-inf")
        candidate_ids, scores = correlator.score(
            rows, *correlator.candidates(logits), 2, embedding
        )

        shape = (2, NUM_STEPS, 4)
        candidates = logits.topk(4).indices.view(shape)
        assert not (candidates == MASK).any()
        assert torch.equal(candidate_ids, candidates)
        expected = correlator.head(
            embedding(candidates),
            compute_token_logprobs(logits, candidates.flatten(0, 1)).view(shape),
            rows.view(2, NUM_STEPS, -1),
            verifier_rows[[2, 7]],
            torch.tensor([True, True]),
        )
    assert torch.equal(scores, expected)


def _nvfp4_embedding(dtype=torch.bfloat16):
    """A token embedding of VOCAB_SIZE rows stored as NVFP4: its weight holds
    packed codes, so only its forward gives embeddings."""
    config = ModelOptMixedPrecisionConfig.from_config(
        {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "kv_cache_quant_algo": None,
                "exclude_modules": [],
                "group_size": 16,
                "quantized_layers": {
                    "model.embed_tokens": {
                        "quant_algo": "W4A16_NVFP4",
                        "group_size": 16,
                    }
                },
            }
        }
    )
    layer = VocabParallelEmbedding(
        VOCAB_SIZE,
        CORRELATOR_CONFIG["hidden_size"],
        params_dtype=dtype,
        quant_config=config,
        prefix="model.embed_tokens",
    )
    for name, value in (
        ("weight", torch.randint(0, 256, layer.weight.shape, dtype=torch.uint8)),
        ("weight_scale", torch.rand(layer.weight_scale.shape).to(torch.float8_e4m3fn)),
        ("weight_scale_2", torch.tensor(0.03)),
    ):
        layer.weight_loader(getattr(layer, name), value)
    with set_default_torch_dtype(dtype):
        layer.quant_method.process_weights_after_loading(layer)
    assert layer.weight.dtype == torch.uint8
    return layer


@pytest.mark.skipif(
    not (current_platform.is_cuda() and hasattr(torch, "float8_e4m3fn")),
    reason="the NVFP4 embedding requires CUDA with float8_e4m3fn",
)
@pytest.mark.parametrize("probabilistic", [False, True])
@torch.no_grad()
def test_correlator_draft_replays_in_a_cuda_graph(correlator_folder, probabilistic):
    """The draft graph captures the candidates, their embeddings from a
    quantized embedding layer (its lookup runs inside the graph), the head and
    the walk. A replay with new logits, draft rows and anchors
    drafts as an eager call does."""
    folder, _ = correlator_folder
    with torch.device("cuda"):
        correlator = _correlator(folder, "cuda")
        hidden_size = CORRELATOR_CONFIG["hidden_size"]
        embedding = _nvfp4_embedding()
        logits = torch.empty(2 * NUM_STEPS, VOCAB_SIZE)
        rows = torch.empty(2 * NUM_STEPS, hidden_size, dtype=torch.bfloat16)
        verifier_rows = torch.empty(8, hidden_size, dtype=torch.bfloat16)
        cache = None
        if probabilistic:
            cache = DraftLogitsCache(
                4,
                NUM_STEPS,
                VOCAB_SIZE,
                dtype=torch.float32,
                fill=-float("inf"),
                device=torch.device("cuda"),
            )
        tokens = torch.zeros(4, NUM_STEPS, dtype=torch.int64)
        query_start_loc, num_rejected = torch.tensor([0, 4, 8]), torch.tensor([1, 0])
        # sample_pos, idx_mapping, temperature, seeds
        buffers = (
            torch.arange(2 * NUM_STEPS) + 10,
            torch.tensor([3, 1]).repeat_interleave(NUM_STEPS),
            torch.ones(4),
            torch.arange(4),
        )

    def refresh():
        """New draft logits (the mask token at -inf), rows and anchors."""
        for tensor in (logits, rows, verifier_rows):
            tensor.normal_()
        logits[:, MASK] = float("-inf")
        correlator.prepare_anchor(verifier_rows, query_start_loc, num_rejected, 2)

    sampler = correlator.sampler
    assert sampler is not None

    def draft():
        candidates = correlator.candidates(logits)
        sampler.sample(
            *correlator.score(rows, *candidates, 2, embedding),
            2,
            *buffers,
            tokens,
            cache,
            False,
        )

    # What a draft of the 2 requests writes; the cache also keeps their last
    # candidates.
    outputs = [tokens, sampler.scores[:2], sampler.cached_candidate_ids]
    outputs += [cache.values] if cache is not None else []
    refresh()
    draft()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        draft()
    refresh()
    before = [t.clone() for t in outputs]
    graph.replay()
    replayed = [t.clone() for t in outputs]
    for tensor, saved in zip(outputs, before):
        tensor.copy_(saved)
    draft()
    for tensor, saved in zip(outputs, replayed):
        assert torch.equal(tensor, saved)
    assert not (tokens[:2] == MASK).any()
    if cache is not None:
        # The proposal covers the 4 candidates of each draft row.
        assert (cache.values[[3, 1]].isfinite().sum(-1) == 4).all()
