# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DMTP: the T1 residual, the selector walk and the native MTP row layout.

The native MTP layer itself is vLLM's Qwen3.5 MTP predictor, and its KV cache
is a regular draft KV cache layer; both are covered by their own tests and by
tests/v1/e2e/spec_decode/test_dmtp.py.
"""

import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import Qwen3Config

from vllm.model_executor.models.qwen3_dmtp import MTPT1Residual
from vllm.model_executor.models.qwen4_dmtp import Qwen4T1Residual
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import CandidateSampler
from vllm.v1.worker.gpu.spec_decode.dmtp.native_mtp import NativeMTP, _native_weights
from vllm.v1.worker.gpu.spec_decode.dmtp.speculator import greedy_selector_walk
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

HIDDEN = 256
VOCAB = 1000


def test_t1_residual_matches_checkpoint_reference():
    """Matches `mtp_t1_residual.py`, the SiLU residual of Qwen3.6-27B-DMTP."""
    torch.manual_seed(0)
    residual = MTPT1Residual(HIDDEN, 16, 1e-6, torch.float32, activation="silu")
    torch.nn.init.normal_(residual.down.weight, std=0.1)
    torch.nn.init.normal_(residual.up.weight, std=0.1)
    hidden = torch.randn(3, HIDDEN)

    normalized = hidden * hidden.square().mean(-1, keepdim=True).add(1e-6).rsqrt()
    expected = F.linear(
        F.silu(F.linear(normalized, residual.down.weight)), residual.up.weight
    )
    with torch.no_grad():
        torch.testing.assert_close(residual(hidden), expected)


def test_low_rank_linear_residual_matches_checkpoint_reference():
    """Matches `mtp_t1_lowrank_linear_residual.py` of Qwen3.8-27B-DMTP, whose
    residual has no activation between the two projections."""
    torch.manual_seed(0)
    residual = MTPT1Residual(HIDDEN, 16, 1e-6, torch.float32, activation="none")
    torch.nn.init.normal_(residual.down.weight, std=0.1)
    torch.nn.init.normal_(residual.up.weight, std=0.1)
    hidden = torch.randn(3, HIDDEN)

    normalized = hidden * hidden.square().mean(-1, keepdim=True).add(1e-6).rsqrt()
    expected = F.linear(F.linear(normalized, residual.down.weight), residual.up.weight)
    with torch.no_grad():
        torch.testing.assert_close(residual(hidden), expected)


def test_t1_residual_rejects_unknown_activation():
    with pytest.raises(ValueError, match="activation"):
        MTPT1Residual(HIDDEN, 16, 1e-6, torch.float32, activation="gelu")


def test_qwen4_t1_residual_preserves_learned_rmsnorm_gain():
    config = Qwen3Config(
        hidden_size=HIDDEN,
        dflash_config={"mtp_t1_residual_rank": 16, "mtp_t1_residual_eps": 1e-6},
    )
    residual = Qwen4T1Residual(config, torch.float32)
    torch.manual_seed(0)
    with torch.no_grad():
        residual.norm.weight.uniform_(0.5, 1.5)
        hidden = torch.randn(3, HIDDEN)
        normed = hidden * hidden.square().mean(-1, keepdim=True).add(1e-6).rsqrt()
        expected = F.linear(
            F.linear(normed * residual.norm.weight, residual.down_proj.weight),
            residual.proj.weight,
        )
        torch.testing.assert_close(residual(hidden), expected)


def test_greedy_selector_walk_follows_winning_edges():
    torch.manual_seed(0)
    num_reqs, num_steps, top_k = 4, 6, 5
    candidate_ids = torch.randint(0, VOCAB, (num_reqs, num_steps, top_k))
    scores = torch.randn(num_reqs, num_steps, top_k, top_k)

    tokens = greedy_selector_walk(candidate_ids, scores)

    for req in range(num_reqs):
        previous = 0
        for step in range(num_steps):
            previous = int(scores[req, step, previous].argmax())
            assert tokens[req, step] == candidate_ids[req, step, previous]


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_qwen4_greedy_selector_writes_only_suffix():
    candidate_ids = torch.randint(0, VOCAB, (3, 6, 16), device="cuda")
    scores = torch.randn(3, 6, 16, 16, device="cuda")
    # Exercise the argmax tie and the non-contiguous destination view.
    scores[0, 0, 0].fill_(0)
    expected = greedy_selector_walk(candidate_ids.cpu(), scores.cpu())
    draft = torch.full((3, 7), -1, dtype=torch.int64, device="cuda")
    greedy_selector_walk(candidate_ids, scores, draft[:, 1:])
    assert torch.all(draft[:, 0] == -1)
    torch.testing.assert_close(draft[:, 1:].cpu(), expected)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_qwen4_probabilistic_t1_replay_preserves_conditioned_token():
    num_reqs, steps, top_k = 3, 7, 4
    device = torch.device("cuda")
    candidate_ids = torch.arange(top_k, device=device).expand(num_reqs, steps, -1)
    scores = torch.randn(num_reqs, steps, top_k, top_k, device=device)
    scores[:, 0] = scores[:, 0, :1].clone().expand(-1, top_k, -1)
    positions = torch.arange(12, 12 + steps, device=device).expand(num_reqs, -1)
    request_slots = torch.arange(num_reqs, device=device).view(-1, 1).expand(-1, steps)
    temperatures = torch.tensor([0.0, 0.7, 1.2], device=device)
    seeds = torch.arange(42, 42 + num_reqs, dtype=torch.int64, device=device)
    cache = DraftLogitsCache(
        num_reqs, steps, VOCAB, dtype=torch.float32, fill=-float("inf"), device=device
    )
    t1 = torch.empty((num_reqs, 1), dtype=torch.int64, device=device)
    CandidateSampler(num_reqs, 1, top_k, device).sample(
        candidate_ids[:, :1],
        scores[:, :1],
        num_reqs,
        positions[:, 0].contiguous(),
        request_slots[:, 0].contiguous(),
        temperatures,
        seeds,
        t1,
        cache,
        False,
        cache_logits=False,
    )
    assert torch.isneginf(cache.values).all()
    tokens = torch.empty((num_reqs, steps), dtype=torch.int64, device=device)
    CandidateSampler(num_reqs, steps, top_k, device).sample(
        candidate_ids,
        scores,
        num_reqs,
        positions.contiguous(),
        request_slots.contiguous(),
        temperatures,
        seeds,
        tokens,
        cache,
        False,
    )
    torch.testing.assert_close(tokens[:, :1], t1)
    torch.testing.assert_close(cache.values[:, 0, :top_k], scores[:, 0, 0])


def _native_rows(
    max_num_reqs=6, max_num_tokens=64, hc_count=1, device="cpu"
) -> NativeMTP:
    # prepare() only touches the row buffers, so any module stands in for the
    # predictor.
    model = torch.nn.Linear(1, 1, bias=False, dtype=torch.bfloat16, device=device)
    model.config = SimpleNamespace(hidden_size=HIDDEN)
    model.hc_count = hc_count
    return NativeMTP(model, {"native.attn"}, max_num_reqs, max_num_tokens)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not current_platform.is_cuda(), reason="CUDA required"
            ),
        ),
    ],
)
def test_native_prepare_pairs_rows_with_successors(device):
    """Row i pairs with token i + 1 and has RoPE position i + 1; the last
    accepted row takes the verifier's token (the next prompt token mid
    prefill), and every row keeps the target hidden at its own position."""
    native = _native_rows(device=device)
    # Request 0 (slot 3): a verify block at positions 10..17, 3 rows accepted.
    # Request 1 (slot 0): a chunked-prefill chunk at positions 0..4.
    input_ids = torch.tensor(
        [100, 101, 102, 103, 104, 105, 106, 107, 200, 201, 202, 203, 204],
        device=device,
    )
    positions = torch.tensor(list(range(10, 18)) + list(range(5)), device=device)
    hidden = torch.randn(13, HIDDEN, dtype=torch.bfloat16, device=device)
    last_sampled = torch.zeros(6, dtype=torch.int64, device=device)
    last_sampled[3] = 999
    next_prefill = torch.zeros(6, dtype=torch.int64, device=device)
    next_prefill[0] = 205

    native.prepare(
        input_ids,
        positions,
        hidden,
        query_start_loc=torch.tensor([0, 8, 13], dtype=torch.int32, device=device),
        idx_mapping=torch.tensor([3, 0], device=device),
        num_reqs=2,
        num_tokens=13,
        num_sampled=torch.tensor([3, 0], device=device),
        num_rejected=torch.tensor([5, 0], device=device),
        last_sampled=last_sampled,
        next_prefill_tokens=next_prefill,
    )

    ids = native.input_ids[:13].tolist()
    assert ids[:3] == [101, 102, 999]
    # Rejected rows still run (their KV is rewritten next round) and pair
    # with the next target row.
    assert ids[3:8] == [104, 105, 106, 107, 107]
    assert ids[8:13] == [201, 202, 203, 204, 205]
    assert native.positions[:13].tolist() == [p + 1 for p in positions.tolist()]
    torch.testing.assert_close(native.hidden[:13], hidden)
    assert native.last_indices[:2].tolist() == [2, 12]


def test_qwen4_native_rows_keep_full_hc_streams_and_target_positions():
    native = _native_rows(hc_count=4)
    hidden = torch.randn(3, 4 * HIDDEN, dtype=torch.bfloat16)
    native.prepare(
        torch.tensor([11, 12, 13]),
        torch.tensor([7, 8, 9]),
        hidden,
        torch.tensor([0, 3]),
        torch.tensor([0]),
        1,
        3,
        torch.tensor([2]),
        torch.tensor([1]),
        torch.tensor([99]),
        torch.tensor([0]),
    )
    torch.testing.assert_close(native.hidden[:3], hidden)
    assert native.positions[:3].tolist() == [7, 8, 9]
    assert native.input_ids[:2].tolist() == [12, 99]
    assert native.last_indices[0].item() == 1


def test_native_weights_reads_only_mtp_tensors(tmp_path):
    shards = {
        "model-00001.safetensors": {
            "model.language_model.embed_tokens.weight": torch.zeros(4, 2),
            "mtp.fc.weight": torch.ones(2, 4),
        },
        "model-00002.safetensors": {
            "model.language_model.mtp.layers.0.self_attn.q_proj.weight": torch.full(
                (2, 2), 2.0
            ),
            "model.language_model.norm.weight": torch.zeros(2),
        },
        "model-00003.safetensors": {"lm_head.weight": torch.zeros(4, 2)},
    }
    weight_map = {}
    for shard, tensors in shards.items():
        save_file(tensors, str(tmp_path / shard))
        weight_map.update(dict.fromkeys(tensors, shard))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(model=str(tmp_path)))

    weights = dict(_native_weights(vllm_config))

    assert sorted(weights) == ["fc.weight", "layers.0.self_attn.q_proj.weight"]
    torch.testing.assert_close(weights["fc.weight"], torch.ones(2, 4))


def test_native_weights_requires_mtp_tensors(tmp_path):
    save_file({"lm_head.weight": torch.zeros(4, 2)}, str(tmp_path / "a.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"lm_head.weight": "a.safetensors"}})
    )
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(model=str(tmp_path)))
    with pytest.raises(ValueError, match="no native MTP"):
        list(_native_weights(vllm_config))
