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

from vllm.model_executor.models.qwen3_dmtp import MTPT1Residual
from vllm.v1.worker.gpu.spec_decode.dmtp.native_mtp import NativeMTP, _native_weights
from vllm.v1.worker.gpu.spec_decode.dmtp.speculator import greedy_selector_walk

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


def _native_rows(max_num_reqs=6, max_num_tokens=64) -> NativeMTP:
    # prepare() only touches the row buffers, so any module stands in for the
    # predictor.
    model = torch.nn.Linear(1, 1, bias=False, dtype=torch.bfloat16)
    model.config = SimpleNamespace(hidden_size=HIDDEN)
    return NativeMTP(model, {"native.attn"}, max_num_reqs, max_num_tokens)


def test_native_prepare_pairs_rows_with_successors():
    """Row i pairs with token i + 1 and has RoPE position i + 1; the last
    accepted row takes the verifier's token (the next prompt token mid
    prefill), and every row keeps the target hidden at its own position."""
    native = _native_rows()
    # Request 0 (slot 3): a verify block at positions 10..17, 3 rows accepted.
    # Request 1 (slot 0): a chunked-prefill chunk at positions 0..4.
    input_ids = torch.tensor(
        [100, 101, 102, 103, 104, 105, 106, 107, 200, 201, 202, 203, 204]
    )
    positions = torch.tensor(list(range(10, 18)) + list(range(5)))
    hidden = torch.randn(13, HIDDEN, dtype=torch.bfloat16)
    last_sampled = torch.zeros(6, dtype=torch.int64)
    last_sampled[3] = 999
    next_prefill = torch.zeros(6, dtype=torch.int64)
    next_prefill[0] = 205

    native.prepare(
        input_ids,
        positions,
        hidden,
        query_start_loc=torch.tensor([0, 8, 13], dtype=torch.int32),
        idx_mapping=torch.tensor([3, 0]),
        num_reqs=2,
        num_tokens=13,
        num_sampled=torch.tensor([3, 0]),
        num_rejected=torch.tensor([5, 0]),
        last_sampled=last_sampled,
        next_prefill_tokens=next_prefill,
    )

    ids = native.input_ids[:13].tolist()
    assert ids[:3] == [101, 102, 999]
    # Rejected rows still run (their KV is rewritten next round) and pair
    # with the next target row.
    assert ids[3:8] == [104, 105, 106, 107, 200]
    assert ids[8:13] == [201, 202, 203, 204, 205]
    assert native.positions[:13].tolist() == [p + 1 for p in positions.tolist()]
    torch.testing.assert_close(native.hidden[:13], hidden)
    assert native.last_indices[:2].tolist() == [2, 12]


def test_native_weights_reads_only_mtp_tensors(tmp_path):
    shards = {
        "model-00001.safetensors": {
            "model.language_model.embed_tokens.weight": torch.zeros(4, 2),
            "mtp.fc.weight": torch.ones(2, 4),
        },
        "model-00002.safetensors": {
            "mtp.layers.0.self_attn.q_proj.weight": torch.full((2, 2), 2.0),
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
