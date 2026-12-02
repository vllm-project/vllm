# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DMTP: the T1 residual, the selector walk and the native MTP layer."""

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.models.qwen3_dmtp import MTPT1Residual
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.dmtp.native_mtp import (
    NATIVE_BLOCK_SIZE,
    NativeMTP,
    NativeMTPLayer,
)
from vllm.v1.worker.gpu.spec_decode.dmtp.speculator import greedy_selector_walk

transformers_qwen3_5 = pytest.importorskip(
    "transformers.models.qwen3_5.modeling_qwen3_5"
)
from transformers.models.qwen3_5.configuration_qwen3_5 import (  # noqa: E402
    Qwen3_5TextConfig,
)

requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="paged flash-attn needs CUDA"
)

HIDDEN = 256
VOCAB = 1000


def test_t1_residual_matches_checkpoint_reference():
    """Matches `mtp_t1_residual.py` shipped with the DMTP checkpoint."""
    torch.manual_seed(0)
    residual = MTPT1Residual(HIDDEN, 16, 1e-6, torch.float32)
    torch.nn.init.normal_(residual.down.weight, std=0.1)
    torch.nn.init.normal_(residual.up.weight, std=0.1)
    hidden = torch.randn(3, HIDDEN)

    normalized = hidden * hidden.square().mean(-1, keepdim=True).add(1e-6).rsqrt()
    expected = F.linear(
        F.silu(F.linear(normalized, residual.down.weight)), residual.up.weight
    )
    with torch.no_grad():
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


def _text_config() -> Qwen3_5TextConfig:
    return Qwen3_5TextConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        rms_norm_eps=1e-6,
        layer_types=["full_attention"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 1e7,
            "partial_rotary_factor": 0.25,
        },
    )


def _native_mtp(device, max_num_reqs=6, max_num_tokens=512, seed=0) -> NativeMTP:
    torch.manual_seed(seed)
    with torch.device(device):
        layer = NativeMTPLayer(_text_config(), torch.bfloat16).eval()
    for param in layer.parameters():
        param.data.normal_(0, 0.02 if param.dim() == 1 else 0.05)
    return NativeMTP(layer, max_num_reqs, max_num_tokens, max_model_len=256)


def test_native_prepare_pairs_rows_with_successors():
    """Row i pairs with token i + 1; the last accepted row takes the verifier's
    token, and rejected rows write no KV."""
    native = _native_mtp("cpu")
    stride = native.blocks_per_req * NATIVE_BLOCK_SIZE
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
    assert ids[8:13] == [201, 202, 203, 204, 205]
    assert native.positions[:13].tolist() == [p + 1 for p in positions.tolist()]
    slots = native.slot_mapping[:13].tolist()
    assert slots[:3] == [3 * stride + p for p in (10, 11, 12)]
    assert slots[3:8] == [-1] * 5
    assert slots[8:13] == list(range(5))
    assert native.last_indices[:2].tolist() == [2, 12]
    assert native.seq_lens[:2].tolist() == [18, 5]


def _all_rows(native, num_reqs, num_tokens, max_query_len, embed):
    return native.layer(
        embed(native.input_ids[:num_tokens]),
        native.hidden[:num_tokens],
        native.positions[:num_tokens],
        native.key_cache,
        native.value_cache,
        native.slot_mapping[:num_tokens],
        native.query_start_loc[: num_reqs + 1],
        native.seq_lens[:num_reqs],
        native.block_table[:num_reqs],
        max_query_len,
        native.max_seq_len,
    )


def _dense(native, tokens, hidden, embed, slot=0):
    """One causal pass over a committed sequence: row i = MTP(h_i, x_{i+1})."""
    n = hidden.shape[0]
    device = hidden.device
    zeros = torch.zeros(native.max_num_reqs, dtype=torch.int64, device=device)
    next_prefill = zeros.clone()
    next_prefill[slot] = tokens[n]
    native.prepare(
        tokens[:n],
        torch.arange(n, device=device),
        hidden,
        torch.tensor([0, n], dtype=torch.int32, device=device),
        torch.tensor([slot], device=device),
        1,
        n,
        zeros[:1],
        zeros[:1],
        zeros,
        next_prefill,
    )
    return _all_rows(native, 1, n, n, embed)


@requires_cuda
@torch.inference_mode()
def test_native_incremental_matches_dense():
    """Across chunked prefill, every rejection count 0..7, a request joining
    mid-flight and slot reuse, each round's T1 hidden equals the dense row of
    the committed prefix it stands for."""
    device = torch.device("cuda")
    native = _native_mtp(device)
    dense_native = _native_mtp(device)
    embed = torch.nn.Embedding(VOCAB, HIDDEN, dtype=torch.bfloat16, device=device)
    gen = torch.Generator(device=device).manual_seed(0)

    def new_request(slot, schedule, start):
        length = sum(n if kind == "prefill" else n + 1 for kind, n in schedule) + 8
        return {
            "slot": slot,
            "schedule": list(schedule),
            "start": start,
            "p": 0,
            "tokens": torch.randint(
                0, VOCAB, (length + 1,), device=device, generator=gen
            ),
            "hidden": torch.randn(
                length, HIDDEN, device=device, dtype=torch.bfloat16, generator=gen
            ),
        }

    def prefill(*chunks):
        return [("prefill", n) for n in chunks]

    def verify(*accepted):
        return [("verify", a) for a in accepted]

    requests = [
        new_request(2, prefill(25, 15) + verify(0, 1, 2, 3, 4, 5, 6, 7), 0),
        new_request(0, prefill(9) + verify(7, 6, 5, 4, 3, 2, 1, 0), 0),
        new_request(5, prefill(10, 10, 10) + verify(3, 7, 0, 5), 3),
    ]
    # Takes slot 0 once request 1 finishes.
    reuse = new_request(0, prefill(20) + verify(2, 7), None)
    num_rounds = sum(len(r["schedule"]) for r in requests + [reuse])

    checked = 0
    for round_idx in range(32):
        if reuse["start"] is None and not requests[1]["schedule"]:
            reuse["start"] = round_idx
            requests.append(reuse)
        active = [
            r
            for r in requests
            if r["start"] is not None and r["start"] <= round_idx and r["schedule"]
        ]
        if not active:
            break
        ids, pos, hid, query_start, sampled, rejected, expect = (
            [],
            [],
            [],
            [0],
            [],
            [],
            [],
        )
        last_sampled = torch.zeros(
            native.max_num_reqs, dtype=torch.int64, device=device
        )
        next_prefill = torch.zeros_like(last_sampled)
        for r in active:
            kind, n = r["schedule"].pop(0)
            p, x, h = r["p"], r["tokens"], r["hidden"]
            if kind == "prefill":
                rows = accepted_rows = n
                ids.append(x[p : p + n])
                hid.append(h[p : p + n])
                more_prefill = bool(r["schedule"]) and r["schedule"][0][0] == "prefill"
                sampled.append(0 if more_prefill else 1)
                (next_prefill if more_prefill else last_sampled)[r["slot"]] = x[p + n]
                rejected.append(0)
            else:
                rows, accepted_rows = 8, n + 1
                drafts = torch.randint(0, VOCAB, (7,), device=device, generator=gen)
                drafts[:n] = x[p + 1 : p + 1 + n]
                ids.append(torch.cat((x[p : p + 1], drafts)))
                rejected_hidden = torch.randn(
                    7 - n, HIDDEN, device=device, dtype=torch.bfloat16, generator=gen
                )
                hid.append(torch.cat((h[p : p + n + 1], rejected_hidden)))
                sampled.append(n + 1)
                last_sampled[r["slot"]] = x[p + n + 1]
                rejected.append(7 - n)
            pos.append(torch.arange(p, p + rows, device=device))
            query_start.append(query_start[-1] + rows)
            r["p"] = p + accepted_rows
            expect.append((r, r["p"] - 1))

        num_reqs, num_tokens = len(active), query_start[-1]
        native.prepare(
            torch.cat(ids),
            torch.cat(pos),
            torch.cat(hid),
            torch.tensor(query_start, dtype=torch.int32, device=device),
            torch.tensor([r["slot"] for r in active], device=device),
            num_reqs,
            num_tokens,
            torch.tensor(sampled, device=device),
            torch.tensor(rejected, device=device),
            last_sampled,
            next_prefill,
        )
        max_query_len = max(b - a for a, b in zip(query_start, query_start[1:]))
        t1_hidden = native.forward(num_reqs, num_tokens, max_query_len, embed)

        for i, (r, row) in enumerate(expect):
            dense = _dense(dense_native, r["tokens"], r["hidden"][: row + 1], embed)
            torch.testing.assert_close(t1_hidden[i], dense[row])
            checked += 1

    assert checked == num_rounds


@requires_cuda
@torch.inference_mode()
def test_native_layer_matches_transformers():
    """Gated attention, zero-centered norms and partial NeoX RoPE agree with
    the transformers Qwen3.5 decoder layer."""
    hf = transformers_qwen3_5
    device, dtype = torch.device("cuda"), torch.bfloat16
    config = _text_config()
    config._attn_implementation = "eager"
    native = _native_mtp(device, seed=1)
    layer = native.layer

    reference = hf.Qwen3_5DecoderLayer(config, layer_idx=0).to(device, dtype).eval()
    reference.load_state_dict(
        {
            "self_attn.q_proj.weight": layer.q_proj.weight,
            "self_attn.k_proj.weight": layer.k_proj.weight,
            "self_attn.v_proj.weight": layer.v_proj.weight,
            "self_attn.o_proj.weight": layer.o_proj.weight,
            "self_attn.q_norm.weight": layer.q_norm,
            "self_attn.k_norm.weight": layer.k_norm,
            "mlp.gate_proj.weight": layer.gate_proj.weight,
            "mlp.up_proj.weight": layer.up_proj.weight,
            "mlp.down_proj.weight": layer.down_proj.weight,
            "input_layernorm.weight": layer.input_layernorm,
            "post_attention_layernorm.weight": layer.post_attention_layernorm,
        }
    )

    def norm(x, weight):
        module = hf.Qwen3_5RMSNorm(HIDDEN, 1e-6).to(device, dtype)
        module.weight.data.copy_(weight)
        return module(x)

    n = 37
    embed = torch.nn.Embedding(VOCAB, HIDDEN, dtype=dtype, device=device)
    tokens = torch.randint(0, VOCAB, (n + 1,), device=device)
    hidden = torch.randn(n, HIDDEN, device=device, dtype=dtype)

    actual = _dense(native, tokens, hidden, embed)

    x = layer.fc(
        torch.cat(
            (
                norm(embed(tokens[1:]), layer.pre_fc_norm_embedding),
                norm(hidden, layer.pre_fc_norm_hidden),
            ),
            dim=-1,
        )
    )
    rope = hf.Qwen3_5TextRotaryEmbedding(config).to(device)
    position_embeddings = rope(x[None], torch.arange(1, n + 1, device=device)[None])
    causal = torch.full((n, n), float("-inf"), device=device, dtype=dtype).triu(1)
    out = reference(
        x[None],
        position_embeddings=position_embeddings,
        attention_mask=causal[None, None],
    )
    out = out[0] if isinstance(out, tuple) else out
    expected = norm(out[0], layer.norm)
    # Paged flash-attn and HF eager attention round differently: the default
    # bf16 rtol (~2 ulp), plus one ulp at the output's scale for near-zeros.
    atol = torch.finfo(dtype).eps * expected.abs().max().item()
    torch.testing.assert_close(actual, expected, atol=atol, rtol=1.6e-2)
