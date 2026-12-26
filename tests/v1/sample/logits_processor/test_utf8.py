# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Byte-level checks for the MRv2 UTF-8 logits processor example."""

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, decoders, models
from transformers import TokenizersBackend
from transformers.convert_slow_tokenizer import bytes_to_unicode

from examples.features.logits_processor.utf8 import UTF8LogitsProcessor, _build_tables
from tests.config_utils import create_test_vllm_config
from vllm import SamplingParams
from vllm.platforms import current_platform
from vllm.sampling_params import StructuredOutputsParams
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcRequestState,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample
from vllm.v1.worker.gpu.states import RequestState

EOS, PAIR, BOX, CROSSING, REPLACEMENT, PAD = range(256, 262)
VOCAB = PAD + 1
DEVICE = current_platform.device_type


@pytest.fixture
def tokenizer():
    alphabet = bytes_to_unicode()
    vocab = {c: b for b, c in alphabet.items()}
    vocab["<eos>"] = EOS
    for piece in (b"\xae\xb1", "箱".encode(), b"\x80\xf0", "\ufffd".encode()):
        vocab["".join(alphabet[b] for b in piece)] = len(vocab)
    backend = Tokenizer(models.BPE(vocab, []))
    backend.decoder = decoders.ByteLevel()
    return TokenizersBackend(tokenizer_object=backend, eos_token="<eos>")


@pytest.mark.parametrize("text", ["¢", "箱", "📦", "\ufffd"])
def test_split_character_and_eos(tokenizer, text):
    transitions, needed = _build_tables(tokenizer, VOCAB)
    state = 0
    for byte in text.encode():
        assert needed[state, byte] >= 0
        assert (needed[state, EOS] == 0) == (state == 0)
        state = transitions[state, byte]
    assert state == 0
    assert needed[state, REPLACEMENT] == 0
    assert needed[state, PAD] == -1


def test_strict_prefixes_and_completion_cost(tokenizer):
    transitions, needed = _build_tables(tokenizer, VOCAB)
    for lead, illegal, legal in [
        (0xE0, 0x9F, 0xA0),
        (0xED, 0xA0, 0x9F),
        (0xF0, 0x8F, 0x90),
        (0xF4, 0x90, 0x8F),
    ]:
        state = transitions[0, lead]
        assert needed[state, illegal] == -1
        assert needed[state, legal] >= 0
    assert (needed[0, [0x80, 0xC0, 0xC1, 0xF5, 0xFF]] == -1).all()
    assert needed[0, 0xE7] == 1  # One merged token can finish both missing bytes.
    assert needed[0, 0xF0] == 2


def test_requires_byte_level_bpe(tokenizer):
    tokenizer.backend_tokenizer.model.byte_fallback = True
    with pytest.raises(ValueError, match="byte fallback"):
        _build_tables(tokenizer, VOCAB)
    tokenizer.backend_tokenizer.model.byte_fallback = False
    with pytest.raises(ValueError, match="256"):
        _build_tables(tokenizer, 255)
    tokenizer.backend_tokenizer.decoder = decoders.ByteFallback()
    with pytest.raises(ValueError, match="ByteLevel"):
        _build_tables(tokenizer, VOCAB)


def _make_processor(tokenizer, tmp_path, num_drafts=0):
    if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
        pytest.skip("The MRv2 masking kernel requires a GPU")
    tokenizer.save_pretrained(tmp_path)
    config = create_test_vllm_config(
        model_config_kwargs={"tokenizer": str(tmp_path), "skip_tokenizer_init": False}
    )
    requests = RequestState(2, 32, 32, num_drafts, VOCAB, torch.device(DEVICE))
    return requests, UTF8LogitsProcessor(
        config, LogitsProcRequestState.from_request_state(requests)
    )


def _context(requests, slots, inputs):
    counts = [len(tokens) for tokens in inputs]
    local = torch.cat(
        [torch.arange(n, device=DEVICE, dtype=torch.int32) for n in counts]
    )
    expanded = torch.tensor(np.repeat(slots, counts), device=DEVICE, dtype=torch.int32)
    return LogitsContext(
        expanded_idx_mapping=expanded,
        idx_mapping=torch.tensor(slots, device=DEVICE, dtype=torch.int32),
        idx_mapping_np=np.array(slots),
        expanded_local_pos=local,
        input_ids=torch.tensor(sum(inputs, []), device=DEVICE, dtype=torch.int32),
        pos=requests.total_len.gpu[expanded] - 1 + local,
        seq_lens_upper_bound_np=requests.prefill_len.np[slots] + np.array(counts) - 1,
    )


def test_opt_in_and_conflicting_constraints(tokenizer, tmp_path):
    _, proc = _make_processor(tokenizer, tmp_path)
    with pytest.raises(ValueError, match="boolean"):
        proc.validate_params(SamplingParams(extra_args={"utf8": "false"}))
    for kwargs in (
        {"structured_outputs": StructuredOutputsParams(regex="x")},
        {"allowed_token_ids": [0xE7]},
        {"bad_words": ["x"]},
        {"stop_token_ids": [0xE7]},
    ):
        assert not proc.add_request(
            0, SamplingParams(extra_args={"utf8": True}, **kwargs)
        )


def test_budget_mixed_batch_and_slot_reuse(tokenizer, tmp_path):
    requests, proc = _make_processor(tokenizer, tmp_path)
    on = SamplingParams(max_tokens=2, extra_args={"utf8": True})
    requests.add_request("a", 1, [0xE7], 0, 2)
    requests.add_request("b", 1, [0, 0xE7], 0, 2)
    a, b = requests.req_id_to_index.values()
    for slot in (a, b):
        assert proc.add_request(slot, on)
    requests.apply_staged_writes()
    proc.apply_staged_writes()
    ctx = _context(requests, [b, a], [[0xE7], [0xE7]])
    logits = torch.zeros(2, VOCAB, device=DEVICE)
    logits[1, EOS] = -torch.inf
    out = proc.apply(logits, ctx)
    assert out[0, PAIR] == 0
    assert out[0, [0xAE, BOX, EOS]].isneginf().all()
    assert (out[1, [BOX, 0xE7]] == 0).all()  # Ignore the prompt.
    assert out[1, [PAIR, 0xF0, EOS]].isneginf().all()

    requests.remove_request("b")
    requests.add_request("c", 1, [0xED], 0, 2)
    assert requests.req_id_to_index["c"] == b
    assert not proc.add_request(b, SamplingParams())
    requests.apply_staged_writes()
    proc.apply_staged_writes()
    out = proc.apply(logits.zero_(), _context(requests, [a, b], [[0xE7], [0xED]]))
    assert out[0, 0x80].isneginf()
    assert (out[1] == 0).all()


def test_suffix_crosses_token_and_draft_boundaries(tokenizer, tmp_path):
    requests, proc = _make_processor(tokenizer, tmp_path, num_drafts=2)
    # C2 80 completes one character. F0 9F 93 A6 encodes 📦.
    requests.add_request("a", 1, [0, 0xC2, CROSSING], 0, 5)
    requests.add_request("b", 1, [0xED], 0, 1)
    a, b = requests.req_id_to_index.values()
    for slot, limit in [(a, 5), (b, 1)]:
        proc.add_request(
            slot, SamplingParams(max_tokens=limit, extra_args={"utf8": True})
        )
    requests.apply_staged_writes()
    proc.apply_staged_writes()
    ctx = _context(requests, [b, a], [[0xED], [CROSSING, 0x9F, 0x93]])
    out = proc.apply(torch.zeros(4, VOCAB, device=DEVICE), ctx)
    assert out[0, EOS] == 0
    assert out[1, 0x8F].isneginf()
    assert out[1, 0x9F] == 0
    assert out[2, 0x93] == 0
    assert out[3, 0xA6] == 0
    assert out[3, [CROSSING, BOX, EOS]].isneginf().all()


@pytest.mark.parametrize("last_draft", [0xB1, 0xF0])
def test_draft_acceptance_and_rejection(tokenizer, tmp_path, last_draft):
    requests, proc = _make_processor(tokenizer, tmp_path, num_drafts=2)
    requests.add_request("a", 1, [0, 0xE7], 0, 4)
    slot = requests.req_id_to_index["a"]
    proc.add_request(slot, SamplingParams(max_tokens=4, extra_args={"utf8": True}))
    requests.apply_staged_writes()
    proc.apply_staged_writes()
    ctx = _context(requests, [slot], [[0xE7, 0xAE, last_draft]])
    logits = torch.zeros(3, VOCAB, device=DEVICE)
    logits[0, 0xAE] = logits[1, 0xB1] = logits[2, BOX] = 1
    logits[1, 0xF0] = 2
    out = proc.apply(logits, ctx)
    assert out[1, [EOS, BOX, 0xF0]].isneginf().all()
    sampled, count = rejection_sample(
        target_logits=out,
        draft_logits_cache=None,
        draft_sampled=ctx.input_ids,
        cu_num_logits=torch.tensor([0, 3], device=DEVICE, dtype=torch.int32),
        pos=ctx.pos,
        idx_mapping=ctx.idx_mapping,
        expanded_idx_mapping=ctx.expanded_idx_mapping,
        expanded_local_pos=ctx.expanded_local_pos,
        temperature=torch.zeros(2, device=DEVICE),
        seed=torch.zeros(2, device=DEVICE, dtype=torch.int64),
        num_speculative_steps=2,
    )
    committed = sampled[0, : count.item()].tolist()
    assert committed == [0xAE, 0xB1] + ([BOX] if last_draft == 0xB1 else [])
    if last_draft == 0xF0:
        requests.all_token_ids.stage_write(slot, 2, committed)
        requests.total_len.stage_write_elem(slot, 4)
        requests.apply_staged_writes()
        out = proc.apply(logits[:1].zero_(), _context(requests, [slot], [[0xB1]]))
        assert out[0, EOS] == 0
        assert out[0, 0x80].isneginf()
