# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt in to valid UTF-8 generation with a ByteLevel BPE tokenizer.

Register UTF8LogitsProcessor with LLM and pass extra_args={"utf8": True}
in SamplingParams. Run with --spec-decode to enable n-gram speculation.
"""

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
from transformers.convert_slow_tokenizer import bytes_to_unicode

from vllm.sampling_params import SamplingParams
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.tokenizers import TokenizerLike

_INVALID = 8
_BYTE_DECODER = {c: b for b, c in bytes_to_unicode().items()}


def _token_bytes(token: str) -> bytes:
    try:
        return bytes(_BYTE_DECODER[c] for c in token)
    except KeyError:
        # ByteLevel decodes out-of-alphabet added tokens literally.
        return token.encode()


def _build_tables(tokenizer: "TokenizerLike", vocab_size: int):
    """Build [state, token] suffix transitions and minimum completion costs."""
    from tokenizers.decoders import ByteLevel
    from tokenizers.models import BPE

    backend = getattr(tokenizer, "backend_tokenizer", None)
    if (
        not isinstance(getattr(backend, "decoder", None), ByteLevel)
        or not isinstance(backend.model, BPE)
        or backend.model.byte_fallback
    ):
        raise ValueError("Expected a ByteLevel BPE tokenizer without byte fallback")

    # States 0..3 count ordinary continuations. E0, ED, F0 and F4 restrict
    # the first continuation to exclude overlong forms, surrogates and > U+10FFFF.
    step = np.full((_INVALID + 1, 256), _INVALID, dtype=np.int32)
    step[0, :0x80] = 0
    step[0, 0xC2:0xE0] = 1
    step[0, 0xE0:0xF0] = 2
    step[0, 0xF0:0xF5] = 3
    step[0, [0xE0, 0xED, 0xF0, 0xF4]] = [4, 5, 6, 7]
    step[1:4, 0x80:0xC0] = [[0], [1], [2]]
    step[4, 0xA0:0xC0] = 1
    step[5, 0x80:0xA0] = 1
    step[6, 0x90:0xC0] = 2
    step[7, 0x80:0x90] = 2

    special = set(tokenizer.all_special_ids)
    vocab = backend.get_vocab()
    if not all(
        c in vocab and vocab[c] < vocab_size and vocab[c] not in special
        for c in _BYTE_DECODER
    ):
        raise ValueError("ByteLevel BPE requires all 256 byte tokens")

    # Padded logits and tokens with no byte representation stay invalid.
    transitions = np.full((_INVALID + 1, vocab_size), _INVALID, dtype=np.int8)
    initial = np.arange(_INVALID)
    for token, token_id in vocab.items():
        if token_id >= vocab_size or not token:
            continue
        if token_id in special:
            transitions[0, token_id] = 0  # EOS and other control tokens
            continue
        states = initial
        for byte in _token_bytes(token):
            states = step[states, byte]
        transitions[:_INVALID, token_id] = states

    # Shortest path to a boundary in tokens, not bytes. With all byte tokens
    # present, every valid prefix can be completed in at most three steps.
    cost = np.full(_INVALID + 1, 4, dtype=np.int8)
    cost[0] = 0
    for _ in range(3):
        cost = np.minimum(cost, 1 + cost[transitions].min(axis=1))
    cost[_INVALID] = -1
    needed = cost[transitions]

    # A suffix can start mid-character. A token of just continuations can
    # end at state 0. Otherwise all valid paths agree after the first lead.
    transitions[0] = transitions.min(axis=0)
    needed[_INVALID] = 0  # Leave rows after an impossible draft untouched.
    return transitions, needed


@triton.jit
def _mask_utf8(
    logits,
    stride,
    slots,
    local_pos,
    input_ids,
    history,
    history_stride,
    prompt_lens,
    total_lens,
    limits,
    transitions,
    needed,
    VOCAB: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + row).to(tl.int64)
    limit = tl.load(limits + slot)
    if limit == 0:
        return

    prompt = tl.load(prompt_lens + slot)
    committed = tl.load(total_lens + slot) - prompt
    drafts = tl.load(local_pos + row)
    length = committed + drafts
    remaining = limit - length
    if remaining <= 0:
        return

    # A pending character spans at most three bytes, hence at most three
    # nonempty tokens. Reconstruct it independently for each verification row.
    state = 0
    for i in range(tl.maximum(0, length - 3), length):
        if i < committed:
            token = tl.load(history + slot * history_stride + prompt + i)
        else:
            # Input 0 repeats the last committed token. Draft 0 is at input 1.
            token = tl.load(input_ids + row - length + i + 1)
        state = tl.load(
            transitions + state * VOCAB + token,
            mask=(token >= 0) & (token < VOCAB),
            other=0,
        ).to(tl.int32)

    ids = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    cost = tl.load(needed + state * VOCAB + ids, mask=ids < VOCAB, other=0)
    reject = (cost < 0) | (cost >= remaining)
    tl.store(logits + row * stride + ids, -float("inf"), mask=(ids < VOCAB) & reject)


class UTF8LogitsProcessor(LogitsProcessor):
    def __init__(self, vllm_config: "VllmConfig", req_states: LogitsProcRequestState):
        from vllm.tokenizers import cached_tokenizer_from_config

        model = vllm_config.model_config
        tokenizer = cached_tokenizer_from_config(model)
        if tokenizer is None or model.masked_token_ids:
            raise ValueError(
                "UTF-8 masking requires an initialized, unmasked tokenizer"
            )
        self.req_states = req_states
        self.special = set(tokenizer.all_special_ids)
        self.limits = UvaBackedTensor(req_states.max_num_reqs, dtype=torch.int32)
        self.transitions, self.needed = (
            torch.from_numpy(table).to(req_states.device)
            for table in _build_tables(tokenizer, req_states.vocab_size)
        )

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        if not isinstance((sampling_params.extra_args or {}).get("utf8", False), bool):
            raise ValueError("utf8 must be a boolean")

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        params = sampling_params
        self.limits.np[req_idx] = 0
        if not (params.extra_args or {}).get("utf8"):
            return False
        # Other constraints can remove every legal continuation or force a stop.
        if (
            params.structured_outputs is not None
            or params.allowed_token_ids
            or params.bad_words
            or not all(map(math.isfinite, (params.logit_bias or {}).values()))
            or params.thinking_token_budget is not None
            or params.stop
            or not params.all_stop_token_ids.issubset(self.special)
        ):
            return False
        capacity = self.req_states.all_token_ids.gpu.shape[1]
        budget = capacity - int(self.req_states.prompt_len.np[req_idx])
        self.limits.np[req_idx] = min(params.max_tokens or budget, budget)
        return True

    def apply_staged_writes(self) -> None:
        self.limits.copy_to_uva()

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        if not self.limits.np[ctx.idx_mapping_np].any():
            return logits

        req = self.req_states
        history = req.all_token_ids.gpu
        block = 1024
        _mask_utf8[(logits.shape[0], triton.cdiv(req.vocab_size, block))](
            logits,
            logits.stride(0),
            ctx.expanded_idx_mapping,
            ctx.expanded_local_pos,
            ctx.input_ids,
            history,
            history.stride(0),
            req.prompt_len.gpu,
            req.total_len.gpu,
            self.limits.gpu,
            self.transitions,
            self.needed,
            req.vocab_size,
            block,
        )
        return logits


def main():
    import argparse

    from vllm import LLM

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--spec-decode", action="store_true")
    args = parser.parse_args()
    spec = {"method": "ngram_gpu", "num_speculative_tokens": 3}
    llm = LLM(
        model=args.model,
        logits_processors=[UTF8LogitsProcessor],
        speculative_config=spec if args.spec_decode else None,
        max_model_len=256,
        enforce_eager=True,
    )
    prompts = ["箱🫠" * 8] * 2
    params = [
        SamplingParams(temperature=0, max_tokens=3),
        SamplingParams(temperature=0, max_tokens=3, extra_args={"utf8": True}),
    ]
    tokenizer = llm.get_tokenizer()
    for label, output in zip(("Default", "UTF-8"), llm.generate(prompts, params)):
        completion = output.outputs[0]
        tokens = tokenizer.convert_ids_to_tokens(completion.token_ids)
        raw = b"".join(map(_token_bytes, tokens))
        print(f"{label} {completion.text!r} {raw.hex(' ')}")


if __name__ == "__main__":
    main()
