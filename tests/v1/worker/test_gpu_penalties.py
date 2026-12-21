# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for input layout handling in the Model Runner V2 penalty kernel."""

import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip(
        "CUDA required for penalty kernel layout tests", allow_module_level=True
    )

from vllm.v1.worker.gpu.sample.penalties import apply_penalties

DEVICE = current_platform.device_type
NUM_TOKENS = 4
VOCAB_SIZE = 1024
NUM_REQS = 2
ARG_ORDER = (
    "logits",
    "expanded_idx_mapping",
    "token_ids",
    "expanded_local_pos",
    "repetition_penalty",
    "frequency_penalty",
    "presence_penalty",
    "prompt_bin_mask",
    "output_bin_counts",
)


def _make_inputs():
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    logits = torch.randn(
        NUM_TOKENS,
        VOCAB_SIZE,
        device=DEVICE,
        dtype=torch.float32,
        generator=generator,
    )
    expanded_idx_mapping = torch.tensor(
        [0, 0, 1, 1], device=DEVICE, dtype=torch.int64
    )
    expanded_local_pos = torch.tensor(
        [0, 1, 0, 1], device=DEVICE, dtype=torch.int64
    )
    token_generator = torch.Generator(device=DEVICE).manual_seed(1)
    token_ids = torch.randint(
        0,
        VOCAB_SIZE,
        (NUM_TOKENS,),
        device=DEVICE,
        dtype=torch.int64,
        generator=token_generator,
    )
    repetition_penalty = torch.tensor(
        [1.3, 1.0], device=DEVICE, dtype=torch.float32
    )
    frequency_penalty = torch.tensor(
        [0.4, 0.0], device=DEVICE, dtype=torch.float32
    )
    presence_penalty = torch.tensor(
        [0.2, 0.0], device=DEVICE, dtype=torch.float32
    )
    prompt_bin_mask = torch.zeros(
        NUM_REQS, VOCAB_SIZE // 32, device=DEVICE, dtype=torch.int32
    )
    output_bin_counts = torch.zeros(
        NUM_REQS, VOCAB_SIZE, device=DEVICE, dtype=torch.int32
    )
    # Give both request slots prompt and output history so a penalty tensor
    # read from the wrong slot changes the result.
    output_bin_counts[0, int(token_ids[0])] = 1
    output_bin_counts[1, int(token_ids[2])] = 1
    prompt_bin_mask[0, int(token_ids[1]) // 32] |= 1 << (int(token_ids[1]) % 32)
    prompt_bin_mask[1, int(token_ids[3]) // 32] |= 1 << (int(token_ids[3]) % 32)
    return {
        "logits": logits,
        "expanded_idx_mapping": expanded_idx_mapping,
        "token_ids": token_ids,
        "expanded_local_pos": expanded_local_pos,
        "repetition_penalty": repetition_penalty,
        "frequency_penalty": frequency_penalty,
        "presence_penalty": presence_penalty,
        "prompt_bin_mask": prompt_bin_mask,
        "output_bin_counts": output_bin_counts,
    }


def _run(inputs, **overrides):
    merged = dict(inputs)
    merged.update(overrides)
    args = []
    for name in ARG_ORDER:
        tensor = merged[name]
        if name == "logits":
            tensor = tensor.clone()
        args.append(tensor)
    apply_penalties(*args)
    return args[0]


def _strided_like(tensor, fill):
    flat = tensor.reshape(-1)
    backing = torch.full(
        (flat.numel() * 2,), fill, device=flat.device, dtype=flat.dtype
    )
    backing[::2] = flat
    view = backing[::2]
    assert not view.is_contiguous()
    return view


def _fill_value(name, tensor, inputs):
    if name == "expanded_idx_mapping":
        return 1
    if name == "expanded_local_pos":
        return 0
    if name == "token_ids":
        used = set(int(v) for v in tensor.tolist())
        fill = (int(tensor[0]) + 1) % VOCAB_SIZE
        while fill in used:
            fill = (fill + 1) % VOCAB_SIZE
        return fill
    return -9.0


@pytest.mark.parametrize(
    "arg_name",
    [
        "expanded_idx_mapping",
        "token_ids",
        "expanded_local_pos",
        "repetition_penalty",
        "frequency_penalty",
        "presence_penalty",
    ],
)
def test_apply_penalties_strided_input_matches_contiguous(arg_name):
    """A same-values strided view must produce the same logits as a copy."""
    inputs = _make_inputs()
    expected = _run(inputs)
    strided = _strided_like(inputs[arg_name], _fill_value(arg_name, inputs[arg_name], inputs))
    actual = _run(inputs, **{arg_name: strided})
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "arg_name", ["logits", "prompt_bin_mask", "output_bin_counts"]
)
def test_apply_penalties_rejects_non_unit_last_dim_stride(arg_name):
    """Row-strided inputs must still be unit-strided along the last dim."""
    inputs = _make_inputs()
    transposed = inputs[arg_name].t().contiguous().t()
    assert transposed.stride(-1) != 1
    with pytest.raises(ValueError, match=arg_name):
        _run(inputs, **{arg_name: transposed})


def _reference_apply_penalties(
    logits,
    expanded_idx_mapping,
    token_ids,
    expanded_local_pos,
    repetition_penalty,
    frequency_penalty,
    presence_penalty,
    prompt_bin_mask,
    output_bin_counts,
):
    out = logits.clone()
    num_tokens, vocab_size = out.shape
    for token_idx in range(num_tokens):
        req_state_idx = int(expanded_idx_mapping[token_idx])
        rep = float(repetition_penalty[req_state_idx])
        freq = float(frequency_penalty[req_state_idx])
        pres = float(presence_penalty[req_state_idx])
        if rep == 1.0 and freq == 0.0 and pres == 0.0:
            continue
        pos = int(expanded_local_pos[token_idx])
        start_idx = token_idx - pos
        counts = out_bin_counts = output_bin_counts[req_state_idx].to(
            torch.int64
        ).clone()
        for prev_pos in range(pos):
            prev_token = int(token_ids[start_idx + prev_pos + 1])
            counts[prev_token] += 1
        out_mask = counts > 0
        row = out[token_idx].clone()
        if rep != 1.0:
            words = prompt_bin_mask[req_state_idx]
            prompt_mask = torch.zeros(vocab_size, dtype=torch.bool)
            for word_idx in range(words.numel()):
                word = int(words[word_idx])
                for bit in range(32):
                    token = word_idx * 32 + bit
                    if token < vocab_size and (word >> bit) & 1:
                        prompt_mask[token] = True
            scale = torch.where(prompt_mask | out_mask, rep, 1.0)
            row = row * torch.where(row > 0, 1.0 / scale, scale)
        row = row - freq * counts.to(torch.float32)
        row = row - pres * out_mask.to(torch.float32)
        out[token_idx] = row
    return out


def test_apply_penalties_contiguous_matches_reference():
    """The contiguous path keeps the documented penalty semantics."""
    inputs = _make_inputs()
    actual = _run(inputs)
    expected = _reference_apply_penalties(
        *[inputs[name] for name in ARG_ORDER]
    )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
