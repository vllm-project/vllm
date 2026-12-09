# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 4 on XPU through `LLM`, on generated tiny checkpoints
(conftest.py): the XPU model (`mistral_large4/xpu/model.py`, `dspark.py`)
loads and decodes, and the inputs XPU does not support yet fail at config
time with an actionable error instead of diverging from CUDA."""

import math

import pytest
import regex as re

from tests.v1.e2e.spec_decode.utils import compute_acceptance_rate
from vllm import SamplingParams
from vllm.platforms import current_platform

if not current_platform.is_xpu():
    pytest.skip("Mistral Large 4 XPU model", allow_module_level=True)

_VOCAB = 32768
_TOPK = 2048  # `dsa.topk` of the generated checkpoints
_DSPARK = {"method": "dspark", "num_speculative_tokens": 3}
_ENGINE_KWARGS = dict(
    config_format="mistral",
    load_format="mistral",
    skip_tokenizer_init=True,
    dtype="bfloat16",
    max_model_len=4096,
    enforce_eager=True,
)


def _greedy(max_tokens: int, logprobs: int | None = None) -> SamplingParams:
    return SamplingParams(
        temperature=0,
        max_tokens=max_tokens,
        ignore_eos=True,
        detokenize=False,
        logprobs=logprobs,
    )


def test_language_model_only_loads_and_decodes(
    vllm_runner, ml4_multimodal_compressed_tensors_checkpoint
):
    """The supported way to serve the multimodal checkpoints on XPU. The
    compressed-tensors checkpoint has no KV-cache scheme, so the loader must
    exempt the KV-cache scale parameters compressed-tensors adds to every
    attention layer. The prompt is longer than the indexer top-k, so the sparse
    attention selects a strict subset of the keys."""
    prompt = [{"prompt_token_ids": [1 + i % (_VOCAB - 1) for i in range(_TOPK + 64)]}]
    with vllm_runner(
        str(ml4_multimodal_compressed_tensors_checkpoint),
        language_model_only=True,
        **_ENGINE_KWARGS,
    ) as llm:
        (output,) = llm.llm.generate(prompt, _greedy(max_tokens=4, logprobs=1))
    completion = output.outputs[0]
    assert len(completion.token_ids) == 4
    assert all(0 <= token < _VOCAB for token in completion.token_ids)
    # A broken attention or MoE kernel shows up as NaN/inf logits.
    assert all(
        math.isfinite(step[token].logprob)
        for token, step in zip(completion.token_ids, completion.logprobs)
    )


def test_shared_layers_decode_matches_prefill(
    vllm_runner, ml4_shared_layers_checkpoint
):
    """Layers 2 and 3 reuse the top-k indices (index groups) and the latent
    KV cache of layers 0 and 1. Pure-decode batches convert the shared top-k
    once per group, prefill converts it per layer: the logprobs of the
    greedily decoded tokens must match the logprobs prefill assigns to the
    same tokens. A shared layer that attends to the wrong keys moves its
    output far beyond bfloat16 noise."""
    prompt = [1 + i % (_VOCAB - 1) for i in range(_TOPK + 64)]
    num_tokens = 8
    with vllm_runner(str(ml4_shared_layers_checkpoint), **_ENGINE_KWARGS) as llm:
        (decoded,) = llm.llm.generate(
            [{"prompt_token_ids": prompt}], _greedy(num_tokens, logprobs=1)
        )
        tokens = list(decoded.outputs[0].token_ids)
        rescored_params = _greedy(1)
        rescored_params.prompt_logprobs = 1
        (rescored,) = llm.llm.generate(
            [{"prompt_token_ids": prompt + tokens}], rescored_params
        )
    decode_lp = [
        step[token].logprob for token, step in zip(tokens, decoded.outputs[0].logprobs)
    ]
    prefill_lp = [
        step[token].logprob
        for token, step in zip(tokens, rescored.prompt_logprobs[len(prompt) :])
    ]
    assert len(decode_lp) == len(prefill_lp) == num_tokens
    assert all(math.isfinite(lp) for lp in decode_lp + prefill_lp)
    assert max(abs(a - b) for a, b in zip(decode_lp, prefill_lp)) < 0.05


def test_dspark_accepts_drafts(vllm_runner, ml4_bf16_greedy_zero_checkpoint):
    """The BF16 DSpark draft loads from the target checkpoint (`mtp_dspark.*`)
    and its proposals are verified. Target and draft logits are all zero by
    construction (see the fixture), so greedy decoding emits token 0 and
    accepts every drafted token."""
    with vllm_runner(
        str(ml4_bf16_greedy_zero_checkpoint),
        speculative_config=_DSPARK,
        disable_log_stats=False,
        **_ENGINE_KWARGS,
    ) as llm:
        (output,) = llm.llm.generate(
            [{"prompt_token_ids": list(range(1, 65))}], _greedy(max_tokens=16)
        )
        acceptance_rate = compute_acceptance_rate(llm.llm.get_metrics())
    assert list(output.outputs[0].token_ids) == [0] * 16
    assert acceptance_rate == 1.0


def test_image_inputs_are_rejected(
    vllm_runner, ml4_multimodal_compressed_tensors_checkpoint
):
    """The Pixtral vision encoder output does not match CUDA on XPU yet; the
    image limit defaults to enabled for a multimodal checkpoint."""
    with (
        pytest.raises(
            ValueError,
            match="Mistral Large 4 on XPU does not support image inputs yet",
        ),
        vllm_runner(
            str(ml4_multimodal_compressed_tensors_checkpoint), **_ENGINE_KWARGS
        ),
    ):
        pass


def test_fp8_kv_cache_is_rejected(
    vllm_runner, ml4_multimodal_compressed_tensors_checkpoint
):
    """XPU_MLA_SPARSE reads a bfloat16 latent cache only."""
    with (
        pytest.raises(
            ValueError,
            match=re.escape(
                "Mistral Large 4 on XPU does not support --kv-cache-dtype fp8 yet"
            ),
        ),
        vllm_runner(
            str(ml4_multimodal_compressed_tensors_checkpoint),
            language_model_only=True,
            kv_cache_dtype="fp8",
            **_ENGINE_KWARGS,
        ),
    ):
        pass


def test_fp8_draft_kv_cache_is_rejected(vllm_runner, ml4_bf16_greedy_zero_checkpoint):
    """The draft's own KV cache dtype hits the same bfloat16-only sparse MLA."""
    with (
        pytest.raises(
            ValueError,
            match="Mistral Large 4 on XPU does not support a draft kv_cache_dtype",
        ),
        vllm_runner(
            str(ml4_bf16_greedy_zero_checkpoint),
            speculative_config={**_DSPARK, "kv_cache_dtype": "fp8"},
            **_ENGINE_KWARGS,
        ),
    ):
        pass


def test_dspark_with_compressed_tensors_is_rejected(
    vllm_runner, ml4_multimodal_compressed_tensors_checkpoint
):
    """compressed-tensors checkpoints quantize the DSpark draft; a draft
    config without their quantization config would build it in bfloat16."""
    with (
        pytest.raises(
            ValueError,
            match="Mistral Large 4 DSpark on XPU does not support this "
            "compressed-tensors checkpoint",
        ),
        vllm_runner(
            str(ml4_multimodal_compressed_tensors_checkpoint),
            language_model_only=True,
            speculative_config=_DSPARK,
            **_ENGINE_KWARGS,
        ),
    ):
        pass
