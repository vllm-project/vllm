# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Basil block diffusion: block-causal prompts, the stepwise sampler, and
generation with the released weights."""

import numpy as np
import pytest
import torch
from torch import nn

from vllm import SamplingParams
from vllm.exceptions import VLLMValidationError
from vllm.model_executor.models.basil import (
    BasilDecodeStates,
    BasilStepwiseSampler,
    block_ranges,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.configs import BasilConfig
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.utils import build_doc_range_segments

MODEL = "Rhine-AI/basil-1b"


def test_prompt_blocks_end_where_the_prompt_ends():
    """A 70-token prompt is prefilled as blocks [0, 6), [6, 38), [38, 70),
    each attending to itself and all earlier tokens, beside a decoding canvas
    that attends bidirectionally to itself and its context."""
    ranges = block_ranges(np.array([70, 40]), np.array([True, False]), 32, 1024)
    qsl = torch.tensor([0, 70, 102], dtype=torch.int32)
    seq_lens = torch.tensor([70, 72], dtype=torch.int32)
    seg = build_doc_range_segments(
        CommonAttentionMetadata(
            query_start_loc=qsl,
            query_start_loc_cpu=qsl,
            seq_lens=seq_lens,
            num_reqs=2,
            num_actual_tokens=102,
            max_query_len=70,
            max_seq_len=72,
            block_table_tensor=torch.arange(2, dtype=torch.int32)[:, None],
            slot_mapping=torch.empty(0, dtype=torch.int64),
            seq_lens_cpu_upper_bound=seq_lens,
            mm_req_doc_ranges=ranges,
        )
    )
    assert seg is not None
    assert seg.query_start_loc.tolist() == [0, 6, 38, 70, 102]
    assert seg.seq_lens.tolist() == [6, 38, 70, 72]
    assert seg.block_table_tensor[:, 0].tolist() == [0, 0, 0, 1]
    assert seg.causal is False
    # A prompt of at most one block attends like a canvas: no ranges needed.
    assert block_ranges(np.array([32, 40]), np.array([True, False]), 32, 1024) is None


@pytest.fixture
def eager_sampler():
    """Test the sampler apart from Inductor; generation covers compilation."""
    with torch.compiler.set_stance("force_eager"):
        yield


@pytest.mark.parametrize("valid", [4, 3], ids=["full", "cut_by_max_model_len"])
def test_stepwise_sampler_freezes_one_token_per_pass(eager_sampler, valid):
    """Each denoising pass freezes the open position whose top token is most
    likely, keeping noise elsewhere and handing its latent to the next pass;
    the clean pass then emits the block and the next block starts as noise."""
    cl, dim = 4, 8
    config = BasilConfig(vocab_size=16, dim=dim, block_size=cl)
    states = BasilDecodeStates(2, config, torch.float32, torch.device("cpu"))
    draft_tokens = torch.zeros(2, cl, dtype=torch.int64)
    sigmas = []

    def compute_logits(latents, sigma):
        # Position j predicts token 10 + j, more confidently for larger j.
        sigmas.append(sigma[0].item())
        rows = torch.arange(latents.shape[0])
        logits = torch.zeros(latents.shape[0], 16)
        logits[rows, 10 + rows % cl] = 1.0 + rows % cl
        return logits

    norm = nn.LayerNorm(dim, bias=False)
    sampler = BasilStepwiseSampler(compute_logits, norm, states, draft_tokens)
    # The request in slot 1 is prefilled alone, then decodes in row 0 while
    # slot 0 is prefilled in row 1.
    sampler.step(torch.empty(0, dim), np.array([1]), np.array([0]))
    noise = states.canvas[1].clone()
    assert torch.equal(draft_tokens[1], noise)
    latents = torch.randn(valid, dim)
    expected = noise.clone()
    for k in range(valid):
        slots, num_logits = np.array([1, 0]), np.array([valid, 0])
        sampled, num_sampled = sampler.step(latents, slots, num_logits)
        assert num_sampled.tolist() == [0, 0]
        expected[valid - 1 - k] = 10 + valid - 1 - k
        assert torch.equal(states.canvas[1], expected)
        assert torch.equal(draft_tokens[1], expected)
        latent_kept = k < valid - 1
        assert torch.allclose(states.loophole[1, :valid], norm(latents) * latent_kept)
    sampled, num_sampled = sampler.step(latents, np.array([1]), np.array([valid]))
    assert num_sampled.tolist() == [valid]
    assert sampled[0, :valid].tolist() == list(range(10, 10 + valid))
    assert sigmas == [*states.sigma_table[:valid].tolist(), 0.0]
    assert not states.frozen[1].any() and states.step[1] == 0
    assert not states.loophole[1].any()
    assert torch.equal(draft_tokens[1], states.canvas[1])


@pytest.mark.parametrize(
    "backend,fa_version",
    [
        (None, None),
        (None, 3),
        ("TRITON_ATTN", None),
        ("FLASH_ATTN", None),
        ("FLASH_ATTN", 3),
        ("FLASHINFER", None),
        ("FLEX_ATTENTION", None),
    ],
)
def test_attention_backend_choice(backend, fa_version):
    """FA4 by default where available, else Triton; FlashAttention runs FA4 and
    FlashInfer its TRTLLM-Gen context kernel, the kernels with block-causal
    prompt segments."""
    from vllm.config import ModelConfig, VllmConfig
    from vllm.config.attention import AttentionConfig
    from vllm.utils.flashinfer import has_flashinfer, supports_trtllm_attention
    from vllm.v1.attention.backends.fa_utils import is_fa_version_supported
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    attention = AttentionConfig(
        backend=backend and AttentionBackendEnum[backend],
        flash_attn_version=fa_version,
    )

    def make() -> VllmConfig:
        return VllmConfig(
            model_config=ModelConfig(MODEL, max_model_len=1024),
            attention_config=attention,
        )

    if backend is None:
        fa4 = fa_version is None and is_fa_version_supported(4)
        backend = "FLASH_ATTN" if fa4 else "TRITON_ATTN"
    if backend == "FLASH_ATTN" and fa_version == 3:
        error = "requires FA4"
    elif backend == "FLASHINFER" and not (
        has_flashinfer() and supports_trtllm_attention(is_prefill=True)
    ):
        error = "requires the TRTLLM-Gen context kernel"
    elif backend == "FLEX_ATTENTION":
        error = "not FLEX_ATTENTION"
    else:
        attention = make().attention_config
        assert attention.backend == AttentionBackendEnum[backend]
        assert attention.flash_attn_version == (
            4 if backend == "FLASH_ATTN" else fa_version
        )
        assert attention.use_trtllm_attention is (backend == "FLASHINFER" or None)
        return
    with pytest.raises(ValueError, match=error):
        make()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Basil runs on CUDA")
@pytest.mark.parametrize("backend", ["TRITON_ATTN", "FLASH_ATTN", "FLASHINFER"])
def test_generation(vllm_runner, monkeypatch, backend):
    """Answers come through the diffusion runtime on each attention backend,
    from a prompt within one block and one spanning several, and logprob
    requests are rejected."""
    from vllm.utils.flashinfer import has_flashinfer, supports_trtllm_attention
    from vllm.v1.attention.backends.fa_utils import is_fa_version_supported

    if backend == "FLASH_ATTN" and not is_fa_version_supported(4):
        pytest.skip("FA4 is not available on this GPU")
    if backend == "FLASHINFER" and not (
        has_flashinfer() and supports_trtllm_attention(is_prefill=True)
    ):
        pytest.skip("TRTLLM-Gen attention is not available on this GPU")
    # In-process engine: earlier tests here may have initialized CUDA.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    questions = {
        "What is 7 times 8? Answer with just the number.": "56",
        "Here is a list of fruits: apple, banana, cherry, grape, mango, "
        "orange, pear and plum. Which fruit in the list starts with the "
        "letter c? Answer with one word.": "cherry",
    }
    with vllm_runner(
        MODEL, max_model_len=1024, max_num_seqs=4, attention_backend=backend
    ) as vllm_model:
        llm = vllm_model.llm
        outputs = llm.chat(
            [[{"role": "user", "content": q}] for q in questions],
            SamplingParams(temperature=0, max_tokens=64),
            chat_template_kwargs={"enable_thinking": False},
        )
        for answer, output in zip(questions.values(), outputs):
            assert answer in output.outputs[0].text.lower(), output.outputs[0].text
        with pytest.raises(VLLMValidationError, match="Basil does not support"):
            llm.generate("Hello", SamplingParams(logprobs=1))
