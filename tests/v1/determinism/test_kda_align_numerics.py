# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Candidate consistency test: KDA align-vs-none numerics (Kimi Linear).

Draft status — known gaps, stated up front:
- This is a *consistency check*, not a regression lock: it passes on v0.32.0
  (where the 48B model diverges) because the tiny geometry does not reproduce
  the original split; see the tracking issue for the full analysis.
- Measured so far on 2x H100 at TP2 (vLLM v0.32.0 `5df63a7203` and main
  `1687c2e0aa`); the B200 CI step registration has not been exercised.
- The cross-APC-config exact-equality criterion is proposed here and needs
  maintainer confirmation against the determinism-test contract.

Setup mirrors tests/distributed/test_kimi_linear_context_parallel.py: a tiny
synthetic Kimi-Linear config (4 layers: 3 KDA + 1 MLA), dummy weights, fixed
16,384-token prompt from the linked issue's reproduction package.
"""

import json
import os
from pathlib import Path

import pytest

import vllm.envs as envs
from tests.conftest import VllmRunner
from tests.utils import create_new_process_for_each_test
from vllm import SamplingParams
from vllm.inputs import TokensPrompt
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="KDA align-mode characterization is validated on the CUDA Triton "
    "KDA backend.",
)

# Fixed 16,384-token prompt from the original Kimi Linear reproduction.
PROMPT_TOKEN_IDS: list[int] = json.loads(
    Path(__file__).with_name("kda_align_prompt_tokens.json").read_text()
)

MAX_TOKENS = 32
# The repro chunks prefill at 4096 tokens; the align-mode split happens
# inside the last chunk, so the chunked-prefill size is part of the repro.
MAX_NUM_BATCHED_TOKENS = 4096
MAX_MODEL_LEN = 16640  # 16384 prompt + 32 output + margin


@pytest.fixture(autouse=True)
def disable_batch_invariant_mode(monkeypatch: pytest.MonkeyPatch):
    """Run under default numerics, overriding this directory's conftest.

    tests/v1/determinism/conftest.py force-enables VLLM_BATCH_INVARIANT for
    every test, but the KDA attention backend does not support batch
    invariance (supports_batch_invariance() is False), so engine startup
    would fail. This characterization targets the default kernel path, which
    is also the configuration of the original report.
    """
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")


def _make_tiny_kimi_linear_config(model_dir: Path) -> str:
    """Build a tiny Kimi-Linear config locally (no HF download).

    Mirrors the tiny overrides in
    tests/distributed/test_kimi_linear_context_parallel.py: 4 layers, layers
    1-3 (1-based) KDA, layer 4 MLA, dense MLP. vocab_size matches the real
    Kimi tokenizer so the fixed reproduction token ids stay valid.
    """
    config = KimiLinearConfig(
        architectures=["KimiLinearForCausalLM"],
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        vocab_size=163840,
        hidden_size=256,
        head_dim=32,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=8,
        num_experts=None,
        num_experts_per_token=None,
        num_shared_experts=0,
        q_lora_rank=128,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        mla_use_nope=True,
        mla_use_output_gate=True,
        linear_attn_config={
            "full_attn_layers": [4],
            "head_dim": 128,
            "kda_layers": [1, 2, 3],
            "num_heads": 8,
            "short_conv_kernel_size": 4,
            "use_full_rank_gate": True,
        },
        max_position_embeddings=MAX_MODEL_LEN,
        model_max_length=MAX_MODEL_LEN,
    )
    config.save_pretrained(model_dir)
    return str(model_dir)


def _run_once(
    vllm_runner: type[VllmRunner],
    model_name: str,
    enable_prefix_caching: bool,
) -> tuple[list[int], list[float], int]:
    """One engine, one greedy request; return token ids, chosen-token
    logprobs, and the server-side prefix-cache hit count."""
    tp_size = int(os.getenv("VLLM_TEST_TP_SIZE", "1"))
    with vllm_runner(
        model_name=model_name,
        tokenizer_name=os.environ.get(
            "KDA_TEST_TOKENIZER", "moonshotai/Kimi-Linear-48B-A3B-Instruct"
        ),
        runner="generate",
        skip_tokenizer_init=False,
        load_format="dummy",
        dtype="bfloat16",
        seed=0,
        enforce_eager=True,
        tensor_parallel_size=tp_size,
        distributed_executor_backend="mp",
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=8,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
        enable_chunked_prefill=True,
        enable_prefix_caching=enable_prefix_caching,
        gpu_memory_utilization=0.25,
    ) as runner:
        outputs = runner.llm.generate(
            [TokensPrompt(prompt_token_ids=PROMPT_TOKEN_IDS)],
            SamplingParams(
                temperature=0,
                max_tokens=MAX_TOKENS,
                seed=0,
                ignore_eos=True,
                logprobs=5,
                detokenize=False,
            ),
            use_tqdm=False,
        )

    request_output = outputs[0]
    completion = request_output.outputs[0]
    token_ids = list(completion.token_ids)
    assert len(token_ids) == MAX_TOKENS
    assert completion.logprobs is not None
    chosen_logprobs = [
        step_logprobs[token_id].logprob
        for token_id, step_logprobs in zip(token_ids, completion.logprobs)
    ]
    assert request_output.num_cached_tokens is not None
    return token_ids, chosen_logprobs, request_output.num_cached_tokens


@create_new_process_for_each_test()
def test_apc_on_repeat_run_is_deterministic(
    vllm_runner: type[VllmRunner],
    tmp_path: Path,
) -> None:
    """Determinism baseline: two APC-on (align mode) runs of the same fixed
    request must produce identical tokens and identical chosen-token
    logprobs. Guards the determinism premise of the consistency check below."""
    model_name = _make_tiny_kimi_linear_config(tmp_path / "tiny-kimi-linear")
    tokens_a, logprobs_a, cached_a = _run_once(
        vllm_runner, model_name, enable_prefix_caching=True
    )
    tokens_b, logprobs_b, cached_b = _run_once(
        vllm_runner, model_name, enable_prefix_caching=True
    )

    assert cached_a == cached_b == 0
    assert tokens_a == tokens_b
    assert logprobs_a == logprobs_b


@create_new_process_for_each_test()
def test_apc_off_matches_apc_on(
    vllm_runner: type[VllmRunner],
    tmp_path: Path,
) -> None:
    """Candidate consistency check for https://github.com/vllm-project/vllm/issues/70726.

    Compare APC off and APC on (mamba align mode) for the same fixed request
    with zero cache hits. The tiny geometry does not reproduce the 48B model's
    historical divergence, so this is not a regression lock for that issue.
    """
    model_name = _make_tiny_kimi_linear_config(tmp_path / "tiny-kimi-linear")
    tokens_off, logprobs_off, cached_off = _run_once(
        vllm_runner, model_name, enable_prefix_caching=False
    )
    tokens_on, logprobs_on, cached_on = _run_once(
        vllm_runner, model_name, enable_prefix_caching=True
    )

    assert cached_off == cached_on == 0
    assert tokens_off == tokens_on, (
        f"APC off vs on diverged: off={tokens_off[:4]}... on={tokens_on[:4]}..."
    )
    # Stronger numerics check: even where the argmax does not flip, the
    # chunk split changes the computed logprobs bitwise.
    assert logprobs_off == logprobs_on
