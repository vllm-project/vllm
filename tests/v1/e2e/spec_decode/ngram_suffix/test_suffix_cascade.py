# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from tests.utils import single_gpu_only
from vllm import SamplingParams
from vllm.config import CompilationConfig

from ..utils import (
    assert_request_outputs_match,
    get_spec_decode_metric_value,
    get_test_prompts,
    greedy_sampling,
)

TARGET_MODEL = "Qwen/Qwen3-8B"
DRAFT_MODEL = "AngelSlim/Qwen3-8B_eagle3"

# Non-repetitive prompt where suffix matching (min_match=4) does not fire,
# exercising the neural drafter (K_neural=3).
NEURAL_PROMPT = (
    "Explain why ocean tides occur twice per day in three concise sentences."
)

# Verbatim-copy prompt with >80 distinct tokens where suffix matching fires
# with W=8 (> K_neural=3), proving suffix drafts execute and accept.
_COPY_BODY = (
    "def compute_window_checksum(records, seed=17):\n"
    "    total = seed\n"
    "    for idx, entry in enumerate(records):\n"
    "        weight = (idx + 3) * 131\n"
    "        total = (total + entry * weight) % 1000003\n"
    "    return total\n"
    "\n"
    "def format_report_line(label, value, unit='ms'):\n"
    "    return f'{label}: {value:.2f} {unit}'\n"
)
COPY_PROMPT = (
    "Repeat the following Python snippet verbatim without any changes or "
    "commentary:\n\n"
    f"{_COPY_BODY}\n"
    "Verbatim copy:\n"
    "def compute_window_checksum(records, seed=17):\n"
)


def _metric_delta(llm, prev_drafts: float, prev_accepted: float):
    metrics = llm.get_metrics()
    drafts = get_spec_decode_metric_value(metrics, "vllm:spec_decode_num_drafts")
    accepted = get_spec_decode_metric_value(
        metrics, "vllm:spec_decode_num_accepted_tokens"
    )
    return drafts, accepted, drafts - prev_drafts, accepted - prev_accepted


@single_gpu_only
def test_suffix_cascade_eagle3_e2e_correctness_and_acceptance(vllm_runner):
    """End-to-end suffix -> EAGLE3 cascade test:

    1. Greedy outputs match non-speculative target outputs (matching the
       sibling MTP/EAGLE e2e correctness protocol).
    2. Both the neural drafter (K_neural=3) and the suffix drafter (W=8)
       accept tokens during generation.
    3. Probabilistic dense-logits sampling (temperature > 0) runs cleanly
       across mixed neural and suffix requests.
    """
    test_prompts = get_test_prompts(mm_enabled=False, num_prompts=20)
    short_greedy = greedy_sampling()
    copy_greedy = SamplingParams(temperature=0, max_tokens=64, ignore_eos=False)

    with vllm_runner(
        TARGET_MODEL,
        block_size=None,
        max_model_len=2048,
        enable_chunked_prefill=None,
        compilation_config=CompilationConfig(),
    ) as ref_runner:
        ref_chat_outputs = ref_runner.llm.chat(test_prompts, short_greedy)
        ref_copy_outputs = ref_runner.llm.generate([COPY_PROMPT], copy_greedy)

    speculative_config = {
        "method": "eagle3",
        "model": DRAFT_MODEL,
        "num_speculative_tokens": 8,
        "draft_sample_method": "probabilistic",
        "suffix_cascade_min_match": 4,
        "suffix_cascade_min_valid": 2,
        "suffix_cascade_neural_tokens": 3,
    }

    with vllm_runner(
        TARGET_MODEL,
        block_size=None,
        max_model_len=2048,
        speculative_config=speculative_config,
        disable_log_stats=False,
        enable_chunked_prefill=None,
        compilation_config=CompilationConfig(),
    ) as spec_runner:
        llm = spec_runner.llm
        d0, a0, _, _ = _metric_delta(llm, 0.0, 0.0)

        # Phase 1: non-repetitive prompt -> neural drafter accepts.
        llm.generate([NEURAL_PROMPT], copy_greedy)
        d1, a1, dd_neural, da_neural = _metric_delta(llm, d0, a0)
        assert dd_neural > 0 and da_neural > 0, (
            f"Expected neural drafts to accept, got drafts={dd_neural}, "
            f"accepted={da_neural}"
        )

        # Phase 2: verbatim-copy prompt -> suffix drafter accepts > K_neural=3
        # tokens per draft step (impossible for EAGLE3 alone at K_neural=3).
        spec_copy_outputs = llm.generate([COPY_PROMPT], copy_greedy)
        d2, a2, dd_copy, da_copy = _metric_delta(llm, d1, a1)
        assert dd_copy > 0 and da_copy > 0, (
            f"Expected suffix drafts to accept, got drafts={dd_copy}, "
            f"accepted={da_copy}"
        )
        copy_mean_accepted = da_copy / dd_copy
        assert copy_mean_accepted > 3.0, (
            f"Expected suffix cascade (W=8) to accept > K_neural=3 tokens per "
            f"draft on verbatim copy, got {copy_mean_accepted:.2f} "
            f"(accepted={da_copy}, drafts={dd_copy})"
        )

        # Phase 3: multi-prompt greedy exactness check matching MTP/EAGLE e2e.
        spec_chat_outputs = llm.chat(test_prompts, short_greedy)
        d3, a3, _, _ = _metric_delta(llm, d2, a2)

        assert_request_outputs_match(
            ref_copy_outputs,
            spec_copy_outputs,
            required_matches=1,
            context="suffix_cascade_eagle3 copy greedy",
        )
        assert_request_outputs_match(
            ref_chat_outputs,
            spec_chat_outputs,
            required_matches=int(0.8 * len(test_prompts)) + 1,
            context="suffix_cascade_eagle3 chat greedy",
        )

        # Phase 4: dense probabilistic draft_logits path at temperature > 0.
        sampled = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=48, seed=42)
        sampled_out = llm.generate([NEURAL_PROMPT, COPY_PROMPT], sampled)
        _, _, dd_samp, da_samp = _metric_delta(llm, d3, a3)
        print(
            f"suffix_cascade_eagle3 metrics: "
            f"neural={da_neural:.0f}/{dd_neural:.0f} "
            f"({da_neural / dd_neural:.2f}/step), "
            f"copy={da_copy:.0f}/{dd_copy:.0f} ({copy_mean_accepted:.2f}/step), "
            f"sampled_t0.7={da_samp:.0f}/{dd_samp:.0f} "
            f"({da_samp / dd_samp:.2f}/step)"
        )
        assert dd_samp > 0 and da_samp > 0, (
            f"Expected sampled cascade drafts to accept, got "
            f"drafts={dd_samp}, accepted={da_samp}"
        )
        for idx, out in enumerate(sampled_out):
            assert out.outputs and len(out.outputs[0].token_ids) > 0, (
                f"Empty sampled output for prompt {idx}"
            )
