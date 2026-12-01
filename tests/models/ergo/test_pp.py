# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import pytest
import torch

from vllm import EngineArgs, SamplingParams
from vllm.inputs import TokensPrompt
from vllm.models.ergo.nvidia.ops.norm import residual_norm, residual_norm_input
from vllm.platforms import current_platform

from ...utils import create_new_process_for_each_test, multi_gpu_test
from ..utils import check_logprobs_close
from .test_model import CONFIG, _random_state, _write_checkpoint

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Ergo needs a GPU"
)

PROMPT_LENS = (5, 33, 70)
MAX_TOKENS = 8


@pytest.mark.parametrize("num_tokens", [1, 8, 300])
@pytest.mark.parametrize("with_shared", [False, True])
def test_stage_input_matches_fused_next_input(num_tokens: int, with_shared: bool):
    torch.manual_seed(0)
    hidden_size = 8192
    f32 = dict(device="cuda", dtype=torch.float32)
    branch = torch.randn(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
    next_weight = torch.rand(hidden_size, **f32) + 0.5
    eps = 1e-6
    residual, next_input = residual_norm(
        branch,
        torch.randn(num_tokens, hidden_size, **f32) * 4,
        torch.rand(hidden_size, **f32) + 0.5,
        torch.rand(hidden_size, **f32),
        torch.rand(hidden_size, **f32),
        next_weight,
        eps,
        shared=torch.randn_like(branch) if with_shared else None,
        shared_scale=torch.rand(hidden_size, **f32) + 0.5 if with_shared else None,
    )

    rebuilt = residual_norm_input(residual, next_weight, eps, branch.dtype)

    assert torch.equal(rebuilt, next_input)


def _run(vllm_runner, path: Path, pp_size: int, enforce_eager: bool) -> list[dict]:
    with vllm_runner(
        str(path),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        max_model_len=128,
        enforce_eager=enforce_eager,
        compilation_config=None if enforce_eager else {"cudagraph_mode": "PIECEWISE"},
        enable_prefix_caching=False,
        moe_backend="triton",
        pipeline_parallel_size=pp_size,
    ) as llm:
        g = torch.Generator().manual_seed(1)
        params = SamplingParams(
            temperature=0.0,
            max_tokens=MAX_TOKENS,
            ignore_eos=True,
            prompt_logprobs=0,
            logprobs=5,
            detokenize=False,
        )
        results = []
        for n in PROMPT_LENS:
            prompt = torch.randint(2, CONFIG["vocab_size"], (n,), generator=g).tolist()
            (output,) = llm.llm.generate(
                TokensPrompt(prompt_token_ids=prompt), params, use_tqdm=False
            )
            completion = output.outputs[0]
            results.append(
                {
                    "prompt_logprobs": [
                        lp[t].logprob
                        for lp, t in zip(output.prompt_logprobs[1:], prompt[1:])
                    ],
                    "tokens": list(completion.token_ids),
                    "logprobs": [
                        {t: lp.logprob for t, lp in top.items()}
                        for top in completion.logprobs
                    ],
                }
            )
        return results


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("partition", [None, "1,3", "3,1"])
def test_pp_matches_single_stage(
    vllm_runner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    partition: str | None,
):
    _write_checkpoint(tmp_path, CONFIG, _random_state(CONFIG))
    ref = _run(vllm_runner, tmp_path, 1, enforce_eager=True)
    if partition is not None:
        monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", partition)

    test = _run(vllm_runner, tmp_path, 2, enforce_eager=True)

    assert ref == test


@multi_gpu_test(num_gpus=2)
def test_pp_compiled_matches_single_stage(vllm_runner, tmp_path: Path):
    _write_checkpoint(tmp_path, CONFIG, _random_state(CONFIG))
    ref = _run(vllm_runner, tmp_path, 1, enforce_eager=False)
    test = _run(vllm_runner, tmp_path, 2, enforce_eager=False)

    check_logprobs_close(
        outputs_0_lst=[(r["tokens"], "", r["logprobs"]) for r in ref],
        outputs_1_lst=[(t["tokens"], "", t["logprobs"]) for t in test],
        name_0="pp1",
        name_1="pp2",
    )
    for r, t in zip(ref, test):
        torch.testing.assert_close(
            torch.tensor(t["prompt_logprobs"]),
            torch.tensor(r["prompt_logprobs"]),
            atol=2**-5,
            rtol=0,
        )


@create_new_process_for_each_test()
@pytest.mark.parametrize("partition", ["0,4", "4,0"])
def test_pp_rejects_empty_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, partition: str
):
    _write_checkpoint(tmp_path, CONFIG, _random_state(CONFIG))
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", partition)
    args = EngineArgs(
        str(tmp_path),
        skip_tokenizer_init=True,
        pipeline_parallel_size=2,
        distributed_executor_backend="mp",
    )

    with pytest.raises(ValueError, match="VLLM_PP_LAYER_PARTITION"):
        args.create_engine_config()
