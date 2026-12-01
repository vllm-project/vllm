# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from vllm import EngineArgs, SamplingParams
from vllm.inputs import TokensPrompt
from vllm.models.ergo.nvidia.ops.norm import residual_norm, residual_norm_input
from vllm.platforms import current_platform
from vllm.v1.metrics.reader import Counter, Vector

from ...utils import create_new_process_for_each_test, multi_gpu_test
from ..utils import check_logprobs_close
from .test_model import CONFIG, _random_state, _write_checkpoint

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Ergo needs a GPU"
)

PROMPT_LENS = (5, 33, 70)
MAX_TOKENS = 8
BLOCK_SIZE = 8
DRAFT_CONFIG = {
    "architectures": ["DSparkDraftModel"],
    "model_type": "qwen3",
    "hidden_size": CONFIG["hidden_size"],
    "intermediate_size": 512,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "vocab_size": CONFIG["vocab_size"],
    "draft_vocab_size": CONFIG["vocab_size"],
    "max_position_embeddings": 256,
    "rope_theta": 10000.0,
    "rms_norm_eps": 1e-6,
    "hidden_act": "silu",
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "layer_types": ["sliding_attention"],
    "use_sliding_window": True,
    "sliding_window": 32768,
    "block_size": BLOCK_SIZE,
    "markov_rank": 16,
    "markov_head_type": "vanilla",
    "enable_confidence_head": True,
    "confidence_head_with_markov": True,
    "num_target_layers": CONFIG["num_hidden_layers"],
    "dflash_config": {
        "attention_mode": "gqa",
        "projector_type": "dspark",
        "mask_token_id": 3,
    },
}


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


def _write_draft(path: Path, c: dict, target_layer_ids: list[int]) -> None:
    c = c | {
        "dflash_config": c["dflash_config"] | {"target_layer_ids": target_layer_ids}
    }
    g = torch.Generator().manual_seed(2)
    hidden, inner, rank = c["hidden_size"], c["intermediate_size"], c["markov_rank"]
    q, kv = (
        c["num_attention_heads"] * c["head_dim"],
        c["num_key_value_heads"] * c["head_dim"],
    )

    def w(*shape):
        return (torch.randn(*shape, generator=g) * shape[-1] ** -0.5).bfloat16()

    def norm(n):
        return (1 + 0.1 * torch.randn(n, generator=g)).bfloat16()

    num_aux = len(target_layer_ids)
    state = {
        "fc.weight": w(hidden, num_aux * hidden),
        "hidden_norm.weight": norm(hidden),
        "norm.weight": norm(hidden),
        "markov_head.markov_w1.weight": w(c["vocab_size"], rank),
        "markov_head.markov_w2.weight": w(c["vocab_size"], rank),
        "confidence_head.proj.weight": w(1, hidden + rank),
        "confidence_head.proj.bias": torch.zeros(1, dtype=torch.bfloat16),
    }
    for layer in range(c["num_hidden_layers"]):
        p = f"layers.{layer}."
        state |= {
            p + "input_layernorm.weight": norm(hidden),
            p + "post_attention_layernorm.weight": norm(hidden),
            p + "self_attn.q_proj.weight": w(q, hidden),
            p + "self_attn.k_proj.weight": w(kv, hidden),
            p + "self_attn.v_proj.weight": w(kv, hidden),
            p + "self_attn.o_proj.weight": w(hidden, q),
            p + "self_attn.q_norm.weight": norm(c["head_dim"]),
            p + "self_attn.k_norm.weight": norm(c["head_dim"]),
            p + "mlp.gate_proj.weight": w(inner, hidden),
            p + "mlp.up_proj.weight": w(inner, hidden),
            p + "mlp.down_proj.weight": w(hidden, inner),
        }
    path.mkdir()
    (path / "config.json").write_text(json.dumps(c))
    save_file(state, str(path / "model.safetensors"))


def _run_dspark(vllm_runner, target: Path, draft: Path, pp_size: int) -> dict:
    with vllm_runner(
        str(target),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        max_model_len=128,
        enforce_eager=True,
        enable_prefix_caching=False,
        moe_backend="triton",
        pipeline_parallel_size=pp_size,
        speculative_config={
            "method": "dspark",
            "model": str(draft),
            "num_speculative_tokens": BLOCK_SIZE - 1,
            "draft_sample_method": "probabilistic",
        },
        disable_log_stats=False,
    ) as llm:
        g = torch.Generator().manual_seed(1)
        tokens = []
        for i, n in enumerate(PROMPT_LENS):
            prompt = torch.randint(2, CONFIG["vocab_size"], (n,), generator=g).tolist()
            params = SamplingParams(
                temperature=1.0, seed=i, max_tokens=32, ignore_eos=True
            )
            (output,) = llm.llm.generate(
                TokensPrompt(prompt_token_ids=prompt), params, use_tqdm=False
            )
            tokens.append(list(output.outputs[0].token_ids))
        counters = {
            m.name: m.values if isinstance(m, Vector) else m.value
            for m in llm.llm.get_metrics()
            if isinstance(m, (Counter, Vector))
            and m.name.startswith("vllm:spec_decode")
        }
    return {"tokens": tokens, "spec_decode": counters}


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize(
    ("partition", "target_layer_ids"),
    [(None, [0, 1, 2]), ("1,3", [0, 1, 2]), ("3,1", [0, 1, 2]), (None, [0, 1, 3])],
)
def test_pp_dspark_matches_single_stage(
    vllm_runner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    partition: str | None,
    target_layer_ids: list[int],
):
    _write_checkpoint(tmp_path, CONFIG, _random_state(CONFIG))
    _write_draft(tmp_path / "draft", DRAFT_CONFIG, target_layer_ids)
    ref = _run_dspark(vllm_runner, tmp_path, tmp_path / "draft", 1)
    if partition is not None:
        monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", partition)

    test = _run_dspark(vllm_runner, tmp_path, tmp_path / "draft", 2)

    assert ref["spec_decode"]["vllm:spec_decode_num_accepted_tokens"] > 0
    assert ref == test
