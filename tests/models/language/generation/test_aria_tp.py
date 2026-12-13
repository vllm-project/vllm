# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp
from transformers import AriaTextConfig, AriaTextForCausalLM

from vllm import LLM, SamplingParams
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port


def _generate(rank: int, tp_size: int, port: int, model_dir: Path) -> None:
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(tp_size),
    )
    llm = LLM(
        model=str(model_dir),
        model_impl="transformers",
        dtype="float32",
        tensor_parallel_size=tp_size,
        distributed_executor_backend="external_launcher",
        skip_tokenizer_init=True,
        enforce_eager=True,
        max_model_len=32,
        kv_cache_memory_bytes=8 * 1024**2,
        max_logprobs=-1,
    )
    outputs = llm.generate(
        [{"prompt_token_ids": tokens} for tokens in ([1, 6, 11], [1, 12, 4])],
        SamplingParams(temperature=0.0, max_tokens=1, logprobs=-1, detokenize=False),
        use_tqdm=False,
    )
    if rank == 0:
        logprobs = [output.outputs[0].logprobs[0] for output in outputs]
        scores = torch.tensor(
            [[rows[token].logprob for token in sorted(rows)] for rows in logprobs]
        )
        torch.save(scores, model_dir.parent / f"tp_{tp_size}.pt")
    llm.llm_engine.engine_core.shutdown()


@pytest.mark.cpu_model
@pytest.mark.skipif(not current_platform.is_cpu(), reason="CPU/Gloo regression")
def test_aria_shared_experts_match_across_tensor_parallel_sizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shared experts must contribute the same output at TP=1 and TP=2."""
    monkeypatch.delenv("VLLM_CPU_KVCACHE_SPACE", raising=False)
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    model_dir = tmp_path / "aria"
    torch.manual_seed(0)
    config = AriaTextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        moe_num_experts=2,
        moe_topk=1,
        moe_num_shared_experts=2,
    )
    AriaTextForCausalLM(config).save_pretrained(model_dir)
    for tp in (1, 2):
        mp.spawn(_generate, args=(tp, get_open_port(), model_dir), nprocs=tp)
    expected = torch.load(tmp_path / "tp_1.pt", weights_only=True)
    actual = torch.load(tmp_path / "tp_2.pt", weights_only=True)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
