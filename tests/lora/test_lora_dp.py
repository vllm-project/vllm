# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import shutil
from contextlib import nullcontext

import pytest
import torch
from safetensors.torch import load_file, save_file

from vllm import LLM, SamplingParams
from vllm.config import LoRAConfig, ParallelConfig
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.lora.dp_manager import resolve_dp_lora_mode
from vllm.lora.request import LoRARequest
from vllm.v1.engine.async_llm import AsyncLLM

from ..utils import multi_gpu_test

MODEL_PATH = "allenai/OLMoE-1B-7B-0125-Instruct"
PROMPT = """I want you to act as a SQL terminal in front of an example database, you need only to return the sql command to me. Do not return any additional explanation. Below is an instruction that describes a task, Write a response that appropriately completes the request.
"
##Instruction:
candidate_poll contains tables such as candidate, people. Table candidate has columns such as Candidate_ID, People_ID, Poll_Source, Date, Support_rate, Consider_rate, Oppose_rate, Unsure_rate. Candidate_ID is the primary key.
Table people has columns such as People_ID, Sex, Name, Date_of_Birth, Height, Weight. People_ID is the primary key.
The People_ID of candidate is the foreign key of People_ID of people.


###Input:
How many candidates are there?

###Response:"""  # noqa: E501
EXPECTED_SQL = "SELECT count(*) FROM candidate"


@pytest.mark.parametrize(
    "mode",
    [
        "single_rank",
        "dense_dp",
        "internal",
        "cpu_capacity",
        "runtime_updates",
        "external",
        "hybrid",
    ],
)
def test_dp_lora_supported_config(monkeypatch, mode):
    monkeypatch.setenv(
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING",
        "1" if mode in ("single_rank", "dense_dp", "runtime_updates") else "0",
    )
    parallel_config = ParallelConfig(
        data_parallel_size=1 if mode == "single_rank" else 2,
        is_moe_model=mode != "dense_dp",
        data_parallel_external_lb=mode == "external",
        data_parallel_hybrid_lb=mode == "hybrid",
        distributed_executor_backend="mp",
    )
    lora_config = LoRAConfig(
        max_loras=4,
        max_cpu_loras=8 if mode in ("single_rank", "dense_dp", "cpu_capacity") else 4,
    )
    with (
        nullcontext()
        if mode in ("single_rank", "dense_dp", "internal")
        else pytest.raises(ValueError, match=r"(?i)data-parallel LoRA requires")
    ):
        lora_config.verify_with_parallel_config(parallel_config)
        assert resolve_dp_lora_mode(lora_config, parallel_config) == (
            "static" if mode == "internal" else None
        )


def test_dp_lora_rejects_sync_engine(monkeypatch):
    """Offline SPMD runs one LLM per rank, which cannot align adapter slots."""
    monkeypatch.setenv("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "0")
    monkeypatch.setenv("VLLM_DP_SIZE", "2")
    monkeypatch.setenv("VLLM_DP_RANK", "0")
    monkeypatch.setenv("VLLM_DP_RANK_LOCAL", "0")
    with pytest.raises(ValueError, match="requires AsyncLLM"):
        LLM(MODEL_PATH, enable_lora=True)


async def _generate(engine: AsyncLLM, lora: LoRARequest, rank: int, tokens: int):
    final = None
    async for out in engine.generate(
        PROMPT,
        SamplingParams(temperature=0, max_tokens=tokens),
        request_id=f"{lora.lora_name}-{rank}-{tokens}",
        lora_request=lora,
        data_parallel_rank=rank,
    ):
        final = out
    assert final is not None
    return final.outputs[0].text.strip()


async def _run_first_use_on_different_ranks(sql_path: str, rand_path: str) -> None:
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            MODEL_PATH,
            enable_lora=True,
            max_loras=2,
            max_lora_rank=8,
            max_model_len=512,
            enforce_eager=True,
            hf_overrides={"head_dtype": "float32"},
            data_parallel_size=2,
        )
    )
    try:
        sql = LoRARequest("sql", 1, sql_path)
        rand = LoRARequest("rand", 2, rand_path)
        # Opposite first-use orders would give the ranks opposite slot layouts.
        for lora, rank in ((sql, 1), (rand, 0), (sql, 0), (rand, 1)):
            await _generate(engine, lora, rank, 1)
        assert (await _generate(engine, sql, 0, 64)).startswith(EXPECTED_SQL)
    finally:
        engine.shutdown()


@multi_gpu_test(num_gpus=2)
def test_dp_lora_first_use_on_different_ranks(olmoe_lora_files, tmp_path):
    """MoE experts on the peer rank must apply the same adapter as the owner."""
    rand_path = tmp_path / "rand"
    shutil.copytree(olmoe_lora_files, rand_path)
    weights = load_file(rand_path / "adapter_model.safetensors")
    torch.manual_seed(0)
    save_file(
        {key: torch.randn_like(value) for key, value in weights.items()},
        rand_path / "adapter_model.safetensors",
    )
    asyncio.run(_run_first_use_on_different_ranks(olmoe_lora_files, str(rand_path)))
