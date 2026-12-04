# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end PCLB tests on 8 SM100 GPUs."""

import asyncio
import json
from collections.abc import Callable
from typing import Any

import pytest
import torch

from tests.models.utils import check_logprobs_close
from tests.utils import multi_gpu_marks
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.model_executor.layers.fused_moe.fused_moe import (
    get_config_file_name,
    try_get_optimal_moe_config,
)
from vllm.platforms import current_platform
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM

NUM_GPUS = 8
NUM_EXPERTS = 256
EXPERTS_PER_RANK = NUM_EXPERTS // NUM_GPUS
PHYSICAL_SLOTS_PER_RANK = EXPERTS_PER_RANK + 2
REPLICA_SLOTS_PER_RANK = [2, 1]

pytestmark = [
    *multi_gpu_marks(num_gpus=NUM_GPUS),
    pytest.mark.skipif(
        not current_platform.is_device_capability_family(100),
        reason="PCLB needs SM100-family GPUs.",
    ),
]


@pytest.fixture(scope="module", autouse=True)
def require_pclb_ops():
    from vllm.distributed.eplb.pclb import ops

    if not ops.pclb_ops_available():
        pytest.skip("This build has no PCLB kernels.")


MODEL = "Qwen/Qwen3-30B-A3B"
SMALL_MOE_CONFIG = {
    "num_hidden_layers": 2,
    "hidden_size": 512,
    "intermediate_size": 1024,
    "moe_intermediate_size": 256,
    "num_attention_heads": 8,
    "num_key_value_heads": 8,
    "head_dim": 64,
    "num_experts": NUM_EXPERTS,
    "num_experts_per_tok": 2,
}
WEIGHT_SCALE = 1000.0
NEVER_SWAP = 2**31 - 1
EPLB_CONFIGS = {
    "static": {
        "mode": "pclb",
        "pclb": {"swap_cost": NEVER_SWAP, "swap_cost_floor": NEVER_SWAP},
    },
    "pclb": {
        "mode": "pclb",
        "pclb": {"min_move_tokens": 1, "swap_cost": 0, "swap_cost_floor": 0},
    },
}
NUM_MOE_LAYERS = SMALL_MOE_CONFIG["num_hidden_layers"]
MAX_TOKENS = 16
NUM_LOGPROBS = 5
MOE_TILE_CONFIG = {
    "BLOCK_SIZE_M": 64,
    "BLOCK_SIZE_N": 64,
    "BLOCK_SIZE_K": 32,
    "GROUP_SIZE_M": 8,
    "SPLIT_K": 1,
}


def _engine_kwargs(eplb_config: dict[str, Any], k_slots: int) -> dict[str, Any]:
    if k_slots != 2:
        eplb_config = {**eplb_config, "num_redundant_experts": k_slots * NUM_GPUS}
    return dict(
        load_format="dummy",
        hf_overrides=SMALL_MOE_CONFIG,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=eplb_config,
        moe_backend="triton",
        max_model_len=2048,
        enable_prefix_caching=False,
        compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
        seed=0,
    )


def _prompt_token_ids(num_prompts: int, num_tokens: int, seed: int) -> list:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1000, 50000, (num_prompts, num_tokens), generator=g).tolist()


def _scale_weights(worker) -> None:
    torch.accelerator.synchronize()
    with torch.no_grad():
        for p in worker.model_runner.model.parameters():
            if p.is_floating_point():
                p.mul_(WEIGHT_SCALE)
    torch.accelerator.synchronize()


def _pclb_state(worker) -> tuple[list[int], list[list[int]]]:
    [model_state] = worker.model_runner.eplb.state.model_states.values()
    pclb = model_state.pclb
    torch.accelerator.synchronize()
    return pclb.stats.tolist(), pclb.cur_all.tolist()


def _remote_replicas(cur_all: list[list[int]]) -> list[tuple[int, int, int]]:
    return [
        (layer, q, e)
        for layer, row in enumerate(cur_all)
        for q, e in enumerate(row)
        if 0 <= e < NUM_EXPERTS and e // EXPERTS_PER_RANK != q // (len(row) // NUM_GPUS)
    ]


def _check_matches_static(outputs: dict[str, Any]) -> None:
    for name, outs in outputs.items():
        if name == "static":
            continue
        check_logprobs_close(
            outputs_0_lst=outputs["static"],
            outputs_1_lst=outs,
            name_0="static",
            name_1=name,
        )


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
def test_pclb_tensor_parallel_matches_static_routing(
    vllm_runner, enable_pickle, k_slots
):
    """TP prefill balancing matches static routing."""
    prompts = _prompt_token_ids(num_prompts=8, num_tokens=600, seed=0)
    outputs: dict[str, Any] = {}
    states: dict[str, Any] = {}
    for name, eplb_config in EPLB_CONFIGS.items():
        with vllm_runner(
            MODEL,
            tensor_parallel_size=NUM_GPUS,
            enable_chunked_prefill=True,
            max_num_batched_tokens=2048,
            max_num_seqs=16,
            **_engine_kwargs(eplb_config, k_slots),
        ) as runner:
            runner.collective_rpc(_scale_weights)
            outputs[name] = runner.generate_greedy_logprobs(
                prompts, MAX_TOKENS, NUM_LOGPROBS
            )
            states[name] = runner.collective_rpc(_pclb_state)

    for name, per_rank in states.items():
        assert all(cur_all == per_rank[0][1] for _, cur_all in per_rank), name
        assert all(stats[0] == per_rank[0][0][0] for stats, _ in per_rank), name
    assert not _remote_replicas(states["static"][0][1])
    assert _remote_replicas(states["pclb"][0][1])
    assert sum(stats[2] for stats, _ in states["pclb"]) > 0
    _check_matches_static(outputs)


async def _generate(
    engine: AsyncLLM, request_id: str, prompt_token_ids: list[int], rank: int
) -> tuple[list[int], str, Any]:
    params = SamplingParams(
        temperature=0.0,
        max_tokens=MAX_TOKENS,
        logprobs=NUM_LOGPROBS,
        ignore_eos=True,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    final = None
    async for output in engine.generate(
        request_id=request_id,
        prompt={"prompt_token_ids": prompt_token_ids},
        sampling_params=params,
        data_parallel_rank=rank,
    ):
        final = output
    assert final is not None
    c = final.outputs[0]
    return list(c.token_ids), c.text, c.logprobs


async def _dp_collective_rpc(engine: AsyncLLM, method: Callable[..., Any]) -> list[Any]:
    per_engine = await engine.engine_core.call_utility_all_async(
        "collective_rpc", method, None, (), None
    )
    return [result for workers in per_engine for result in workers]


@pytest.fixture
def fixed_moe_tiles(tmp_path, monkeypatch):
    for k_slots in REPLICA_SLOTS_PER_RANK:
        name = get_config_file_name(
            EXPERTS_PER_RANK + k_slots,
            SMALL_MOE_CONFIG["moe_intermediate_size"],
            None,
        )
        (tmp_path / name).write_text(json.dumps({"1": MOE_TILE_CONFIG}))
    monkeypatch.setenv("VLLM_TUNED_CONFIG_FOLDER", str(tmp_path))


def _moe_tile_configs(worker) -> list[dict[str, Any]]:
    [model_state] = worker.model_runner.eplb.state.model_states.values()
    return [
        try_get_optimal_moe_config(
            layer.routed_experts.w13_weight.shape,
            layer.routed_experts.w2_weight.shape,
            top_k=SMALL_MOE_CONFIG["num_experts_per_tok"],
            dtype=None,
            M=num_tokens,
        )
        for layer in model_state.model.moe_layers
        for num_tokens in (1, 512 * NUM_GPUS)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
async def test_pclb_data_parallel_matches_static_routing(
    enable_pickle, fixed_moe_tiles, k_slots
):
    """DP prefill balancing matches static routing."""
    prompts = _prompt_token_ids(num_prompts=NUM_GPUS, num_tokens=600, seed=1)
    outputs: dict[str, Any] = {}
    states: dict[str, Any] = {}
    for name, eplb_config in EPLB_CONFIGS.items():
        engine = AsyncLLM.from_engine_args(
            AsyncEngineArgs(
                model=MODEL,
                data_parallel_size=NUM_GPUS,
                all2all_backend="allgather_reducescatter",
                max_num_batched_tokens=512,
                **_engine_kwargs(eplb_config, k_slots),
            )
        )
        try:
            await engine.collective_rpc(_scale_weights)
            tiles = await _dp_collective_rpc(engine, _moe_tile_configs)
            assert tiles == [[MOE_TILE_CONFIG] * 2 * NUM_MOE_LAYERS] * NUM_GPUS, name
            outputs[name] = await asyncio.gather(
                *(
                    _generate(engine, f"{name}-{i}", prompt, i)
                    for i, prompt in enumerate(prompts)
                )
            )
            states[name] = await _dp_collective_rpc(engine, _pclb_state)
        finally:
            engine.shutdown()

    assert not _remote_replicas(states["static"][0][1])
    assert _remote_replicas(states["pclb"][0][1])
    _check_matches_static(outputs)


def _small_inkling_config(config):
    text_config = getattr(config, "text_config", config)
    text_config.update(
        {
            "num_hidden_layers": 4,
            "dense_mlp_idx": 1,
            "local_layer_ids": [0, 1, 2],
            "hidden_size": 1024,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "swa_num_attention_heads": 8,
            "swa_num_key_value_heads": 8,
            "swa_head_dim": 128,
            "intermediate_size": 256,
            "dense_intermediate_size": 1024,
            "n_routed_experts": NUM_EXPERTS,
            "num_experts_per_tok": 6,
        }
    )
    return config


def _eplb_registration(model) -> tuple[int, int, int, int, bool] | None:
    from vllm.model_executor.models.interfaces import get_mixture_of_experts_model

    moe_model = get_mixture_of_experts_model(model)
    if moe_model is None:
        return None
    return (
        moe_model.num_moe_layers,
        moe_model.num_logical_experts,
        moe_model.num_redundant_experts,
        moe_model.num_local_physical_experts,
        len(moe_model.moe_layers) == moe_model.num_moe_layers
        and all(layer.eplb_state is not None for layer in moe_model.moe_layers),
    )


def test_inkling_registers_with_eplb(vllm_runner, enable_pickle):
    """Inkling exposes its MoE layers and redundant slots to EPLB."""
    with vllm_runner(
        "thinkingmachines/Inkling-NVFP4",
        trust_remote_code=True,
        load_format="dummy",
        hf_overrides=_small_inkling_config,
        tensor_parallel_size=NUM_GPUS,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config={
            "num_redundant_experts": 2 * NUM_GPUS,
            "use_async": False,
            "communicator": "torch_nccl",
        },
        max_model_len=1024,
        enforce_eager=True,
        language_model_only=True,
    ) as runner:
        registrations = runner.apply_model(_eplb_registration)

    assert all(r == registrations[0] for r in registrations)
    num_moe_layers, *experts = registrations[0]
    assert num_moe_layers > 0
    assert experts == [NUM_EXPERTS, 2 * NUM_GPUS, PHYSICAL_SLOTS_PER_RANK, True]
