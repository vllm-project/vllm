# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Audio encoder CUDA graphs keep the outputs of the eager audio tower."""

import pytest
import torch

from vllm.assets.audio import AudioAsset
from vllm.platforms import current_platform

from ....utils import multi_gpu_test
from ...utils import check_logprobs_close

MODEL = "Qwen/Qwen3-ASR-0.6B"
PROMPT = (
    "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
    "<|im_start|>assistant\n"
)


@pytest.mark.core_model
@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA graphs")
@pytest.mark.parametrize("mm_encoder_attn_backend", ["FLASH_ATTN", "TRITON_ATTN"])
def test_qwen3_asr_audio_encoder_cudagraph(vllm_runner, mm_encoder_attn_backend):
    audios = [
        [AudioAsset(name).audio_and_sample_rate]
        for name in ("mary_had_lamb", "winning_call")
    ]
    prompts = [PROMPT] * len(audios)
    outputs = {}
    for cudagraph_mm_encoder in (False, True):
        with vllm_runner(
            MODEL,
            dtype="bfloat16",
            max_model_len=4096,
            max_num_seqs=2,
            limit_mm_per_prompt={"audio": 1},
            mm_encoder_attn_backend=mm_encoder_attn_backend,
            compilation_config={"cudagraph_mm_encoder": cudagraph_mm_encoder},
        ) as vllm_model:
            outputs[cudagraph_mm_encoder] = vllm_model.generate_greedy_logprobs(
                prompts, max_tokens=64, num_logprobs=5, audios=audios
            )

    check_logprobs_close(
        outputs_0_lst=outputs[False],
        outputs_1_lst=outputs[True],
        name_0="eager_encoder",
        name_1="cudagraph_encoder",
    )


@torch.inference_mode()
def _check_audio_dp_on_rank(worker):
    runner = worker.model_runner
    model = runner.model
    tower = model.audio_tower
    manager = runner.model_state.encoder_runner.cudagraph_manager
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(3, 128, 3000, generator=generator).to(tower.conv1.weight)
    mask = torch.arange(3000) < torch.tensor([100, 301, 37])[:, None]

    def batch(n):
        return {"input_features": features[:n], "feature_attention_mask": mask[:n]}

    counts: list[int] = []
    with tower.register_forward_pre_hook(lambda _, args: counts.append(len(args[0]))):
        eager = model.embed_multimodal(**batch(3))
        num_encoded = sum(counts)
        single = model.embed_multimodal(**batch(1))

    # One rank replays the short clip, the other falls back for 75 tokens.
    before = manager.get_cumulative_stats()
    short, long = manager.execute(batch(2))
    after = manager.get_cumulative_stats()
    (short_only,) = manager.execute(batch(1))

    # Keep the reference batches the same shape as each shard. BF16 audio
    # embeddings can change when the packed transformer length changes.
    project = model.multi_modal_projector
    pair = project(tower(features[::2].contiguous(), [100, 37]))
    middle = project(tower(features[1:2], [301]))
    assert torch.equal(eager[0], pair[:25])
    assert torch.equal(eager[1], middle)
    assert torch.equal(eager[2], pair[25:])
    assert torch.equal(single[0], project(tower(features[:1], [100])))
    assert torch.equal(short, short_only)
    assert torch.equal(long, middle)
    return (
        num_encoded,
        sum(counts) - num_encoded,
        after["graph_hits"] - before["graph_hits"],
        after["graph_misses"] - before["graph_misses"],
    )


@multi_gpu_test(num_gpus=2)
def test_qwen2_audio_encoder_data_parallel(vllm_runner, enable_pickle):
    with vllm_runner(
        "Qwen/Qwen2-Audio-7B-Instruct",
        tensor_parallel_size=2,
        mm_encoder_tp_mode="data",
        mm_encoder_attn_backend="TRITON_ATTN",
        max_model_len=4096,
        max_num_seqs=2,
        limit_mm_per_prompt={"audio": 3},
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "NONE",
            "cudagraph_mm_encoder": True,
            "encoder_cudagraph_token_budgets": [64],
        },
    ) as vllm_model:
        mm_config = vllm_model.llm.llm_engine.model_config.multimodal_config
        assert mm_config.mm_encoder_tp_mode == "data"
        stats = vllm_model.collective_rpc(_check_audio_dp_on_rank)
        assert sorted(stats) == [(1, 1, 0, 1), (2, 0, 1, 0)]
