# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.models.utils import check_logprobs_close
from vllm import SamplingParams
from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode
from vllm.models.hy_v4_flash.configs import (
    SLIDING_ATTENTION,
    SPARSE_ATTENTION,
    HYV4FlashConfig,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.hy_v4 import HYV4Config
from vllm.v1.metrics.reader import Counter

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Adaptive HY4 DFly requires NVIDIA"
)


def _init_target(model):
    """Unit norms and an independent LM head make dummy outputs depend on context."""
    generator = torch.Generator().manual_seed(0)
    for name, param in model.named_parameters():
        if name.endswith("norm.weight"):
            param.data.fill_(1.0)
        elif name.endswith("lm_head.weight"):
            param.data.copy_(
                torch.randn(param.shape, generator=generator)
                * (8 / param.shape[-1] ** 0.5)
            )


def _acceptance_predictions(worker):
    estimator = worker.model_runner.speculator.acceptance_estimator
    return estimator.predictions.cpu()


def _set_verification_budget(worker, budget):
    manager = worker.model_runner.adaptive_verification
    costs = [
        (n, 2.0**n if budget == "zero" else (1.0 if n <= budget else 1e6))
        for n in range(1, 129)
    ]
    manager.set_cost_curves([(1, 0.0), (4, 0.0)], costs)


def _num_verified_tokens(model):
    return sum(
        metric.value
        for metric in model.llm.get_metrics()
        if isinstance(metric, Counter)
        and metric.name == "vllm:spec_decode_num_verified_tokens"
    )


@pytest.mark.parametrize(
    "kv_cache_dtype,draft_sample_method,engram",
    [("auto", "greedy", True), ("fp8_ds_mla", "probabilistic", False)],
)
@pytest.mark.parametrize("flash", [False, True], ids=["hy4", "flash"])
def test_dfly_adaptive_matches_target(
    vllm_runner,
    tmp_path,
    enable_pickle,
    kv_cache_dtype,
    draft_sample_method,
    engram,
    flash,
):
    """Adaptive DFly preserves target logits across variable-length graph replays."""
    config = (HYV4FlashConfig if flash else HYV4Config)(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=3,
        num_attention_heads=16 if flash else 32,
        num_key_value_heads=16 if flash else 32,
        q_lora_rank=128,
        qk_nope_head_dim=128,
        v_head_dim=128,
        max_position_embeddings=256,
        layer_types=[SPARSE_ATTENTION, SPARSE_ATTENTION, SLIDING_ATTENTION],
        mlp_layer_types=["dense"] * 3,
        sliding_window=32,
        index_topk=128 if flash else 2048,
        index_n_heads=16 if flash else 32,
        compressed_indexer_group_topk=32,
        compressed_indexer_candidate_topk=128,
        engram_layer_ids=[2] if flash and engram else None,
        engram_pad_id=0,
        engram_n_head_per_ngram=2,
        engram_n_embed_per_ngram=16,
        engram_layer_head_vocab_sizes={"2": [[17, 19], [23, 29]]},
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    if not flash:
        config.layer_types = [SPARSE_ATTENTION] * 3
        config.sliding_window = None
    config.architectures = ["HYV4FlashForCausalLM" if flash else "HYV4ForCausalLM"]
    config.update(
        dict(
            dfly_num_hidden_layers=1,
            dfly_target_index_layer=[1],
            dfly_target_kv_layers=[1],
            dfly_block_size=4,
            dfly_mask_token_id=9,
        )
    )
    config.save_pretrained(tmp_path)
    kwargs = dict(
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=256,
        max_num_batched_tokens=128,
        max_num_seqs=4,
        block_size=64,
        kv_cache_dtype=kv_cache_dtype,
        kv_cache_memory_bytes=128 * 1024 * 1024,
        gpu_memory_utilization=0.05,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        disable_log_stats=False,
        compilation_config=CompilationConfig(
            mode=CompilationMode.NONE,
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            cudagraph_capture_sizes=[1, 2, 4, 8, 16],
        ),
    )
    prompts = [[7], [11, 12, 7], list(range(10, 70))]
    sampling = SamplingParams(temperature=0, max_tokens=16, ignore_eos=True, logprobs=5)
    with vllm_runner(
        str(tmp_path),
        speculative_config=dict(
            method="dfly",
            enable_adaptive_verification=True,
            draft_sample_method=draft_sample_method,
        ),
        **kwargs,
    ) as model:
        model.llm.apply_model(_init_target)
        actual = []
        counts = []
        for budget in (128, 4, "zero"):
            model.collective_rpc(_set_verification_budget, args=(budget,))
            before = _num_verified_tokens(model)
            actual.append(model.generate_w_logprobs(prompts, sampling, use_tqdm=False))
            counts.append(_num_verified_tokens(model) - before)
        assert counts[0] > counts[1] > 0
        assert counts[2] == 0
        if draft_sample_method == "probabilistic":
            model.collective_rpc(_set_verification_budget, args=(4,))
            sampled = model.generate_w_logprobs(
                prompts,
                SamplingParams(
                    temperature=0.8, seed=17, max_tokens=16, ignore_eos=True, logprobs=5
                ),
                use_tqdm=False,
            )
            assert all(len(out[0]) == 16 for out in sampled)
        predictions = model.collective_rpc(_acceptance_predictions)[0]
        assert torch.isfinite(predictions).all()
        assert (predictions > 0).all(dim=1).sum() >= len(prompts)
        assert (predictions < 1).all()

    with vllm_runner(str(tmp_path), enforce_eager=True, **kwargs) as model:
        model.llm.apply_model(_init_target)
        expected = model.generate_w_logprobs(prompts, sampling, use_tqdm=False)
    for outputs in actual:
        check_logprobs_close(
            outputs_0_lst=expected,
            outputs_1_lst=outputs,
            name_0="target",
            name_1="adaptive-dfly",
        )
        for ref, out in zip(expected, outputs):
            for a, b, ref_lp, out_lp in zip(ref[0], out[0], ref[2], out[2]):
                assert out_lp[a].logprob == pytest.approx(ref_lp[a].logprob, abs=0.03)
                if a != b:
                    break
