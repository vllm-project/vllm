# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import partial

import pytest

from tests.models.utils import (
    TokensTextLogprobs,
    check_logprobs_close,
    check_logprobs_shift,
)
from tests.utils import multi_gpu_test
from vllm import SamplingParams
from vllm.outputs import CompletionOutput
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.hy_v4 import HYV4Config


def _keep_ihc_rows_replicated(worker):
    worker.model_runner.model.model.ihc_sequence_parallel = False


def _check_ihc_rows(worker, sequence_parallel):
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.attention.sparse_mla_attention import (
        SparseMLACommonMetadata,
    )

    model = worker.model_runner.model.model
    world = get_tensor_model_parallel_world_size()
    worker.ihc_token_rows = []
    current_rows = 0

    def begin_step(module, args, kwargs):
        nonlocal current_rows
        positions = kwargs["positions"] if "positions" in kwargs else args[1]
        current_rows = positions.shape[-1]

    def check_rows(layer, module, args):
        metadata = get_forward_context().attn_metadata
        assert isinstance(metadata, dict)
        layer_metadata = metadata[layer.self_attn.mla_attn.layer_name]
        assert isinstance(layer_metadata, SparseMLACommonMetadata)
        expected = (
            (current_rows + world - 1) // world
            if sequence_parallel and current_rows >= 1024
            else current_rows
        )
        assert args[0].shape[0] == expected, (
            "iHC token rows",
            current_rows,
            expected,
            args[0].shape[0],
        )
        worker.ihc_token_rows.append(
            (current_rows, expected, layer_metadata.shardq is not None)
        )

    model.register_forward_pre_hook(begin_step, with_kwargs=True)
    for layer in model.layers:
        # The fused boundaries replace the pre layers when the op is built.
        # The ROCm decoder layer has no fused boundaries.
        for boundary, hc_layer in (
            (getattr(layer, "ihc_attn_boundary", None), layer.hc_attn_layer),
            (getattr(layer, "ihc_mlp_boundary", None), layer.hc_mlp_layer),
        ):
            (boundary or hc_layer.hc_pre).register_forward_pre_hook(
                partial(check_rows, layer)
            )


@pytest.mark.parametrize("enforce_eager", [True, False])
def test_ihc_shards_rows_and_preserves_generation(
    vllm_runner, tmp_path, monkeypatch, enforce_eager
):
    """Shard iHC rows with and without ShardQ and preserve generation."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    backend = "FLASHMLA_SPARSE"
    num_heads = 32
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx950

        if not on_gfx950():
            pytest.skip("fp8_ds_mla sparse MLA requires gfx950")
        monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
        backend = "ROCM_AITER_MLA_SPARSE"
        # ROCm ShardQ needs fewer than 16 heads per rank.
        num_heads = 16
    config = HYV4Config(
        vocab_size=1024,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=num_heads,
        num_key_value_heads=num_heads,
        q_lora_rank=128,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        index_n_heads=32,
        indexer_types=["full", "shared"],
        layer_types=["deepseek_sparse_attention"] * 2,
        max_position_embeddings=4096,
        num_nextn_predict_layers=0,
    )
    config.architectures = ["HYV4ForCausalLM"]
    config.save_pretrained(tmp_path)
    prompts = [
        {"prompt_token_ids": [2 + i % 997 for i in range(n)]} for n in (3073, 17, 3)
    ]
    sampling = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, logprobs=16)
    outputs: list[list[CompletionOutput]] = []
    modes = [(False, False), (True, False), (True, True)]
    for sequence_parallel, use_shardq in modes:
        with vllm_runner(
            str(tmp_path),
            load_format="dummy",
            skip_tokenizer_init=True,
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            dtype="bfloat16",
            enforce_eager=enforce_eager,
            max_model_len=4096,
            max_num_batched_tokens=1025,
            max_num_seqs=4,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            block_size=64,
            kv_cache_dtype="fp8_ds_mla",
            attention_config={
                "backend": backend,
                "sparse_mla_shard_q": use_shardq,
                "sparse_mla_shard_q_min_tokens": 64,
            },
            gpu_memory_utilization=0.1,
        ) as runner:
            if not sequence_parallel:
                runner.llm.collective_rpc(_keep_ihc_rows_replicated)
            if enforce_eager:
                runner.llm.collective_rpc(
                    partial(_check_ihc_rows, sequence_parallel=sequence_parallel)
                )
            runs: list[CompletionOutput] = []
            for batch in (prompts, prompts[:1]):
                result = runner.llm.generate(batch, sampling, use_tqdm=False)
                runs.extend(r.outputs[0] for r in result)
            outputs.append(runs)
            if enforce_eager:
                observed = runner.llm.collective_rpc(
                    lambda worker: worker.ihc_token_rows
                )
                assert all(
                    any(
                        (full > local) == sequence_parallel and shardq == use_shardq
                        for full, local, shardq in rows
                        if full >= 1024
                    )
                    for rows in observed
                ), "iHC SP and attention ShardQ were not selected independently"
    for (_, use_shardq), runs in zip(modes[1:], outputs[1:]):
        check_logprobs_close(
            outputs_0_lst=[(list(r.token_ids), r.text, r.logprobs) for r in outputs[0]],
            outputs_1_lst=[(list(r.token_ids), r.text, r.logprobs) for r in runs],
            name_0="replicated",
            name_1=f"sequence-parallel, shardq={use_shardq}",
        )


@multi_gpu_test(num_gpus=2)
@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="HY4 Flash PCP requires NVIDIA CUDA"
)
@pytest.mark.parametrize(
    "graph_mode", ["NONE", "PIECEWISE", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"]
)
def test_flash_pcp_preserves_generation(vllm_runner, tmp_path, monkeypatch, graph_mode):
    """PCP preserves chunks, pool completion and idle ranks during graph replay."""
    from tests.models.test_pp_equivalence import LOAD_FORMAT, LoaderInWorkers
    from vllm.compilation.cuda_graph import CUDAGraphLogging
    from vllm.models.hy_v4_flash.configs import (
        SLIDING_ATTENTION,
        SPARSE_ATTENTION,
        HYV4FlashConfig,
    )

    graph_stats = []
    observe = CUDAGraphLogging.observe

    def record_graph_stats(logger, stat):
        graph_stats.append(stat)
        observe(logger, stat)

    monkeypatch.setattr(CUDAGraphLogging, "observe", record_graph_stats)
    config = HYV4FlashConfig(
        vocab_size=1024,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=256,
        routed_expert_hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=32,
        num_key_value_heads=32,
        swa_num_attention_heads=64,
        q_lora_rank=128,
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        index_topk=512,
        compressed_indexer_group_topk=128,
        compressed_indexer_candidate_topk=512,
        layer_types=[SPARSE_ATTENTION] * 2 + [SLIDING_ATTENTION] * 2,
        mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
        indexer_types=["full"] * 4,
        engram_layer_ids=[2],
        engram_pad_id=0,
        engram_n_embed_per_ngram=32,
        engram_n_head_per_ngram=2,
        engram_layer_head_vocab_sizes={"2": [[101, 103], [107, 109]]},
        max_position_embeddings=4096,
        num_nextn_predict_layers=0,
    )
    config.architectures = ["HYV4FlashForCausalLM"]
    config.save_pretrained(tmp_path)
    prompts = [
        {"prompt_token_ids": [2 + i % 997 for i in range(n)]} for n in (1537, 19, 1)
    ]
    sampling = SamplingParams(temperature=0, max_tokens=12, ignore_eos=True, logprobs=8)
    outputs = []
    for pcp_size in (1, 2):
        graph_stats.clear()
        with vllm_runner(
            str(tmp_path),
            load_format=LOAD_FORMAT,
            worker_extension_cls=f"{LoaderInWorkers.__module__}.LoaderInWorkers",
            skip_tokenizer_init=True,
            prefill_context_parallel_size=pcp_size,
            distributed_executor_backend="mp",
            dtype="bfloat16",
            enforce_eager=pcp_size == 1 or graph_mode == "NONE",
            compilation_config={
                "cudagraph_mode": graph_mode if pcp_size > 1 else "NONE",
                "cudagraph_capture_sizes": [1, 2, 4, 16, 128, 256],
            },
            max_model_len=4096,
            max_num_batched_tokens=257,
            max_num_seqs=4,
            block_size=64,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            gpu_memory_utilization=0.1,
            cudagraph_metrics=True,
            disable_log_stats=False,
        ) as runner:
            runs: list[TokensTextLogprobs] = []
            for batch in (prompts, prompts[:1]):
                result = runner.llm.generate(batch, sampling, use_tqdm=False)
                runs.extend(
                    (
                        list(r.outputs[0].token_ids),
                        r.outputs[0].text,
                        r.outputs[0].logprobs,
                    )
                    for r in result
                )
            outputs.append(runs)
    expected_mode = "FULL" if graph_mode.startswith("FULL") else graph_mode
    assert any(
        stat.runtime_mode == expected_mode and stat.num_unpadded_tokens > 1
        for stat in graph_stats
    )
    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="PCP1",
        name_1="PCP2",
        always_check_logprobs=True,
    )
    assert all(len(run[0]) == 12 for mode in outputs for run in mode)
    check_logprobs_shift(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="PCP1",
        name_1="PCP2",
        num_logprobs=8,
        max_mean_shift=0.02,
        max_shift=0.05,
    )
