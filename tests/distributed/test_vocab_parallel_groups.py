# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`-tp.embed_tokens` and `-tp.lm_head` shard vocabulary weights across `PCP`
and `DP` subgroups."""

import pytest
import torch
import torch.multiprocessing as mp

from vllm.config import (
    ParallelConfig,
    ParallelGroup,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port

VOCAB, HIDDEN = 131, 32


def _layer_worker(rank, dp, pcp, tp, embed_tp, lm_head_tp, port, dtype):
    torch.accelerator.set_device_index(rank)
    device = torch.device(current_platform.device_type, rank)
    dp_rank = rank // (pcp * tp)
    pcp_rank = (rank // tp) % pcp
    group_sizes = {}
    if embed_tp != tp:
        group_sizes[ParallelGroup.EMBED_TOKENS] = embed_tp
    if lm_head_tp != tp:
        group_sizes[ParallelGroup.LM_HEAD] = lm_head_tp
    config = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=tp,
            prefill_context_parallel_size=pcp,
            data_parallel_size=dp,
            data_parallel_rank=dp_rank,
            distributed_executor_backend="mp",
            enable_expert_parallel=True,
            tensor_parallel_group_sizes=group_sizes,
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=64,
            is_encoder_decoder=False,
            max_num_batched_tokens=64,
            max_num_seqs=8,
        ),
    )
    init_distributed_environment(
        world_size=dp * pcp * tp,
        rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        local_rank=rank,
        backend=current_platform.dist_backend,
    )
    lm_dp = config.parallel_config.lm_head_dp_size
    with set_current_vllm_config(config), torch.device(device):
        initialize_model_parallel(
            tensor_model_parallel_size=tp, prefill_context_model_parallel_size=pcp
        )
        embedding = VocabParallelEmbedding(
            VOCAB, HIDDEN, params_dtype=dtype, prefix="model.embed_tokens"
        )
        head = ParallelLMHead(VOCAB, HIDDEN, params_dtype=dtype, prefix="lm_head")
        replicated_head = ParallelLMHead(
            VOCAB, HIDDEN, params_dtype=dtype, prefix="aux_head", disable_tp=True
        )
        assert replicated_head.tp_size == 1
        assert (embedding.tp_size, head.tp_size) == (embed_tp, lm_head_tp)

        processor = LogitsProcessor(VOCAB)
        values = torch.arange(VOCAB * HIDDEN, device=device).reshape(VOCAB, HIDDEN)
        weights = ((values % 17 - 8) / 16).to(dtype)
        embedding.weight_loader(embedding.weight, weights)
        head.weight_loader(head.weight, weights)

        embed_owner = dp_rank * pcp + pcp_rank
        lm_owner = dp_rank
        shards_match = embed_tp == lm_head_tp
        tie_modes = (False, True) if shards_match else (False,)
        if not shards_match:
            with pytest.raises(ValueError, match="mismatched vocabulary shards"):
                head.tie_weights(embedding)

        for tied in tie_modes:
            if tied:
                head.tie_weights(embedding)
                assert head.weight.data_ptr() == embedding.weight.data_ptr()
            for step in range(3):
                counts_across_dp = torch.tensor(
                    [((d * pcp) + step) % 8 for d in range(dp)], dtype=torch.int32
                )
                n_emb = int(counts_across_dp[dp_rank])
                ids = (
                    torch.arange(n_emb, dtype=torch.int64, device=device) * 19
                    + embed_owner
                ) % VOCAB
                with set_forward_context(
                    None,
                    config,
                    num_tokens=n_emb,
                    num_tokens_across_dp=counts_across_dp if dp > 1 else None,
                ):
                    actual_emb = embedding(ids)
                torch.testing.assert_close(actual_emb, weights[ids], atol=0, rtol=0)

                n_lm = (lm_owner + step) % 8
                lm_ids = (
                    torch.arange(n_lm, dtype=torch.int64, device=device) * 23 + lm_owner
                ) % VOCAB
                lm_hidden = weights[lm_ids]
                logits = processor(head, lm_hidden)
                torch.testing.assert_close(
                    logits, lm_hidden @ weights.T, atol=0, rtol=0
                )

        torch.manual_seed(7)
        weights = torch.randn(VOCAB, HIDDEN, dtype=dtype, device=device) * 0.01
        embedding.weight_loader(embedding.weight, weights)
        is_tied = shards_match and head.weight.data_ptr() == embedding.weight.data_ptr()
        if not is_tied:
            head.weight_loader(head.weight, weights)

        ids = (torch.arange(5, device=device) + embed_owner * 11) % VOCAB
        torch.testing.assert_close(embedding(ids), weights[ids], atol=0, rtol=0)

        lm_ids = (torch.arange(5, device=device) + lm_owner * 11) % VOCAB
        lm_hidden = weights[lm_ids]
        reference = (lm_hidden.float() @ weights.float().T).to(dtype)
        full_logits = processor(head, lm_hidden)
        torch.testing.assert_close(full_logits, reference, atol=2e-5, rtol=0.02)

        if lm_dp == 1:
            top1 = processor.get_top_tokens(head, lm_hidden)
            torch.testing.assert_close(top1, full_logits.argmax(dim=-1))
            topk_ids, _ = processor.get_top_k_tokens(head, lm_hidden, k=4)
            torch.testing.assert_close(topk_ids, full_logits.topk(4, dim=-1).indices)

        if current_platform.is_cuda():
            graph_ids = torch.tensor(
                [embed_owner % VOCAB, 130, 0], dtype=torch.int64, device=device
            )
            graph_hidden = weights[
                torch.tensor([lm_owner % VOCAB, 64, 1], device=device)
            ].clone()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                processor(head, graph_hidden)
                embedding(graph_ids)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured_emb = embedding(graph_ids)
                captured_logits = processor(head, graph_hidden)
            new_ids = torch.tensor(
                [130, (embed_owner + 1) % VOCAB, 65],
                dtype=torch.int64,
                device=device,
            )
            new_lm_ids = torch.tensor(
                [129, (lm_owner + 3) % VOCAB, 42],
                dtype=torch.int64,
                device=device,
            )
            graph_ids.copy_(new_ids)
            graph_hidden.copy_(weights[new_lm_ids])
            graph.replay()
            torch.testing.assert_close(captured_emb, weights[new_ids], atol=0, rtol=0)
            ref_graph = (weights[new_lm_ids].float() @ weights.float().T).to(dtype)
            torch.testing.assert_close(captured_logits, ref_graph, atol=2e-5, rtol=0.02)
    cleanup_dist_env_and_memory()


@pytest.mark.skipif(
    not torch.accelerator.is_available(), reason="Requires accelerator devices"
)
@pytest.mark.parametrize(
    ("dp", "pcp", "tp", "embed_tp", "lm_head_tp"),
    [
        (2, 1, 1, 2, 2),
        (4, 1, 1, 2, 2),
        (4, 1, 1, 4, 2),
        (1, 2, 2, 4, 4),
        (2, 2, 1, 4, 2),
        (2, 2, 2, 8, 8),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_vocab_parallel_groups_layers(dp, pcp, tp, embed_tp, lm_head_tp, dtype):
    """Cover DP subgroups, untied asymmetric sizes, PCPxTP, and full DPxPCPxTP."""
    if torch.accelerator.device_count() < dp * pcp * tp:
        pytest.skip(f"Requires {dp * pcp * tp} GPUs")
    mp.spawn(
        _layer_worker,
        args=(dp, pcp, tp, embed_tp, lm_head_tp, get_open_port(), dtype),
        nprocs=dp * pcp * tp,
    )


def _save_tiny_checkpoint(tmp_path):
    from transformers import DeepseekV2Config, DeepseekV2ForCausalLM

    torch.manual_seed(7)
    config = DeepseekV2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=64,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        topk_method="greedy",
        n_group=1,
        topk_group=1,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    model = DeepseekV2ForCausalLM(config)
    model.save_pretrained(tmp_path)
    del model


@pytest.mark.skipif(torch.accelerator.device_count() < 2, reason="Requires >= 2 GPUs")
def test_vocab_parallel_groups_pcp_generation(tmp_path):
    """`-tp.embed_tokens 2 -tp.lm_head 2` under PCP=2 keeps prompt_logprobs."""
    from vllm import LLM, SamplingParams

    _save_tiny_checkpoint(tmp_path)
    outputs = []
    for enabled in (False, True):
        group_sizes = {"embed_tokens": 2, "lm_head": 2} if enabled else {}
        llm = LLM(
            model=str(tmp_path),
            dtype="bfloat16",
            enforce_eager=True,
            max_model_len=128,
            max_num_batched_tokens=64,
            max_num_seqs=8,
            prefill_context_parallel_size=2,
            enable_expert_parallel=True,
            tensor_parallel_group_sizes=group_sizes,
            skip_tokenizer_init=True,
            gpu_memory_utilization=0.2,
            moe_backend="triton",
        )
        try:
            requests = [{"prompt_token_ids": [1, 10, 21] * n} for n in (1, 3, 7)]
            result = llm.generate(
                requests,
                SamplingParams(
                    temperature=0,
                    max_tokens=8,
                    prompt_logprobs=1,
                    ignore_eos=True,
                ),
            )
            outputs.append([item.outputs[0].token_ids for item in result])
        finally:
            del llm
            cleanup_dist_env_and_memory()
    assert outputs[0] == outputs[1]


@pytest.mark.skipif(torch.accelerator.device_count() < 4, reason="Requires >= 4 GPUs")
@pytest.mark.parametrize("cuda_graphs", [False, True])
def test_vocab_parallel_groups_unbalanced_dp_server(tmp_path, cuda_graphs):
    """Cross-DP+PCP (`-tp.embed_tokens 4 -tp.lm_head 4`) handles idle DP and graphs."""
    import json
    from concurrent.futures import ThreadPoolExecutor

    import openai

    from tests.utils import RemoteOpenAIServer

    _save_tiny_checkpoint(tmp_path)
    args = [
        "--data-parallel-size",
        "2",
        "--prefill-context-parallel-size",
        "2",
        "--tensor-parallel-size",
        "1",
        "--enable-expert-parallel",
        "--enforce-eager",
        "--skip-tokenizer-init",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "128",
        "--max-num-batched-tokens",
        "64",
        "--max-num-seqs",
        "8",
        "--gpu-memory-utilization",
        "0.03",
        "--kv-cache-memory-bytes",
        "67108864",
        "--moe-backend",
        "triton",
    ]
    prompts = [[1, 10, 21] * n for n in (1, 3, 7)]
    if cuda_graphs:
        args.remove("--enforce-eager")
        args += [
            "--compilation-config",
            json.dumps(
                {
                    "mode": 0,
                    "cudagraph_mode": "FULL_DECODE_ONLY",
                    "cudagraph_capture_sizes": [1, 2, 4, 8],
                }
            ),
        ]
    outputs = []
    for enabled in (False, True):
        flags = list(args)
        if enabled:
            flags += ["-tp.embed_tokens", "4", "-tp.lm_head", "4"]
        with (
            RemoteOpenAIServer(str(tmp_path), flags) as server,
            server.get_client() as client,
        ):

            def complete(prompt):
                result = client.completions.create(
                    model=str(tmp_path),
                    prompt=prompt,
                    max_tokens=8,
                    temperature=0,
                    logprobs=5,
                    extra_body={
                        "return_token_ids": True,
                        "ignore_eos": True,
                        "return_tokens_as_token_ids": True,
                    },
                )
                return result.choices[0].model_dump()

            results = [complete(prompt) for prompt in prompts]
            with ThreadPoolExecutor(max_workers=4) as executor:
                results.extend(executor.map(complete, prompts * 2))
            outputs.append(results)
            if enabled:
                with pytest.raises(openai.BadRequestError, match="Prompt logprobs"):
                    client.completions.create(
                        model=str(tmp_path),
                        prompt=prompts[0],
                        max_tokens=1,
                        extra_body={"prompt_logprobs": 1},
                    )
                complete(prompts[0])
    for baseline, candidate in zip(*outputs):
        assert baseline["token_ids"] == candidate["token_ids"]
        torch.testing.assert_close(
            torch.tensor(baseline["logprobs"]["token_logprobs"]),
            torch.tensor(candidate["logprobs"]["token_logprobs"]),
            atol=0.01,
            rtol=0,
        )
