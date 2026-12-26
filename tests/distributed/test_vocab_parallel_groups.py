# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`-tp.embed_tokens` and `-tp.lm_head` shard vocabulary weights across `PCP`
and `DP` subgroups."""

import pytest
import torch
import torch.multiprocessing as mp

from vllm.config import (
    CUDAGraphMode,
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
from vllm.distributed.parallel_state import check_parallel_groups_used
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.logits_processor import (
    LogitsProcessor,
    lmhead_step_capacity_context,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    DEFAULT_VOCAB_PADDING_SIZE,
    ParallelLMHead,
    VocabParallelEmbedding,
    embedding_step_capacity_context,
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
    with set_current_vllm_config(config), torch.device(device):
        initialize_model_parallel(
            tensor_model_parallel_size=tp, prefill_context_model_parallel_size=pcp
        )
        # 131 rounded to 128-row alignment gives 256, indivisible by three.
        padding = 128 if embed_tp == 3 else DEFAULT_VOCAB_PADDING_SIZE
        embedding = VocabParallelEmbedding(
            VOCAB,
            HIDDEN,
            params_dtype=dtype,
            padding_size=padding,
            prefix="model.embed_tokens",
        )
        if lm_head_tp > tp:
            with pytest.raises(
                ValueError, match=rf"No layer uses -tp\.lm_head {lm_head_tp}"
            ):
                check_parallel_groups_used()
        head = ParallelLMHead(
            VOCAB, HIDDEN, params_dtype=dtype, padding_size=padding, prefix="lm_head"
        )
        check_parallel_groups_used()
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
        _check_draft_sharing(embedding, head, tp)
        _check_packed_head(device)

        embed_owner = dp_rank * pcp + pcp_rank
        lm_owner = dp_rank
        # MM inputs can use a different number of text IDs on each replica,
        # even when all ranks dispatched to the same graph bucket.
        text_ids = torch.arange((embed_owner * 3) % 8, device=device)
        with set_forward_context(
            None,
            config,
            num_tokens=8,
            num_tokens_across_dp=torch.full((dp,), 8, dtype=torch.int32, device="cpu"),
            cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
        ):
            torch.testing.assert_close(
                embedding(text_ids), weights[text_ids], rtol=0, atol=0
            )
        shards_match = embed_tp == lm_head_tp
        tie_modes = (False, True) if shards_match else (False,)
        if shards_match:
            assert embedding.parallel_group is head.parallel_group
            assert embedding.dp_group is head.dp_group
        else:
            assert embedding.parallel_group is not head.parallel_group
            with pytest.raises(ValueError, match="mismatched vocabulary shards"):
                head.tie_weights(embedding)

        for tied in tie_modes:
            if tied:
                head.tie_weights(embedding)
                assert head.weight.data_ptr() == embedding.weight.data_ptr()
            for step in range(3):
                counts_across_dp = torch.tensor(
                    [((d * pcp) + step) % 8 for d in range(dp)],
                    dtype=torch.int32,
                    device="cpu",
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
                if n_emb == 0:
                    assert actual_emb.untyped_storage().nbytes() == 0
                with embedding_step_capacity_context(int(counts_across_dp.max())):
                    torch.testing.assert_close(
                        embedding(ids), weights[ids], atol=0, rtol=0
                    )

                n_lm = (lm_owner + step) % 8
                lm_ids = (
                    torch.arange(n_lm, dtype=torch.int64, device=device) * 23 + lm_owner
                ) % VOCAB
                lm_hidden = weights[lm_ids]
                with lmhead_step_capacity_context(
                    max((d + step) % 8 for d in range(dp))
                ):
                    logits = processor(head, lm_hidden)
                    top1 = processor.get_top_tokens(head, lm_hidden)
                    topk_ids, topk_values = processor.get_top_k_tokens(
                        head, lm_hidden, k=4
                    )
                    if tied:
                        torch.testing.assert_close(
                            processor(embedding, lm_hidden), logits
                        )
                torch.testing.assert_close(
                    logits, lm_hidden @ weights.T, atol=0, rtol=0
                )
                if not n_lm:
                    assert logits.untyped_storage().nbytes() == 0
                torch.testing.assert_close(top1, logits.argmax(dim=-1))
                _check_topk(logits, topk_ids, topk_values)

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

        top1 = processor.get_top_tokens(head, lm_hidden)
        torch.testing.assert_close(top1, full_logits.argmax(dim=-1))
        _check_topk(full_logits, *processor.get_top_k_tokens(head, lm_hidden, k=4))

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
        replicated_head.weight_loader(replicated_head.weight, weights)
        _check_dspine(head, replicated_head, dp_rank)
        _check_candidates(head, dtype, device, dp_rank)
        if (dp, pcp, tp) == (2, 1, 2):
            _check_graph_logits(dp_rank, dtype)
    cleanup_dist_env_and_memory()


def _check_graph_logits(dp_rank, dtype):
    from vllm.v1.worker.gpu.vocab_parallel import vocab_capacity_context

    # A batch large enough to require different exchanges in graph warmup
    # and eager mode. Both must restore the local rows and the vocabulary.
    vocab = 4099
    head = ParallelLMHead(
        vocab, HIDDEN, prefix="lm_head", params_dtype=dtype, bias=True
    )
    weights = torch.zeros(vocab, HIDDEN, dtype=dtype)
    weights[:, 0] = (torch.arange(vocab) % 17 - 8) / 16
    bias = ((torch.arange(vocab) % 7 - 3) / 8).to(dtype)
    head.weight_loader(head.weight, weights)
    head.weight_loader(head.bias, bias)
    processor = LogitsProcessor(vocab)
    batch = 8 - dp_rank
    hidden = torch.zeros(64, batch, HIDDEN, dtype=dtype)
    hidden[..., 0] = (torch.arange(64 * batch).view(64, batch) % 5 + dp_rank) / 4
    hidden = hidden.transpose(0, 1)
    expected = torch.nn.functional.linear(hidden, weights, bias)
    for graph in (True, False):
        with vocab_capacity_context(1, 8 * 64, graph=graph):
            actual = processor(head, hidden, head.bias)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.inference_mode()
def _check_dspine(head, replicated_head, dp_rank):
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.models.qwen3_dspine import (
        AdjacentCausalInjection,
        _score_transitions,
    )

    dtype = head.weight.dtype
    torch.manual_seed(43)
    injection = AdjacentCausalInjection(
        hidden_size=HIDDEN,
        transfer_dim=8,
        message_dim=8,
        num_layers=1,
        block_size=4,
        params_dtype=dtype,
        quant_config=None,
        eps=1e-6,
        prefix="injection",
    )
    for param in injection.parameters():
        param.uniform_(-0.3, 0.3)
    for layer in (injection.readouts[0], injection.receiver_gate):
        layer.quant_method.process_weights_after_loading(layer)
    norm = RMSNorm(HIDDEN, dtype=dtype)
    codebook = torch.randn(VOCAB, 8, dtype=dtype)
    # Different candidate IDs, including an idle replica that still owns rows.
    for batch in (1 + dp_rank % 2, dp_rank % 2):
        ids = (torch.arange(batch * 3 * 4).view(batch, 3, 4) * 37 + dp_rank) % VOCAB
        hidden = torch.randn(batch, 3, HIDDEN, dtype=dtype)
        anchors = torch.arange(batch)
        args = (codebook, ids, hidden, anchors, 0)
        with lmhead_step_capacity_context(6):
            expected = _score_transitions(injection, norm, replicated_head, *args)
            actual = _score_transitions(injection, norm, head, *args)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _check_packed_head(device):
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        amax_for_tp_weight_quant,
    )
    from vllm.model_executor.parameter import PackedvLLMParameter

    # AWQ packs eight columns per int32. The last shard may be entirely empty.
    vocab, pack = 136, 8
    head = ParallelLMHead(vocab, HIDDEN, prefix="lm_head")
    width = head.num_embeddings_per_partition // pack
    param = PackedvLLMParameter(
        data=torch.empty(HIDDEN, width, device=device, dtype=torch.int32),
        input_dim=0,
        output_dim=1,
        packed_dim=1,
        packed_factor=pack,
        weight_loader=head.weight_loader,
    )
    weights = torch.arange(
        HIDDEN * (vocab // pack), dtype=torch.int32, device=device
    ).view(HIDDEN, -1)
    param.weight_loader(param, weights)
    padded = torch.nn.functional.pad(weights, (0, width * head.tp_size - vocab // pack))
    torch.testing.assert_close(param, padded.chunk(head.tp_size, 1)[head.tp_rank])
    # Global scales on quantized draft copies must cover the same vocabulary.
    amax = amax_for_tp_weight_quant(
        param.max().float().reshape(1), True, group=head.parallel_group
    )
    torch.testing.assert_close(amax, weights.max().float().reshape(1))


def _check_draft_sharing(embedding, head, tp):
    from vllm.compilation.backends import set_model_tag
    from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
        maybe_share_target_embed,
        share_target_lm_head,
    )

    # The draft constructor sees target settings and identical layer names.
    draft = torch.nn.Module()
    with set_model_tag("eagle_head"):
        draft.embed_tokens = VocabParallelEmbedding(
            VOCAB, HIDDEN, prefix="model.embed_tokens"
        )
        draft.lm_head = ParallelLMHead(
            head.num_embeddings_per_partition * tp,
            HIDDEN,
            params_dtype=head.weight.dtype,
            padding_size=1,
            prefix="lm_head",
        )
    assert draft.embed_tokens.tp_size == draft.lm_head.tp_size == tp
    # A smaller draft vocabulary can have byte-identical local shards while
    # using different TP groups. Keep the draft's independent head.
    draft.lm_head.weight.copy_(head.weight)
    draft.has_own_lm_head = True
    assert share_target_lm_head(draft, head, None) is None
    assert draft.lm_head is not head
    draft.has_own_lm_head = False
    target = torch.nn.Module()
    target.embed_tokens = embedding
    maybe_share_target_embed(draft, draft, target)
    share_target_lm_head(draft, head, None)
    assert draft.embed_tokens is embedding
    assert draft.lm_head is head


def _check_topk(logits, ids, values):
    # torch.topk can permute tied BF16 scores across shards. Check that each
    # reported ID is distinct and has the exact corresponding top-k score.
    assert (ids.sort().values.diff(dim=-1) > 0).all()
    expected = logits.topk(ids.shape[-1]).values.float()
    torch.testing.assert_close(logits.gather(-1, ids).float(), expected, rtol=0, atol=0)
    torch.testing.assert_close(values, expected, rtol=0, atol=0)


def _check_candidates(head, dtype, device, dp_rank):
    # Distinct, strictly negative BF16-representable scores. A zero padding
    # row would win. Soft capping before argmax ties the top scores.
    weights = torch.zeros(VOCAB, HIDDEN, dtype=dtype, device=device)
    weights[:, 0] = torch.arange(VOCAB, device=device) / 128 - 2
    head.weight_loader(head.weight, weights)
    hidden = torch.zeros(1 + dp_rank % 3, HIDDEN, dtype=dtype, device=device)
    hidden[:, 0] = 1
    processor = LogitsProcessor(VOCAB)
    capped = LogitsProcessor(VOCAB, scale=2.0, soft_cap=0.1)
    draft = LogitsProcessor(VOCAB, scale=0.75, soft_cap=4.0)
    with lmhead_step_capacity_context(3):
        expected = hidden @ weights.T
        torch.testing.assert_close(
            capped.get_top_tokens(head, hidden), capped(head, hidden).argmax(-1)
        )
        for k in (4, VOCAB - 1):
            ids, values = processor.get_top_k_tokens(head, hidden, k)
            reference = expected.topk(k)
            torch.testing.assert_close(ids, reference.indices)
            torch.testing.assert_close(values, reference.values.float())
            ids, values = draft.get_top_k_tokens(head, hidden, k)
            torch.testing.assert_close(ids, reference.indices)
            torch.testing.assert_close(
                values, torch.tanh(reference.values.float() * 0.75 / 4) * 4
            )
        ids, log_probs = processor.get_top_k_tokens(
            head, hidden, 4, return_log_probs=True
        )
        reference = expected.float().log_softmax(-1).topk(4)
        torch.testing.assert_close(ids, reference.indices)
        torch.testing.assert_close(log_probs, reference.values)


@pytest.mark.skipif(
    not torch.accelerator.is_available(), reason="Requires accelerator devices"
)
@pytest.mark.parametrize(
    ("dp", "pcp", "tp", "embed_tp", "lm_head_tp"),
    [
        (2, 1, 1, 2, 2),
        (3, 1, 1, 3, 3),
        (2, 1, 2, 4, 4),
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
@pytest.mark.parametrize(("pcp", "pp"), [(2, 1), (1, 2)])
def test_vocab_parallel_groups_unbalanced_dp_server(tmp_path, cuda_graphs, pcp, pp):
    """Cross-DP vocabulary sharding handles idle ranks with PCP or async PP."""
    import json
    from concurrent.futures import ThreadPoolExecutor

    import openai

    from tests.utils import RemoteOpenAIServer

    _save_tiny_checkpoint(tmp_path)
    args = [
        "--data-parallel-size",
        "2",
        "--prefill-context-parallel-size",
        str(pcp),
        "--pipeline-parallel-size",
        str(pp),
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
    if pp > 1:
        args.append("--async-scheduling")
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
            if pp > 1:
                flags += ["-tp.lm_head", "2"]
            else:
                flags += ["-tp.embed_tokens", "4", "-tp.lm_head", "4"]
        with (
            RemoteOpenAIServer(str(tmp_path), flags) as server,
            server.get_client() as client,
        ):

            def complete(prompt, dp_rank=0):
                result = client.completions.create(
                    model=str(tmp_path),
                    prompt=prompt,
                    max_tokens=8,
                    temperature=0,
                    logprobs=5,
                    extra_headers={"X-Data-Parallel-Rank": str(dp_rank)},
                    extra_body={
                        "return_token_ids": True,
                        "ignore_eos": True,
                        "return_tokens_as_token_ids": True,
                    },
                )
                return result.choices[0].model_dump()

            results = [complete(prompt) for prompt in prompts]
            with ThreadPoolExecutor(max_workers=4) as executor:
                results.extend(
                    executor.map(complete, prompts * 2, [0, 1] * len(prompts))
                )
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
