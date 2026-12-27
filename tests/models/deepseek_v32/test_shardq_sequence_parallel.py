# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Extend token sharding without changing TP/EP weights or model outputs."""

import logging
from functools import partial
from pathlib import Path

import pytest
import regex as re
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, DeepseekV32Config

from tests.models.utils import check_logprobs_close
from vllm import SamplingParams
from vllm.outputs import CompletionOutput
from vllm.platforms import current_platform


@pytest.fixture(scope="module")
def shardq_checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("deepseek_v32_shardq")
    config = DeepseekV32Config(
        vocab_size=1024,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=16,
        kv_lora_rank=512,
        q_lora_rank=128,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        moe_intermediate_size=256,
        n_group=1,
        topk_group=1,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=512,
        max_position_embeddings=8192,
        first_k_dense_replace=1,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
    )
    config.architectures = ["DeepseekV32ForCausalLM"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = AutoModelForCausalLM.from_config(config).to(torch.bfloat16)
    weights = {}
    # Transformers stores fused experts; write the checkpoint's per-expert
    # format so the real TP/EP weight loaders are exercised on both runs.
    for name, tensor in model.state_dict().items():
        if ".experts.gate_up_proj" in name:
            prefix = name.removesuffix("gate_up_proj")
            for expert, fused in enumerate(tensor):
                gate, up = fused.chunk(2)
                weights[f"{prefix}{expert}.gate_proj.weight"] = gate.contiguous()
                weights[f"{prefix}{expert}.up_proj.weight"] = up.contiguous()
        elif ".experts.down_proj" in name:
            prefix = name.removesuffix("down_proj")
            for expert, down in enumerate(tensor):
                weights[f"{prefix}{expert}.down_proj.weight"] = down.contiguous()
        else:
            weights[name] = tensor.contiguous()
    config.save_pretrained(path)
    save_file(weights, path / "model.safetensors", metadata={"format": "pt"})
    return str(path)


@pytest.fixture(scope="module")
def shardq_mtp_checkpoint(shardq_checkpoint, tmp_path_factory):
    path = tmp_path_factory.mktemp("deepseek_v32_shardq_mtp")
    config = DeepseekV32Config.from_pretrained(shardq_checkpoint)
    config.num_nextn_predict_layers = 1
    weights = load_file(Path(shardq_checkpoint) / "model.safetensors")
    for name, tensor in list(weights.items()):
        if name.startswith("model.layers.1."):
            weights[name.replace("model.layers.1.", "model.layers.2.")] = tensor.clone()
    width = config.hidden_size
    for norm in ("enorm", "hnorm", "shared_head.norm"):
        weights[f"model.layers.2.{norm}.weight"] = torch.ones(
            width, dtype=torch.bfloat16
        )
    weights["model.layers.2.shared_head.head.weight"] = weights[
        "lm_head.weight"
    ].clone()
    # Preserve the target state in the draft input to obtain accepted tokens
    # from this small random checkpoint without a pretrained MTP model.
    weights["model.layers.2.eh_proj.weight"] = torch.cat(
        (
            torch.zeros(width, width, dtype=torch.bfloat16),
            torch.eye(width, dtype=torch.bfloat16),
        ),
        dim=1,
    )
    config.save_pretrained(path)
    save_file(weights, path / "model.safetensors", metadata={"format": "pt"})
    return str(path)


@pytest.fixture(scope="module")
def shardq_mtp_noisy_draft_checkpoint(shardq_mtp_checkpoint, tmp_path_factory):
    """MTP checkpoint whose draft head proposes the target's token for only
    about half the positions: the head's vocab rows are swapped in disjoint
    pairs over half the vocabulary, so a draft proposal survives verification
    with probability ~1/2. Adaptive verification's acceptance estimator then
    trims the draft budget below the scheduled drafts, which is exactly the
    state where the device query offsets hold per-request admitted counts
    while the host copy spreads the budget evenly (vllm#72991)."""
    path = tmp_path_factory.mktemp("deepseek_v32_shardq_mtp_noisy_draft")
    config = DeepseekV32Config.from_pretrained(shardq_mtp_checkpoint)
    weights = load_file(Path(shardq_mtp_checkpoint) / "model.safetensors")
    head = weights["model.layers.2.shared_head.head.weight"]
    # Swap the row pairs (4k, 4k+1): two of every four rows propose the wrong
    # token, so half the vocabulary fails verification wherever the target's
    # greedy pick lands in a swapped row.
    perm = torch.arange(head.shape[0])
    pairs = torch.arange(0, head.shape[0] - 1, 4)
    perm[pairs] = pairs + 1
    perm[pairs + 1] = pairs
    weights["model.layers.2.shared_head.head.weight"] = head[perm].contiguous()
    config.save_pretrained(path)
    save_file(weights, path / "model.safetensors", metadata={"format": "pt"})
    return str(path)


def _layout(worker):
    model = worker.model_runner.model.model
    layer = model.layers[0]
    return (
        model.embed_tokens.tp_size,
        layer.self_attn.num_local_heads,
        layer.self_attn.q_b_proj.tp_size,
        layer.mlp.gate_up_proj.tp_size,
        model.layers[1].mlp.is_sequence_parallel,
        model.layers[1].mlp.shared_experts.gate_up_proj.tp_size,
        {name: (tuple(p.shape), p.dtype) for name, p in model.named_parameters()},
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA sparse MLA path")
def test_dcp_replicated_queries_match_gather(
    vllm_runner, shardq_checkpoint, monkeypatch
):
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.delenv("VLLM_DCP_Q_REPLICATE", raising=False)
    prompts = [{"prompt_token_ids": [2 + i % 997 for i in range(n)]} for n in (769, 17)]
    sampling = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, logprobs=16)
    outputs = []
    for replicate in (False, True):
        with vllm_runner(
            shardq_checkpoint,
            tensor_parallel_size=2,
            decode_context_parallel_size=2,
            dcp_comm_backend="a2a",
            dcp_q_replicate=replicate,
            block_size=64,
            skip_tokenizer_init=True,
            enforce_eager=True,
            max_model_len=1024,
            max_num_seqs=2,
            gpu_memory_utilization=0.1,
            kv_cache_memory_bytes=1 << 30,
            attention_config={"backend": "FLASHMLA_SPARSE"},
        ) as runner:
            layouts = runner.llm.collective_rpc(_layout)
            assert [layout[2] for layout in layouts] == [1 if replicate else 2] * 2
            results = runner.llm.generate(prompts, sampling, use_tqdm=False)
            outputs.append(
                [
                    (list(r.outputs[0].token_ids), "", r.outputs[0].logprobs)
                    for r in results
                ]
            )
    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="DCP query gather",
        name_1="DCP replicated queries",
    )


def _check_local_execution(worker, *, sequence_parallel=True, min_tokens=1024):
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.attention.sparse_mla_attention import (
        SparseMLACommonMetadata,
    )

    model = worker.model_runner.model.model
    worker.shardq_observed_rows = []

    def check_rows(module, args, *, projection):
        metadata = get_forward_context().attn_metadata
        assert isinstance(metadata, dict)
        layer_metadata = metadata[model.layers[0].self_attn.layer_name]
        assert isinstance(layer_metadata, SparseMLACommonMetadata)
        full_rows = layer_metadata.num_actual_tokens
        local_rows = (
            (full_rows + 1) // 2
            if sequence_parallel and full_rows >= min_tokens
            else full_rows
        )
        expected = local_rows if projection == "A" else full_rows
        assert args[0].shape[0] == expected, (projection, full_rows, expected)
        worker.shardq_observed_rows.append((projection, full_rows, args[0].shape[0]))

    for layer in model.layers:
        layer.self_attn.fused_qkv_a_proj.register_forward_pre_hook(
            partial(check_rows, projection="A")
        )
        layer.self_attn.indexer.wk_weights_proj.register_forward_pre_hook(
            partial(check_rows, projection="A")
        )
        layer.self_attn.q_b_proj.register_forward_pre_hook(
            partial(check_rows, projection="B")
        )
        layer.mlp.register_forward_pre_hook(partial(check_rows, projection="MLP"))


def _observed_rows(worker):
    return worker.shardq_observed_rows


@pytest.mark.parametrize(
    (
        "quantization",
        "use_lora",
        "spec_method",
        "cudagraph_mode",
        "use_shardq",
        "kv_cache_dtype",
        "residual_sp_min_tokens",
    ),
    [
        (None, False, None, None, True, "fp8_ds_mla", 1024),
        ("fp8", False, None, None, True, "fp8_ds_mla", 1024),
        (None, True, None, None, True, "fp8_ds_mla", 1024),
        (None, False, "ngram", None, True, "fp8_ds_mla", 1024),
        (None, False, "mtp", None, True, "fp8_ds_mla", 1024),
        (None, False, "mtp", "FULL_AND_PIECEWISE", True, "fp8_ds_mla", 1024),
        (None, False, None, None, False, "auto", 1024),
        ("fp8", False, None, None, False, "fp8_ds_mla", 1024),
        (None, False, "mtp", "FULL_AND_PIECEWISE", False, "fp8_ds_mla", 1024),
        (None, False, "mtp", "FULL", False, "fp8_ds_mla", 1024),
        (None, False, None, None, True, "fp8_ds_mla", 512),
        (None, False, None, None, True, "fp8_ds_mla", 0),
    ],
    ids=[
        "bf16",
        "fp8",
        "lora",
        "ngram",
        "mtp",
        "mtp-cudagraph",
        "bf16-no-shardq",
        "fp8-no-shardq",
        "mtp-cudagraph-no-shardq",
        "mtp-cudagraph-full-fallback",
        "bf16-custom-sp-threshold",
        "bf16-no-sp",
    ],
)
def test_shardq_keeps_tp_weights_and_projects_local_rows(
    vllm_runner,
    shardq_checkpoint,
    shardq_mtp_checkpoint,
    monkeypatch,
    caplog_vllm,
    quantization,
    use_lora,
    spec_method,
    cudagraph_mode,
    use_shardq,
    kv_cache_dtype,
    residual_sp_min_tokens,
):
    """Preserve TP generation across the SP threshold, with or without ShardQ."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.setenv("VLLM_RESIDUAL_SP_MIN_TOKENS", str(residual_sp_min_tokens))
    caplog_vllm.set_level(logging.INFO, logger="vllm.v1.metrics.loggers")
    enforce_eager = cudagraph_mode is None
    speculative_config = None
    if spec_method:
        speculative_config = {"method": spec_method, "num_speculative_tokens": 3}
        if spec_method == "mtp":
            speculative_config["index_share_for_mtp_iteration"] = True
        else:
            speculative_config.update(prompt_lookup_min=1, prompt_lookup_max=3)
    shardq_min_tokens = 4 if spec_method else 64
    max_tokens = 16 if spec_method else 4
    prompts = [
        {"prompt_token_ids": [2 + i % 997 for i in range(n)]} for n in (1537, 17, 3)
    ]
    sampling = SamplingParams(
        temperature=0, max_tokens=max_tokens, ignore_eos=True, logprobs=16
    )
    outputs: list[list[CompletionOutput]] = []
    layouts = []
    sequence_parallel = not use_lora and residual_sp_min_tokens > 0
    threshold = residual_sp_min_tokens or 1024
    for max_num_batched_tokens in (threshold - 1, threshold + 1):
        with vllm_runner(
            shardq_mtp_checkpoint if spec_method == "mtp" else shardq_checkpoint,
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            all2all_backend="allgather_reducescatter",
            skip_tokenizer_init=True,
            dtype="bfloat16",
            quantization=quantization,
            enable_lora=use_lora,
            max_loras=2,
            max_lora_rank=8,
            enforce_eager=enforce_eager,
            speculative_config=speculative_config,
            disable_log_stats=False,
            cudagraph_metrics=not enforce_eager,
            compilation_config={
                "cudagraph_mode": cudagraph_mode,
                "prefill_cudagraph_capture_token_sizes": [
                    64,
                    128,
                    max_num_batched_tokens,
                ],
                "decode_cudagraph_capture_request_sizes": [1, 2, 4],
            }
            if not enforce_eager
            else None,
            max_model_len=2048,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=4,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            block_size=64,
            kv_cache_dtype=kv_cache_dtype,
            attention_config={
                "backend": "FLASHMLA_SPARSE",
                "sparse_mla_shard_q": use_shardq,
                "sparse_mla_shard_q_min_tokens": shardq_min_tokens
                if use_shardq
                else 2048,
            },
            gpu_memory_utilization=0.1,
            # A fixed KV cache keeps the test's memory the same on any GPU size.
            kv_cache_memory_bytes=1 << 30,
        ) as runner:
            caplog_vllm.clear()
            layouts.append(runner.llm.collective_rpc(_layout))
            assert all(layout[:6] == (2, 8, 2, 2, False, 2) for layout in layouts[-1])
            enabled = runner.llm.collective_rpc(
                lambda worker: (
                    worker.model_runner.model.model.use_residual_sequence_parallel,
                    worker.model_runner.model.model.layers[0].self_attn.use_shardq,
                )
            )
            assert enabled == [(sequence_parallel, use_shardq)] * 2
            if cudagraph_mode == "FULL":
                assert (
                    runner.llm.collective_rpc(
                        lambda worker: (
                            worker.model_runner.compilation_config.cudagraph_mode.name
                        )
                    )
                    == ["FULL_DECODE_ONLY"] * 2
                )
            if enforce_eager:
                runner.llm.collective_rpc(
                    partial(
                        _check_local_execution,
                        sequence_parallel=sequence_parallel,
                        min_tokens=residual_sp_min_tokens,
                    )
                )
            runs: list[CompletionOutput] = []
            for batch in (prompts, prompts[:1]):
                result = runner.llm.generate(
                    batch,
                    sampling,
                    use_tqdm=False,
                )
                runs.extend(r.outputs[0] for r in result)
            if spec_method:
                metrics = {m.name: m for m in runner.llm.get_metrics()}
                assert metrics["vllm:spec_decode_num_accepted_tokens"].value > 0
            if not enforce_eager:
                runner.llm.llm_engine.do_log_stats()
                prefill_mode = "NONE" if cudagraph_mode == "FULL" else "PIECEWISE"
                for mode in ("FULL", prefill_mode):
                    assert re.search(rf"\|\s+{mode}\s+\|", caplog_vllm.text)
            if enforce_eager:
                for rows in runner.llm.collective_rpc(_observed_rows):
                    if spec_method:
                        # Four rows are one target token plus three draft tokens.
                        assert ("A", 4, 4) in rows
                    else:
                        assert ("A", 1, 1) in rows
                    if max_num_batched_tokens >= threshold and sequence_parallel:
                        assert any(
                            p == "A" and full > local > 1 for p, full, local in rows
                        )
                    else:
                        assert all(full == local for _, full, local in rows)
            outputs.append(runs)
    assert layouts[0] == layouts[1]
    assert all(len(run.token_ids) == max_tokens for runs in outputs for run in runs)
    check_logprobs_close(
        outputs_0_lst=[(list(r.token_ids), "", r.logprobs) for r in outputs[0]],
        outputs_1_lst=[(list(r.token_ids), "", r.logprobs) for r in outputs[1]],
        name_0="Below SP threshold",
        name_1="Above SP threshold",
    )


def _instrument_indexer_build(worker):
    """Record, per step, whether the indexer's per-request decode lengths
    follow the device query offsets on ShardQ steps (the vllm#72991 invariant).

    The metadata build runs on the CPU thread every step, outside the CUDA
    graphs adaptive verification requires, so wrapping the real builder
    observes every step. Under adaptive verification only the device query
    offsets hold the per-request admitted draft counts; the host copy spreads
    the draft budget evenly across requests. The indexer's ShardQ renumbering
    must therefore track the device offsets, or the decode rows get the wrong
    request ranges and the indexer scores them against the wrong context."""
    import functools

    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerMetadataBuilder,
    )

    worker.adaptive_decode_range_ok = []

    def wrap(builder):
        original = builder.build

        @functools.wraps(original)
        def wrapped(common_prefix_len, common_attn_metadata, *args, **kwargs):
            metadata = original(
                common_prefix_len, common_attn_metadata, *args, **kwargs
            )
            if (
                metadata.prefill is not None
                and metadata.prefill.shardq_split is not None
                and metadata.decode is not None
                and metadata.decode.per_req_decode_lens is not None
            ):
                num_decodes = metadata.num_decodes
                worker.adaptive_decode_range_ok.append(
                    torch.equal(
                        metadata.decode.per_req_decode_lens[:num_decodes].cpu(),
                        common_attn_metadata.query_start_loc[: num_decodes + 1]
                        .diff()
                        .cpu(),
                    )
                )
            return metadata

        builder.build = wrapped

    for groups in worker.model_runner.attn_groups:
        for group in groups:
            builder = group.get_metadata_builder(0)
            if isinstance(builder, DeepseekV32IndexerMetadataBuilder):
                wrap(builder)


def _observed_decode_ranges(worker):
    return worker.adaptive_decode_range_ok


def test_shardq_adaptive_verification_keeps_greedy_output(
    vllm_runner,
    shardq_mtp_noisy_draft_checkpoint,
    monkeypatch,
):
    """Adaptive verification must not change greedy output on ShardQ steps.

    Regression for vllm-project/vllm#72991: the indexer's ShardQ renumbering
    read the host query offsets, which under adaptive verification spread the
    draft budget evenly across requests instead of holding the per-request
    counts admitted on device. On steps that mix a ShardQ prefill with
    adaptively trimmed decodes, that misplaced the decode rows' request
    ranges and corrupted generated tokens. The draft head of the checkpoint
    proposes the target's token for only ~half the positions, so the budget
    binds and the host/device boundaries differ; the indexer's decode ranges
    must still follow the device offsets, and spec decoding must return
    exactly the fixed-depth run's tokens."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    # The short requests prefill first and decode throughout the many steps
    # the large prompts chunk over, so those steps mix a ShardQ prefill
    # chunk with several decoding requests.
    prompts = [
        {"prompt_token_ids": [2 + i % 997 for i in range(n)]}
        for n in (17, 18, 19, 20, 21, 22, 6000, 5500)
    ]
    sampling = SamplingParams(
        temperature=0, max_tokens=48, ignore_eos=True, logprobs=16
    )
    outputs = []
    range_checks = []
    for adaptive in (False, True):
        speculative_config = {
            "method": "mtp",
            "num_speculative_tokens": 3,
            "index_share_for_mtp_iteration": True,
            "enable_adaptive_verification": adaptive,
        }
        with vllm_runner(
            shardq_mtp_noisy_draft_checkpoint,
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            all2all_backend="allgather_reducescatter",
            skip_tokenizer_init=True,
            dtype="bfloat16",
            speculative_config=speculative_config,
            disable_log_stats=False,
            cudagraph_metrics=True,
            compilation_config={
                "cudagraph_mode": "FULL_AND_PIECEWISE",
                "prefill_cudagraph_capture_token_sizes": [64, 128, 1600],
                "decode_cudagraph_capture_request_sizes": [1, 2, 4, 8],
            },
            max_model_len=8192,
            max_num_batched_tokens=1600,
            max_num_seqs=8,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            block_size=64,
            # FlashInfer's sparse MLA backend on SM100 takes fp8_e4m3, not
            # the fp8_ds_mla layout the FlashMLA arms use.
            kv_cache_dtype="fp8_e4m3",
            attention_config={
                "backend": "FLASHINFER_MLA_SPARSE",
                "sparse_mla_shard_q": True,
                "sparse_mla_shard_q_min_tokens": 4,
            },
            gpu_memory_utilization=0.1,
            kv_cache_memory_bytes=1 << 30,
        ) as runner:
            enabled = runner.llm.collective_rpc(
                lambda worker: (
                    worker.model_runner.model.model.layers[0].self_attn.use_shardq
                )
            )
            assert enabled == [True] * 2
            # The metadata build runs on the CPU thread every step, outside
            # the CUDA graphs, so the wrapped builder observes every step.
            runner.llm.collective_rpc(_instrument_indexer_build)
            result = runner.llm.generate(prompts, sampling, use_tqdm=False)
            metrics = {m.name: m for m in runner.llm.get_metrics()}
            assert metrics["vllm:spec_decode_num_accepted_tokens"].value > 0
            range_checks.append(runner.llm.collective_rpc(_observed_decode_ranges))
            outputs.append(
                [
                    (list(r.outputs[0].token_ids), "", r.outputs[0].logprobs)
                    for r in result
                ]
            )
    # ShardQ steps with decode rows ran, and on every one of them the
    # indexer's per-request decode lengths matched the device query offsets.
    for adaptive_checks in range_checks:
        for rank_checks in adaptive_checks:
            assert rank_checks, "no ShardQ step with decode rows was observed"
            assert all(rank_checks)
    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="fixed draft depth",
        name_1="adaptive verification",
    )


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm sparse MLA path")
@pytest.mark.parametrize(
    ("kv_cache_dtype", "cudagraph_mode"),
    [("auto", None), ("fp8_e4m3", None), ("auto", "FULL_AND_PIECEWISE")],
    ids=["bf16", "fp8", "bf16-cudagraph"],
)
def test_rocm_shardq_matches_head_sharded_prefill(
    vllm_runner,
    shardq_checkpoint,
    monkeypatch,
    caplog_vllm,
    kv_cache_dtype,
    cudagraph_mode,
):
    """ROCM_AITER_MLA_SPARSE token-sharded prefill (ShardQ) matches head-sharded TP."""
    from vllm.platforms.rocm import get_cdna_version

    if get_cdna_version() != 4 or torch.accelerator.device_count() < 2:
        pytest.skip("needs two gfx950 GPUs for the AITER Triton sparse MLA kernel")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA", "1")
    caplog_vllm.set_level(logging.INFO, logger="vllm.v1.metrics.loggers")
    enforce_eager = cudagraph_mode is None
    prompts = [
        {"prompt_token_ids": [2 + i % 997 for i in range(n)]} for n in (3, 17, 1537)
    ]
    sampling = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, logprobs=16)
    outputs = []
    for use_shardq in (False, True):
        with vllm_runner(
            shardq_checkpoint,
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            all2all_backend="allgather_reducescatter",
            skip_tokenizer_init=True,
            dtype="bfloat16",
            enforce_eager=enforce_eager,
            disable_log_stats=False,
            cudagraph_metrics=not enforce_eager,
            compilation_config={
                "cudagraph_mode": cudagraph_mode,
                "prefill_cudagraph_capture_token_sizes": [64, 128, 1024],
                "decode_cudagraph_capture_request_sizes": [1, 2, 4],
            }
            if not enforce_eager
            else None,
            max_model_len=2048,
            max_num_batched_tokens=1024,
            enable_chunked_prefill=True,
            max_num_seqs=4,
            block_size=64,
            kv_cache_dtype=kv_cache_dtype,
            attention_config={
                "backend": "ROCM_AITER_MLA_SPARSE",
                "sparse_mla_shard_q": use_shardq,
                "sparse_mla_shard_q_min_tokens": 64,
                "sparse_mla_shard_q_min_avg_context": 1,
            },
            gpu_memory_utilization=0.1,
        ) as runner:
            enabled = runner.llm.collective_rpc(
                lambda worker: (
                    worker.model_runner.model.model.layers[0].self_attn.use_shardq
                )
            )
            assert enabled == [use_shardq] * 2
            caplog_vllm.clear()
            result = runner.llm.generate(prompts, sampling, use_tqdm=False)
            if not enforce_eager:
                runner.llm.llm_engine.do_log_stats()
                # Unlike CUDA, ROCm does not default DeepSeek-V3.2 to breakable
                # graphs and the model has no torch.compile, so prefill is eager.
                for mode in ("FULL", "NONE"):
                    assert re.search(rf"\|\s+{mode}\s+\|", caplog_vllm.text)
            outputs.append(
                [
                    (list(r.outputs[0].token_ids), "", r.outputs[0].logprobs)
                    for r in result
                ]
            )
    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="head-sharded",
        name_1="ShardQ",
    )
