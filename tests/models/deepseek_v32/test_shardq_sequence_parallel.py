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
from transformers import AutoModelForCausalLM, DeepseekV32Config, PreTrainedConfig

from tests.models.utils import check_logprobs_close, check_logprobs_shift
from vllm import SamplingParams
from vllm.outputs import CompletionOutput
from vllm.platforms import current_platform


def save_deepseek_moe_checkpoint(config: PreTrainedConfig, path: Path) -> str:
    """Save seeded weights using per-expert checkpoint names for TP/EP loading."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = AutoModelForCausalLM.from_config(config).to(torch.bfloat16)
    weights = {}
    # Transformers stores fused experts. The checkpoint uses per-expert tensors.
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
    return save_deepseek_moe_checkpoint(config, path)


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
            max_model_len=780,
            max_num_seqs=2,
            # The short prompt prefills densely beside the first one's decode.
            max_num_batched_tokens=780,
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


def _check_local_execution(
    worker, *, sequence_parallel=True, min_tokens=1024, local_projections=("A",)
):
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
        expected = local_rows if projection in local_projections else full_rows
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


def test_parallel_groups_match_tp(vllm_runner, shardq_checkpoint, monkeypatch):
    """Compare uneven and mixed steps with different query and KV owners."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.setenv("VLLM_RESIDUAL_SP_MIN_TOKENS", "0")
    # The second prompt shares a step with the first prompt's decode.
    prompts = [
        {"prompt_token_ids": [2 + i % 997 for i in range(n)]} for n in (1537, 1536)
    ]
    sampling = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, logprobs=16)

    def run(*, pcp=1, q_pcp=1, dcp=1, indexer_dcp=1):
        with vllm_runner(
            shardq_checkpoint,
            tensor_parallel_size=2 // pcp,
            prefill_context_parallel_size=pcp,
            prefill_context_parallel_group_sizes={"q_proj": q_pcp, "attention": q_pcp},
            decode_context_parallel_size=dcp,
            decode_context_parallel_group_sizes={"indexer": indexer_dcp},
            dcp_comm_backend="ag_rs",
            cp_kv_cache_interleave_size=4 if pcp > 1 else 1,
            skip_tokenizer_init=True,
            enforce_eager=True,
            dtype="bfloat16",
            max_model_len=2048,
            max_num_seqs=4,
            max_num_batched_tokens=1537,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            block_size=64,
            gpu_memory_utilization=0.1,
            kv_cache_memory_bytes=1 << 30,
            kv_cache_dtype="fp8_ds_mla",
            attention_config={"backend": "FLASHMLA_SPARSE"},
        ) as runner:
            llm = runner.llm
            if pcp == 1:
                layouts = llm.collective_rpc(_layout)
                assert [layout[2] for layout in layouts] == [2 // q_pcp] * 2
                llm.collective_rpc(
                    partial(
                        _check_local_execution,
                        sequence_parallel=q_pcp == 2,
                        local_projections=("A", "B"),
                    )
                )
            outputs = llm.generate(prompts, sampling, use_tqdm=False)
            if pcp == 1:
                for rows in llm.collective_rpc(_observed_rows):
                    assert ("B", 1537, 1537 if q_pcp == 1 else 769) in rows
                    assert ("B", 1, 1) in rows
        completions = [output.outputs[0] for output in outputs]
        return [(list(c.token_ids), "", c.logprobs) for c in completions]

    reference = run()
    for name, sizes in (
        ("Attention DCP", {"dcp": 2}),
        ("Indexer DCP", {"indexer_dcp": 2}),
        ("Token-sharded Q", {"q_pcp": 2}),
        ("PCP with DCP", {"pcp": 2, "dcp": 2, "indexer_dcp": 2}),
        ("PCP with indexer DCP", {"pcp": 2, "indexer_dcp": 2}),
    ):
        check_logprobs_close(
            outputs_0_lst=reference,
            outputs_1_lst=run(**sizes),
            name_0="TP",
            name_1=name,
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


@pytest.fixture(scope="module")
def shared_indexer_checkpoint(shardq_mtp_checkpoint, tmp_path_factory):
    """Layer 1 reuses layer 0's top-k, as IndexShare checkpoints do."""
    path = tmp_path_factory.mktemp("deepseek_v32_shared_indexer")
    config = DeepseekV32Config.from_pretrained(shardq_mtp_checkpoint)
    config.indexer_types = ["full", "shared"]
    weights = load_file(Path(shardq_mtp_checkpoint) / "model.safetensors")
    config.save_pretrained(path)
    save_file(
        {
            name: tensor
            for name, tensor in weights.items()
            if not name.startswith("model.layers.1.self_attn.indexer.")
        },
        path / "model.safetensors",
        metadata={"format": "pt"},
    )
    return str(path)


def _record_gathered_contexts(worker):
    """Record, per target layer forward, the leading decode tokens of the DCP
    ShardQ gathered context its tokens attend (None: the DCP path)."""
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.attention.sparse_mla_attention import (
        SparseMLACommonMetadata,
    )

    layers = worker.model_runner.model.model.layers
    worker.gathered_contexts = [[] for _ in layers]

    def record(module, args, *, layer_name, seen):
        metadata = get_forward_context().attn_metadata
        assert isinstance(metadata, dict)
        layer_metadata = metadata[layer_name]
        assert isinstance(layer_metadata, SparseMLACommonMetadata)
        context = layer_metadata.dcp_gathered_context
        seen.append(context and context.num_decode_tokens)

    for layer, seen in zip(layers, worker.gathered_contexts):
        layer.self_attn.q_b_proj.register_forward_pre_hook(
            partial(record, layer_name=layer.self_attn.layer_name, seen=seen)
        )


def _gathered_contexts(worker):
    return worker.gathered_contexts


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100)
    or torch.accelerator.device_count() < 2,
    reason="DCP ShardQ needs 2 SM100 GPUs",
)
@pytest.mark.parametrize(
    ("spec_method", "enforce_eager"),
    [(None, True), ("mtp", False)],
    ids=["eager", "mtp-cudagraph"],
)
def test_dcp_shardq_layer_reusing_top_k_attends_its_own_kv(
    vllm_runner,
    shared_indexer_checkpoint,
    monkeypatch,
    spec_method,
    enforce_eager,
):
    """Under DCP, a ShardQ layer reusing another layer's top-k (IndexShare)
    attends its own KV: logprobs match the DCP path through chunked and mixed
    decode/prefill steps, prefix hits, and steps whose requests exceed the
    gathered-context workspace and so keep the DCP path. MTP drafts stay as
    acceptable as on the DCP path."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    # An in-process engine steps only once every prompt is queued, so the
    # request grouping, and with it each step's path, repeats from run to run.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    num_logprobs = 16

    def tokens(n, seed):
        return [2 + (seed + 7 * i) % 997 for i in range(n)]

    long = tokens(3000, 0)
    # (prompts, whether their prefill steps attend a gathered context, whether
    # to score every prompt position, which keeps the prefix cache unread)
    batches = [
        # The short requests decode while the long one's second chunk prefills
        # over its first chunk's KV.
        ([tokens(3, 1), tokens(17, 2), tokens(1537, 3)], True, True),
        ([long], True, False),
        # Prefix hits that together exceed the workspace's 68 pages.
        ([long[:2944] + tokens(56, seed) for seed in (4, 5)], False, False),
        ([long[:1024] + tokens(600, 6)], True, False),
        # The long request's last chunk shares a step with the short one's first,
        # whose context has fewer pages than the long one's top-k spans.
        ([tokens(3000, 7), tokens(900, 8)], True, False),
    ]
    outputs: list[list[tuple]] = []
    acceptance: list[tuple[float, float]] = []
    for use_shardq in (False, True):
        runs: list[tuple] = []
        with vllm_runner(
            shared_indexer_checkpoint,
            skip_tokenizer_init=True,
            tensor_parallel_size=2,
            decode_context_parallel_size=2,
            # ShardQ is on by default. Asking for it explicitly would stop a
            # revision without support at startup, before the check below.
            prefill_context_parallel_group_sizes={} if use_shardq else {"attention": 1},
            enable_expert_parallel=True,
            all2all_backend="allgather_reducescatter",
            dtype="bfloat16",
            enforce_eager=enforce_eager,
            speculative_config={"method": spec_method, "num_speculative_tokens": 3}
            if spec_method
            else None,
            disable_log_stats=False,
            max_model_len=4096,
            max_num_batched_tokens=1024,
            max_num_seqs=4,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            block_size=64,
            kv_cache_dtype="fp8_e4m3",
            attention_config={
                "backend": "FLASHINFER_MLA_SPARSE",
                "sparse_mla_shard_q_min_tokens": 64,
            },
            gpu_memory_utilization=0.1,
        ) as runner:
            layers = runner.llm.collective_rpc(
                lambda worker: [
                    (layer.self_attn.indexer is not None, layer.self_attn.use_shardq)
                    for layer in worker.model_runner.model.model.layers
                ]
            )
            assert layers == [[(True, use_shardq), (False, use_shardq)]] * 2
            # CUDA graph replays do not run module hooks.
            if enforce_eager:
                runner.llm.collective_rpc(_record_gathered_contexts)
            num_seen, mixed = 0, False
            for prompts, attends_gathered_context, score_prompt in batches:
                result = runner.llm.generate(
                    [{"prompt_token_ids": prompt} for prompt in prompts],
                    SamplingParams(
                        temperature=0,
                        max_tokens=8,
                        ignore_eos=True,
                        logprobs=num_logprobs,
                        prompt_logprobs=num_logprobs if score_prompt else None,
                    ),
                    use_tqdm=False,
                )
                runs.extend(
                    (
                        list(r.outputs[0].token_ids),
                        "",
                        r.outputs[0].logprobs,
                        *([r.prompt_logprobs] if score_prompt else []),
                    )
                    for r in result
                )
                if not enforce_eager:
                    continue
                seen, *other_ranks = runner.llm.collective_rpc(_gathered_contexts)
                assert all(rank == seen for rank in other_ranks)
                # The layer without an indexer attends every gathered context.
                assert seen[0] == seen[1]
                new, num_seen = seen[0][num_seen:], len(seen[0])
                assert any(context is not None for context in new) == (
                    use_shardq and attends_gathered_context
                )
                mixed |= any(new)
            if enforce_eager:
                assert mixed == use_shardq
            if spec_method:
                metrics = {m.name: m.value for m in runner.llm.get_metrics()}
                accepted = metrics["vllm:spec_decode_num_accepted_tokens"]
                assert accepted > 0
                acceptance.append(
                    (
                        accepted / metrics["vllm:spec_decode_num_draft_tokens"],
                        1 + accepted / metrics["vllm:spec_decode_num_drafts"],
                    )
                )
        outputs.append(runs)
    # Both paths read the same fp8 KV, so their logprobs differ only by rounding.
    check_logprobs_shift(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="DCP",
        name_1="DCP ShardQ",
        num_logprobs=num_logprobs,
        max_mean_shift=0.02,
        max_shift=0.2,
    )
    check_logprobs_close(
        outputs_0_lst=[run[:3] for run in outputs[0]],
        outputs_1_lst=[run[:3] for run in outputs[1]],
        name_0="DCP",
        name_1="DCP ShardQ",
    )
    if spec_method:
        (dcp_rate, dcp_length), (shardq_rate, shardq_length) = acceptance
        print(
            f"MTP acceptance rate / mean length: DCP {dcp_rate:.3f} / "
            f"{dcp_length:.2f}, DCP ShardQ {shardq_rate:.3f} / {shardq_length:.2f}"
        )
        assert shardq_rate >= 0.9 * dcp_rate
        assert shardq_length >= 0.9 * dcp_length
