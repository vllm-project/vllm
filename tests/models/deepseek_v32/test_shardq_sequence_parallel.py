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
from vllm.config import (
    ModelConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_cutedsl
from vllm.utils.torch_utils import set_default_torch_dtype


@pytest.mark.parametrize(
    "q,attn,dcp,indexer", [(2, 4, 1, 1), (4, 1, 1, 1), (4, 4, 4, 4), (4, 4, 1, 4)]
)
def test_q_proj_requires_full_tp_and_replicated_caches(q, attn, dcp, indexer):
    from vllm.models.deepseek_v32.attention import DeepseekV32Attention

    config = VllmConfig()
    config.parallel_config = ParallelConfig(
        distributed_executor_backend="mp",
        tensor_parallel_size=4,
        prefill_context_parallel_group_sizes={"q_proj": q, "attention": attn},
        decode_context_parallel_size=dcp,
        decode_context_parallel_group_sizes={"indexer": indexer},
    )
    with pytest.raises(ValueError, match="pcp.q_proj"):
        DeepseekV32Attention(config, DeepseekV32Config(), "layers.0.self_attn")


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA sparse MLA path")
def test_dcp_requires_attention_pcp_across_tp(dist_init, tmp_path):
    from vllm.models.deepseek_v32.attention import DeepseekV32Attention

    hf_config = DeepseekV32Config(architectures=["DeepseekV32ForCausalLM"])
    hf_config.save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(str(tmp_path), skip_tokenizer_init=True)
    )
    config.parallel_config = ParallelConfig(
        distributed_executor_backend="mp",
        tensor_parallel_size=4,
        prefill_context_parallel_group_sizes={"attention": 2},
        decode_context_parallel_size=2,
    )
    config.cache_config.cache_dtype = "fp8_ds_mla"
    with (
        set_current_vllm_config(config),
        set_default_torch_dtype(torch.bfloat16),
        pytest.raises(ValueError, match="pcp.attention and dcp must both equal tp"),
    ):
        DeepseekV32Attention(
            config,
            hf_config,
            "layers.0.self_attn",
            topk_indices_buffer=torch.empty((1, 2048), dtype=torch.int32),
        )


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


@pytest.fixture
def shardq_runner(vllm_runner, monkeypatch):
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    return partial(
        vllm_runner,
        tensor_parallel_size=2,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=2048,
        max_num_seqs=4,
        enable_chunked_prefill=True,
        block_size=64,
        gpu_memory_utilization=0.1,
    )


def _ep_options(mode, max_tokens):
    return dict(
        max_num_batched_tokens=max_tokens,
        enable_expert_parallel=True,
        all2all_backend="allgather_reducescatter",
        enforce_eager=mode is None,
        disable_log_stats=False,
        cudagraph_metrics=mode is not None,
        compilation_config=None
        if mode is None
        else {
            "cudagraph_mode": mode,
            "prefill_cudagraph_capture_token_sizes": [64, 128, max_tokens],
            "decode_cudagraph_capture_request_sizes": [1, 2, 4],
        },
    )


def _generate(llm, lengths, max_tokens=4):
    prompts = [{"prompt_token_ids": [2 + i % 997 for i in range(n)]} for n in lengths]
    sampling = SamplingParams(
        temperature=0, max_tokens=max_tokens, ignore_eos=True, logprobs=16
    )
    outputs = [r.outputs[0] for r in llm.generate(prompts, sampling, use_tqdm=False)]
    assert all(len(r.token_ids) == max_tokens for r in outputs)
    return [(list(r.token_ids), "", r.logprobs) for r in outputs]


def _uses_shardq(worker):
    return (
        worker.model_runner.model.model.layers[0].self_attn.parallel_group is not None
    )


def _query_tp_size(worker):
    return worker.model_runner.model.model.layers[0].self_attn.q_b_proj.tp_size


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA sparse MLA path")
def test_dcp_replicated_queries_match_gather(
    vllm_runner, shardq_checkpoint, monkeypatch
):
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    outputs = []
    for q_tp in (2, 1):
        with vllm_runner(
            shardq_checkpoint,
            tensor_parallel_size=2,
            tensor_parallel_group_sizes={"q_proj": q_tp},
            decode_context_parallel_size=2,
            dcp_comm_backend="a2a",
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
            assert runner.llm.collective_rpc(_query_tp_size) == [q_tp] * 2
            outputs.append(_generate(runner.llm, (769, 17)))
    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="DCP query gather",
        name_1="DCP replicated queries",
    )


def _check_layout(worker, *, sequence_parallel, use_shardq, cudagraph_mode):
    model = worker.model_runner.model.model
    layer = model.layers[0]
    assert model.embed_tokens.tp_size == layer.mlp.gate_up_proj.tp_size == 2
    assert layer.self_attn.num_local_heads == 8
    assert _query_tp_size(worker) == 2
    assert model.layers[1].mlp.is_sequence_parallel is False
    assert model.layers[1].mlp.shared_experts.gate_up_proj.tp_size == 2
    assert model.use_residual_sequence_parallel == sequence_parallel
    assert _uses_shardq(worker) == use_shardq
    if cudagraph_mode == "FULL":
        assert (
            worker.model_runner.compilation_config.cudagraph_mode.name
            == "FULL_DECODE_ONLY"
        )
    return {name: (tuple(p.shape), p.dtype) for name, p in model.named_parameters()}


def _check_local_execution(worker, *, local_projections, min_tokens=1024):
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
        expected = (
            (full_rows + 1) // 2
            if projection in local_projections and full_rows >= min_tokens
            else full_rows
        )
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
    shardq_runner,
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
    outputs = []
    layouts = []
    sequence_parallel = not use_lora and residual_sp_min_tokens > 0
    pcp_sizes = {} if use_shardq else {"attention": 1}
    threshold = residual_sp_min_tokens or 1024
    for max_num_batched_tokens in (threshold - 1, threshold + 1):
        with shardq_runner(
            shardq_mtp_checkpoint if spec_method == "mtp" else shardq_checkpoint,
            quantization=quantization,
            enable_lora=use_lora,
            max_loras=2,
            max_lora_rank=8,
            speculative_config=speculative_config,
            **_ep_options(cudagraph_mode, max_num_batched_tokens),
            enable_prefix_caching=True,
            kv_cache_dtype=kv_cache_dtype,
            attention_config={
                "backend": "FLASHMLA_SPARSE",
                "sparse_mla_shard_q_min_tokens": shardq_min_tokens
                if use_shardq
                else 2048,
            },
            prefill_context_parallel_group_sizes=pcp_sizes,
            gpu_memory_utilization=0.1,
            kv_cache_memory_bytes=1 << 30,
        ) as runner:
            caplog_vllm.clear()
            check = partial(
                _check_layout,
                sequence_parallel=sequence_parallel,
                use_shardq=use_shardq,
                cudagraph_mode=cudagraph_mode,
            )
            layouts.append(runner.llm.collective_rpc(check))
            if enforce_eager:
                runner.llm.collective_rpc(
                    partial(
                        _check_local_execution,
                        local_projections=("A",) if sequence_parallel else (),
                        min_tokens=residual_sp_min_tokens,
                    )
                )
            runs = _generate(runner.llm, [1537, 17, 3], max_tokens)
            runs.extend(_generate(runner.llm, [1537], max_tokens))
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
                    decode = 4 if spec_method else 1
                    assert ("A", decode, decode) in rows
                    if max_num_batched_tokens >= threshold and sequence_parallel:
                        assert any(
                            p == "A" and full > local > 1 for p, full, local in rows
                        )
                    else:
                        assert all(full == local for _, full, local in rows)
            outputs.append(runs)
    assert layouts[0] == layouts[1]
    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="Below SP threshold",
        name_1="Above SP threshold",
    )


def test_parallel_groups_match_tp(shardq_runner, shardq_checkpoint, monkeypatch):
    """Compare uneven and mixed steps with different query and KV owners."""
    monkeypatch.setenv("VLLM_RESIDUAL_SP_MIN_TOKENS", "0")

    def run(*, pcp=1, q_pcp=1, dcp=1, indexer_dcp=1):
        with shardq_runner(
            shardq_checkpoint,
            tensor_parallel_size=2 // pcp,
            prefill_context_parallel_size=pcp,
            prefill_context_parallel_group_sizes={"q_proj": q_pcp, "attention": q_pcp},
            decode_context_parallel_size=dcp,
            decode_context_parallel_group_sizes={"indexer": indexer_dcp},
            dcp_comm_backend="ag_rs",
            cp_kv_cache_interleave_size=4 if pcp > 1 else 1,
            enable_prefix_caching=False,
            enforce_eager=True,
            max_num_batched_tokens=1537,
            kv_cache_memory_bytes=1 << 30,
            kv_cache_dtype="fp8_ds_mla",
            attention_config={"backend": "FLASHMLA_SPARSE"},
        ) as runner:
            llm = runner.llm
            if pcp == 1:
                assert llm.collective_rpc(_query_tp_size) == [2 // q_pcp] * 2
                local = ("A", "B") if q_pcp == 2 else ()
                llm.collective_rpc(
                    partial(_check_local_execution, local_projections=local)
                )
            # The second prompt shares a step with the first prompt's decode.
            results = _generate(llm, [1537, 1536])
            if pcp == 1:
                for rows in llm.collective_rpc(_observed_rows):
                    assert ("B", 1537, 1537 if q_pcp == 1 else 769) in rows
                    assert ("B", 1, 1) in rows
            return results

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


def _use_glm53_decode(worker):
    from vllm.model_executor.layers.attention.attention import get_attention_context
    from vllm.models.deepseek_v32.nvidia.glm53_decode.attention import Glm53DsaDecode

    worker.glm53_decode_tokens = []

    def route(attn):
        stock, decode = attn.forward, Glm53DsaDecode(attn)

        def forward(positions, hidden_states, **kwargs):
            tokens = hidden_states.shape[0]
            metadata = get_attention_context(attn.layer_name)[0]
            if metadata.num_decode_tokens != tokens:
                return stock(positions, hidden_states, **kwargs)
            worker.glm53_decode_tokens.append(tokens)
            return decode(positions, hidden_states)

        attn.forward = forward

    for layer in worker.model_runner.model.model.layers:
        route(layer.self_attn)


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(90)
    or not has_cutedsl(),
    reason="Requires Hopper CuTe DSL",
)
def test_glm53_decode_matches_stock(shardq_runner, shardq_checkpoint):
    """GLM-5.3's decode attention drives the stock module's projections and backend."""
    with shardq_runner(
        shardq_checkpoint,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_num_batched_tokens=2048,
        kv_cache_memory_bytes=1 << 30,
        kv_cache_dtype="fp8_ds_mla",
        attention_config={"backend": "FLASHMLA_SPARSE"},
    ) as runner:
        stock = _generate(runner.llm, [1537, 17, 3], max_tokens=8)
        runner.llm.collective_rpc(_use_glm53_decode)
        specialized = _generate(runner.llm, [1537, 17, 3], max_tokens=8)
        for tokens in runner.llm.collective_rpc(lambda w: w.glm53_decode_tokens):
            assert 3 in tokens
    check_logprobs_close(
        outputs_0_lst=stock,
        outputs_1_lst=specialized,
        name_0="Stock decode",
        name_1="GLM-5.3 decode",
    )


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm sparse MLA path")
@pytest.mark.parametrize(
    ("kv_cache_dtype", "cudagraph_mode"),
    [("auto", None), ("fp8_e4m3", None), ("auto", "FULL_AND_PIECEWISE")],
    ids=["bf16", "fp8", "bf16-cudagraph"],
)
def test_rocm_shardq_matches_head_sharded_prefill(
    shardq_runner,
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
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA", "1")
    caplog_vllm.set_level(logging.INFO, logger="vllm.v1.metrics.loggers")
    enforce_eager = cudagraph_mode is None
    outputs = []
    for use_shardq in (False, True):
        with shardq_runner(
            shardq_checkpoint,
            **_ep_options(cudagraph_mode, 1024),
            kv_cache_dtype=kv_cache_dtype,
            attention_config={
                "backend": "ROCM_AITER_MLA_SPARSE",
                "sparse_mla_shard_q_min_tokens": 64,
                "sparse_mla_shard_q_min_avg_context": 1,
            },
            prefill_context_parallel_group_sizes={"attention": 2 if use_shardq else 1},
        ) as runner:
            assert runner.llm.collective_rpc(_uses_shardq) == [use_shardq] * 2
            caplog_vllm.clear()
            outputs.append(_generate(runner.llm, [3, 17, 1537]))
            if not enforce_eager:
                runner.llm.llm_engine.do_log_stats()
                # Unlike CUDA, ROCm does not default DeepSeek-V3.2 to breakable
                # graphs and the model has no torch.compile, so prefill is eager.
                for mode in ("FULL", "NONE"):
                    assert re.search(rf"\|\s+{mode}\s+\|", caplog_vllm.text)
    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="head-sharded",
        name_1="ShardQ",
    )
