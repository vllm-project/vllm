# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.config import KVTransferConfig
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.models.deepseek_v41 import attention as attention_module
from vllm.models.deepseek_v41.amd import model as amd_model_module
from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention
from vllm.models.deepseek_v41.compressor import CompressorStateCache
from vllm.models.deepseek_v41.decoder_replay_layers import (
    DecoderReplayLayers,
    ReplayBatch,
)
from vllm.models.deepseek_v41.nvidia import model as model_module
from vllm.platforms import current_platform


@pytest.mark.parametrize(
    "cache_cls",
    [
        attention_module.DeepseekV4Attention,
        attention_module.DeepseekV4IndexerCache,
        CompressorStateCache,
    ],
)
def test_cache_specs_declare_tp_replication(cache_cls):
    cache_config = SimpleNamespace(block_size=64, cache_dtype="fp8_ds_mla")
    state = SimpleNamespace(
        cache_config=cache_config,
        is_kv_source=True,
        kv_cache_dtype="fp8_ds_mla",
        head_dim=512,
        kv_cache_torch_dtype=torch.uint8,
        dtype=torch.uint8,
        compress_ratio=2,
        kv_page_alignment=576,
        compressed_bytes_per_token=584,
        sparse_logits=True,
        rocm_mxfp4=False,
        block_size=8,
        state_dim=1024,
    )
    if cache_cls is CompressorStateCache:
        state.dtype = torch.float32
    elif cache_cls is attention_module.DeepseekV4Attention:
        state.get_compressed_kv_cache_spec = MethodType(
            cache_cls.get_compressed_kv_cache_spec, state
        )
    spec = cache_cls.get_kv_cache_config(
        state, SimpleNamespace(cache_config=cache_config)
    ).spec
    assert spec.max_tp_shards == 1


@pytest.mark.distributed(num_gpus=8)
@pytest.mark.skipif(
    not current_platform.is_cuda() or current_platform.device_count() < 8,
    reason="Requires eight CUDA GPUs",
)
@pytest.mark.parametrize("pp_size,dp_size", [(2, 1), (1, 2)], ids=["pp-pcp", "dp-pcp"])
def test_pcp_generates_with_pipeline_or_data_parallelism(pp_size, dp_size):
    """PCP composes with PP or DP through real-weight serving and generation."""
    from tests.utils import RemoteOpenAIServer

    model = os.getenv("MODEL_NAME", "deepseek-ai/DeepSeek-V4.1-Flash")
    args = f"""
        --language-model-only --tokenizer-mode deepseek_v41
        --tensor-parallel-size 2 --prefill-context-parallel-size 2
        --pipeline-parallel-size {pp_size} --data-parallel-size {dp_size}
        --enable-expert-parallel --all2all-backend allgather_reducescatter
        --distributed-executor-backend mp --attention-backend FLASHMLA_SPARSE_DSV41
        --moe-backend marlin --engram-config {{"cpu_offload":true}}
        --kv-cache-dtype fp8_ds_mla --block-size 64
        --max-model-len 4096 --max-num-batched-tokens 512 --max-num-seqs 8
        --enable-chunked-prefill --no-enable-prefix-caching --no-swa-bounded-replay
        --enforce-eager --no-async-scheduling
    """.split()
    env: dict[str, str] = {}
    if pp_size > 1:
        env["VLLM_PP_LAYER_PARTITION"] = "14,26"
    with (
        RemoteOpenAIServer(model, args, env_dict=env, max_wait_seconds=1200) as server,
        server.get_client(timeout=300) as client,
    ):
        for rank in range(dp_size):
            response = client.completions.create(
                model=model,
                prompt="A lighthouse guides ships through the night. " * 129,
                temperature=0,
                max_tokens=8,
                extra_body={"ignore_eos": True},
                extra_headers=(
                    {"X-data-parallel-rank": str(rank)} if dp_size > 1 else None
                ),
            )
            assert len(response.choices) == 1
            assert response.choices[0].finish_reason == "length"
            assert response.choices[0].text
            assert response.usage is not None
            assert response.usage.completion_tokens == 8


@pytest.mark.parametrize(
    "pcp_size,pcp_partitioned", [(1, False), (2, False), (2, True)]
)
def test_replay_kv_publishes_all_pcp_owners(pcp_size, pcp_partitioned, monkeypatch):
    """The KV-only source publishes the same rank-major payload as attention."""
    effective_pcp = pcp_size if pcp_partitioned else 1
    kv, latent = torch.arange(6).view(2, 3).float(), torch.ones(2, 3)
    positions = torch.tensor([10, 11])
    cache_kv = torch.cat([kv + 10 * rank for rank in range(effective_pcp)])
    cache_latent = torch.cat([latent + rank for rank in range(effective_pcp)])
    cache_positions = torch.cat(
        [positions + 10 * rank for rank in range(effective_pcp)]
    )
    slots = torch.arange(2 * effective_pcp)
    slots[1] = -1  # APC replay rows must keep their PAD slots.
    metadata = SimpleNamespace(
        slot_mapping=slots[:2],
        cache_slot_mapping=slots if pcp_partitioned else None,
        cache_positions=cache_positions if pcp_partitioned else None,
        block_size=64,
        pcp_partitioned=pcp_partitioned,
    )
    gather = Mock(side_effect=[cache_kv, cache_latent])
    monkeypatch.setattr(
        attention_module, "get_pcp_group", lambda: SimpleNamespace(all_gather=gather)
    )
    insert = Mock()
    monkeypatch.setattr(
        torch.ops._C, "fused_deepseek_v4_kv_rope_insert", insert, raising=False
    )
    compressor, indexer = Mock(return_value=latent), Mock(owns_k=True)
    rotary = SimpleNamespace(cos_sin_cache=torch.empty(0))
    layer = SimpleNamespace(
        use_pcp=pcp_size > 1,
        _run_parallel_input_projections=lambda hidden: (hidden, None, None),
        _split_qkv_and_norm=lambda projected: (None, None, kv),
        swa_cache_layer=SimpleNamespace(
            prefix="swa", kv_cache=torch.empty(0), block_size=64
        ),
        compressor=compressor,
        indexer=indexer,
        rotary_emb=rotary,
        indexer_rotary_emb=rotary,
        kv_mxfp8=False,
    )
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={"swa": metadata},  # type: ignore[dict-item]
        slot_mapping={},
    )
    with override_forward_context(context):
        attention_module.DeepseekV4Attention.forward_kv(layer, positions, kv)
    torch.testing.assert_close(insert.call_args.args[0], cache_kv)
    torch.testing.assert_close(insert.call_args.args[2], slots)
    torch.testing.assert_close(insert.call_args.args[3], cache_positions)
    for publish in (compressor.insert_cache, indexer._produce_k):
        torch.testing.assert_close(publish.call_args.args[0], cache_latent)
        torch.testing.assert_close(publish.call_args.args[1], cache_positions)
    assert gather.call_count == (2 if pcp_partitioned else 0)


@pytest.mark.parametrize("model_module", [model_module, amd_model_module])
@pytest.mark.parametrize(
    "pcp_size,use_ep", [(1, False), (2, True), (2, False), (4, False)]
)
@pytest.mark.parametrize("use_sp", [False, True])
def test_pcp_gathers_routing_ids_once_after_local_input_preparation(
    model_module, pcp_size, use_ep, use_sp, monkeypatch
):
    """Embedding keeps local IDs; all decoder layers receive aligned routing IDs."""
    is_amd = model_module is amd_model_module
    gather = Mock(side_effect=lambda ids, dim: torch.cat([ids] * pcp_size, dim=dim))
    monkeypatch.setattr(
        model_module, "get_pcp_group", lambda: SimpleNamespace(all_gather=gather)
    )
    monkeypatch.setattr(
        model_module,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(model_module, "is_forward_context_available", lambda: False)
    monkeypatch.setattr(model_module, "sp_shard", lambda tensor: tensor[::2])
    monkeypatch.setattr(
        model_module, "sp_all_gather", lambda tensor: tensor.repeat_interleave(2, dim=0)
    )
    monkeypatch.setattr(
        torch.ops.vllm if is_amd else model_module,
        "hc_collapse_triton",
        lambda hidden, mix: hidden,
    )
    embed = Mock(side_effect=lambda ids: ids[:, None].float())
    run_layers = Mock(
        side_effect=lambda layer_ids, hidden, *args, **kwargs: (
            (hidden, None, None, None, hidden, [], None, False)
            if is_amd
            else (hidden, None, None, None, hidden)
        )
    )
    model = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp_size, enable_expert_parallel=use_ep
        ),
        use_native_mega_moe=False,
        use_sequence_parallel=use_sp,
        engram_hash=None,
        embed_input_ids=embed,
        start_layer=0,
        decoder_replay_start=2,
        decoder_replay_layers=None,
        aux_hidden_state_layers=(),
        _mtp_hidden_buffer=None,
        _run_layers=run_layers,
        _link_mono=lambda: None,
        _collapse=lambda hidden, *args: hidden,
        norm=lambda hidden: hidden,
    )
    for offset in (0, 10):
        local_ids = torch.tensor([3, 7, 11, 15]) + offset
        model_module.DeepseekV4Model.forward(model, local_ids, torch.arange(4), None)
        assert embed.call_args.args[0] is local_ids
        routing_ids = local_ids[::2] if use_sp else local_ids
        needs_gather = pcp_size > 1 and not use_ep
        if needs_gather:
            torch.testing.assert_close(gather.call_args.args[0], routing_ids)
            routing_ids = routing_ids.repeat(pcp_size)
        torch.testing.assert_close(run_layers.call_args.args[3], routing_ids)
    assert gather.call_count == 2 * int(needs_gather)
    if pcp_size == 2 and not use_ep and not use_sp and not is_amd:
        replay = Mock(return_value=(embed(local_ids), embed(local_ids)))
        replay.replay_batch = object()
        model.decoder_replay_layers = replay
        model_module.DeepseekV4Model.forward(model, local_ids, torch.arange(4), None)
        torch.testing.assert_close(replay.call_args.args[2], local_ids)


@pytest.mark.parametrize("rows", [[], [0, 3]])
def test_pcp_replay_pads_inputs_and_scatters_only_real_rows(rows):
    """Empty peers still run padded layers without overwriting real outputs."""
    hidden = torch.arange(4, dtype=torch.float32)[:, None]

    def run_layers(values):
        assert values.shape == (4, 1)
        torch.testing.assert_close(values[: len(rows)], hidden[rows])
        assert not values[len(rows) :].count_nonzero()
        return (values + 1,)

    layers = DecoderReplayLayers(2, run_layers, lambda *args: None, set(), "swa")
    layers.replay_batch = ReplayBatch(
        torch.tensor(rows, dtype=torch.int64),
        ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={}),
        num_padded=4,
    )
    (output,) = layers(hidden)
    expected = torch.zeros_like(hidden)
    expected[rows] = hidden[rows] + 1
    torch.testing.assert_close(output, expected)


def test_pcp_replay_gathers_compacted_routing_ids(monkeypatch):
    gather = Mock(side_effect=lambda ids, dim: ids.repeat(2))
    monkeypatch.setattr(
        model_module, "get_pcp_group", lambda: SimpleNamespace(all_gather=gather)
    )
    run_layers = Mock(side_effect=lambda _, hidden, *args: (hidden,) * 5)
    model = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=2, enable_expert_parallel=False
        ),
        decoder_replay_layers=SimpleNamespace(replay_batch=object()),
        decoder_replay_start=1,
        end_layer=2,
        aux_hidden_state_layers=(),
        _run_layers=run_layers,
        _collapse=lambda hidden, *args: hidden,
    )
    values = torch.tensor([3, 7])
    model_module.DeepseekV4Model._run_replay_layers(model, *([values] * 7))
    torch.testing.assert_close(run_layers.call_args.args[3], values.repeat(2))


@pytest.mark.parametrize("method,adaptive", [("mtp", False), ("dspark", True)])
def test_pcp_rejects_speculation_other_than_fixed_length_dspark(method, adaptive):
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        quant_config=None,
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=2,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
        speculative_config=SimpleNamespace(
            use_dspark=lambda: method == "dspark",
            enable_adaptive_verification=adaptive,
        ),
    )
    with pytest.raises(NotImplementedError, match="fixed-length DSpark"):
        model_module.DeepseekV4Model(vllm_config=config)


@pytest.mark.parametrize(
    "overrides,pp_size,is_cuda,error",
    [
        ({}, 1, True, None),
        ({"kv_connector": "NixlConnector"}, 1, True, None),
        (
            {
                "kv_connector": "NixlConnector",
                "kv_connector_extra_config": {"transfer_mode": "push"},
            },
            1,
            True,
            "NIXL pull connector",
        ),
        ({"kv_connector": "NixlPushConnector"}, 1, True, "NIXL pull connector"),
        (
            {"kv_connector_module_path": "custom_connector"},
            1,
            True,
            "built-in connector",
        ),
        ({"kv_buffer_device": "cpu"}, 1, True, "kv_buffer_device"),
        ({}, 2, True, "PP=1"),
        ({}, 1, False, "requires CUDA"),
    ],
)
def test_pcp_nixl_pull_config(
    default_vllm_config, monkeypatch, overrides, pp_size, is_cuda, error
):
    config = default_vllm_config
    config.parallel_config.prefill_context_parallel_size = 2
    config.parallel_config.pipeline_parallel_size = pp_size
    config.parallel_config.data_parallel_size = 2
    config.scheduler_config.async_scheduling = True
    config.kv_transfer_config = KVTransferConfig(
        kv_role="kv_producer",
        **(
            {"kv_connector": "NixlPullConnector", "kv_buffer_device": "cuda"}
            | overrides
        ),
    )
    monkeypatch.setattr(current_platform, "is_cuda", lambda: is_cuda)

    if error is None:
        model_module._validate_pcp_kv_transfer(config)
    else:
        with pytest.raises(NotImplementedError, match=error):
            model_module._validate_pcp_kv_transfer(config)


@pytest.mark.parametrize(
    "extra,overrides,is_cuda,accepted",
    [
        ({}, {}, True, True),
        ({"transfer_mode": "layerwise"}, {}, True, True),
        ({}, {}, False, False),
        ({}, {"kv_buffer_device": "cpu"}, True, False),
        ({}, {"kv_connector_module_path": "custom_connector"}, True, False),
    ],
    ids=["default", "layerwise", "non-cuda", "cpu-buffer", "custom-connector"],
)
def test_pcp_mooncake_config(
    default_vllm_config, monkeypatch, extra, overrides, is_cuda, accepted
):
    config = default_vllm_config
    config.parallel_config.prefill_context_parallel_size = 2
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="MooncakeConnector",
        kv_role="kv_producer",
        kv_connector_extra_config=extra,
        **({"kv_buffer_device": "cuda"} | overrides),
    )
    monkeypatch.setattr(current_platform, "is_cuda", lambda: is_cuda)

    if accepted:
        model_module._validate_pcp_kv_transfer(config)
    else:
        with pytest.raises(NotImplementedError, match="requires CUDA"):
            model_module._validate_pcp_kv_transfer(config)


def _rocm_pcp_config():
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        quant_config=None,
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=2,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
        speculative_config=None,
        kv_transfer_config=None,
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        kernel_config=SimpleNamespace(moe_backend="auto", monokernel=False),
    )


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("cache_config", "enable_prefix_caching", True),
        ("kernel_config", "moe_backend", "aiter_mega_moe"),
        ("kernel_config", "monokernel", True),
    ],
)
def test_rocm_pcp_rejects_unsupported_configurations(section, field, value):
    config = _rocm_pcp_config()
    amd_model_module._validate_pcp_config(config)
    setattr(getattr(config, section), field, value)
    with pytest.raises(NotImplementedError, match="PP=DP=DCP=1"):
        amd_model_module.DeepseekV4Model(vllm_config=config)


def test_rocm_pcp_attention_skips_stream_overlap_path(monkeypatch):
    """The ROCm overlap path caches the compressor latent without the PCP gather."""
    attention = object.__new__(DeepseekV41ROCMAiterMLAAttention)
    torch.nn.Module.__init__(attention)
    attention.use_pcp = True
    attention.indexer = object()
    attention.aux_stream_list = [object()]
    base_forward = Mock(side_effect=lambda positions, hidden, *args: hidden)
    monkeypatch.setattr(attention_module.DeepseekV4Attention, "forward", base_forward)
    monkeypatch.setattr(
        "vllm.models.deepseek_v41.amd.rocm.current_platform.enable_multi_stream_overlap",
        lambda *args: True,
    )
    hidden_states = torch.ones(2, 4)
    with override_forward_context(
        ForwardContext(no_compile_layers={}, attn_metadata=None, slot_mapping={})
    ):
        assert attention(torch.arange(2), hidden_states) is hidden_states
    base_forward.assert_called_once()


@pytest.mark.parametrize(
    ("ep", "tp", "dp", "pcp", "expected"),
    [
        (True, 2, 1, 2, True),
        (True, 2, 1, 1, False),
        (False, 2, 1, 2, False),
        (True, 1, 1, 2, False),
    ],
)
def test_use_sequence_parallel_enables_for_pcp(ep, tp, dp, pcp, expected):
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            enable_expert_parallel=ep,
            tensor_parallel_size=tp,
            data_parallel_size=dp,
            prefill_context_parallel_size=pcp,
        ),
        kernel_config=SimpleNamespace(moe_backend="auto"),
    )
    assert model_module._use_sequence_parallel(cfg) is expected


@pytest.mark.parametrize("rows_list", [[], [0, 2, 3]])
def test_sp_replay_handles_sharded_and_late_aux_outputs(monkeypatch, rows_list):
    """Two-rank TP simulation verifies exact gather/scatter, padding, and late aux."""
    import vllm.models.deepseek_v41.decoder_replay_layers as drl

    monkeypatch.setattr(drl.envs, "VLLM_MOE_SKIP_PADDING", True)

    # Full unsharded inputs (4 tokens, 2 TP ranks -> sp_chunk=2 each).
    full_h = torch.arange(8, dtype=torch.float32).view(4, 2)
    full_pre = torch.arange(4, dtype=torch.float32).view(4, 1) * 10
    pos = torch.arange(4)
    ids = torch.arange(4)
    rows = torch.tensor(rows_list, dtype=torch.int64)
    num_padded = 3  # non-multiple of tp_size=2 -> padded to 4 (2 per TP rank)

    def _shard(x, rank):
        if x.shape[0] % 2:
            x = torch.nn.functional.pad(x, (0, 0) * (x.ndim - 1) + (0, 1))
        return x.chunk(2, dim=0)[rank]

    expected_full_h = full_h[rows] if rows_list else full_h[:0]
    expected_full_pre = full_pre[rows] if rows_list else full_pre[:0]
    expected_ar = [
        expected_full_h,
        expected_full_pre,
        expected_full_pre,
        expected_full_pre,
        expected_full_h,
    ]
    ar_inputs: dict[int, list[torch.Tensor]] = {0: [], 1: []}
    ag_inputs: dict[int, list[torch.Tensor]] = {0: [], 1: []}

    for tp_rank in (0, 1):
        ar_queue = iter(expected_ar)

        def _ar(x, _q=ar_queue, _r=tp_rank):
            ar_inputs[_r].append(x.clone())
            return next(_q)

        def _ag(x, _r=tp_rank):
            ag_inputs[_r].append(x.clone())
            # Fill tail with non-zero sentinel 999.0 to verify [:rows.numel()] slice.
            base = expected_full_h + 1 if x.shape[-1] == 2 else expected_full_pre + 2
            pad_n = 4 - base.shape[0]
            return torch.cat((base, base.new_full((pad_n, *base.shape[1:]), 999.0)))

        monkeypatch.setattr(drl, "get_tensor_model_parallel_rank", lambda r=tp_rank: r)
        monkeypatch.setattr(drl, "tensor_model_parallel_all_reduce", _ar)
        monkeypatch.setattr(drl, "sp_shard", lambda x, r=tp_rank: _shard(x, r))
        monkeypatch.setattr(drl, "sp_all_gather", _ag)
        monkeypatch.setattr(
            drl,
            "sp_padding_mask",
            lambda mask, p, r=tp_rank: torch.nn.functional.pad(
                mask, (0, (-p.shape[0]) % 2), value=True
            ).chunk(2)[r],
        )

        def run_layers(h, p, i, pre, post, mix, res, _rank=tp_rank):
            assert p.shape == (num_padded,)
            assert h.shape == (2, 2) and i.shape == (2,)
            fc_pad = drl.get_forward_context().is_padding
            assert fc_pad.tolist() == ([False, False] if _rank == 0 else [False, True])
            return (h + 1, pre + 2, torch.full((num_padded, 2), 9.0))

        layers = DecoderReplayLayers(
            2, run_layers, lambda *a: None, set(), "swa", use_sequence_parallel=True
        )
        fc = ForwardContext(
            no_compile_layers={},
            attn_metadata=None,
            slot_mapping={},
            is_padding=torch.tensor([False, False, False]),
        )
        layers.replay_batch = ReplayBatch(rows, fc, num_padded=num_padded)
        h_s, pre_s = _shard(full_h, tp_rank), _shard(full_pre, tp_rank)
        out_h, out_pre, out_aux = layers(h_s, pos, ids, pre_s, pre_s, pre_s, h_s)

        if rows_list:
            exp_h = torch.zeros_like(full_h)
            exp_h[rows] = full_h[rows] + 1
            exp_pre = torch.zeros_like(full_pre)
            exp_pre[rows] = full_pre[rows] + 2
            torch.testing.assert_close(out_h, _shard(exp_h, tp_rank))
            torch.testing.assert_close(out_pre, _shard(exp_pre, tp_rank))
            assert (out_aux[rows] == 9.0).all() and (out_aux[1] == 0.0).all()
        else:
            assert not out_h.count_nonzero() and not out_pre.count_nonzero()
            assert out_aux.shape == (4, 2) and not out_aux.count_nonzero()

    if rows_list:
        assert len(ar_inputs[0]) == len(ar_inputs[1]) == 5
        for a0, a1, exp in zip(ar_inputs[0], ar_inputs[1], expected_ar):
            torch.testing.assert_close(a0 + a1, exp)
        assert len(ag_inputs[0]) == len(ag_inputs[1]) == 2
        for g0, g1, exp in zip(
            ag_inputs[0], ag_inputs[1], (expected_full_h + 1, expected_full_pre + 2)
        ):
            torch.testing.assert_close(
                torch.cat((g0, g1), dim=0)[: len(rows_list)], exp
            )
    else:
        assert not ar_inputs[0] and not ar_inputs[1]
        assert not ag_inputs[0] and not ag_inputs[1]
