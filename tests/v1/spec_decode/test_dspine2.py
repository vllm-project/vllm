# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config

from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.models.qwen3_dspine import (
    AdjacentCausalInjection,
    _candidate_logits,
)
from vllm.model_executor.models.qwen4_dspine2 import (
    Qwen4DSpine2DraftModel,
    _DraftWeights,
    _gdn_conv,
    _mlp,
    _rmsnorm,
    _sublayer_conv,
)
from vllm.model_executor.models.registry import ModelRegistry
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.worker.gpu.spec_decode.dspine.config import (
    DSpine2SpeculatorConfig,
    DSpineSpeculatorConfig,
)
from vllm.v1.worker.gpu.spec_decode.dspine.speculator import (
    DSpine2Speculator,
    DSpineSpeculator,
    _full_vocab_weight,
    _maybe_override_dspine_config,
    check_dspine_lm_head,
)
from vllm.v1.worker.gpu.spec_decode.speculator_config import (
    _resolve_checkpoint_config_class,
    get_method_config_class,
    get_speculator_config_class,
)


@pytest.mark.parametrize("side", [0, 1])
def test_sublayer_conv_respects_proposal_boundaries(side):
    # Check the b8 checkpoint layout against independent per-request shifts.
    rng = torch.Generator().manual_seed(42)
    x = torch.randn(2, 7, 2048, generator=rng, dtype=torch.bfloat16)
    projection = torch.randn(2, 7, 512, generator=rng, dtype=torch.bfloat16)
    base = torch.randn(2, 2, 2048, generator=rng, dtype=torch.bfloat16)
    delta = projection.chunk(2, dim=-1)[side].float().repeat_interleave(16, dim=-1)
    current, previous = delta.chunk(2, dim=-1)
    expected = (current + base[side, 0]) * x
    expected[:, 1:] += (previous[:, 1:] + base[side, 1]) * x[:, :-1]
    actual = _sublayer_conv(x, projection, base.float(), side)
    torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)


def test_shared_draft_weights_and_checkpoint_errors():
    model = object.__new__(Qwen4DSpine2DraftModel)
    weight = torch.ones(1)
    with pytest.raises(ValueError, match="Duplicate.*norm.weight"):
        model.load_weights([("norm.weight", weight), ("model.norm.weight", weight)])
    assert model.load_weights([("model.norm.weight", weight)]) == {"norm.weight"}
    weights = _DraftWeights(model._raw_state, torch.device("cpu"))
    with pytest.raises(ValueError, match="Unexpected.*norm.weight"):
        weights.check_complete()
    with pytest.raises(ValueError, match="Missing.*bridge.pfx_q"):
        weights["bridge.pfx_q.weight"]
    assert weights["norm.weight"] is weights["norm.weight"]
    weights.check_complete()


@pytest.mark.parametrize("size", [1, 2, 4, 8, 16])
def test_draft_weight_shards(size):
    kv = torch.arange(32).view(2, 16)
    k, v = torch.arange(16), torch.arange(32) + 100
    gate = torch.arange(96).view(3, 32)
    source = {"kv": kv, "gdn": torch.cat((k, v)), "gate": gate}
    for rank in range(size):
        raw = _DraftWeights(source, torch.device("cpu"), size, rank)
        expected = kv if size == 1 else kv[rank * 2 // size].unsqueeze(0)
        torch.testing.assert_close(raw.shard("kv", kv=True), expected)
        torch.testing.assert_close(
            raw.shard("gdn", widths=(16, 32)),
            torch.cat((k.chunk(size)[rank], v.chunk(size)[rank])),
        )
        actual = raw.shard("gate", dim=1, widths=(16, 16))
        left, right = gate.chunk(2, dim=1)
        torch.testing.assert_close(
            actual,
            torch.cat((left.chunk(size, 1)[rank], right.chunk(size, 1)[rank]), dim=1),
        )
        assert actual.is_contiguous()
        raw.check_complete()


def test_reject_invalid_packed_partition():
    raw = _DraftWeights({"kv": torch.zeros(12)}, torch.device("cpu"), tp_size=4)
    with pytest.raises(ValueError, match="Invalid TP partition"):
        raw.shard("kv", widths=(6, 6))


def test_gdn_conv_masks_uncommitted_history():
    x = torch.arange(42, dtype=torch.bfloat16).view(2, 7, 3)
    boundary = torch.full((2, 3, 3), float("nan"), dtype=x.dtype)
    boundary[0, -1] = 2
    valid = torch.tensor([[False, False, True], [False, False, False]])
    weight = torch.arange(12, dtype=x.dtype).view(3, 4)
    history = torch.zeros_like(boundary)
    history[0, -1] = 2
    rows = torch.cat((history, x), dim=1).float()
    expected = torch.stack(
        [(rows[:, i : i + 4] * weight.T).sum(dim=1) for i in range(7)], dim=1
    )
    torch.testing.assert_close(
        _gdn_conv(x, boundary, valid, weight), torch.nn.functional.silu(expected)
    )


def _draft_config(new_schema: bool = False) -> dict:
    config = {
        "architectures": ["Qwen4DSpine2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": 2048,
        "vocab_size": 248320,
        "num_hidden_layers": 5,
        "has_embed_tokens": False,
        "num_proposals": 7,
        "block_size": 8,
        "dflash_config": {
            "target_layer_ids": [19, 23, 27, 31, 35],
            "mask_token_id": 248077,
        },
        "dspine2_config": {
            "version": 2,
            "block_size": 8,
            "num_proposals": 7,
            "target_layer_ids": [19, 23, 27, 31, 35],
            "qsa_target_layers": [23, 27, 31, 35, 39],
            "qsa_head_dim": 256,
            "qsa_rotary_dim": 64,
            "qsa_num_heads": 16,
            "qsa_num_kv_heads": 2,
            "qsa_use_qo_adapter": True,
            "use_sublayer_conv": True,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "aux_fusion_rank": 512,
            "ctx_slot_rank": 512,
            "enable_clsm_gdn": True,
            "gdn_layer_map": [None, None, 34, 34, 38],
            "gdn_modes": [
                "none",
                "none",
                "readonly",
                "inblock_wy",
                "inblock_wy",
            ],
            "enable_qsp_bridge": True,
            "qsp_core_k": 8192,
            "qsp_num_clusters": 1024,
            "qsp_cluster_cap": 256,
            "qsp_top_clusters": 2,
            "qsp_translator_rank": 384,
            "qsp_spine_dim": 512,
            "qsp_num_heads": 8,
            "tail_mode": "causal_dual",
            "tail_intermediate_size": 2048,
            "tail_num_heads": 16,
            "k_sel": 2048,
            "w_loc": 512,
            "pass1_topk_cand": 1024,
        },
    }
    if new_schema:
        dspine2 = config["dspine2_config"]
        del dspine2["qsp_num_clusters"]
        del dspine2["qsp_cluster_cap"]
        del dspine2["qsp_top_clusters"]
        dspine2.update(
            {
                "use_per_layer_ctx_inject": True,
                "gdn_use_conv_silu": True,
                "clsm_gate_mode": "static",
                "clsm_gate_base_init": 0.15,
                "qsp_top_m": 16,
                "qsp_inject_pos": "pre_mlp",
                "qsp_hop_layers": [3, 4],
                "qsp_minimal_spine": True,
                "tail_intermediate_size": 4096,
                "tail_use_self_attn": False,
                "tail_use_lm_head_emb": False,
                "use_fp8_weights": True,
            }
        )
    return config


def _target_text_config():
    layer_types = [
        "full_attention" if i % 4 == 3 else "linear_attention" for i in range(40)
    ]
    return SimpleNamespace(layer_types=layer_types, model_type="qwen4_moe_text")


@pytest.mark.parametrize("method", [None, "dflash"])
@pytest.mark.parametrize("second", [False, True])
def test_dspine_checkpoint_dispatch(method, second):
    expected = DSpine2SpeculatorConfig if second else DSpineSpeculatorConfig
    arch = "Qwen4DSpine2DraftModel" if second else "DSpineDraftModel"
    model_cls = ModelRegistry.models[arch].load_model_cls()
    declared = model_cls.speculator_config_class
    # The original Tencent b16 checkpoint also has model_type=qwen3.
    hf = (
        Qwen3Config(**_draft_config())
        if second
        else Qwen3Config(
            architectures=[arch],
            block_size=16,
            num_hidden_layers=5,
            code_bridge_second_pass={
                "mode": "serial_table",
                "first_exact": 4,
                "head_topk": 16,
            },
            dflash_config={
                "draft_block_causal": True,
                "selected_prefix_code_bridge": {
                    "code_size": 1024,
                    "rank": 512,
                    "eps": 1e-6,
                },
                "selected_prefix_feature_layers": [1, 2, 3, 4, 5],
                "selected_prefix_feature_write_mode": "independent",
                "selected_prefix_feature_writes": True,
                "selected_prefix_terminal": False,
                "selected_prefix_last_write_refine": {
                    "kind": "exact_sender",
                    "head_topk": 16,
                },
            },
        )
    )
    draft = SimpleNamespace(
        model="local-draft",
        hf_config=hf,
        dtype=torch.bfloat16,
        speculator_config_class=f"{declared.__module__}.{declared.__qualname__}",
    )
    spec = SimpleNamespace(
        method=method,
        custom_method=None,
        num_speculative_tokens=hf.block_size - 1,
        prefill_context_kv_only=False,
        draft_model_config=draft,
        update_arch_=lambda: None,
        target_model_config=SimpleNamespace(hf_text_config=_target_text_config()),
        target_parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    base = _resolve_checkpoint_config_class(spec, get_method_config_class(spec))
    spec.method = base.base_method
    base.adapt_draft_model_config(spec)
    assert spec.method == "dflash"
    assert draft.hf_config.architectures == [arch]
    cls = get_speculator_config_class(spec)
    assert cls is expected
    cls.apply_options(spec)
    config = cls(spec)
    worker_cls = resolve_obj_by_qualname(config.speculator_class)
    assert worker_cls is (DSpine2Speculator if second else DSpineSpeculator)
    assert config.parallel_drafting and config.uses_aux_hidden_states
    assert not config.supports_watermarking
    assert config.projects_context_kv is not second
    assert config.num_lookahead_tokens == (0 if second else 16)
    assert config.num_prefill_lookahead_tokens == (0 if second else 1)
    assert config.max_num_draft_seqs(128) == (None if second else 8)
    if second:
        assert draft.hf_config.aux_hidden_state == "hc_mix"
        spec.num_speculative_tokens = 8
        with pytest.raises(ValueError, match="num_speculative_tokens=7"):
            cls.apply_options(spec)
    else:
        _maybe_override_dspine_config(draft.hf_config)
        settings = draft.hf_config.dflash_config
        assert settings["block_size"] == 16
        assert settings["transition_top_k"] == 16
        assert settings["transfer_dim"] == 1024
        assert settings["message_dim"] == 512


def test_dspine_lm_head_must_allow_direct_weight_reads():
    check_dspine_lm_head(SimpleNamespace(quant_method=UnquantizedEmbeddingMethod()))
    with pytest.raises(ValueError, match="unquantized lm_head"):
        check_dspine_lm_head(SimpleNamespace(quant_method=object()))


@pytest.mark.parametrize("target_eager", [False, True])
def test_dspine2_preserves_target_execution_mode(target_eager):
    from vllm.config.compilation import CUDAGraphMode

    spec = SimpleNamespace(
        draft_tensor_parallel_size=2,
        enable_adaptive_verification=False,
        draft_early_exit=False,
        uses_dynamic_speculative_decoding=lambda: False,
        draft_sample_method="greedy",
        rejection_sample_method="standard",
    )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            data_parallel_size=1,
            tensor_parallel_size=2,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        kv_transfer_config=None,
        cache_config=SimpleNamespace(use_replayssm=False, use_kda_recoverssm=False),
        scheduler_config=SimpleNamespace(),
        model_config=SimpleNamespace(enforce_eager=target_eager),
        lora_config=None,
    )
    DSpine2SpeculatorConfig(spec).verify_and_update_config(config)
    assert config.model_config.enforce_eager is target_eager
    assert spec.enforce_eager
    mode = CUDAGraphMode.NONE if target_eager else CUDAGraphMode.FULL_DECODE_ONLY
    worker = object.__new__(DSpine2Speculator)
    worker.init_cudagraph_manager(mode)
    worker.capture()


@pytest.mark.parametrize(
    "pp, dp, reason",
    [
        (2, 1, "pipeline_parallel_size"),
        (1, 2, "data_parallel_size"),
        (1, 1, "GDN input history"),
    ],
)
def test_dspine2_needs_local_target_state(pp, dp, reason):
    from vllm.config.kv_transfer import KVTransferConfig

    parallel = SimpleNamespace(
        pipeline_parallel_size=pp,
        data_parallel_size=dp,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    config = SimpleNamespace(
        parallel_config=parallel,
        kv_transfer_config=KVTransferConfig(
            kv_connector="MooncakeConnectorV2",
            kv_role="kv_producer" if pp == 2 else "kv_consumer",
        ),
    )
    with pytest.raises(NotImplementedError, match=reason):
        DSpine2SpeculatorConfig(SimpleNamespace()).verify_and_update_config(config)


def test_dspine2_aux_layers():
    config = DSpine2SpeculatorConfig
    assert config.aux_layers == (20, 24, 28, 32, 34, 36, 38)
    assert config.qsa_layers == (23, 27, 31, 35, 39)
    assert config.gdn_layer_map == (None, None, 34, 34, 38)


@pytest.mark.parametrize(
    ("section", "key", "value", "error"),
    [
        ("dspine2_config", "version", 1, "version 2"),
        (
            "dspine2_config",
            "qsa_target_layers",
            [23, 27, 31, 35, 38],
            "qsa_target_layers",
        ),
        ("dflash_config", "block_size", 16, "block_size conflicts"),
        ("dflash_config", "zero_draft_kv", False, "zero_draft_kv"),
        ("dspine2_config", "enable_qsp_bridge", "false", "enable_qsp_bridge"),
        ("dspine2_config", "num_proposals", 7.5, "num_proposals"),
    ],
)
def test_dspine2_rejects_invalid_checkpoint(section, key, value, error):
    bad = _draft_config()
    bad[section][key] = value
    with pytest.raises(ValueError, match=error):
        DSpine2SpeculatorConfig._validate_checkpoint(SimpleNamespace(**bad))


def test_dspine2_accepts_minimal_schema():
    DSpine2SpeculatorConfig._validate_checkpoint(
        SimpleNamespace(**_draft_config(new_schema=True))
    )


@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("tail_intermediate_size", 2048, "tail_intermediate_size"),
        ("clsm_gate_mode", "dynamic", "clsm_gate_mode"),
        ("qsp_hop_layers", [0, 1], "qsp_hop_layers"),
        ("qsp_top_m", 8, "qsp_top_m"),
        ("tail_use_self_attn", True, "tail_use_self_attn"),
        ("use_per_layer_ctx_inject", False, "use_per_layer_ctx_inject"),
    ],
)
def test_dspine2_rejects_invalid_minimal_checkpoint(key, value, error):
    bad = _draft_config(new_schema=True)
    bad["dspine2_config"][key] = value
    with pytest.raises(ValueError, match=error):
        DSpine2SpeculatorConfig._validate_checkpoint(SimpleNamespace(**bad))


def test_adapt_draft_config_injects_hc_mix_and_aux_layers():
    hf = SimpleNamespace(**_draft_config())
    draft = SimpleNamespace(
        hf_config=hf,
        architectures=["Qwen4DSpine2DraftModel"],
        dtype=torch.bfloat16,
        get_vocab_size=lambda: 248320,
    )
    spec = SimpleNamespace(
        num_speculative_tokens=7,
        draft_model_config=draft,
        target_model_config=SimpleNamespace(hf_text_config=_target_text_config()),
        target_parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    DSpine2SpeculatorConfig.apply_options(spec)
    assert hf.aux_hidden_state == "hc_mix"
    assert hf.eagle_aux_hidden_state_layer_ids == [20, 24, 28, 32, 34, 36, 38]


def test_adapt_draft_config_rejects_conflicting_aux_source():
    cfg = _draft_config()
    cfg["aux_hidden_state"] = "block_input"
    hf = SimpleNamespace(**cfg)
    draft = SimpleNamespace(
        hf_config=hf,
        architectures=["Qwen4DSpine2DraftModel"],
        dtype=torch.bfloat16,
        get_vocab_size=lambda: 248320,
    )
    spec = SimpleNamespace(
        num_speculative_tokens=7,
        draft_model_config=draft,
        target_model_config=SimpleNamespace(hf_text_config=_target_text_config()),
        target_parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    with pytest.raises(ValueError, match="conflicting override"):
        DSpine2SpeculatorConfig.apply_options(spec)


def test_normalize_qsa_positions_short_history():
    spec = object.__new__(DSpine2Speculator)
    raw = torch.arange(512, dtype=torch.int32).unsqueeze(0)
    pos, count = spec._normalize_qsa_positions(raw, torch.tensor([5], dtype=torch.long))
    assert pos.tolist()[0][:5] == [0, 1, 2, 3, 4]
    assert (pos[0, 5:] == -1).all()
    assert count.item() == 5


def test_normalize_qsa_positions_long_history_appends_tail_window():
    spec = object.__new__(DSpine2Speculator)
    raw = torch.arange(512, dtype=torch.int32).unsqueeze(0)
    pos, count = spec._normalize_qsa_positions(
        raw, torch.tensor([2049], dtype=torch.long)
    )
    assert count.item() == 2048
    # 1536 sparse positions (0..1536 excluding the tail) plus 512 tail positions.
    assert pos[0, 1536].item() == 1537
    assert pos[0, -1].item() == 2048
    assert (pos >= 0).all()


@pytest.mark.parametrize("steps,receivers", [(15, 16), (1, 1)])
def test_dspine_candidate_logits(steps, receivers):
    rng = torch.Generator().manual_seed(17)
    head = torch.randn(32, 64, generator=rng, dtype=torch.bfloat16)
    states = torch.randn(2, steps, receivers, 64, generator=rng)
    ids = torch.randint(32, (2, steps, 16), generator=rng)
    if steps == 1:
        states, ids = states[:, 0].bfloat16(), ids[:, 0]
        expected = torch.einsum("bkh,bjh->bkj", states.float(), head[ids].float())
    else:
        expected = torch.einsum("bnkh,bnjh->bnkj", states, head[ids].float())
    torch.testing.assert_close(
        _candidate_logits(states, head, ids), expected, rtol=0, atol=0
    )


def test_dspine_rms_preserves_checkpoint_floors():
    x = torch.zeros(1, 8, dtype=torch.bfloat16)
    for floor in (torch.finfo(torch.float32).tiny, 1e-30, 1e-6):
        kwargs = (
            {} if floor == torch.finfo(torch.float32).tiny else {"min_variance": floor}
        )
        rms = AdjacentCausalInjection.rms(x, **kwargs)
        torch.testing.assert_close(rms, torch.tensor([[floor]]).sqrt(), rtol=0, atol=0)


def test_fast_vocab_topk_interleaved_tiles_and_ties():
    # With two tiles the first receives tokens 0..3, 8..11, etc.
    # Seven tied winners compete for six slots. The other tile supplies
    # the last candidate, even though its score is strictly lower.
    logits = torch.zeros(17, 2045, dtype=torch.bfloat16)
    logits[:, [0, 1, 2, 3, 8, 9, 10]] = 2
    logits[:, 2044] = 1
    ids = Qwen4DSpine2DraftModel._fast_vocab_topk(logits, 7)
    expected = torch.tensor([0, 1, 2, 3, 8, 9, 2044], dtype=torch.int32)
    torch.testing.assert_close(ids.sort().values, expected.expand(17, -1))


def test_fast_vocab_topk_b8_limits_each_tile_to_eight():
    logits = torch.zeros(1, 248320, dtype=torch.bfloat16)
    first_tile = torch.arange(9) * (243 * 4)
    logits[0, first_tile] = 2
    logits[0, -1] = 1
    ids = Qwen4DSpine2DraftModel._fast_vocab_topk(logits, 1024)
    assert ids.shape == (1, 1024)
    assert (ids >= 0).all() and (ids < logits.size(1)).all()
    torch.testing.assert_close(ids[0, :8].sort().values.long(), first_tile[:8])
    assert ids[0, 8] == logits.size(1) - 1


def test_full_vocab_weight_reconstructs_tp2_shards():
    class FakeModule:
        @staticmethod
        def get_sharded_to_full_mapping():
            # Five base tokens and one added token per rank.
            return [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 5, 11]

    local = torch.arange(6 * 2, dtype=torch.bfloat16).view(6, 2)
    other = torch.arange(6 * 2, dtype=torch.bfloat16).view(6, 2) + 100

    class FakeGroup:
        world_size = 2

        @staticmethod
        def all_gather(tensor, dim=0):
            assert dim == 0
            return torch.cat((tensor, other), dim=0)

    module = FakeModule()
    module.weight = local
    full = _full_vocab_weight(module, 12, FakeGroup())
    torch.testing.assert_close(
        full, torch.cat((local[:5], other[:5], local[5:], other[5:]))
    )


def test_qsa_page_indices_preserve_slot_and_mask_inputs():
    from vllm.v1.worker.gpu.spec_decode.dspine.speculator import qsa_page_indices

    slots = torch.tensor([[-1, 128, 255, 256, 384]])
    valid = torch.tensor([[True, True, False, True, True]])
    page, token, mask = qsa_page_indices(slots, valid, 3, 128)
    assert page.tolist() == [[0, 1, 1, 2, 2]]
    assert token.tolist() == [[127, 0, 127, 0, 0]]
    assert mask[..., 0, 0].tolist() == [[True, False, True, False, True]]
    assert slots.tolist() == [[-1, 128, 255, 256, 384]]
    assert valid.tolist() == [[True, True, False, True, True]]


def test_cuda_bf16_qsa_reader_reads_physical_rows():
    spec = object.__new__(DSpine2Speculator)
    spec.device = torch.device("cpu")
    table = torch.tensor([[1, 2, 3], [0, -1, 0]], dtype=torch.int32)
    spec.block_tables = SimpleNamespace(input_block_tables=[table], block_sizes=[2])
    spec._kv_group_by_qsa_lid = {23: 0}
    cache = (
        torch.arange(3 * 2 * 2 * 512, dtype=torch.float32)
        .view(3, 2, 2, 512)
        .to(torch.bfloat16)
    )
    attn = SimpleNamespace(
        kv_cache=cache.transpose(1, 2), num_kv_heads=2, head_dim=256, layer_name="x"
    )
    spec._qsa_layers = {23: attn}
    reader = spec._make_qsa_kv_reader(2)
    pos = torch.tensor([[1, 2, -1, 4, 6, 3], [0, 1, 2, 3, 4, 5]], dtype=torch.int32)
    k, v = reader(23, pos, torch.tensor([5, 6], dtype=torch.int32))
    rows = torch.cat((k, v), dim=-1)
    torch.testing.assert_close(rows[0, 0], cache[1, 1])
    torch.testing.assert_close(rows[0, 1], cache[2, 0])
    # Negative, out-of-pool and out-of-table positions, padding and page zero.
    assert not rows[0, 2:].any()
    assert not rows[1].any()


def test_draft_mlp_keeps_fp32_activation():
    rng = torch.Generator().manual_seed(15)
    x = torch.randn(2, 7, 16, generator=rng, dtype=torch.bfloat16)
    gate_up = torch.randn(64, 16, generator=rng, dtype=x.dtype)
    down = torch.randn(16, 32, generator=rng, dtype=x.dtype)
    gate, up = (x @ gate_up.T).float().chunk(2, dim=-1)
    expected = (torch.nn.functional.silu(gate) * up).bfloat16() @ down.T
    torch.testing.assert_close(_mlp(x, gate_up, down), expected, rtol=0, atol=0)


def test_minimal_spine_hop_reads_top16_core_embeddings():
    import torch.nn.functional as F

    model = object.__new__(Qwen4DSpine2DraftModel)
    model.eps = 1e-6
    model.speculator_config_class = DSpine2SpeculatorConfig
    hidden, bsz, core_k = 4, 3, 4096
    rng = torch.Generator().manual_seed(23)

    def randn(*shape):
        return torch.randn(*shape, generator=rng).bfloat16()

    model.qsp_hops = [
        {
            "read_norm_w": torch.ones(hidden, dtype=torch.bfloat16),
            "w_read_gd": randn(4, hidden),
            "read_up_w": randn(hidden, 2),
            "beta": torch.tensor(2.0),
            "emb_norm_w": torch.ones(hidden, dtype=torch.bfloat16),
            "state_norm_w": torch.ones(hidden, dtype=torch.bfloat16),
            "w_q_spine": randn(512, hidden),
            "w_kv_spine": randn(1024, hidden),
            "write_proj": randn(hidden, 512),
            "write_scale": torch.tensor(0.1),
        }
    ]
    model.lm_head_core = randn(core_k, hidden)
    model.emb_core = randn(core_k, hidden)
    positions = torch.arange(bsz)
    dist = (positions[:, None] - positions).clamp_min(0).float()
    slopes = -0.25 * 2 ** (torch.arange(8, dtype=torch.float32) / 7)
    model.qsp_alibi = slopes[:, None, None] * dist
    h = randn(1, bsz, hidden)
    raw_e_a = randn(1, hidden)

    hop = model.qsp_hops[0]
    sender = _rmsnorm(h[:, :-1], hop["read_norm_w"], model.eps).reshape(
        bsz - 1, hidden
    )
    h_q = sender + _mlp(sender, hop["w_read_gd"], hop["read_up_w"])
    selected = set(
        F.linear(h_q, model.lm_head_core)
        .float()
        .topk(DSpine2SpeculatorConfig.qsp_top_m, dim=-1)
        .indices.flatten()
        .tolist()
    )
    out = model._qsp_hop_minimal(0, h, raw_e_a)[0]
    assert out.shape == h.shape and out.dtype == torch.bfloat16

    saved = model.emb_core.clone()
    excluded = [i for i in range(core_k) if i not in selected]
    model.emb_core[excluded] = 0
    torch.testing.assert_close(
        model._qsp_hop_minimal(0, h, raw_e_a)[0], out, rtol=0, atol=0
    )
    model.emb_core = saved
    model.emb_core[next(iter(selected))] += 1
    assert not torch.equal(model._qsp_hop_minimal(0, h, raw_e_a)[0], out)


def test_minimal_spine_rounds_probs_to_bf16_before_embedding():
    import torch.nn.functional as F

    model = object.__new__(Qwen4DSpine2DraftModel)
    model.eps = 1e-6
    model.speculator_config_class = DSpine2SpeculatorConfig
    hidden, bsz, core_k = 4, 3, 32
    rng = torch.Generator().manual_seed(31)

    def randn(*shape):
        return torch.randn(*shape, generator=rng).bfloat16()

    model.qsp_hops = [
        {
            "read_norm_w": torch.ones(hidden, dtype=torch.bfloat16),
            "w_read_gd": randn(16, hidden),
            "read_up_w": randn(hidden, 8),
            "beta": torch.tensor(3.0),
            "emb_norm_w": torch.ones(hidden, dtype=torch.bfloat16),
            "state_norm_w": torch.ones(hidden, dtype=torch.bfloat16),
            "w_q_spine": randn(512, hidden),
            "w_kv_spine": randn(1024, hidden),
            "write_proj": randn(hidden, 512),
            "write_scale": torch.tensor(0.1),
        }
    ]
    model.lm_head_core = randn(core_k, hidden)
    model.emb_core = randn(core_k, hidden)
    positions = torch.arange(bsz)
    dist = (positions[:, None] - positions).clamp_min(0).float()
    slopes = -0.25 * 2 ** (torch.arange(8, dtype=torch.float32) / 7)
    model.qsp_alibi = slopes[:, None, None] * dist
    h = randn(1, bsz, hidden)
    raw_e_a = randn(1, hidden)

    hop = model.qsp_hops[0]
    sender = _rmsnorm(h[:, :-1], hop["read_norm_w"], model.eps).reshape(
        bsz - 1, hidden
    )
    h_q = sender + _mlp(sender, hop["w_read_gd"], hop["read_up_w"])
    logits = F.linear(h_q, model.lm_head_core)
    top = logits.topk(DSpine2SpeculatorConfig.qsp_top_m, dim=-1).indices
    vals = logits.gather(1, top).float()
    weights = torch.exp((vals - vals.max(dim=-1, keepdim=True).values) * hop["beta"])
    probs = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    probs_bf16 = probs.bfloat16().float()
    assert not torch.equal(probs_bf16, probs)
    pred = (
        torch.einsum("nm,nmh->nh", probs_bf16, model.emb_core[top].float())
        .to(torch.bfloat16)
        .view(1, bsz - 1, hidden)
    )
    expected_e_in = torch.cat((raw_e_a[:, None], pred), dim=1)

    _, e_in, _, _ = model._qsp_hop_minimal(0, h, raw_e_a)
    torch.testing.assert_close(e_in, expected_e_in, rtol=0, atol=0)


def test_gdn_spec_only_metadata_can_omit_padded_rows():
    spec = object.__new__(DSpine2Speculator)
    md = SimpleNamespace(spec_state_indices_tensor=torch.tensor([[7, 8], [11, 12]]))
    slots = spec._gdn_state_slots(md, torch.tensor([2, 1, 0]))
    assert slots.tolist() == [8, 11, 0]


def test_profile_does_not_read_target_cache_or_advance_history():
    spec = object.__new__(DSpine2Speculator)
    spec.device = torch.device("cpu")
    spec._qsa_layer_ids = (23,)
    spec.hidden_size = 4
    spec.num_speculative_steps = 7
    spec.draft_tokens = torch.empty(3, 7, dtype=torch.long)

    def capture(**inputs):
        assert inputs["anc_tok"].shape == (2,)
        assert not inputs["valid_prev"].any()
        assert not inputs["gdn_bnd_valid"].any()
        assert not inputs["gdn_ssm_pools"]
        k, v = inputs["qsa_kv_reader"](23, None, None)
        assert k.shape == v.shape == (2, 2048, 1, 256)
        assert not k.any() and not v.any()
        return spec.draft_tokens[:2], None

    spec.model = SimpleNamespace(forward_draft_step=capture, local_kv_heads=1)
    batch = SimpleNamespace(num_reqs=3)

    def run(n):
        return spec.propose(
            batch,
            {},
            {},
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            dummy_run=True,
            dp_sync_state=SimpleNamespace(num_reqs=n),
        )

    assert run(2).shape == (2, 7)
    assert run(0).shape == (0, 7)


def test_gdn_mixed_batch_uses_backend_mask_and_committed_column():
    spec = object.__new__(DSpine2Speculator)
    spec.device = torch.device("cpu")
    md = SimpleNamespace(
        spec_sequence_masks=torch.tensor([False, True, False, True]),
        spec_state_indices_tensor=torch.arange(1, 17).reshape(2, 8),
        non_spec_state_indices_tensor=torch.tensor([20, 21]),
    )
    slots = spec._gdn_state_slots(md, torch.tensor([50, 8, 0, 1]))
    assert slots.tolist() == [20, 8, 0, 9]


def test_dspine2_registry_resolves_model():
    assert (
        ModelRegistry.models["Qwen4DSpine2DraftModel"].load_model_cls()
        is Qwen4DSpine2DraftModel
    )


@pytest.mark.parametrize("offset", range(4))
def test_b8_commits_only_verified_rows(offset):
    spec = object.__new__(DSpine2Speculator)
    spec.device = torch.device("cpu")
    spec.max_num_reqs = 8
    spec.hidden_size = 1
    spec.num_speculative_steps = 7
    spec._bnd = {lid: torch.zeros(9, 3, 1) for lid in (34, 38)}
    spec._bnd_valid = torch.zeros(9, 3, dtype=torch.bool)
    spec._gdn_layers = {
        lid: SimpleNamespace(prefix=str(lid), kv_cache=(None, None)) for lid in (34, 38)
    }
    spec._qsa_layer_ids = (23,)
    spec._qsa_snapshots = {23: torch.zeros(64, 512, dtype=torch.int32)}
    states = torch.arange(1, 65).reshape(8, 8)
    md = SimpleNamespace(spec_state_indices_tensor=states)
    idx = torch.arange(7, -1, -1)
    batch = SimpleNamespace(
        num_reqs=8,
        idx_mapping=idx,
        query_start_loc=torch.arange(0, 65, 8),
        seq_lens=torch.full((8,), 8 + offset),
    )
    rows = torch.arange(64).float()[:, None]
    seen = {}

    def capture(**kwargs):
        seen.update(kwargs)
        return torch.zeros(8, 7, dtype=torch.long), None

    spec.model = SimpleNamespace(forward_draft_step=capture)
    spec.propose(
        batch,
        {"34": md, "38": md},
        {},
        rows,
        [rows + i for i in range(7)],
        torch.arange(1, 9),
        idx,
        torch.arange(8)[:, None],
        None,
        None,
        None,
    )
    last = torch.arange(8) * 9
    assert seen["anc_tok"].tolist() == idx.tolist()
    assert seen["anc_pos"].tolist() == list(range(offset + 1, offset + 9))
    assert seen["qsa_sel_counts"][23].tolist() == seen["anc_pos"].tolist()
    assert seen["h_prev"][:, 0].tolist() == last.tolist()
    assert seen["gdn_state_slots"][34].tolist() == (last + 1).tolist()
    assert seen["gdn_bnd_valid"][0].tolist() == [False, False, True]
    # Tencent captures the next attention input for each feature, but
    # linear_attn's own input for GDN. Layer 34 precedes the last feature.
    assert (
        seen["aux_prev"][:, :, 0].tolist()
        == (last[:, None] + torch.tensor([0, 1, 2, 3, 5])).tolist()
    )
    for lid, tap in ((34, 4), (38, 6)):
        for row, end in enumerate(last.tolist()):
            count = min(row + 1, 3)
            assert seen["gdn_bnd_x"][lid][row, -count:, 0].tolist() == list(
                range(end + tap + 1 - count, end + tap + 1)
            )
    # A padded row and an unfinished prefill must not produce tokens. Only
    # the prefill row can advance request history.
    before = spec._bnd[34].clone()
    batch.idx_mapping = idx.clone()
    batch.idx_mapping[0] = -1
    result = spec.propose(
        batch,
        {"34": md, "38": md},
        {},
        rows,
        [rows + 100 + i for i in range(7)],
        torch.tensor([1, 0, 1, 1, 1, 1, 1, 1]),
        idx,
        torch.arange(8)[:, None],
        None,
        None,
        None,
    )
    assert (result[:2] == -1).all() and (result[2:] == 0).all()
    torch.testing.assert_close(spec._bnd[34][7], before[7])
    assert spec._bnd[34][6, -1, 0].item() == 113
    spec.add_request(7, None)
    assert not spec._bnd_valid[7].any()


def test_nvfp4_qsa_reader_dequantizes_physical_rows():
    from vllm.utils.torch_utils import nvfp4_kv_cache_full_dim
    from vllm.v1.worker.gpu.spec_decode.dspine.nvfp4_kv import (
        _dequantize_nvfp4_rows_torch,
    )

    head_dim = 256
    cache_head_size = nvfp4_kv_cache_full_dim(head_dim)
    spec = object.__new__(DSpine2Speculator)
    spec.device = torch.device("cpu")
    table = torch.tensor([[1, 2, 3]], dtype=torch.int32)
    spec.block_tables = SimpleNamespace(
        input_block_tables=[table], block_sizes=[2]
    )
    spec._kv_group_by_qsa_lid = {23: 0}
    cache = torch.zeros(
        (3, 2, 2, 2 * cache_head_size), dtype=torch.uint8
    )

    def pack(codes: torch.Tensor) -> torch.Tensor:
        packed = (codes[0::2] | (codes[1::2] << 4)).to(torch.uint8)
        scales = torch.full(
            (head_dim // 16,), 0x38, dtype=torch.uint8
        )  # E4M3 1.0
        return torch.cat((packed, scales))

    k_codes = torch.arange(head_dim, dtype=torch.int32) % 16
    v_codes = (torch.arange(head_dim, dtype=torch.int32) + 5) % 16
    cache[1, 0, 0, :cache_head_size] = pack(k_codes)
    cache[1, 0, 0, cache_head_size:] = pack(v_codes)
    # Fill another row with the opposite code mapping to check head/token indexing.
    other_k = (k_codes + 7) % 16
    cache[2, 1, 1, :cache_head_size] = pack(other_k)
    cache[2, 1, 1, cache_head_size:] = pack((v_codes + 7) % 16)

    attn = SimpleNamespace(
        kv_cache=cache,
        kv_cache_dtype="nvfp4",
        num_kv_heads=2,
        head_dim=head_dim,
        layer_name="x",
    )
    spec._qsa_layers = {23: attn}
    reader = spec._make_qsa_kv_reader(1)
    positions = torch.tensor([[0, 1, 2, 3, 4, 5]], dtype=torch.int32)
    counts = torch.tensor([4], dtype=torch.int32)
    k, v = reader(23, positions, counts)
    assert k.shape == v.shape == (1, 6, 2, head_dim)
    expected_k = _dequantize_nvfp4_rows_torch(
        pack(k_codes)[None, :], head_dim
    )[0]
    expected_v = _dequantize_nvfp4_rows_torch(
        pack(v_codes)[None, :], head_dim
    )[0]
    torch.testing.assert_close(k[0, 0, 0], expected_k)
    torch.testing.assert_close(v[0, 0, 0], expected_v)
    # Position 3 maps to page 2, token 1, head 1; the other filled row.
    expected_other_k = _dequantize_nvfp4_rows_torch(
        pack(other_k)[None, :], head_dim
    )[0]
    expected_other_v = _dequantize_nvfp4_rows_torch(
        pack((v_codes + 7) % 16)[None, :], head_dim
    )[0]
    torch.testing.assert_close(k[0, 3, 1], expected_other_k)
    torch.testing.assert_close(v[0, 3, 1], expected_other_v)
    assert not k[0, 1].any() and not v[0, 1].any()
    assert not k[0, 2].any() and not v[0, 2].any()
    assert not k[0, 3, 0].any() and not v[0, 3, 0].any()
    assert (k[0, 4:] == 0).all() and (v[0, 4:] == 0).all()


def test_qsa_two_heads_with_packed_norm_and_no_history():
    model = object.__new__(Qwen4DSpine2DraftModel)
    model.local_q_heads = model.local_kv_heads = 2
    model.group_size = 1
    model.eps = 1e-6
    model.rope_inv_freq = torch.ones(32)
    # At position zero both Q and K are unit RMS. The in-block logit is
    # 256/sqrt(256) = 16, so a sink of 16 consumes half the mass.
    qkv = torch.ones(2048, 2, dtype=torch.bfloat16)
    qkv[256:512] = 0
    qkv[768:1024] = 0
    qkv[1536:1792] = 4
    qkv[1792:] = 8
    output = torch.zeros(2, 512, dtype=torch.bfloat16)
    output[0, 0] = output[1, 256] = 1
    lp = {
        "qsa_w_qkv": qkv,
        "qsa_q_norm_1p": torch.ones(256),
        "qsa_k_norm_1p": torch.ones(256),
        "qsa_q_scale_1p": torch.ones(2, 256),
        "qsa_lid": 23,
        "qsa_sink": torch.full((2,), 16.0),
        "qsa_o_proj": output,
    }
    cache = torch.zeros(1, 1, 2, 256)
    ao, stats = model._qsa_attention(
        lp,
        torch.tensor([[[1.0, 0.0]]], dtype=torch.bfloat16),
        None,
        torch.tensor([0]),
        {23: torch.tensor([[-1]])},
        {23: torch.tensor([0])},
        lambda *_: (cache, cache),
    )
    torch.testing.assert_close(stats[0, :2], torch.full((2,), 0.5))
    assert ao.tolist() == [[[1.0, 2.0]]]


def test_qsa_cannot_substitute_indexer_group_for_missing_main_cache():
    spec = object.__new__(DSpine2Speculator)
    spec._qsa_layers = {23: SimpleNamespace(layer_name="layers.23.self_attn.attn")}
    config = SimpleNamespace(group_id_by_layer={"layers.23.self_attn.indexer": 0})
    with pytest.raises(ValueError, match="QSA layer 23"):
        spec.set_attn(None, config, None, None, None, [])


def test_gdn_history_keeps_only_committed_rows_across_chunks():
    spec = object.__new__(DSpine2Speculator)
    spec.device = torch.device("cpu")
    spec.hidden_size = 1
    spec._bnd = {lid: torch.zeros(3, 3, 1) for lid in (34, 38)}
    spec._bnd_valid = torch.zeros(3, 3, dtype=torch.bool)
    idx = torch.tensor([1, 0])
    rows = torch.arange(10).float()[:, None]
    taps = [rows + 10 * i for i in range(7)]
    spec._update_gdn_history(idx, torch.tensor([2, 6]), torch.tensor([3, 2]), taps)
    assert spec._bnd_valid[0].tolist() == [False, True, True]
    spec._update_gdn_history(
        idx.flip(0), torch.tensor([8, 9]), torch.tensor([1, 0]), taps
    )
    assert spec._bnd[34][0, :, 0].tolist() == [45, 46, 48]
    assert spec._bnd[38][1, :, 0].tolist() == [60, 61, 62]
    assert spec._bnd_valid[:2].all()
    spec.reset_state()
    assert not spec._bnd_valid.any()
    assert not spec._bnd[34].any()


def test_original_dspine_uses_the_transition_head():
    spec = object.__new__(DSpineSpeculator)
    spec.shared_head_dtype = None
    spec.num_speculative_steps = spec.top_k = 2
    spec.num_query_per_req = 3
    spec.sample_indices = torch.tensor([1, 2, 4, 5])
    spec.input_buffers = SimpleNamespace(input_ids=torch.tensor([7, 0, 0, 9, 0, 0]))
    hidden = torch.arange(12).reshape(6, 2)

    def score(ids, features, anchors):
        assert anchors.tolist() == [7, 9]
        torch.testing.assert_close(features, ids + 10)
        return features

    spec.model = SimpleNamespace(
        compute_candidates=lambda rows: (rows, None), compute_transition_scores=score
    )
    ids, scores = spec._prepare_candidates((hidden, hidden + 10), 2)
    torch.testing.assert_close(ids.flatten(0, 1), hidden[spec.sample_indices])
    torch.testing.assert_close(scores, ids + 10)
