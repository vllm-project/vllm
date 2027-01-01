# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash specialized decode, layer side (eligibility, weight views, row
tables), without a GPU."""

import pytest
import torch

from vllm.models.glm5next.amd.specialized_decode.runtime import layers, spec
from vllm.models.glm5next.amd.specialized_decode.runtime.context import (
    DecodeContext,
    DecodeStep,
)


def _ctx(tp: int) -> DecodeContext:
    return DecodeContext(None, tp, 0, None, torch.device("cpu"))


def _step(width: int) -> DecodeStep:
    return DecodeStep(width, width, torch.zeros(width, dtype=torch.long), {})


@pytest.mark.parametrize("tp", spec.TP_SIZES)
@pytest.mark.parametrize("width", spec.WIDTHS)
def test_eligible_caps_width_per_tp(tp: int, width: int):
    cap = spec.TP_MAX_WIDTH.get(tp, max(spec.WIDTHS))
    reason = layers.eligible(_ctx(tp), _step(width))
    assert (reason is None) == (width <= cap), (tp, width, reason)


def test_layer_kinds():
    from types import SimpleNamespace

    assert spec.is_kda(SimpleNamespace(layer_kind="kda"))
    assert spec.is_dsa(SimpleNamespace(layer_kind="mla"))
    assert not spec.is_dsa(SimpleNamespace(layer_kind="kda"))
    hf = SimpleNamespace(
        num_hidden_layers=6, mlp_layer_types=["dense"] + ["sparse"] * 5
    )
    assert spec.kernel_layers(hf) == [1, 2, 3, 4]  # not the last (mHC contraction)


def _linear(w, scale=None):
    from types import SimpleNamespace

    return SimpleNamespace(weight=w, weight_scale_inv=scale)


def test_projection_views_accept_fp8_or_bf16_and_reject_the_rest():
    from vllm.models.glm5next.amd.specialized_decode.runtime.weights import _proj

    w8 = torch.zeros(256, 512, dtype=torch.float8_e4m3fn)
    s8 = torch.zeros(2, 4)
    assert _proj("p", _linear(w8, s8), 256, 512)[1] is s8
    assert (
        _proj("p", _linear(torch.zeros(256, 512, dtype=torch.bfloat16)), 256, 512)[1]
        is None
    )
    bad = (
        _linear(w8, None),  # FP8 without scales
        _linear(w8, torch.zeros(2, 3)),  # scales of the wrong grid
        _linear(w8, torch.zeros(2, 4, dtype=torch.float16)),  # scale dtype
        _linear(torch.zeros(256, 512, dtype=torch.float16)),  # weight dtype
        _linear(torch.zeros(128, 512, dtype=torch.bfloat16)),  # shard shape
        _linear(torch.zeros(512, 256, dtype=torch.float8_e4m3fn).T, s8),  # strides
    )
    for lin in bad:
        with pytest.raises(ValueError, match="needs p as row-major"):
            _proj("p", lin, 256, 512)


def test_dsa_weights_name_every_mismatch():
    from types import SimpleNamespace

    # the weight views live beside the kernels, which import FlyDSL and AITER
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")

    from vllm.models.glm5next.amd.specialized_decode.runtime.weights import dsa_weights

    def lin(*shape, dtype=torch.bfloat16):
        return SimpleNamespace(weight=torch.zeros(*shape, dtype=dtype))

    attn = SimpleNamespace(
        fused_qkv_a_proj=lin(2048, 4096),
        q_b_proj=lin(16 * 256, 1536),
        o_proj=lin(4096, 16 * 256),
        kv_b_proj=lin(16 * 512, 512),
        q_a_layernorm=lin(1536),
        kv_a_layernorm=lin(512),
        indexer=SimpleNamespace(
            wk_weights_proj=lin(160, 4096),
            index_kpool_compress_gate=torch.zeros(128, 4096, dtype=torch.bfloat16),
            k_norm=SimpleNamespace(weight=torch.ones(128), bias=torch.zeros(128)),
            index_kpool_compress_ape=torch.zeros(4, 128),
            wq_b=lin(4096, 1536),
        ),
    )
    layer = SimpleNamespace(
        self_attn=attn,
        hc_attn_fn=torch.zeros(24, 16384),
        hc_attn_scale=torch.zeros(3),
        hc_attn_base=torch.zeros(24),
        input_layernorm=lin(4096),
    )
    w = dsa_weights(layer, 4)
    assert w.fp8 == (False, False, False)
    assert w.w_uk.shape == (16, 512, 256) and w.w_uk.is_contiguous()
    attn.indexer.wq_b = lin(4096, 1024)
    with pytest.raises(ValueError, match="indexer.wq_b.weight"):
        dsa_weights(layer, 4)


def test_kda_weights_view_vllms_fused_conv_in_qkv_order(dist_init):
    """The conv taps are a view of the fused conv1d vLLM loads, q | k | v, so a
    rename or a reorder in `common/kda.py` fails here, not at serving."""
    from types import SimpleNamespace

    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    from vllm.models.glm5next.amd.specialized_decode.mono.config import (
        HC_MULT,
        HIDDEN,
        KDA_DIM,
        FlashShard,
    )
    from vllm.models.glm5next.amd.specialized_decode.runtime.weights import (
        N_MIX,
        kda_weights,
    )
    from vllm.models.glm5next.common import kda

    sh = FlashShard(8)
    P, H = sh.kda_proj, sh.kda_heads
    conv1d = kda._fused_qkv_conv1d(4, P, 1, 0, prefix="conv1d")
    gen = torch.Generator().manual_seed(0)
    taps = [torch.randn(P, 1, 4, generator=gen) for _ in range(3)]
    for shard_id, w in enumerate(taps):
        conv1d.weight.weight_loader(conv1d.weight, w, shard_id)

    def lin(*shape):
        return SimpleNamespace(weight=torch.zeros(*shape, dtype=torch.bfloat16))

    attn = SimpleNamespace(
        conv1d=conv1d,
        in_proj_qkvbfg_a=lin(sh.kda_in_rows, HIDDEN),
        f_b_proj=lin(P, KDA_DIM),
        g_b_proj=lin(P, KDA_DIM),
        o_norm=SimpleNamespace(weight=torch.ones(KDA_DIM)),
        A_log=torch.zeros(1, 1, H, 1),
        dt_bias=torch.zeros(P),
        o_proj=lin(HIDDEN, P),
    )
    layer = SimpleNamespace(
        self_attn=attn,
        hc_attn_fn=torch.zeros(N_MIX, HC_MULT * HIDDEN),
        hc_attn_scale=torch.zeros(3),
        hc_attn_base=torch.zeros(N_MIX),
        input_layernorm=lin(HIDDEN),
    )
    w = kda_weights(layer, 8)
    assert w.conv_w.data_ptr() == conv1d.weight.data_ptr()
    assert torch.equal(w.conv_w, torch.cat(taps).squeeze(1))


def test_dsa_row_table_pads_and_follows_the_step():
    from types import SimpleNamespace

    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.layout import (
        ROW_BT,
        ROW_POOL_SLOT,
        ROW_POS,
        ROW_SLOT,
        ROW_TAIL_SLOT,
    )

    w = layers._Width(None, 4, torch.device("cpu"))
    md = {
        "mla": SimpleNamespace(slot_mapping=torch.tensor([70, 9])),
        "ic": SimpleNamespace(slot_mapping=torch.tensor([17, -1])),
        "tail": SimpleNamespace(slot_mapping=torch.tensor([7, 13])),
    }
    step = DecodeStep(2, 4, torch.tensor([71, 9]), md)
    rows = w.dsa_rows(step, ("mla", "ic", "tail"))
    assert rows[:2, ROW_POS].tolist() == [71, 9]
    assert rows[:2, ROW_SLOT].tolist() == [70, 9]
    assert rows[:2, ROW_POOL_SLOT].tolist() == [17, -1]
    assert rows[:2, ROW_TAIL_SLOT].tolist() == [7, 13]
    assert (rows[2:, ROW_POS : ROW_TAIL_SLOT + 1] == -1).all()
    assert rows[:, ROW_BT].tolist() == [0, 1, 2, 3]
    # computed once a step, shared by every sparse-attention layer
    md["mla"].slot_mapping[0] = 5
    assert w.dsa_rows(step, ("mla", "ic", "tail"))[0, ROW_SLOT] == 70


@pytest.mark.parametrize("width", [2, 4])
def test_dsa_padding_rows_stay_inside_vllms_block_tables(width: int):
    """With max_num_seqs 1, every row reads block-table row 0."""
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.layout import ROW_BT

    w = layers._Width(None, width, torch.device("cpu"), max_reqs=1)
    assert w.rows[:, ROW_BT].tolist() == [0] * width


@pytest.mark.parametrize("name", ["gfx942", "gfx950"])
def test_narrow_step_reads_a_kernel_output_in_place(monkeypatch, name):
    """gfx942 passes a width-wide buffer's leading rows in place; the rest copies."""
    monkeypatch.setattr(spec, "device_arch", lambda: name)
    w = layers._Width(None, 4, torch.device("cpu"))
    step = DecodeStep(1, 4, torch.tensor([3]), {})
    wide = [torch.randn(4, *t.shape[1:], dtype=t.dtype) for t in w.pad]
    narrow = [torch.randn(1, *t.shape[1:], dtype=t.dtype) for t in w.pad]
    for t, pad, src in zip(layers._pad(w, step, [t[:1] for t in wide]), w.pad, wide):
        if name == "gfx942":
            assert t.data_ptr() == src.data_ptr() and t.shape == src.shape
        else:
            assert t is pad and torch.equal(t[:1], src[:1])
    for t, pad, src in zip(layers._pad(w, step, narrow), w.pad, narrow):
        assert t is pad and torch.equal(t[:1], src)


def test_dsa_row_table_clears_graph_padding_positions():
    from types import SimpleNamespace

    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.layout import (
        ROW_POS,
        ROW_SLOT,
    )

    # a FULL graph of 4 rows for 3 requests: the padding row keeps the position
    # an earlier long prefill left in vLLM's buffer, and has no MLA slot
    w = layers._Width(None, 4, torch.device("cpu"))
    md = {
        n: SimpleNamespace(slot_mapping=torch.tensor([70, 9, 33, -1]))
        for n in ("mla", "ic", "tail")
    }
    step = DecodeStep(4, 4, torch.tensor([71, 9, 40, 100_000]), md)
    rows = w.dsa_rows(step, ("mla", "ic", "tail"))
    assert rows[:, ROW_POS].tolist() == [71, 9, 40, -1]
    assert rows[:, ROW_SLOT].tolist() == [70, 9, 33, -1]


def test_bind_takes_the_mi300x_deployments_caches():
    """The KDA state as vLLM sizes it for TP4 with five MTP drafts and the
    sparse-attention caches with the kpool tail ring those drafts need, each a
    view of the blocks every layer shares (its blocks a whole block apart), the
    index cache in pages of 32 pools."""
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator

    conv, rec = MambaStateShapeCalculator.kda_state_shape(
        4, 64, 128, conv_kernel_size=4, num_spec=5
    )

    def blocks(*shape, dtype=torch.bfloat16):
        return torch.empty(3, 2, *shape, dtype=dtype)[:, 0]

    ctx = _ctx(4)
    ctx.state["tpr"] = 6
    caches = {
        "4.conv": blocks(*conv),
        "4.rec": blocks(*rec, dtype=torch.float32),
        "3.mla": blocks(1152, 512),
        "3.icache": torch.empty(7, 32, 132, dtype=torch.uint8),
        "3.tail": blocks(2, spec.tail_ring(6), 128),
    }
    assert not caches["4.conv"].is_contiguous()
    assert layers.bind(ctx, caches) == []
    state = ctx.state["kda_states"][4]
    assert state.conv_state.shape[1:] == conv
    # the launch steps from slot to slot by the block, in elements
    assert state.conv_stride == 2 * 8 * 6144 and state.rec_stride == 2 * 16 * 128 * 128
    assert ctx.state["dsa_caches"][3].tail_cache.shape[2] == 16


def _verify_step(
    requests: int = 1,
    kda: dict | None = None,
    index: dict | None = None,
    tpr: int = 6,
):
    """A step of `requests` verifying `tpr` tokens each (its token and its
    drafts), as the engine's builders describe it to a KDA layer (its state slots a
    request and how many tokens the last step accepted) and to the
    sparse-attention layers (the indexer flattens it to one query a token, a
    block-table row each)."""
    from types import SimpleNamespace

    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
    from vllm.v1.attention.backends.mla.indexer import (
        DeepSeekV32IndexerDecodeMetadata,
        DeepseekV32IndexerMetadata,
    )

    n = tpr * requests
    slots = torch.arange(1, n + 1, dtype=torch.int32).view(requests, tpr)
    gdn = dict(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=requests,
        num_spec_decode_tokens=n,
        num_actual_tokens=n,
        spec_state_indices_tensor=slots,
        num_accepted_tokens=torch.arange(1, requests + 1, dtype=torch.int32),
    )
    lens = torch.ones(n, dtype=torch.int32)
    decode = DeepSeekV32IndexerDecodeMetadata(
        block_table=torch.arange(n, dtype=torch.int32).view(n, 1),
        seq_lens=lens,
        decode_lens=lens,
        requires_padding=False,
        schedule_metadata=torch.empty(0),
    )
    indexer = dict(
        seq_lens=lens,
        max_seq_len=1,
        slot_mapping=torch.arange(100, 100 + n),
        num_decodes=requests,
        num_decode_tokens=n,
        num_prefills=0,
        num_prefill_tokens=0,
        decode=decode,
    )
    metadata = {
        "kda": GDNAttentionMetadata(**{**gdn, **(kda or {})}),
        "ic": DeepseekV32IndexerMetadata(**{**indexer, **(index or {})}),
        "mla": SimpleNamespace(slot_mapping=torch.arange(200, 200 + n)),
        "tail": SimpleNamespace(slot_mapping=torch.arange(300, 300 + n)),
    }
    return DecodeStep(n, n, torch.arange(40, 40 + n), metadata)


@pytest.mark.parametrize(
    "tpr, kda, index, reason",
    [
        (6, {}, {}, None),
        # six requests of one token and no drafts take the engine's spec path too
        (
            6,
            dict(
                num_spec_decodes=6,
                spec_state_indices_tensor=torch.ones(6, 6, dtype=torch.int32),
            ),
            {},
            "not a uniform verify step",
        ),
        (
            6,
            dict(spec_state_indices_tensor=torch.ones(1, 4, dtype=torch.int32)),
            {},
            "not a uniform verify step",
        ),
        (6, dict(num_accepted_tokens=None), {}, "not a uniform verify step"),
        (
            6,
            dict(num_spec_decodes=0, spec_state_indices_tensor=None, num_decodes=6),
            {},
            "not a uniform verify step",
        ),
        (6, {}, dict(decode=None), "no indexer decode metadata"),
    ],
)
def test_a_verify_step_of_one_request_is_eligible(monkeypatch, tpr, kda, index, reason):
    """On gfx942 a launch takes one request's verify step, its token and five
    drafts: that step runs the launches. Rows that are not one request's
    verify step of that many tokens, or come without the indexer's decode rows,
    run vLLM's layers."""
    monkeypatch.setattr(spec, "device_arch", lambda: "gfx942")
    ctx = _ctx(4)
    ctx.state.update(tpr=tpr, kda_names=["kda"], dsa_names={3: ("mla", "ic", "tail")})
    assert layers.eligible(ctx, _verify_step(1, kda, index, tpr)) == reason


@pytest.mark.parametrize(
    "requests, kda, reason",
    [
        (2, {}, None),
        (4, {}, None),
        # two requests' rows where the engine names one verifying request
        (2, dict(num_spec_decodes=1), "not a uniform verify step"),
        # a request decoding without drafts beside the verifying ones
        (2, dict(num_decodes=1), "not a uniform verify step"),
    ],
)
def test_a_verify_step_of_several_requests_is_eligible(
    monkeypatch, requests, kda, reason
):
    """A step of several requests is a verify step when each of them verifies its
    token and its five drafts; whether a launch that wide is built is the step
    routing's question."""
    monkeypatch.setattr(spec, "device_arch", lambda: "gfx942")
    ctx = _ctx(4)
    ctx.state.update(tpr=6, kda_names=["kda"], dsa_names={3: ("mla", "ic", "tail")})
    assert layers.eligible(ctx, _verify_step(requests, kda)) == reason


@pytest.mark.parametrize("requests", [1, 2, 4])
def test_a_verify_steps_rows_read_their_requests_state_and_tables(
    monkeypatch, requests
):
    """The launches of a verify step get every request's KDA state slots in row
    order, then the requests' accepted-token counts; every row reads its
    request's row of the MLA block table and its own row of the indexer's
    flattened one, at its own position and cache slots."""
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.layout import (
        ROW_BT,
        ROW_IBT,
        ROW_POOL_SLOT,
        ROW_POS,
        ROW_SLOT,
        ROW_TAIL_SLOT,
    )

    monkeypatch.setattr(spec, "device_arch", lambda: "gfx942")
    tpr = 6
    n = tpr * requests
    step = _verify_step(requests, tpr=tpr)
    kda = step.attn_metadata["kda"]
    w = layers._Width(
        None, n, torch.device("cpu"), max_reqs=requests, tpr=tpr, flat_index=True
    )
    table = w.verify_idx(step, kda.spec_state_indices_tensor, kda.num_accepted_tokens)
    assert table.tolist() == [*range(1, n + 1), *range(1, requests + 1)]
    rows = w.dsa_rows(step, ("mla", "ic", "tail"))
    assert rows[:, ROW_BT].tolist() == [r for r in range(requests) for _ in range(tpr)]
    assert rows[:, ROW_IBT].tolist() == list(range(n))
    assert rows[:, ROW_POS].tolist() == list(range(40, 40 + n))
    assert rows[:, ROW_SLOT].tolist() == list(range(200, 200 + n))
    assert rows[:, ROW_POOL_SLOT].tolist() == list(range(100, 100 + n))
    assert rows[:, ROW_TAIL_SLOT].tolist() == list(range(300, 300 + n))


def _mtp_config(tp: int, k: int | None, method: str = "mtp", **sc):
    from types import SimpleNamespace

    from .kit import make_vllm_config

    spec_cfg = None
    if k is not None:
        spec_cfg = SimpleNamespace(method=method, num_speculative_tokens=k, **sc)
    return make_vllm_config(
        parallel={"tensor_parallel_size": tp}, speculative_config=spec_cfg
    )


@pytest.mark.parametrize(
    "tp, k, widths",
    [(8, 5, (6,)), (4, 3, (4, 8)), (4, 1, (2, 4, 8)), (2, 1, (2, 4)), (8, 7, (8,))],
)
def test_mtp_verify_widths(tp, k, widths, monkeypatch):
    monkeypatch.setattr(spec, "device_arch", lambda: "gfx950")
    monkeypatch.setattr(spec, "refusal_reasons", lambda cfg: [])
    cfg = spec.specialized_decode_config(_mtp_config(tp, k))
    assert cfg is not None
    assert (cfg.widths, cfg.tokens, cfg.tpr) == (widths, widths, k + 1)
    reasons = spec.speculative_reasons(_mtp_config(tp, k))
    assert not [r for r in reasons if "drafts" in r], reasons


def test_mtp_refusals(monkeypatch):
    monkeypatch.setattr(spec, "device_arch", lambda: "gfx950")
    # a TP2 verify step of one request is wider than its 4-row cap
    assert any("drafts" in r for r in spec.speculative_reasons(_mtp_config(2, 5)))
    eagle = spec.features_in_use(_mtp_config(8, 3, "eagle"))
    assert spec.Feature.SPECULATIVE_DECODING in eagle
    assert spec.Feature.SPECULATIVE_DECODING not in spec.features_in_use(
        _mtp_config(8, 3)
    )
    adaptive = _mtp_config(8, 3, enable_adaptive_verification=True)
    assert any("adaptive" in r for r in spec.speculative_reasons(adaptive))
    assert spec.mtp_tokens(_mtp_config(8, None)) == 1


@pytest.mark.parametrize("tpr, ring", [(1, 4), (2, 8), (5, 8), (6, 16), (8, 16)])
def test_tail_ring_matches_vllm(tpr, ring):
    assert spec.tail_ring(tpr) == ring


@pytest.mark.parametrize("tp", spec.TP_SIZES)
@pytest.mark.parametrize("k", range(1, 8))
def test_kda_split_fits_one_grid_pass(tp, k):
    # a head's first KDA task waits for its siblings, so all must run at once
    from vllm.models.glm5next.amd.specialized_decode.mono.config import (
        KDA_DIM,
        FlashShard,
    )
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.layout import (
        kda_split,
    )
    from vllm.models.glm5next.amd.specialized_decode.mono.layout import BLOCKS

    tpr = k + 1
    heads = FlashShard(tp).kda_heads
    for width in spec.WIDTHS:
        assert kda_split(tp, width, 1) == 1
        if width % tpr:
            continue
        split = kda_split(tp, width, tpr)
        assert split > 1 and KDA_DIM % split == 0
        assert width // tpr * heads * split <= BLOCKS


@pytest.mark.parametrize("arch", spec.ARCHS)
def test_kda_split_of_a_verify_step_is_that_of_its_request_alone(arch, monkeypatch):
    # a request's recurrence sums over the lanes its tasks' split leaves a value
    # row: its bytes are those of the request alone only at the same split
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.layout import (
        kda_split,
    )

    monkeypatch.setattr(spec, "device_arch", lambda: arch)
    for tp in spec.ARCHS[arch].tp_sizes:
        for k in range(1, 8):
            alone = kda_split(tp, k + 1, k + 1)
            for rows in spec.step_tokens(_mtp_config(tp, k)):
                assert kda_split(tp, rows, k + 1) == alone, (tp, k, rows)


@pytest.mark.parametrize("tp", spec.TP_SIZES)
def test_plain_decode_launch_has_no_verify_scratch_or_tasks(tp):
    # a launch that takes no verify step is the one built without them: the same
    # scratch regions and one cache task a row, one KDA task a (row, head)
    from vllm.models.glm5next.amd.specialized_decode.mono.config import FlashShard
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.layout import (
        layout,
        stage_tasks,
    )

    shard = FlashShard(tp)
    for width in spec.WIDTHS:
        scratch, _ = layout(width, tp, shard.inter, kda=True)
        assert "o_kda" not in scratch
        kda = dict(stage_tasks(width, shard.inter, tp, kda=True))
        assert kda["kda"] == width * shard.kda_heads
        dsa = dict(stage_tasks(width, shard.inter, tp, dsa=True))
        assert dsa["cache"] == width
    verify, _ = layout(4, tp, shard.inter, kda=True, tpr=2)
    assert verify["_bytes"] > layout(4, tp, shard.inter, kda=True)[0]["_bytes"]
    assert verify["o_kda"] > verify["o_in"]
