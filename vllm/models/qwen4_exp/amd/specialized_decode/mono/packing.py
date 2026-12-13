# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501, E741
"""Host-side packing and pointer tables of the Qwen4-35B launches.

The MXFP4 routed experts are vLLM's own params (AITER layout), read in place. The
bf16 matrices are packed into the kernel's 16-row MFMA tiles: AITER's
`shuffle_weight(w, (16, 16))` order of a bf16 [N, K] matrix (`pack_bf16`), so
params vLLM keeps shuffled are read in place too. Plain torch: the kernel module
does not import it, so it stays out of the kernels' cache key."""

import torch

from . import layout as LY
from .config import (
    GDN_HV,
    GDN_QKVZ,
    GDN_VAL_DIM,
    HC_DIM,
    HC_LOWRANK,
    HIDDEN,
    MOE_INTER,
    N_EXPERTS,
)


def pack_bf16(w: torch.Tensor) -> torch.Tensor:
    """Pack BF16 `[N, K]` for the kernel's 16-row, 64-K MFMA tiles (= AITER's
    `shuffle_weight(w, (16, 16))`: `[N / 16][K / 32][4][16 rows][8]`)."""
    rows, k = w.shape
    if rows % 16 or k % 64:
        raise ValueError(
            f"BF16 matrix dimensions must be divisible by (16, 64), got {(rows, k)}"
        )
    w16 = w.view(torch.int16).reshape(rows // 16, 16, k // 64, 2, 4, 8)
    return w16.permute(0, 2, 3, 4, 1, 5).contiguous().view(-1)


def unpack_bf16(p: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """`pack_bf16` inverse -> bf16 [rows, k]."""
    w16 = p.view(torch.int16).reshape(rows // 16, k // 64, 2, 4, 16, 8)
    return w16.permute(0, 4, 1, 2, 3, 5).reshape(rows, k).view(torch.bfloat16)


def check_moe_params(m):
    """Shape / dtype / layout asserts on the routed-expert params the kernel reads:
    MXFP4 (vLLM's AITER layout) or bf16 (pack_bf16 order per expert)."""
    E = N_EXPERTS
    if m["fmt"] == "bf16":
        for k, shape in (
            ("gu", (E, 2 * MOE_INTER, HIDDEN)),
            ("dn", (E, HIDDEN, MOE_INTER)),
        ):
            assert m[k].dtype == torch.bfloat16 and m[k].is_contiguous(), k
            assert m[k].numel() == E * shape[1] * shape[2], (k, m[k].shape)
        return
    assert m["fmt"] == "mxfp4", m["fmt"]
    assert m["gu"].element_size() == 1 and tuple(m["gu"].shape) == (
        E,
        2 * LY.MOE_INTER_PAD,
        HIDDEN // 2,
    ), m["gu"].shape
    assert m["dn"].element_size() == 1 and tuple(m["dn"].shape) == (
        E,
        HIDDEN,
        LY.MOE_INTER_PAD // 2,
    ), m["dn"].shape
    assert tuple(m["gu_s"].shape) == (E, 2 * LY.MOE_INTER_PAD, LY.GU_SGROUPS), m[
        "gu_s"
    ].shape
    assert tuple(m["dn_s"].shape) == (E, HIDDEN, LY.DN_SGROUPS), m["dn_s"].shape
    for k in ("gu", "dn", "gu_s", "dn_s"):
        assert m[k].is_contiguous() and m[k].element_size() == 1, k


def pack_hc_down(w_down, w_inj=None):
    """Mix down weights [256, HC_DIM] + one extra 16-row tile whose rows 0..3 are the
    combine-gate (inject) rows: the down GEMM of a K-slice also yields the gate
    partials."""
    assert tuple(w_down.shape) == (HC_LOWRANK, HC_DIM), w_down.shape
    extra = torch.zeros(16, w_down.shape[1], dtype=w_down.dtype, device=w_down.device)
    if w_inj is not None:
        extra[: w_inj.shape[0]] = w_inj
    return pack_bf16(torch.cat([w_down, extra], dim=0).contiguous())


def pack_router(gate, shared_gate):
    """Router rows: the 256 routed logits, the shared-expert gate, 15 zero rows."""
    pad = torch.zeros(15, HIDDEN, dtype=torch.bfloat16, device=gate.device)
    return pack_bf16(torch.cat([gate, shared_gate, pad], dim=0).contiguous())


def pack_hc(norm, down, up, inj):
    """A hyper-connection mixer: hc_norm [HC_DIM], input_mix_weight_down [256, HC_DIM],
    input_mix_weight_up [HC_DIM, 256], block_inject_weight [4, HC_DIM] (None: the
    model-level mixer, no combine)."""
    return {
        "norm": norm.contiguous(),
        "down": pack_hc_down(down, inj),
        "up": pack_bf16(up.contiguous()),
        "inj": None if inj is None else inj.contiguous(),
    }


def pack_shared(gate_proj, up_proj, down_proj):
    """The bf16 shared expert: w13 `[gate; up] [1024, 2048]` and w2 `[2048, 512]`, packed."""
    return {
        "gu": pack_bf16(torch.cat([gate_proj, up_proj], dim=0).contiguous()),
        "dn": pack_bf16(down_proj.contiguous()),
    }


def pack_gdn_layer(w, moe, shared):
    """A GDN layer's views. w: the layer's bf16 tensors by kernel name (`hca` /
    `hcm`: pack_hc dicts, `in_proj_qkvz` [12288, 2048], `in_proj_ba` [64, 2048]
    ([b; a] rows), `out_proj` [2048, 4096], `conv1d` [8192, 4], `A_log` /
    `dt_bias` [32], `norm` [128], `gate` [256, 2048], `shared_gate` [1, 2048]);
    moe: the routed experts ({"fmt", "gu", "dn"[, "gu_s", "dn_s"]}); shared:
    pack_shared."""
    check_moe_params(moe)
    assert tuple(w["in_proj_qkvz"].shape) == (GDN_QKVZ, HIDDEN)
    assert tuple(w["in_proj_ba"].shape) == (2 * GDN_HV, HIDDEN)
    assert tuple(w["out_proj"].shape) == (HIDDEN, GDN_VAL_DIM)
    return {
        "hca": w["hca"],
        "hcm": w["hcm"],
        # [q k v | z | b | a]: the b / a rows are in_proj's last row tiles
        "ip": pack_bf16(torch.cat([w["in_proj_qkvz"], w["in_proj_ba"]]).contiguous()),
        "out": pack_bf16(w["out_proj"].contiguous()),
        "conv_w": w["conv1d"].reshape(w["conv1d"].shape[0], -1).contiguous(),
        "neg_a": (-torch.exp(w["A_log"].float())).contiguous(),
        "dt_bias": w["dt_bias"].float().contiguous(),
        "norm_w": w["norm"].float().contiguous(),
        "router": pack_router(w["gate"], w["shared_gate"]),
        "moe": moe,
        "shared": shared,
    }


def pack_moe_layer(w, moe, shared):
    """The views of a QSA layer's MLP half (`hcm`, `gate`, `shared_gate` of
    pack_gdn_layer's w) and, for a `qsa` layer, its `o_proj` [2048, 4096]."""
    check_moe_params(moe)
    out = {}
    if w.get("o_proj") is not None:
        assert tuple(w["o_proj"].shape) == (HIDDEN, GDN_VAL_DIM)
        out["out"] = pack_bf16(w["o_proj"].contiguous())
    return out | {
        "hcm": w["hcm"],
        "router": pack_router(w["gate"], w["shared_gate"]),
        "moe": moe,
        "shared": shared,
    }


def mix_ptr_row(hca):
    """Pointer table row of a `mix` layer (a pack_hc dict)."""
    row = [0] * LY.N_PTR
    _common_rows(row, {"hca": hca})
    return row


def moe_ptr_row(t):
    """Pointer table row of a `moe` / `qsa` layer."""
    row = [0] * LY.N_PTR
    _common_rows(row, t)
    if "out" in t:
        row[LY.P_OUT] = t["out"].data_ptr()
    return row


def _common_rows(row, t):
    """The hyper-connection, router and MoE pointers every layer row carries."""
    if "hca" in t:
        row[LY.P_HCA_NORM] = t["hca"]["norm"].data_ptr()
        row[LY.P_HCA_DOWN] = t["hca"]["down"].data_ptr()
        row[LY.P_HCA_UP] = t["hca"]["up"].data_ptr()
        if t["hca"]["inj"] is not None:  # None: the model-level mixer
            row[LY.P_HCA_INJ] = t["hca"]["inj"].data_ptr()
    if "moe" not in t:
        return
    row[LY.P_HCM_NORM] = t["hcm"]["norm"].data_ptr()
    row[LY.P_HCM_DOWN] = t["hcm"]["down"].data_ptr()
    row[LY.P_HCM_UP] = t["hcm"]["up"].data_ptr()
    row[LY.P_HCM_INJ] = t["hcm"]["inj"].data_ptr()
    row[LY.P_ROUTER] = t["router"].data_ptr()
    moe = t["moe"]
    row[LY.P_GU] = moe["gu"].data_ptr()
    row[LY.P_DN] = moe["dn"].data_ptr()
    if moe["fmt"] == "mxfp4":
        row[LY.P_GU_S] = moe["gu_s"].data_ptr()
        row[LY.P_DN_S] = moe["dn_s"].data_ptr()
    row[LY.P_SH_GU] = t["shared"]["gu"].data_ptr()
    row[LY.P_SH_DN] = t["shared"]["dn"].data_ptr()


def gdn_ptr_row(t, conv_state, ssm_state, state_indices):
    """Pointer table row of a GDN layer; conv / ssm state: the base of the layer's
    [slots, ...] state pools (their strides are build parameters); state_indices:
    the spec state indices of the layer's KV cache group (int32 [R, sidx_row])."""
    assert state_indices.dtype == torch.int32 and state_indices.stride(1) == 1
    row = [0] * LY.N_PTR
    _common_rows(row, t)
    row[LY.P_IP] = t["ip"].data_ptr()
    row[LY.P_CONV_W] = t["conv_w"].data_ptr()
    row[LY.P_NEG_A] = t["neg_a"].data_ptr()
    row[LY.P_DT_BIAS] = t["dt_bias"].data_ptr()
    row[LY.P_NORM_W] = t["norm_w"].data_ptr()
    row[LY.P_OUT] = t["out"].data_ptr()
    row[LY.P_CONV_STATE] = conv_state.data_ptr()
    row[LY.P_SSM_STATE] = ssm_state.data_ptr()
    row[LY.P_SIDX] = state_indices.data_ptr()
    return row


def global_ptr_row(num_accepted, hin_ssq, hout_ssq, extra=None):
    """The launch's global row: vLLM's accepted-token counts (int32 [R]) and the
    residual streams' sum-of-squares partials in / out (f32 [S, 4, NPART]);
    `extra`: {G_* slot: tensor or int} of the `att` / final mixer / PLE / MTP
    launches."""
    assert num_accepted.dtype == torch.int32 and num_accepted.is_contiguous()
    row = [0] * LY.N_PTR
    row[LY.G_NACC] = num_accepted.data_ptr()
    row[LY.G_HIN_SSQ] = hin_ssq.data_ptr()
    row[LY.G_HOUT_SSQ] = hout_ssq.data_ptr()
    for slot, v in (extra or {}).items():
        row[slot] = v.data_ptr() if isinstance(v, torch.Tensor) else int(v)
    return row


def pack_att_layer(w, moe, shared):
    """A QSA layer's views (run whole in the launch): w by kernel name (`hca` /
    `hcm`: pack_hc dicts, `qkv_proj` [9216, 2048], `index_qk_proj` [640, 2048],
    `o_proj` [2048, 4096], `q_norm` / `k_norm` [256], `index_q_norm` /
    `index_k_norm` [128], `gate` / `shared_gate` as pack_gdn_layer's)."""
    check_moe_params(moe)
    qp = torch.cat([w["qkv_proj"], w["index_qk_proj"]])
    assert tuple(qp.shape) == (LY.QP_ROWS, HIDDEN), qp.shape
    assert tuple(w["o_proj"].shape) == (HIDDEN, LY.QSA_OUT_K)
    return {
        "hca": w["hca"],
        "hcm": w["hcm"],
        "qp": pack_bf16(qp.contiguous()),
        "out": pack_bf16(w["o_proj"].contiguous()),
        "qnorm": w["q_norm"].contiguous(),
        "knorm": w["k_norm"].contiguous(),
        "iqnorm": w["index_q_norm"].contiguous(),
        "iknorm": w["index_k_norm"].contiguous(),
        "router": pack_router(w["gate"], w["shared_gate"]),
        "moe": moe,
        "shared": shared,
    }


def _byte_stride(t: torch.Tensor) -> int:
    return t.stride(0) * t.element_size()


def att_ptr_row(t, cache):
    """Pointer table row of an `att` layer: its views and the step's QSA caches
    and metadata (`kv` / `raw` / `comp` caches; `bt` / `cbt` / `rbt` block
    tables; `slot` / `rslot` / `cslot` slot mappings)."""
    row = [0] * LY.N_PTR
    _common_rows(row, t)
    row[LY.P_QP] = t["qp"].data_ptr()
    row[LY.P_OUT] = t["out"].data_ptr()
    row[LY.P_QNORM] = t["qnorm"].data_ptr()
    row[LY.P_KNORM] = t["knorm"].data_ptr()
    row[LY.P_IQNORM] = t["iqnorm"].data_ptr()
    row[LY.P_IKNORM] = t["iknorm"].data_ptr()
    for slot, stride, k in (
        (LY.P_KV, LY.P_KV_STRIDE, "kv"),
        (LY.P_RAW, LY.P_RAW_STRIDE, "raw"),
        (LY.P_COMP, LY.P_COMP_STRIDE, "comp"),
    ):
        row[slot] = cache[k].data_ptr()
        row[stride] = _byte_stride(cache[k])
    for slot, stride, k in (
        (LY.P_BT, LY.P_BT_STRIDE, "bt"),
        (LY.P_CBT, LY.P_CBT_STRIDE, "cbt"),
        (LY.P_RBT, LY.P_RBT_STRIDE, "rbt"),
    ):
        assert cache[k].dtype == torch.int32 and cache[k].stride(1) == 1, k
        row[slot] = cache[k].data_ptr()
        row[stride] = cache[k].stride(0)
    for slot, k in ((LY.P_SLOT, "slot"), (LY.P_RSLOT, "rslot"), (LY.P_CSLOT, "cslot")):
        assert cache[k].dtype == torch.int64, k
        row[slot] = cache[k].data_ptr()
    return row


def pack_ple(ple) -> dict:
    """The views of vLLM's `Qwen4ExpPLELayer` the launches read (pack_ple_weights)."""
    emb = ple.ple_embedding
    return pack_ple_weights(
        ple.kv_proj.weight,
        ple.norm_key.weight,
        ple.norm_query.weight,
        ple.norm_conv.weight,
        ple.conv1d.weight,
        emb.layer_multipliers,
        emb.eos_token_id,
        emb.ngram_heads_vocab_sizes,
        emb.ngram_heads_offsets,
        ple_table(emb.ngram_embedding),
    )


def ple_table(ngram_embedding) -> torch.Tensor | None:
    """The n-gram embedding table as the GPU reads it: the device table, or the UVA
    view of a pinned host one (vLLM's Engram CPU offload); None if neither."""
    w = ngram_embedding.weight
    if w.is_cuda:
        return w
    return getattr(ngram_embedding, "_uva_weight", None)


def pack_ple_weights(
    kv_proj, norm_key, norm_query, norm_conv, conv1d, mult, eos, sizes, offsets, table
) -> dict:
    """The packed bf16 kv_proj, the norm and short-conv weights (bf16), the n-gram
    hash table (int64 [multipliers, eos, sizes, offsets]) and the bf16 n-gram
    embedding table (read in place)."""
    dev = mult.device
    meta = torch.cat(
        [
            mult.reshape(-1)[: LY.NGRAM_CTX + 1].long(),
            torch.tensor([eos], dtype=torch.long, device=dev),
            sizes.long(),
            offsets.long(),
        ]
    ).contiguous()
    assert meta.numel() == LY.NGRAM_META_WORDS
    bf = torch.bfloat16
    return {
        "kv": pack_bf16(kv_proj.detach().to(bf).contiguous()),
        "nk": norm_key.detach().to(bf).contiguous(),
        "nq": norm_query.detach().to(bf).contiguous(),
        "nc": norm_conv.detach().to(bf).contiguous(),
        "cw": conv1d.detach().to(bf).reshape(-1, LY.PLE_KS).contiguous(),
        "meta": meta,
        "table": table,
    }


def ple_ptr_row(row, v, cache) -> None:
    """A PLE layer's PLE pointers (into its GDN row): views `v` (pack_ple) and the
    step's short-conv `cache` (`state` [blocks, W, 8192] bf16, `slots` the spec
    state indices, `nacc` num_accepted_tokens)."""
    row[LY.P_PLE_KV] = v["kv"].data_ptr()
    row[LY.P_PLE_NK] = v["nk"].data_ptr()
    row[LY.P_PLE_NQ] = v["nq"].data_ptr()
    row[LY.P_PLE_NC] = v["nc"].data_ptr()
    row[LY.P_PLE_CW] = v["cw"].data_ptr()
    row[LY.P_PLE_STATE] = cache["state"].data_ptr()
    row[LY.P_PLE_STATE_STRIDE] = _byte_stride(cache["state"])
    row[LY.P_PLE_SLOTS] = cache["slots"].data_ptr()
    row[LY.P_PLE_SLOT_STRIDE] = cache["slots"].stride(0)
    row[LY.P_PLE_NACC] = cache["nacc"].data_ptr()


def pack_mtp_fusion(mtp) -> dict:
    """The MTP draft's input fusion of vLLM's `Qwen4ExpMultiTokenPredictor`."""
    return pack_mtp_weights(
        mtp.fc_embedding.weight,
        mtp.fc_hidden.weight,
        mtp.pre_fc_norm_embedding.weight,
        mtp.pre_fc_norm_hidden.weight,
        mtp.embed_tokens.weight,
    )


def pack_mtp_weights(fc_embedding, fc_hidden, norm_embedding, norm_hidden, embed):
    """Packed bf16 fc_embedding / fc_hidden, the bf16 Gemma norm weights of the
    embedding and of the hidden streams, the embedding table (read in place)."""
    bf = torch.bfloat16
    return {
        "fe": pack_bf16(fc_embedding.detach().to(bf).contiguous()),
        "fh": pack_bf16(fc_hidden.detach().to(bf).contiguous()),
        "ne": norm_embedding.detach().to(bf).contiguous(),
        "nh": norm_hidden.detach().to(bf).contiguous(),
        "embed": embed,
    }


def residual_ssq(h: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """The sum-of-squares partials a launch reads with residual streams it did not
    produce: f32 [S, 4, NPART], partial p of (row t, branch b) over elements
    [16 p, 16 p + 16) of the branch."""
    s = h.shape[0]
    v = h.view(s, 4, LY.NPART, 16).float()
    ssq = v.mul(v).sum(-1)
    if out is None:
        return ssq
    return out.copy_(ssq)


def unshuffle16(w):
    """Aiter shuffle_weight(w, (16, 16)) inverse for 1-byte elements: [N, K] storage
    -> row-major [N, K] bytes."""
    w = w.view(torch.uint8)
    rows, kb = w.shape
    return (
        w.reshape(rows // 16, kb // 32, 2, 16, 16)
        .permute(0, 3, 1, 2, 4)
        .reshape(rows, kb)
    )


def unshuffle_moe_expert(m, e):
    """Expert e of the AITER-layout MXFP4 params back to the checkpoint layout:
    -> (gate [512, 1024], up [512, 1024], down [2048, 256], gate_s [512, 64],
    up_s [512, 64], down_s [2048, 16])."""
    I, IP = LY.MOE_INTER, LY.MOE_INTER_PAD

    def s_un(s):
        # e8m0_shuffle inverse: [a, d, f, c, e, b] -> [32 a + 16 b + c, 8 d + 4 e + f]
        rows, g = s.shape
        return (
            s.reshape(rows // 32, g // 8, 4, 16, 2, 2)
            .permute(0, 5, 3, 1, 4, 2)
            .reshape(rows, g)
        )

    gu, gus = unshuffle16(m["gu"][e]), s_un(m["gu_s"][e].view(torch.uint8))
    dn, dns = unshuffle16(m["dn"][e]), s_un(m["dn_s"][e].view(torch.uint8))
    return (
        gu[:I],
        gu[IP : IP + I],
        dn[:, : I // 2],
        gus[:I, :],
        gus[IP : IP + I, :],
        dns[:, : I // 32],
    )
