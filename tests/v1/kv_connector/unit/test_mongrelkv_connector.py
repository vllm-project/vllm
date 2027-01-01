# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Comprehensive unit and scheduler/worker integration tests for
MongrelKVConnector and mongrelkv_page.py.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import struct
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pybase64 as base64
import pytest
import torch

from tests.v1.kv_connector.unit.utils import (
    allocate_kv_caches,
    assert_scheduler_empty,
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_group,
)
from vllm import SamplingParams
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorRole,
    supports_hma,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector import (
    MONGRELKV_SALT_PREFIX,
    STANDARD_SALT_ESCAPE_PREFIX,
    MongrelKVConnector,
    MongrelKVConnectorConfig,
    MongrelKVConnectorMetadata,
    MongrelKVLoadTask,
    MongrelKVPageLoadSpec,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page import (
    BOLT_GLOBAL_HEAD_DIM,
    BOLT_GLOBAL_ROPE_BASE,
    BOLT_GLOBAL_ROPE_DIM,
    BOLT_KV_HEADS,
    BOLT_LOCAL_HEAD_DIM,
    CHSP_KV_TYPE_F32_REJECTED,
    CHSP_MAGIC,
    HYBRID_ENVELOPE_BYTES,
    HYBRID_FLAG_RECURRENT_QUANT_INT8_G32,
    MAX_MONGREL_KV_LAYERS,
    MHSP_LAYER_ROW_BYTES,
    MHSP_LAYER_TYPE_GDN,
    MHSP_LAYER_TYPE_MTP,
    MHSP_LAYER_TYPE_QSA,
    MHSP_MAGIC,
    MHSP_PRESENCE_CONV,
    MHSP_PRESENCE_GDN,
    MHSP_PRESENCE_INDEXER,
    MHSP_PRESENCE_KV,
    MONGREL_KV_HEADER_BYTES,
    MONGREL_KV_HEADER_FMT,
    MONGREL_KV_MAGIC,
    MONGREL_KV_QUANT_MIXED_V2,
    MONGREL_KV_V1_DESC_FMT,
    MONGREL_KV_V2_DESC_BYTES,
    MONGREL_KV_V2_DESC_FMT,
    SCOPE_GENERIC_GLOBAL,
    SCOPE_ID_GENERIC_GLOBAL,
    SCOPE_LAYERS_MAP,
    SCOPE_TO_WIRE_ID,
    WIRE_ID_TO_SCOPE,
    CascadeAttnLayer,
    CascadeHeader,
    CascadeMambaLayer,
    CascadeStatePage,
    HybridEnvelope,
    HybridKvType,
    HybridRecurrentQuant,
    KvQuantKind,
    MkkvPage,
    MongrelKVCodecError,
    MongrelKVError,
    MongrelKVPageStore,
    MongrelKVSecurityError,
    PageSecurityPolicy,
    Qwen4GdnState,
    Qwen4Header,
    Qwen4IndexerState,
    Qwen4LayerRow,
    Qwen4LayerState,
    Qwen4StatePage,
    compute_combined_page_checksum,
    compute_crc32,
    compute_prefix_cache_isolation_salt,
    compute_sha256_hex,
    decode_any_page,
    decode_chsp,
    decode_hybrid_int8_g32,
    decode_mhsp,
    decode_mkkv,
    dequantize_hybrid_kv_to_f32,
    dequantize_mkkv_tensor,
    encode_hybrid_kv_tensor,
    encode_mkkv_v1,
    encode_mkkv_v2,
    encode_recurrent_state,
    escape_standard_cache_salt,
    format_crc32_hex,
    parse_strict_json_object,
    read_hmac_key_file,
    rebase_rope_keys_f32,
    resolve_confined_page_path,
    scope_has_local_layers,
    sign_manifest_hmac,
    validate_closed_manifest_schema,
    verify_crc32,
    verify_manifest_hmac,
    verify_page_security,
)
from vllm.forward_context import ForwardContext
from vllm.utils.hashing import sha256 as vllm_sha256
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheViews,
    KVQuantMode,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import FinishReason, Request, RequestStatus
from vllm.v1.worker.utils import allocate_kv_cache

pytestmark = pytest.mark.cpu_test

# Optional canonical Mindfall golden Python encoder (opt-in via env var)
_MINDFALL_GOLDEN_ENV = os.environ.get("MINDFALL_GOLDEN_SCRIPT", "")
_MINDFALL_GOLDEN_SCRIPT = Path(_MINDFALL_GOLDEN_ENV) if _MINDFALL_GOLDEN_ENV else None


# ---------------------------------------------------------------------------
# Helpers & fixture builders
# ---------------------------------------------------------------------------


def _fp32_bytes(seed: int) -> bytes:
    return bytes([seed & 0xFF]) * 32


def _tok_hist_sha256(tok_hist: np.ndarray) -> bytes:
    return hashlib.sha256(
        np.ascontiguousarray(tok_hist, dtype="<u4").tobytes()
    ).digest()


_REQ_SEQ = 100_000


def _create_request_with_tokens(
    prompt_token_ids: list[int],
    *,
    max_tokens: int = 1,
    block_size: int = 16,
    request_id: str | None = None,
) -> Request:
    global _REQ_SEQ
    _REQ_SEQ += 1
    init_none_hash(vllm_sha256)
    sp = SamplingParams(max_tokens=max_tokens)
    sp.update_from_generation_config({}, 50256)
    return Request(
        request_id=request_id or f"mk-req-{_REQ_SEQ}",
        prompt_token_ids=list(prompt_token_ids),
        sampling_params=sp,
        pooling_params=None,
        mm_features=None,
        block_hasher=get_request_block_hasher(block_size, vllm_sha256),
    )


def _make_canonical_manifest(
    *,
    blob: bytes,
    raw_bytes: bytes = b"synthetic raw document\n",
    model_fingerprint: str = "bolt-e4b-test",
    tokenizer_fingerprint: str = "bolt-tok-v1",
    representation_kind: str = "mongrel_kv",
    layer_set: list[int] | None = None,
    shape: list[int] | None = None,
    dtype: str = "mixed_v2",
    quantization: str = "mixed_v2",
    position_contract: str = "rope_delta",
    payload_reference: str = "doc1.mkkv",
    hmac_key: bytes | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Build a canonical 25-field closed-schema MemoryPageManifest dict."""
    manifest: dict[str, Any] = {
        "memory_id": 1,
        "revision_id": 1,
        "parent_id": None,
        "lineage_id": 1,
        "principal_scope": [100, 200],
        "policy_generation": 1,
        "transaction_generation": 1,
        "valid_from_ts": 1_700_000_000,
        "valid_to_ts": 1_900_000_000,
        "content_hash": compute_sha256_hex(raw_bytes),
        "source_byte_ranges": [[0, len(raw_bytes)]],
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "token_ids": [1, 2, 3, 4],
        "byte_token_map": [[0, 0]],
        "embedder_fingerprint": "none",
        "representation_kind": representation_kind,
        "model_fingerprint": model_fingerprint,
        "adapter_fingerprint": None,
        "layer_set": [5, 11, 17, 23] if layer_set is None else layer_set,
        "shape": [4, 16, 2] if shape is None else shape,
        "dtype": dtype,
        "quantization": quantization,
        "position_contract": position_contract,
        "payload_reference": payload_reference,
        "checksum": compute_combined_page_checksum(raw_bytes, blob),
    }
    manifest.update(overrides)
    if hmac_key is not None:
        manifest.pop("manifest_hmac_hex", None)
        manifest["manifest_hmac_hex"] = sign_manifest_hmac(manifest, hmac_key)
    return manifest


def _make_q8_0_kv_bytes(arr_f32: np.ndarray) -> bytes:
    """Pack FP32 `(n_pos, n_kv_heads, head_dim)` into ggml Q8_0 blocks
    (2 B LE FP16 scale + 32 B int8 per 32 elements)."""
    flat = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1)
    assert flat.size % 32 == 0
    groups = flat.reshape(-1, 32)
    amax = np.max(np.abs(groups), axis=1)
    scales_f16 = (
        np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32).astype("<f2")
    )
    eff = scales_f16.astype(np.float32)
    eff = np.where(eff > 0.0, eff, 1.0)
    q = np.clip(np.rint(groups / eff[:, None]), -127, 127).astype(np.int8)
    packed = np.empty((groups.shape[0], 34), dtype=np.uint8)
    packed[:, :2] = scales_f16.view(np.uint8).reshape(-1, 2)
    packed[:, 2:] = q.view(np.uint8)
    return packed.tobytes()


def _make_bolt_synthetic_kv(
    scope: str = "fa_5_11_17_23",
    n_tokens: int = 16,
    n_kv_heads: int = BOLT_KV_HEADS,
    seed: int = 7,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    layers_kv: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for lid in SCOPE_LAYERS_MAP[scope]:
        hd = (
            BOLT_GLOBAL_HEAD_DIM
            if lid in {5, 11, 17, 23, 29, 35, 41}
            else BOLT_LOCAL_HEAD_DIM
        )
        k = rng.normal(0.0, 0.5, size=(n_tokens, n_kv_heads, hd)).astype(np.float32)
        v = rng.normal(0.0, 0.5, size=(n_tokens, n_kv_heads, hd)).astype(np.float32)
        layers_kv[lid] = (k, v)
    return layers_kv


def _make_qwen4_page(
    *,
    n_pos: int = 8,
    kv_type: HybridKvType = HybridKvType.F16,
    head_dim: int = 64,
    n_kv_heads: int = 2,
    idx_hd: int = 2,
    idx_kpool: int = 2,
    gdn_nv: int = 4,
    gdn_dk: int = 8,
    gdn_dv: int = 8,
    has_mtp: int = 1,
) -> Qwen4StatePage:
    hdr = Qwen4Header(
        hidden=8,
        n_layers=2,
        n_qsa=1,
        n_gdn=1,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        idx_hd=idx_hd,
        idx_kpool=idx_kpool,
        ple_index=0,
        hc=2,
        gdn_nk=2,
        gdn_nv=gdn_nv,
        gdn_dk=gdn_dk,
        gdn_dv=gdn_dv,
        gdn_dconv=3,
        ple_conv_k=2,
        ple_ngram=2,
        vocab=100,
        kv_type=kv_type,
        has_mtp=has_mtp,
    )
    rng = np.random.default_rng(42)
    k_f32 = rng.normal(0.0, 0.5, size=(n_pos, hdr.n_kv_heads, hdr.head_dim)).astype(
        np.float32
    )
    v_f32 = rng.normal(0.0, 0.5, size=(n_pos, hdr.n_kv_heads, hdr.head_dim)).astype(
        np.float32
    )
    if kv_type is HybridKvType.F16:
        k_bytes = k_f32.astype("<f2").tobytes()
        v_bytes = v_f32.astype("<f2").tobytes()
    else:
        k_bytes = _make_q8_0_kv_bytes(k_f32)
        v_bytes = _make_q8_0_kv_bytes(v_f32)

    pool_stride = idx_kpool
    n_pool = n_pos // pool_stride
    ring_el = hdr.indexer_ring_elements()
    pooled_el = n_pool * hdr.idx_hd
    conv_el = hdr.gdn_conv_elements()
    state_el = hdr.gdn_state_elements()

    qsa_layer = Qwen4LayerState(
        row=Qwen4LayerRow(
            layer_id=0,
            layer_type=MHSP_LAYER_TYPE_QSA,
            presence=MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
            pool_stride=pool_stride,
            n_pool=n_pool,
        ),
        k_bytes=k_bytes,
        v_bytes=v_bytes,
        indexer=Qwen4IndexerState(
            ring=np.linspace(-0.5, 0.5, ring_el, dtype=np.float32),
            pooled_keys=np.linspace(0.1, 0.9, pooled_el, dtype=np.float32),
        ),
    )
    gdn_layer = Qwen4LayerState(
        row=Qwen4LayerRow(
            layer_id=1,
            layer_type=MHSP_LAYER_TYPE_GDN,
            presence=MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
            pool_stride=1,
            n_pool=n_pos,
        ),
        gdn=Qwen4GdnState(
            conv_state=np.arange(conv_el, dtype=np.float32) * 0.05 - 0.25,
            state=(
                np.cos(np.arange(state_el, dtype=np.float32) * 0.041) * 2.25 - 0.15
            ).astype(np.float32),
        ),
    )
    layers: list[Qwen4LayerState] = [qsa_layer, gdn_layer]
    if has_mtp:
        layers.append(
            Qwen4LayerState(
                row=Qwen4LayerRow(
                    layer_id=2,
                    layer_type=MHSP_LAYER_TYPE_MTP,
                    presence=MHSP_PRESENCE_KV,
                    pool_stride=1,
                    n_pool=n_pos,
                ),
                k_bytes=k_bytes,
                v_bytes=v_bytes,
            )
        )

    tok_hist = np.arange(n_pos, dtype=np.int32)
    return Qwen4StatePage(
        envelope=HybridEnvelope(
            magic=MHSP_MAGIC,
            version=1,
            flags=0,
            header_bytes=HYBRID_ENVELOPE_BYTES,
            payload_bytes=0,
            n_pos=n_pos,
            tmax=128,
            model_fingerprint=_fp32_bytes(1),
            tokenizer_fingerprint=_fp32_bytes(2),
            adapter_fingerprint=_fp32_bytes(3),
            prefix_token_sha256=_tok_hist_sha256(tok_hist),
        ),
        header=hdr,
        layers=tuple(layers),
        ple_conv=np.full(hdr.ple_conv_elements(), 0.125, dtype=np.float32),
        tok_hist=tok_hist,
        last_h_nextn=np.full(hdr.nextn_elements(), 1.5, dtype=np.float32),
    )


def _make_cascade_page(
    *,
    n_pos: int = 8,
    kv_type: HybridKvType = HybridKvType.F16,
    head_dim: int = 64,
    n_mamba: int = 2,
    n_attn: int = 1,
) -> CascadeStatePage:
    hdr = CascadeHeader(
        hidden=8,
        n_mamba=n_mamba,
        n_attn=n_attn,
        n_heads=4,
        n_kv_heads=2,
        head_dim=head_dim,
        rope_dim=32,
        ssm_conv_kernel=3,
        ssm_inner_size=32,
        ssm_n_groups=1,
        ssm_state_size=8,
        ssm_n_heads=4,
        ssm_head_dim=8,
        kv_type=kv_type,
        last_hidden_valid=1,
        position_contract=b"engine_post_rope",
        layer_pattern=b"MMA" if (n_mamba == 2 and n_attn == 1) else b"",
    )
    conv_el = hdr.conv_elements()
    ssm_el = hdr.ssm_elements()
    rng = np.random.default_rng(123)
    k_f32 = rng.normal(0.0, 0.5, size=(n_pos, hdr.n_kv_heads, hdr.head_dim)).astype(
        np.float32
    )
    v_f32 = rng.normal(0.0, 0.5, size=(n_pos, hdr.n_kv_heads, hdr.head_dim)).astype(
        np.float32
    )
    if kv_type is HybridKvType.F16:
        k_bytes = k_f32.astype("<f2").tobytes()
        v_bytes = v_f32.astype("<f2").tobytes()
    else:
        k_bytes = _make_q8_0_kv_bytes(k_f32)
        v_bytes = _make_q8_0_kv_bytes(v_f32)

    mamba_layers = tuple(
        CascadeMambaLayer(
            conv_state=np.arange(conv_el, dtype=np.float32) * 0.25 + float(i),
            ssm_state=(
                np.sin(np.arange(ssm_el, dtype=np.float32) * 0.037) * 1.5 + 0.1 * i
            ).astype(np.float32),
        )
        for i in range(n_mamba)
    )
    attn_layers = tuple(
        CascadeAttnLayer(k_bytes=k_bytes, v_bytes=v_bytes) for _ in range(n_attn)
    )
    return CascadeStatePage(
        envelope=HybridEnvelope(
            magic=CHSP_MAGIC,
            version=1,
            flags=0,
            header_bytes=HYBRID_ENVELOPE_BYTES,
            payload_bytes=0,
            n_pos=n_pos,
            tmax=64,
            model_fingerprint=_fp32_bytes(11),
            tokenizer_fingerprint=_fp32_bytes(22),
            adapter_fingerprint=_fp32_bytes(33),
            prefix_token_sha256=_fp32_bytes(44),
        ),
        header=hdr,
        mamba_layers=mamba_layers,
        attn_layers=attn_layers,
        last_hidden=np.linspace(-0.5, 0.5, hdr.hidden, dtype=np.float32),
    )


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64).reshape(-1)
    b64 = b.astype(np.float64).reshape(-1)
    return float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64)))


def _make_bolt_hybrid_kv_cache_config(
    vllm_config: Any,
    *,
    num_blocks: int = 32,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cpu",
) -> tuple[KVCacheConfig, KVCacheViews]:
    """Allocate a realistic Bolt E4B hybrid KV cache:
    Group 0: global full-attention layers [5, 11, 17, 23] (head_dim=512).
    Group 1: sliding-window attention layers [0..4, 6] (head_dim=256, sw=512).
    """
    block_size = vllm_config.cache_config.block_size
    global_layers = [f"model.layers.{lid}.self_attn.attn" for lid in (5, 11, 17, 23)]
    swa_layers = [f"model.layers.{lid}.self_attn.attn" for lid in (0, 1, 2, 3, 4, 6)]

    global_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=BOLT_KV_HEADS,
        head_size=BOLT_GLOBAL_HEAD_DIM,
        dtype=dtype,
    )
    # Match page_size_bytes between groups by doubling SWA block_size (256 vs 512)
    swa_spec = AttentionSpec(
        block_size=block_size * 2,
        num_kv_heads=BOLT_KV_HEADS,
        head_size=BOLT_LOCAL_HEAD_DIM,
        dtype=dtype,
    )
    assert global_spec.page_size_bytes == swa_spec.page_size_bytes

    groups = [
        make_kv_cache_group(
            global_layers, global_spec, manager_cls=FullAttentionManager
        ),
        make_kv_cache_group(
            swa_layers,
            swa_spec,
            manager_config=SlidingWindowManager.config(sliding_window=512),
        ),
    ]
    return allocate_kv_caches(vllm_config, groups, num_blocks=num_blocks, device=device)


def _make_hybrid_vllm_config(
    *,
    kv_connector_extra_config: dict[str, Any],
    block_size: int = 16,
    kv_load_failure_policy: str = "fail",
) -> Any:
    cfg = create_vllm_config(
        kv_connector="MongrelKVConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config=kv_connector_extra_config,
        block_size=block_size,
        kv_load_failure_policy=kv_load_failure_policy,  # type: ignore[arg-type]
    )
    cfg.scheduler_config.disable_hybrid_kv_cache_manager = False
    return cfg


def _make_hybrid_scheduler(vllm_config: Any, kv_cache_config: KVCacheConfig) -> Any:
    sched_bs = math.lcm(*(g.block_size for g in kv_cache_config.kv_cache_groups))
    hash_bs = math.gcd(*(g.block_size for g in kv_cache_config.kv_cache_groups))
    return create_scheduler(
        vllm_config,
        num_blocks=kv_cache_config.num_blocks,
        kv_cache_config=kv_cache_config,
        hash_block_size=hash_bs,
        scheduler_block_size=sched_bs,
    )


def _make_dummy_forward_context() -> ForwardContext:
    return ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        dp_metadata=None,
    )


# ---------------------------------------------------------------------------
# 1. Factory registration & HMA compliance
# ---------------------------------------------------------------------------


def test_factory_registration_and_hma_support():
    cls = KVConnectorFactory.get_connector_class_by_name("MongrelKVConnector")
    assert cls is MongrelKVConnector
    assert supports_hma(cls) is True


# ---------------------------------------------------------------------------
# 2. Byte-exact MKKV v1/v2 roundtrip & cross-codec parity against Mindfall
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scope", ["fa_5_11_17_23", "fa_plus_22"])
@pytest.mark.parametrize(
    "quant", [KvQuantKind.BF16, KvQuantKind.INT8_G32, KvQuantKind.INT4_G32]
)
def test_mkkv_v1_roundtrip_and_mindfall_parity(scope: str, quant: KvQuantKind):
    n_tokens = 4
    layers_kv = _make_bolt_synthetic_kv(scope=scope, n_tokens=n_tokens, seed=7)
    blob = encode_mkkv_v1(
        scope=scope, quant=quant, n_tokens=n_tokens, layers_kv=layers_kv
    )

    parsed = decode_mkkv(blob, strict_bolt_geometry=True)
    assert isinstance(parsed, MkkvPage)
    assert parsed.version == 1
    assert not parsed.is_mixed_v2
    assert parsed.scope == scope
    assert parsed.page_quant is quant
    assert parsed.n_tokens == n_tokens
    assert parsed.n_kv_heads == BOLT_KV_HEADS
    assert parsed.layer_ids == SCOPE_LAYERS_MAP[scope]

    for layer in parsed.layers:
        k_dec, v_dec = parsed.dequantize_layer(layer)
        k_src, v_src = layers_kv[layer.layer_id]
        tol = (
            0.02
            if quant is KvQuantKind.BF16
            else (0.03 if quant is KvQuantKind.INT8_G32 else 0.25)
        )
        assert np.max(np.abs(k_dec - k_src)) < tol
        assert np.max(np.abs(v_dec - v_src)) < tol

    # Byte-for-byte parity with Mindfall's canonical Python codec when available
    if _MINDFALL_GOLDEN_SCRIPT is not None and _MINDFALL_GOLDEN_SCRIPT.is_file():
        spec = importlib.util.spec_from_file_location(
            "mindfall_golden", _MINDFALL_GOLDEN_SCRIPT
        )
        assert spec is not None and spec.loader is not None
        golden = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(golden)
        ref_blob = golden.encode_mongrel_kv_v1(
            scope=scope, quant=quant.value, n_tokens=n_tokens, layers_kv=layers_kv
        )
        assert blob == ref_blob, "MKKV v1 bytes diverged from Mindfall canonical codec!"
        ref_dec = golden.decode_mongrel_kv_v1(blob)
        for layer in parsed.layers:
            k_dec, v_dec = parsed.dequantize_layer(layer)
            k_ref, v_ref = ref_dec["layers"][layer.layer_id]
            assert np.array_equal(k_dec.view(np.uint32), k_ref.view(np.uint32))
            assert np.array_equal(v_dec.view(np.uint32), v_ref.view(np.uint32))


def test_mkkv_v2_mixed_l23q8_restq4_roundtrip_and_mindfall_parity():
    scope = "fa_5_11_17_23"
    n_tokens = 6
    layers_kv = _make_bolt_synthetic_kv(scope=scope, n_tokens=n_tokens, seed=99)
    layer_quants = {
        5: KvQuantKind.INT4_G32,
        11: KvQuantKind.INT4_G32,
        17: KvQuantKind.INT4_G32,
        23: KvQuantKind.INT8_G32,
    }
    blob = encode_mkkv_v2(
        scope=scope,
        n_tokens=n_tokens,
        layers_kv=layers_kv,
        layer_quants=layer_quants,
    )
    parsed = decode_mkkv(blob, strict_bolt_geometry=True)
    assert parsed.version == 2
    assert parsed.is_mixed_v2 is True
    assert parsed.effective_quant_str == "mixed_v2"
    assert {layer.layer_id: layer.quant for layer in parsed.layers} == layer_quants

    if _MINDFALL_GOLDEN_SCRIPT is not None and _MINDFALL_GOLDEN_SCRIPT.is_file():
        spec = importlib.util.spec_from_file_location(
            "mindfall_golden", _MINDFALL_GOLDEN_SCRIPT
        )
        assert spec is not None and spec.loader is not None
        golden = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(golden)
        ref_blob = golden.encode_mongrel_kv_v2(
            scope=scope,
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            layer_quants={k: v.value for k, v in layer_quants.items()},
        )
        assert blob == ref_blob, "MKKV v2 bytes diverged from Mindfall canonical codec!"
        ref_dec = golden.decode_mongrel_kv_v2(blob)
        for layer in parsed.layers:
            k_dec, v_dec = parsed.dequantize_layer(layer)
            k_ref, v_ref = ref_dec["layers"][layer.layer_id]
            assert np.array_equal(k_dec.view(np.uint32), k_ref.view(np.uint32))
            assert np.array_equal(v_dec.view(np.uint32), v_ref.view(np.uint32))


def test_mkkv_v1_exact_signed_int4_nibbles():
    """Exact bit-level test of signed two's-complement INT4 [-8, 7] unpacking."""
    n_kv_heads, n_tokens, head_dim = 2, 1, 64
    elems = n_tokens * n_kv_heads * head_dim  # 128
    data_len = elems // 2  # 64
    scales_len = (elems // 32) * 2  # 8

    header = struct.pack(
        "<4sHBBHHIHH",
        MONGREL_KV_MAGIC,
        1,
        3,  # donor_23_only
        2,  # v1 int4_g32
        32,
        n_kv_heads,
        n_tokens,
        1,
        0,
    )
    desc = struct.pack(
        "<HHBBIIII", 23, head_dim, 1, 0, data_len, data_len, scales_len, scales_len
    )
    k_data = bytearray(data_len)
    v_data = bytearray(data_len)
    k_data[0] = 0x78  # lo=-8 (0x8), hi=+7 (0x7)
    k_data[1] = 0x1F  # lo=-1 (0xF), hi=+1 (0x1)
    v_data[0] = 0x87  # lo=+7 (0x7), hi=-8 (0x8)
    k_scales = np.full(elems // 32, 0.5, dtype="<f2").tobytes()
    v_scales = np.full(elems // 32, 0.25, dtype="<f2").tobytes()

    blob = header + desc + bytes(k_data) + bytes(v_data) + k_scales + v_scales
    parsed = decode_mkkv(blob, strict_bolt_geometry=False)
    k_out, v_out = parsed.dequantize_layer(parsed.layers[0])
    flat_k = k_out.reshape(-1)
    flat_v = v_out.reshape(-1)
    assert flat_k[0] == -4.0
    assert flat_k[1] == 3.5
    assert flat_k[2] == -0.5
    assert flat_k[3] == 0.5
    assert flat_v[0] == 1.75
    assert flat_v[1] == -2.0


# ---------------------------------------------------------------------------
# 3. Hybrid recurrent-state codecs: MHSP v1/v2 (Qwen4) & CHSP v1/v2 (Cascade 3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_type", [HybridKvType.F16, HybridKvType.Q8_0])
def test_mhsp_v1_v2_roundtrip_and_322x_compression_ratio(kv_type: HybridKvType):
    page = _make_qwen4_page(n_pos=8, kv_type=kv_type, gdn_nv=4, gdn_dk=8, gdn_dv=32)
    v1_bytes = page.encode(HybridRecurrentQuant.FP32)
    dec_v1 = decode_mhsp(v1_bytes)
    assert dec_v1.envelope.version == 1
    assert dec_v1.recurrent_quant is HybridRecurrentQuant.FP32
    assert dec_v1.encode(HybridRecurrentQuant.FP32) == v1_bytes

    for quant in (HybridRecurrentQuant.INT8_G32, HybridRecurrentQuant.BF16):
        v2_bytes = page.encode(quant)
        assert len(v2_bytes) < len(v1_bytes)
        dec_v2 = decode_any_page(v2_bytes)
        assert isinstance(dec_v2, Qwen4StatePage)
        assert dec_v2.envelope.version == 2
        assert dec_v2.recurrent_quant is quant
        # Non-GDN-state fields must be bit-identical
        assert dec_v2.header == page.header
        assert np.array_equal(dec_v2.ple_conv, page.ple_conv)
        assert np.array_equal(dec_v2.tok_hist, page.tok_hist)
        assert np.array_equal(dec_v2.last_h_nextn, page.last_h_nextn)
        assert dec_v2.layers[0].k_bytes == page.layers[0].k_bytes
        assert dec_v2.layers[0].v_bytes == page.layers[0].v_bytes
        assert dec_v2.layers[1].gdn is not None and page.layers[1].gdn is not None
        assert np.array_equal(
            dec_v2.layers[1].gdn.conv_state, page.layers[1].gdn.conv_state
        )
        assert (
            dec_v2.layers[1].gdn.state is not None
            and page.layers[1].gdn.state is not None
        )
        assert (
            _cosine_similarity(page.layers[1].gdn.state, dec_v2.layers[1].gdn.state)
            > 0.9999
        )

    # Exact Qwen4-35B 3.22x production compression ratio (30 GDN layers @ 38 tok)
    gdn_el = 32 * 128 * 128
    gdn_v1 = 30 * HybridRecurrentQuant.FP32.encoded_byte_len(gdn_el)
    gdn_v2 = 30 * HybridRecurrentQuant.INT8_G32.encoded_byte_len(gdn_el)
    assert gdn_v1 == 62_914_560
    assert gdn_v2 == 16_711_680
    mhsp_v1_38 = 67_058_316
    mhsp_v2_38 = mhsp_v1_38 - gdn_v1 + gdn_v2
    assert mhsp_v2_38 == 20_855_436
    assert 3.20 <= (mhsp_v1_38 / mhsp_v2_38) <= 3.23


@pytest.mark.parametrize("kv_type", [HybridKvType.F16, HybridKvType.Q8_0])
def test_chsp_v1_v2_roundtrip_and_342x_compression_ratio(kv_type: HybridKvType):
    page = _make_cascade_page(n_pos=8, kv_type=kv_type, head_dim=128)
    v1_bytes = page.encode(HybridRecurrentQuant.FP32)
    dec_v1 = decode_chsp(v1_bytes)
    assert dec_v1.envelope.version == 1
    assert dec_v1.encode(HybridRecurrentQuant.FP32) == v1_bytes

    for quant in (HybridRecurrentQuant.INT8_G32, HybridRecurrentQuant.BF16):
        v2_bytes = page.encode(quant)
        assert len(v2_bytes) < len(v1_bytes)
        dec_v2 = decode_any_page(v2_bytes)
        assert isinstance(dec_v2, CascadeStatePage)
        assert dec_v2.envelope.version == 2
        assert dec_v2.recurrent_quant is quant
        assert dec_v2.header == page.header
        assert dec_v2.attn_layers == page.attn_layers
        assert np.array_equal(dec_v2.last_hidden, page.last_hidden)
        for orig, got in zip(page.mamba_layers, dec_v2.mamba_layers, strict=True):
            assert np.array_equal(orig.conv_state, got.conv_state)
            assert _cosine_similarity(orig.ssm_state, got.ssm_state) > 0.9999

    # Cascade 3 Mamba-2 v2 SSM compression (~3.76x SSM alone, ~3.42x whole page)
    ssm_el = 64 * 64 * 128  # 524,288 elems/layer
    ssm_v1 = HybridRecurrentQuant.FP32.encoded_byte_len(ssm_el)
    ssm_v2 = HybridRecurrentQuant.INT8_G32.encoded_byte_len(ssm_el)
    assert abs((ssm_v1 / ssm_v2) - (128.0 / 34.0)) < 1e-6


def test_hybrid_recurrent_subnormal_clamp_and_partial_tail():
    # Partial tail (37 elements)
    vals = np.array(
        [((i - 18.0) * 0.137 + (2.5 if i % 5 == 0 else -0.4)) for i in range(37)],
        dtype=np.float32,
    )
    for quant in (HybridRecurrentQuant.INT8_G32, HybridRecurrentQuant.BF16):
        raw = encode_recurrent_state(vals, quant)
        assert len(raw) == quant.encoded_byte_len(37)
        if quant is HybridRecurrentQuant.INT8_G32:
            dec = decode_hybrid_int8_g32(raw, 37)
        else:
            u16 = np.frombuffer(raw, dtype="<u2")
            dec = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        assert _cosine_similarity(vals, dec) > 0.9999

    # Subnormal clamp: values around 1e-6 clamp to 0x0001 (2^-24), never wiped to 0!
    small = np.array(
        [1.0e-6 if i % 2 == 0 else -7.5e-7 for i in range(32)], dtype=np.float32
    )
    raw_small = encode_recurrent_state(small, HybridRecurrentQuant.INT8_G32)
    assert struct.unpack_from("<H", raw_small, 0)[0] == 0x0001
    dec_small = decode_hybrid_int8_g32(raw_small, 32)
    assert np.all(dec_small != 0.0)
    assert np.max(np.abs(dec_small - small) / np.abs(small)) < 0.05

    # Sub-ULP decayed values (< 2^-25) canonicalize cleanly to zero block
    tiny = np.full(32, 1.0e-12, dtype=np.float32)
    raw_tiny = encode_recurrent_state(tiny, HybridRecurrentQuant.INT8_G32)
    assert all(b == 0 for b in raw_tiny)
    assert np.all(decode_hybrid_int8_g32(raw_tiny, 32) == 0.0)


# ---------------------------------------------------------------------------
# 4. RoPE position rebasing parity
# ---------------------------------------------------------------------------


def test_rope_gemma4_proportional_and_neox_norm_parity():
    head_dim = BOLT_GLOBAL_HEAD_DIM  # 512
    rope_dim = BOLT_GLOBAL_ROPE_DIM  # 128
    half = head_dim // 2  # 256
    pairs = rope_dim // 2  # 64
    delta = 137

    rng = np.random.default_rng(11)
    keys = rng.normal(0.0, 1.0, size=(4, 2, head_dim)).astype(np.float32)

    rebased = rebase_rope_keys_f32(
        keys,
        delta_pos=delta,
        rope_dim=rope_dim,
        rope_base=BOLT_GLOBAL_ROPE_BASE,
        rope_style="gemma4_proportional",
    )
    # Unrotated slices [64..256) and [320..512) are BIT-EXACTLY preserved
    assert np.array_equal(
        rebased[..., pairs:half].view(np.uint32),
        keys[..., pairs:half].view(np.uint32),
    )
    assert np.array_equal(
        rebased[..., half + pairs :].view(np.uint32),
        keys[..., half + pairs :].view(np.uint32),
    )
    # Equivalence with NEOX + Gemma4 freq_factors=[1.0]*64 + [1e30]*192
    factors = [1.0] * pairs + [1e30] * (half - pairs)
    rebased_neox = rebase_rope_keys_f32(
        keys,
        delta_pos=delta,
        rope_dim=head_dim,
        rope_base=BOLT_GLOBAL_ROPE_BASE,
        rope_style="neox",
        freq_factors=factors,
    )
    assert np.array_equal(rebased.view(np.uint32), rebased_neox.view(np.uint32))

    # Roundtrip +delta / -delta recovers original within 1e-5
    back = rebase_rope_keys_f32(
        rebased,
        delta_pos=-delta,
        rope_dim=rope_dim,
        rope_base=BOLT_GLOBAL_ROPE_BASE,
        rope_style="gemma4_proportional",
    )
    assert np.max(np.abs(back - keys)) < 1e-5

    # Norm style and NoPE pass-through
    k_small = keys[..., :128].copy()
    r_norm = rebase_rope_keys_f32(
        k_small,
        delta_pos=33,
        rope_dim=64,
        rope_base=500_000.0,
        rope_style="norm",
        freq_scale=0.5,
    )
    assert np.array_equal(
        r_norm[..., 64:].view(np.uint32), k_small[..., 64:].view(np.uint32)
    )
    r_norm_back = rebase_rope_keys_f32(
        r_norm,
        delta_pos=-33,
        rope_dim=64,
        rope_base=500_000.0,
        rope_style="norm",
        freq_scale=0.5,
    )
    assert np.max(np.abs(r_norm_back - k_small)) < 1e-5

    r_nope = rebase_rope_keys_f32(
        k_small, delta_pos=99, rope_dim=0, rope_base=10_000.0, rope_style="none"
    )
    assert np.array_equal(r_nope.view(np.uint32), k_small.view(np.uint32))

    # Fail closed on post-RoPE K-norm, YaRN ext_factor, unsupported style
    with pytest.raises(MongrelKVCodecError):
        rebase_rope_keys_f32(
            k_small,
            delta_pos=1,
            rope_dim=64,
            rope_base=10_000.0,
            has_k_norm_after_rope=True,
        )
    with pytest.raises(MongrelKVCodecError):
        rebase_rope_keys_f32(
            k_small, delta_pos=1, rope_dim=64, rope_base=10_000.0, ext_factor=0.5
        )
    with pytest.raises(MongrelKVCodecError):
        rebase_rope_keys_f32(
            k_small, delta_pos=1, rope_dim=64, rope_base=10_000.0, rope_style="mrope"
        )


# ---------------------------------------------------------------------------
# 5. Sparse global-only MKKV v2 injection into real vLLM V1 KVCacheViews
#    (global layers populated bit-exact vs dequant ref, SWA strictly untouched)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_page_tokens", [16, 20])
def test_sparse_global_only_mkkv_v2_injection_and_scheduler_lifecycle(
    tmp_path: Path, n_page_tokens: int
):
    scope = "fa_5_11_17_23"
    layers_kv = _make_bolt_synthetic_kv(scope=scope, n_tokens=n_page_tokens, seed=19)
    layer_quants = {
        5: KvQuantKind.INT4_G32,
        11: KvQuantKind.INT4_G32,
        17: KvQuantKind.INT4_G32,
        23: KvQuantKind.INT8_G32,
    }
    blob = encode_mkkv_v2(
        scope=scope,
        n_tokens=n_page_tokens,
        layers_kv=layers_kv,
        layer_quants=layer_quants,
    )
    sys_sha = compute_sha256_hex(b"You are a precise assistant.")
    base_fp = compute_sha256_hex(b"bolt-e4b-vo-basis-v2")
    raw_bytes = b"synthetic evidence document text\n"
    manifest = _make_canonical_manifest(
        blob=blob,
        raw_bytes=raw_bytes,
        model_fingerprint="bolt-e4b-test",
        tokenizer_fingerprint="bolt-tok-v1",
        layer_set=[5, 11, 17, 23],
        shape=[4, n_page_tokens, 2],
        dtype="mixed_v2",
        quantization="mixed_v2",
        payload_reference="doc1.mkkv",
        system_prompt_sha256=sys_sha,
        base_fingerprint={
            "schema": "mindfall.base_vo_fingerprint.v2",
            "vo_basis_sha256": base_fp,
            "is_oscar_rv_folded": False,
        },
    )
    page_file = tmp_path / "doc1.mkkv"
    page_file.write_bytes(blob)
    (tmp_path / "doc1.raw").write_bytes(raw_bytes)
    (tmp_path / "doc1.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    extra_cfg = {
        "allowed_page_dirs": [str(tmp_path)],
        "expected_model_fingerprint": "bolt-e4b-test",
        "expected_tokenizer_fingerprint": "bolt-tok-v1",
        "expected_system_prompt_sha256": sys_sha,
        "expected_base_fingerprint": base_fp,
        "expected_is_oscar_rv_folded": False,
        "require_system_prompt_sha256": True,
        "require_base_fingerprint": True,
        "require_checksum": True,
        "strict_bolt_geometry": True,
    }
    vllm_config = _make_hybrid_vllm_config(
        kv_connector_extra_config=extra_cfg,
        block_size=16,
    )
    kv_cache_config, kv_caches = _make_bolt_hybrid_kv_cache_config(
        vllm_config, num_blocks=32, dtype=torch.bfloat16
    )

    # Sentinel-fill layers before injection. Note: in HMA, KV cache groups share
    # one physical backing buffer partitioned by block_id, so we take SWA
    # block-level snapshots AFTER scheduling allocates distinct physical block
    # IDs for Group 0 (global) vs Group 1 (SWA) and BEFORE start_load_kv().
    swa_layer_names = [
        f"model.layers.{lid}.self_attn.attn" for lid in (0, 1, 2, 3, 4, 6)
    ]
    global_layer_names = [
        f"model.layers.{lid}.self_attn.attn" for lid in (5, 11, 17, 23)
    ]
    for name in global_layer_names:
        kv_caches[name].fill_(-7.5)

    # Scheduler + Worker connectors (full vLLM V1 lifecycle)
    scheduler = _make_hybrid_scheduler(vllm_config, kv_cache_config)
    assert isinstance(scheduler.connector, MongrelKVConnector)

    worker_connector = MongrelKVConnector(
        vllm_config, KVConnectorRole.WORKER, kv_cache_config
    )
    worker_connector.register_kv_caches(kv_caches)

    # Prompt = page tokens + 4 continuation query tokens
    req = create_request(num_tokens=n_page_tokens + 4, max_tokens=2)
    req.kv_transfer_params = {
        "mongrel_kv_page": "doc1.mkkv",
        "tenant_id": "tenant_alpha",
        "system_prompt_sha256": sys_sha,
        "base_fingerprint": base_fp,
        "crc32": format_crc32_hex(compute_crc32(blob)),
    }

    scheduler.add_request(req)
    assert req.cache_salt is not None and req.cache_salt.startswith(
        MONGRELKV_SALT_PREFIX
    )
    # Global group (0) only — SWA group (1) excluded and compacted via
    # sparse_kv_group_skips so SWA never attends over unpopulated page slots!
    assert scheduler.connector.get_loaded_kv_cache_group_ids(req) == (0,)
    assert req.sparse_kv_group_skips == {1: n_page_tokens}

    sched_out = scheduler.schedule()
    assert sched_out.has_sync_kv_loads is True
    assert isinstance(sched_out.kv_connector_metadata, MongrelKVConnectorMetadata)
    assert len(sched_out.kv_connector_metadata.loads) == 1
    assert sched_out.num_scheduled_tokens[req.request_id] == 4
    assert sched_out.scheduled_new_reqs[0].sparse_kv_group_skips == {1: n_page_tokens}

    # SWA Group 1 allocated ONLY continuation blocks (cdiv(4, 32) == 1), NOT
    # blocks for [0, n_page_tokens)! Seed recycled previous-tenant sentinel +
    # NaN in the allocated SWA block to prove start_load_kv wipes it to zero
    # (preventing any cross-tenant leakage via straddling KV tiles).
    global_block_ids = sched_out.scheduled_new_reqs[0].block_ids[0]
    swa_block_ids = sched_out.scheduled_new_reqs[0].block_ids[1]
    assert len(swa_block_ids) == 1
    assert set(global_block_ids).isdisjoint(set(swa_block_ids))
    for name in swa_layer_names:
        for sb in swa_block_ids:
            kv_caches[name][sb].fill_(3.25)
            kv_caches[name][sb, 0, 0, 0] = float("nan")

    # Worker executes synchronous load before forward
    worker_connector.bind_connector_metadata(sched_out.kv_connector_metadata)
    worker_connector.start_load_kv(_make_dummy_forward_context())
    assert worker_connector._loaded_layers_this_step == set(global_layer_names)
    for name in global_layer_names:
        worker_connector.wait_for_layer_load(name)
    xfer_res = worker_connector.get_transfer_results(set())
    assert xfer_res.finished_sending == set()
    assert xfer_res.finished_recving == set()
    assert xfer_res.failed_sync_recving == set()
    assert worker_connector.get_finished(set()) == (None, None)
    assert worker_connector.get_block_ids_with_load_errors() == set()
    worker_connector.clear_connector_metadata()

    # Verify exact tensor equality on every global layer at injected slots
    parsed_ref = decode_mkkv(blob, strict_bolt_geometry=True)
    block_size = kv_cache_config.kv_cache_groups[0].block_size
    for layer in parsed_ref.layers:
        k_ref, v_ref = parsed_ref.dequantize_layer(layer)
        k_ref_bf16 = torch.from_numpy(k_ref).to(torch.bfloat16)
        v_ref_bf16 = torch.from_numpy(v_ref).to(torch.bfloat16)
        cache = kv_caches[f"model.layers.{layer.layer_id}.self_attn.attn"]
        for tok in range(n_page_tokens):
            blk = global_block_ids[tok // block_size]
            off = tok % block_size
            got_k = cache[blk, :, off, :BOLT_GLOBAL_HEAD_DIM]
            got_v = cache[blk, :, off, BOLT_GLOBAL_HEAD_DIM:]
            assert torch.equal(got_k, k_ref_bf16[tok]), (
                f"K mismatch L{layer.layer_id} t={tok}"
            )
            assert torch.equal(got_v, v_ref_bf16[tok]), (
                f"V mismatch L{layer.layer_id} t={tok}"
            )

        # Continuation suffix slots (not part of the page) stay untouched (-7.5)
        for tok in range(n_page_tokens, n_page_tokens + 4):
            blk = global_block_ids[tok // block_size]
            off = tok % block_size
            assert torch.all(cache[blk, :, off, :] == -7.5)

    # CRITICAL: Every allocated SWA block was sanitized to 0.0 (zero recycled
    # prior-tenant K/V or NaN survives, and no page KV was written to SWA).
    for name in swa_layer_names:
        assert torch.all(kv_caches[name][swa_block_ids] == 0.0), (
            f"SWA layer {name} retained stale/non-zero tenant data!"
        )

    # Finish request cleanly and verify scheduler has zero leaks
    runner_out = create_model_runner_output([req], use_eos=True)
    scheduler.update_from_output(sched_out, runner_out)
    scheduler.schedule()
    assert_scheduler_empty(scheduler)


def test_mkkv_pos_offset_rope_rebasing_and_multi_page_concat(tmp_path: Path):
    """Verify multi-page concatenation and RoPE position rebasing on K (V unchanged)."""
    scope = "fa_5_11_17_23"
    kv_a = _make_bolt_synthetic_kv(scope=scope, n_tokens=8, seed=1)
    kv_b = _make_bolt_synthetic_kv(scope=scope, n_tokens=8, seed=2)
    lqs = {
        5: KvQuantKind.INT4_G32,
        11: KvQuantKind.INT4_G32,
        17: KvQuantKind.INT4_G32,
        23: KvQuantKind.INT8_G32,
    }
    blob_a = encode_mkkv_v2(scope=scope, n_tokens=8, layers_kv=kv_a, layer_quants=lqs)
    blob_b = encode_mkkv_v2(scope=scope, n_tokens=8, layers_kv=kv_b, layer_quants=lqs)
    (tmp_path / "p_a.mkkv").write_bytes(blob_a)
    (tmp_path / "p_b.mkkv").write_bytes(blob_b)

    vllm_config = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    kv_cache_config, kv_caches = _make_bolt_hybrid_kv_cache_config(
        vllm_config, num_blocks=32, dtype=torch.float32
    )
    scheduler = _make_hybrid_scheduler(vllm_config, kv_cache_config)
    worker = MongrelKVConnector(vllm_config, KVConnectorRole.WORKER, kv_cache_config)
    worker.register_kv_caches(kv_caches)

    req = create_request(num_tokens=20, max_tokens=1)
    req.kv_transfer_params = {
        "mongrel_kv_pages": [
            {"path": "p_a.mkkv"},  # token_offset = 0 -> delta_pos = 0
            {"path": "p_b.mkkv"},  # token_offset = 8 -> delta_pos = +8
        ]
    }
    scheduler.add_request(req)
    sched_out = scheduler.schedule()
    assert sched_out.num_scheduled_tokens[req.request_id] == 4

    worker.bind_connector_metadata(sched_out.kv_connector_metadata)
    worker.start_load_kv(_make_dummy_forward_context())
    worker.clear_connector_metadata()

    block_id = sched_out.scheduled_new_reqs[0].block_ids[0][0]
    parsed_a = decode_mkkv(blob_a)
    parsed_b = decode_mkkv(blob_b)
    for la, lb in zip(parsed_a.layers, parsed_b.layers, strict=True):
        ka, va = parsed_a.dequantize_layer(la)
        kb, vb = parsed_b.dequantize_layer(lb)
        kb_rebased = rebase_rope_keys_f32(
            kb,
            delta_pos=8,
            rope_dim=BOLT_GLOBAL_ROPE_DIM,
            rope_base=BOLT_GLOBAL_ROPE_BASE,
            rope_style="gemma4_proportional",
        )
        cache = kv_caches[f"model.layers.{la.layer_id}.self_attn.attn"]
        # Page A at [0..8): exact unrotated
        assert torch.equal(
            cache[block_id, :, 0:8, :512].transpose(0, 1), torch.from_numpy(ka)
        )
        assert torch.equal(
            cache[block_id, :, 0:8, 512:].transpose(0, 1), torch.from_numpy(va)
        )
        # Page B at [8..16): K rotated by +8, V untouched!
        assert torch.equal(
            cache[block_id, :, 8:16, :512].transpose(0, 1), torch.from_numpy(kb_rebased)
        )
        assert torch.equal(
            cache[block_id, :, 8:16, 512:].transpose(0, 1), torch.from_numpy(vb)
        )

    # Multi-page requests mixing conflicting system_prompt_sha256 must fail closed.
    sys1 = compute_sha256_hex(b"sys1")
    sys2 = compute_sha256_hex(b"sys2")
    raw_a = b"raw-page-a"
    raw_b = b"raw-page-b"
    (tmp_path / "p_a.raw").write_bytes(raw_a)
    (tmp_path / "p_b.raw").write_bytes(raw_b)
    (tmp_path / "p_a.manifest.json").write_text(
        json.dumps(
            _make_canonical_manifest(
                blob=blob_a,
                raw_bytes=raw_a,
                shape=[4, 8, 2],
                payload_reference="p_a.mkkv",
                system_prompt_sha256=sys1,
            )
        ),
        encoding="utf-8",
    )
    (tmp_path / "p_b.manifest.json").write_text(
        json.dumps(
            _make_canonical_manifest(
                blob=blob_b,
                raw_bytes=raw_b,
                shape=[4, 8, 2],
                payload_reference="p_b.mkkv",
                system_prompt_sha256=sys2,
            )
        ),
        encoding="utf-8",
    )
    req_conflict = create_request(num_tokens=20, max_tokens=1)
    req_conflict.kv_transfer_params = {
        "mongrel_kv_pages": [
            {"path": "p_a.mkkv", "system_prompt_sha256": sys1},
            {"path": "p_b.mkkv", "system_prompt_sha256": sys2},
        ]
    }
    with pytest.raises(MongrelKVSecurityError, match="conflicting"):
        scheduler.add_request(req_conflict)


# ---------------------------------------------------------------------------
# 6. Hybrid recurrent-state injection: MHSP v2 (Qwen4) & CHSP v2 (Cascade 3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("conv_layout", ["SD", "DS"])
def test_mhsp_v2_hybrid_qsa_gdn_injection(tmp_path: Path, conv_layout: str):
    page = _make_qwen4_page(
        n_pos=16,
        kv_type=HybridKvType.Q8_0,
        head_dim=64,
        gdn_nv=4,
        gdn_dk=8,
        gdn_dv=16,
        has_mtp=0,
    )
    v2_bytes = page.encode(HybridRecurrentQuant.INT8_G32)
    (tmp_path / "qwen4.mhsp").write_bytes(v2_bytes)

    vllm_config = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "expected_model_fingerprint": _fp32_bytes(1).hex(),
            "expected_tokenizer_fingerprint": _fp32_bytes(2).hex(),
            "expected_adapter_fingerprint": _fp32_bytes(3).hex(),
            "expected_prefix_token_sha256": page.envelope.prefix_token_sha256.hex(),
        },
        block_size=16,
    )
    hdr = page.header
    conv_shape = (
        (hdr.gdn_dconv - 1, hdr.gdn_c)
        if conv_layout == "SD"
        else (hdr.gdn_c, hdr.gdn_dconv - 1)
    )
    # Both canonical Mindfall/TriPi MHSP and vLLM store GDN state as (nv, dv, dk).
    gdn_state_shape = (hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk)

    attn_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=hdr.n_kv_heads,
        head_size=hdr.head_dim,
        dtype=torch.float32,
    )
    gdn_spec = MambaSpec(
        block_size=16,
        shapes=(conv_shape, gdn_state_shape),
        dtypes=(torch.float32, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    max_page = max(attn_spec.page_size_bytes, gdn_spec.page_size_bytes)
    if attn_spec.page_size_bytes < max_page:
        attn_spec = replace(attn_spec, page_size_padded=max_page)
    if gdn_spec.page_size_bytes < max_page:
        gdn_spec = replace(gdn_spec, page_size_padded=max_page)

    groups = [
        make_kv_cache_group(
            ["model.layers.0.self_attn"], attn_spec, manager_cls=FullAttentionManager
        ),
        make_kv_cache_group(
            ["model.layers.1.linear_attn"],
            gdn_spec,
            manager_config=MambaManager.config(enable_prefix_caching=True),
        ),
    ]
    kv_cache_config, kv_caches = allocate_kv_caches(
        vllm_config, groups, num_blocks=32, device="cpu"
    )
    scheduler = _make_hybrid_scheduler(vllm_config, kv_cache_config)
    worker = MongrelKVConnector(vllm_config, KVConnectorRole.WORKER, kv_cache_config)
    worker.register_kv_caches(kv_caches)

    req = _create_request_with_tokens(
        page.tok_hist.tolist() + [20, 21, 22, 23], max_tokens=1
    )
    req.kv_transfer_params = {"mongrel_kv_page": "qwen4.mhsp"}
    scheduler.add_request(req)
    assert scheduler.connector.get_loaded_kv_cache_group_ids(req) == (0, 1)

    sched_out = scheduler.schedule()
    worker.bind_connector_metadata(sched_out.kv_connector_metadata)
    worker.start_load_kv(_make_dummy_forward_context())
    worker.clear_connector_metadata()

    dec_ref = decode_mhsp(v2_bytes)
    # Check QSA attention KV (Q8_0 dequantized)
    attn_blk = sched_out.scheduled_new_reqs[0].block_ids[0][0]
    k_ref = dequantize_hybrid_kv_to_f32(
        dec_ref.layers[0].k_bytes or b"",
        HybridKvType.Q8_0,
        16,
        hdr.n_kv_heads,
        hdr.head_dim,
    )
    v_ref = dequantize_hybrid_kv_to_f32(
        dec_ref.layers[0].v_bytes or b"",
        HybridKvType.Q8_0,
        16,
        hdr.n_kv_heads,
        hdr.head_dim,
    )
    attn_cache = kv_caches["model.layers.0.self_attn"]
    assert torch.equal(
        attn_cache[attn_blk, :, :, : hdr.head_dim].transpose(0, 1),
        torch.from_numpy(k_ref),
    )
    assert torch.equal(
        attn_cache[attn_blk, :, :, hdr.head_dim :].transpose(0, 1),
        torch.from_numpy(v_ref),
    )

    # Check GDN conv & FP32-restored recurrent state
    mamba_blk = sched_out.scheduled_new_reqs[0].block_ids[1][0]
    conv_view, ssm_view = gdn_spec.split_states(kv_caches["model.layers.1.linear_attn"])
    assert dec_ref.layers[1].gdn is not None
    exp_conv = dec_ref.layers[1].gdn.conv_state.reshape(hdr.gdn_dconv - 1, hdr.gdn_c)
    if conv_layout == "DS":
        exp_conv = exp_conv.T
    assert torch.equal(
        conv_view[mamba_blk], torch.from_numpy(np.ascontiguousarray(exp_conv))
    )
    exp_state = dec_ref.layers[1].gdn.state.reshape(hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk)
    assert torch.equal(
        ssm_view[mamba_blk], torch.from_numpy(np.ascontiguousarray(exp_state))
    )


def test_chsp_v2_hybrid_mamba2_attn_injection(tmp_path: Path):
    page = _make_cascade_page(
        n_pos=16, kv_type=HybridKvType.F16, head_dim=64, n_mamba=2, n_attn=1
    )
    v2_bytes = page.encode(HybridRecurrentQuant.INT8_G32)
    (tmp_path / "cascade.chsp").write_bytes(v2_bytes)

    vllm_config = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "expected_model_fingerprint": _fp32_bytes(11).hex(),
            "expected_tokenizer_fingerprint": _fp32_bytes(22).hex(),
        },
        block_size=16,
    )
    hdr = page.header
    mamba_spec = MambaSpec(
        block_size=16,
        shapes=(
            (hdr.ssm_conv_kernel - 1, hdr.conv_dim),
            (hdr.ssm_n_heads, hdr.ssm_head_dim, hdr.ssm_state_size),
        ),
        dtypes=(torch.float32, torch.float32),
        mamba_type=MambaAttentionBackendEnum.MAMBA2,
    )
    attn_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=hdr.n_kv_heads,
        head_size=hdr.head_dim,
        dtype=torch.float16,
    )
    max_page = max(attn_spec.page_size_bytes, mamba_spec.page_size_bytes)
    if attn_spec.page_size_bytes < max_page:
        attn_spec = replace(attn_spec, page_size_padded=max_page)
    if mamba_spec.page_size_bytes < max_page:
        mamba_spec = replace(mamba_spec, page_size_padded=max_page)

    groups = [
        make_kv_cache_group(
            ["model.layers.0.mixer", "model.layers.1.mixer"],
            mamba_spec,
            manager_config=MambaManager.config(enable_prefix_caching=True),
        ),
        make_kv_cache_group(
            ["model.layers.2.self_attn"], attn_spec, manager_cls=FullAttentionManager
        ),
    ]
    kv_cache_config, kv_caches = allocate_kv_caches(
        vllm_config, groups, num_blocks=32, device="cpu"
    )
    scheduler = _make_hybrid_scheduler(vllm_config, kv_cache_config)
    worker = MongrelKVConnector(vllm_config, KVConnectorRole.WORKER, kv_cache_config)
    worker.register_kv_caches(kv_caches)

    req = create_request(num_tokens=20, max_tokens=1)
    req.kv_transfer_params = {"mongrel_kv_page": "cascade.chsp"}
    scheduler.add_request(req)
    sched_out = scheduler.schedule()
    worker.bind_connector_metadata(sched_out.kv_connector_metadata)
    worker.start_load_kv(_make_dummy_forward_context())
    worker.clear_connector_metadata()

    dec_ref = decode_chsp(v2_bytes)
    mamba_blk = sched_out.scheduled_new_reqs[0].block_ids[0][0]
    for i, lname in enumerate(("model.layers.0.mixer", "model.layers.1.mixer")):
        conv_view, ssm_view = mamba_spec.split_states(kv_caches[lname])
        assert torch.equal(
            conv_view[mamba_blk],
            torch.from_numpy(
                dec_ref.mamba_layers[i].conv_state.reshape(
                    hdr.ssm_conv_kernel - 1, hdr.conv_dim
                )
            ),
        )
        assert torch.equal(
            ssm_view[mamba_blk],
            torch.from_numpy(
                dec_ref.mamba_layers[i].ssm_state.reshape(
                    hdr.ssm_n_heads, hdr.ssm_head_dim, hdr.ssm_state_size
                )
            ),
        )
    attn_blk = sched_out.scheduled_new_reqs[0].block_ids[1][0]
    k_ref = np.frombuffer(dec_ref.attn_layers[0].k_bytes, dtype="<f2").reshape(
        16, hdr.n_kv_heads, hdr.head_dim
    )
    v_ref = np.frombuffer(dec_ref.attn_layers[0].v_bytes, dtype="<f2").reshape(
        16, hdr.n_kv_heads, hdr.head_dim
    )
    attn_cache = kv_caches["model.layers.2.self_attn"]
    assert torch.equal(
        attn_cache[attn_blk, :, :, : hdr.head_dim].transpose(0, 1),
        torch.from_numpy(k_ref.copy()),
    )
    assert torch.equal(
        attn_cache[attn_blk, :, :, hdr.head_dim :].transpose(0, 1),
        torch.from_numpy(v_ref.copy()),
    )


# ---------------------------------------------------------------------------
# 7. Prefix cache isolation & zero-overhead-when-disabled
# ---------------------------------------------------------------------------


def test_prefix_cache_isolation_and_zero_overhead_for_standard_requests(tmp_path: Path):
    layers_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=16, seed=3)
    blob = encode_mkkv_v1(
        scope="fa_5_11_17_23", quant=KvQuantKind.BF16, n_tokens=16, layers_kv=layers_kv
    )
    (tmp_path / "iso.mkkv").write_bytes(blob)

    vllm_config = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    kv_cache_config, _ = _make_bolt_hybrid_kv_cache_config(vllm_config, num_blocks=32)
    scheduler = _make_hybrid_scheduler(vllm_config, kv_cache_config)

    # Identical prompt tokens across 4 requests:
    # 1) standard text request (no mongrel_kv)
    # 2) standard request trying to spoof mongrelkv: cache_salt
    # 3) tenant_a MongrelKV request
    # 4) tenant_b MongrelKV request
    r_std = create_request(num_tokens=20, common_prefix_len=20)
    r_spoof = create_request(num_tokens=20, common_prefix_len=20)
    r_spoof.cache_salt = MONGRELKV_SALT_PREFIX + "fake"
    r_ten_a = create_request(num_tokens=20, common_prefix_len=20)
    r_ten_a.kv_transfer_params = {
        "mongrel_kv_page": "iso.mkkv",
        "tenant_id": "tenant_a",
    }
    r_ten_b = create_request(num_tokens=20, common_prefix_len=20)
    r_ten_b.kv_transfer_params = {
        "mongrel_kv_page": "iso.mkkv",
        "tenant_id": "tenant_b",
    }

    for r in (r_std, r_spoof, r_ten_a, r_ten_b):
        scheduler.add_request(r)

    assert r_spoof.cache_salt.startswith(STANDARD_SALT_ESCAPE_PREFIX)
    assert r_ten_a.cache_salt != r_ten_b.cache_salt
    assert r_ten_a.block_hashes[0] != r_std.block_hashes[0]
    assert r_ten_a.block_hashes[0] != r_spoof.block_hashes[0]
    assert r_ten_a.block_hashes[0] != r_ten_b.block_hashes[0]

    # Standard request bypasses connector completely (0 matched external tokens)
    assert scheduler.connector.get_num_new_matched_tokens(r_std, 0) == (0, False)


# ---------------------------------------------------------------------------
# 8. Fail-closed negative & security tests
# ---------------------------------------------------------------------------


def test_fail_closed_mkkv_corruption_truncation_bad_magic_and_nan():
    layers_kv = _make_bolt_synthetic_kv(scope="donor_23_only", n_tokens=2, seed=5)
    good = encode_mkkv_v2(
        scope="donor_23_only",
        n_tokens=2,
        layers_kv=layers_kv,
        layer_quants={23: KvQuantKind.BF16},
    )

    # Corrupt CRC32
    crc = compute_crc32(good)
    verify_crc32(good, crc)
    flipped = bytearray(good)
    flipped[-1] ^= 0x01
    with pytest.raises(MongrelKVSecurityError, match="CRC32"):
        verify_crc32(bytes(flipped), crc)
    with pytest.raises(MongrelKVSecurityError):
        verify_crc32(good, "not-hex!!")

    # Truncated header, descriptor, payload, trailing byte
    for cut in (0, 3, 19, MONGREL_KV_HEADER_BYTES + 10, len(good) - 1):
        with pytest.raises(MongrelKVCodecError):
            decode_mkkv(good[:cut])
    with pytest.raises(MongrelKVCodecError, match="trailing"):
        decode_mkkv(good + b"\x00")

    # Wrong magic/version/flags/scope, v2 quant_id != 0xFF, v2 layer_quant == 0
    for mut_pos, val in [
        (0, ord("X")),
        (4, 3),
        (6, 99),
        (7, 0x01),
        (8, 32),
        (18, 1),
        (MONGREL_KV_HEADER_BYTES + 4, 0),  # v2 layer_quant_id=0 fails closed
        (MONGREL_KV_HEADER_BYTES + 6, 1),  # v2 reserved0 != 0
    ]:
        bad = bytearray(good)
        bad[mut_pos] = val
        with pytest.raises(MongrelKVCodecError):
            decode_mkkv(bytes(bad))

    # NaN in BF16 payload (0x7FC0)
    bad_nan = bytearray(good)
    off = MONGREL_KV_HEADER_BYTES + MONGREL_KV_V2_DESC_BYTES
    bad_nan[off] = 0xC0
    bad_nan[off + 1] = 0x7F
    with pytest.raises(MongrelKVCodecError, match="non-finite BF16"):
        decode_mkkv(bytes(bad_nan))

    # +Inf in FP16 scale (0x7C00) for INT4_G32
    good_q4 = encode_mkkv_v2(
        scope="donor_23_only",
        n_tokens=2,
        layers_kv=layers_kv,
        layer_quants={23: KvQuantKind.INT4_G32},
    )
    bad_scale = bytearray(good_q4)
    bad_scale[-2] = 0x00
    bad_scale[-1] = 0x7C
    with pytest.raises(MongrelKVCodecError, match="non-finite FP16 scale"):
        decode_mkkv(bytes(bad_scale))

    # BF16 encode overflow (FLT_MAX -> Inf)
    ovf = np.zeros((1, 2, 512), dtype=np.float32)
    ovf[0, 0, 0] = np.finfo(np.float32).max
    with pytest.raises(MongrelKVCodecError, match="overflow"):
        encode_mkkv_v1(
            scope="donor_23_only",
            quant=KvQuantKind.BF16,
            n_tokens=1,
            layers_kv={23: (ovf, ovf)},
        )


def test_fail_closed_hybrid_adversarial_and_decompression_bombs():
    # Adversarial Int8Group32 bytes matching hybrid_state_page.rs tests
    for bad in (
        bytes([0x00, 0x80, 0x00, 0x00]),  # -0.0 scale
        bytes([0x01, 0x80, 0x01, 0x00]),  # negative subnormal scale
        bytes([0x00, 0x7C, 0x01, 0x00]),  # +Inf scale
        bytes([0x00, 0x7E, 0x01, 0x00]),  # NaN scale
        bytes([0x00, 0x00, 0x01, 0x00]),  # zero scale + non-zero q
        bytes([0x00, 0x3C, 0x80, 0x00]),  # non-canonical q == -128
    ):
        with pytest.raises(MongrelKVCodecError):
            decode_hybrid_int8_g32(bad, 2)

    # CHSP rejects kv_type 2 (F32), last_hidden_valid=0, n_pos > tmax, bad magic
    with pytest.raises(MongrelKVCodecError, match="F32"):
        HybridKvType.from_u8(CHSP_KV_TYPE_F32_REJECTED, family="CHSP")

    cp = _make_cascade_page(n_pos=4)
    c_bytes = cp.encode(HybridRecurrentQuant.INT8_G32)
    with pytest.raises(MongrelKVCodecError):
        decode_mhsp(c_bytes)
    bad_think = bytearray(c_bytes)
    struct.pack_into("<H", bad_think, 6, HYBRID_FLAG_RECURRENT_QUANT_INT8_G32 | 0x0001)
    with pytest.raises(MongrelKVCodecError, match="enable_thinking"):
        decode_chsp(bytes(bad_think))

    # Crafted huge n_layers in MHSP fails before allocating
    mp = _make_qwen4_page(n_pos=4)
    m_bytes = bytearray(mp.encode(HybridRecurrentQuant.FP32))
    struct.pack_into("<I", m_bytes, HYBRID_ENVELOPE_BYTES + 4, 0xFFFFFFFF)
    with pytest.raises(MongrelKVCodecError, match=r"exceeds limit|rows"):
        decode_mhsp(bytes(m_bytes))

    # Corrupt negative scale inside MHSP v2 GDN state
    m_v2 = bytearray(mp.encode(HybridRecurrentQuant.INT8_G32))
    env = HybridEnvelope.decode(bytes(m_v2))
    rows_b = len(mp.layers) * MHSP_LAYER_ROW_BYTES
    kv_b = 2 * 2 * mp.header.kv_tensor_bytes(4)
    idx_b = (
        mp.header.indexer_ring_elements() + mp.layers[0].row.n_pool * mp.header.idx_hd
    ) * 4
    conv_b = mp.header.gdn_conv_elements() * 4
    state_off = env.header_bytes + rows_b + kv_b + idx_b + conv_b
    struct.pack_into("<H", m_v2, state_off, 0x8001)
    with pytest.raises(MongrelKVCodecError, match="negative FP16 scale"):
        decode_mhsp(bytes(m_v2))


def test_fail_closed_security_policy_fingerprints_and_hmac():
    layers_kv = _make_bolt_synthetic_kv(scope="donor_23_only", n_tokens=2, seed=7)
    blob = encode_mkkv_v1(
        scope="donor_23_only",
        quant=KvQuantKind.INT8_G32,
        n_tokens=2,
        layers_kv=layers_kv,
    )
    page = decode_mkkv(blob)
    sys_a = compute_sha256_hex(b"sys A")
    sys_b = compute_sha256_hex(b"sys B")
    bfp_a = compute_sha256_hex(b"basis A")
    bfp_b = compute_sha256_hex(b"basis B")
    hmac_key = b"super-secret-hmac-key"
    raw_bytes = b"security policy raw bytes"

    manifest = _make_canonical_manifest(
        blob=blob,
        raw_bytes=raw_bytes,
        model_fingerprint="model-1",
        tokenizer_fingerprint="tok-1",
        layer_set=[23],
        shape=[1, 2, 2],
        dtype="int8",
        quantization="int8_g32",
        payload_reference="donor23.mkkv",
        system_prompt_sha256=sys_a,
        base_fingerprint={"vo_basis_sha256": bfp_a, "is_oscar_rv_folded": False},
        hmac_key=hmac_key,
    )

    good_policy = PageSecurityPolicy(
        expected_model_fingerprint="model-1",
        expected_tokenizer_fingerprint="tok-1",
        expected_system_prompt_sha256=sys_a,
        expected_base_fingerprint=bfp_a,
        expected_is_oscar_rv_folded=False,
        manifest_hmac_key=hmac_key,
        require_system_prompt_sha256=True,
        require_base_fingerprint=True,
        require_checksum=True,
    )
    verify_page_security(
        blob, page, good_policy, manifest=manifest, raw_sidecar_bytes=raw_bytes
    )

    # system_prompt_sha256 mismatch
    with pytest.raises(MongrelKVSecurityError, match="system_prompt_sha256"):
        verify_page_security(
            blob,
            page,
            replace(good_policy, expected_system_prompt_sha256=sys_b),
            manifest=manifest,
            raw_sidecar_bytes=raw_bytes,
        )

    # base_fingerprint mismatch & OSCAR fold mismatch
    with pytest.raises(MongrelKVSecurityError, match="base_fingerprint"):
        verify_page_security(
            blob,
            page,
            replace(good_policy, expected_base_fingerprint=bfp_b),
            manifest=manifest,
            raw_sidecar_bytes=raw_bytes,
        )
    with pytest.raises(MongrelKVSecurityError, match="OSCAR"):
        verify_page_security(
            blob,
            page,
            replace(good_policy, expected_is_oscar_rv_folded=True),
            manifest=manifest,
            raw_sidecar_bytes=raw_bytes,
        )

    # Missing required checksum
    manifest_empty_chk = dict(manifest)
    manifest_empty_chk.pop("manifest_hmac_hex", None)
    manifest_empty_chk["checksum"] = ""
    with pytest.raises(MongrelKVSecurityError, match="checksum"):
        verify_page_security(
            blob,
            page,
            PageSecurityPolicy(require_checksum=True),
            manifest=manifest_empty_chk,
            raw_sidecar_bytes=raw_bytes,
        )

    # Tampered manifest breaks HMAC
    tampered = dict(manifest)
    tampered["model_fingerprint"] = "model-evil"
    with pytest.raises(MongrelKVSecurityError, match="HMAC"):
        verify_page_security(
            blob, page, good_policy, manifest=tampered, raw_sidecar_bytes=raw_bytes
        )

    # Omitting manifest must NEVER bypass HMAC, model_fingerprint, or OSCAR fold checks
    with pytest.raises(MongrelKVSecurityError, match="Manifest required"):
        verify_page_security(
            blob,
            page,
            PageSecurityPolicy(manifest_hmac_key=hmac_key),
            manifest=None,
        )
    with pytest.raises(MongrelKVSecurityError, match="model_fingerprint"):
        verify_page_security(
            blob,
            page,
            PageSecurityPolicy(expected_model_fingerprint="model-1"),
            manifest=None,
        )
    manifest_no_oscar = _make_canonical_manifest(
        blob=blob,
        raw_bytes=raw_bytes,
        layer_set=[23],
        shape=[1, 2, 2],
        dtype="int8",
        quantization="int8_g32",
        base_fingerprint={"vo_basis_sha256": bfp_a},
    )
    with pytest.raises(MongrelKVSecurityError, match="is_oscar_rv_folded"):
        verify_page_security(
            blob,
            page,
            PageSecurityPolicy(expected_is_oscar_rv_folded=False),
            manifest=manifest_no_oscar,
            raw_sidecar_bytes=raw_bytes,
        )


def test_fail_closed_path_traversal_symlink_escape_and_out_of_range_layer(
    tmp_path: Path,
):
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    secret = outside / "secret.mkkv"
    secret.write_bytes(b"MKKV")
    escape_link = allowed / "escape.mkkv"
    os.symlink(secret, escape_link)

    # Empty allowlist always rejects
    with pytest.raises(MongrelKVSecurityError, match="disabled"):
        resolve_confined_page_path(str(secret), [])
    # Parent traversal rejected
    with pytest.raises(MongrelKVSecurityError, match="traversal"):
        resolve_confined_page_path("../outside/secret.mkkv", [allowed])
    # Symlink escaping allowlist rejected (both symlink check and confinement)
    with pytest.raises(MongrelKVSecurityError, match=r"symlink|outside allowed"):
        resolve_confined_page_path("escape.mkkv", [allowed])
    # NUL byte rejected
    with pytest.raises(MongrelKVSecurityError, match=r"NUL|Invalid MongrelKV path"):
        resolve_confined_page_path("ok.mkkv\x00.txt", [allowed])

    # Out-of-range layer index fails closed during connector validation
    layers_kv = _make_bolt_synthetic_kv(scope="donor_23_only", n_tokens=4, seed=2)
    blob = encode_mkkv_v1(
        scope="donor_23_only", quant=KvQuantKind.BF16, n_tokens=4, layers_kv=layers_kv
    )
    (allowed / "l23.mkkv").write_bytes(blob)

    # Model only has layer 0 (layer 23 is out of range!)
    vllm_config = create_vllm_config(
        kv_connector="MongrelKVConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={"allowed_page_dirs": [str(allowed)]},
        block_size=16,
    )
    small_cfg, _ = allocate_kv_caches(
        vllm_config,
        [
            make_kv_cache_group(
                ["model.layers.0.self_attn.attn"],
                AttentionSpec(
                    block_size=16, num_kv_heads=2, head_size=512, dtype=torch.bfloat16
                ),
            )
        ],
        num_blocks=16,
        device="cpu",
    )
    sched = create_scheduler(vllm_config, num_blocks=16, kv_cache_config=small_cfg)
    req = create_request(num_tokens=16, max_tokens=1)
    req.kv_transfer_params = {"mongrel_kv_page": "l23.mkkv"}
    with pytest.raises(MongrelKVCodecError, match="out of range"):
        sched.add_request(req)

    # Inline base64 disabled by default (fail closed)
    req_inline = create_request(num_tokens=16, max_tokens=1)
    req_inline.kv_transfer_params = {
        "mongrel_kv_b64": base64.b64encode(blob).decode("ascii")
    }
    with pytest.raises(MongrelKVSecurityError, match="disabled"):
        sched.add_request(req_inline)


def test_worker_toctou_tamper_fails_closed_atomically_with_scheduler(tmp_path: Path):
    """Mutating a page file on disk between scheduler admission and worker load
    must fail closed via failed_sync_recving without corrupting KV caches."""
    layers_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=16, seed=8)
    blob = encode_mkkv_v1(
        scope="fa_5_11_17_23", quant=KvQuantKind.BF16, n_tokens=16, layers_kv=layers_kv
    )
    page_path = tmp_path / "toctou.mkkv"
    page_path.write_bytes(blob)

    vllm_config = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        kv_load_failure_policy="fail",
        block_size=16,
    )
    kv_cache_config, kv_caches = _make_bolt_hybrid_kv_cache_config(
        vllm_config, num_blocks=32, dtype=torch.bfloat16
    )
    snapshots = {k: v.clone() for k, v in kv_caches.items()}

    scheduler = _make_hybrid_scheduler(vllm_config, kv_cache_config)
    worker = MongrelKVConnector(vllm_config, KVConnectorRole.WORKER, kv_cache_config)
    worker.register_kv_caches(kv_caches)

    req = create_request(num_tokens=20, max_tokens=1)
    req.kv_transfer_params = {"mongrel_kv_page": "toctou.mkkv"}
    scheduler.add_request(req)
    sched_out = scheduler.schedule()

    # Tamper with one byte on disk AFTER scheduler verified it!
    tampered = bytearray(blob)
    tampered[-1] ^= 0xFF
    page_path.write_bytes(bytes(tampered))

    worker.bind_connector_metadata(sched_out.kv_connector_metadata)
    worker.start_load_kv(_make_dummy_forward_context())
    xfer_res = worker.get_transfer_results(set())
    worker.clear_connector_metadata()

    assert req.request_id in xfer_res.failed_sync_recving
    assert worker.get_block_ids_with_load_errors() == set()
    # Atomic guarantee: zero bytes mutated in any KV cache layer!
    for name, snap in snapshots.items():
        assert torch.equal(kv_caches[name], snap)

    # Scheduler fails request cleanly under kv_load_failure_policy="fail"
    runner_out = create_model_runner_output([req], use_eos=True)
    runner_out.kv_connector_output = KVConnectorOutput(
        failed_sync_recving=xfer_res.failed_sync_recving
    )
    scheduler.update_from_output(sched_out, runner_out)
    assert req.status == RequestStatus.FINISHED_ERROR
    assert req.get_finished_reason() == FinishReason.ERROR
    scheduler.schedule()
    assert_scheduler_empty(scheduler)


def test_tenant_isolated_in_memory_page_store():
    kv_a = _make_bolt_synthetic_kv(scope="donor_23_only", n_tokens=2, seed=10)
    kv_b = _make_bolt_synthetic_kv(scope="donor_23_only", n_tokens=2, seed=20)
    blob_a = encode_mkkv_v1(
        scope="donor_23_only", quant=KvQuantKind.BF16, n_tokens=2, layers_kv=kv_a
    )
    blob_b = encode_mkkv_v1(
        scope="donor_23_only", quant=KvQuantKind.BF16, n_tokens=2, layers_kv=kv_b
    )

    store = MongrelKVPageStore(max_bytes=len(blob_a) * 2, max_entries=4)
    stored = store.put("tenant_a", blob_a, handle="page_1")
    assert stored.handle == "page_1"
    assert store.entry_count == 1
    # Idempotent re-put succeeds without doubling accounting
    assert store.put("tenant_a", blob_a, handle="page_1").sha256 == stored.sha256
    assert store.total_bytes == len(blob_a)
    # Conflict on same handle with different blob
    with pytest.raises(MongrelKVSecurityError, match="different SHA-256"):
        store.put("tenant_a", blob_b, handle="page_1")
    # Cross-tenant isolation
    assert store.get("tenant_b", "page_1") is None
    assert store.erase("tenant_b", "page_1") is False
    # Capacity limit
    store.put("tenant_b", blob_b, handle="page_1")
    with pytest.raises(MongrelKVError, match="capacity"):
        store.put("tenant_a", blob_a, handle="page_2")
    # Unsafe handle/tenant rejected
    with pytest.raises(MongrelKVSecurityError):
        store.put("tenant_a", blob_a, handle="../evil")
    assert store.erase("tenant_a", "page_1") is True
    assert store.entry_count == 1


# ---------------------------------------------------------------------------
# 9. Cross-language Mindfall Rust golden SHA-256 parity vectors
# ---------------------------------------------------------------------------


def test_mindfall_rust_golden_sha256_vectors():
    """Verify byte-exact wire encoding and bit-exact FP32 dequantization / RoPE
    rebasing against canonical digests computed by Mindfall's Rust codecs
    (`memory_page.rs`, `qwen4_state_page.rs`, `cascade_state_page.rs`, and
    `kv_economics::PartialRopeDeltaTable`) on exact IEEE-754 dyadic inputs."""

    def sha(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    # 1) MKKV v1 (BF16, INT8_G32, INT4_G32), MKKV v2 (l23q8_restq4), and RoPE
    n_tokens, n_kv_heads, head_dim = 4, 2, 512
    n_el = n_tokens * n_kv_heads * head_dim
    lids = (5, 11, 17, 23)
    layers_kv: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for li, lid in enumerate(lids):
        idx = np.arange(n_el, dtype=np.int64)
        k = (
            ((idx * 131 + li * 37 + 17) % 1024 - 512).astype(np.float32)
            / np.float32(256.0)
        ).reshape(n_tokens, n_kv_heads, head_dim)
        v = (
            ((idx * 197 + li * 53 + 29) % 1024 - 512).astype(np.float32)
            / np.float32(256.0)
        ).reshape(n_tokens, n_kv_heads, head_dim)
        layers_kv[lid] = (k, v)

    rope_k = rebase_rope_keys_f32(
        layers_kv[5][0],
        delta_pos=137,
        rope_dim=128,
        rope_base=1_000_000.0,
        rope_style="gemma4_proportional",
    )
    assert sha(rope_k.astype("<f4").tobytes()) == (
        "38ef5ed455675fa3ef5d46c818b4a1e40e0d6eccf0a44f20fffc4c7d0e47591c"
    )

    mkkv_v1_bf16 = encode_mkkv_v1(
        scope="fa_5_11_17_23",
        quant=KvQuantKind.BF16,
        n_tokens=n_tokens,
        layers_kv=layers_kv,
    )
    mkkv_v1_int8 = encode_mkkv_v1(
        scope="fa_5_11_17_23",
        quant=KvQuantKind.INT8_G32,
        n_tokens=n_tokens,
        layers_kv=layers_kv,
    )
    mkkv_v1_int4 = encode_mkkv_v1(
        scope="fa_5_11_17_23",
        quant=KvQuantKind.INT4_G32,
        n_tokens=n_tokens,
        layers_kv=layers_kv,
    )
    mkkv_v2 = encode_mkkv_v2(
        scope="fa_5_11_17_23",
        n_tokens=n_tokens,
        layers_kv=layers_kv,
        layer_quants={
            5: KvQuantKind.INT4_G32,
            11: KvQuantKind.INT4_G32,
            17: KvQuantKind.INT4_G32,
            23: KvQuantKind.INT8_G32,
        },
    )
    assert sha(mkkv_v1_bf16) == (
        "32796b644bae15f0807b95d183d69587618a0589ab645e83552d4d20af1fc516"
    )
    assert sha(mkkv_v1_int8) == (
        "046721e167199fbbce9396d608aeaed64646ff62fe7b58fb81acdb1ca6b7b78a"
    )
    assert sha(mkkv_v1_int4) == (
        "8045b3803717ed710e030e5ce4345e106808d0b93ab2adc645bc53fea42a69eb"
    )
    assert sha(mkkv_v2) == (
        "d9a2654ff06a00ed7c6ef6f38aa0c5a347cd7ead108702545ddbd8c665737f80"
    )
    p2 = decode_mkkv(mkkv_v2)
    k5_dec, _ = p2.dequantize_layer(p2.layers[0])
    k23_dec, _ = p2.dequantize_layer(p2.layers[3])
    assert sha(k5_dec.astype("<f4").tobytes()) == (
        "f0151dcb8edc38671b3d80b6c3dd4045a8a6ac3daf79b5d192c6c31eb0334823"
    )
    assert sha(k23_dec.astype("<f4").tobytes()) == (
        "dbb88d85581a51b9d1490b3c2e3cb1cf08e8769bedffd399a5b853d9dfd095a2"
    )

    # 2) Qwen4 MHSP v1 / v2 (Int8Group32 + BF16, incl. subnormal & zero blocks)
    n_pos = 8
    qh = Qwen4Header(
        hidden=8,
        n_layers=2,
        n_qsa=1,
        n_gdn=1,
        n_kv_heads=2,
        head_dim=64,
        idx_hd=2,
        idx_kpool=2,
        ple_index=0,
        hc=2,
        gdn_nk=2,
        gdn_nv=4,
        gdn_dk=8,
        gdn_dv=32,
        gdn_dconv=3,
        ple_conv_k=2,
        ple_ngram=2,
        vocab=100,
        kv_type=HybridKvType.F16,
        has_mtp=1,
        enable_thinking=0,
        reserved=0,
    )
    kv_b = qh.kv_tensor_bytes(n_pos)
    state_el = qh.gdn_state_elements()
    st = np.empty(state_el, dtype=np.float32)
    for i in range(state_el):
        if i < 32:
            st[i] = np.float32(1.0e-6) if i % 2 == 0 else np.float32(-7.5e-7)
        elif i < 64:
            st[i] = np.float32(1.0e-12)
        else:
            st[i] = np.float32(((i * 73 + 11) % 1024) - 512) / np.float32(256.0)
    tok_hist = np.arange(n_pos, dtype=np.int32)
    qp = Qwen4StatePage(
        envelope=HybridEnvelope(
            magic=MHSP_MAGIC,
            version=1,
            flags=0,
            header_bytes=HYBRID_ENVELOPE_BYTES,
            payload_bytes=0,
            n_pos=n_pos,
            tmax=128,
            model_fingerprint=bytes([1]) * 32,
            tokenizer_fingerprint=bytes([2]) * 32,
            adapter_fingerprint=bytes([3]) * 32,
            prefix_token_sha256=_tok_hist_sha256(tok_hist),
        ),
        header=qh,
        layers=(
            Qwen4LayerState(
                row=Qwen4LayerRow(
                    0,
                    MHSP_LAYER_TYPE_QSA,
                    MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                    2,
                    4,
                    0,
                ),
                k_bytes=b"\x00\x3c" * (kv_b // 2),
                v_bytes=b"\x00\x38" * (kv_b // 2),
                indexer=Qwen4IndexerState(
                    ring=np.arange(qh.indexer_ring_elements(), dtype=np.float32)
                    * np.float32(0.01),
                    pooled_keys=np.arange(4 * qh.idx_hd, dtype=np.float32)
                    * np.float32(-0.05),
                ),
            ),
            Qwen4LayerState(
                row=Qwen4LayerRow(
                    1,
                    MHSP_LAYER_TYPE_GDN,
                    MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                    1,
                    n_pos,
                    0,
                ),
                gdn=Qwen4GdnState(
                    conv_state=np.arange(qh.gdn_conv_elements(), dtype=np.float32)
                    * np.float32(0.05),
                    state=st,
                ),
            ),
            Qwen4LayerState(
                row=Qwen4LayerRow(
                    2, MHSP_LAYER_TYPE_MTP, MHSP_PRESENCE_KV, 1, n_pos, 0
                ),
                k_bytes=b"\x00\x3c" * (kv_b // 2),
                v_bytes=b"\x00\x38" * (kv_b // 2),
            ),
        ),
        ple_conv=np.full(qh.ple_conv_elements(), 0.125, dtype=np.float32),
        tok_hist=tok_hist,
        last_h_nextn=np.full(qh.nextn_elements(), 2.0, dtype=np.float32),
    )
    q_v1 = qp.encode(HybridRecurrentQuant.FP32)
    q_v2_i8 = qp.encode(HybridRecurrentQuant.INT8_G32)
    q_v2_bf16 = qp.encode(HybridRecurrentQuant.BF16)
    assert decode_mhsp(q_v1).encode(HybridRecurrentQuant.FP32) == q_v1
    q_dec = decode_mhsp(q_v2_i8)
    assert q_dec.layers[1].gdn is not None and q_dec.layers[1].gdn.state is not None
    # Exact subnormal-clamped Int8Group32 dequantized GDN state matches Rust digest
    assert sha(q_dec.layers[1].gdn.state.astype("<f4").tobytes()) == (
        "fa190f6f0efcb8bcf6f2befdcc3688475720a7f68ed299c5f04ca74442fe1d82"
    )
    assert decode_mhsp(q_v2_bf16).recurrent_quant is HybridRecurrentQuant.BF16

    # 3) Cascade 3 CHSP v1 / v2 (Int8Group32 + BF16) with canonical ssm_inner_size
    ch = CascadeHeader(
        hidden=8,
        n_mamba=2,
        n_attn=1,
        n_heads=4,
        n_kv_heads=2,
        head_dim=64,
        rope_dim=32,
        ssm_conv_kernel=3,
        ssm_inner_size=32,
        ssm_n_groups=1,
        ssm_state_size=8,
        ssm_n_heads=4,
        ssm_head_dim=8,
        kv_type=HybridKvType.F16,
        last_hidden_valid=1,
        position_contract=b"engine_post_rope",
        layer_pattern=b"MMA",
    )
    tb = ch.attn_tensor_bytes(n_pos)
    cp = CascadeStatePage(
        envelope=HybridEnvelope(
            magic=CHSP_MAGIC,
            version=1,
            flags=0,
            header_bytes=HYBRID_ENVELOPE_BYTES,
            payload_bytes=0,
            n_pos=n_pos,
            tmax=64,
            model_fingerprint=bytes([11]) * 32,
            tokenizer_fingerprint=bytes([22]) * 32,
            adapter_fingerprint=bytes([33]) * 32,
            prefix_token_sha256=bytes([44]) * 32,
        ),
        header=ch,
        mamba_layers=tuple(
            CascadeMambaLayer(
                conv_state=np.arange(ch.conv_elements(), dtype=np.float32)
                * np.float32(0.25)
                + np.float32(m),
                ssm_state=(
                    (
                        (np.arange(ch.ssm_elements(), dtype=np.int64) * 89 + m * 41 + 7)
                        % 1024
                        - 512
                    ).astype(np.float32)
                    / np.float32(256.0)
                ),
            )
            for m in range(ch.n_mamba)
        ),
        attn_layers=(
            CascadeAttnLayer(
                k_bytes=b"\x00\x3c" * (tb // 2),
                v_bytes=b"\x00\x38" * (tb // 2),
            ),
        ),
        last_hidden=np.arange(ch.hidden, dtype=np.float32) * np.float32(-0.125),
    )
    c_v1 = cp.encode(HybridRecurrentQuant.FP32)
    c_v2_i8 = cp.encode(HybridRecurrentQuant.INT8_G32)
    c_v2_bf16 = cp.encode(HybridRecurrentQuant.BF16)
    assert decode_chsp(c_v1).encode(HybridRecurrentQuant.FP32) == c_v1
    c_dec = decode_chsp(c_v2_i8)
    # Exact Int8Group32 dequantized Mamba-2 SSM state matches Rust digest
    assert sha(c_dec.mamba_layers[0].ssm_state.astype("<f4").tobytes()) == (
        "5318fe961a89acc0bbd398827b50976744c9b0421115d48ef036527ba2d7852e"
    )
    assert decode_chsp(c_v2_bf16).recurrent_quant is HybridRecurrentQuant.BF16


# ---------------------------------------------------------------------------
# 10. Additional vLLM V1 integration invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", [KVCacheLayout.LBHNC, KVCacheLayout.LBNHC])
def test_mkkv_injection_independent_of_physical_kv_cache_layout(
    tmp_path: Path, layout: KVCacheLayout
):
    """Connector scatter must produce exact K/V values under both LBHNC and LBNHC."""
    layers_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=16, seed=31)
    blob = encode_mkkv_v2(
        scope="fa_5_11_17_23",
        n_tokens=16,
        layers_kv=layers_kv,
        layer_quants={
            5: KvQuantKind.INT4_G32,
            11: KvQuantKind.INT4_G32,
            17: KvQuantKind.INT4_G32,
            23: KvQuantKind.INT8_G32,
        },
    )
    (tmp_path / "layout.mkkv").write_bytes(blob)

    vllm_config = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    kv_cache_config, _ = _make_bolt_hybrid_kv_cache_config(
        vllm_config, num_blocks=32, dtype=torch.bfloat16
    )
    kv_caches = allocate_kv_cache(kv_cache_config, torch.device("cpu"), layout)
    scheduler = _make_hybrid_scheduler(vllm_config, kv_cache_config)
    worker = MongrelKVConnector(vllm_config, KVConnectorRole.WORKER, kv_cache_config)
    worker.register_kv_caches(kv_caches)

    req = create_request(num_tokens=20, max_tokens=1)
    req.kv_transfer_params = {"mongrel_kv_page": "layout.mkkv"}
    scheduler.add_request(req)
    sched_out = scheduler.schedule()

    worker.bind_connector_metadata(sched_out.kv_connector_metadata)
    worker.start_load_kv(_make_dummy_forward_context())
    worker.clear_connector_metadata()

    blk = sched_out.scheduled_new_reqs[0].block_ids[0][0]
    parsed = decode_mkkv(blob)
    for layer in parsed.layers:
        k_ref, v_ref = parsed.dequantize_layer(layer)
        cache = kv_caches[f"model.layers.{layer.layer_id}.self_attn.attn"]
        assert torch.equal(
            cache[blk, :, :, :BOLT_GLOBAL_HEAD_DIM].transpose(0, 1),
            torch.from_numpy(k_ref).to(torch.bfloat16),
        )
        assert torch.equal(
            cache[blk, :, :, BOLT_GLOBAL_HEAD_DIM:].transpose(0, 1),
            torch.from_numpy(v_ref).to(torch.bfloat16),
        )


def test_pos_offset_with_warmed_system_prompt_prefix_cache_and_isolation(
    tmp_path: Path,
):
    """When pos_offset > 0 aligns with a warmed system-prompt prefix cache:
    - [0, pos_offset) hits the local prefix cache,
    - [pos_offset, pos_offset + page_tokens) is injected with +pos_offset RoPE,
    - post-offset block hashes stay cryptographically isolated from standard and
      cross-tenant requests, and
    - an unwarmed / misaligned local prefix fails closed."""
    layers_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=16, seed=41)
    blob = encode_mkkv_v2(
        scope="fa_5_11_17_23",
        n_tokens=16,
        layers_kv=layers_kv,
        layer_quants={
            5: KvQuantKind.INT4_G32,
            11: KvQuantKind.INT4_G32,
            17: KvQuantKind.INT4_G32,
            23: KvQuantKind.INT8_G32,
        },
    )
    (tmp_path / "offset.mkkv").write_bytes(blob)

    vllm_config = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    kv_cache_config, kv_caches = _make_bolt_hybrid_kv_cache_config(
        vllm_config, num_blocks=64, dtype=torch.float32
    )
    scheduler = _make_hybrid_scheduler(vllm_config, kv_cache_config)
    worker = MongrelKVConnector(vllm_config, KVConnectorRole.WORKER, kv_cache_config)
    worker.register_kv_caches(kv_caches)

    # First, when system prompt [0, 32) is NOT yet warmed locally, scheduling
    # must NOT crash the shared scheduler loop; instead it emits a fail-closed
    # load task so ONLY req_cold fails cleanly via failed_sync_recving while a
    # concurrent standard request continues unaffected!
    req_cold = create_request(num_tokens=52, max_tokens=1, common_prefix_len=32)
    req_cold.kv_transfer_params = {
        "mongrel_kv_page": "offset.mkkv",
        "pos_offset": 32,
        "tenant_id": "t_cold",
    }
    req_other = create_request(num_tokens=20, max_tokens=1)
    scheduler.add_request(req_cold)
    scheduler.add_request(req_other)
    cold_out = scheduler.schedule()
    assert req_other.request_id in cold_out.num_scheduled_tokens
    worker.bind_connector_metadata(cold_out.kv_connector_metadata)
    worker.start_load_kv(_make_dummy_forward_context())
    cold_xfer = worker.get_transfer_results(set())
    worker.clear_connector_metadata()
    assert req_cold.request_id in cold_xfer.failed_sync_recving
    assert req_other.request_id not in cold_xfer.failed_sync_recving
    cold_runner = create_model_runner_output([req_cold, req_other], use_eos=True)
    cold_runner.kv_connector_output = KVConnectorOutput(
        failed_sync_recving=cold_xfer.failed_sync_recving
    )
    scheduler.update_from_output(cold_out, cold_runner)
    assert req_cold.status == RequestStatus.FINISHED_ERROR
    assert req_other.status == RequestStatus.FINISHED_STOPPED
    scheduler.schedule()

    # Warm the 32-token system prompt via a standard request (no mongrel_kv_*).
    req_warm = create_request(num_tokens=36, max_tokens=1, common_prefix_len=32)
    scheduler.add_request(req_warm)
    warm_out = scheduler.schedule()
    assert warm_out.num_scheduled_tokens[req_warm.request_id] == 36
    scheduler.update_from_output(
        warm_out, create_model_runner_output([req_warm], use_eos=True)
    )

    # Now submit MongrelKV request at pos_offset=32 with the same 32-token prefix.
    req_a = create_request(num_tokens=52, max_tokens=1, common_prefix_len=52)
    req_a.kv_transfer_params = {
        "mongrel_kv_page": "offset.mkkv",
        "pos_offset": 32,
        "tenant_id": "tenant_a",
    }
    req_b = create_request(num_tokens=52, max_tokens=1, common_prefix_len=52)
    req_b.kv_transfer_params = {
        "mongrel_kv_page": "offset.mkkv",
        "pos_offset": 32,
        "tenant_id": "tenant_b",
    }
    req_std = create_request(num_tokens=52, max_tokens=1, common_prefix_len=52)

    scheduler.add_request(req_a)
    scheduler.add_request(req_b)
    scheduler.add_request(req_std)

    # Prefix blocks [0, 32) share standard hashes; blocks >= 32 are isolated!
    assert req_a.block_hashes[:2] == req_std.block_hashes[:2]
    assert req_a.block_hashes[2] != req_std.block_hashes[2]
    assert req_a.block_hashes[2] != req_b.block_hashes[2]

    sched_out = scheduler.schedule()
    # req_a: 32 local prefix + 16 external page -> only 4 suffix tokens scheduled!
    assert sched_out.num_scheduled_tokens[req_a.request_id] == 4
    assert sched_out.num_scheduled_tokens[req_b.request_id] == 4
    # Standard request only hits the 32-token warmed system prompt (20 remaining).
    assert sched_out.num_scheduled_tokens[req_std.request_id] == 20

    worker.bind_connector_metadata(sched_out.kv_connector_metadata)
    worker.start_load_kv(_make_dummy_forward_context())
    worker.clear_connector_metadata()

    # Check req_a's injected page at [32, 48) (global block 2) has +32 RoPE!
    req_a_new = next(
        r for r in sched_out.scheduled_new_reqs if r.req_id == req_a.request_id
    )
    blk2 = req_a_new.block_ids[0][2]
    parsed = decode_mkkv(blob)
    for layer in parsed.layers:
        k_f32, v_f32 = parsed.dequantize_layer(layer)
        k_rot = rebase_rope_keys_f32(
            k_f32,
            delta_pos=32,
            rope_dim=BOLT_GLOBAL_ROPE_DIM,
            rope_base=BOLT_GLOBAL_ROPE_BASE,
            rope_style="gemma4_proportional",
        )
        cache = kv_caches[f"model.layers.{layer.layer_id}.self_attn.attn"]
        assert torch.equal(
            cache[blk2, :, :, :512].transpose(0, 1), torch.from_numpy(k_rot)
        )
        assert torch.equal(
            cache[blk2, :, :, 512:].transpose(0, 1), torch.from_numpy(v_f32)
        )

    # Misaligned pos_offset (not multiple of hash_block_size=16) fails closed.
    req_bad = create_request(num_tokens=40, max_tokens=1)
    req_bad.kv_transfer_params = {"mongrel_kv_page": "offset.mkkv", "pos_offset": 7}
    with pytest.raises(MongrelKVCodecError, match="hash_block_size"):
        scheduler.add_request(req_bad)


def test_pos_offset_rejected_on_local_swa_scope(tmp_path: Path):
    """Non-zero pos_offset must fail closed on scopes with local SWA layers."""
    layers_kv = _make_bolt_synthetic_kv(scope="fa_plus_22", n_tokens=16, seed=13)
    blob = encode_mkkv_v1(
        scope="fa_plus_22", quant=KvQuantKind.BF16, n_tokens=16, layers_kv=layers_kv
    )
    (tmp_path / "local.mkkv").write_bytes(blob)

    vllm_config = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    # Include layer 22 in the SWA group so only the pos_offset rule rejects it.
    global_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=BOLT_KV_HEADS,
        head_size=BOLT_GLOBAL_HEAD_DIM,
        dtype=torch.bfloat16,
    )
    swa_spec = AttentionSpec(
        block_size=32,
        num_kv_heads=BOLT_KV_HEADS,
        head_size=BOLT_LOCAL_HEAD_DIM,
        dtype=torch.bfloat16,
    )
    groups = [
        make_kv_cache_group(
            [f"model.layers.{lid}.self_attn.attn" for lid in (5, 11, 17, 23)],
            global_spec,
            manager_cls=FullAttentionManager,
        ),
        make_kv_cache_group(
            ["model.layers.22.self_attn.attn"],
            swa_spec,
            manager_config=SlidingWindowManager.config(sliding_window=512),
        ),
    ]
    kv_cache_config, _ = allocate_kv_caches(
        vllm_config, groups, num_blocks=32, device="cpu"
    )
    scheduler = _make_hybrid_scheduler(vllm_config, kv_cache_config)

    req = create_request(num_tokens=40, max_tokens=1)
    req.kv_transfer_params = {"mongrel_kv_page": "local.mkkv", "pos_offset": 16}
    with pytest.raises(MongrelKVCodecError, match="local SWA"):
        scheduler.add_request(req)


def test_base_fingerprint_path_file_loading(tmp_path: Path):
    """Verify base_fingerprint_path loads and enforces mindfall_base_fingerprint."""
    bfp_hex = compute_sha256_hex(b"bolt-base-vo-basis")
    bfp_file = tmp_path / "mindfall_base_fingerprint.json"
    bfp_file.write_text(
        json.dumps(
            {
                "schema": "mindfall.base_vo_fingerprint.v2",
                "vo_basis_sha256": bfp_hex,
                "is_oscar_rv_folded": True,
            }
        ),
        encoding="utf-8",
    )
    layers_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=16, seed=17)
    blob = encode_mkkv_v1(
        scope="fa_5_11_17_23", quant=KvQuantKind.BF16, n_tokens=16, layers_kv=layers_kv
    )
    raw_bytes = b"base fingerprint raw"
    (tmp_path / "p.mkkv").write_bytes(blob)
    (tmp_path / "p.raw").write_bytes(raw_bytes)
    (tmp_path / "p.manifest.json").write_text(
        json.dumps(
            _make_canonical_manifest(
                blob=blob,
                raw_bytes=raw_bytes,
                dtype="bf16",
                quantization="none",
                payload_reference="p.mkkv",
                base_fingerprint={
                    "vo_basis_sha256": bfp_hex,
                    "is_oscar_rv_folded": True,
                },
            )
        ),
        encoding="utf-8",
    )

    vllm_config = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "base_fingerprint_path": str(bfp_file),
            "require_base_fingerprint": True,
        },
        block_size=16,
    )
    kv_cache_config, _ = _make_bolt_hybrid_kv_cache_config(vllm_config, num_blocks=32)
    scheduler = _make_hybrid_scheduler(vllm_config, kv_cache_config)

    # Matching base_fingerprint succeeds
    req_ok = create_request(num_tokens=20, max_tokens=1)
    req_ok.kv_transfer_params = {
        "mongrel_kv_page": "p.mkkv",
        "base_fingerprint": bfp_hex,
    }
    scheduler.add_request(req_ok)

    # Mismatched request base_fingerprint fails closed
    req_bad = create_request(num_tokens=20, max_tokens=1)
    req_bad.kv_transfer_params = {
        "mongrel_kv_page": "p.mkkv",
        "base_fingerprint": compute_sha256_hex(b"wrong-basis"),
    }
    with pytest.raises(MongrelKVSecurityError, match="base_fingerprint"):
        scheduler.add_request(req_bad)


def test_handle_and_opt_in_inline_base64_end_to_end(tmp_path: Path):
    """Exercise tenant-isolated handle + opt-in inline b64 and max_inline_bytes."""
    layers_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=16, seed=29)
    blob = encode_mkkv_v2(
        scope="fa_5_11_17_23",
        n_tokens=16,
        layers_kv=layers_kv,
        layer_quants={
            5: KvQuantKind.INT4_G32,
            11: KvQuantKind.INT4_G32,
            17: KvQuantKind.INT4_G32,
            23: KvQuantKind.INT8_G32,
        },
    )
    vllm_config = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allow_inline_pages": True,
            "max_inline_bytes": len(blob) + 16,
            "require_tenant_id": True,
        },
        block_size=16,
    )
    kv_cache_config, kv_caches = _make_bolt_hybrid_kv_cache_config(
        vllm_config, num_blocks=64, dtype=torch.bfloat16
    )
    scheduler = _make_hybrid_scheduler(vllm_config, kv_cache_config)
    assert isinstance(scheduler.connector, MongrelKVConnector)
    worker = MongrelKVConnector(vllm_config, KVConnectorRole.WORKER, kv_cache_config)
    worker.register_kv_caches(kv_caches)

    # Register page handle for tenant_a
    scheduler.connector.page_store.put("tenant_a", blob, handle="mem_doc_1")

    # Missing tenant_id fails closed under require_tenant_id=True
    req_noten = create_request(num_tokens=20, max_tokens=1)
    req_noten.kv_transfer_params = {"mongrel_kv_handle": "mem_doc_1"}
    with pytest.raises(MongrelKVSecurityError, match="tenant_id"):
        scheduler.add_request(req_noten)

    # Wrong tenant cannot access tenant_a's handle
    req_wrong = create_request(num_tokens=20, max_tokens=1)
    req_wrong.kv_transfer_params = {
        "mongrel_kv_handle": "mem_doc_1",
        "tenant_id": "tenant_b",
    }
    with pytest.raises(MongrelKVSecurityError, match="not found"):
        scheduler.add_request(req_wrong)

    # Valid handle + valid inline b64 both succeed end-to-end
    req_h = create_request(num_tokens=20, max_tokens=1)
    req_h.kv_transfer_params = {
        "mongrel_kv_handle": "mem_doc_1",
        "tenant_id": "tenant_a",
    }
    req_b64 = create_request(num_tokens=20, max_tokens=1)
    req_b64.kv_transfer_params = {
        "mongrel_kv_b64": base64.b64encode(blob).decode("ascii"),
        "tenant_id": "tenant_b",
    }
    scheduler.add_request(req_h)
    scheduler.add_request(req_b64)
    sched_out = scheduler.schedule()
    worker.bind_connector_metadata(sched_out.kv_connector_metadata)
    worker.start_load_kv(_make_dummy_forward_context())
    xfer = worker.get_transfer_results(set())
    worker.clear_connector_metadata()
    assert xfer.failed_sync_recving == set()

    # Oversized inline payload rejected by max_inline_bytes
    big_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=32, seed=29)
    big_blob = encode_mkkv_v1(
        scope="fa_5_11_17_23", quant=KvQuantKind.BF16, n_tokens=32, layers_kv=big_kv
    )
    req_big = create_request(num_tokens=36, max_tokens=1)
    req_big.kv_transfer_params = {
        "mongrel_kv_b64": base64.b64encode(big_blob).decode("ascii"),
        "tenant_id": "tenant_b",
    }
    with pytest.raises(MongrelKVSecurityError, match="max_inline_bytes"):
        scheduler.add_request(req_big)


def test_worker_failure_recompute_policy_reschedules_cleanly(tmp_path: Path):
    """Under kv_load_failure_policy='recompute', a worker TOCTOU failure does not
    corrupt KV caches and cleanly reschedules the request for recomputation."""
    layers_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=16, seed=55)
    blob = encode_mkkv_v1(
        scope="fa_5_11_17_23", quant=KvQuantKind.BF16, n_tokens=16, layers_kv=layers_kv
    )
    page_path = tmp_path / "recomp.mkkv"
    page_path.write_bytes(blob)

    vllm_config = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        kv_load_failure_policy="recompute",
        block_size=16,
    )
    kv_cache_config, kv_caches = _make_bolt_hybrid_kv_cache_config(
        vllm_config, num_blocks=32, dtype=torch.bfloat16
    )
    scheduler = _make_hybrid_scheduler(vllm_config, kv_cache_config)
    worker = MongrelKVConnector(vllm_config, KVConnectorRole.WORKER, kv_cache_config)
    worker.register_kv_caches(kv_caches)

    req = create_request(num_tokens=20, max_tokens=1)
    req.kv_transfer_params = {"mongrel_kv_page": "recomp.mkkv"}
    scheduler.add_request(req)
    sched_out = scheduler.schedule()

    # Corrupt file between schedule() and start_load_kv()
    bad = bytearray(blob)
    bad[-1] ^= 0xFF
    page_path.write_bytes(bytes(bad))

    worker.bind_connector_metadata(sched_out.kv_connector_metadata)
    worker.start_load_kv(_make_dummy_forward_context())
    xfer = worker.get_transfer_results(set())
    worker.clear_connector_metadata()
    assert req.request_id in xfer.failed_sync_recving

    runner_out = create_model_runner_output([req], use_eos=False)
    runner_out.kv_connector_output = KVConnectorOutput(
        failed_sync_recving=xfer.failed_sync_recving
    )
    scheduler.update_from_output(sched_out, runner_out)
    # Request was NOT failed; it was requeued with skip_reading_external_kv=True
    assert req.status == RequestStatus.PREEMPTED
    assert req.skip_reading_external_kv is True
    retry_out = scheduler.schedule()
    assert retry_out.num_scheduled_tokens[req.request_id] == 20
    scheduler.update_from_output(
        retry_out, create_model_runner_output([req], use_eos=True)
    )
    scheduler.schedule()
    assert_scheduler_empty(scheduler)


# ---------------------------------------------------------------------------
# 11. Adversarial audit regression suite (P0/P1/P2 invariants)
# ---------------------------------------------------------------------------


def test_p0_manifest_less_security_bypass_rejected(tmp_path: Path):
    """Omitting a page manifest while echoing the server's expected
    system_prompt_sha256 or base_fingerprint in kv_transfer_params MUST fail
    closed (page provenance is mandatory)."""
    layers_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=16, seed=71)
    blob = encode_mkkv_v1(
        scope="fa_5_11_17_23", quant=KvQuantKind.BF16, n_tokens=16, layers_kv=layers_kv
    )
    page = decode_mkkv(blob)
    sys_sha = compute_sha256_hex(b"strict system prompt")
    base_fp = compute_sha256_hex(b"strict base basis")

    # Direct verify_page_security checks: caller echoes expected_* without manifest
    with pytest.raises(MongrelKVSecurityError, match="page manifest"):
        verify_page_security(
            blob,
            page,
            PageSecurityPolicy(expected_system_prompt_sha256=sys_sha),
            manifest=None,
            request_system_prompt_sha256=sys_sha,
        )
    with pytest.raises(MongrelKVSecurityError, match="page manifest"):
        verify_page_security(
            blob,
            page,
            PageSecurityPolicy(require_system_prompt_sha256=True),
            manifest=None,
            request_system_prompt_sha256=sys_sha,
        )
    with pytest.raises(MongrelKVSecurityError, match="page manifest"):
        verify_page_security(
            blob,
            page,
            PageSecurityPolicy(expected_base_fingerprint=base_fp),
            manifest=None,
            request_base_fingerprint=base_fp,
        )
    with pytest.raises(MongrelKVSecurityError, match="page manifest"):
        verify_page_security(
            blob,
            page,
            PageSecurityPolicy(require_base_fingerprint=True),
            manifest=None,
            request_base_fingerprint=base_fp,
        )
    # Manifest present (valid closed schema) but omitting the field must fail closed
    raw_bytes = b"no sys sha raw"
    manifest_no_sys = _make_canonical_manifest(
        blob=blob,
        raw_bytes=raw_bytes,
        dtype="bf16",
        quantization="none",
    )
    with pytest.raises(MongrelKVSecurityError, match="page manifest"):
        verify_page_security(
            blob,
            page,
            PageSecurityPolicy(expected_system_prompt_sha256=sys_sha),
            manifest=manifest_no_sys,
            raw_sidecar_bytes=raw_bytes,
            request_system_prompt_sha256=sys_sha,
        )

    # End-to-end connector rejection when manifest sidecar is absent on disk
    (tmp_path / "nomani.mkkv").write_bytes(blob)
    vllm_config = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "expected_system_prompt_sha256": sys_sha,
            "expected_base_fingerprint": base_fp,
        },
        block_size=16,
    )
    kv_cache_config, _ = _make_bolt_hybrid_kv_cache_config(vllm_config, num_blocks=32)
    sched = _make_hybrid_scheduler(vllm_config, kv_cache_config)
    req = create_request(num_tokens=20, max_tokens=1)
    req.kv_transfer_params = {
        "mongrel_kv_page": "nomani.mkkv",
        "system_prompt_sha256": sys_sha,
        "base_fingerprint": base_fp,
    }
    with pytest.raises(MongrelKVSecurityError, match="page manifest"):
        sched.add_request(req)


def test_p0_sparse_swa_compaction_zeroing_and_sdpa_exactness(tmp_path: Path):
    """Prove sparse global-only MKKV on Bolt HMA has:
    1) Zero cross-tenant SWA block leakage (recycled sentinel/NaN wiped),
    2) Exact compacted SWA allocation + group_seq_lens (zero exp(0)=1 softmax
       denominator dilution; bit-exact parity with empty-SWA SDPA ground truth),
    3) Fail-closed rejection under swa_unpopulated_policy='reject'."""
    from vllm.v1.worker.gpu.attn_utils import build_attn_metadata

    n_page = 64  # spans 2 full SWA blocks (block_size=32)
    n_cont = 4
    layers_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=n_page, seed=73)
    blob = encode_mkkv_v2(
        scope="fa_5_11_17_23",
        n_tokens=n_page,
        layers_kv=layers_kv,
        layer_quants={
            5: KvQuantKind.INT4_G32,
            11: KvQuantKind.INT4_G32,
            17: KvQuantKind.INT4_G32,
            23: KvQuantKind.INT8_G32,
        },
    )
    (tmp_path / "sparse64.mkkv").write_bytes(blob)

    # 1) swa_unpopulated_policy="reject" fails closed
    cfg_rej = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "swa_unpopulated_policy": "reject",
        },
        block_size=16,
    )
    kv_cfg_rej, _ = _make_bolt_hybrid_kv_cache_config(cfg_rej, num_blocks=32)
    sched_rej = _make_hybrid_scheduler(cfg_rej, kv_cfg_rej)
    req_rej = create_request(num_tokens=n_page + n_cont, max_tokens=1)
    req_rej.kv_transfer_params = {"mongrel_kv_page": "sparse64.mkkv"}
    with pytest.raises(MongrelKVCodecError, match="swa_unpopulated_policy='reject'"):
        sched_rej.add_request(req_rej)

    # 2) Default compact_skip mode: verify exact SWA allocation, zeroing,
    #    per-group seq_lens, and exact SDPA attention output!
    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    kv_cfg, kv_caches = _make_bolt_hybrid_kv_cache_config(
        cfg, num_blocks=48, dtype=torch.float32
    )
    sched = _make_hybrid_scheduler(cfg, kv_cfg)
    worker = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    req = create_request(num_tokens=n_page + n_cont, max_tokens=2)
    req.kv_transfer_params = {"mongrel_kv_page": "sparse64.mkkv"}
    sched.add_request(req)
    assert req.sparse_kv_group_skips == {1: n_page}

    sched_out = sched.schedule()
    new_req = sched_out.scheduled_new_reqs[0]
    assert new_req.sparse_kv_group_skips == {1: n_page}
    # Global group needs ceil(68 / 16) = 5 blocks; SWA group compacted to
    # ceil((68 - 64) / 32) = 1 block (zero blocks allocated for [0..64))!
    assert len(new_req.block_ids[0]) == 5
    assert len(new_req.block_ids[1]) == 1

    # Poison the allocated SWA block with previous-tenant data + NaN before load
    swa_blk = new_req.block_ids[1][0]
    swa_cache = kv_caches["model.layers.0.self_attn.attn"]
    swa_cache[swa_blk].fill_(9.75)
    swa_cache[swa_blk, 0, 5, 0] = float("nan")

    worker.bind_connector_metadata(sched_out.kv_connector_metadata)
    worker.start_load_kv(_make_dummy_forward_context())
    worker.clear_connector_metadata()

    # Recycled previous-tenant data + NaN completely zeroed!
    assert torch.all(swa_cache[swa_blk] == 0.0)

    # Verify build_attn_metadata applies per-group group_seq_lens cleanly
    # (Group 0 global seq_len = 68; Group 1 SWA seq_len = 4).
    class _Capturer:
        supports_update_block_table = False

        def __init__(self) -> None:
            self.captured_seq_lens: list[int] = []
            self.captured_max_seq_len: int = -1

        def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
            self.captured_seq_lens = common_attn_metadata.seq_lens.tolist()
            self.captured_max_seq_len = common_attn_metadata.max_seq_len
            return common_attn_metadata

    class _FakeAttnGroup:
        def __init__(self, spec, builder, layer_names):
            self.kv_cache_spec = spec
            self._builder = builder
            self.metadata_builders = [builder]
            self.layer_names = layer_names

        def get_metadata_builder(self, ubatch_idx=0):
            return self._builder

        def build_metadata(self, common_attn_metadata, ubatch_idx=0, **kwargs):
            return self._builder.build(0, common_attn_metadata)

    cap_global, cap_swa = _Capturer(), _Capturer()
    attn_groups = [
        [
            _FakeAttnGroup(
                next(iter(kv_cfg.kv_cache_groups[0].kv_cache_specs.values())),
                cap_global,
                kv_cfg.kv_cache_groups[0].layer_names,
            )
        ],
        [
            _FakeAttnGroup(
                next(iter(kv_cfg.kv_cache_groups[1].kv_cache_specs.values())),
                cap_swa,
                kv_cfg.kv_cache_groups[1].layer_names,
            )
        ],
    ]
    full_seq = torch.tensor([n_page + n_cont], dtype=torch.int32)
    swa_seq = torch.tensor([n_cont], dtype=torch.int32)
    build_attn_metadata(
        attn_groups=attn_groups,  # type: ignore[arg-type]
        num_reqs=1,
        num_tokens=n_cont,
        query_start_loc_gpu=torch.tensor([0, n_cont], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, n_cont], dtype=torch.int32),
        max_query_len=n_cont,
        seq_lens=full_seq,
        max_seq_len=n_page + n_cont,
        block_tables=(torch.zeros((1, 5), dtype=torch.int32),) * 2,
        slot_mappings=torch.zeros((2, n_cont), dtype=torch.int64),
        kv_cache_config=kv_cfg,
        seq_lens_cpu_upper_bound=full_seq,
        group_seq_lens={1: (swa_seq, swa_seq, n_cont)},
    )
    assert cap_global.captured_seq_lens == [n_page + n_cont]
    assert cap_global.captured_max_seq_len == n_page + n_cont
    assert cap_swa.captured_seq_lens == [n_cont]
    assert cap_swa.captured_max_seq_len == n_cont

    # Simulate continuation query K/V write into compacted SWA slots [0..n_cont)
    # and verify exact SDPA output matches empty-SWA ground truth (zero dilution).
    gen = torch.Generator().manual_seed(123)
    q = torch.randn((1, BOLT_KV_HEADS, n_cont, BOLT_LOCAL_HEAD_DIM), generator=gen)
    k_cont = torch.randn((1, BOLT_KV_HEADS, n_cont, BOLT_LOCAL_HEAD_DIM), generator=gen)
    v_cont = torch.randn((1, BOLT_KV_HEADS, n_cont, BOLT_LOCAL_HEAD_DIM), generator=gen)
    swa_cache[swa_blk, :, :n_cont, :BOLT_LOCAL_HEAD_DIM] = k_cont[0]
    swa_cache[swa_blk, :, :n_cont, BOLT_LOCAL_HEAD_DIM:] = v_cont[0]

    k_read = swa_cache[swa_blk, :, : cap_swa.captured_seq_lens[0], :BOLT_LOCAL_HEAD_DIM]
    v_read = swa_cache[swa_blk, :, : cap_swa.captured_seq_lens[0], BOLT_LOCAL_HEAD_DIM:]
    out_compacted = torch.nn.functional.scaled_dot_product_attention(
        q, k_read.unsqueeze(0), v_read.unsqueeze(0), is_causal=True
    )
    out_ground_truth = torch.nn.functional.scaled_dot_product_attention(
        q, k_cont, v_cont, is_causal=True
    )
    assert torch.equal(out_compacted, out_ground_truth)

    # Contrast: uncompacted zero-filled [0..64) would heavily dilute softmax!
    k_diluted = torch.cat(
        [torch.zeros((1, BOLT_KV_HEADS, n_page, BOLT_LOCAL_HEAD_DIM)), k_cont], dim=2
    )
    v_diluted = torch.cat(
        [torch.zeros((1, BOLT_KV_HEADS, n_page, BOLT_LOCAL_HEAD_DIM)), v_cont], dim=2
    )
    out_diluted = torch.nn.functional.scaled_dot_product_attention(
        q, k_diluted, v_diluted, is_causal=False
    )
    assert float(torch.max(torch.abs(out_diluted - out_ground_truth))) > 0.1


def test_p0_tp2_per_component_conv_sharding_gdn_and_mamba2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify TP=2 per-component conv sharding + head sharding for BOTH:
    1) Qwen4 GDN ([Q, K, V] independently sharded + [NV, DV, DK] state sharded),
    2) Cascade 3 Mamba-2 ([x, B, C] independently sharded for ngroups=2 AND
       replicated B/C group for canonical ngroups=1)."""
    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector as mc

    # 1) Qwen4 GDN TP=2
    q_page = _make_qwen4_page(
        n_pos=16,
        kv_type=HybridKvType.F16,
        head_dim=64,
        gdn_nv=4,
        gdn_dk=8,
        gdn_dv=16,
        has_mtp=0,
    )
    q_bytes = q_page.encode(HybridRecurrentQuant.INT8_G32)
    (tmp_path / "q_tp2.mhsp").write_bytes(q_bytes)
    q_dec = decode_mhsp(q_bytes)
    q_hdr = q_page.header
    q_dim = q_hdr.gdn_nk * q_hdr.gdn_dk
    v_dim = q_hdr.gdn_nv * q_hdr.gdn_dv
    local_gdn_c = (q_dim // 2) * 2 + (v_dim // 2)

    for tp_rank in (0, 1):
        monkeypatch.setattr(mc, "_get_tp_rank_and_size", lambda r=tp_rank: (r, 2))
        vllm_cfg = _make_hybrid_vllm_config(
            kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
            block_size=16,
        )
        attn_spec = AttentionSpec(
            block_size=16,
            num_kv_heads=q_hdr.n_kv_heads // 2,
            head_size=q_hdr.head_dim,
            dtype=torch.float32,
        )
        gdn_spec = MambaSpec(
            block_size=16,
            shapes=(
                (q_hdr.gdn_dconv - 1, local_gdn_c),
                (q_hdr.gdn_nv // 2, q_hdr.gdn_dv, q_hdr.gdn_dk),
            ),
            dtypes=(torch.float32, torch.float32),
            mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        )
        max_p = max(attn_spec.page_size_bytes, gdn_spec.page_size_bytes)
        attn_spec = replace(attn_spec, page_size_padded=max_p)
        gdn_spec = replace(gdn_spec, page_size_padded=max_p)
        groups = [
            make_kv_cache_group(
                ["model.layers.0.self_attn"],
                attn_spec,
                manager_cls=FullAttentionManager,
            ),
            make_kv_cache_group(
                ["model.layers.1.linear_attn"],
                gdn_spec,
                manager_config=MambaManager.config(enable_prefix_caching=True),
            ),
        ]
        kv_cfg, kv_caches = allocate_kv_caches(
            vllm_cfg, groups, num_blocks=32, device="cpu"
        )
        sched = _make_hybrid_scheduler(vllm_cfg, kv_cfg)
        worker = MongrelKVConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
        worker.register_kv_caches(kv_caches)

        req = _create_request_with_tokens(
            q_page.tok_hist.tolist() + [20, 21, 22, 23], max_tokens=1
        )
        req.kv_transfer_params = {"mongrel_kv_page": "q_tp2.mhsp"}
        sched.add_request(req)
        sched_out = sched.schedule()
        worker.bind_connector_metadata(sched_out.kv_connector_metadata)
        worker.start_load_kv(_make_dummy_forward_context())
        worker.clear_connector_metadata()

        mblk = sched_out.scheduled_new_reqs[0].block_ids[1][0]
        conv_v, ssm_v = gdn_spec.split_states(kv_caches["model.layers.1.linear_attn"])
        assert q_dec.layers[1].gdn is not None
        assert q_dec.layers[1].gdn.conv_state is not None
        assert q_dec.layers[1].gdn.state is not None
        full_conv = q_dec.layers[1].gdn.conv_state.reshape(
            q_hdr.gdn_dconv - 1, q_hdr.gdn_c
        )
        exp_conv = np.concatenate(
            [
                full_conv[:, tp_rank * (q_dim // 2) : (tp_rank + 1) * (q_dim // 2)],
                full_conv[
                    :,
                    q_dim + tp_rank * (q_dim // 2) : q_dim
                    + (tp_rank + 1) * (q_dim // 2),
                ],
                full_conv[
                    :,
                    2 * q_dim + tp_rank * (v_dim // 2) : 2 * q_dim
                    + (tp_rank + 1) * (v_dim // 2),
                ],
            ],
            axis=1,
        )
        assert torch.equal(
            conv_v[mblk], torch.from_numpy(np.ascontiguousarray(exp_conv))
        )
        # Prove naive contiguous slicing would have been WRONG on non-trivial conv
        naive_c = q_hdr.gdn_c // 2
        naive_slice = full_conv[:, tp_rank * naive_c : (tp_rank + 1) * naive_c]
        assert not np.array_equal(exp_conv, naive_slice)

        full_st = q_dec.layers[1].gdn.state.reshape(
            q_hdr.gdn_nv, q_hdr.gdn_dv, q_hdr.gdn_dk
        )
        exp_st = full_st[tp_rank * 2 : (tp_rank + 1) * 2]
        assert torch.equal(ssm_v[mblk], torch.from_numpy(np.ascontiguousarray(exp_st)))

    # 2) Cascade 3 Mamba-2 TP=2: both ngroups=1 (replicated B/C) and ngroups=2 (sharded)
    for n_groups in (1, 2):
        hdr = CascadeHeader(
            hidden=8,
            n_mamba=1,
            n_attn=1,
            n_heads=4,
            n_kv_heads=2,
            head_dim=64,
            rope_dim=0,
            ssm_conv_kernel=3,
            ssm_inner_size=32,
            ssm_n_groups=n_groups,
            ssm_state_size=8,
            ssm_n_heads=4,
            ssm_head_dim=8,
            kv_type=HybridKvType.F16,
            last_hidden_valid=1,
            position_contract=b"engine_post_rope",
            layer_pattern=b"MA",
        )
        n_pos = 16
        tb = hdr.attn_tensor_bytes(n_pos)
        c_page = CascadeStatePage(
            envelope=HybridEnvelope(
                magic=CHSP_MAGIC,
                version=1,
                flags=0,
                header_bytes=HYBRID_ENVELOPE_BYTES,
                payload_bytes=0,
                n_pos=n_pos,
                tmax=64,
                model_fingerprint=_fp32_bytes(11),
                tokenizer_fingerprint=_fp32_bytes(22),
                adapter_fingerprint=_fp32_bytes(33),
                prefix_token_sha256=_fp32_bytes(44),
            ),
            header=hdr,
            mamba_layers=(
                CascadeMambaLayer(
                    conv_state=np.arange(hdr.conv_elements(), dtype=np.float32) * 0.125,
                    ssm_state=np.arange(hdr.ssm_elements(), dtype=np.float32) * 0.01,
                ),
            ),
            attn_layers=(
                CascadeAttnLayer(
                    k_bytes=b"\x00\x3c" * (tb // 2),
                    v_bytes=b"\x00\x38" * (tb // 2),
                ),
            ),
            last_hidden=np.zeros(hdr.hidden, dtype=np.float32),
        )
        c_bytes = c_page.encode(HybridRecurrentQuant.FP32)
        fname = f"c_tp2_g{n_groups}.chsp"
        (tmp_path / fname).write_bytes(c_bytes)
        local_bc = (n_groups // 2 if n_groups % 2 == 0 else 1) * hdr.ssm_state_size
        local_conv_dim = (hdr.ssm_inner_size // 2) + 2 * local_bc

        for tp_rank in (0, 1):
            monkeypatch.setattr(mc, "_get_tp_rank_and_size", lambda r=tp_rank: (r, 2))
            vllm_cfg = _make_hybrid_vllm_config(
                kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
                block_size=16,
            )
            m_spec = MambaSpec(
                block_size=16,
                shapes=(
                    (hdr.ssm_conv_kernel - 1, local_conv_dim),
                    (hdr.ssm_n_heads // 2, hdr.ssm_head_dim, hdr.ssm_state_size),
                ),
                dtypes=(torch.float32, torch.float32),
                mamba_type=MambaAttentionBackendEnum.MAMBA2,
            )
            a_spec = AttentionSpec(
                block_size=16,
                num_kv_heads=hdr.n_kv_heads // 2,
                head_size=hdr.head_dim,
                dtype=torch.float16,
            )
            max_p = max(m_spec.page_size_bytes, a_spec.page_size_bytes)
            m_spec = replace(m_spec, page_size_padded=max_p)
            a_spec = replace(a_spec, page_size_padded=max_p)
            groups = [
                make_kv_cache_group(
                    ["model.layers.0.mixer"],
                    m_spec,
                    manager_config=MambaManager.config(enable_prefix_caching=True),
                ),
                make_kv_cache_group(
                    ["model.layers.1.self_attn"],
                    a_spec,
                    manager_cls=FullAttentionManager,
                ),
            ]
            kv_cfg, kv_caches = allocate_kv_caches(
                vllm_cfg, groups, num_blocks=32, device="cpu"
            )
            sched = _make_hybrid_scheduler(vllm_cfg, kv_cfg)
            worker = MongrelKVConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
            worker.register_kv_caches(kv_caches)

            req = create_request(num_tokens=20, max_tokens=1)
            req.kv_transfer_params = {"mongrel_kv_page": fname}
            sched.add_request(req)
            sched_out = sched.schedule()
            worker.bind_connector_metadata(sched_out.kv_connector_metadata)
            worker.start_load_kv(_make_dummy_forward_context())
            worker.clear_connector_metadata()

            mblk = sched_out.scheduled_new_reqs[0].block_ids[0][0]
            conv_v, ssm_v = m_spec.split_states(kv_caches["model.layers.0.mixer"])
            full_conv = c_page.mamba_layers[0].conv_state.reshape(
                hdr.ssm_conv_kernel - 1, hdr.conv_dim
            )
            x_loc = hdr.ssm_inner_size // 2
            x_s = full_conv[:, tp_rank * x_loc : (tp_rank + 1) * x_loc]
            bc_full = n_groups * hdr.ssm_state_size
            b_all = full_conv[:, hdr.ssm_inner_size : hdr.ssm_inner_size + bc_full]
            c_all = full_conv[
                :, hdr.ssm_inner_size + bc_full : hdr.ssm_inner_size + 2 * bc_full
            ]
            if n_groups == 1:
                exp_conv = np.concatenate([x_s, b_all, c_all], axis=1)
            else:
                b_s = b_all[:, tp_rank * local_bc : (tp_rank + 1) * local_bc]
                c_s = c_all[:, tp_rank * local_bc : (tp_rank + 1) * local_bc]
                exp_conv = np.concatenate([x_s, b_s, c_s], axis=1)
            assert torch.equal(
                conv_v[mblk], torch.from_numpy(np.ascontiguousarray(exp_conv))
            )


def test_p1_mhsp_chsp_reject_pos_offset_and_pure_nope_chsp(tmp_path: Path):
    """MHSP & CHSP must reject pos_offset > 0 and captured_token_origin > 0;
    pure-NoPE CHSP (rope_dim=0) must preserve K bit-for-bit."""
    q_page = _make_qwen4_page(n_pos=16, head_dim=64, has_mtp=0)
    (tmp_path / "q.mhsp").write_bytes(q_page.encode(HybridRecurrentQuant.INT8_G32))

    # Cascade 3 canonical pure-NoPE (rope_dim == 0)
    c_page = _make_cascade_page(n_pos=16, head_dim=64, n_mamba=1, n_attn=1)
    c_nope_hdr = replace(c_page.header, rope_dim=0, layer_pattern=b"MA")
    c_nope = CascadeStatePage(
        envelope=c_page.envelope,
        header=c_nope_hdr,
        mamba_layers=c_page.mamba_layers,
        attn_layers=c_page.attn_layers,
        last_hidden=c_page.last_hidden,
    )
    (tmp_path / "c_nope.chsp").write_bytes(c_nope.encode(HybridRecurrentQuant.INT8_G32))

    # Verify MHSP rejects pos_offset > 0 and captured_token_origin > 0
    qh = q_page.header
    vllm_q = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    a_q = AttentionSpec(
        block_size=16,
        num_kv_heads=qh.n_kv_heads,
        head_size=qh.head_dim,
        dtype=torch.float32,
    )
    m_q = MambaSpec(
        block_size=16,
        shapes=((qh.gdn_dconv - 1, qh.gdn_c), (qh.gdn_nv, qh.gdn_dv, qh.gdn_dk)),
        dtypes=(torch.float32, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    mp_q = max(a_q.page_size_bytes, m_q.page_size_bytes)
    q_cfg, _ = allocate_kv_caches(
        vllm_q,
        [
            make_kv_cache_group(
                ["model.layers.0.self_attn"],
                replace(a_q, page_size_padded=mp_q),
                manager_cls=FullAttentionManager,
            ),
            make_kv_cache_group(
                ["model.layers.1.linear_attn"],
                replace(m_q, page_size_padded=mp_q),
                manager_config=MambaManager.config(enable_prefix_caching=True),
            ),
        ],
        num_blocks=32,
        device="cpu",
    )
    sched_q = _make_hybrid_scheduler(vllm_q, q_cfg)
    for bad_params in (
        {"mongrel_kv_page": "q.mhsp", "pos_offset": 16},
        {"mongrel_kv_page": {"path": "q.mhsp", "captured_token_origin": 8}},
    ):
        req = _create_request_with_tokens(
            q_page.tok_hist.tolist() + [20] * 24, max_tokens=1
        )
        req.kv_transfer_params = bad_params
        with pytest.raises(MongrelKVCodecError):
            sched_q.add_request(req)

    # Verify CHSP rejects pos_offset > 0 / captured_token_origin > 0, and
    # pure-NoPE (rope_dim=0) injects K bit-for-bit without Bolt RoPE!
    ch = c_nope.header
    vllm_c = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    m_c = MambaSpec(
        block_size=16,
        shapes=(
            (ch.ssm_conv_kernel - 1, ch.conv_dim),
            (ch.ssm_n_heads, ch.ssm_head_dim, ch.ssm_state_size),
        ),
        dtypes=(torch.float32, torch.float32),
        mamba_type=MambaAttentionBackendEnum.MAMBA2,
    )
    a_c = AttentionSpec(
        block_size=16,
        num_kv_heads=ch.n_kv_heads,
        head_size=ch.head_dim,
        dtype=torch.float32,
    )
    mp_c = max(m_c.page_size_bytes, a_c.page_size_bytes)
    c_cfg, c_caches = allocate_kv_caches(
        vllm_c,
        [
            make_kv_cache_group(
                ["model.layers.0.mixer"],
                replace(m_c, page_size_padded=mp_c),
                manager_config=MambaManager.config(enable_prefix_caching=True),
            ),
            make_kv_cache_group(
                ["model.layers.1.self_attn"],
                replace(a_c, page_size_padded=mp_c),
                manager_cls=FullAttentionManager,
            ),
        ],
        num_blocks=32,
        device="cpu",
    )
    sched_c = _make_hybrid_scheduler(vllm_c, c_cfg)
    worker_c = MongrelKVConnector(vllm_c, KVConnectorRole.WORKER, c_cfg)
    worker_c.register_kv_caches(c_caches)
    for bad_params in (
        {"mongrel_kv_page": "c_nope.chsp", "pos_offset": 16},
        {"mongrel_kv_page": {"path": "c_nope.chsp", "captured_token_origin": 4}},
    ):
        req = create_request(num_tokens=40, max_tokens=1)
        req.kv_transfer_params = bad_params
        with pytest.raises(MongrelKVCodecError):
            sched_c.add_request(req)

    req_ok = create_request(num_tokens=20, max_tokens=1)
    req_ok.kv_transfer_params = {"mongrel_kv_page": "c_nope.chsp"}
    sched_c.add_request(req_ok)
    out_c = sched_c.schedule()
    worker_c.bind_connector_metadata(out_c.kv_connector_metadata)
    worker_c.start_load_kv(_make_dummy_forward_context())
    worker_c.clear_connector_metadata()
    k_ref = dequantize_hybrid_kv_to_f32(
        c_nope.attn_layers[0].k_bytes, ch.kv_type, 16, ch.n_kv_heads, ch.head_dim
    )
    ablk = out_c.scheduled_new_reqs[0].block_ids[1][0]
    assert torch.equal(
        c_caches["model.layers.1.self_attn"][ablk, :, :, : ch.head_dim].transpose(0, 1),
        torch.from_numpy(k_ref),
    )


def test_p1_recompute_pos_offset_and_build_connector_meta_empty_step(tmp_path: Path):
    """Under kv_load_failure_policy='recompute' with pos_offset > 0, retry with
    skip_reading_external_kv=True must succeed without crashing scheduler.schedule();
    also build_connector_meta on an empty step must not drain pending loads."""
    layers_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=16, seed=81)
    blob = encode_mkkv_v1(
        scope="fa_5_11_17_23", quant=KvQuantKind.BF16, n_tokens=16, layers_kv=layers_kv
    )
    p = tmp_path / "rec_off.mkkv"
    p.write_bytes(blob)

    vllm_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        kv_load_failure_policy="recompute",
        block_size=16,
    )
    kv_cfg, kv_caches = _make_bolt_hybrid_kv_cache_config(vllm_cfg, num_blocks=64)
    sched = _make_hybrid_scheduler(vllm_cfg, kv_cfg)
    worker = MongrelKVConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    # Warm [0..32) system prompt
    warm = create_request(num_tokens=36, max_tokens=1, common_prefix_len=32)
    sched.add_request(warm)
    w_out = sched.schedule()
    sched.update_from_output(w_out, create_model_runner_output([warm], use_eos=True))

    # Submit pos_offset=32 request and tamper with page on disk before worker load
    req = create_request(num_tokens=52, max_tokens=1, common_prefix_len=32)
    req.kv_transfer_params = {"mongrel_kv_page": "rec_off.mkkv", "pos_offset": 32}
    sched.add_request(req)
    out1 = sched.schedule()

    bad = bytearray(blob)
    bad[-1] ^= 0xFF
    p.write_bytes(bytes(bad))

    worker.bind_connector_metadata(out1.kv_connector_metadata)
    worker.start_load_kv(_make_dummy_forward_context())
    xfer = worker.get_transfer_results(set())
    worker.clear_connector_metadata()
    assert req.request_id in xfer.failed_sync_recving

    r_out = create_model_runner_output([req], use_eos=False)
    r_out.kv_connector_output = KVConnectorOutput(
        failed_sync_recving=xfer.failed_sync_recving
    )
    sched.update_from_output(out1, r_out)
    assert req.status == RequestStatus.PREEMPTED
    assert req.skip_reading_external_kv is True

    # Retry schedule() must NOT crash and must recompute remaining 20 tokens!
    out2 = sched.schedule()
    assert req.sparse_kv_group_skips is None
    assert out2.num_scheduled_tokens[req.request_id] == 20
    sched.update_from_output(out2, create_model_runner_output([req], use_eos=True))
    sched.schedule()
    assert_scheduler_empty(sched)

    # Verify build_connector_meta does NOT drain _pending_loads on an empty step
    assert isinstance(sched.connector, MongrelKVConnector)
    dummy_task = out1.kv_connector_metadata.loads[0]  # type: ignore[union-attr]
    sched.connector._pending_loads["req-unscheduled"] = dummy_task
    empty_sched_out = sched.schedule()
    assert empty_sched_out.kv_connector_metadata is not None
    assert empty_sched_out.kv_connector_metadata.loads == []
    assert "req-unscheduled" in sched.connector._pending_loads
    sched.connector._pending_loads.clear()


def test_p1_mhsp_chsp_nan_kv_strict_presence_ple_indexer_and_manifest_checks(
    tmp_path: Path,
):
    """Verify:
    1) NaN FP16 & Q8_0 scale rejected right inside decode_mhsp/decode_chsp & PageStore,
    2) MHSP missing KV/CONV/GDN presence flags fail closed,
    3) Qwen4 PLE SHORT_CONV restored & validated, unmapped QSA indexer fails closed,
    4) Manifest missing .raw, non-bool enable_thinking / is_oscar_rv_folded, and
       mismatched metadata fields all fail closed."""
    # 1) NaN FP16 inside MHSP K fails encode, decode_mhsp, AND MongrelKVPageStore.put
    q_f16 = _make_qwen4_page(n_pos=16, kv_type=HybridKvType.F16, head_dim=64, has_mtp=0)
    bad_k = bytearray(q_f16.layers[0].k_bytes or b"")
    bad_k[0], bad_k[1] = 0x00, 0x7E  # FP16 NaN
    q_nan = replace(
        q_f16,
        layers=(
            replace(q_f16.layers[0], k_bytes=bytes(bad_k)),
            q_f16.layers[1],
        ),
    )
    with pytest.raises(MongrelKVCodecError, match="non-finite FP16"):
        q_nan.encode(HybridRecurrentQuant.FP32)
    q_nan_wire = bytearray(q_f16.encode(HybridRecurrentQuant.FP32))
    q_kv_off = HYBRID_ENVELOPE_BYTES + 76 + len(q_f16.layers) * MHSP_LAYER_ROW_BYTES
    q_nan_wire[q_kv_off] = 0x00
    q_nan_wire[q_kv_off + 1] = 0x7E
    with pytest.raises(MongrelKVCodecError, match="non-finite FP16"):
        decode_mhsp(bytes(q_nan_wire))
    store = MongrelKVPageStore()
    with pytest.raises(MongrelKVCodecError, match="non-finite FP16"):
        store.put("t1", bytes(q_nan_wire), handle="nan_q")

    # NaN / +Inf Q8_0 scale inside CHSP V fails encode AND decode_chsp
    c_q8 = _make_cascade_page(
        n_pos=16, kv_type=HybridKvType.Q8_0, head_dim=64, n_mamba=1, n_attn=1
    )
    bad_v = bytearray(c_q8.attn_layers[0].v_bytes)
    bad_v[0], bad_v[1] = 0x00, 0x7C  # FP16 +Inf scale
    c_nan = replace(
        c_q8,
        attn_layers=(replace(c_q8.attn_layers[0], v_bytes=bytes(bad_v)),),
    )
    with pytest.raises(MongrelKVCodecError, match="non-finite FP16 scale"):
        c_nan.encode(HybridRecurrentQuant.FP32)
    c_good_wire = bytearray(c_q8.encode(HybridRecurrentQuant.FP32))
    c_v_off = (
        len(c_good_wire) - c_q8.header.hidden * 4 - len(c_q8.attn_layers[0].v_bytes)
    )
    c_good_wire[c_v_off] = 0x00
    c_good_wire[c_v_off + 1] = 0x7C
    with pytest.raises(MongrelKVCodecError, match="non-finite FP16 scale"):
        decode_chsp(bytes(c_good_wire))

    # 2) PLE SHORT_CONV restored bit-exact AND mismatched ple_index / missing GDN
    #    presence / QSA indexer cache fail closed
    q_good = _make_qwen4_page(
        n_pos=16, kv_type=HybridKvType.F16, head_dim=64, has_mtp=0
    )
    qh = q_good.header
    (tmp_path / "q_ple.mhsp").write_bytes(q_good.encode(HybridRecurrentQuant.INT8_G32))

    ple_state_len = (qh.ple_conv_k - 1) * qh.ple_ngram
    ple_dim = qh.hc * qh.hidden
    vllm_ple = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    a_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=qh.n_kv_heads,
        head_size=qh.head_dim,
        dtype=torch.float32,
    )
    gdn_spec = MambaSpec(
        block_size=16,
        shapes=((qh.gdn_dconv - 1, qh.gdn_c), (qh.gdn_nv, qh.gdn_dv, qh.gdn_dk)),
        dtypes=(torch.float32, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    ple_spec = MambaSpec(
        block_size=16,
        shapes=((ple_state_len, ple_dim),),
        dtypes=(torch.float32,),
        mamba_type=MambaAttentionBackendEnum.SHORT_CONV,
        tp_replicated=True,
    )
    max_p = max(
        a_spec.page_size_bytes, gdn_spec.page_size_bytes, ple_spec.page_size_bytes
    )
    groups = [
        make_kv_cache_group(
            ["model.layers.0.self_attn"],
            replace(a_spec, page_size_padded=max_p),
            manager_cls=FullAttentionManager,
        ),
        make_kv_cache_group(
            ["model.layers.1.linear_attn"],
            replace(gdn_spec, page_size_padded=max_p),
            manager_config=MambaManager.config(enable_prefix_caching=True),
        ),
        make_kv_cache_group(
            ["model.layers.0.ple_conv"],
            replace(ple_spec, page_size_padded=max_p),
            manager_config=MambaManager.config(enable_prefix_caching=True),
        ),
    ]
    kv_cfg, kv_caches = allocate_kv_caches(
        vllm_ple, groups, num_blocks=32, device="cpu"
    )
    sched = _make_hybrid_scheduler(vllm_ple, kv_cfg)
    worker = MongrelKVConnector(vllm_ple, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    req = _create_request_with_tokens(
        q_good.tok_hist.tolist() + [20, 21, 22, 23], max_tokens=1
    )
    req.kv_transfer_params = {"mongrel_kv_page": "q_ple.mhsp"}
    sched.add_request(req)
    assert sched.connector.get_loaded_kv_cache_group_ids(req) == (0, 1, 2)
    out = sched.schedule()
    worker.bind_connector_metadata(out.kv_connector_metadata)
    worker.start_load_kv(_make_dummy_forward_context())
    worker.clear_connector_metadata()

    ple_blk = out.scheduled_new_reqs[0].block_ids[2][0]
    (ple_view,) = ple_spec.split_states(kv_caches["model.layers.0.ple_conv"])
    assert torch.equal(
        ple_view[ple_blk],
        torch.from_numpy(q_good.ple_conv.reshape(ple_state_len, ple_dim)),
    )

    # Missing MHSP_PRESENCE_GDN on GDN layer must fail closed!
    q_missing_gdn = replace(
        q_good,
        layers=(
            q_good.layers[0],
            Qwen4LayerState(
                row=replace(q_good.layers[1].row, presence=MHSP_PRESENCE_CONV),
                gdn=Qwen4GdnState(
                    conv_state=q_good.layers[1].gdn.conv_state,  # type: ignore[union-attr]
                    state=None,
                ),
            ),
        ),
    )
    (tmp_path / "q_no_gdn.mhsp").write_bytes(
        q_missing_gdn.encode(HybridRecurrentQuant.FP32)
    )
    req_mg = _create_request_with_tokens(
        q_good.tok_hist.tolist() + [20, 21, 22, 23], max_tokens=1
    )
    req_mg.kv_transfer_params = {"mongrel_kv_page": "q_no_gdn.mhsp"}
    with pytest.raises(MongrelKVCodecError, match="CONV/GDN"):
        sched.add_request(req_mg)

    # Unmapped QSA indexer cache (head_size_v == 0) must fail closed!
    idx_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=qh.idx_hd,
        head_size_v=0,
        dtype=torch.float32,
    )
    max_p2 = max(max_p, idx_spec.page_size_bytes)
    idx_cfg, _ = allocate_kv_caches(
        vllm_ple,
        [
            make_kv_cache_group(
                ["model.layers.0.self_attn"],
                replace(a_spec, page_size_padded=max_p2),
                manager_cls=FullAttentionManager,
            ),
            make_kv_cache_group(
                ["model.layers.0.self_attn.indexer"],
                replace(idx_spec, page_size_padded=max_p2),
                manager_cls=FullAttentionManager,
            ),
            make_kv_cache_group(
                ["model.layers.1.linear_attn"],
                replace(gdn_spec, page_size_padded=max_p2),
                manager_config=MambaManager.config(enable_prefix_caching=True),
            ),
        ],
        num_blocks=32,
        device="cpu",
    )
    sched_idx = _make_hybrid_scheduler(vllm_ple, idx_cfg)
    req_idx = _create_request_with_tokens(
        q_good.tok_hist.tolist() + [20, 21, 22, 23], max_tokens=1
    )
    req_idx.kv_transfer_params = {"mongrel_kv_page": "q_ple.mhsp"}
    with pytest.raises(MongrelKVCodecError, match="QSA indexer"):
        sched_idx.add_request(req_idx)

    # 3) Manifest fail-closed cross-checks (missing .raw, non-bool flags, metadata)
    mkkv_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=4, seed=1)
    mkkv_blob = encode_mkkv_v2(
        scope="fa_5_11_17_23",
        n_tokens=4,
        layers_kv=mkkv_kv,
        layer_quants={
            5: KvQuantKind.INT4_G32,
            11: KvQuantKind.INT4_G32,
            17: KvQuantKind.INT4_G32,
            23: KvQuantKind.INT8_G32,
        },
    )
    mkkv_page = decode_mkkv(mkkv_blob)
    raw_mk = b"mkkv manifest raw"
    base_mk_m = _make_canonical_manifest(
        blob=mkkv_blob,
        raw_bytes=raw_mk,
        shape=[4, 4, 2],
        dtype="mixed_v2",
        quantization="mixed_v2",
    )
    # Missing .raw when manifest declares checksum or content_hash
    with pytest.raises(MongrelKVSecurityError, match=r"\.raw sidecar"):
        verify_page_security(
            mkkv_blob,
            mkkv_page,
            PageSecurityPolicy(),
            manifest=base_mk_m,
            raw_sidecar_bytes=None,
        )
    # Non-bool enable_thinking="true" / 1 rejected
    for bad_et in ("true", 1, True):
        with pytest.raises(MongrelKVSecurityError, match="enable_thinking"):
            verify_page_security(
                mkkv_blob,
                mkkv_page,
                PageSecurityPolicy(),
                manifest={**base_mk_m, "enable_thinking": bad_et},
                raw_sidecar_bytes=raw_mk,
            )
    # Non-bool is_oscar_rv_folded="false" rejected (never coerced to True!)
    with pytest.raises(MongrelKVSecurityError, match="expected bool"):
        verify_page_security(
            mkkv_blob,
            mkkv_page,
            PageSecurityPolicy(),
            manifest={
                **base_mk_m,
                "base_fingerprint": {"is_oscar_rv_folded": "false"},
            },
            raw_sidecar_bytes=raw_mk,
        )
    # MKKV manifest quantization / dtype / shape cross-check
    for bad_m in (
        {**base_mk_m, "quantization": "int4_g32"},
        {**base_mk_m, "dtype": "bf16"},
        {**base_mk_m, "shape": [4, 99, 2]},
    ):
        with pytest.raises(MongrelKVSecurityError):
            verify_page_security(
                mkkv_blob,
                mkkv_page,
                PageSecurityPolicy(),
                manifest=bad_m,
                raw_sidecar_bytes=raw_mk,
            )
    # MHSP manifest family / n_pos / tmax / prefix_token_sha256 cross-check
    q_bytes_ok = q_good.encode(HybridRecurrentQuant.FP32)
    raw_q = b"qwen4 manifest raw"
    base_q_m = _make_canonical_manifest(
        blob=q_bytes_ok,
        raw_bytes=raw_q,
        representation_kind="qwen4_hybrid_state",
        model_fingerprint=q_good.envelope.model_fingerprint.hex(),
        tokenizer_fingerprint=q_good.envelope.tokenizer_fingerprint.hex(),
        layer_set=[0, 1],
        shape=[2, 16, 2],
        dtype="f16",
        quantization="fp32",
        position_contract="full_prefix_0",
        payload_reference="q_ple.mhsp",
    )
    for bad_hm in (
        {**base_q_m, "family": "cascade"},
        {**base_q_m, "n_pos": 99},
        {**base_q_m, "tmax": 999},
        {**base_q_m, "prefix_token_sha256": _fp32_bytes(99).hex()},
    ):
        with pytest.raises(MongrelKVSecurityError):
            verify_page_security(
                q_bytes_ok,
                q_good,
                PageSecurityPolicy(),
                manifest=bad_hm,
                raw_sidecar_bytes=raw_q,
            )


def test_p2_rust_manifest_hmac_golden_and_dot_manifest_fallback(tmp_path: Path):
    """Verify verify_manifest_hmac matches Mindfall Rust MemoryPageManifest::sign_hmac
    byte-for-byte, and verify <page_path>.manifest.json / <page_path>.raw discovery."""
    rust_signed_json = (
        '{"memory_id":42,"revision_id":1,"parent_id":null,"lineage_id":7,'
        '"principal_scope":[100,200],"policy_generation":3,'
        '"transaction_generation":9,"valid_from_ts":1700000000,'
        '"valid_to_ts":1800000000,'
        '"content_hash":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",'
        '"source_byte_ranges":[[0,12]],"tokenizer_fingerprint":"bolt-tok-v1",'
        '"token_ids":[1,2,3,4],"byte_token_map":[[0,0],[3,1]],'
        '"embedder_fingerprint":"none","representation_kind":"mongrel_kv",'
        '"model_fingerprint":"bolt-e4b-v1","adapter_fingerprint":null,'
        '"layer_set":[5,11,17,23],"shape":[4,4,2],"dtype":"mixed_v2",'
        '"quantization":"mixed_v2","position_contract":"rope_delta",'
        '"payload_reference":"doc1.mkkv",'
        '"checksum":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",'
        '"manifest_hmac_hex":"4490e62d1234e7f69ac29ee90d171dcf352c6a9051b7de3ba25ccf621174f5d2"}'
    )
    manifest_obj = json.loads(rust_signed_json)
    verify_manifest_hmac(manifest_obj, b"mindfall-hmac-golden-key")
    with pytest.raises(MongrelKVSecurityError, match="HMAC"):
        verify_manifest_hmac(manifest_obj, b"wrong-key")

    # Sidecar fallback: <page_path>.manifest.json + <page_path>.raw
    layers_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=16, seed=91)
    blob = encode_mkkv_v1(
        scope="fa_5_11_17_23", quant=KvQuantKind.BF16, n_tokens=16, layers_kv=layers_kv
    )
    raw_bytes = b"fallback sidecar raw text"
    sys_sha = compute_sha256_hex(b"fallback sys")
    page_path = tmp_path / "entry.mkkv"
    page_path.write_bytes(blob)
    (tmp_path / "entry.mkkv.raw").write_bytes(raw_bytes)
    (tmp_path / "entry.mkkv.manifest.json").write_text(
        json.dumps(
            _make_canonical_manifest(
                blob=blob,
                raw_bytes=raw_bytes,
                layer_set=[5, 11, 17, 23],
                shape=[4, 16, 2],
                dtype="bf16",
                quantization="none",
                payload_reference="entry.mkkv",
                system_prompt_sha256=sys_sha,
            )
        ),
        encoding="utf-8",
    )

    vllm_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "expected_system_prompt_sha256": sys_sha,
            "require_manifest": True,
            "require_checksum": True,
        },
        block_size=16,
    )
    kv_cfg, _ = _make_bolt_hybrid_kv_cache_config(vllm_cfg, num_blocks=32)
    sched = _make_hybrid_scheduler(vllm_cfg, kv_cfg)
    req = create_request(num_tokens=20, max_tokens=1)
    req.kv_transfer_params = {"mongrel_kv_page": "entry.mkkv"}
    sched.add_request(req)


def test_round2_p0_sparse_kv_disables_full_cudagraph_and_ubatching_and_reuses_buf(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify Round 2 P0 #1:
    1) When has_sparse_kv_skips=True, dispatch_cg_and_sync_dp forces
       CUDAGraphMode.NONE and num_ubatches==1 (both dp_size=1 and dp_size=2),
       preventing FULL cudagraph replay from reading unshifted seq_lens against
       compacted SWA block tables.
    2) BlockTables.compute_group_seq_lens stays zero-alloc when inactive and
       reuses a persistent per-group buffer in-place across decode steps."""
    from types import SimpleNamespace

    from vllm.config import ParallelConfig
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu import dp_utils
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    class _FakeCudaGraphManager:
        def dispatch(
            self,
            num_reqs: int,
            num_tokens: int,
            uniform_token_count: int | None,
            num_active_loras: int = 0,
            max_query_len: int | None = None,
            num_ubatches: int = 1,
        ) -> BatchExecutionDescriptor:
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.FULL,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=num_active_loras,
                num_ubatches=num_ubatches,
            )

    from vllm.platforms import current_platform

    cg_mgr = _FakeCudaGraphManager()
    monkeypatch.setattr(current_platform, "device_count", lambda: 4)
    p_cfg = ParallelConfig(
        tensor_parallel_size=2,
        enable_dbo=True,
        dbo_schedule="all-reduce-overlap",
    )
    p_cfg_dp = ParallelConfig(data_parallel_size=2, enable_dbo=True)
    monkeypatch.setattr(dp_utils, "check_ubatch_thresholds", lambda *a, **kw: True)
    monkeypatch.setattr(dp_utils, "get_num_ubatches", lambda *a, **kw: 2)

    # Inactive sparse skips: FULL cudagraph (without ubatch) & ubatching (with
    # allow_ubatching=True) remain completely unchanged (zero overhead).
    desc_full, _ = dp_utils.dispatch_cg_and_sync_dp(
        cg_mgr,  # type: ignore[arg-type]
        num_reqs=2,
        num_tokens=2,
        uniform_token_count=1,
        dp_size=1,
        dp_rank=0,
        need_eager=False,
        allow_ubatching=False,
    )
    assert desc_full.cg_mode == CUDAGraphMode.FULL
    assert desc_full.num_ubatches == 1

    desc_ub, _ = dp_utils.dispatch_cg_and_sync_dp(
        cg_mgr,  # type: ignore[arg-type]
        num_reqs=2,
        num_tokens=8,
        uniform_token_count=None,
        dp_size=1,
        dp_rank=0,
        need_eager=False,
        parallel_config=p_cfg,
        allow_ubatching=True,
    )
    assert desc_ub.num_ubatches == 2

    # Active sparse skips (model_runner passes need_eager=True, allow_ubatching=False):
    # strictly forces CUDAGraphMode.NONE and num_ubatches == 1.
    desc_sparse, _ = dp_utils.dispatch_cg_and_sync_dp(
        cg_mgr,  # type: ignore[arg-type]
        num_reqs=2,
        num_tokens=8,
        uniform_token_count=1,
        dp_size=1,
        dp_rank=0,
        need_eager=True,
        parallel_config=p_cfg,
        allow_ubatching=False,
    )
    assert desc_sparse.cg_mode == CUDAGraphMode.NONE
    assert desc_sparse.num_ubatches == 1

    # Multi-DP (dp_size=2): rank 0 has sparse skips (eager + no ubatch), rank 1
    # wants FULL cudagraph + ubatching -> both ranks agree on NONE + 1 ubatch.
    class _FakeDPGroup:
        dead_dp_ranks: set[int] = set()

        def cpu_all_reduce_(self, tensor: torch.Tensor) -> None:
            # Inject rank 1's FULL + allow_ubatching=1 vote alongside rank 0.
            tensor[0, 1] = 8
            tensor[1, 1] = CUDAGraphMode.FULL.value
            tensor[2, 1] = 1
            tensor[3, 1] = 1
            tensor[4, 1] = 1
            tensor[5, 1] = 2
            tensor[6, 1] = 0

    monkeypatch.setattr(dp_utils, "should_skip_dp_coordination", lambda: False)
    monkeypatch.setattr(dp_utils, "get_dp_group", lambda: _FakeDPGroup())
    desc_dp, sync_dp = dp_utils.dispatch_cg_and_sync_dp(
        cg_mgr,  # type: ignore[arg-type]
        num_reqs=2,
        num_tokens=8,
        uniform_token_count=1,
        dp_size=2,
        dp_rank=0,
        need_eager=True,
        parallel_config=p_cfg_dp,
        allow_ubatching=False,
    )
    assert desc_dp.cg_mode == CUDAGraphMode.NONE
    assert desc_dp.num_ubatches == 1
    assert sync_dp is not None and sync_dp.eager is True

    # BlockTables.compute_group_seq_lens: zero-alloc when inactive; persistent
    # static buffer reused in-place across decode steps when active.
    bt = object.__new__(BlockTables)
    bt.num_kv_cache_groups = 2
    bt.max_num_reqs = 4
    bt.kv_pos_skip = SimpleNamespace(np=np.zeros((2, 4), dtype=np.int32))
    bt.has_sparse_kv_skips = False
    bt._kv_pos_skip_dirty = False
    bt._group_seq_lens_buf = None

    idx = np.array([0, 1], dtype=np.intp)
    seq1 = torch.tensor([68, 20], dtype=torch.int32)
    assert bt.compute_group_seq_lens(idx, seq1, seq1, 2) is None
    assert bt._group_seq_lens_buf is None

    bt.set_kv_pos_skip(0, {1: 64})
    assert bt.has_sparse_kv_skips is True
    out1 = bt.compute_group_seq_lens(idx, seq1, seq1, 2)
    assert out1 is not None and list(out1.keys()) == [1]
    assert out1[1][0].tolist() == [4, 20]
    assert out1[1][2] == 20
    ptr1 = out1[1][0].data_ptr()

    seq2 = torch.tensor([69, 21], dtype=torch.int32)
    out2 = bt.compute_group_seq_lens(idx, seq2, seq2, 2)
    assert out2 is not None
    assert out2[1][0].tolist() == [5, 21]
    assert out2[1][0].data_ptr() == ptr1

    # Clearing skip disables sparse path cleanly.
    bt.set_kv_pos_skip(0, None)
    assert bt.has_sparse_kv_skips is False
    assert bt.compute_group_seq_lens(idx, seq2, seq2, 2) is None


def test_round2_p1_stale_req_kv_pos_skip_cleared_after_oom_and_clear(tmp_path: Path):
    """If allocate_slots records _req_kv_pos_skip and returns None (OOM, no free),
    clearing request.sparse_kv_group_skips on a subsequent step MUST clear the
    stale entry from every SingleTypeKVCacheManager."""
    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    # Only 6 total blocks: enough for 1 request at 36 tokens, too small for 400.
    kv_cfg, _ = _make_bolt_hybrid_kv_cache_config(cfg, num_blocks=6)
    sched = _make_hybrid_scheduler(cfg, kv_cfg)
    kv_mgr = sched.kv_cache_manager
    swa_mgr = kv_mgr.coordinator.single_type_managers[1]

    req = create_request(num_tokens=40, max_tokens=1)
    req.sparse_kv_group_skips = {1: 32}

    # Trigger OOM (requesting 400 tokens > 6 blocks) -> returns None without free().
    oom_blocks = kv_mgr.allocate_slots(req, num_new_tokens=400)
    assert oom_blocks is None
    assert swa_mgr._req_kv_pos_skip.get(req.request_id) == 32

    # Subsequent retry clears sparse_kv_group_skips (e.g. skip_reading_external_kv
    # or deferred_error). Both get_request_remaining_blocks and allocate_slots
    # must clear the stale skip and allocate full uncompacted SWA blocks.
    req.sparse_kv_group_skips = None
    rem = kv_mgr.get_request_remaining_blocks(req)
    assert req.request_id not in swa_mgr._req_kv_pos_skip
    assert rem >= 2

    blocks = kv_mgr.allocate_slots(req, num_new_tokens=40)
    assert blocks is not None
    assert req.request_id not in swa_mgr._req_kv_pos_skip
    # SWA block_size=32 -> 40 uncompacted tokens need ceil(40/32) = 2 SWA blocks
    # (with stale skip=32 it would have allocated only ceil(8/32) = 1!).
    assert len(blocks.get_block_ids()[1]) == 2
    kv_mgr.free(req)


def test_round2_p1_deferred_error_not_bypassed_on_partial_tail(tmp_path: Path):
    """When num_computed_tokens != pos_offset and the local prefix hit has a
    non-zero partial_tail >= 1, get_num_new_matched_tokens must return
    ext_tokens > partial_tail so scheduler.py does not silently drop the
    deferred_error load task."""
    layers_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=16, seed=107)
    blob = encode_mkkv_v1(
        scope="fa_5_11_17_23", quant=KvQuantKind.BF16, n_tokens=16, layers_kv=layers_kv
    )
    (tmp_path / "tail.mkkv").write_bytes(blob)

    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        kv_load_failure_policy="fail",
        block_size=16,
    )
    kv_cfg, kv_caches = _make_bolt_hybrid_kv_cache_config(cfg, num_blocks=48)
    sched = _make_hybrid_scheduler(cfg, kv_cfg)
    assert isinstance(sched.connector, MongrelKVConnector)
    worker = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    # Global block_size=16, SWA block_size=32 -> pos_offset=32 is aligned to both.
    req = create_request(num_tokens=60, max_tokens=1)
    req.kv_transfer_params = {"mongrel_kv_page": "tail.mkkv", "pos_offset": 32}
    sched.connector.on_new_request(req)

    # Simulate partial local hit: 23 local tokens => block_aligned_local=16,
    # partial_tail=7 (< block_size=16). Previously returning (1, False) caused
    # scheduler.py (`if partial_tail and ext_tokens > partial_tail`) to drop the
    # external hit to 0 and silently skip the error!
    partial_tail = 7
    block_aligned_local = 16
    ext_tokens, load_async = sched.connector.get_num_new_matched_tokens(
        req, block_aligned_local
    )
    assert load_async is False
    assert ext_tokens is not None and ext_tokens > partial_tail
    assert req.sparse_kv_group_skips is None

    # Verify update_state_after_alloc -> worker fails ONLY this request cleanly.
    blocks = sched.kv_cache_manager.allocate_slots(
        req,
        num_new_tokens=1,
        num_external_computed_tokens=ext_tokens,
    )
    assert blocks is not None
    sched.connector.update_state_after_alloc(req, blocks, ext_tokens)
    task = sched.connector._pending_loads[req.request_id]
    assert task.forced_error is not None and "pos_offset" in task.forced_error

    worker.bind_connector_metadata(MongrelKVConnectorMetadata(loads=[task]))
    worker.start_load_kv(_make_dummy_forward_context())
    xfer = worker.get_transfer_results(set())
    worker.clear_connector_metadata()
    assert req.request_id in xfer.failed_sync_recving
    sched.kv_cache_manager.free(req)


def test_round2_p1_unaligned_swa_pos_offset_rejected_and_partial_boundary_safe(
    tmp_path: Path,
):
    """Verify:
    1) pos_offset not aligned to an unpopulated SWA group's block_size (e.g.
       pos_offset=16, hash_block_size=16, swa_block_size=32) fails closed in
       _prepare_request_plan / add_request.
    2) Defense-in-depth: _stage_unpopulated_swa_zero_blocks preserves slots
       [0, start_token % swa_block_size) on a partial boundary SWA block while
       zeroing [start_token % swa_block_size :] and all subsequent blocks."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector import (
        MongrelKVLoadTask,
    )

    layers_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=16, seed=109)
    blob = encode_mkkv_v1(
        scope="fa_5_11_17_23", quant=KvQuantKind.BF16, n_tokens=16, layers_kv=layers_kv
    )
    (tmp_path / "swa_align.mkkv").write_bytes(blob)

    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    kv_cfg, kv_caches = _make_bolt_hybrid_kv_cache_config(
        cfg, num_blocks=32, dtype=torch.float32
    )
    sched = _make_hybrid_scheduler(cfg, kv_cfg)
    worker = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    # 1) pos_offset=16 aligns to hash_block_size=16, NOT swa_block_size=32 -> reject!
    req_unaligned = create_request(num_tokens=40, max_tokens=1)
    req_unaligned.kv_transfer_params = {
        "mongrel_kv_page": "swa_align.mkkv",
        "pos_offset": 16,
    }
    with pytest.raises(MongrelKVCodecError, match="unpopulated SWA group"):
        sched.add_request(req_unaligned)

    # 2) Direct defense-in-depth check on _stage_unpopulated_swa_zero_blocks:
    #    start_token=10 inside SWA block_size=32 (blocks [1, 2]) must preserve
    #    [0..10) in block 1 and strictly zero [10..32) in block 1 + all of block 2.
    swa_cache = kv_caches["model.layers.0.self_attn.attn"]
    swa_cache[1].fill_(7.25)
    swa_cache[2].fill_(9.5)

    task = MongrelKVLoadTask(
        req_id="req-boundary",
        start_token=10,
        num_tokens=16,
        block_ids_by_group=((1, 2), (1, 2)),
        pages=(),
        loaded_group_ids=(0,),
        tenant_id="",
        unpopulated_swa_group_ids=(1,),
    )
    worker.bind_connector_metadata(MongrelKVConnectorMetadata(loads=[task]))
    worker.start_load_kv(_make_dummy_forward_context())
    worker.clear_connector_metadata()

    assert torch.all(swa_cache[1, :, :10, :] == 7.25)
    assert torch.all(swa_cache[1, :, 10:, :] == 0.0)
    assert torch.all(swa_cache[2] == 0.0)


# ---------------------------------------------------------------------------
# 12. Canonical MongrelKV conformance, extraction/capture, real Qwen4Exp QSA
#     indexer, Nemotron-H MoE CHSP, dynamic discovery, and security hardening
# ---------------------------------------------------------------------------


def _locate_conformance_dir() -> Path | None:
    env_dir = os.environ.get("MONGRELKV_CONFORMANCE_DIR")
    if env_dir:
        p = Path(env_dir)
        if (p / "vectors.json").is_file():
            return p
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "mongrelkv" / "conformance"
        if (cand / "vectors.json").is_file():
            return cand
    return None


def test_official_mongrelkv_conformance_suite():
    """Verify bit-for-bit parity with canonical MongrelKV conformance vectors:
    built-in numeric/salt/HMAC vectors always execute, and all 11 positive,
    33 negative, 3 RoPE, bound-bundle, and 8 negative-security fixtures execute
    whenever the conformance directory is available."""
    # Always-on canonical numeric parity: direct FP32 division Q8_0 boundary
    boundary_f32 = np.zeros((1, 1, 32), dtype=np.float32)
    boundary_f32[0, 0, 0] = np.float32(169.912109375)
    boundary_f32[0, 0, 1] = np.float32(2.0068359375)
    boundary_f32[0, 0, 2] = np.float32(-2.0068359375)
    q8_bytes = encode_hybrid_kv_tensor(boundary_f32, HybridKvType.Q8_0)
    assert (
        q8_bytes.hex()
        == "5a3d7f02fe0000000000000000000000000000000000000000000000000000000000"
    )

    # Always-on canonical SECURITY.md §5 cache_salt golden digest
    salt = compute_prefix_cache_isolation_salt(
        "tenant-alpha",
        [
            "99fa206f7fbf42d3295463ea38b1cf5718bf473bd01eb88b2a16c18ae519b746",
            "0101010101010101010101010101010101010101010101010101010101010101",
        ],
        system_prompt_sha256=(
            "e72ee908c9e5a8f5a3f9ff0aa8f17df2d9a840a401d5358cf93d97c440b5ac1b"
        ),
        base_fingerprint=(
            "19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420"
        ),
        pos_offset=128,
    )
    assert salt == (
        "mongrelkv:c4a4c0bd7c72bfb93c9de369c2dfae91d44f57a085fcec3b58ab686396794ed6"
    )
    assert escape_standard_cache_salt(None) is None
    assert escape_standard_cache_salt("plain-salt") == "plain-salt"
    assert (
        escape_standard_cache_salt("mongrelkv:spoofed")
        == STANDARD_SALT_ESCAPE_PREFIX + "mongrelkv:spoofed"
    )

    conf_dir = _locate_conformance_dir()
    if conf_dir is None:
        return

    vectors = json.loads((conf_dir / "vectors.json").read_text(encoding="utf-8"))

    # 1) All 11 positive binary vectors
    pos_list = vectors["positive"]
    assert len(pos_list) == 11
    for vec in pos_list:
        raw = (conf_dir / vec["path"]).read_bytes()
        assert compute_sha256_hex(raw) == vec["sha256"], vec["id"]
        if "crc32" in vec:
            assert compute_crc32(raw) == vec["crc32"], vec["id"]
        page = decode_any_page(raw, strict_bolt_geometry=False, validate_numeric=True)
        fmt = vec["format"]
        if fmt == "MKKV":
            assert isinstance(page, MkkvPage)
            assert page.version == vec["version"]
            assert page.n_tokens == vec["n_tokens"]
            assert list(page.layer_ids) == vec["layer_ids"]
            # Check exact dequantized FP32 digest + first8
            h = hashlib.sha256()
            first8: list[float] | None = None
            for layer in page.layers:
                k_f32, v_f32 = page.dequantize_layer(layer)
                if first8 is None:
                    first8 = [float(x) for x in k_f32.reshape(-1)[:8]]
                h.update(np.ascontiguousarray(k_f32, dtype="<f4").tobytes())
                h.update(np.ascontiguousarray(v_f32, dtype="<f4").tobytes())
            assert h.hexdigest() == vec["dequant_f32_le_sha256"], vec["id"]
            assert first8 == vec["dequant_f32_first8"], vec["id"]
        elif fmt == "MHSP":
            assert isinstance(page, Qwen4StatePage)
            assert page.envelope.version == vec["version"]
            re_encoded = page.encode(page.recurrent_quant)
            if page.recurrent_quant is HybridRecurrentQuant.FP32:
                assert re_encoded == raw, vec["id"]
            else:
                assert decode_mhsp(re_encoded).header == page.header
        elif fmt == "CHSP":
            assert isinstance(page, CascadeStatePage)
            assert page.envelope.version == vec["version"]
            re_encoded = page.encode(page.recurrent_quant)
            if page.recurrent_quant is HybridRecurrentQuant.FP32:
                assert re_encoded == raw, vec["id"]
            else:
                assert decode_chsp(re_encoded).header == page.header
        else:
            pytest.fail(f"Unexpected conformance format: {fmt}")

    # 2) All 33 negative binary vectors fail closed
    neg_list = vectors["negative"]
    assert len(neg_list) == 33
    for vec in neg_list:
        raw = (conf_dir / vec["path"]).read_bytes()
        with pytest.raises((MongrelKVCodecError, MongrelKVSecurityError)):
            decode_any_page(raw, strict_bolt_geometry=False, validate_numeric=True)

    # 3) All 3 RoPE vectors
    for vec in vectors["rope"]:
        inp = np.frombuffer(
            (conf_dir / vec["input_f32_path"]).read_bytes(), dtype="<f4"
        ).reshape(vec["n_vectors"], 1, vec["head_dim"])
        exp = np.frombuffer(
            (conf_dir / vec["expected_f32_path"]).read_bytes(), dtype="<f4"
        ).reshape(vec["n_vectors"], 1, vec["head_dim"])
        got = rebase_rope_keys_f32(
            inp,
            delta_pos=vec["delta_pos"],
            rope_dim=vec["rope_dim"],
            rope_base=vec["rope_base"],
            rope_style=vec["style"],
            freq_scale=vec["freq_scale"],
        )
        assert float(np.max(np.abs(got - exp))) <= float(vec["max_abs_tol"]), vec["id"]
        for lo, hi in vec["unrotated_exact_ranges"]:
            assert np.array_equal(got[:, :, lo:hi], inp[:, :, lo:hi]), vec["id"]

    # 4) Security HMAC golden (both compact and pretty/reordered JSON)
    hg = vectors["security"]["hmac_golden"]
    hkey = hg["hmac_key_utf8"].encode("utf-8")
    for m_key in ("manifest_path", "pretty_manifest_path"):
        m_obj = parse_strict_json_object(
            (conf_dir / hg[m_key]).read_bytes(), label=m_key
        )
        verify_manifest_hmac(m_obj, hkey)

    # 5) Bound bundle verification
    bb = vectors["security"]["bound_bundle"]
    b_blob = (conf_dir / bb["page_path"]).read_bytes()
    b_raw = (conf_dir / bb["raw_path"]).read_bytes()
    b_man = parse_strict_json_object(
        (conf_dir / bb["manifest_path"]).read_bytes(), label="bound_bundle"
    )
    b_page = decode_any_page(b_blob)
    assert compute_sha256_hex(b_blob) == bb["expected_page_sha256"]
    assert compute_sha256_hex(b_raw) == bb["expected_raw_sha256"]
    assert (
        compute_combined_page_checksum(b_raw, b_blob)
        == bb["expected_combined_checksum"]
    )
    assert format_crc32_hex(compute_crc32(b_blob)) == bb["expected_crc32_hex"]
    b_policy = PageSecurityPolicy(
        expected_system_prompt_sha256=bb["expected_system_prompt_sha256"],
        expected_base_fingerprint=bb["expected_vo_basis_sha256"],
        expected_is_oscar_rv_folded=bb["expected_is_oscar_rv_folded"],
        manifest_hmac_key=bb["hmac_key_utf8"].encode("utf-8"),
        require_system_prompt_sha256=True,
        require_base_fingerprint=True,
        require_checksum=True,
    )
    verify_page_security(
        b_blob, b_page, b_policy, manifest=b_man, raw_sidecar_bytes=b_raw
    )

    # 6) All 8 negative security vectors fail closed
    neg_sec = vectors["negative_security"]
    assert len(neg_sec) == 8
    for ns in neg_sec:
        nid = ns["id"]
        if nid == "corrupt_crc32":
            blob = (conf_dir / ns["page_path"]).read_bytes()
            with pytest.raises(MongrelKVSecurityError):
                verify_crc32(blob, ns["expected_crc32_hex"])
        elif nid == "wrong_hmac_key":
            m_obj = parse_strict_json_object(
                (conf_dir / ns["manifest_path"]).read_bytes(), label=nid
            )
            with pytest.raises(MongrelKVSecurityError, match="HMAC"):
                verify_manifest_hmac(m_obj, ns["wrong_hmac_key_utf8"].encode("utf-8"))
        elif nid == "system_prompt_sha256_mismatch":
            blob = (conf_dir / ns["page_path"]).read_bytes()
            raw = (conf_dir / ns["raw_path"]).read_bytes()
            m_obj = parse_strict_json_object(
                (conf_dir / ns["manifest_path"]).read_bytes(), label=nid
            )
            with pytest.raises(MongrelKVSecurityError, match="system_prompt_sha256"):
                verify_page_security(
                    blob,
                    decode_any_page(blob),
                    PageSecurityPolicy(
                        expected_system_prompt_sha256=ns["wrong_system_prompt_sha256"]
                    ),
                    manifest=m_obj,
                    raw_sidecar_bytes=raw,
                )
        elif nid == "base_fingerprint_mismatch":
            blob = (conf_dir / ns["page_path"]).read_bytes()
            raw = (conf_dir / ns["raw_path"]).read_bytes()
            m_obj = parse_strict_json_object(
                (conf_dir / ns["manifest_path"]).read_bytes(), label=nid
            )
            with pytest.raises(MongrelKVSecurityError, match="base_fingerprint"):
                verify_page_security(
                    blob,
                    decode_any_page(blob),
                    PageSecurityPolicy(
                        expected_base_fingerprint=ns["wrong_vo_basis_sha256"]
                    ),
                    manifest=m_obj,
                    raw_sidecar_bytes=raw,
                )
        elif nid == "manifest_less_provenance_bypass":
            blob = (conf_dir / ns["page_path"]).read_bytes()
            with pytest.raises(MongrelKVSecurityError):
                verify_page_security(
                    blob,
                    decode_any_page(blob),
                    PageSecurityPolicy(
                        expected_system_prompt_sha256=ns[
                            "expected_system_prompt_sha256"
                        ],
                        expected_base_fingerprint=ns["expected_vo_basis_sha256"],
                    ),
                    manifest=None,
                    request_system_prompt_sha256=ns["expected_system_prompt_sha256"],
                    request_base_fingerprint=ns["expected_vo_basis_sha256"],
                )
        elif nid == "unbound_hmac_manifest":
            blob = (conf_dir / ns["page_path"]).read_bytes()
            raw = (conf_dir / ns["raw_path"]).read_bytes()
            m_obj = parse_strict_json_object(
                (conf_dir / ns["manifest_path"]).read_bytes(), label=nid
            )
            with pytest.raises(MongrelKVSecurityError):
                verify_page_security(
                    blob,
                    decode_any_page(blob),
                    PageSecurityPolicy(
                        manifest_hmac_key=ns["hmac_key_utf8"].encode("utf-8")
                    ),
                    manifest=m_obj,
                    raw_sidecar_bytes=raw,
                )
        elif nid == "unknown_field_manifest":
            m_obj = parse_strict_json_object(
                (conf_dir / ns["manifest_path"]).read_bytes(), label=nid
            )
            with pytest.raises(MongrelKVSecurityError, match="unknown"):
                validate_closed_manifest_schema(m_obj)
        elif nid == "duplicate_key_manifest":
            with pytest.raises(MongrelKVSecurityError, match="Duplicate JSON"):
                parse_strict_json_object(
                    (conf_dir / ns["manifest_path"]).read_bytes(), label=nid
                )
        else:
            pytest.fail(f"Unhandled negative_security vector: {nid}")


def test_dynamic_non_bolt_model_discovery_and_fa_plus_22_scope(tmp_path: Path):
    """Verify connector dynamically discovers RoPE/layers from non-Bolt hf_configs
    without hardcoded Bolt assumptions, and supports fa_plus_22 mixed head_dim."""
    from types import SimpleNamespace

    # 1) Non-Bolt Llama-like model (neox RoPE, rope_dim=128, rope_base=500000.0)
    llama_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    llama_hf = SimpleNamespace(
        model_type="llama",
        num_hidden_layers=4,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=128,
        rope_theta=500_000.0,
        partial_rotary_factor=1.0,
    )
    llama_cfg.model_config.hf_config = llama_hf
    llama_cfg.model_config.hf_text_config = llama_hf
    a_spec = AttentionSpec(
        block_size=16, num_kv_heads=4, head_size=128, dtype=torch.float32
    )
    llama_kv_cfg, llama_caches = allocate_kv_caches(
        llama_cfg,
        [
            make_kv_cache_group(
                [f"model.layers.{i}.self_attn.attn" for i in range(4)],
                a_spec,
                manager_cls=FullAttentionManager,
            )
        ],
        num_blocks=32,
        device="cpu",
    )
    llama_worker = MongrelKVConnector(llama_cfg, KVConnectorRole.WORKER, llama_kv_cfg)
    llama_worker.register_kv_caches(llama_caches)
    summary = llama_worker.discovered_architecture_summary()
    assert summary["default_rope_style"] == "neox"
    assert summary["default_rope_dim"] == 128
    assert summary["default_rope_base"] == 500_000.0
    assert summary["full_attention_layers"] == [0, 1, 2, 3]
    assert summary["swa_attention_layers"] == []

    # 2) Pure-NoPE Nemotron-H config dynamically discovers rope_style='none'
    nemo_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    nemo_hf = SimpleNamespace(
        model_type="nemotron_h",
        hybrid_override_pattern="MEM*E",
        num_hidden_layers=5,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        partial_rotary_factor=0.0,
        mamba_num_heads=4,
        mamba_head_dim=8,
        ssm_state_size=8,
        conv_kernel=3,
        n_groups=1,
    )
    nemo_cfg.model_config.hf_config = nemo_hf
    nemo_cfg.model_config.hf_text_config = nemo_hf
    m_spec = MambaSpec(
        block_size=16,
        shapes=((2, 48), (4, 8, 8)),
        dtypes=(torch.float32, torch.float32),
        mamba_type=MambaAttentionBackendEnum.MAMBA2,
    )
    n_attn_spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.float32
    )
    mp = max(m_spec.page_size_bytes, n_attn_spec.page_size_bytes)
    nemo_kv_cfg, _ = allocate_kv_caches(
        nemo_cfg,
        [
            make_kv_cache_group(
                ["model.layers.0.mixer", "model.layers.2.mixer"],
                replace(m_spec, page_size_padded=mp),
                manager_config=MambaManager.config(enable_prefix_caching=True),
            ),
            make_kv_cache_group(
                ["model.layers.3.self_attn"],
                replace(n_attn_spec, page_size_padded=mp),
                manager_cls=FullAttentionManager,
            ),
        ],
        num_blocks=16,
        device="cpu",
    )
    nemo_conn = MongrelKVConnector(nemo_cfg, KVConnectorRole.SCHEDULER, nemo_kv_cfg)
    nsum = nemo_conn.discovered_architecture_summary()
    assert nsum["default_rope_style"] == "none"
    assert nsum["default_rope_dim"] == 0
    assert nsum["mamba_or_gdn_layers"] == [0, 2]
    assert nsum["full_attention_layers"] == [3]

    # 3) Bolt fa_plus_22 scope (mixed global head_dim=512 + local layer 22 head_dim=256)
    kv_p22 = _make_bolt_synthetic_kv(scope="fa_plus_22", n_tokens=8, seed=31)
    blob_p22 = encode_mkkv_v2(
        scope="fa_plus_22",
        n_tokens=8,
        layers_kv=kv_p22,
        layer_quants={
            5: KvQuantKind.INT4_G32,
            11: KvQuantKind.INT4_G32,
            17: KvQuantKind.INT4_G32,
            22: KvQuantKind.INT4_G32,
            23: KvQuantKind.INT8_G32,
        },
    )
    dec_p22 = decode_mkkv(blob_p22)
    assert dec_p22.has_local_layers is True
    assert dec_p22.layer_ids == (5, 11, 17, 22, 23)
    assert [la.head_dim for la in dec_p22.layers] == [512, 512, 512, 256, 512]


def test_bolt_mkkv_v2_extract_capture_and_reinject_roundtrip(tmp_path: Path):
    """End-to-end Bolt MKKV v2 capture (wait_for_save -> disk + manifest + HMAC
    + page_store handle) and re-injection into a clean KV cache."""
    cap_dir = tmp_path / "captured"
    cap_dir.mkdir()
    hmac_key = b"bolt-capture-hmac-key-32bytes!!!"
    sys_sha = compute_sha256_hex(b"Bolt capture system prompt")
    bfp_hex = compute_sha256_hex(b"bolt-capture-vo-basis")
    n_tokens = 16

    extra_cfg = {
        "allowed_page_dirs": [str(cap_dir)],
        "allowed_capture_dirs": [str(cap_dir)],
        "expected_model_fingerprint": "bolt-e4b-cap",
        "expected_tokenizer_fingerprint": "bolt-tok-cap",
        "expected_system_prompt_sha256": sys_sha,
        "expected_base_fingerprint": bfp_hex,
        "expected_is_oscar_rv_folded": False,
        "manifest_hmac_key_hex": hmac_key.hex(),
        "require_manifest": True,
        "require_system_prompt_sha256": True,
        "require_base_fingerprint": True,
        "require_checksum": True,
    }
    vllm_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config=extra_cfg, block_size=16
    )
    kv_cfg, src_caches = _make_bolt_hybrid_kv_cache_config(
        vllm_cfg, num_blocks=32, dtype=torch.float32
    )
    sched = _make_hybrid_scheduler(vllm_cfg, kv_cfg)
    assert isinstance(sched.connector, MongrelKVConnector)
    worker = MongrelKVConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(src_caches)

    # Request schedules normal prefill with mongrel_kv_capture attached
    req_cap = create_request(num_tokens=n_tokens, max_tokens=1)
    req_cap.kv_transfer_params = {
        "tenant_id": "tenant_cap",
        "mongrel_kv_capture": {
            "format": "mkkv",
            "scope": "fa_5_11_17_23",
            "version": 2,
            "layer_quants": {
                5: "int4_g32",
                11: "int4_g32",
                17: "int4_g32",
                23: "int8_g32",
            },
            "handle": "cap_bolt_1",
            "output_path": "sub/doc_cap.mkkv",
            "write_manifest": True,
            "raw_source_bytes": "Captured Bolt evidence text",
            "system_prompt_sha256": sys_sha,
            "base_fingerprint": {
                "schema": "mindfall.base_vo_fingerprint.v2",
                "vo_basis_sha256": bfp_hex,
                "is_oscar_rv_folded": False,
            },
        },
    }
    sched.add_request(req_cap)
    sched_out = sched.schedule()
    assert isinstance(sched_out.kv_connector_metadata, MongrelKVConnectorMetadata)
    assert len(sched_out.kv_connector_metadata.captures) == 1

    # Simulate model forward writing known K/V into the allocated global block
    src_global_blk = sched_out.scheduled_new_reqs[0].block_ids[0][0]
    syn_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=n_tokens, seed=61)
    for lid, (k_arr, v_arr) in syn_kv.items():
        cache = src_caches[f"model.layers.{lid}.self_attn.attn"]
        kv_cat = np.concatenate([k_arr, v_arr], axis=-1)  # [T, H, 2D]
        cache[src_global_blk] = torch.from_numpy(
            np.ascontiguousarray(kv_cat.transpose(1, 0, 2))
        )

    # Execute capture inside wait_for_save()
    worker.bind_connector_metadata(sched_out.kv_connector_metadata)
    worker.wait_for_save()
    xfer = worker.get_transfer_results(set())
    worker.clear_connector_metadata()
    assert xfer.finished_sending == set()
    assert xfer.failed_sync_recving == set()
    assert worker.get_captured_result(req_cap.request_id) is not None

    # Verify disk artifacts (.mkkv, .manifest.json, .raw) + HMAC + page_store handle
    saved_blob = (cap_dir / "sub" / "doc_cap.mkkv").read_bytes()
    assert (cap_dir / "sub" / "doc_cap.manifest.json").is_file()
    assert (cap_dir / "sub" / "doc_cap.raw").read_bytes() == (
        b"Captured Bolt evidence text"
    )
    stored = worker.page_store.get("tenant_cap", "cap_bolt_1")
    assert stored is not None and stored.blob == saved_blob
    decoded_cap = decode_mkkv(saved_blob)
    assert decoded_cap.version == 2
    assert decoded_cap.layer_ids == (5, 11, 17, 23)
    assert [la.quant for la in decoded_cap.layers] == [
        KvQuantKind.INT4_G32,
        KvQuantKind.INT4_G32,
        KvQuantKind.INT4_G32,
        KvQuantKind.INT8_G32,
    ]

    # Re-inject the captured page + manifest + HMAC into a brand-new KV cache!
    kv_cfg2, dst_caches = _make_bolt_hybrid_kv_cache_config(
        vllm_cfg, num_blocks=32, dtype=torch.float32
    )
    sched2 = _make_hybrid_scheduler(vllm_cfg, kv_cfg2)
    worker2 = MongrelKVConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg2)
    worker2.register_kv_caches(dst_caches)

    req_load = create_request(num_tokens=n_tokens + 4, max_tokens=1)
    req_load.kv_transfer_params = {
        "mongrel_kv_page": "sub/doc_cap.mkkv",
        "tenant_id": "tenant_cap",
        "system_prompt_sha256": sys_sha,
        "base_fingerprint": bfp_hex,
    }
    sched2.add_request(req_load)
    sched_out2 = sched2.schedule()
    worker2.bind_connector_metadata(sched_out2.kv_connector_metadata)
    worker2.start_load_kv(_make_dummy_forward_context())
    xfer2 = worker2.get_transfer_results(set())
    worker2.clear_connector_metadata()
    assert xfer2.failed_sync_recving == set()

    dst_blk = sched_out2.scheduled_new_reqs[0].block_ids[0][0]
    for la in decoded_cap.layers:
        k_ref, v_ref = decoded_cap.dequantize_layer(la)
        dst = dst_caches[f"model.layers.{la.layer_id}.self_attn.attn"]
        assert torch.equal(
            dst[dst_blk, :, :, :512].transpose(0, 1), torch.from_numpy(k_ref)
        )
        assert torch.equal(
            dst[dst_blk, :, :, 512:].transpose(0, 1), torch.from_numpy(v_ref)
        )

    # Disk capture MUST fail closed when allowed_capture_dirs is unset
    no_cap_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(cap_dir)]},
        block_size=16,
    )
    sched_nocap = _make_hybrid_scheduler(no_cap_cfg, kv_cfg)
    req_badcap = create_request(num_tokens=16, max_tokens=1)
    req_badcap.kv_transfer_params = {
        "mongrel_kv_capture": {"format": "mkkv", "output_path": "evil.mkkv"}
    }
    with pytest.raises(MongrelKVSecurityError, match="allowed_capture_dirs"):
        sched_nocap.add_request(req_badcap)


@pytest.mark.parametrize("raw_mrope", [False, True])
@pytest.mark.parametrize(
    "comp_dtype",
    [torch.bfloat16]
    + ([torch.float8_e4m3fn] if hasattr(torch, "float8_e4m3fn") else []),
)
@pytest.mark.parametrize("conv_layout", ["SD", "DS"])
def test_qwen4_mhsp_full_qsa_indexer_raw_compressed_ple_extract_and_inject(
    tmp_path: Path,
    raw_mrope: bool,
    comp_dtype: torch.dtype,
    conv_layout: str,
):
    """Verify full Qwen4Exp 5-group hybrid hydration AND extraction:
    - QSA main attention KV (Q8_0, n_pos=72 > 64 ring wraparound)
    - QSARawKeyCache (CircularBufferManager, text-only & 3-axis int64 MRoPE tail)
    - QSACompressedKeyCache (MLAAttentionSpec INDEXER, bf16 & float8_e4m3fn)
    - GDN (MambaSpec GDN_ATTN with 6-state ReplaySSM ring zeroing on inject)
    - PLE (MambaSpec SHORT_CONV in SD & DS layouts)
    - End-to-end mongrel_kv_capture -> wait_for_save -> disk -> re-inject!"""
    n_pos = 72  # > 64 to exercise circular ring wraparound (p & 63 <-> p % capacity)
    idx_hd = 8
    idx_kpool = 4
    block_size = 16
    raw_capacity = 64  # circular ring capacity
    rope_off = ((idx_hd + 3) // 4) * 4
    raw_head_size = (rope_off + 12) if raw_mrope else idx_hd

    page = _make_qwen4_page(
        n_pos=n_pos,
        kv_type=HybridKvType.Q8_0,
        head_dim=64,
        gdn_nv=4,
        gdn_dk=8,
        gdn_dv=16,
        has_mtp=0,
    )
    # Upgrade page header to idx_hd=8, idx_kpool=4 with non-trivial ring & pooled keys
    hdr = replace(page.header, idx_hd=idx_hd, idx_kpool=idx_kpool)
    n_pool = n_pos // idx_kpool
    rng = np.random.default_rng(777)
    ring_arr = rng.normal(0.0, 0.25, size=(64, idx_hd)).astype(np.float32)
    pooled_arr = rng.normal(0.0, 0.25, size=(n_pool, idx_hd)).astype(np.float32)
    qsa_l = replace(
        page.layers[0],
        row=replace(page.layers[0].row, pool_stride=idx_kpool, n_pool=n_pool),
        indexer=Qwen4IndexerState(
            ring=ring_arr.reshape(-1),
            pooled_keys=pooled_arr.reshape(-1),
        ),
    )
    page = replace(page, header=hdr, layers=(qsa_l, page.layers[1]))
    v2_bytes = page.encode(HybridRecurrentQuant.INT8_G32)
    (tmp_path / "qwen4_full.mhsp").write_bytes(v2_bytes)

    ple_state_len = (hdr.ple_conv_k - 1) * hdr.ple_ngram
    ple_dim = hdr.hc * hdr.hidden
    gdn_conv_shape = (
        (hdr.gdn_dconv - 1, hdr.gdn_c)
        if conv_layout == "SD"
        else (hdr.gdn_c, hdr.gdn_dconv - 1)
    )
    ple_conv_shape = (
        (ple_state_len, ple_dim) if conv_layout == "SD" else (ple_dim, ple_state_len)
    )

    attn_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=hdr.n_kv_heads,
        head_size=hdr.head_dim,
        dtype=torch.float32,
    )
    raw_idx_spec = AttentionSpec(
        block_size=raw_capacity,
        num_kv_heads=1,
        head_size=raw_head_size,
        head_size_v=0,
        dtype=torch.bfloat16,
    )
    comp_idx_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=idx_hd,
        dtype=comp_dtype,
        tokens_per_state=idx_kpool,
        cache_role=SparseCacheRole.INDEXER,
    )
    # 6-state ReplaySSM GDN spec
    gdn_spec = MambaSpec(
        block_size=block_size,
        shapes=(
            gdn_conv_shape,
            (hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk),
            (hdr.gdn_nv, 4, hdr.gdn_dv),
            (hdr.gdn_nk, 4, hdr.gdn_dk),
            (hdr.gdn_nv, 4),
            (2,),
        ),
        dtypes=(
            torch.float32,
            torch.float32,
            torch.float32,
            torch.float32,
            torch.float32,
            torch.int32,
        ),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    ple_spec = MambaSpec(
        block_size=block_size,
        shapes=(ple_conv_shape,),
        dtypes=(torch.float32,),
        mamba_type=MambaAttentionBackendEnum.SHORT_CONV,
        tp_replicated=True,
    )
    max_p = max(
        attn_spec.page_size_bytes,
        raw_idx_spec.page_size_bytes,
        comp_idx_spec.page_size_bytes,
        gdn_spec.page_size_bytes,
        ple_spec.page_size_bytes,
    )

    cap_dir = tmp_path / "mhsp_cap"
    cap_dir.mkdir()
    vllm_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path), str(cap_dir)],
            "allowed_capture_dirs": [str(cap_dir)],
        },
        block_size=block_size,
    )

    def _build_5group_caches():
        groups = [
            make_kv_cache_group(
                ["model.layers.0.self_attn.attn"],
                replace(attn_spec, page_size_padded=max_p),
                manager_cls=FullAttentionManager,
            ),
            make_kv_cache_group(
                ["model.layers.0.self_attn.indexer.raw_k_cache"],
                replace(raw_idx_spec, page_size_padded=max_p),
                manager_cls=CircularBufferManager,
            ),
            make_kv_cache_group(
                ["model.layers.0.self_attn.indexer.compressed_k_cache"],
                replace(comp_idx_spec, page_size_padded=max_p),
                manager_cls=FullAttentionManager,
            ),
            make_kv_cache_group(
                ["model.layers.1.linear_attn"],
                replace(gdn_spec, page_size_padded=max_p),
                manager_config=MambaManager.config(enable_prefix_caching=True),
            ),
            make_kv_cache_group(
                ["model.layers.0.ple.short_conv"],
                replace(ple_spec, page_size_padded=max_p),
                manager_config=MambaManager.config(enable_prefix_caching=True),
            ),
        ]
        return allocate_kv_caches(vllm_cfg, groups, num_blocks=64, device="cpu")

    kv_cfg, kv_caches = _build_5group_caches()
    # Poison ReplaySSM ring & trackers to prove inject zeros them!
    gdn_views = gdn_spec.split_states(kv_caches["model.layers.1.linear_attn"])
    for st in gdn_views[2:]:
        st.fill_(7)

    sched = _make_hybrid_scheduler(vllm_cfg, kv_cfg)
    worker = MongrelKVConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    req = _create_request_with_tokens(
        page.tok_hist.tolist() + [90, 91, 92, 93], max_tokens=1, block_size=block_size
    )
    req.kv_transfer_params = {"mongrel_kv_page": "qwen4_full.mhsp"}
    sched.add_request(req)
    assert sched.connector.get_loaded_kv_cache_group_ids(req) == (0, 1, 2, 3, 4)

    sched_out = sched.schedule()
    worker.bind_connector_metadata(sched_out.kv_connector_metadata)
    worker.start_load_kv(_make_dummy_forward_context())
    xfer = worker.get_transfer_results(set())
    worker.clear_connector_metadata()
    assert xfer.failed_sync_recving == set()

    blk_ids = sched_out.scheduled_new_reqs[0].block_ids
    dec_ref = decode_mhsp(v2_bytes)

    # 1) Verify QSARawKeyCache circular ring + MRoPE [p, p, p] for p in [8..72)
    raw_blk = blk_ids[1][0]
    raw_cache = kv_caches["model.layers.0.self_attn.indexer.raw_k_cache"]
    for p in range(n_pos - 64, n_pos):
        slot = p % raw_capacity
        exp_k = torch.from_numpy(ring_arr[p & 63]).to(torch.bfloat16)
        assert torch.equal(raw_cache[raw_blk, 0, slot, :idx_hd], exp_k)
        if raw_mrope:
            packed = (
                raw_cache[raw_blk, 0, slot, rope_off:].contiguous().view(torch.int64)
            )
            assert packed.tolist() == [p, p, p]

    # 2) Verify QSACompressedKeyCache pooled keys (n_pool=18, num_states=4)
    comp_cache = kv_caches["model.layers.0.self_attn.indexer.compressed_k_cache"]
    comp_blocks = blk_ids[2]
    num_states = comp_idx_spec.num_states
    for b in range(n_pool):
        cb = comp_blocks[b // num_states]
        cs = b % num_states
        exp_p = torch.from_numpy(pooled_arr[b]).to(comp_dtype)
        assert torch.equal(comp_cache[cb, 0, cs, :].float(), exp_p.float())

    # 3) Verify GDN ReplaySSM ring & trackers were zeroed cleanly on inject
    #    (MambaManager stores state for end_token=n_pos at slot (n_pos-1)//block_size)
    gdn_blk = blk_ids[3][(n_pos - 1) // block_size]
    gdn_views_after = gdn_spec.split_states(kv_caches["model.layers.1.linear_attn"])
    for st in gdn_views_after[2:]:
        assert torch.all(st[gdn_blk] == 0)

    # 4) Extract back via direct worker.extract_mhsp_page() and verify full parity!
    extracted_blob = worker.extract_mhsp_page(
        tuple(tuple(x) for x in blk_ids),
        n_pos=n_pos,
        tmax=128,
        tok_hist=page.tok_hist,
        kv_type=HybridKvType.Q8_0,
        recurrent_quant=HybridRecurrentQuant.INT8_G32,
        model_fingerprint=page.envelope.model_fingerprint,
        tokenizer_fingerprint=page.envelope.tokenizer_fingerprint,
        adapter_fingerprint=page.envelope.adapter_fingerprint,
        hidden=hdr.hidden,
        vocab=hdr.vocab,
        hc=hdr.hc,
        ple_conv_k=hdr.ple_conv_k,
        ple_ngram=hdr.ple_ngram,
        idx_hd=idx_hd,
        idx_kpool=idx_kpool,
        gdn_nk=hdr.gdn_nk,
        gdn_nv=hdr.gdn_nv,
        gdn_dk=hdr.gdn_dk,
        gdn_dv=hdr.gdn_dv,
        gdn_dconv=hdr.gdn_dconv,
        last_h_nextn=page.last_h_nextn,
    )
    ext_dec = decode_mhsp(extracted_blob)
    assert ext_dec.envelope.n_pos == n_pos
    assert ext_dec.header == hdr
    assert np.array_equal(ext_dec.tok_hist, page.tok_hist)
    assert np.array_equal(ext_dec.ple_conv, dec_ref.ple_conv)
    assert ext_dec.layers[0].indexer is not None
    # Raw ring roundtrips through bfloat16 precision
    exp_ring_bf16 = torch.from_numpy(ring_arr).to(torch.bfloat16).float().numpy()
    assert np.array_equal(
        ext_dec.layers[0].indexer.ring.reshape(64, idx_hd), exp_ring_bf16
    )
    # Pooled keys roundtrip through comp_dtype (bf16 or float8_e4m3fn)
    exp_pool_cast = torch.from_numpy(pooled_arr).to(comp_dtype).float().numpy()
    assert np.array_equal(
        ext_dec.layers[0].indexer.pooled_keys.reshape(n_pool, idx_hd), exp_pool_cast
    )
    assert ext_dec.layers[1].gdn is not None and dec_ref.layers[1].gdn is not None
    assert np.array_equal(
        ext_dec.layers[1].gdn.conv_state, dec_ref.layers[1].gdn.conv_state
    )
    assert (
        _cosine_similarity(ext_dec.layers[1].gdn.state, dec_ref.layers[1].gdn.state)
        > 0.9999
    )

    # 5) Re-inject extracted MHSP blob into a fresh 5-group cache via scheduler
    (cap_dir / "reinject.mhsp").write_bytes(extracted_blob)
    kv_cfg2, kv_caches2 = _build_5group_caches()
    sched2 = _make_hybrid_scheduler(vllm_cfg, kv_cfg2)
    worker2 = MongrelKVConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg2)
    worker2.register_kv_caches(kv_caches2)
    req2 = _create_request_with_tokens(
        page.tok_hist.tolist() + [90, 91, 92, 93], max_tokens=1, block_size=block_size
    )
    req2.kv_transfer_params = {"mongrel_kv_page": "reinject.mhsp"}
    sched2.add_request(req2)
    out2 = sched2.schedule()
    worker2.bind_connector_metadata(out2.kv_connector_metadata)
    worker2.start_load_kv(_make_dummy_forward_context())
    xfer2 = worker2.get_transfer_results(set())
    worker2.clear_connector_metadata()
    assert xfer2.failed_sync_recving == set()


def test_cascade3_chsp_nemotron_h_moe_pattern_extract_and_inject_roundtrip(
    tmp_path: Path,
):
    """Verify Cascade 3 Nemotron-H MoE-interleaved layer_pattern (b'MEM*E'),
    strict fail-closed pattern mismatch (zero silent positional fallback),
    ReplaySSM ring zeroing, and full scheduler->worker mongrel_kv_capture ->
    wait_for_save -> re-inject roundtrip."""
    n_pos = 16
    block_size = 16
    hdr = CascadeHeader(
        hidden=16,
        n_mamba=2,
        n_attn=1,
        n_heads=4,
        n_kv_heads=2,
        head_dim=64,
        rope_dim=0,
        ssm_conv_kernel=3,
        ssm_inner_size=32,
        ssm_n_groups=1,
        ssm_state_size=8,
        ssm_n_heads=4,
        ssm_head_dim=8,
        kv_type=HybridKvType.Q8_0,
        last_hidden_valid=1,
        position_contract=b"pure_nope",
        layer_pattern=b"MEM*E",
    )
    rng = np.random.default_rng(314)
    k_f32 = rng.normal(0.0, 0.5, size=(n_pos, hdr.n_kv_heads, hdr.head_dim)).astype(
        np.float32
    )
    v_f32 = rng.normal(0.0, 0.5, size=(n_pos, hdr.n_kv_heads, hdr.head_dim)).astype(
        np.float32
    )
    c_page = CascadeStatePage(
        envelope=HybridEnvelope(
            magic=CHSP_MAGIC,
            version=2,
            flags=HYBRID_FLAG_RECURRENT_QUANT_INT8_G32,
            header_bytes=HYBRID_ENVELOPE_BYTES,
            payload_bytes=0,
            n_pos=n_pos,
            tmax=128,
            model_fingerprint=_fp32_bytes(11),
            tokenizer_fingerprint=_fp32_bytes(22),
            adapter_fingerprint=_fp32_bytes(33),
            prefix_token_sha256=_fp32_bytes(44),
        ),
        header=hdr,
        mamba_layers=tuple(
            CascadeMambaLayer(
                conv_state=rng.normal(0.0, 0.4, size=hdr.conv_elements()).astype(
                    np.float32
                ),
                ssm_state=rng.normal(0.0, 0.6, size=hdr.ssm_elements()).astype(
                    np.float32
                ),
            )
            for _ in range(2)
        ),
        attn_layers=(
            CascadeAttnLayer(
                k_bytes=encode_hybrid_kv_tensor(k_f32, HybridKvType.Q8_0),
                v_bytes=encode_hybrid_kv_tensor(v_f32, HybridKvType.Q8_0),
            ),
        ),
        last_hidden=np.zeros(hdr.hidden, dtype=np.float32),
    )
    chsp_bytes = c_page.encode(HybridRecurrentQuant.INT8_G32)
    (tmp_path / "nemo_moe.chsp").write_bytes(chsp_bytes)

    # Mismatched pattern: claims attention at layer 1 instead of layer 3!
    bad_pat_page = replace(c_page, header=replace(hdr, layer_pattern=b"M*MEE"))
    (tmp_path / "nemo_bad_pat.chsp").write_bytes(
        bad_pat_page.encode(HybridRecurrentQuant.INT8_G32)
    )

    cap_dir = tmp_path / "chsp_cap"
    cap_dir.mkdir()
    vllm_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path), str(cap_dir)],
            "allowed_capture_dirs": [str(cap_dir)],
        },
        block_size=block_size,
    )
    m_spec = MambaSpec(
        block_size=block_size,
        shapes=(
            (hdr.ssm_conv_kernel - 1, hdr.conv_dim),
            (hdr.ssm_n_heads, hdr.ssm_head_dim, hdr.ssm_state_size),
            (hdr.ssm_n_heads, 4, hdr.ssm_head_dim),
            (hdr.ssm_n_groups, 4, hdr.ssm_state_size),
            (hdr.ssm_n_heads, 4),
            (2,),
        ),
        dtypes=(
            torch.float32,
            torch.float32,
            torch.float32,
            torch.float32,
            torch.float32,
            torch.int32,
        ),
        mamba_type=MambaAttentionBackendEnum.MAMBA2,
    )
    a_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=hdr.n_kv_heads,
        head_size=hdr.head_dim,
        dtype=torch.float32,
    )
    mp = max(m_spec.page_size_bytes, a_spec.page_size_bytes)

    def _build_nemo_caches():
        groups = [
            make_kv_cache_group(
                ["model.layers.0.mixer", "model.layers.2.mixer"],
                replace(m_spec, page_size_padded=mp),
                manager_config=MambaManager.config(enable_prefix_caching=True),
            ),
            make_kv_cache_group(
                ["model.layers.3.self_attn"],
                replace(a_spec, page_size_padded=mp),
                manager_cls=FullAttentionManager,
            ),
        ]
        return allocate_kv_caches(vllm_cfg, groups, num_blocks=32, device="cpu")

    kv_cfg, kv_caches = _build_nemo_caches()
    # Poison ReplaySSM rings to verify zeroing on inject
    for lname in ("model.layers.0.mixer", "model.layers.2.mixer"):
        for st in m_spec.split_states(kv_caches[lname])[2:]:
            st.fill_(9)

    sched = _make_hybrid_scheduler(vllm_cfg, kv_cfg)
    worker = MongrelKVConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    # 1) Mismatched layer_pattern MUST fail closed (NO silent positional fallback!)
    req_bad = create_request(num_tokens=20, max_tokens=1)
    req_bad.kv_transfer_params = {"mongrel_kv_page": "nemo_bad_pat.chsp"}
    with pytest.raises(MongrelKVCodecError, match="layer_pattern"):
        sched.add_request(req_bad)

    # 2) Valid MoE-interleaved b'MEM*E' injects cleanly & zeros ReplaySSM rings
    req_ok = create_request(num_tokens=20, max_tokens=1)
    req_ok.kv_transfer_params = {"mongrel_kv_page": "nemo_moe.chsp"}
    sched.add_request(req_ok)
    sched_out = sched.schedule()
    worker.bind_connector_metadata(sched_out.kv_connector_metadata)
    worker.start_load_kv(_make_dummy_forward_context())
    xfer = worker.get_transfer_results(set())
    worker.clear_connector_metadata()
    assert xfer.failed_sync_recving == set()

    blk_ids = sched_out.scheduled_new_reqs[0].block_ids
    mblk = blk_ids[0][0]
    for lname in ("model.layers.0.mixer", "model.layers.2.mixer"):
        for st in m_spec.split_states(kv_caches[lname])[2:]:
            assert torch.all(st[mblk] == 0)

    # 3) Full scheduler->worker CHSP capture via wait_for_save() -> disk -> re-inject
    req_cap = create_request(num_tokens=n_pos, max_tokens=1)
    req_cap.kv_transfer_params = {
        "tenant_id": "tenant_nemo",
        "mongrel_kv_capture": {
            "format": "chsp",
            "kv_type": "q8_0",
            "recurrent_quant": "int8_g32",
            "rope_dim": 0,
            "position_contract": "pure_nope",
            "layer_pattern": "MEM*E",
            "hidden": hdr.hidden,
            "n_heads": hdr.n_heads,
            "ssm_conv_kernel": hdr.ssm_conv_kernel,
            "ssm_n_groups": hdr.ssm_n_groups,
            "model_fingerprint": _fp32_bytes(11).hex(),
            "tokenizer_fingerprint": _fp32_bytes(22).hex(),
            "output_path": "nemo_captured.chsp",
            "handle": "nemo_h1",
            "write_manifest": True,
            "raw_source_bytes": "Cascade 3 capture doc",
        },
    }
    sched.add_request(req_cap)
    cap_out = sched.schedule()
    cap_blks = cap_out.scheduled_new_reqs[0].block_ids
    # Copy the hydrated states into the capture request's allocated blocks
    dec_ref = decode_chsp(chsp_bytes)
    for i, lname in enumerate(("model.layers.0.mixer", "model.layers.2.mixer")):
        cv, sv = m_spec.split_states(kv_caches[lname])[:2]
        cv[cap_blks[0][0]] = torch.from_numpy(
            dec_ref.mamba_layers[i].conv_state.reshape(
                hdr.ssm_conv_kernel - 1, hdr.conv_dim
            )
        )
        sv[cap_blks[0][0]] = torch.from_numpy(
            dec_ref.mamba_layers[i].ssm_state.reshape(
                hdr.ssm_n_heads, hdr.ssm_head_dim, hdr.ssm_state_size
            )
        )
    k_dec = dequantize_hybrid_kv_to_f32(
        dec_ref.attn_layers[0].k_bytes,
        HybridKvType.Q8_0,
        n_pos,
        hdr.n_kv_heads,
        hdr.head_dim,
    )
    v_dec = dequantize_hybrid_kv_to_f32(
        dec_ref.attn_layers[0].v_bytes,
        HybridKvType.Q8_0,
        n_pos,
        hdr.n_kv_heads,
        hdr.head_dim,
    )
    kv_caches["model.layers.3.self_attn"][cap_blks[1][0]] = torch.from_numpy(
        np.ascontiguousarray(np.concatenate([k_dec, v_dec], axis=-1).transpose(1, 0, 2))
    )

    worker.bind_connector_metadata(cap_out.kv_connector_metadata)
    worker.wait_for_save()
    cap_xfer = worker.get_transfer_results(set())
    worker.clear_connector_metadata()
    assert cap_xfer.finished_sending == set()
    assert worker.get_captured_result(req_cap.request_id) is not None
    assert (cap_dir / "nemo_captured.chsp").is_file()
    assert (cap_dir / "nemo_captured.manifest.json").is_file()
    assert (cap_dir / "nemo_captured.raw").is_file()

    # Re-inject captured CHSP into clean caches
    kv_cfg2, kv_caches2 = _build_nemo_caches()
    sched2 = _make_hybrid_scheduler(vllm_cfg, kv_cfg2)
    worker2 = MongrelKVConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg2)
    worker2.register_kv_caches(kv_caches2)
    req_re = create_request(num_tokens=20, max_tokens=1)
    req_re.kv_transfer_params = {"mongrel_kv_page": "nemo_captured.chsp"}
    sched2.add_request(req_re)
    re_out = sched2.schedule()
    worker2.bind_connector_metadata(re_out.kv_connector_metadata)
    worker2.start_load_kv(_make_dummy_forward_context())
    re_xfer = worker2.get_transfer_results(set())
    worker2.clear_connector_metadata()
    assert re_xfer.failed_sync_recving == set()


def test_fail_closed_hybrid_guards_thinking_tok_hist_dtype_completeness_and_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify:
    1) Thinking/reasoning parameters fail closed on both load and capture,
    2) MHSP tok_hist mismatch against request.prompt_token_ids fails closed,
    3) Missing MHSP_PRESENCE_INDEXER when model has QSA indexer fails closed,
    4) Partial MHSP page leaving model layers uncovered fails closed,
    5) Quantized KV cache (KVQuantMode / uint8) & 8-bit Mamba SSM fail closed,
    6) Mid-commit Phase-2 exception atomically rolls back all prior layer writes."""
    q_page = _make_qwen4_page(n_pos=16, head_dim=64, has_mtp=0)
    qh = q_page.header
    q_bytes = q_page.encode(HybridRecurrentQuant.INT8_G32)
    (tmp_path / "q.mhsp").write_bytes(q_bytes)

    vllm_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    a_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=qh.n_kv_heads,
        head_size=qh.head_dim,
        dtype=torch.float32,
    )
    g_spec = MambaSpec(
        block_size=16,
        shapes=((qh.gdn_dconv - 1, qh.gdn_c), (qh.gdn_nv, qh.gdn_dv, qh.gdn_dk)),
        dtypes=(torch.float32, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    mp = max(a_spec.page_size_bytes, g_spec.page_size_bytes)
    kv_cfg, kv_caches = allocate_kv_caches(
        vllm_cfg,
        [
            make_kv_cache_group(
                ["model.layers.0.self_attn"],
                replace(a_spec, page_size_padded=mp),
                manager_cls=FullAttentionManager,
            ),
            make_kv_cache_group(
                ["model.layers.1.linear_attn"],
                replace(g_spec, page_size_padded=mp),
                manager_config=MambaManager.config(enable_prefix_caching=True),
            ),
        ],
        num_blocks=32,
        device="cpu",
    )
    sched = _make_hybrid_scheduler(vllm_cfg, kv_cfg)

    # 1) Thinking / reasoning params rejected on load & capture
    for bad_kv in (
        {"enable_thinking": True},
        {"enable_thinking": "true"},
        {"thinking": {"type": "enabled"}},
        {"reasoning": {"effort": "high"}},
        {"reasoning_effort": "low"},
        {"effort": "medium"},
        {"thinking_budget": 128},
        {"max_thinking_tokens": 64},
    ):
        req_t = _create_request_with_tokens(
            q_page.tok_hist.tolist() + [20, 21, 22, 23], max_tokens=1
        )
        req_t.kv_transfer_params = {"mongrel_kv_page": "q.mhsp", **bad_kv}
        with pytest.raises(MongrelKVSecurityError):
            sched.add_request(req_t)

        req_ct = _create_request_with_tokens(q_page.tok_hist.tolist(), max_tokens=1)
        req_ct.kv_transfer_params = {"mongrel_kv_capture": {"format": "mhsp", **bad_kv}}
        with pytest.raises(MongrelKVSecurityError):
            sched.add_request(req_ct)

    # 2) tok_hist mismatch against request.prompt_token_ids fails closed
    wrong_tokens = [99] * 20
    req_tok_bad = _create_request_with_tokens(wrong_tokens, max_tokens=1)
    req_tok_bad.kv_transfer_params = {"mongrel_kv_page": "q.mhsp"}
    with pytest.raises(MongrelKVSecurityError, match="tok_hist"):
        sched.add_request(req_tok_bad)

    # 3) Missing MHSP_PRESENCE_INDEXER when model registers QSA raw indexer fails closed
    q_no_idx = replace(
        q_page,
        layers=(
            replace(
                q_page.layers[0],
                row=replace(q_page.layers[0].row, presence=MHSP_PRESENCE_KV),
                indexer=None,
            ),
            q_page.layers[1],
        ),
    )
    (tmp_path / "q_noidx.mhsp").write_bytes(
        q_no_idx.encode(HybridRecurrentQuant.INT8_G32)
    )
    raw_idx_spec = AttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=qh.idx_hd,
        head_size_v=0,
        dtype=torch.bfloat16,
    )
    mp_idx = max(mp, raw_idx_spec.page_size_bytes)
    idx_cfg, _ = allocate_kv_caches(
        vllm_cfg,
        [
            make_kv_cache_group(
                ["model.layers.0.self_attn.attn"],
                replace(a_spec, page_size_padded=mp_idx),
                manager_cls=FullAttentionManager,
            ),
            make_kv_cache_group(
                ["model.layers.0.self_attn.indexer.raw_k_cache"],
                replace(raw_idx_spec, page_size_padded=mp_idx),
                manager_cls=CircularBufferManager,
            ),
            make_kv_cache_group(
                ["model.layers.1.linear_attn"],
                replace(g_spec, page_size_padded=mp_idx),
                manager_config=MambaManager.config(enable_prefix_caching=True),
            ),
        ],
        num_blocks=32,
        device="cpu",
    )
    sched_idx = _make_hybrid_scheduler(vllm_cfg, idx_cfg)
    req_noidx = _create_request_with_tokens(
        q_page.tok_hist.tolist() + [20, 21, 22, 23], max_tokens=1
    )
    req_noidx.kv_transfer_params = {"mongrel_kv_page": "q_noidx.mhsp"}
    with pytest.raises(MongrelKVCodecError, match="MHSP_PRESENCE_INDEXER"):
        sched_idx.add_request(req_noidx)

    # 4) Partial MHSP page leaving an extra model QSA layer uncovered fails closed
    cov_cfg, _ = allocate_kv_caches(
        vllm_cfg,
        [
            make_kv_cache_group(
                ["model.layers.0.self_attn", "model.layers.2.self_attn"],
                replace(a_spec, page_size_padded=mp),
                manager_cls=FullAttentionManager,
            ),
            make_kv_cache_group(
                ["model.layers.1.linear_attn"],
                replace(g_spec, page_size_padded=mp),
                manager_config=MambaManager.config(enable_prefix_caching=True),
            ),
        ],
        num_blocks=32,
        device="cpu",
    )
    sched_cov = _make_hybrid_scheduler(vllm_cfg, cov_cfg)
    req_cov = _create_request_with_tokens(
        q_page.tok_hist.tolist() + [20, 21, 22, 23], max_tokens=1
    )
    req_cov.kv_transfer_params = {"mongrel_kv_page": "q.mhsp"}
    with pytest.raises(MongrelKVCodecError, match="does not cover all model layers"):
        sched_cov.add_request(req_cov)

    # 5) Packed/quantized KV cache (KVQuantMode) & 8-bit Mamba SSM fail closed
    q_attn_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=qh.n_kv_heads,
        head_size=qh.head_dim,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )
    q_mamba_spec = MambaSpec(
        block_size=16,
        shapes=(
            (qh.gdn_dconv - 1, qh.gdn_c),
            (qh.gdn_nv, qh.gdn_dv, qh.gdn_dk),
            (qh.gdn_nv, qh.gdn_dv),
        ),
        dtypes=(torch.float32, torch.int8, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    mp_q = max(q_attn_spec.page_size_bytes, q_mamba_spec.page_size_bytes)
    quant_cfg, _ = allocate_kv_caches(
        vllm_cfg,
        [
            make_kv_cache_group(
                ["model.layers.0.self_attn"],
                replace(q_attn_spec, page_size_padded=mp_q),
                manager_cls=FullAttentionManager,
            ),
            make_kv_cache_group(
                ["model.layers.1.linear_attn"],
                replace(q_mamba_spec, page_size_padded=mp_q),
                manager_config=MambaManager.config(enable_prefix_caching=True),
            ),
        ],
        num_blocks=16,
        device="cpu",
    )
    sched_quant = _make_hybrid_scheduler(vllm_cfg, quant_cfg)
    req_q = _create_request_with_tokens(
        q_page.tok_hist.tolist() + [20, 21, 22, 23], max_tokens=1
    )
    req_q.kv_transfer_params = {"mongrel_kv_page": "q.mhsp"}
    with pytest.raises(MongrelKVCodecError, match="unsupported"):
        sched_quant.add_request(req_q)

    # 6) Atomic Phase-2 rollback inside REAL _execute_load_task:
    #    append an invalid-shape copy to staged_block_copies so attention write +
    #    conv write commit first, then the next block copy raises RuntimeError and
    #    the REAL except-rollback restores every earlier layer bit-for-bit!
    for name in kv_caches:
        kv_caches[name].fill_(-3.25)
    snaps = {k: v.clone() for k, v in kv_caches.items()}
    worker = MongrelKVConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    req_rb = _create_request_with_tokens(
        q_page.tok_hist.tolist() + [20, 21, 22, 23], max_tokens=1
    )
    req_rb.kv_transfer_params = {"mongrel_kv_page": "q.mhsp"}
    sched.add_request(req_rb)
    rb_out = sched.schedule()

    orig_stage_mamba = worker._stage_mamba_write

    def _stage_mamba_with_failing_tail(*args: Any, **kwargs: Any):
        lname, writes = orig_stage_mamba(*args, **kwargs)
        # Keep the first valid state write, then corrupt the second write shape
        # (non-broadcastable (3, 5)) so Phase-2 fails mid-commit after attention
        # + conv already mutated!
        bad_view, bad_bid, _ = writes[-1]
        return lname, [*writes[:-1], (bad_view, bad_bid, torch.zeros((3, 5)))]

    monkeypatch.setattr(worker, "_stage_mamba_write", _stage_mamba_with_failing_tail)
    worker.bind_connector_metadata(rb_out.kv_connector_metadata)
    worker.start_load_kv(_make_dummy_forward_context())
    xfer_rb = worker.get_transfer_results(set())
    worker.clear_connector_metadata()

    assert req_rb.request_id in xfer_rb.failed_sync_recving
    for name, snap in snaps.items():
        assert torch.equal(kv_caches[name], snap), f"Rollback missed {name}"

    # 7) Verify TP=2 per-component conv unsharding is exact inverse of sharding
    #    for both GDN [Q|K|V] and Mamba-2 [x|B|C] (ngroups=1 & ngroups=2)
    rng_tp = np.random.default_rng(2026)
    gdn_full = rng_tp.normal(size=(2, 2 * 2 * 8 + 4 * 16)).astype(np.float32)
    gdn_shards = [
        MongrelKVConnector._shard_conv_state_for_tp(
            gdn_full,
            tp_rank=r,
            tp_size=2,
            component_spec=("gdn", (2, 4, 8, 16)),
            layer_name="gdn.0",
        )
        for r in (0, 1)
    ]
    assert np.array_equal(
        MongrelKVConnector._unshard_conv_states_from_tp(
            gdn_shards, component_spec=("gdn", (2, 4, 8, 16)), layer_name="gdn.0"
        ),
        gdn_full,
    )
    for ng in (1, 2):
        m2_full = rng_tp.normal(size=(2, 32 + 2 * ng * 8)).astype(np.float32)
        m2_shards = [
            MongrelKVConnector._shard_conv_state_for_tp(
                m2_full,
                tp_rank=r,
                tp_size=2,
                component_spec=("mamba2", (32, ng, 8)),
                layer_name="m2.0",
            )
            for r in (0, 1)
        ]
        assert np.array_equal(
            MongrelKVConnector._unshard_conv_states_from_tp(
                m2_shards, component_spec=("mamba2", (32, ng, 8)), layer_name="m2.0"
            ),
            m2_full,
        )


def test_security_hardening_hmac_key_file_autodiscovery_authz_and_strict_json(
    tmp_path: Path,
):
    """Verify:
    1) read_hmac_key_file enforces 0600 permissions & rejects symlinks,
    2) Auto-discovery of mindfall_base_fingerprint.json inside local model dir,
    3) Manifest-less explicit request pin rejected even under permissive policy,
    4) Duplicate JSON keys and authz policy (principal/gen/window) fail closed."""
    # 1) HMAC key file 0600 enforcement
    key_file = tmp_path / "hmac.key"
    key_file.write_text("super-secret-0600-key\n", encoding="utf-8")
    os.chmod(key_file, 0o644)
    with pytest.raises(MongrelKVSecurityError, match=r"0600|too permissive"):
        read_hmac_key_file(key_file)
    os.chmod(key_file, 0o640)
    with pytest.raises(MongrelKVSecurityError, match=r"0600|too permissive"):
        read_hmac_key_file(key_file)
    os.chmod(key_file, 0o600)
    assert read_hmac_key_file(key_file) == b"super-secret-0600-key"

    key_link = tmp_path / "hmac_link.key"
    os.symlink(key_file, key_link)
    with pytest.raises(MongrelKVSecurityError, match="symlink"):
        read_hmac_key_file(key_link)

    # 2) Auto-discovery of mindfall_base_fingerprint.json in local model directory
    model_dir = tmp_path / "local_bolt_model"
    model_dir.mkdir()
    bfp_hex = compute_sha256_hex(b"autodiscovered-vo-basis")
    (model_dir / "mindfall_base_fingerprint.json").write_text(
        json.dumps(
            {
                "schema": "mindfall.base_vo_fingerprint.v2",
                "vo_basis_sha256": bfp_hex,
                "is_oscar_rv_folded": True,
            }
        ),
        encoding="utf-8",
    )
    auto_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    auto_cfg.model_config.model = str(model_dir)
    kv_cfg, _ = _make_bolt_hybrid_kv_cache_config(auto_cfg, num_blocks=16)
    auto_conn = MongrelKVConnector(auto_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    assert auto_conn._security_policy.expected_base_fingerprint == bfp_hex
    assert auto_conn._security_policy.expected_is_oscar_rv_folded is True

    # 3) Manifest-less explicit request pin bypass closed under permissive policy
    kv = _make_bolt_synthetic_kv(scope="donor_23_only", n_tokens=2, seed=5)
    blob = encode_mkkv_v1(
        scope="donor_23_only", quant=KvQuantKind.BF16, n_tokens=2, layers_kv=kv
    )
    page = decode_mkkv(blob)
    with pytest.raises(MongrelKVSecurityError, match="page manifest"):
        verify_page_security(
            blob,
            page,
            PageSecurityPolicy(),  # permissive policy!
            manifest=None,
            request_system_prompt_sha256=compute_sha256_hex(b"caller-pin"),
        )
    with pytest.raises(MongrelKVSecurityError, match="page manifest"):
        verify_page_security(
            blob,
            page,
            PageSecurityPolicy(),  # permissive policy!
            manifest=None,
            request_base_fingerprint=bfp_hex,
        )

    # 4) Duplicate JSON keys & NaN rejected by parse_strict_json_object
    with pytest.raises(MongrelKVSecurityError, match="Duplicate JSON"):
        parse_strict_json_object(b'{"a": 1, "a": 2}')
    with pytest.raises(MongrelKVSecurityError, match="Non-standard JSON"):
        parse_strict_json_object(b'{"a": NaN}')

    # 5) Authorization policy checks (principal_scope, generations, validity window)
    raw_b = b"authz raw"
    auth_m = _make_canonical_manifest(
        blob=blob,
        raw_bytes=raw_b,
        layer_set=[23],
        shape=[1, 2, 2],
        dtype="bf16",
        quantization="none",
        principal_scope=[10, 20],
        policy_generation=5,
        transaction_generation=9,
        valid_from_ts=1_700_000_000,
        valid_to_ts=1_800_000_000,
    )
    verify_page_security(
        blob,
        page,
        PageSecurityPolicy(
            expected_principal_scope=(10, 20),
            min_policy_generation=5,
            min_transaction_generation=9,
            current_unix_ts=1_750_000_000,
        ),
        manifest=auth_m,
        raw_sidecar_bytes=raw_b,
    )
    for bad_pol, pat in (
        (PageSecurityPolicy(expected_principal_scope=(10, 99)), "principal_scope"),
        (PageSecurityPolicy(min_policy_generation=6), "policy_generation"),
        (PageSecurityPolicy(min_transaction_generation=10), "transaction_generation"),
        (PageSecurityPolicy(current_unix_ts=1_600_000_000), "validity window"),
        (PageSecurityPolicy(current_unix_ts=1_900_000_000), "validity window"),
    ):
        with pytest.raises(MongrelKVSecurityError, match=pat):
            verify_page_security(
                blob, page, bad_pol, manifest=auth_m, raw_sidecar_bytes=raw_b
            )

    # 6) HMAC key redacted from PageSecurityPolicy repr (zero secret leak)
    secret_pol = PageSecurityPolicy(manifest_hmac_key=b"never-log-this-secret")
    assert "never-log-this-secret" not in repr(secret_pol)

    # 7) Normative MHSP-v2.md §3: PRESENCE_INDEXER with idx_hd=0 fails closed
    q_zero_idx = _make_qwen4_page(n_pos=8, head_dim=64, has_mtp=0)
    q_zero_hdr = replace(q_zero_idx.header, idx_hd=0)
    q_zero_bad = replace(
        q_zero_idx,
        header=q_zero_hdr,
        layers=(
            replace(
                q_zero_idx.layers[0],
                indexer=Qwen4IndexerState(
                    ring=np.zeros(0, dtype=np.float32),
                    pooled_keys=np.zeros(0, dtype=np.float32),
                ),
            ),
            q_zero_idx.layers[1],
        ),
    )
    with pytest.raises(MongrelKVCodecError, match="idx_hd"):
        q_zero_bad.encode(HybridRecurrentQuant.FP32)
    # Also verify wire decode rejects idx_hd=0 with MHSP_PRESENCE_INDEXER
    q_wire = bytearray(q_zero_idx.encode(HybridRecurrentQuant.FP32))
    struct.pack_into("<I", q_wire, HYBRID_ENVELOPE_BYTES + 24, 0)  # idx_hd = 0
    with pytest.raises(MongrelKVCodecError, match="idx_hd"):
        decode_mhsp(bytes(q_wire))

    # 8) Multi-page MKKV with mismatched layer_ids & multimodal requests fail closed
    kv_full = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=8, seed=11)
    kv_single = _make_bolt_synthetic_kv(scope="donor_23_only", n_tokens=8, seed=12)
    (tmp_path / "mp_full.mkkv").write_bytes(
        encode_mkkv_v1(
            scope="fa_5_11_17_23",
            quant=KvQuantKind.BF16,
            n_tokens=8,
            layers_kv=kv_full,
        )
    )
    (tmp_path / "mp_single.mkkv").write_bytes(
        encode_mkkv_v1(
            scope="donor_23_only",
            quant=KvQuantKind.BF16,
            n_tokens=8,
            layers_kv=kv_single,
        )
    )
    mp_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    mp_kv_cfg, _ = _make_bolt_hybrid_kv_cache_config(mp_cfg, num_blocks=32)
    mp_sched = _make_hybrid_scheduler(mp_cfg, mp_kv_cfg)
    req_mismatch = create_request(num_tokens=20, max_tokens=1)
    req_mismatch.kv_transfer_params = {
        "mongrel_kv_pages": [
            {"path": "mp_full.mkkv"},
            {"path": "mp_single.mkkv"},
        ]
    }
    with pytest.raises(MongrelKVCodecError, match="mismatched layer_ids"):
        mp_sched.add_request(req_mismatch)

    req_mm = create_request(num_tokens=20, max_tokens=1)
    req_mm.mm_features = [object()]  # type: ignore[list-item]
    req_mm.kv_transfer_params = {"mongrel_kv_page": "mp_full.mkkv"}
    with pytest.raises(MongrelKVSecurityError, match="multimodal"):
        mp_sched.add_request(req_mm)


def test_nemotron_h_cascade3_pure_nope_ignores_partial_rotary_factor_1(
    tmp_path: Path,
):
    """Real Cascade 3 / Nemotron-H HF config.json ships unused legacy
    `partial_rotary_factor=1.0`, `head_dim=128`, and `rope_theta=10000`
    even though NemotronHAttention is strictly pure NoPE.

    Verify:
    1) Dynamic RoPE discovery returns `("none", 0, 10_000.0)` unconditionally
       for `nemotron_h` / `NemotronHForCausalLM`.
    2) `extract_chsp_page()` emits `rope_dim=0` and
       `position_contract=b"pure_nope"` without caller overrides.
    3) Re-injecting the extracted `rope_dim=0` CHSP succeeds, while injecting
       a non-zero `rope_dim=128` CHSP fails closed."""
    from transformers import PreTrainedConfig

    n_pos = 16
    block_size = 16
    nemo_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=block_size,
    )
    nemo_hf = PreTrainedConfig(
        model_type="nemotron_h",
        architectures=["NemotronHForCausalLM"],
        hybrid_override_pattern="MEM*E",
        num_hidden_layers=5,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        rope_theta=10_000.0,
        partial_rotary_factor=1.0,  # unused legacy HF field in Cascade 3!
        mamba_num_heads=4,
        mamba_head_dim=8,
        ssm_state_size=8,
        conv_kernel=3,
        n_groups=1,
    )
    nemo_cfg.model_config.hf_config = nemo_hf
    nemo_cfg.model_config.hf_text_config = nemo_hf

    m_spec = MambaSpec(
        block_size=block_size,
        shapes=((2, 48), (4, 8, 8)),
        dtypes=(torch.float32, torch.float32),
        mamba_type=MambaAttentionBackendEnum.MAMBA2,
    )
    a_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=128,
        dtype=torch.float32,
    )
    mp = max(m_spec.page_size_bytes, a_spec.page_size_bytes)
    kv_cfg, kv_caches = allocate_kv_caches(
        nemo_cfg,
        [
            make_kv_cache_group(
                ["model.layers.0.mixer", "model.layers.2.mixer"],
                replace(m_spec, page_size_padded=mp),
                manager_config=MambaManager.config(enable_prefix_caching=True),
            ),
            make_kv_cache_group(
                ["model.layers.3.self_attn"],
                replace(a_spec, page_size_padded=mp),
                manager_cls=FullAttentionManager,
            ),
        ],
        num_blocks=32,
        device="cpu",
    )

    sched = _make_hybrid_scheduler(nemo_cfg, kv_cfg)
    assert isinstance(sched.connector, MongrelKVConnector)
    worker = MongrelKVConnector(nemo_cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    # 1) Discovery ignores unused partial_rotary_factor=1.0 -> pure NoPE
    for conn in (sched.connector, worker):
        summary = conn.discovered_architecture_summary()
        assert summary["default_rope_style"] == "none"
        assert summary["default_rope_dim"] == 0

    # 2) Seed non-zero finite states in block 1 and extract with default args
    rng = np.random.default_rng(707)
    for lname in ("model.layers.0.mixer", "model.layers.2.mixer"):
        cv, sv = m_spec.split_states(kv_caches[lname])
        cv[1] = torch.from_numpy(rng.normal(0.0, 0.25, size=(2, 48)).astype(np.float32))
        sv[1] = torch.from_numpy(
            rng.normal(0.0, 0.25, size=(4, 8, 8)).astype(np.float32)
        )
    kv_caches["model.layers.3.self_attn"][1] = torch.from_numpy(
        rng.normal(0.0, 0.25, size=(2, 16, 256)).astype(np.float32)
    )

    extracted = worker.extract_chsp_page(
        ((1,), (1,)),
        n_pos=n_pos,
        tmax=128,
        kv_type=HybridKvType.Q8_0,
        recurrent_quant=HybridRecurrentQuant.INT8_G32,
        model_fingerprint=_fp32_bytes(11),
        tokenizer_fingerprint=_fp32_bytes(22),
        adapter_fingerprint=_fp32_bytes(33),
        prefix_token_sha256=_fp32_bytes(44),
    )
    dec = decode_chsp(extracted)
    assert dec.header.rope_dim == 0
    assert dec.header.position_contract == b"pure_nope"
    assert dec.header.layer_pattern == b"MEM*E"

    # 3) Extracted pure-NoPE CHSP injects cleanly; non-zero rope_dim=128 fails closed
    (tmp_path / "cascade3_nope.chsp").write_bytes(extracted)
    req_ok = create_request(num_tokens=20, max_tokens=1)
    req_ok.kv_transfer_params = {"mongrel_kv_page": "cascade3_nope.chsp"}
    sched.add_request(req_ok)

    bad_rope = replace(
        dec,
        header=replace(dec.header, rope_dim=128, position_contract=b"engine_post_rope"),
    )
    (tmp_path / "cascade3_bad_rope.chsp").write_bytes(
        bad_rope.encode(HybridRecurrentQuant.INT8_G32)
    )
    req_bad = create_request(num_tokens=20, max_tokens=1)
    req_bad.kv_transfer_params = {"mongrel_kv_page": "cascade3_bad_rope.chsp"}
    with pytest.raises(MongrelKVCodecError, match="pure-NoPE"):
        sched.add_request(req_bad)


def test_fail_closed_speculative_cp_topology_and_bounded_worker_capture_history(
    tmp_path: Path,
):
    """Verify:
    1) Speculative decoding and context parallelism (DCP/PCP > 1) fail closed on
       MongrelKV load, capture, and direct extract_*_page (preventing silent
       SWA/Mamba/CP corruption) while standard non-MongrelKV requests continue.
    2) Worker-side capture result/failure registries stay strictly bounded
       (no unbounded memory leak across long-running servers)."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector import (
        _MAX_WORKER_CAPTURE_HISTORY,
    )

    kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=16, seed=91)
    blob = encode_mkkv_v1(
        scope="fa_5_11_17_23", quant=KvQuantKind.BF16, n_tokens=16, layers_kv=kv
    )
    (tmp_path / "topo.mkkv").write_bytes(blob)

    base_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    kv_cfg, kv_caches = _make_bolt_hybrid_kv_cache_config(base_cfg, num_blocks=32)

    # 1a) Speculative decoding fails closed on load, capture, and direct extract
    spec_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    spec_cfg.speculative_config = object()  # type: ignore[assignment]
    spec_sched = MongrelKVConnector(spec_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    spec_worker = MongrelKVConnector(spec_cfg, KVConnectorRole.WORKER, kv_cfg)
    spec_worker.register_kv_caches(kv_caches)

    req_std = create_request(num_tokens=20, max_tokens=1)
    spec_sched.on_new_request(req_std)  # standard request unaffected

    req_load = create_request(num_tokens=20, max_tokens=1)
    req_load.kv_transfer_params = {"mongrel_kv_page": "topo.mkkv"}
    with pytest.raises(MongrelKVCodecError, match="speculative"):
        spec_sched.on_new_request(req_load)

    req_cap = create_request(num_tokens=16, max_tokens=1)
    req_cap.kv_transfer_params = {"mongrel_kv_capture": {"format": "mkkv"}}
    with pytest.raises(MongrelKVCodecError, match="speculative"):
        spec_sched.on_new_request(req_cap)

    with pytest.raises(MongrelKVCodecError, match="speculative"):
        spec_worker.extract_mkkv_page(((1,), (1,)), scope="fa_5_11_17_23", n_tokens=16)

    # 1b) DCP > 1 and PCP > 1 fail closed on load, capture, and direct extract
    for attr in ("decode_context_parallel_size", "prefill_context_parallel_size"):
        cp_cfg = _make_hybrid_vllm_config(
            kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
            block_size=16,
        )
        setattr(cp_cfg.parallel_config, attr, 2)
        cp_sched = MongrelKVConnector(cp_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
        cp_worker = MongrelKVConnector(cp_cfg, KVConnectorRole.WORKER, kv_cfg)
        cp_worker.register_kv_caches(kv_caches)

        with pytest.raises(MongrelKVCodecError, match="context parallelism"):
            cp_sched.on_new_request(req_load)
        with pytest.raises(MongrelKVCodecError, match="context parallelism"):
            cp_sched.on_new_request(req_cap)
        with pytest.raises(MongrelKVCodecError, match="context parallelism"):
            cp_worker.extract_mkkv_page(
                ((1,), (1,)), scope="fa_5_11_17_23", n_tokens=16
            )

    # 2) Worker capture result/failure registries stay strictly bounded
    worker = MongrelKVConnector(base_cfg, KVConnectorRole.WORKER, kv_cfg)
    total = _MAX_WORKER_CAPTURE_HISTORY + 64
    for i in range(total):
        worker._record_worker_capture_result(f"ok-{i}", {"n_bytes": i})
        worker._record_worker_capture_failure(f"err-{i}", f"boom-{i}")
    assert len(worker._captured_results) == _MAX_WORKER_CAPTURE_HISTORY
    assert len(worker._failed_captures) == _MAX_WORKER_CAPTURE_HISTORY
    assert worker.get_captured_result("ok-0") is None
    assert worker.get_captured_result(f"ok-{total - 1}") == {"n_bytes": total - 1}
    assert worker.pop_captured_result(f"ok-{total - 1}") == {"n_bytes": total - 1}
    assert worker.get_captured_result(f"ok-{total - 1}") is None


def test_pass2_handle_raw_sidecar_capture_salt_leak_swa_rollback_and_nested_thinking(
    tmp_path: Path,
):
    """Regression coverage for Pass 2 code review findings:
    1) MongrelKVPageStore preserves raw_sidecar_bytes (and accounts for its bytes
       in capacity/erase) so HMAC + require_checksum pages stored/captured by
       handle can be loaded back via mongrel_kv_handle.
    2) on_new_request() escapes reserved mongrelkv: cache_salt on capture-only
       requests AND never leaks _prepared_captures when load planning fails.
    3) Phase-2 rollback in _execute_load_task() restores already-zeroed SWA blocks
       when an error occurs midway through staged_swa_zeros.
    4) Nested chat_template_kwargs thinking/reasoning keys inside
       kv_transfer_params fail closed."""
    hmac_key = b"pass2-handle-hmac-key"
    raw_doc = b"grounded source document for handle roundtrip"
    kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=16, seed=97)
    blob = encode_mkkv_v1(
        scope="fa_5_11_17_23", quant=KvQuantKind.BF16, n_tokens=16, layers_kv=kv
    )
    manifest = _make_canonical_manifest(
        blob=blob,
        raw_bytes=raw_doc,
        layer_set=[5, 11, 17, 23],
        shape=[4, 16, 2],
        dtype="bf16",
        quantization="bf16",
        hmac_key=hmac_key,
    )

    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "manifest_hmac_key_hex": hmac_key.hex(),
            "require_manifest": True,
            "require_checksum": True,
        },
        block_size=16,
    )
    kv_cfg, kv_caches = _make_bolt_hybrid_kv_cache_config(cfg, num_blocks=32)
    sched = MongrelKVConnector(cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    worker = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    # 1) Page store preserves raw_sidecar_bytes, accounts for bytes, and loads by handle
    stored = sched.page_store.put(
        "tenant-h",
        blob,
        handle="bound_h1",
        manifest=manifest,
        raw_sidecar_bytes=raw_doc,
        policy=sched._security_policy,
    )
    assert stored.raw_sidecar_bytes == raw_doc
    assert sched.page_store.total_bytes == len(blob) + len(raw_doc)

    req_h = create_request(num_tokens=20, max_tokens=1)
    req_h.kv_transfer_params = {
        "tenant_id": "tenant-h",
        "mongrel_kv_handle": "bound_h1",
    }
    sched.on_new_request(req_h)
    plan = sched._prepared_plans[req_h.request_id]
    assert plan.pages[0].raw_sidecar_bytes == raw_doc
    assert sched.page_store.erase("tenant-h", "bound_h1") is True
    assert sched.page_store.total_bytes == 0

    # 2a) Capture-only request cannot spoof reserved mongrelkv: cache_salt
    req_cap_spoof = create_request(num_tokens=16, max_tokens=1)
    req_cap_spoof.cache_salt = f"{MONGRELKV_SALT_PREFIX}{'a' * 64}"
    req_cap_spoof.kv_transfer_params = {
        "mongrel_kv_capture": {"format": "mkkv", "scope": "fa_5_11_17_23"}
    }
    sched.on_new_request(req_cap_spoof)
    assert req_cap_spoof.cache_salt == (
        f"{STANDARD_SALT_ESCAPE_PREFIX}{MONGRELKV_SALT_PREFIX}{'a' * 64}"
    )

    # 2b) Failed load validation with concurrent capture never leaks _prepared_captures
    req_both_fail = create_request(num_tokens=20, max_tokens=1)
    req_both_fail.kv_transfer_params = {
        "tenant_id": "tenant-h",
        "mongrel_kv_handle": "missing_handle",
        "mongrel_kv_capture": {"format": "mkkv", "scope": "fa_5_11_17_23"},
    }
    with pytest.raises(MongrelKVSecurityError, match="not found"):
        sched.on_new_request(req_both_fail)
    assert req_both_fail.request_id not in sched._prepared_captures
    assert req_both_fail.request_id not in sched._prepared_plans

    # 3) Phase-2 fail-safe scrub preserves warmed prefix [0, slot_start) and
    #    avoids GPU undo-backup .clone() allocations on mid-zero failure
    swa_layer_name = next(
        b.layer_name for b in worker._layer_bindings.values() if b.is_sliding_window
    )
    swa_cache = kv_caches[swa_layer_name]
    swa_cache[2, :, :4, :].fill_(3.25)
    swa_cache[2, :, 4:, :].fill_(7.5)
    swa_cache[3].fill_(7.5)
    warmed_prefix_before = swa_cache[2, :, :4, :].clone()

    class _ExplodingZeroTensor:
        def zero_(self):
            raise RuntimeError("injected SWA zero failure")

    class _FailingSwaCache:
        def __getitem__(self, idx):
            return _ExplodingZeroTensor()

    orig_stage_swa = worker._stage_unpopulated_swa_zero_blocks
    orig_clone = torch.Tensor.clone
    clone_calls = 0

    def _counting_clone(self, *args, **kwargs):
        nonlocal clone_calls
        clone_calls += 1
        return orig_clone(self, *args, **kwargs)

    def _stage_with_fault(_task):
        return [
            (swa_cache, torch.tensor([3], dtype=torch.int64), ((2, 4),)),
            (_FailingSwaCache(), [(4, 0)]),
        ]

    worker._stage_unpopulated_swa_zero_blocks = _stage_with_fault  # type: ignore[method-assign]
    torch.Tensor.clone = _counting_clone  # type: ignore[method-assign]
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector import (
            MongrelKVLoadTask,
        )

        fault_task = MongrelKVLoadTask(
            req_id="swa-rollback",
            start_token=4,
            num_tokens=28,
            block_ids_by_group=((1,), (2, 3)),
            pages=(),
            loaded_group_ids=(0,),
            unpopulated_swa_group_ids=(1,),
        )
        with pytest.raises(RuntimeError, match="injected SWA zero failure"):
            worker._execute_load_task(fault_task)
    finally:
        torch.Tensor.clone = orig_clone  # type: ignore[method-assign]
        worker._stage_unpopulated_swa_zero_blocks = orig_stage_swa  # type: ignore[method-assign]
    assert clone_calls == 0
    assert torch.equal(swa_cache[2, :, :4, :], warmed_prefix_before)
    assert torch.all(swa_cache[2, :, 4:, :] == 0)
    assert torch.all(swa_cache[3] == 0)

    # 4) Nested chat_template_kwargs thinking/reasoning keys fail closed
    for bad_ctk in (
        {"enable_thinking": True},
        {"reasoning_effort": "high"},
        {"thinking_budget": 128},
        "not-a-dict",
    ):
        req_ctk = create_request(num_tokens=20, max_tokens=1)
        req_ctk.kv_transfer_params = {
            "tenant_id": "tenant-h",
            "mongrel_kv_handle": "bound_h1",
            "chat_template_kwargs": bad_ctk,
        }
        with pytest.raises(MongrelKVSecurityError):
            sched.on_new_request(req_ctk)


def test_sparse_skip_retry_local_hit_running_decode_and_partial_mkkv_zeroing(
    tmp_path: Path,
):
    """Regression coverage for:
    1) Local prefix hit >= end_token clears sparse_kv_group_skips.
    2) Successful retry after deferred_error re-arms sparse_kv_group_skips.
    3) Deferred error uses lcm scheduler_block_size so partial_tail cannot drop it,
       and allocate_slots clears sparse_kv_group_skips when local hit runs with ext=0.
    4) Running/decode steps do not demand phantom SWA blocks under sparse skip.
    5) Partial MKKV scope (donor_23_only) zeroes uncovered global layers.
    6) Unsupported 'manifest_hmac_key' extra config key fails closed."""
    # 6) manifest_hmac_key fails closed (must use manifest_hmac_key_file or _hex)
    bad_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "manifest_hmac_key": "raw-secret",
        },
        block_size=16,
    )
    kv_cfg_bad, _ = _make_bolt_hybrid_kv_cache_config(bad_cfg, num_blocks=16)
    with pytest.raises(ValueError, match="manifest_hmac_key_hex"):
        MongrelKVConnector(bad_cfg, KVConnectorRole.SCHEDULER, kv_cfg_bad)

    # Setup hybrid Bolt HMA: Global bs=16 (gid=0), SWA bs=32 (gid=1), lcm=32
    layers_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=64, seed=211)
    blob = encode_mkkv_v1(
        scope="fa_5_11_17_23", quant=KvQuantKind.BF16, n_tokens=64, layers_kv=layers_kv
    )
    (tmp_path / "p64.mkkv").write_bytes(blob)

    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    kv_cfg, _ = _make_bolt_hybrid_kv_cache_config(cfg, num_blocks=32)
    sched = _make_hybrid_scheduler(cfg, kv_cfg)
    assert isinstance(sched.connector, MongrelKVConnector)

    # 1) Local hit >= end_token clears sparse_kv_group_skips
    req1 = create_request(num_tokens=80, max_tokens=4)
    req1.kv_transfer_params = {"mongrel_kv_page": "p64.mkkv", "pos_offset": 0}
    sched.connector.on_new_request(req1)
    assert req1.sparse_kv_group_skips == {1: 64}
    ext, load_async = sched.connector.get_num_new_matched_tokens(req1, 64)
    assert (ext, load_async) == (0, False)
    assert req1.sparse_kv_group_skips is None

    # 2) Deferred error clears skip, then aligned retry re-arms sparse_kv_group_skips
    req2 = create_request(num_tokens=112, max_tokens=4)
    req2.kv_transfer_params = {"mongrel_kv_page": "p64.mkkv", "pos_offset": 32}
    sched.connector.on_new_request(req2)
    assert req2.sparse_kv_group_skips == {1: 64}
    ext_err, _ = sched.connector.get_num_new_matched_tokens(req2, 0)
    assert ext_err is not None and ext_err >= 32  # >= lcm(16, 32)
    assert req2.sparse_kv_group_skips is None
    ext_ok, _ = sched.connector.get_num_new_matched_tokens(req2, 32)
    assert ext_ok == 64
    assert req2.sparse_kv_group_skips == {1: 64}

    # 3) Deferred error on small page returns >= lcm(16, 32) = 32 to beat partial_tail
    small_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=8, seed=212)
    (tmp_path / "p8.mkkv").write_bytes(
        encode_mkkv_v1(
            scope="fa_5_11_17_23",
            quant=KvQuantKind.BF16,
            n_tokens=8,
            layers_kv=small_kv,
        )
    )
    req3 = create_request(num_tokens=64, max_tokens=2)
    req3.kv_transfer_params = {"mongrel_kv_page": "p8.mkkv", "pos_offset": 32}
    sched.connector.on_new_request(req3)
    # end_token - num_computed = 40 - 16 = 24 < lcm(16, 32) = 32; must return >= 32!
    ext_small_err, _ = sched.connector.get_num_new_matched_tokens(req3, 16)
    assert ext_small_err is not None and ext_small_err >= 32

    # 3b) allocate_slots with local hit and ext=0 clears stale sparse_kv_group_skips
    req3b = create_request(num_tokens=48, max_tokens=2)
    req3b.sparse_kv_group_skips = {1: 16}
    empty_blocks = sched.kv_cache_manager.empty_kv_cache_blocks
    sched.kv_cache_manager.allocate_slots(
        req3b,
        num_new_tokens=16,
        new_computed_blocks=empty_blocks,
        num_new_computed_tokens=16,
        num_external_computed_tokens=0,
    )
    assert req3b.sparse_kv_group_skips is None
    sched.kv_cache_manager.free(req3b)

    # 4) Running/decode steps do not demand phantom SWA blocks under sparse skip
    req4 = create_request(num_tokens=132, max_tokens=10)
    req4.sparse_kv_group_skips = {1: 128}
    blocks4 = sched.kv_cache_manager.allocate_slots(
        req4,
        num_new_tokens=4,
        num_external_computed_tokens=128,
    )
    assert blocks4 is not None
    req4.num_computed_tokens = 132
    swa_mgr = sched.kv_cache_manager.coordinator.single_type_managers[1]
    assert len(swa_mgr.req_to_blocks[req4.request_id]) == 1
    # First decode step (total 133 tokens, compacted SWA 5 <= 32): 0 new SWA blocks!
    needed_decode_swa = swa_mgr.get_num_blocks_to_allocate(
        request_id=req4.request_id,
        num_tokens=133,
        new_computed_blocks=(),
        total_computed_tokens=132,
        num_local_computed_tokens=132,
        num_tokens_main_model=133,
    )
    assert needed_decode_swa == 0
    sched.kv_cache_manager.free(req4)

    # 5) Partial MKKV scope (donor_23_only) fails closed by default
    #    (allow_partial_global_scopes=False) without zeroing uncovered global
    #    layers, and only zeroes uncovered global layers when explicitly opted
    #    in via allow_partial_global_scopes=True.
    for bad_flag in ("true", 1, 0, None):
        with pytest.raises(ValueError, match="allow_partial_global_scopes"):
            MongrelKVConnectorConfig.from_extra_config(
                {"allow_partial_global_scopes": bad_flag}
            )
    assert (
        MongrelKVConnectorConfig.from_extra_config({}).allow_partial_global_scopes
        is False
    )

    d23_kv = _make_bolt_synthetic_kv(scope="donor_23_only", n_tokens=16, seed=213)
    d23_blob = encode_mkkv_v1(
        scope="donor_23_only", quant=KvQuantKind.BF16, n_tokens=16, layers_kv=d23_kv
    )
    (tmp_path / "d23.mkkv").write_bytes(d23_blob)

    # 5a) Default allow_partial_global_scopes=False fails closed on scheduler & worker
    kv_cfg5_strict, caches5_strict = _make_bolt_hybrid_kv_cache_config(
        cfg, num_blocks=32, dtype=torch.float32
    )
    for tensor in caches5_strict.values():
        tensor.fill_(7.5)
    sched5_strict = _make_hybrid_scheduler(cfg, kv_cfg5_strict)
    worker5_strict = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg5_strict)
    worker5_strict.register_kv_caches(caches5_strict)

    req5_strict = create_request(num_tokens=32, max_tokens=2)
    req5_strict.kv_transfer_params = {"mongrel_kv_page": "d23.mkkv", "pos_offset": 0}
    with pytest.raises(MongrelKVCodecError, match=r"\[5, 11, 17\].*generic_global"):
        sched5_strict.add_request(req5_strict)

    direct_task5 = MongrelKVLoadTask(
        req_id="d23-strict-worker",
        start_token=0,
        num_tokens=16,
        block_ids_by_group=((1,), (2,)),
        pages=(
            MongrelKVPageLoadSpec(
                source_kind="file",
                token_offset=0,
                n_tokens=16,
                expected_sha256=compute_sha256_hex(d23_blob),
                expected_crc32=compute_crc32(d23_blob),
                magic=MONGREL_KV_MAGIC,
                path=str(tmp_path / "d23.mkkv"),
                scheduler_policy_digest=worker5_strict._policy_digest,
            ),
        ),
        loaded_group_ids=(0,),
        unpopulated_swa_group_ids=(1,),
    )
    with pytest.raises(MongrelKVCodecError, match=r"\[5, 11, 17\].*generic_global"):
        worker5_strict._execute_load_task(direct_task5)
    for lid in (5, 11, 17, 23):
        assert torch.all(caches5_strict[f"model.layers.{lid}.self_attn.attn"][1] == 7.5)

    # 5b) Explicit allow_partial_global_scopes=True permits ablation & zeroes
    #     uncovered global layers 5, 11, 17 cleanly.
    cfg5 = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "allow_partial_global_scopes": True,
        },
        block_size=16,
    )
    kv_cfg5, caches5 = _make_bolt_hybrid_kv_cache_config(
        cfg5, num_blocks=32, dtype=torch.float32
    )
    for tensor in caches5.values():
        tensor.fill_(7.5)
    sched5 = _make_hybrid_scheduler(cfg5, kv_cfg5)
    worker5 = MongrelKVConnector(cfg5, KVConnectorRole.WORKER, kv_cfg5)
    worker5.register_kv_caches(caches5)
    req5 = create_request(num_tokens=32, max_tokens=2)
    req5.kv_transfer_params = {"mongrel_kv_page": "d23.mkkv", "pos_offset": 0}
    sched5.add_request(req5)
    out5 = sched5.schedule()
    meta5 = out5.kv_connector_metadata
    assert isinstance(meta5, MongrelKVConnectorMetadata) and len(meta5.loads) == 1
    task5 = meta5.loads[0]
    worker5.bind_connector_metadata(meta5)
    worker5.start_load_kv(_make_dummy_forward_context())
    xfer5 = worker5.get_transfer_results(set())
    worker5.clear_connector_metadata()
    assert not xfer5.failed_sync_recving
    gblk = task5.block_ids_by_group[0][0]
    # Layer 23 holds injected data; uncovered global layers 5, 11, 17 are zeroed!
    assert not torch.all(caches5["model.layers.23.self_attn.attn"][gblk] == 0)
    for uncov_lid in (5, 11, 17):
        assert torch.all(caches5[f"model.layers.{uncov_lid}.self_attn.attn"][gblk] == 0)


def test_fast_path_bit_exact_parity_mkkv_mhsp_chsp_and_tp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Bit-exact parity between fast direct-dtype staging and FP32 reference
    dequantize + RoPE rebase + .to(dtype) across MKKV (BF16, INT8, INT4, mixed
    v2, pos_offset > 0, TP=2), MHSP (F16, Q8_0), and CHSP (F16, Q8_0)."""
    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector as mk_conn

    def _assert_bit_exact(actual: torch.Tensor, expected: torch.Tensor) -> None:
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        if actual.dtype in (torch.bfloat16, torch.float16):
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        else:
            assert torch.equal(actual, expected)

    n_tokens = 32
    layers_kv = _make_bolt_synthetic_kv(
        scope="fa_5_11_17_23", n_tokens=n_tokens, seed=313
    )
    mkkv_variants: list[tuple[str, bytes]] = [
        (
            "bf16",
            encode_mkkv_v1(
                scope="fa_5_11_17_23",
                quant=KvQuantKind.BF16,
                n_tokens=n_tokens,
                layers_kv=layers_kv,
            ),
        ),
        (
            "int8",
            encode_mkkv_v1(
                scope="fa_5_11_17_23",
                quant=KvQuantKind.INT8_G32,
                n_tokens=n_tokens,
                layers_kv=layers_kv,
            ),
        ),
        (
            "int4",
            encode_mkkv_v1(
                scope="fa_5_11_17_23",
                quant=KvQuantKind.INT4_G32,
                n_tokens=n_tokens,
                layers_kv=layers_kv,
            ),
        ),
        (
            "mixed_v2",
            encode_mkkv_v2(
                scope="fa_5_11_17_23",
                n_tokens=n_tokens,
                layers_kv=layers_kv,
                layer_quants={
                    5: KvQuantKind.INT4_G32,
                    11: KvQuantKind.INT4_G32,
                    17: KvQuantKind.INT4_G32,
                    23: KvQuantKind.INT8_G32,
                },
            ),
        ),
    ]
    for name, blob in mkkv_variants:
        (tmp_path / f"{name}.mkkv").write_bytes(blob)

    # 1) MKKV across bfloat16, float16, float32 with delta_pos == 0 AND pos_offset > 0
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        cfg = _make_hybrid_vllm_config(
            kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
            block_size=16,
        )
        kv_cfg, kv_caches = _make_bolt_hybrid_kv_cache_config(
            cfg, num_blocks=32, dtype=dtype
        )
        worker = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
        worker.register_kv_caches(kv_caches)

        for name, blob in mkkv_variants:
            page = decode_mkkv(blob)
            for pos_offset in (0, 16) if name in ("bf16", "mixed_v2") else (0,):
                page_spec = mk_conn.MongrelKVPageLoadSpec(
                    source_kind="file",
                    token_offset=pos_offset,
                    n_tokens=n_tokens,
                    expected_sha256=compute_sha256_hex(blob),
                    expected_crc32=compute_crc32(blob),
                    magic=MONGREL_KV_MAGIC,
                    path=str(tmp_path / f"{name}.mkkv"),
                    captured_token_origin=0,
                    scheduler_policy_digest=worker._policy_digest,
                )
                task = mk_conn.MongrelKVLoadTask(
                    req_id=f"parity-{name}-{dtype}-{pos_offset}",
                    start_token=pos_offset,
                    num_tokens=n_tokens,
                    block_ids_by_group=((1, 2, 3, 4), (10, 11)),
                    pages=(page_spec,),
                    loaded_group_ids=(0,),
                    unpopulated_swa_group_ids=(1,),
                )
                worker._execute_load_task(task)
                delta = pos_offset
                for layer in page.layers:
                    binding = worker._resolve_attention_binding(layer.layer_id)
                    assert binding is not None
                    k_ref, v_ref = page.dequantize_layer(layer)
                    if delta != 0:
                        k_ref = rebase_rope_keys_f32(
                            k_ref,
                            delta_pos=delta,
                            rope_dim=BOLT_GLOBAL_ROPE_DIM,
                            rope_base=BOLT_GLOBAL_ROPE_BASE,
                            rope_style="gemma4_proportional",
                        )
                    kv_ref = torch.cat(
                        [
                            torch.from_numpy(k_ref).to(dtype=dtype),
                            torch.from_numpy(v_ref).to(dtype=dtype),
                        ],
                        dim=-1,
                    )
                    # Extract written slots from blocks [1+pos_offset//16 : ...]
                    b0 = pos_offset // 16
                    cache = kv_caches[binding.layer_name]
                    got_blks = torch.cat(
                        [
                            cache[b + 1].transpose(0, 1)
                            for b in range(b0, b0 + n_tokens // 16)
                        ],
                        dim=0,
                    )
                    _assert_bit_exact(got_blks, kv_ref)

    # 2) MKKV TP=2 head-sharding parity (mixed v2 on bfloat16 & float16)
    blob_mix = dict(mkkv_variants)["mixed_v2"]
    page_mix = decode_mkkv(blob_mix)
    for dtype in (torch.bfloat16, torch.float16):
        for tp_rank in (0, 1):
            monkeypatch.setattr(
                mk_conn, "_get_tp_rank_and_size", lambda r=tp_rank: (r, 2)
            )
            cfg_tp = _make_hybrid_vllm_config(
                kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
                block_size=16,
            )
            global_layers_tp = [
                f"model.layers.{lid}.self_attn.attn" for lid in (5, 11, 17, 23)
            ]
            swa_layers_tp = [
                f"model.layers.{lid}.self_attn.attn" for lid in (0, 1, 2, 3, 4, 6)
            ]
            g_spec_tp = AttentionSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=BOLT_GLOBAL_HEAD_DIM,
                dtype=dtype,
            )
            s_spec_tp = AttentionSpec(
                block_size=32,
                num_kv_heads=1,
                head_size=BOLT_LOCAL_HEAD_DIM,
                dtype=dtype,
            )
            kv_cfg_tp, caches_tp = allocate_kv_caches(
                cfg_tp,
                [
                    make_kv_cache_group(
                        global_layers_tp, g_spec_tp, manager_cls=FullAttentionManager
                    ),
                    make_kv_cache_group(
                        swa_layers_tp,
                        s_spec_tp,
                        manager_config=SlidingWindowManager.config(sliding_window=512),
                    ),
                ],
                num_blocks=16,
                device="cpu",
            )
            worker_tp = MongrelKVConnector(cfg_tp, KVConnectorRole.WORKER, kv_cfg_tp)
            worker_tp.register_kv_caches(caches_tp)
            page_spec = mk_conn.MongrelKVPageLoadSpec(
                source_kind="file",
                token_offset=0,
                n_tokens=n_tokens,
                expected_sha256=compute_sha256_hex(blob_mix),
                expected_crc32=compute_crc32(blob_mix),
                magic=MONGREL_KV_MAGIC,
                path=str(tmp_path / "mixed_v2.mkkv"),
                captured_token_origin=0,
                scheduler_policy_digest=worker_tp._policy_digest,
            )
            task = mk_conn.MongrelKVLoadTask(
                req_id=f"parity-tp2-r{tp_rank}-{dtype}",
                start_token=0,
                num_tokens=n_tokens,
                block_ids_by_group=((1, 2), (10,)),
                pages=(page_spec,),
                loaded_group_ids=(0,),
                unpopulated_swa_group_ids=(1,),
            )
            worker_tp._execute_load_task(task)
            for layer in page_mix.layers:
                binding = worker_tp._resolve_attention_binding(layer.layer_id)
                assert binding is not None
                k_ref, v_ref = page_mix.dequantize_layer(layer)
                k_shard = k_ref[:, tp_rank : tp_rank + 1, :]
                v_shard = v_ref[:, tp_rank : tp_rank + 1, :]
                kv_ref = torch.cat(
                    [
                        torch.from_numpy(k_shard).to(dtype=dtype),
                        torch.from_numpy(v_shard).to(dtype=dtype),
                    ],
                    dim=-1,
                )
                cache = caches_tp[binding.layer_name]
                got_blks = torch.cat(
                    [cache[1].transpose(0, 1), cache[2].transpose(0, 1)], dim=0
                )
                _assert_bit_exact(got_blks, kv_ref)
    monkeypatch.setattr(mk_conn, "_get_tp_rank_and_size", lambda: (0, 1))

    # 3) MHSP (F16 & Q8_0) and CHSP (F16 & Q8_0) hybrid KV staging bit-exact parity
    for kv_type in (HybridKvType.F16, HybridKvType.Q8_0):
        qpage = _make_qwen4_page(n_pos=16, kv_type=kv_type, head_dim=64, has_mtp=0)
        qblob = qpage.encode(HybridRecurrentQuant.INT8_G32)
        qfile = tmp_path / f"q_{kv_type.name.lower()}.mhsp"
        qfile.write_bytes(qblob)

        cpage = _make_cascade_page(
            n_pos=16, kv_type=kv_type, head_dim=64, n_mamba=1, n_attn=1
        )
        cblob = cpage.encode(HybridRecurrentQuant.INT8_G32)
        cfile = tmp_path / f"c_{kv_type.name.lower()}.chsp"
        cfile.write_bytes(cblob)

        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            cfg_h = _make_hybrid_vllm_config(
                kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
                block_size=16,
            )
            attn_spec = AttentionSpec(
                block_size=16,
                num_kv_heads=2,
                head_size=64,
                dtype=dtype,
            )
            kv_cfg_h = KVCacheConfig(
                num_blocks=8,
                kv_cache_tensors=[],
                kv_cache_groups=[
                    make_kv_cache_group(["model.layers.0.self_attn.attn"], attn_spec)
                ],
            )
            cache_h = torch.zeros((8, 2, 16, 128), dtype=dtype)
            worker_h = MongrelKVConnector(cfg_h, KVConnectorRole.WORKER, kv_cfg_h)
            worker_h.register_kv_caches({"model.layers.0.self_attn.attn": cache_h})
            binding = worker_h._resolve_attention_binding(0)
            assert binding is not None

            # MHSP direct-dtype staging parity
            q_dec = decode_mhsp(qblob)
            q_layer = q_dec.layers[0]
            assert q_layer.k_bytes is not None and q_layer.v_bytes is not None
            _, _, _, _, staged_q = worker_h._stage_hybrid_kv_write(
                binding,
                q_layer.k_bytes,
                q_layer.v_bytes,
                kv_type=q_dec.header.kv_type,
                n_pos=16,
                n_kv_heads=2,
                head_dim=64,
                task=mk_conn.MongrelKVLoadTask(
                    req_id="mhsp-p",
                    start_token=0,
                    num_tokens=16,
                    block_ids_by_group=((1,),),
                    pages=(),
                    loaded_group_ids=(0,),
                ),
                tp_rank=0,
                tp_size=1,
                what_prefix="mhsp-parity",
                slot_idx_cache={},
            )
            k_ref_q = dequantize_hybrid_kv_to_f32(
                q_layer.k_bytes,
                kv_type=q_dec.header.kv_type,
                n_pos=16,
                n_kv_heads=2,
                head_dim=64,
                what="ref-k",
            )
            v_ref_q = dequantize_hybrid_kv_to_f32(
                q_layer.v_bytes,
                kv_type=q_dec.header.kv_type,
                n_pos=16,
                n_kv_heads=2,
                head_dim=64,
                what="ref-v",
            )
            ref_q = torch.cat(
                [
                    torch.from_numpy(k_ref_q).to(dtype=dtype),
                    torch.from_numpy(v_ref_q).to(dtype=dtype),
                ],
                dim=-1,
            )
            _assert_bit_exact(staged_q, ref_q)

            # CHSP direct-dtype staging parity
            c_dec = decode_chsp(cblob)
            c_layer = c_dec.attn_layers[0]
            _, _, _, _, staged_c = worker_h._stage_hybrid_kv_write(
                binding,
                c_layer.k_bytes,
                c_layer.v_bytes,
                kv_type=c_dec.header.kv_type,
                n_pos=16,
                n_kv_heads=2,
                head_dim=64,
                task=mk_conn.MongrelKVLoadTask(
                    req_id="chsp-p",
                    start_token=0,
                    num_tokens=16,
                    block_ids_by_group=((1,),),
                    pages=(),
                    loaded_group_ids=(0,),
                ),
                tp_rank=0,
                tp_size=1,
                what_prefix="chsp-parity",
                slot_idx_cache={},
            )
            k_ref_c = dequantize_hybrid_kv_to_f32(
                c_layer.k_bytes,
                kv_type=c_dec.header.kv_type,
                n_pos=16,
                n_kv_heads=2,
                head_dim=64,
                what="ref-ck",
            )
            v_ref_c = dequantize_hybrid_kv_to_f32(
                c_layer.v_bytes,
                kv_type=c_dec.header.kv_type,
                n_pos=16,
                n_kv_heads=2,
                head_dim=64,
                what="ref-cv",
            )
            ref_c = torch.cat(
                [
                    torch.from_numpy(k_ref_c).to(dtype=dtype),
                    torch.from_numpy(v_ref_c).to(dtype=dtype),
                ],
                dim=-1,
            )
            _assert_bit_exact(staged_c, ref_c)


def test_fast_path_rejects_nonfinite_overflow_toctou_and_eliminates_double_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify fast-path fail-closed guards:
    1) decode_mhsp / decode_chsp validate each KV tensor once (not twice).
    2) Direct-dtype MKKV & hybrid dequant reject NaN/Inf, BF16->FP16 overflow,
       INT8/INT4/Q8_0 scale overflow into FP16, and non-canonical INT8 -128.
    3) Scheduler->worker policy digest skips redundant manifest/sidecar re-read
       on worker while still failing closed on 1-byte TOCTOU tamper and falling
       back to full verify_page_security() on digest mismatch."""
    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector as mk_conn
    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page as mk_page

    # 1) Single-pass KV numeric validation in decode_mhsp and decode_chsp
    val_calls = 0
    orig_val = mk_page._validate_hybrid_kv_bytes_finite

    def _counting_val(*args, **kwargs):
        nonlocal val_calls
        val_calls += 1
        return orig_val(*args, **kwargs)

    monkeypatch.setattr(mk_page, "_validate_hybrid_kv_bytes_finite", _counting_val)
    qblob = _make_qwen4_page(n_pos=8, kv_type=HybridKvType.Q8_0, has_mtp=0).encode(
        HybridRecurrentQuant.INT8_G32
    )
    val_calls = 0
    decode_mhsp(qblob, validate_numeric=True)
    assert val_calls == 2  # 1 QSA layer x (K, V) = 2 (was 4 before fix)

    cblob = _make_cascade_page(
        n_pos=8, kv_type=HybridKvType.Q8_0, n_mamba=1, n_attn=2
    ).encode(HybridRecurrentQuant.INT8_G32)
    val_calls = 0
    decode_chsp(cblob, validate_numeric=True)
    assert val_calls == 4  # 2 attn layers x (K, V) = 4 (was 8 before fix)
    monkeypatch.setattr(mk_page, "_validate_hybrid_kv_bytes_finite", orig_val)

    # 2) Direct-dtype overflow & non-finite rejections (BF16->FP16, INT8, INT4, Q8_0)
    out_f16 = torch.empty((1, 1, 64), dtype=torch.float16)
    out_bf16 = torch.empty((1, 1, 64), dtype=torch.bfloat16)
    cpu_dev = torch.device("cpu")

    # BF16 NaN (0x7FC0) rejected
    bf16_nan = np.full((1, 1, 32), 0x7FC0, dtype="<u2").tobytes()
    with pytest.raises(MongrelKVCodecError, match="non-finite"):
        mk_conn._dequant_mkkv_tensor_into(
            bf16_nan,
            b"",
            KvQuantKind.BF16,
            (1, 1, 32),
            h0=0,
            h1=1,
            target_dtype=torch.bfloat16,
            target_device=cpu_dev,
            out_slice=out_bf16[:, :, :32],
            what="bf16-nan",
        )

    # BF16 value 65536.0 (0x4780) overflows FP16
    bf16_ovf = np.full((1, 1, 32), 0x4780, dtype="<u2").tobytes()
    with pytest.raises(MongrelKVCodecError, match="non-finite"):
        mk_conn._dequant_mkkv_tensor_into(
            bf16_ovf,
            b"",
            KvQuantKind.BF16,
            (1, 1, 32),
            h0=0,
            h1=1,
            target_dtype=torch.float16,
            target_device=cpu_dev,
            out_slice=out_f16[:, :, :32],
            what="bf16-fp16-ovf",
        )

    # INT8_G32 scale=600.0 * q=127 = 76200 > 65504 overflows FP16
    int8_q = np.full((1, 1, 32), 127, dtype=np.int8).tobytes()
    int8_s_big = np.array([600.0], dtype="<f2").tobytes()
    with pytest.raises(MongrelKVCodecError, match="non-finite"):
        mk_conn._dequant_mkkv_tensor_into(
            int8_q,
            int8_s_big,
            KvQuantKind.INT8_G32,
            (1, 1, 32),
            h0=0,
            h1=1,
            target_dtype=torch.float16,
            target_device=cpu_dev,
            out_slice=out_f16[:, :, :32],
            what="int8-fp16-ovf",
        )

    # INT8_G32 non-canonical -128 rejected
    int8_q_bad = np.full((1, 1, 32), -128, dtype=np.int8).tobytes()
    int8_s_ok = np.array([1.0], dtype="<f2").tobytes()
    with pytest.raises(MongrelKVCodecError, match="-128"):
        mk_conn._dequant_mkkv_tensor_into(
            int8_q_bad,
            int8_s_ok,
            KvQuantKind.INT8_G32,
            (1, 1, 32),
            h0=0,
            h1=1,
            target_dtype=torch.bfloat16,
            target_device=cpu_dev,
            out_slice=out_bf16[:, :, :32],
            what="int8-neg128",
        )

    # INT4_G32 scale=10000.0 * q=7 = 70000 > 65504 overflows FP16
    # Two's-complement nibble 0x7 == +7 -> byte 0x77 unpacks to (+7, +7)
    int4_q = np.full((1, 1, 16), 0x77, dtype=np.uint8).tobytes()
    int4_s_big = np.array([10000.0], dtype="<f2").tobytes()
    with pytest.raises(MongrelKVCodecError, match="non-finite"):
        mk_conn._dequant_mkkv_tensor_into(
            int4_q,
            int4_s_big,
            KvQuantKind.INT4_G32,
            (1, 1, 32),
            h0=0,
            h1=1,
            target_dtype=torch.float16,
            target_device=cpu_dev,
            out_slice=out_f16[:, :, :32],
            what="int4-fp16-ovf",
        )

    # Hybrid F16 NaN and Q8_0 Inf scale + FP16 overflow rejected
    f16_nan = np.full((1, 1, 32), 0x7E00, dtype="<u2").tobytes()
    with pytest.raises(MongrelKVCodecError, match="non-finite"):
        mk_conn._dequant_hybrid_kv_into(
            f16_nan,
            HybridKvType.F16,
            (1, 1, 32),
            h0=0,
            h1=1,
            target_dtype=torch.float16,
            target_device=cpu_dev,
            out_slice=out_f16[:, :, :32],
            what="f16-nan",
        )
    q8_ovf = np.empty((1, 34), dtype=np.uint8)
    q8_ovf[:, :2] = np.array([600.0], dtype="<f2").view(np.uint8)
    q8_ovf[:, 2:] = np.full((1, 32), 127, dtype=np.int8).view(np.uint8)
    with pytest.raises(MongrelKVCodecError, match="non-finite"):
        mk_conn._dequant_hybrid_kv_into(
            q8_ovf.tobytes(),
            HybridKvType.Q8_0,
            (1, 1, 32),
            h0=0,
            h1=1,
            target_dtype=torch.float16,
            target_device=cpu_dev,
            out_slice=out_f16[:, :, :32],
            what="q8-fp16-ovf",
        )

    # 3) Worker skips redundant manifest/sidecar re-read when scheduler digest
    #    matches, still catches 1-byte TOCTOU tamper, and falls back on mismatch
    hmac_key = b"fast-path-hmac-key"
    raw_doc = b"grounded document for single-pass worker verify"
    layers_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=16, seed=71)
    blob = encode_mkkv_v1(
        scope="fa_5_11_17_23", quant=KvQuantKind.BF16, n_tokens=16, layers_kv=layers_kv
    )
    (tmp_path / "doc.mkkv").write_bytes(blob)
    (tmp_path / "doc.raw").write_bytes(raw_doc)
    manifest = _make_canonical_manifest(
        blob=blob,
        raw_bytes=raw_doc,
        layer_set=[5, 11, 17, 23],
        shape=[4, 16, 2],
        dtype="bf16",
        quantization="bf16",
        hmac_key=hmac_key,
    )
    (tmp_path / "doc.manifest.json").write_text(json.dumps(manifest))

    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "manifest_hmac_key_hex": hmac_key.hex(),
            "require_manifest": True,
            "require_checksum": True,
        },
        block_size=16,
    )
    kv_cfg, kv_caches = _make_bolt_hybrid_kv_cache_config(
        cfg, num_blocks=16, dtype=torch.bfloat16
    )
    sched = _make_hybrid_scheduler(cfg, kv_cfg)
    worker = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    sec_calls = 0
    orig_sec = mk_conn.verify_page_security

    def _counting_sec(*args, **kwargs):
        nonlocal sec_calls
        sec_calls += 1
        return orig_sec(*args, **kwargs)

    monkeypatch.setattr(mk_conn, "verify_page_security", _counting_sec)

    req = create_request(num_tokens=32, max_tokens=1)
    req.kv_transfer_params = {"mongrel_kv_page": "doc.mkkv"}
    sched.add_request(req)
    out = sched.schedule()
    assert sec_calls == 1  # scheduler verified once
    meta = out.kv_connector_metadata
    assert isinstance(meta, MongrelKVConnectorMetadata) and len(meta.loads) == 1
    assert meta.loads[0].pages[0].scheduler_policy_digest == worker._policy_digest

    worker.bind_connector_metadata(meta)
    worker.start_load_kv(_make_dummy_forward_context())
    xfer = worker.get_transfer_results(set())
    worker.clear_connector_metadata()
    assert not xfer.failed_sync_recving
    # Worker used SHA-256 TOCTOU fast path without re-reading manifest!
    assert sec_calls == 1

    # Policy digest mismatch forces full verify_page_security fallback on worker
    mismatched_spec = replace(meta.loads[0].pages[0], scheduler_policy_digest="0" * 64)
    worker._read_and_verify_page_on_worker(mismatched_spec)
    assert sec_calls == 2

    # Single-byte TOCTOU tamper on disk still fails closed on fast path
    tampered = bytearray(blob)
    tampered[-1] ^= 0x01
    (tmp_path / "doc.mkkv").write_bytes(bytes(tampered))
    with pytest.raises(MongrelKVSecurityError, match="SHA-256 mismatch"):
        worker._read_and_verify_page_on_worker(meta.loads[0].pages[0])


def test_vectorized_slot_indices_and_swa_zero_plan_parity():
    """Verify vectorized _compute_attn_slot_indices and
    _collect_unpopulated_zero_plan match exact elementwise references."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector import (
        NULL_BLOCK_ID,
    )

    gblocks = (5, 9, 2, 14, 7, 11)
    for group_bs, kernel_bs in ((16, 16), (32, 16), (32, 32)):
        blocks_per_page = group_bs // kernel_bs
        for start_tok in (0, 5, 16, 23, 32):
            for n_tok in (1, 13, 32, 45):
                if start_tok + n_tok > len(gblocks) * group_bs:
                    continue
                kblk_ids, slot_offs = MongrelKVConnector._compute_attn_slot_indices(
                    None,  # type: ignore[arg-type]
                    gblocks,
                    group_bs,
                    kernel_bs,
                    start_tok,
                    n_tok,
                    128,
                )
                exp_k, exp_s = [], []
                for pos in range(start_tok, start_tok + n_tok):
                    lidx = pos // group_bs
                    loff = pos % group_bs
                    exp_k.append(gblocks[lidx] * blocks_per_page + loff // kernel_bs)
                    exp_s.append(loff % kernel_bs)
                assert kblk_ids.tolist() == exp_k
                assert slot_offs.tolist() == exp_s

    # Vectorized SWA zero plan parity with NULL_BLOCK_ID + mid-block start_token
    gblocks_null = (3, NULL_BLOCK_ID, 6, 8)
    whole_ids, boundary_spans = MongrelKVConnector._collect_unpopulated_zero_plan(
        gblocks_null,
        group_block_size=32,
        start_token=7,
        num_kblocks=64,
        kernel_bs=16,
    )
    # Block 3 -> kblocks 6 (slots 7..15 boundary), 7 (whole); NULL skipped;
    # Block 6 -> kblocks 12, 13 (whole); Block 8 -> kblocks 16, 17 (whole)
    assert boundary_spans == ((6, 7),)
    assert whole_ids is not None and whole_ids.tolist() == [7, 12, 13, 16, 17]


# ---------------------------------------------------------------------------
# 15. Generic global scope (scope_id=8) & Gemma 4 30L / 60L / E2B support
# ---------------------------------------------------------------------------


def _make_gemma4_model_kv_caches(
    vllm_config: Any,
    *,
    num_layers: int,
    global_layer_ids: Sequence[int],
    global_kv_heads: int,
    swa_kv_heads: int,
    global_head_dim: int = 512,
    swa_head_dim: int = 256,
    global_block_size: int = 32,
    swa_block_size: int = 16,
    num_blocks: int = 32,
    dtype: torch.dtype = torch.bfloat16,
    shared_kv_layers: dict[int, int] | None = None,
) -> tuple[KVCacheConfig, KVCacheViews]:
    """Build a realistic Gemma 4 hybrid KV cache layout (26B-A4B 30L, 31B 60L,
    E2B 35L, or E4B 42L) with optional cross-layer KV sharing."""
    from vllm.v1.worker.utils import add_kv_sharing_layers_to_kv_cache_groups

    shared_map = shared_kv_layers or {}
    global_set = set(global_layer_ids)
    owning_global = [
        f"model.layers.{lid}.self_attn.attn"
        for lid in sorted(global_set)
        if lid not in shared_map
    ]
    owning_swa = [
        f"model.layers.{lid}.self_attn.attn"
        for lid in range(num_layers)
        if lid not in global_set and lid not in shared_map
    ]
    g_spec = AttentionSpec(
        block_size=global_block_size,
        num_kv_heads=global_kv_heads,
        head_size=global_head_dim,
        dtype=dtype,
    )
    s_spec = AttentionSpec(
        block_size=swa_block_size,
        num_kv_heads=swa_kv_heads,
        head_size=swa_head_dim,
        dtype=dtype,
    )
    max_page = max(g_spec.page_size_bytes, s_spec.page_size_bytes)
    if g_spec.page_size_bytes < max_page:
        g_spec = replace(g_spec, page_size_padded=max_page)
    if s_spec.page_size_bytes < max_page:
        s_spec = replace(s_spec, page_size_padded=max_page)

    groups = [
        make_kv_cache_group(owning_global, g_spec, manager_cls=FullAttentionManager),
        make_kv_cache_group(
            owning_swa,
            s_spec,
            manager_config=SlidingWindowManager.config(sliding_window=512),
        ),
    ]
    kv_cfg, kv_caches = allocate_kv_caches(
        vllm_config, groups, num_blocks=num_blocks, device="cpu"
    )
    if shared_map:
        name_map = {
            f"model.layers.{consumer}.self_attn.attn": (
                f"model.layers.{donor}.self_attn.attn"
            )
            for consumer, donor in shared_map.items()
        }
        add_kv_sharing_layers_to_kv_cache_groups(name_map, kv_cfg.kv_cache_groups)
        for consumer_name, donor_name in name_map.items():
            kv_caches[consumer_name] = kv_caches[donor_name]
    return kv_cfg, kv_caches


def _make_synthetic_layer_kv(
    layer_ids: Sequence[int],
    *,
    n_tokens: int,
    n_kv_heads: int,
    head_dim: int = 512,
    seed: int = 17,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    return {
        lid: (
            rng.normal(0.0, 0.5, size=(n_tokens, n_kv_heads, head_dim)).astype(
                np.float32
            ),
            rng.normal(0.0, 0.5, size=(n_tokens, n_kv_heads, head_dim)).astype(
                np.float32
            ),
        )
        for lid in layer_ids
    }


def test_mkkv_generic_global_scope_id_8_codec_contract_and_negative_cases():
    """Verify canonical wire contract and fail-closed negative tests for
    MKKV scope_id=8 ('generic_global') across v1 and v2."""
    assert SCOPE_TO_WIRE_ID[SCOPE_GENERIC_GLOBAL] == SCOPE_ID_GENERIC_GLOBAL == 8
    assert WIRE_ID_TO_SCOPE[8] == SCOPE_GENERIC_GLOBAL
    assert scope_has_local_layers(SCOPE_GENERIC_GLOBAL) is False
    assert scope_has_local_layers("fa_5_11_17_23") is False
    assert scope_has_local_layers("fa_plus_22") is True
    with pytest.raises(MongrelKVCodecError, match="Unknown MKKV scope"):
        scope_has_local_layers("no_such_scope")

    # Roundtrip arbitrary non-Bolt ascending global layers (v1 BF16 & v2 mixed)
    lids = (4, 9, 14, 29, 59)
    n_tokens, n_kv_heads, head_dim = 4, 4, 512
    layers_kv = _make_synthetic_layer_kv(
        lids, n_tokens=n_tokens, n_kv_heads=n_kv_heads, head_dim=head_dim, seed=401
    )
    blob_v1 = encode_mkkv_v1(
        scope=SCOPE_GENERIC_GLOBAL,
        quant=KvQuantKind.BF16,
        n_tokens=n_tokens,
        layers_kv=layers_kv,
        n_kv_heads=n_kv_heads,
    )
    dec_v1 = decode_mkkv(blob_v1, strict_bolt_geometry=False)
    assert dec_v1.version == 1
    assert dec_v1.scope == SCOPE_GENERIC_GLOBAL
    assert dec_v1.scope_id == 8
    assert dec_v1.layer_ids == lids
    assert dec_v1.has_local_layers is False
    assert all(layer.is_global for layer in dec_v1.layers)

    lquants = {
        4: KvQuantKind.INT4_G32,
        9: KvQuantKind.INT4_G32,
        14: KvQuantKind.INT8_G32,
        29: KvQuantKind.INT4_G32,
        59: KvQuantKind.BF16,
    }
    blob_v2 = encode_mkkv_v2(
        scope=SCOPE_GENERIC_GLOBAL,
        n_tokens=n_tokens,
        layers_kv=layers_kv,
        layer_quants=lquants,
        n_kv_heads=n_kv_heads,
    )
    dec_v2 = decode_mkkv(blob_v2, strict_bolt_geometry=False)
    assert dec_v2.version == 2
    assert dec_v2.scope == SCOPE_GENERIC_GLOBAL
    assert dec_v2.scope_id == 8
    assert dec_v2.layer_ids == lids
    assert dec_v2.has_local_layers is False
    assert all(layer.is_global for layer in dec_v2.layers)
    assert {layer.layer_id: layer.quant for layer in dec_v2.layers} == lquants

    # strict_bolt_geometry=True rejects scope_id=8 in encode and decode
    with pytest.raises(MongrelKVCodecError, match="strict_bolt_geometry"):
        decode_mkkv(blob_v1, strict_bolt_geometry=True)
    with pytest.raises(MongrelKVCodecError, match="strict_bolt_geometry"):
        decode_mkkv(blob_v2, strict_bolt_geometry=True)
    with pytest.raises(MongrelKVCodecError, match="strict_bolt_geometry"):
        encode_mkkv_v1(
            scope=SCOPE_GENERIC_GLOBAL,
            quant=KvQuantKind.BF16,
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            n_kv_heads=BOLT_KV_HEADS,
            strict_bolt_geometry=True,
        )
    with pytest.raises(MongrelKVCodecError, match="strict_bolt_geometry"):
        encode_mkkv_v2(
            scope=SCOPE_GENERIC_GLOBAL,
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            layer_quants=lquants,
            n_kv_heads=BOLT_KV_HEADS,
            strict_bolt_geometry=True,
        )

    # n_layers == 0 rejected in encode and wire decode
    with pytest.raises(MongrelKVCodecError, match="1..=64"):
        encode_mkkv_v1(
            scope=SCOPE_GENERIC_GLOBAL,
            quant=KvQuantKind.BF16,
            n_tokens=1,
            layers_kv={},
            n_kv_heads=2,
        )
    with pytest.raises(MongrelKVCodecError, match="1..=64"):
        encode_mkkv_v2(
            scope=SCOPE_GENERIC_GLOBAL,
            n_tokens=1,
            layers_kv={},
            layer_quants={},
            n_kv_heads=2,
        )
    hdr_zero = struct.pack(
        MONGREL_KV_HEADER_FMT, MONGREL_KV_MAGIC, 1, 8, 0, 0, 2, 1, 0, 0
    )
    with pytest.raises(MongrelKVCodecError, match="1..=64"):
        decode_mkkv(hdr_zero)

    # n_layers == 65 (> MAX_MONGREL_KV_LAYERS=64) rejected in encode and decode
    kv_65 = _make_synthetic_layer_kv(
        range(MAX_MONGREL_KV_LAYERS + 1),
        n_tokens=1,
        n_kv_heads=1,
        head_dim=32,
        seed=402,
    )
    with pytest.raises(MongrelKVCodecError, match="1..=64"):
        encode_mkkv_v1(
            scope=SCOPE_GENERIC_GLOBAL,
            quant=KvQuantKind.BF16,
            n_tokens=1,
            layers_kv=kv_65,
            n_kv_heads=1,
        )
    with pytest.raises(MongrelKVCodecError, match="1..=64"):
        encode_mkkv_v2(
            scope=SCOPE_GENERIC_GLOBAL,
            n_tokens=1,
            layers_kv=kv_65,
            layer_quants={lid: KvQuantKind.BF16 for lid in kv_65},
            n_kv_heads=1,
        )
    hdr_65 = struct.pack(
        MONGREL_KV_HEADER_FMT,
        MONGREL_KV_MAGIC,
        2,
        8,
        MONGREL_KV_QUANT_MIXED_V2,
        0,
        1,
        1,
        MAX_MONGREL_KV_LAYERS + 1,
        0,
    )
    with pytest.raises(MongrelKVCodecError, match="1..=64"):
        decode_mkkv(hdr_65)

    # Hand-crafted wire negative tests for scope_id=8:
    # unsorted layer IDs, duplicate layer IDs, v1 is_global=0 and is_global=2,
    # v2 layer_quant_id=0, v2 reserved0/reserved1 != 0.
    zero_bf16 = bytes(1 * 1 * 32 * 2)  # 64 B

    def _raw_v1_two_layers(lid0: int, lid1: int, *, g0: int = 1, g1: int = 1) -> bytes:
        hdr = struct.pack(
            MONGREL_KV_HEADER_FMT, MONGREL_KV_MAGIC, 1, 8, 0, 0, 1, 1, 2, 0
        )
        d0 = struct.pack(MONGREL_KV_V1_DESC_FMT, lid0, 32, g0, 0, 64, 64, 0, 0)
        d1 = struct.pack(MONGREL_KV_V1_DESC_FMT, lid1, 32, g1, 0, 64, 64, 0, 0)
        return hdr + d0 + zero_bf16 + zero_bf16 + d1 + zero_bf16 + zero_bf16

    def _raw_v2_two_layers(
        lid0: int,
        lid1: int,
        *,
        q0: int = 1,
        r0: int = 0,
        r1: int = 0,
    ) -> bytes:
        hdr = struct.pack(
            MONGREL_KV_HEADER_FMT,
            MONGREL_KV_MAGIC,
            2,
            8,
            MONGREL_KV_QUANT_MIXED_V2,
            0,
            1,
            1,
            2,
            0,
        )
        d0 = struct.pack(MONGREL_KV_V2_DESC_FMT, lid0, 32, q0, 0, r0, r1, 64, 64, 0, 0)
        d1 = struct.pack(MONGREL_KV_V2_DESC_FMT, lid1, 32, 1, 0, 0, 0, 64, 64, 0, 0)
        return hdr + d0 + zero_bf16 + zero_bf16 + d1 + zero_bf16 + zero_bf16

    assert decode_mkkv(_raw_v1_two_layers(5, 29)).layer_ids == (5, 29)
    assert decode_mkkv(_raw_v2_two_layers(5, 29)).layer_ids == (5, 29)

    for bad_blob, pat in (
        (_raw_v1_two_layers(29, 5), "strictly greater"),
        (_raw_v1_two_layers(5, 5), "strictly greater"),
        (_raw_v2_two_layers(29, 5), "strictly greater"),
        (_raw_v2_two_layers(5, 5), "strictly greater"),
        (_raw_v1_two_layers(5, 29, g0=0), "is_global"),
        (_raw_v1_two_layers(5, 29, g1=2), "is_global"),
        (_raw_v2_two_layers(5, 29, q0=0), "layer_quant_id"),
        (_raw_v2_two_layers(5, 29, r0=1), "reserved"),
        (_raw_v2_two_layers(5, 29, r1=1), "reserved"),
    ):
        with pytest.raises(MongrelKVCodecError, match=pat):
            decode_mkkv(bad_blob)


def test_gemma4_26b_a4b_30l_generic_global_fail_closed_and_roundtrip(tmp_path: Path):
    """Gemma 4 26B-A4B (30L): 5 global layers [5,11,17,23,29] (n_kv_heads=2,
    head_dim=512) + 25 SWA layers (n_kv_heads=8, head_dim=256).

    Verifies:
    1) Real Gemma4TextConfig RoPE discovery returns
       ('gemma4_proportional', 128, 1_000_000.0).
    2) Injecting 24L fa_5_11_17_23 FAILS CLOSED on both scheduler and worker
       with missing layer [29] and ZERO mutation of layer 29!
    3) Default capture (omitted scope), scope='auto', and scope='generic_global'
       produce scope_id=8 covering all 5 global layers.
    4) Roundtrip extraction & re-injection for v2 mixed l29q8_restq4 AND v1 BF16
       hydrates all 5 global layers bit-exactly, compacts/zeroes all 25 SWA
       layers, and passes non-zero pos_offset RoPE rebasing!"""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    global_lids = (5, 11, 17, 23, 29)
    swa_lids = tuple(i for i in range(30) if i not in global_lids)
    cap_dir = tmp_path / "gemma4_26b"
    cap_dir.mkdir()

    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(cap_dir)],
            "allowed_capture_dirs": [str(cap_dir)],
        },
        block_size=16,
    )
    hf_26b = Gemma4TextConfig(
        num_hidden_layers=30,
        hidden_size=2816,
        num_attention_heads=16,
        num_key_value_heads=8,
        num_global_key_value_heads=2,
        head_dim=256,
        global_head_dim=512,
        attention_k_eq_v=True,
        num_kv_shared_layers=0,
        enable_moe_block=True,
    )
    cfg.model_config.hf_config = hf_26b
    cfg.model_config.hf_text_config = hf_26b

    kv_cfg, src_caches = _make_gemma4_model_kv_caches(
        cfg,
        num_layers=30,
        global_layer_ids=global_lids,
        global_kv_heads=2,
        swa_kv_heads=8,
        global_block_size=32,
        swa_block_size=16,
        num_blocks=32,
        dtype=torch.float32,
    )
    sched = _make_hybrid_scheduler(cfg, kv_cfg)
    assert isinstance(sched.connector, MongrelKVConnector)
    worker = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(src_caches)

    # 1) Real Gemma4TextConfig RoPE discovery (no heterogeneous attr crash!)
    for conn in (sched.connector, worker):
        summary = conn.discovered_architecture_summary()
        assert summary["full_attention_layers"] == list(global_lids)
        assert len(summary["swa_attention_layers"]) == 25
        assert summary["default_rope_style"] == "gemma4_proportional"
        assert summary["default_rope_dim"] == 128
        assert summary["default_rope_base"] == 1_000_000.0

    # 2) Injecting 24L fa_5_11_17_23 FAILS CLOSED and NEVER zeroes layer 29!
    bolt_24l_kv = _make_bolt_synthetic_kv(
        scope="fa_5_11_17_23", n_tokens=32, n_kv_heads=2, seed=501
    )
    bolt_24l_blob = encode_mkkv_v1(
        scope="fa_5_11_17_23",
        quant=KvQuantKind.BF16,
        n_tokens=32,
        layers_kv=bolt_24l_kv,
        n_kv_heads=2,
    )
    (cap_dir / "bolt_24l.mkkv").write_bytes(bolt_24l_blob)

    req_bad = create_request(num_tokens=40, max_tokens=1)
    req_bad.kv_transfer_params = {"mongrel_kv_page": "bolt_24l.mkkv"}
    with pytest.raises(MongrelKVCodecError, match=r"\[29\].*generic_global"):
        sched.add_request(req_bad)

    # Even direct worker execution fails closed before mutating layer 29!
    src_caches["model.layers.29.self_attn.attn"][1].fill_(9.25)
    direct_bad_task = MongrelKVLoadTask(
        req_id="26b-bad-24l",
        start_token=0,
        num_tokens=32,
        block_ids_by_group=((1,), (2,)),
        pages=(
            MongrelKVPageLoadSpec(
                source_kind="file",
                token_offset=0,
                n_tokens=32,
                expected_sha256=compute_sha256_hex(bolt_24l_blob),
                expected_crc32=compute_crc32(bolt_24l_blob),
                magic=MONGREL_KV_MAGIC,
                path=str(cap_dir / "bolt_24l.mkkv"),
                scheduler_policy_digest=worker._policy_digest,
            ),
        ),
        loaded_group_ids=(0,),
        unpopulated_swa_group_ids=(1,),
    )
    with pytest.raises(MongrelKVCodecError, match=r"\[29\].*generic_global"):
        worker._execute_load_task(direct_bad_task)
    assert torch.all(src_caches["model.layers.29.self_attn.attn"][1] == 9.25)

    # 3) Capture with OMITTED scope defaults to generic_global (scope_id=8) with
    #    v2 mixed quant l29q8_restq4 AND direct extract_mkkv_page(scope='auto')
    n_tokens = 32
    l29q8_restq4 = {
        5: "int4_g32",
        11: "int4_g32",
        17: "int4_g32",
        23: "int4_g32",
        29: "int8_g32",
    }
    req_cap = create_request(num_tokens=n_tokens, max_tokens=1)
    req_cap.kv_transfer_params = {
        "mongrel_kv_capture": {
            "format": "mkkv",
            # scope intentionally omitted -> auto-resolves to "generic_global"!
            "version": 2,
            "layer_quants": l29q8_restq4,
            "output_path": "gemma4_26b_l29q8.mkkv",
        }
    }
    sched.add_request(req_cap)
    cap_out = sched.schedule()
    assert isinstance(cap_out.kv_connector_metadata, MongrelKVConnectorMetadata)
    assert len(cap_out.kv_connector_metadata.captures) == 1
    assert cap_out.kv_connector_metadata.captures[0].scope == SCOPE_GENERIC_GLOBAL

    cap_gblk = cap_out.scheduled_new_reqs[0].block_ids[0][0]
    syn_30l = _make_synthetic_layer_kv(
        global_lids, n_tokens=n_tokens, n_kv_heads=2, head_dim=512, seed=502
    )
    for lid, (k_arr, v_arr) in syn_30l.items():
        kv_cat = np.concatenate([k_arr, v_arr], axis=-1)
        src_caches[f"model.layers.{lid}.self_attn.attn"][cap_gblk] = torch.from_numpy(
            np.ascontiguousarray(kv_cat.transpose(1, 0, 2))
        )

    worker.bind_connector_metadata(cap_out.kv_connector_metadata)
    worker.wait_for_save()
    worker.clear_connector_metadata()

    blob_v2 = (cap_dir / "gemma4_26b_l29q8.mkkv").read_bytes()
    dec_v2 = decode_mkkv(blob_v2)
    assert dec_v2.version == 2
    assert dec_v2.scope == SCOPE_GENERIC_GLOBAL
    assert dec_v2.scope_id == 8
    assert dec_v2.layer_ids == global_lids
    assert dec_v2.has_local_layers is False
    assert {la.layer_id: la.quant.value for la in dec_v2.layers} == l29q8_restq4

    # Also test direct extract_mkkv_page(scope="auto") for v1 BF16
    blob_v1 = worker.extract_mkkv_page(
        ((cap_gblk,), (1,)),
        scope="auto",
        n_tokens=n_tokens,
        version=1,
        quant=KvQuantKind.BF16,
    )
    dec_v1 = decode_mkkv(blob_v1)
    assert dec_v1.version == 1
    assert dec_v1.scope == SCOPE_GENERIC_GLOBAL
    assert dec_v1.scope_id == 8
    assert dec_v1.layer_ids == global_lids
    (cap_dir / "gemma4_26b_bf16.mkkv").write_bytes(blob_v1)

    # 4) Re-inject BOTH v2 l29q8_restq4 (at pos_offset=0) AND v1 BF16 (with
    #    non-zero pos_offset=32 RoPE rebasing) into clean caches!
    for fname, blob, pos_off in (
        ("gemma4_26b_l29q8.mkkv", blob_v2, 0),
        ("gemma4_26b_bf16.mkkv", blob_v1, 32),
    ):
        kv_cfg2, dst_caches = _make_gemma4_model_kv_caches(
            cfg,
            num_layers=30,
            global_layer_ids=global_lids,
            global_kv_heads=2,
            swa_kv_heads=8,
            global_block_size=32,
            swa_block_size=16,
            num_blocks=32,
            dtype=torch.float32,
        )
        sched2 = _make_hybrid_scheduler(cfg, kv_cfg2)
        worker2 = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg2)
        worker2.register_kv_caches(dst_caches)

        if pos_off == 0:
            req_load = create_request(num_tokens=n_tokens + 4, max_tokens=1)
            req_load.kv_transfer_params = {"mongrel_kv_page": fname, "pos_offset": 0}
            sched2.add_request(req_load)
            assert req_load.sparse_kv_group_skips == {1: n_tokens}
            out2 = sched2.schedule()
            g_blks = out2.scheduled_new_reqs[0].block_ids[0]
            swa_blks = out2.scheduled_new_reqs[0].block_ids[1]
            # Seed SWA blocks with sentinel + NaN to verify clean zeroing!
            for slid in swa_lids:
                for sb in swa_blks:
                    dst_caches[f"model.layers.{slid}.self_attn.attn"][sb].fill_(4.5)
                    dst_caches[f"model.layers.{slid}.self_attn.attn"][sb, 0, 0, 0] = (
                        float("nan")
                    )
            worker2.bind_connector_metadata(out2.kv_connector_metadata)
            worker2.start_load_kv(_make_dummy_forward_context())
            xfer2 = worker2.get_transfer_results(set())
            worker2.clear_connector_metadata()
            assert not xfer2.failed_sync_recving
            target_gblk = g_blks[0]
            for slid in swa_lids:
                assert torch.all(
                    dst_caches[f"model.layers.{slid}.self_attn.attn"][swa_blks] == 0.0
                )
        else:
            # Non-zero pos_offset=32 RoPE rebasing into global block index 1
            for lid in global_lids:
                dst_caches[f"model.layers.{lid}.self_attn.attn"][1].fill_(2.5)
            for slid in swa_lids:
                dst_caches[f"model.layers.{slid}.self_attn.attn"][10].fill_(3.5)
            rebase_task = MongrelKVLoadTask(
                req_id="26b-rope-offset-32",
                start_token=pos_off,
                num_tokens=n_tokens,
                block_ids_by_group=((1, 2), (9, 10)),
                pages=(
                    MongrelKVPageLoadSpec(
                        source_kind="file",
                        token_offset=pos_off,
                        n_tokens=n_tokens,
                        expected_sha256=compute_sha256_hex(blob),
                        expected_crc32=compute_crc32(blob),
                        magic=MONGREL_KV_MAGIC,
                        path=str(cap_dir / fname),
                        captured_token_origin=0,
                        rope_style=worker2._default_rope_style,
                        rope_dim=worker2._default_rope_dim,
                        rope_base=worker2._default_rope_base,
                        scheduler_policy_digest=worker2._policy_digest,
                    ),
                ),
                loaded_group_ids=(0,),
                unpopulated_swa_group_ids=(1,),
            )
            worker2._execute_load_task(rebase_task)
            target_gblk = 2
            # Warmed prefix block 1 untouched; continuation SWA block 10 zeroed
            for lid in global_lids:
                assert torch.all(
                    dst_caches[f"model.layers.{lid}.self_attn.attn"][1] == 2.5
                )

        parsed_ref = decode_mkkv(blob)
        for layer in parsed_ref.layers:
            k_ref, v_ref = parsed_ref.dequantize_layer(layer)
            if pos_off > 0:
                k_ref = rebase_rope_keys_f32(
                    k_ref,
                    delta_pos=pos_off,
                    rope_dim=128,
                    rope_base=1_000_000.0,
                    rope_style="gemma4_proportional",
                )
            cache = dst_caches[f"model.layers.{layer.layer_id}.self_attn.attn"]
            got_k = cache[target_gblk, :, :, :512].transpose(0, 1)
            got_v = cache[target_gblk, :, :, 512:].transpose(0, 1)
            assert torch.equal(got_k, torch.from_numpy(k_ref)), (
                f"26B-A4B L{layer.layer_id} K mismatch (pos_offset={pos_off})"
            )
            assert torch.equal(got_v, torch.from_numpy(v_ref)), (
                f"26B-A4B L{layer.layer_id} V mismatch (pos_offset={pos_off})"
            )


def test_gemma4_31b_60l_generic_global_fail_closed_and_roundtrip(tmp_path: Path):
    """Gemma 4 31B (60L): 10 global layers [5,11,17,23,29,35,41,47,53,59]
    (n_kv_heads=4, head_dim=512) + 50 SWA layers (n_kv_heads=16, head_dim=256).

    Verifies:
    1) Real Gemma4TextConfig RoPE discovery returns
       ('gemma4_proportional', 128, 1_000_000.0).
    2) Injecting 24L fa_5_11_17_23 FAILS CLOSED naming missing layers
       [29, 35, 41, 47, 53, 59] with ZERO corruption on both scheduler & worker!
    3) Extracting & re-injecting generic_global (scope_id=8) hydrates ALL 10
       global layers [5..59] accurately and leaves all 50 SWA layers compacted."""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    global_lids = (5, 11, 17, 23, 29, 35, 41, 47, 53, 59)
    swa_lids = tuple(i for i in range(60) if i not in global_lids)
    cap_dir = tmp_path / "gemma4_31b"
    cap_dir.mkdir()

    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(cap_dir)],
            "allowed_capture_dirs": [str(cap_dir)],
        },
        block_size=16,
    )
    hf_31b = Gemma4TextConfig(
        num_hidden_layers=60,
        hidden_size=5376,
        num_attention_heads=32,
        num_key_value_heads=16,
        num_global_key_value_heads=4,
        head_dim=256,
        global_head_dim=512,
        attention_k_eq_v=True,
        num_kv_shared_layers=0,
    )
    cfg.model_config.hf_config = hf_31b
    cfg.model_config.hf_text_config = hf_31b

    kv_cfg, src_caches = _make_gemma4_model_kv_caches(
        cfg,
        num_layers=60,
        global_layer_ids=global_lids,
        global_kv_heads=4,
        swa_kv_heads=16,
        global_block_size=32,
        swa_block_size=16,
        num_blocks=16,
        dtype=torch.bfloat16,
    )
    sched = _make_hybrid_scheduler(cfg, kv_cfg)
    assert isinstance(sched.connector, MongrelKVConnector)
    worker = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(src_caches)

    summary = worker.discovered_architecture_summary()
    assert summary["full_attention_layers"] == list(global_lids)
    assert len(summary["swa_attention_layers"]) == 50
    assert summary["default_rope_style"] == "gemma4_proportional"
    assert summary["default_rope_dim"] == 128
    assert summary["default_rope_base"] == 1_000_000.0

    # Injecting 24L fa_5_11_17_23 (with 4 heads) FAILS CLOSED with exact missing IDs
    kv_24l = _make_bolt_synthetic_kv(
        scope="fa_5_11_17_23", n_tokens=32, n_kv_heads=4, seed=601
    )
    blob_24l = encode_mkkv_v1(
        scope="fa_5_11_17_23",
        quant=KvQuantKind.BF16,
        n_tokens=32,
        layers_kv=kv_24l,
        n_kv_heads=4,
    )
    (cap_dir / "bolt_24l_4h.mkkv").write_bytes(blob_24l)

    req_bad = create_request(num_tokens=40, max_tokens=1)
    req_bad.kv_transfer_params = {"mongrel_kv_page": "bolt_24l_4h.mkkv"}
    with pytest.raises(
        MongrelKVCodecError,
        match=r"\[29, 35, 41, 47, 53, 59\].*generic_global",
    ):
        sched.add_request(req_bad)

    for hi_lid in (29, 35, 41, 47, 53, 59):
        src_caches[f"model.layers.{hi_lid}.self_attn.attn"][1].fill_(5.5)
    bad_worker_task = MongrelKVLoadTask(
        req_id="31b-bad-24l",
        start_token=0,
        num_tokens=32,
        block_ids_by_group=((1,), (2,)),
        pages=(
            MongrelKVPageLoadSpec(
                source_kind="file",
                token_offset=0,
                n_tokens=32,
                expected_sha256=compute_sha256_hex(blob_24l),
                expected_crc32=compute_crc32(blob_24l),
                magic=MONGREL_KV_MAGIC,
                path=str(cap_dir / "bolt_24l_4h.mkkv"),
                scheduler_policy_digest=worker._policy_digest,
            ),
        ),
        loaded_group_ids=(0,),
        unpopulated_swa_group_ids=(1,),
    )
    with pytest.raises(
        MongrelKVCodecError,
        match=r"\[29, 35, 41, 47, 53, 59\].*generic_global",
    ):
        worker._execute_load_task(bad_worker_task)
    for hi_lid in (29, 35, 41, 47, 53, 59):
        assert torch.all(src_caches[f"model.layers.{hi_lid}.self_attn.attn"][1] == 5.5)

    # Extract all 10 global layers via generic_global v2 (l59q8_restq4) & re-inject
    n_tokens = 32
    syn_60l = _make_synthetic_layer_kv(
        global_lids, n_tokens=n_tokens, n_kv_heads=4, head_dim=512, seed=602
    )
    for lid, (k_arr, v_arr) in syn_60l.items():
        kv_cat = np.concatenate([k_arr, v_arr], axis=-1)
        src_caches[f"model.layers.{lid}.self_attn.attn"][1] = torch.from_numpy(
            np.ascontiguousarray(kv_cat.transpose(1, 0, 2))
        ).to(torch.bfloat16)

    l59q8_restq4 = {
        lid: (KvQuantKind.INT8_G32 if lid == 59 else KvQuantKind.INT4_G32)
        for lid in global_lids
    }
    blob_60l = worker.extract_mkkv_page(
        ((1,), (2,)),
        scope=SCOPE_GENERIC_GLOBAL,
        n_tokens=n_tokens,
        version=2,
        layer_quants=l59q8_restq4,
    )
    dec_60l = decode_mkkv(blob_60l)
    assert dec_60l.version == 2
    assert dec_60l.scope == SCOPE_GENERIC_GLOBAL
    assert dec_60l.scope_id == 8
    assert dec_60l.n_kv_heads == 4
    assert dec_60l.layer_ids == global_lids
    (cap_dir / "gemma4_31b_60l.mkkv").write_bytes(blob_60l)

    kv_cfg2, dst_caches = _make_gemma4_model_kv_caches(
        cfg,
        num_layers=60,
        global_layer_ids=global_lids,
        global_kv_heads=4,
        swa_kv_heads=16,
        global_block_size=32,
        swa_block_size=16,
        num_blocks=16,
        dtype=torch.bfloat16,
    )
    sched2 = _make_hybrid_scheduler(cfg, kv_cfg2)
    worker2 = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg2)
    worker2.register_kv_caches(dst_caches)

    req_ok = create_request(num_tokens=n_tokens + 4, max_tokens=1)
    req_ok.kv_transfer_params = {"mongrel_kv_page": "gemma4_31b_60l.mkkv"}
    sched2.add_request(req_ok)
    assert req_ok.sparse_kv_group_skips == {1: n_tokens}
    out2 = sched2.schedule()
    gblk = out2.scheduled_new_reqs[0].block_ids[0][0]
    swa_blks = out2.scheduled_new_reqs[0].block_ids[1]
    for slid in swa_lids:
        dst_caches[f"model.layers.{slid}.self_attn.attn"][swa_blks] = 2.0

    worker2.bind_connector_metadata(out2.kv_connector_metadata)
    worker2.start_load_kv(_make_dummy_forward_context())
    xfer2 = worker2.get_transfer_results(set())
    worker2.clear_connector_metadata()
    assert not xfer2.failed_sync_recving

    for layer in dec_60l.layers:
        k_ref, v_ref = dec_60l.dequantize_layer(layer)
        cache = dst_caches[f"model.layers.{layer.layer_id}.self_attn.attn"]
        assert torch.equal(
            cache[gblk, :, :, :512].transpose(0, 1),
            torch.from_numpy(k_ref).to(torch.bfloat16),
        )
        assert torch.equal(
            cache[gblk, :, :, 512:].transpose(0, 1),
            torch.from_numpy(v_ref).to(torch.bfloat16),
        )
    for slid in swa_lids:
        assert torch.all(
            dst_caches[f"model.layers.{slid}.self_attn.attn"][swa_blks] == 0.0
        )


def test_gemma4_e2b_35l_kv_sharing_dedup_and_bolt_default_scope_compat(tmp_path: Path):
    """Gemma 4 E2B (35L): 3 owning global layers [4, 9, 14] (n_kv_heads=1,
    head_dim=512) with shared global consumers [19, 24, 29, 34] aliasing layer 14.

    Also verifies Bolt E4B ((5, 11, 17, 23) + shared [29, 35, 41]) continues to
    default to 'fa_5_11_17_23' when scope is omitted or 'auto'."""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    e2b_owning_global = (4, 9, 14)
    e2b_all_global = (4, 9, 14, 19, 24, 29, 34)
    e2b_shared_map = {
        lid: (14 if lid in e2b_all_global else 13) for lid in range(15, 35)
    }

    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "allowed_capture_dirs": [str(tmp_path)],
        },
        block_size=16,
    )
    hf_e2b = Gemma4TextConfig(
        num_hidden_layers=35,
        hidden_size=1536,
        num_attention_heads=8,
        num_key_value_heads=1,
        num_global_key_value_heads=1,
        head_dim=256,
        global_head_dim=512,
        num_kv_shared_layers=20,
        layer_types=[
            "full_attention" if i in e2b_all_global else "sliding_attention"
            for i in range(35)
        ],
    )
    cfg.model_config.hf_config = hf_e2b
    cfg.model_config.hf_text_config = hf_e2b

    kv_cfg, src_caches = _make_gemma4_model_kv_caches(
        cfg,
        num_layers=35,
        global_layer_ids=e2b_all_global,
        global_kv_heads=1,
        swa_kv_heads=1,
        global_block_size=16,
        swa_block_size=32,
        num_blocks=32,
        dtype=torch.float32,
        shared_kv_layers=e2b_shared_map,
    )
    sched = _make_hybrid_scheduler(cfg, kv_cfg)
    assert isinstance(sched.connector, MongrelKVConnector)
    worker = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(src_caches)

    # Deduplication finds exact 3 owning global layers on both scheduler & worker!
    assert sched.connector._discover_owning_global_layer_ids() == e2b_owning_global
    assert worker._discover_owning_global_layer_ids() == e2b_owning_global
    assert sched.connector._resolve_default_capture_scope() == SCOPE_GENERIC_GLOBAL

    n_tokens = 16
    syn_e2b = _make_synthetic_layer_kv(
        e2b_owning_global, n_tokens=n_tokens, n_kv_heads=1, head_dim=512, seed=701
    )
    for lid, (k_arr, v_arr) in syn_e2b.items():
        kv_cat = np.concatenate([k_arr, v_arr], axis=-1)
        src_caches[f"model.layers.{lid}.self_attn.attn"][1] = torch.from_numpy(
            np.ascontiguousarray(kv_cat.transpose(1, 0, 2))
        )

    blob_e2b = worker.extract_mkkv_page(
        ((1,), (2,)),
        scope="auto",
        n_tokens=n_tokens,
        version=2,
        layer_quants={
            4: KvQuantKind.INT4_G32,
            9: KvQuantKind.INT4_G32,
            14: KvQuantKind.INT8_G32,
        },
    )
    dec_e2b = decode_mkkv(blob_e2b)
    assert dec_e2b.scope == SCOPE_GENERIC_GLOBAL
    assert dec_e2b.scope_id == 8
    assert dec_e2b.layer_ids == e2b_owning_global
    assert dec_e2b.n_kv_heads == 1
    assert dec_e2b.has_local_layers is False
    (tmp_path / "e2b.mkkv").write_bytes(blob_e2b)

    # Re-inject into a fresh E2B cache: hydrates [4, 9, 14] & aliased [19..34]!
    kv_cfg2, dst_caches = _make_gemma4_model_kv_caches(
        cfg,
        num_layers=35,
        global_layer_ids=e2b_all_global,
        global_kv_heads=1,
        swa_kv_heads=1,
        global_block_size=16,
        swa_block_size=32,
        num_blocks=32,
        dtype=torch.float32,
        shared_kv_layers=e2b_shared_map,
    )
    sched2 = _make_hybrid_scheduler(cfg, kv_cfg2)
    worker2 = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg2)
    worker2.register_kv_caches(dst_caches)

    req_e2b = create_request(num_tokens=n_tokens + 4, max_tokens=1)
    req_e2b.kv_transfer_params = {"mongrel_kv_page": "e2b.mkkv"}
    sched2.add_request(req_e2b)
    out_e2b = sched2.schedule()
    gblk = out_e2b.scheduled_new_reqs[0].block_ids[0][0]
    worker2.bind_connector_metadata(out_e2b.kv_connector_metadata)
    worker2.start_load_kv(_make_dummy_forward_context())
    xfer = worker2.get_transfer_results(set())
    worker2.clear_connector_metadata()
    assert not xfer.failed_sync_recving

    for layer in dec_e2b.layers:
        k_ref, v_ref = dec_e2b.dequantize_layer(layer)
        cache = dst_caches[f"model.layers.{layer.layer_id}.self_attn.attn"]
        assert torch.equal(
            cache[gblk, :, :, :512].transpose(0, 1), torch.from_numpy(k_ref)
        )
        assert torch.equal(
            cache[gblk, :, :, 512:].transpose(0, 1), torch.from_numpy(v_ref)
        )
    # Shared consumers 19, 24, 29, 34 read the hydrated layer 14 tensor!
    for shared_lid in (19, 24, 29, 34):
        assert (
            dst_caches[f"model.layers.{shared_lid}.self_attn.attn"]
            is dst_caches["model.layers.14.self_attn.attn"]
        )

    # Bolt E4B (42L, owning global [5, 11, 17, 23], shared [29, 35, 41])
    # keeps default scope 'fa_5_11_17_23' for backwards compatibility!
    bolt_all_global = (5, 11, 17, 23, 29, 35, 41)
    bolt_shared_map = {
        lid: (23 if lid in bolt_all_global else 22) for lid in range(24, 42)
    }
    bolt_kv_cfg, bolt_caches = _make_gemma4_model_kv_caches(
        cfg,
        num_layers=42,
        global_layer_ids=bolt_all_global,
        global_kv_heads=2,
        swa_kv_heads=2,
        global_block_size=16,
        swa_block_size=32,
        num_blocks=16,
        dtype=torch.float32,
        shared_kv_layers=bolt_shared_map,
    )
    bolt_sched = _make_hybrid_scheduler(cfg, bolt_kv_cfg)
    assert isinstance(bolt_sched.connector, MongrelKVConnector)
    bolt_worker = MongrelKVConnector(cfg, KVConnectorRole.WORKER, bolt_kv_cfg)
    bolt_worker.register_kv_caches(bolt_caches)
    assert bolt_sched.connector._discover_owning_global_layer_ids() == (5, 11, 17, 23)
    assert bolt_worker._discover_owning_global_layer_ids() == (5, 11, 17, 23)
    assert bolt_sched.connector._resolve_default_capture_scope() == "fa_5_11_17_23"

    bolt_auto_blob = bolt_worker.extract_mkkv_page(
        ((1,), (2,)), scope="auto", n_tokens=16, version=1, quant=KvQuantKind.BF16
    )
    bolt_auto_dec = decode_mkkv(bolt_auto_blob, strict_bolt_geometry=True)
    assert bolt_auto_dec.scope == "fa_5_11_17_23"
    assert bolt_auto_dec.scope_id == 4
    assert bolt_auto_dec.layer_ids == (5, 11, 17, 23)


@pytest.mark.parametrize("max_tokens", [1, 4])
def test_sync_capture_get_transfer_results_omits_finished_sending_for_scheduler(
    tmp_path: Path,
    max_tokens: int,
):
    """Regression test: wait_for_save() captures synchronously and
    request_finished*() returns delay_free_blocks=False, so
    get_transfer_results() must return finished_sending=set(). Otherwise
    Scheduler.update_from_output() crashes in _update_from_kv_xfer_finished()
    for both max_tokens=1 (request already removed from self.requests) and
    max_tokens>1 (still running when _free_blocks asserts is_finished())."""
    from vllm.v1.outputs import KVConnectorOutput

    cap_dir = tmp_path / "captures"
    cap_dir.mkdir()
    vllm_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(cap_dir)],
            "allowed_capture_dirs": [str(cap_dir)],
            "require_manifest": False,
        },
        block_size=16,
    )
    kv_cfg, src_caches = _make_bolt_hybrid_kv_cache_config(
        vllm_cfg, num_blocks=32, dtype=torch.float32
    )
    sched = _make_hybrid_scheduler(vllm_cfg, kv_cfg)
    worker = MongrelKVConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(src_caches)

    n_tokens = 16
    syn_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=n_tokens, seed=91)
    out_name = f"cap_max{max_tokens}.mkkv"

    req_cap = create_request(num_tokens=n_tokens, max_tokens=max_tokens)
    req_cap.kv_transfer_params = {
        "mongrel_kv_capture": {
            "scope": "fa_5_11_17_23",
            "version": 1,
            "quant": "bf16",
            "output_path": out_name,
            "write_manifest": False,
        },
    }
    sched.add_request(req_cap)
    sched_out = sched.schedule()
    assert isinstance(sched_out.kv_connector_metadata, MongrelKVConnectorMetadata)
    assert len(sched_out.kv_connector_metadata.captures) == 1

    blk_id = sched_out.scheduled_new_reqs[0].block_ids[0][0]
    for lid, (k_arr, v_arr) in syn_kv.items():
        cache = src_caches[f"model.layers.{lid}.self_attn.attn"]
        kv_cat = np.concatenate([k_arr, v_arr], axis=-1)
        cache[blk_id] = torch.from_numpy(
            np.ascontiguousarray(kv_cat.transpose(1, 0, 2))
        )

    worker.bind_connector_metadata(sched_out.kv_connector_metadata)
    worker.wait_for_save()
    xfer = worker.get_transfer_results(sched_out.finished_req_ids)
    worker.clear_connector_metadata()
    assert xfer.finished_sending == set()
    assert xfer.finished_recving == set()
    assert xfer.failed_sync_recving == set()
    assert worker.get_captured_result(req_cap.request_id) is not None

    runner_out = create_model_runner_output([req_cap], use_eos=False)
    runner_out.kv_connector_output = KVConnectorOutput(
        finished_sending=xfer.finished_sending or None,
        finished_recving=xfer.finished_recving or None,
        failed_sync_recving=xfer.failed_sync_recving,
    )
    sched.update_from_output(sched_out, runner_out)

    saved_path = cap_dir / out_name
    assert saved_path.is_file()
    assert decode_mkkv(saved_path.read_bytes()).n_tokens == n_tokens

    if max_tokens == 1:
        assert req_cap.is_finished()
        assert req_cap.request_id not in sched.requests
        next_sched_out = sched.schedule()
        assert req_cap.request_id in next_sched_out.finished_req_ids
        next_xfer = worker.get_transfer_results(next_sched_out.finished_req_ids)
        assert next_xfer.finished_sending == set()
    else:
        assert not req_cap.is_finished()
        assert req_cap.request_id in sched.requests


def test_worker_fast_path_verifies_crc32_alongside_sha256(tmp_path: Path):
    """Worker policy_matched fast path MUST verify BOTH pinned SHA-256 and
    IEEE CRC32 (spec/SECURITY.md §3.5) and fail closed on CRC32 mismatch."""
    page_dir = tmp_path / "pages"
    page_dir.mkdir()
    syn_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=16, seed=101)
    blob = encode_mkkv_v1(
        scope="fa_5_11_17_23", quant=KvQuantKind.BF16, n_tokens=16, layers_kv=syn_kv
    )
    page_path = page_dir / "doc.mkkv"
    page_path.write_bytes(blob)

    vllm_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(page_dir)],
            "require_manifest": False,
        },
        block_size=16,
    )
    kv_cfg, kv_caches = _make_bolt_hybrid_kv_cache_config(vllm_cfg, num_blocks=32)
    worker = MongrelKVConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    good_sha = compute_sha256_hex(blob)
    good_crc = compute_crc32(blob)
    bad_crc = (good_crc ^ 0x1) & 0xFFFFFFFF

    # Matching policy digest + matching SHA-256 + matching CRC32 succeeds
    good_spec = MongrelKVPageLoadSpec(
        source_kind="file",
        token_offset=0,
        n_tokens=16,
        expected_sha256=good_sha,
        expected_crc32=good_crc,
        magic=MONGREL_KV_MAGIC,
        path=str(page_path),
        scheduler_policy_digest=worker._policy_digest,
    )
    parsed = worker._read_and_verify_page_on_worker(good_spec)
    assert isinstance(parsed, MkkvPage) and parsed.n_tokens == 16

    # Matching policy digest + matching SHA-256 + mismatched CRC32 MUST fail closed
    bad_crc_spec = replace(good_spec, expected_crc32=bad_crc)
    with pytest.raises(MongrelKVSecurityError, match="CRC32 mismatch"):
        worker._read_and_verify_page_on_worker(bad_crc_spec)

    # Inline bytes source on fast path also enforces CRC32
    bad_bytes_spec = MongrelKVPageLoadSpec(
        source_kind="bytes",
        token_offset=0,
        n_tokens=16,
        expected_sha256=good_sha,
        expected_crc32=bad_crc,
        magic=MONGREL_KV_MAGIC,
        inline_blob=blob,
        scheduler_policy_digest=worker._policy_digest,
    )
    with pytest.raises(MongrelKVSecurityError, match="CRC32 mismatch"):
        worker._read_and_verify_page_on_worker(bad_bytes_spec)


def test_build_layer_bindings_uses_resolve_kv_cache_block_sizes_for_qwen4_circular():
    """Connector _hash_block_size MUST use resolve_kv_cache_block_sizes() so
    non-prefix-cacheable CircularBufferManager groups (e.g. Qwen4 4-token raw
    indexer ring) do not shrink _hash_block_size from 1088 to 4."""
    vllm_cfg = create_vllm_config(
        block_size=1088,
        kv_connector="MongrelKVConnector",
        kv_connector_extra_config={"require_manifest": False},
    )
    full_spec = AttentionSpec(
        block_size=1088,
        num_kv_heads=2,
        head_size=128,
        dtype=torch.bfloat16,
    )
    circ_spec = AttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=64,
        head_size_v=0,
        dtype=torch.bfloat16,
    )
    mamba_spec = MambaSpec(
        shapes=((3, 128), (4, 16, 16)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=1088,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    groups = [
        make_kv_cache_group(
            ["model.layers.3.self_attn.attn"],
            full_spec,
            manager_cls=FullAttentionManager,
        ),
        make_kv_cache_group(
            ["model.layers.3.self_attn.raw_indexer"],
            circ_spec,
            manager_cls=CircularBufferManager,
        ),
        make_kv_cache_group(
            ["model.layers.0.linear_attn"],
            mamba_spec,
            manager_config=MambaManager.config(enable_prefix_caching=True),
        ),
    ]
    kv_cfg = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )
    connector = MongrelKVConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    assert connector._scheduler_block_size == 1088
    assert connector._hash_block_size == 1088


def _make_pure_gqa_kv_cache_config(
    vllm_cfg,
    *,
    num_layers: int = 2,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    block_size: int = 64,
    num_blocks: int = 64,
    dtype: torch.dtype = torch.float32,
):
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        dtype=dtype,
    )
    layer_names = [f"model.layers.{i}.self_attn.attn" for i in range(num_layers)]
    group = make_kv_cache_group(layer_names, spec, manager_cls=FullAttentionManager)
    return allocate_kv_caches(vllm_cfg, [group], num_blocks=num_blocks, device="cpu")


def test_unaligned_pure_gqa_tiny_tail_yields_to_hbm_and_sub_block_initial_loads(
    tmp_path: Path,
):
    """Unaligned pure-GQA MKKV pages (398t / 464t with block_size=64) MUST:
    1) Load normally on Req 0 (local=0 == pos_offset=0), including <1 block pages.
    2) Yield cleanly (0, False) on Req 1 when HBM has aligned prefix (384t/448t)
       leaving tail < block_size.
    3) Stay fail-closed when local < pos_offset or on compact-SWA hybrid models."""
    page_dir = tmp_path / "pages"
    page_dir.mkdir()
    rng = np.random.default_rng(2026)

    for n_tokens, cached_local in ((398, 384), (464, 448)):
        layers_kv = {
            lid: (
                rng.standard_normal((n_tokens, 2, 64)).astype(np.float32),
                rng.standard_normal((n_tokens, 2, 64)).astype(np.float32),
            )
            for lid in (0, 1)
        }
        blob = encode_mkkv_v2(
            scope=SCOPE_GENERIC_GLOBAL,
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            layer_quants={0: KvQuantKind.BF16, 1: KvQuantKind.BF16},
            n_kv_heads=2,
        )
        pfile = page_dir / f"gqa_{n_tokens}.mkkv"
        pfile.write_bytes(blob)

        vllm_cfg = create_vllm_config(
            block_size=64,
            max_model_len=2048,
            max_num_batched_tokens=1024,
            kv_connector="MongrelKVConnector",
            kv_connector_extra_config={
                "allowed_page_dirs": [str(page_dir)],
                "require_manifest": False,
            },
        )
        kv_cfg, _ = _make_pure_gqa_kv_cache_config(vllm_cfg, block_size=64)
        sched = MongrelKVConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)

        req0 = _create_request_with_tokens(list(range(n_tokens + 32)), block_size=64)
        req0.kv_transfer_params = {"mongrel_kv_page": str(pfile)}
        sched.on_new_request(req0)
        assert sched.get_num_new_matched_tokens(req0, 0) == (n_tokens, False)

        # Req 1 hits aligned HBM prefix (384/398, tail=14 < 64) -> yield (0, False)
        req1 = _create_request_with_tokens(
            list(range(n_tokens)) + [9000 + i for i in range(32)], block_size=64
        )
        req1.kv_transfer_params = {"mongrel_kv_page": str(pfile)}
        sched.on_new_request(req1)
        assert sched.get_num_new_matched_tokens(req1, cached_local) == (0, False)
        assert req1.sparse_kv_group_skips is None
        assert sched._prepared_plans[req1.request_id].deferred_error is None

    # Guard: page shorter than 1 block (32t < 64) MUST still load at local=0!
    short_kv = {
        lid: (
            rng.standard_normal((32, 2, 64)).astype(np.float32),
            rng.standard_normal((32, 2, 64)).astype(np.float32),
        )
        for lid in (0, 1)
    }
    short_blob = encode_mkkv_v2(
        scope=SCOPE_GENERIC_GLOBAL,
        n_tokens=32,
        layers_kv=short_kv,
        layer_quants={0: KvQuantKind.BF16, 1: KvQuantKind.BF16},
        n_kv_heads=2,
    )
    short_file = page_dir / "gqa_32.mkkv"
    short_file.write_bytes(short_blob)
    vllm_cfg = create_vllm_config(
        block_size=64,
        max_model_len=2048,
        max_num_batched_tokens=1024,
        kv_connector="MongrelKVConnector",
        kv_connector_extra_config={
            "allowed_page_dirs": [str(page_dir)],
            "require_manifest": False,
        },
    )
    kv_cfg, _ = _make_pure_gqa_kv_cache_config(vllm_cfg, block_size=64)
    sched = MongrelKVConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    req_short = _create_request_with_tokens(list(range(64)), block_size=64)
    req_short.kv_transfer_params = {"mongrel_kv_page": str(short_file)}
    sched.on_new_request(req_short)
    assert sched.get_num_new_matched_tokens(req_short, 0) == (32, False)

    # Guard: local < pos_offset MUST stay fail-closed!
    req_left_gap = _create_request_with_tokens(list(range(256)), block_size=64)
    req_left_gap.kv_transfer_params = {
        "mongrel_kv_page": str(short_file),
        "pos_offset": 64,
    }
    sched.on_new_request(req_left_gap)
    sched.get_num_new_matched_tokens(req_left_gap, 0)
    assert sched._prepared_plans[req_left_gap.request_id].deferred_error is not None

    # Guard: compact-SWA hybrid model MUST stay fail-closed on overlapping local hit!
    bolt_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=40, seed=77)
    bolt_blob = encode_mkkv_v1(
        scope="fa_5_11_17_23", quant=KvQuantKind.BF16, n_tokens=40, layers_kv=bolt_kv
    )
    bolt_file = page_dir / "bolt_40.mkkv"
    bolt_file.write_bytes(bolt_blob)
    bolt_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(page_dir)],
            "require_manifest": False,
        },
        block_size=16,
    )
    bolt_kv_cfg, _ = _make_bolt_hybrid_kv_cache_config(bolt_cfg, num_blocks=32)
    bolt_sched = MongrelKVConnector(bolt_cfg, KVConnectorRole.SCHEDULER, bolt_kv_cfg)
    req_bolt = _create_request_with_tokens(list(range(64)), block_size=16)
    req_bolt.kv_transfer_params = {"mongrel_kv_page": str(bolt_file)}
    bolt_sched.on_new_request(req_bolt)
    bolt_sched.get_num_new_matched_tokens(req_bolt, 32)
    assert bolt_sched._prepared_plans[req_bolt.request_id].deferred_error is not None


def test_pure_gqa_partial_overlap_slice_injection_preserves_exact_rope_delta(
    tmp_path: Path,
):
    """When HBM retains a partial prefix (e.g. LRU eviction leaving 192t of a
    pos_offset=64..462 MKKV page, remaining=270t >= block_size=64), slice-inject
    exact [192, 462) with RoPE delta_pos = original_token_offset - origin
    (never double-shifted) and leave [0, 192) untouched."""
    page_dir = tmp_path / "pages"
    page_dir.mkdir()
    rng = np.random.default_rng(777)
    n_tokens = 398
    pos_offset = 64
    captured_origin = 0
    local_cached = 192  # 64 (left prefix) + 128 tokens of page already in HBM
    expected_src_start = local_cached - pos_offset  # 128
    expected_load_tokens = (pos_offset + n_tokens) - local_cached  # 270
    expected_delta = pos_offset - captured_origin  # +64

    layers_kv = {
        lid: (
            rng.standard_normal((n_tokens, 2, 64)).astype(np.float32),
            rng.standard_normal((n_tokens, 2, 64)).astype(np.float32),
        )
        for lid in (0, 1)
    }
    blob = encode_mkkv_v2(
        scope=SCOPE_GENERIC_GLOBAL,
        n_tokens=n_tokens,
        layers_kv=layers_kv,
        layer_quants={0: KvQuantKind.INT8_G32, 1: KvQuantKind.BF16},
        n_kv_heads=2,
    )
    pfile = page_dir / "shifted_398.mkkv"
    pfile.write_bytes(blob)

    vllm_cfg = create_vllm_config(
        block_size=64,
        max_model_len=2048,
        max_num_batched_tokens=1024,
        kv_connector="MongrelKVConnector",
        kv_connector_extra_config={
            "allowed_page_dirs": [str(page_dir)],
            "require_manifest": False,
            "rope_style": "neox",
            "rope_dim": 64,
            "rope_base": 10000.0,
        },
    )
    kv_cfg, kv_caches = _make_pure_gqa_kv_cache_config(
        vllm_cfg, block_size=64, num_blocks=32, dtype=torch.float32
    )
    sched = MongrelKVConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    worker = MongrelKVConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    # Plant sentinel values in blocks 1..3 ([0, 192)) to verify HBM prefix untouched
    for lid in (0, 1):
        c = kv_caches[f"model.layers.{lid}.self_attn.attn"]
        c[1:4].fill_(42.5)

    req = _create_request_with_tokens(
        list(range(pos_offset + n_tokens + 16)), block_size=64
    )
    req.kv_transfer_params = {
        "mongrel_kv_page": str(pfile),
        "pos_offset": pos_offset,
    }
    sched.on_new_request(req)
    matched, is_async = sched.get_num_new_matched_tokens(req, local_cached)
    assert (matched, is_async) == (expected_load_tokens, False)

    plan = sched._prepared_plans[req.request_id]
    assert len(plan.matched_pages) == 1
    ps = plan.matched_pages[0]
    assert ps.token_offset == pos_offset
    assert ps.captured_token_origin == captured_origin
    assert ps.source_token_start == expected_src_start
    assert ps.load_token_count == expected_load_tokens

    # Allocate 8 logical blocks (covering 512 tokens: blocks 1..8)
    block_ids = (tuple(range(1, 9)),)
    task = MongrelKVLoadTask(
        req_id=req.request_id,
        start_token=plan.matched_start_token,
        num_tokens=plan.matched_num_tokens,
        block_ids_by_group=block_ids,
        pages=plan.matched_pages,
        loaded_group_ids=plan.loaded_group_ids,
        tenant_id=plan.tenant_id,
    )
    worker._execute_load_task(task)

    # Decode reference full page + RoPE shift by +64 (NOT +192!)
    parsed = decode_mkkv(blob)
    for lid, layer_blob in enumerate(parsed.layers):
        c = kv_caches[f"model.layers.{lid}.self_attn.attn"]
        # Blocks 1..3 ([0, 192)) MUST stay untouched!
        assert torch.all(c[1:4] == 42.5)

        k_ref_full = dequantize_mkkv_tensor(
            layer_blob.k_data,
            layer_blob.k_scales_f16,
            layer_blob.quant,
            (n_tokens, 2, 64),
            layer_id=lid,
        )
        v_ref_full = dequantize_mkkv_tensor(
            layer_blob.v_data,
            layer_blob.v_scales_f16,
            layer_blob.quant,
            (n_tokens, 2, 64),
            layer_id=lid,
        )
        k_ref_rot = rebase_rope_keys_f32(
            k_ref_full,
            delta_pos=expected_delta,
            rope_dim=64,
            rope_base=10000.0,
            rope_style="neox",
        )
        k_expected = k_ref_rot[expected_src_start:]
        v_expected = v_ref_full[expected_src_start:]

        # Gather injected positions [192, 462) from blocks 4..8
        got_k = []
        got_v = []
        for pos in range(local_cached, pos_offset + n_tokens):
            blk = block_ids[0][pos // 64]
            slot = pos % 64
            got_k.append(c[blk, :, slot, :64].numpy())
            got_v.append(c[blk, :, slot, 64:].numpy())
        np.testing.assert_allclose(np.stack(got_k, axis=0), k_expected, atol=1e-5)
        np.testing.assert_allclose(np.stack(got_v, axis=0), v_expected, atol=1e-5)


def test_unaligned_pure_gqa_end_to_end_scheduler_prefix_caching(tmp_path: Path):
    """End-to-end Scheduler test with prefix caching ON for an unaligned 398t
    pure-GQA page (block_size=64): Req 0 injects 398t, caches 384t in HBM;
    Req 1 with different suffix hits 384t HBM and completes with zero external
    load and zero abort."""
    page_dir = tmp_path / "pages"
    page_dir.mkdir()
    rng = np.random.default_rng(398)
    n_tokens = 398
    layers_kv = {
        lid: (
            rng.standard_normal((n_tokens, 2, 64)).astype(np.float32),
            rng.standard_normal((n_tokens, 2, 64)).astype(np.float32),
        )
        for lid in (0, 1)
    }
    blob = encode_mkkv_v2(
        scope=SCOPE_GENERIC_GLOBAL,
        n_tokens=n_tokens,
        layers_kv=layers_kv,
        layer_quants={0: KvQuantKind.BF16, 1: KvQuantKind.BF16},
        n_kv_heads=2,
    )
    pfile = page_dir / "doc_398.mkkv"
    pfile.write_bytes(blob)

    vllm_cfg = create_vllm_config(
        block_size=64,
        max_model_len=2048,
        max_num_batched_tokens=1024,
        kv_connector="MongrelKVConnector",
        kv_connector_extra_config={
            "allowed_page_dirs": [str(page_dir)],
            "require_manifest": False,
        },
    )
    kv_cfg, kv_caches = _make_pure_gqa_kv_cache_config(
        vllm_cfg, block_size=64, num_blocks=64, dtype=torch.float32
    )
    sched = create_scheduler(vllm_cfg, kv_cache_config=kv_cfg)
    worker = MongrelKVConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    shared_prefix = [100 + i for i in range(n_tokens)]
    req0 = _create_request_with_tokens(
        shared_prefix + [5001, 5002, 5003, 5004], block_size=64
    )
    req0.kv_transfer_params = {"mongrel_kv_page": str(pfile)}
    sched.add_request(req0)
    out0 = sched.schedule()
    assert isinstance(out0.kv_connector_metadata, MongrelKVConnectorMetadata)
    assert len(out0.kv_connector_metadata.loads) == 1
    assert out0.kv_connector_metadata.loads[0].num_tokens == n_tokens
    worker.bind_connector_metadata(out0.kv_connector_metadata)
    worker.start_load_kv(
        ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    )
    xfer0 = worker.get_transfer_results(set())
    worker.clear_connector_metadata()
    assert not xfer0.failed_sync_recving
    ro0 = create_model_runner_output([req0], use_eos=True)
    ro0.kv_connector_output = KVConnectorOutput(
        failed_sync_recving=xfer0.failed_sync_recving
    )
    sched.update_from_output(out0, ro0)
    assert req0.is_finished()

    # Req 1: same 398t page + different suffix -> hits 384t HBM, yields (0, False),
    # schedules the 14t unaligned tail + 4 suffix tokens = 18 tokens cleanly!
    req1 = _create_request_with_tokens(
        shared_prefix + [6001, 6002, 6003, 6004], block_size=64
    )
    req1.kv_transfer_params = {"mongrel_kv_page": str(pfile)}
    sched.add_request(req1)
    out1 = sched.schedule()
    assert isinstance(out1.kv_connector_metadata, MongrelKVConnectorMetadata)
    assert out1.kv_connector_metadata.loads == []
    assert out1.scheduled_new_reqs[0].num_computed_tokens == 384
    assert out1.num_scheduled_tokens[req1.request_id] == (n_tokens - 384) + 4
    ro1 = create_model_runner_output([req1], use_eos=True)
    sched.update_from_output(out1, ro1)
    assert req1.is_finished()
    sched.schedule()
    assert_scheduler_empty(sched)


def test_scheduler_admission_skips_cpu_hybrid_dequant_and_enforces_toctou_and_immutable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify Commit 4 scheduler admission invariants:
    1) MHSP scheduler admission NEVER calls decode_hybrid_int8_g32 on CPU.
    2) Mutable path mode (default immutable_page_cache=False) re-reads + hashes
       every admission (catching 1-byte file modification immediately — zero
       TOCTOU!) while reusing digest-keyed parsed summaries on unchanged bytes.
    3) Immutable snapshot mode (immutable_page_cache=True) and page_store
       handles skip disk reads / re-hashing on repeat requests (< 0.5ms) while
       enforcing tenant isolation, tok_hist, thinking, and request pins.
    4) MongrelKVPageStore accounts for expanded FP32 MHSP arrays in total_bytes.
    """
    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page as page_mod

    page_dir = tmp_path / "mhsp_pages"
    page_dir.mkdir()

    # Build a valid MHSP v2 (INT8_G32 recurrent state) page
    n_pos = 16
    tok_hist = np.arange(10, 10 + n_pos, dtype=np.int32)
    hdr = Qwen4Header(
        hidden=32,
        n_layers=2,
        n_qsa=1,
        n_gdn=1,
        n_kv_heads=2,
        head_dim=64,
        idx_hd=16,
        idx_kpool=4,
        ple_index=0,
        hc=1,
        gdn_nk=2,
        gdn_nv=2,
        gdn_dk=16,
        gdn_dv=16,
        gdn_dconv=4,
        ple_conv_k=2,
        ple_ngram=2,
        vocab=1000,
        kv_type=HybridKvType.Q8_0,
        has_mtp=0,
        enable_thinking=0,
        reserved=0,
    )
    rng = np.random.default_rng(42)
    k_q8 = _make_q8_0_kv_bytes(rng.standard_normal((n_pos, 2, 64)).astype(np.float32))
    v_q8 = _make_q8_0_kv_bytes(rng.standard_normal((n_pos, 2, 64)).astype(np.float32))
    mhsp_page = Qwen4StatePage(
        envelope=HybridEnvelope(
            magic=MHSP_MAGIC,
            version=HybridRecurrentQuant.INT8_G32.wire_version,
            flags=HybridRecurrentQuant.INT8_G32.wire_flags,
            header_bytes=HYBRID_ENVELOPE_BYTES,
            payload_bytes=0,
            n_pos=n_pos,
            tmax=64,
            model_fingerprint=_fp32_bytes(1),
            tokenizer_fingerprint=_fp32_bytes(2),
            adapter_fingerprint=b"\x00" * 32,
            prefix_token_sha256=_tok_hist_sha256(tok_hist),
        ),
        header=hdr,
        layers=(
            Qwen4LayerState(
                row=Qwen4LayerRow(
                    layer_id=0,
                    layer_type=MHSP_LAYER_TYPE_GDN,
                    presence=MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                    pool_stride=1,
                    n_pool=n_pos,
                ),
                gdn=Qwen4GdnState(
                    conv_state=rng.standard_normal(hdr.gdn_conv_elements()).astype(
                        np.float32
                    ),
                    state=rng.standard_normal(hdr.gdn_state_elements()).astype(
                        np.float32
                    ),
                ),
            ),
            Qwen4LayerState(
                row=Qwen4LayerRow(
                    layer_id=1,
                    layer_type=MHSP_LAYER_TYPE_QSA,
                    presence=MHSP_PRESENCE_KV,
                    pool_stride=1,
                    n_pool=n_pos,
                ),
                k_bytes=k_q8,
                v_bytes=v_q8,
            ),
        ),
        ple_conv=rng.standard_normal(hdr.ple_conv_elements()).astype(np.float32),
        tok_hist=tok_hist,
        last_h_nextn=np.zeros(hdr.nextn_elements(), dtype=np.float32),
    )
    mhsp_blob = mhsp_page.encode(HybridRecurrentQuant.INT8_G32)
    mhsp_file = page_dir / "qwen4_doc.mhsp"
    mhsp_file.write_bytes(mhsp_blob)

    # 4) Page store accounts for expanded FP32 MHSP arrays in total_bytes!
    store = MongrelKVPageStore(max_bytes=16 * 1024 * 1024, max_entries=4)
    stored = store.put("tenant_a", mhsp_blob, handle="q4_h1")
    assert stored.expanded_bytes > 0
    assert store.total_bytes == len(mhsp_blob) + stored.expanded_bytes

    # Build minimal Qwen4 KVCacheConfig matching hdr
    vllm_cfg_mut = create_vllm_config(
        block_size=16,
        max_model_len=128,
        max_num_batched_tokens=64,
        kv_connector="MongrelKVConnector",
        kv_connector_extra_config={
            "allowed_page_dirs": [str(page_dir)],
            "require_manifest": False,
            "immutable_page_cache": False,
        },
    )
    gdn_spec = MambaSpec(
        shapes=((hdr.gdn_dconv - 1, hdr.gdn_c), (hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk)),
        dtypes=(torch.float32, torch.float32),
        block_size=16,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    qsa_spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.float32
    )
    kv_cfg = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["model.layers.0.linear_attn"],
                gdn_spec,
                manager_config=MambaManager.config(enable_prefix_caching=True),
            ),
            make_kv_cache_group(
                ["model.layers.1.self_attn.attn"],
                qsa_spec,
                manager_cls=FullAttentionManager,
            ),
        ],
    )
    sched_mut = MongrelKVConnector(vllm_cfg_mut, KVConnectorRole.SCHEDULER, kv_cfg)

    # 1) Scheduler admission MUST NEVER invoke CPU decode_hybrid_int8_g32!
    def _forbid_cpu_dequant(*_args, **_kwargs):
        raise AssertionError("Scheduler admission must not call decode_hybrid_int8_g32")

    monkeypatch.setattr(page_mod, "decode_hybrid_int8_g32", _forbid_cpu_dequant)

    prompt = tok_hist.tolist() + [99, 100]
    req1 = _create_request_with_tokens(prompt, block_size=16)
    req1.kv_transfer_params = {"mongrel_kv_page": str(mhsp_file)}
    sched_mut.on_new_request(req1)
    assert sched_mut._scheduler_digest_cache.entry_count == 1

    # Second mutable admission hits digest cache without re-decoding metadata
    orig_decode_meta = page_mod.decode_any_page_metadata
    meta_calls = 0

    def _counting_meta(*args, **kwargs):
        nonlocal meta_calls
        meta_calls += 1
        return orig_decode_meta(*args, **kwargs)

    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector as conn_mod

    monkeypatch.setattr(conn_mod, "decode_any_page_metadata", _counting_meta)
    req2 = _create_request_with_tokens(prompt, block_size=16)
    req2.kv_transfer_params = {"mongrel_kv_page": str(mhsp_file)}
    sched_mut.on_new_request(req2)
    assert meta_calls == 0

    # 2) Mutable path TOCTOU rejection: corrupting 1 byte in magic/header on disk
    # MUST be detected immediately (never served from cache)!
    tampered = bytearray(mhsp_blob)
    tampered[0] ^= 0xFF
    mhsp_file.write_bytes(bytes(tampered))
    req_tamper = _create_request_with_tokens(prompt, block_size=16)
    req_tamper.kv_transfer_params = {"mongrel_kv_page": str(mhsp_file)}
    with pytest.raises(MongrelKVCodecError):
        sched_mut.on_new_request(req_tamper)
    # Restore valid file
    mhsp_file.write_bytes(mhsp_blob)

    # 3) Immutable snapshot mode skips disk reads on repeat admission while
    # enforcing tok_hist, thinking, and tenant isolation!
    vllm_cfg_imm = create_vllm_config(
        block_size=16,
        max_model_len=128,
        max_num_batched_tokens=64,
        kv_connector="MongrelKVConnector",
        kv_connector_extra_config={
            "allowed_page_dirs": [str(page_dir)],
            "require_manifest": False,
            "immutable_page_cache": True,
        },
    )
    sched_imm = MongrelKVConnector(vllm_cfg_imm, KVConnectorRole.SCHEDULER, kv_cfg)
    req_imm1 = _create_request_with_tokens(prompt, block_size=16)
    req_imm1.kv_transfer_params = {
        "tenant_id": "t1",
        "mongrel_kv_page": str(mhsp_file),
    }
    sched_imm.on_new_request(req_imm1)
    assert sched_imm._immutable_path_cache.entry_count == 1
    assert sched_imm._prepared_plans[req_imm1.request_id].pages[0].immutable_snapshot

    orig_read_bundle = conn_mod.read_confined_page_bundle
    bundle_reads = 0

    def _counting_bundle(*args, **kwargs):
        nonlocal bundle_reads
        bundle_reads += 1
        return orig_read_bundle(*args, **kwargs)

    monkeypatch.setattr(conn_mod, "read_confined_page_bundle", _counting_bundle)
    req_imm2 = _create_request_with_tokens(prompt, block_size=16)
    req_imm2.kv_transfer_params = {
        "tenant_id": "t1",
        "mongrel_kv_page": str(mhsp_file),
    }
    sched_imm.on_new_request(req_imm2)
    assert bundle_reads == 0  # Zero disk reads on immutable hit!

    # Different tenant cannot reuse t1's immutable entry without its own check
    req_imm_t2 = _create_request_with_tokens(prompt, block_size=16)
    req_imm_t2.kv_transfer_params = {
        "tenant_id": "t2",
        "mongrel_kv_page": str(mhsp_file),
    }
    sched_imm.on_new_request(req_imm_t2)
    assert bundle_reads == 1

    # Mismatched tok_hist MUST still fail closed on immutable cache hit!
    bad_prompt = [555] * n_pos + [99, 100]
    req_bad_tok = _create_request_with_tokens(bad_prompt, block_size=16)
    req_bad_tok.kv_transfer_params = {
        "tenant_id": "t1",
        "mongrel_kv_page": str(mhsp_file),
    }
    with pytest.raises(MongrelKVSecurityError, match="tok_hist"):
        sched_imm.on_new_request(req_bad_tok)

    # Mismatched request SHA-256 pin MUST still fail closed on immutable cache hit!
    req_bad_sha = _create_request_with_tokens(prompt, block_size=16)
    req_bad_sha.kv_transfer_params = {
        "tenant_id": "t1",
        "mongrel_kv_page": str(mhsp_file),
        "sha256": "0" * 64,
    }
    with pytest.raises(MongrelKVSecurityError, match="SHA-256"):
        sched_imm.on_new_request(req_bad_sha)


def test_worker_hydrated_cache_batched_slabs_and_zero_cpu_hybrid_dequant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify Commit 5 worker optimizations & security invariants:
    1) Worker MHSP INT8_G32 load NEVER invokes CPU decode_hybrid_int8_g32;
       batched StagingSlabPool reuses slabs across loads.
    2) Worker hydrated-source cache serves repeat immutable loads with 0 disk
       reads and pure D2D copies into distinct destination blocks (never sharing
       destination blocks or mutating cached tensors).
    3) Mutable file mode re-verifies SHA-256 + CRC32 on disk before hitting the
       worker hydrated cache (catching 1-byte tamper fail-closed!).
    4) Tenant isolation + bounded memory eviction + register_kv_caches reset.
    """
    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector as conn_mod
    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page as page_mod

    page_dir = tmp_path / "worker_opt"
    page_dir.mkdir()

    # Build MHSP v2 INT8_G32 page
    mhsp_page = _make_qwen4_page(
        n_pos=16,
        kv_type=HybridKvType.Q8_0,
        head_dim=64,
        gdn_nv=4,
        gdn_dk=8,
        gdn_dv=16,
        has_mtp=0,
    )
    mhsp_blob = mhsp_page.encode(HybridRecurrentQuant.INT8_G32)
    mhsp_file = page_dir / "qwen4_opt.mhsp"
    mhsp_file.write_bytes(mhsp_blob)

    hdr = mhsp_page.header
    attn_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=hdr.n_kv_heads,
        head_size=hdr.head_dim,
        dtype=torch.float32,
    )
    gdn_spec = MambaSpec(
        block_size=16,
        shapes=((hdr.gdn_dconv - 1, hdr.gdn_c), (hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk)),
        dtypes=(torch.float32, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    max_page = max(attn_spec.page_size_bytes, gdn_spec.page_size_bytes)
    if attn_spec.page_size_bytes < max_page:
        attn_spec = replace(attn_spec, page_size_padded=max_page)
    if gdn_spec.page_size_bytes < max_page:
        gdn_spec = replace(gdn_spec, page_size_padded=max_page)
    groups = [
        make_kv_cache_group(
            ["model.layers.0.self_attn"], attn_spec, manager_cls=FullAttentionManager
        ),
        make_kv_cache_group(
            ["model.layers.1.linear_attn"],
            gdn_spec,
            manager_config=MambaManager.config(enable_prefix_caching=True),
        ),
    ]

    vllm_cfg_imm = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(page_dir)],
            "require_manifest": False,
            "immutable_page_cache": True,
            "worker_hydrated_cache_max_bytes": 32 * 1024 * 1024,
            "worker_hydrated_cache_max_entries": 4,
        },
        block_size=16,
    )
    kv_cfg, kv_caches = allocate_kv_caches(
        vllm_cfg_imm, groups, num_blocks=16, device="cpu"
    )
    sched = MongrelKVConnector(vllm_cfg_imm, KVConnectorRole.SCHEDULER, kv_cfg)
    worker = MongrelKVConnector(vllm_cfg_imm, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    # 1) Forbid CPU decode_hybrid_int8_g32 on BOTH scheduler and worker!
    def _forbid_cpu_dequant(*_args, **_kwargs):
        raise AssertionError(
            "Neither scheduler nor worker may call CPU decode_hybrid_int8_g32"
        )

    monkeypatch.setattr(page_mod, "decode_hybrid_int8_g32", _forbid_cpu_dequant)

    prompt = mhsp_page.tok_hist.tolist() + [20, 21, 22, 23]
    req1 = _create_request_with_tokens(prompt, block_size=16)
    req1.kv_transfer_params = {"tenant_id": "ta", "mongrel_kv_page": "qwen4_opt.mhsp"}
    sched.on_new_request(req1)
    plan1 = sched._prepared_plans[req1.request_id]
    task1 = MongrelKVLoadTask(
        req_id=req1.request_id,
        start_token=0,
        num_tokens=16,
        block_ids_by_group=((1,), (1,)),
        pages=plan1.pages,
        loaded_group_ids=plan1.loaded_group_ids,
        tenant_id="ta",
    )
    worker._execute_load_task(task1)
    assert worker._worker_hydrated_cache.entry_count == 1
    assert worker._worker_hydrated_cache.total_bytes > 0

    # 2) Second load for same tenant into DIFFERENT blocks (2, 2): 0 disk reads!
    orig_read_blob = conn_mod.read_confined_page_blob
    disk_reads = 0

    def _counting_blob(*args, **kwargs):
        nonlocal disk_reads
        disk_reads += 1
        return orig_read_blob(*args, **kwargs)

    monkeypatch.setattr(conn_mod, "read_confined_page_blob", _counting_blob)
    task2 = MongrelKVLoadTask(
        req_id="req-2",
        start_token=0,
        num_tokens=16,
        block_ids_by_group=((2,), (2,)),
        pages=plan1.pages,
        loaded_group_ids=plan1.loaded_group_ids,
        tenant_id="ta",
    )
    worker._execute_load_task(task2)
    assert disk_reads == 0
    assert torch.equal(
        kv_caches["model.layers.0.self_attn"][1],
        kv_caches["model.layers.0.self_attn"][2],
    )
    assert torch.equal(
        kv_caches["model.layers.1.linear_attn"][1],
        kv_caches["model.layers.1.linear_attn"][2],
    )
    # Mutating block 1 MUST NOT affect block 2 or cached tensors (no aliasing!)
    kv_caches["model.layers.0.self_attn"][1].fill_(-123.0)
    task3 = MongrelKVLoadTask(
        req_id="req-3",
        start_token=0,
        num_tokens=16,
        block_ids_by_group=((3,), (3,)),
        pages=plan1.pages,
        loaded_group_ids=plan1.loaded_group_ids,
        tenant_id="ta",
    )
    worker._execute_load_task(task3)
    assert torch.equal(
        kv_caches["model.layers.0.self_attn"][2],
        kv_caches["model.layers.0.self_attn"][3],
    )

    # 4) Tenant B misses tenant A's hydrated cache -> disk read + separate entry
    task_tb = MongrelKVLoadTask(
        req_id="req-tb",
        start_token=0,
        num_tokens=16,
        block_ids_by_group=((4,), (4,)),
        pages=plan1.pages,
        loaded_group_ids=plan1.loaded_group_ids,
        tenant_id="tb",
    )
    worker._execute_load_task(task_tb)
    assert disk_reads == 1
    assert worker._worker_hydrated_cache.entry_count == 2
    assert worker._staging_pool.reuse_hits >= 1

    # register_kv_caches clears worker hydrated cache & bumps generation
    worker.register_kv_caches(kv_caches)
    assert worker._worker_hydrated_cache.entry_count == 0
    assert worker._worker_hydrated_cache.total_bytes == 0

    # 3) Mutable mode (immutable_page_cache=False): re-verifies disk SHA-256 +
    # CRC32 BEFORE using hydrated cache, catching 1-byte tamper fail-closed!
    vllm_cfg_mut = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(page_dir)],
            "require_manifest": False,
            "immutable_page_cache": False,
        },
        block_size=16,
    )
    worker_mut = MongrelKVConnector(vllm_cfg_mut, KVConnectorRole.WORKER, kv_cfg)
    worker_mut.register_kv_caches(kv_caches)
    mut_page_spec = replace(plan1.pages[0], immutable_snapshot=False)
    task_m1 = MongrelKVLoadTask(
        req_id="req-m1",
        start_token=0,
        num_tokens=16,
        block_ids_by_group=((5,), (5,)),
        pages=(mut_page_spec,),
        loaded_group_ids=plan1.loaded_group_ids,
        tenant_id="ta",
    )
    worker_mut._execute_load_task(task_m1)
    assert worker_mut._worker_hydrated_cache.entry_count == 1
    # Tamper 1 byte on disk -> MUST fail closed even though cache has entry!
    bad_blob = bytearray(mhsp_blob)
    bad_blob[-1] ^= 0x01
    mhsp_file.write_bytes(bytes(bad_blob))
    task_m2 = MongrelKVLoadTask(
        req_id="req-m2",
        start_token=0,
        num_tokens=16,
        block_ids_by_group=((6,), (6,)),
        pages=(mut_page_spec,),
        loaded_group_ids=plan1.loaded_group_ids,
        tenant_id="ta",
    )
    with pytest.raises(MongrelKVSecurityError, match="SHA-256"):
        worker_mut._execute_load_task(task_m2)


def test_batched_kernels_match_reference_and_reject_non_canonical():
    """Verify mongrelkv_kernels batched dequantizers match CPU reference across
    BF16, INT8_G32, INT4_G32, Q8_0, and odd-tail Int8Group32 recurrent states,
    and fail closed on canonical violations."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_kernels import (
        dequant_hybrid_int8_g32_recurrent_batched,
        dequant_hybrid_q8_0_kv_batched,
        dequant_mkkv_int4_g32_kv_batched,
        dequant_mkkv_int8_g32_kv_batched,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page import (
        quantize_mkkv_tensor,
    )

    rng = np.random.default_rng(1234)
    # INT8_G32 + INT4_G32 MKKV parity
    k_f32 = rng.standard_normal((8, 2, 64)).astype(np.float32)
    v_f32 = rng.standard_normal((8, 2, 64)).astype(np.float32)
    for quant, fn in (
        (KvQuantKind.INT8_G32, dequant_mkkv_int8_g32_kv_batched),
        (KvQuantKind.INT4_G32, dequant_mkkv_int4_g32_kv_batched),
    ):
        kd, ks = quantize_mkkv_tensor(k_f32, quant)
        vd, vs = quantize_mkkv_tensor(v_f32, quant)
        k_ref = dequantize_mkkv_tensor(kd, ks, quant, (8, 2, 64))
        v_ref = dequantize_mkkv_tensor(vd, vs, quant, (8, 2, 64))
        ref_kv = np.concatenate([k_ref, v_ref], axis=-1)
        if quant is KvQuantKind.INT8_G32:
            kq = torch.from_numpy(np.frombuffer(kd, dtype=np.int8).copy()).reshape(
                1, 8, 2, 2, 32
            )
            vq = torch.from_numpy(np.frombuffer(vd, dtype=np.int8).copy()).reshape(
                1, 8, 2, 2, 32
            )
        else:
            kq = torch.from_numpy(np.frombuffer(kd, dtype=np.int8).copy()).reshape(
                1, 8, 2, 32
            )
            vq = torch.from_numpy(np.frombuffer(vd, dtype=np.int8).copy()).reshape(
                1, 8, 2, 32
            )
        ks_t = torch.from_numpy(np.frombuffer(ks, dtype="<i2").copy()).reshape(
            1, 8, 2, 2
        )
        vs_t = torch.from_numpy(np.frombuffer(vs, dtype="<i2").copy()).reshape(
            1, 8, 2, 2
        )
        got = fn(kq, ks_t, vq, vs_t, torch.float32)[0].numpy()
        np.testing.assert_allclose(got, ref_kv, atol=1e-6)

    # Hybrid Q8_0 parity
    kq8 = _make_q8_0_kv_bytes(k_f32)
    vq8 = _make_q8_0_kv_bytes(v_f32)
    k_q8_ref = dequantize_hybrid_kv_to_f32(kq8, HybridKvType.Q8_0, 8, 2, 64)
    v_q8_ref = dequantize_hybrid_kv_to_f32(vq8, HybridKvType.Q8_0, 8, 2, 64)
    got_q8 = dequant_hybrid_q8_0_kv_batched(
        torch.from_numpy(np.frombuffer(kq8, dtype=np.uint8).copy()).reshape(
            1, 8, 2, 2, 34
        ),
        torch.from_numpy(np.frombuffer(vq8, dtype=np.uint8).copy()).reshape(
            1, 8, 2, 2, 34
        ),
        torch.float32,
    )[0].numpy()
    np.testing.assert_allclose(
        got_q8, np.concatenate([k_q8_ref, v_q8_ref], axis=-1), atol=1e-6
    )

    # Hybrid INT8_G32 recurrent with odd tail (37 elements) parity + canonical reject
    rec = rng.standard_normal(37).astype(np.float32)
    raw_rec = encode_recurrent_state(rec, HybridRecurrentQuant.INT8_G32)
    ref_rec = decode_hybrid_int8_g32(raw_rec, 37)
    got_rec = dequant_hybrid_int8_g32_recurrent_batched(
        torch.from_numpy(np.frombuffer(raw_rec, dtype=np.uint8).copy()).unsqueeze(0),
        37,
        torch.float32,
    )[0].numpy()
    np.testing.assert_allclose(got_rec, ref_rec, atol=1e-6)

    for bad_bytes in (
        bytes([0x00, 0x80, 0x00, 0x00]),  # -0.0 scale
        bytes([0x00, 0x7C, 0x01, 0x00]),  # +Inf scale
        bytes([0x00, 0x00, 0x01, 0x00]),  # zero scale + nonzero q
        bytes([0x00, 0x3C, 0x80, 0x00]),  # q == -128
    ):
        with pytest.raises(MongrelKVCodecError):
            dequant_hybrid_int8_g32_recurrent_batched(
                torch.from_numpy(
                    np.frombuffer(bad_bytes, dtype=np.uint8).copy()
                ).unsqueeze(0),
                2,
                torch.float32,
            )


def test_worker_hydrated_cache_mkkv_partial_slice_lru_and_mhsp_bf16_fp32(
    tmp_path: Path,
):
    """Verify full-page MKKV hydrated-cache entry serves partial-overlap slices,
    respects bounded LRU max_entries, and MHSP BF16/FP32 recurrent states load
    via raw device staging without crashing."""
    # 1) MKKV full load -> cached -> partial slice hit + LRU eviction at max_entries=1
    layers_a = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=32, seed=411)
    layers_b = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=32, seed=412)
    blob_a = encode_mkkv_v1(
        scope="fa_5_11_17_23",
        quant=KvQuantKind.INT8_G32,
        n_tokens=32,
        layers_kv=layers_a,
    )
    blob_b = encode_mkkv_v1(
        scope="fa_5_11_17_23",
        quant=KvQuantKind.BF16,
        n_tokens=32,
        layers_kv=layers_b,
    )
    file_a = tmp_path / "a.mkkv"
    file_b = tmp_path / "b.mkkv"
    file_a.write_bytes(blob_a)
    file_b.write_bytes(blob_b)

    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "require_manifest": False,
            "immutable_page_cache": True,
            "worker_hydrated_cache_max_entries": 1,
        },
        block_size=16,
    )
    global_layers = [f"model.layers.{lid}.self_attn.attn" for lid in (5, 11, 17, 23)]
    g_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=BOLT_GLOBAL_HEAD_DIM,
        dtype=torch.bfloat16,
    )
    kv_cfg, caches = allocate_kv_caches(
        cfg,
        [make_kv_cache_group(global_layers, g_spec, manager_cls=FullAttentionManager)],
        num_blocks=16,
        device="cpu",
    )
    worker = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(caches)

    spec_a_full = MongrelKVPageLoadSpec(
        source_kind="file",
        token_offset=0,
        n_tokens=32,
        expected_sha256=compute_sha256_hex(blob_a),
        expected_crc32=compute_crc32(blob_a),
        magic=MONGREL_KV_MAGIC,
        path=str(file_a),
        scheduler_policy_digest=worker._policy_digest,
        immutable_snapshot=True,
    )
    worker._execute_load_task(
        MongrelKVLoadTask(
            req_id="mkkv-full",
            start_token=0,
            num_tokens=32,
            block_ids_by_group=((1, 2),),
            pages=(spec_a_full,),
            loaded_group_ids=(0,),
        )
    )
    assert worker._worker_hydrated_cache.entry_count == 1
    # Partial slice [16, 32) hits cached full page directly into block 4!
    spec_a_slice = replace(spec_a_full, source_token_start=16, load_token_count=16)
    worker._execute_load_task(
        MongrelKVLoadTask(
            req_id="mkkv-slice",
            start_token=16,
            num_tokens=16,
            block_ids_by_group=((3, 4),),
            pages=(spec_a_slice,),
            loaded_group_ids=(0,),
        )
    )
    for lname in global_layers:
        assert torch.equal(caches[lname][2], caches[lname][4])

    # Loading page B evicts page A because worker_hydrated_cache_max_entries == 1
    spec_b = MongrelKVPageLoadSpec(
        source_kind="file",
        token_offset=0,
        n_tokens=32,
        expected_sha256=compute_sha256_hex(blob_b),
        expected_crc32=compute_crc32(blob_b),
        magic=MONGREL_KV_MAGIC,
        path=str(file_b),
        scheduler_policy_digest=worker._policy_digest,
        immutable_snapshot=True,
    )
    worker._execute_load_task(
        MongrelKVLoadTask(
            req_id="mkkv-b",
            start_token=0,
            num_tokens=32,
            block_ids_by_group=((5, 6),),
            pages=(spec_b,),
            loaded_group_ids=(0,),
        )
    )
    assert worker._worker_hydrated_cache.entry_count == 1

    # 2) MHSP with BF16 and FP32 recurrent_quant loads cleanly via raw device path
    qpage = _make_qwen4_page(n_pos=16, kv_type=HybridKvType.F16, head_dim=64, has_mtp=0)
    qhdr = qpage.header
    cfg_q = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "require_manifest": False,
        },
        block_size=16,
    )
    attn_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=qhdr.n_kv_heads,
        head_size=qhdr.head_dim,
        dtype=torch.bfloat16,
    )
    gdn_spec = MambaSpec(
        shapes=(
            (qhdr.gdn_dconv - 1, qhdr.gdn_c),
            (qhdr.gdn_nv, qhdr.gdn_dv, qhdr.gdn_dk),
        ),
        dtypes=(torch.float32, torch.float32),
        block_size=16,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    max_p = max(attn_spec.page_size_bytes, gdn_spec.page_size_bytes)
    attn_spec = replace(attn_spec, page_size_padded=max_p)
    gdn_spec = replace(gdn_spec, page_size_padded=max_p)
    kv_cfg_q, caches_q = allocate_kv_caches(
        cfg_q,
        [
            make_kv_cache_group(
                ["model.layers.0.self_attn"],
                attn_spec,
                manager_cls=FullAttentionManager,
            ),
            make_kv_cache_group(
                ["model.layers.1.linear_attn"],
                gdn_spec,
                manager_config=MambaManager.config(enable_prefix_caching=True),
            ),
        ],
        num_blocks=8,
        device="cpu",
    )
    worker_q = MongrelKVConnector(cfg_q, KVConnectorRole.WORKER, kv_cfg_q)
    worker_q.register_kv_caches(caches_q)
    for rq in (HybridRecurrentQuant.BF16, HybridRecurrentQuant.FP32):
        qblob = qpage.encode(rq)
        qf = tmp_path / f"q_{rq.value}.mhsp"
        qf.write_bytes(qblob)
        qspec = MongrelKVPageLoadSpec(
            source_kind="file",
            token_offset=0,
            n_tokens=16,
            expected_sha256=compute_sha256_hex(qblob),
            expected_crc32=compute_crc32(qblob),
            magic=MHSP_MAGIC,
            path=str(qf),
            scheduler_policy_digest=worker_q._policy_digest,
        )
        worker_q._execute_load_task(
            MongrelKVLoadTask(
                req_id=f"mhsp-{rq.value}",
                start_token=0,
                num_tokens=16,
                block_ids_by_group=((1,), (1,)),
                pages=(qspec,),
                loaded_group_ids=(0, 1),
            )
        )
        _conv_v, ssm_v = gdn_spec.split_states(caches_q["model.layers.1.linear_attn"])
        assert not torch.all(ssm_v[1] == 0)


def test_partial_scatter_failure_rolls_back_earlier_layers_and_preserves_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """If layer 2 in a 3-layer fallback scatter group raises mid-commit, layer 1's
    newly written slots are scrubbed back to zero while previously warmed prefix
    tokens remain untouched (F2)."""
    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector as mc

    layers_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=16, seed=901)
    blob = encode_mkkv_v1(
        scope="fa_5_11_17_23",
        quant=KvQuantKind.BF16,
        n_tokens=16,
        layers_kv=layers_kv,
    )
    mkkv_file = tmp_path / "rollback.mkkv"
    mkkv_file.write_bytes(blob)

    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    global_layers = [f"model.layers.{lid}.self_attn.attn" for lid in (5, 11, 17, 23)]
    g_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=BOLT_GLOBAL_HEAD_DIM,
        dtype=torch.float32,
    )
    kv_cfg, caches = allocate_kv_caches(
        cfg,
        [make_kv_cache_group(global_layers, g_spec, manager_cls=FullAttentionManager)],
        num_blocks=8,
        device="cpu",
    )
    # Block 1 holds previously warmed prefix [0, 16); block 2 is newly allocated
    # destination for pos_offset=16..32.
    for t in caches.values():
        t[1].fill_(3.25)
        t[2].zero_()

    worker = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(caches)

    orig_scatter = mc.scatter_kv_layers_batched

    def _failing_scatter(
        kv_caches, src_tensors, kb_dev, so_dev, *, rollback_journal=None
    ):
        # Write layer 0 into block 2, record in rollback_journal, then fail on layer 1!
        dst0 = kv_caches[0].transpose(1, 2)
        if rollback_journal is not None:
            rollback_journal.append((dst0, kb_dev, so_dev))
        dst0[kb_dev, so_dev] = src_tensors[0]
        assert not torch.all(kv_caches[0][2] == 0)
        raise RuntimeError("injected mid-group scatter failure on layer 1")

    monkeypatch.setattr(mc, "scatter_kv_layers_batched", _failing_scatter)
    spec = MongrelKVPageLoadSpec(
        source_kind="file",
        token_offset=16,
        n_tokens=16,
        expected_sha256=compute_sha256_hex(blob),
        expected_crc32=compute_crc32(blob),
        magic=MONGREL_KV_MAGIC,
        path=str(mkkv_file),
        captured_token_origin=16,
        scheduler_policy_digest=worker._policy_digest,
    )
    with pytest.raises(RuntimeError, match="injected mid-group scatter failure"):
        worker._execute_load_task(
            MongrelKVLoadTask(
                req_id="rb-test",
                start_token=16,
                num_tokens=16,
                block_ids_by_group=((1, 2),),
                pages=(spec,),
                loaded_group_ids=(0,),
            )
        )
    # Layer 0's newly written block 2 MUST be scrubbed to 0; warmed block 1 intact!
    for lname in global_layers:
        assert torch.all(caches[lname][2] == 0)
        assert torch.all(caches[lname][1] == 3.25)

    # Also verify real scatter_kv_layers_batched records writes incrementally on error
    monkeypatch.setattr(mc, "scatter_kv_layers_batched", orig_scatter)
    journal: list = []
    c0 = torch.zeros((4, 2, 16, 8), dtype=torch.float32)
    c1 = torch.zeros((4, 2, 16, 8), dtype=torch.float32)
    s0 = torch.ones((4, 2, 8), dtype=torch.float32)
    s1_bad = torch.ones((99, 2, 8), dtype=torch.float32)  # wrong token count -> raises
    kb = torch.tensor([1, 1, 1, 1], dtype=torch.int64)
    so = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    with pytest.raises(RuntimeError):
        orig_scatter([c0, c1], [s0, s1_bad], kb, so, rollback_journal=journal)
    # Layer 0 wrote before layer 1 failed and is captured in journal!
    assert len(journal) >= 1
    assert journal[0][0].data_ptr() == c0.data_ptr()


def test_tp_sharded_recurrent_cache_owns_compact_storage_and_packed_tok_hist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify F4 (TP-sharded recurrent cache entries own compact storage without
    pinning full multi-rank backing buffers), F5 (scheduler summary stores packed
    le32 tok_hist bytes with exact byte accounting and rejects int64 overflow/
    mismatch), and F7 (batched recurrent staging rejects non-finite conv/SSM
    with per-layer diagnostics)."""
    from types import SimpleNamespace

    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector as mc

    q_page = _make_qwen4_page(
        n_pos=16,
        kv_type=HybridKvType.F16,
        head_dim=64,
        gdn_nv=8,
        gdn_dk=8,
        gdn_dv=16,
        has_mtp=0,
    )
    q_bytes = q_page.encode(HybridRecurrentQuant.INT8_G32)
    q_file = tmp_path / "q_tp4.mhsp"
    q_file.write_bytes(q_bytes)
    q_hdr = q_page.header
    q_dim = q_hdr.gdn_nk * q_hdr.gdn_dk
    v_dim = q_hdr.gdn_nv * q_hdr.gdn_dv

    for tp_size in (2, 4):
        local_gdn_c = (q_dim // tp_size) * 2 + (v_dim // tp_size)
        monkeypatch.setattr(mc, "_get_tp_rank_and_size", lambda ts=tp_size: (0, ts))
        vllm_cfg = _make_hybrid_vllm_config(
            kv_connector_extra_config={
                "allowed_page_dirs": [str(tmp_path)],
                "require_manifest": False,
                "immutable_page_cache": True,
            },
            block_size=16,
        )
        attn_spec = AttentionSpec(
            block_size=16,
            num_kv_heads=max(1, q_hdr.n_kv_heads // tp_size),
            head_size=q_hdr.head_dim,
            dtype=torch.float32,
        )
        if q_hdr.n_kv_heads % tp_size != 0:
            continue
        gdn_spec = MambaSpec(
            block_size=16,
            shapes=(
                (q_hdr.gdn_dconv - 1, local_gdn_c),
                (q_hdr.gdn_nv // tp_size, q_hdr.gdn_dv, q_hdr.gdn_dk),
            ),
            dtypes=(torch.float32, torch.float32),
            mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        )
        max_p = max(attn_spec.page_size_bytes, gdn_spec.page_size_bytes)
        attn_spec = replace(attn_spec, page_size_padded=max_p)
        gdn_spec = replace(gdn_spec, page_size_padded=max_p)
        kv_cfg, kv_caches = allocate_kv_caches(
            vllm_cfg,
            [
                make_kv_cache_group(
                    ["model.layers.0.self_attn"],
                    attn_spec,
                    manager_cls=FullAttentionManager,
                ),
                make_kv_cache_group(
                    ["model.layers.1.linear_attn"],
                    gdn_spec,
                    manager_config=MambaManager.config(enable_prefix_caching=True),
                ),
            ],
            num_blocks=8,
            device="cpu",
        )
        sched = MongrelKVConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = MongrelKVConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
        worker.register_kv_caches(kv_caches)

        req = _create_request_with_tokens(
            q_page.tok_hist.tolist() + [1, 2], max_tokens=1
        )
        req.kv_transfer_params = {"mongrel_kv_page": "q_tp4.mhsp"}
        plan = sched._prepare_request_plan(req)

        # F5: Verify compact le32 tok_hist bytes + exact byte accounting
        assert sched._scheduler_digest_cache.entry_count == 1
        summary = next(iter(sched._scheduler_digest_cache._entries.values()))[0]
        assert isinstance(summary.mhsp_tok_hist_le32, bytes)
        assert len(summary.mhsp_tok_hist_le32) == 16 * 4
        assert summary.estimated_bytes == 512 + 16 * 4

        # F5: Overflowing / mismatched token IDs fail closed without int32 wrap
        bad_req = SimpleNamespace(
            request_id="bad-overflow",
            kv_transfer_params={"mongrel_kv_page": "q_tp4.mhsp"},
            prompt_token_ids=[int(q_page.tok_hist[0]) + (1 << 32)]
            + q_page.tok_hist.tolist()[1:]
            + [1, 2],
            num_tokens=18,
            cache_salt=None,
        )
        with pytest.raises(MongrelKVSecurityError, match="tok_hist"):
            sched._prepare_request_plan(bad_req)

        bad_req_real = _create_request_with_tokens(
            [int(q_page.tok_hist[0]) + 1] + q_page.tok_hist.tolist()[1:] + [1, 2],
            max_tokens=1,
        )
        bad_req_real.kv_transfer_params = {"mongrel_kv_page": "q_tp4.mhsp"}
        with pytest.raises(MongrelKVSecurityError, match="tok_hist"):
            sched._prepare_request_plan(bad_req_real)

        # F4: Cached TP-sharded SSM tensor must own exact compact shard storage!
        worker._execute_load_task(
            MongrelKVLoadTask(
                req_id=f"tp{tp_size}",
                start_token=0,
                num_tokens=16,
                block_ids_by_group=((1,), (1,)),
                pages=plan.pages,
                loaded_group_ids=plan.loaded_group_ids,
                tenant_id="default",
            )
        )
        assert worker._worker_hydrated_cache.entry_count == 1
        cached_entry = next(iter(worker._worker_hydrated_cache._entries.values()))[0]
        for _lname, kind, tensors in cached_entry.block_sources:
            if kind == "mamba_state":
                for t in tensors:
                    if t is not None:
                        logical = t.numel() * t.element_size()
                        assert t.untyped_storage().nbytes() == logical
        assert cached_entry.total_bytes >= sum(
            t.numel() * t.element_size() for _, t, _ in cached_entry.attn_sources
        ) + sum(
            t.numel() * t.element_size()
            for _, _, ts in cached_entry.block_sources
            for t in ts
            if t is not None
        )

    # Also directly verify TP=2, 4, 8 compact shard ownership (even with
    # allow_gdn_transpose=False where slice along dim 0 is already contiguous)
    q_dec_raw = decode_mhsp(q_bytes, decode_recurrent_states=False)
    gdn_state = q_dec_raw.layers[1].gdn
    assert gdn_state is not None and gdn_state.raw_state_bytes is not None
    for tp_size in (2, 4, 8):
        vllm_cfg_m = _make_hybrid_vllm_config(
            kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
            block_size=16,
        )
        gdn_spec_m = MambaSpec(
            block_size=16,
            shapes=(
                (q_hdr.gdn_dconv - 1, q_hdr.gdn_c),
                (q_hdr.gdn_nv // tp_size, q_hdr.gdn_dv, q_hdr.gdn_dk),
            ),
            dtypes=(torch.float32, torch.float32),
            mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
            tp_replicated=True,
        )
        kv_cfg_m, kv_caches_m = allocate_kv_caches(
            vllm_cfg_m,
            [
                make_kv_cache_group(
                    ["model.layers.1.linear_attn"],
                    gdn_spec_m,
                    manager_config=MambaManager.config(enable_prefix_caching=True),
                )
            ],
            num_blocks=4,
            device="cpu",
        )
        w_m = MongrelKVConnector(vllm_cfg_m, KVConnectorRole.WORKER, kv_cfg_m)
        w_m.register_kv_caches(kv_caches_m)
        binding_m = w_m._resolve_mamba_binding(1)
        assert binding_m is not None
        _copies, cache_srcs = w_m._stage_mamba_layers_batched(
            [(binding_m, gdn_state.conv_state, gdn_state.raw_state_bytes, None)],
            conv_shape_sd=(q_hdr.gdn_dconv - 1, q_hdr.gdn_c),
            ssm_shape_src=(q_hdr.gdn_nv, q_hdr.gdn_dv, q_hdr.gdn_dk),
            recurrent_quant=HybridRecurrentQuant.INT8_G32,
            task=MongrelKVLoadTask(
                req_id=f"tp{tp_size}-mamba",
                start_token=0,
                num_tokens=16,
                block_ids_by_group=((1,),),
                pages=(),
                loaded_group_ids=(0,),
            ),
            end_token=16,
            tp_rank=0,
            tp_size=tp_size,
            conv_component_spec=("replicated", ()),
            allow_gdn_transpose=False,
        )
        ssm_cached = cache_srcs[0][2][1]
        assert ssm_cached is not None
        assert ssm_cached.shape == (q_hdr.gdn_nv // tp_size, q_hdr.gdn_dv, q_hdr.gdn_dk)
        assert (
            ssm_cached.untyped_storage().nbytes()
            == ssm_cached.numel() * ssm_cached.element_size()
        )

    monkeypatch.setattr(mc, "_get_tp_rank_and_size", lambda: (0, 1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_triton_batched_kernels_and_long_scatter_grid_on_gpu():
    """Accelerator-gated parity test exercising real Triton INT8_G32, INT4_G32,
    Q8_0, and scatter launches including >65,535 token grid-X boundary (F3/F8)."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_kernels import (
        dequant_hybrid_q8_0_kv_batched,
        dequant_mkkv_int4_g32_kv_batched,
        dequant_mkkv_int8_g32_kv_batched,
        scatter_kv_layers_batched,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page import (
        quantize_mkkv_tensor,
    )

    dev = torch.device("cuda")
    rng = np.random.default_rng(2026)
    k_f32 = rng.standard_normal((19, 2, 64)).astype(np.float32)
    v_f32 = rng.standard_normal((19, 2, 64)).astype(np.float32)

    for quant, fn in (
        (KvQuantKind.INT8_G32, dequant_mkkv_int8_g32_kv_batched),
        (KvQuantKind.INT4_G32, dequant_mkkv_int4_g32_kv_batched),
    ):
        kd, ks = quantize_mkkv_tensor(k_f32, quant)
        vd, vs = quantize_mkkv_tensor(v_f32, quant)
        ref = np.concatenate(
            [
                dequantize_mkkv_tensor(kd, ks, quant, (19, 2, 64)),
                dequantize_mkkv_tensor(vd, vs, quant, (19, 2, 64)),
            ],
            axis=-1,
        )
        if quant is KvQuantKind.INT8_G32:
            kq = (
                torch.from_numpy(np.frombuffer(kd, dtype=np.int8).copy())
                .reshape(1, 19, 2, 2, 32)
                .to(dev)
            )
            vq = (
                torch.from_numpy(np.frombuffer(vd, dtype=np.int8).copy())
                .reshape(1, 19, 2, 2, 32)
                .to(dev)
            )
        else:
            kq = (
                torch.from_numpy(np.frombuffer(kd, dtype=np.int8).copy())
                .reshape(1, 19, 2, 32)
                .to(dev)
            )
            vq = (
                torch.from_numpy(np.frombuffer(vd, dtype=np.int8).copy())
                .reshape(1, 19, 2, 32)
                .to(dev)
            )
        ks_t = (
            torch.from_numpy(np.frombuffer(ks, dtype="<i2").copy())
            .reshape(1, 19, 2, 2)
            .to(dev)
        )
        vs_t = (
            torch.from_numpy(np.frombuffer(vs, dtype="<i2").copy())
            .reshape(1, 19, 2, 2)
            .to(dev)
        )
        got = fn(kq, ks_t, vq, vs_t, torch.bfloat16)[0].float().cpu().numpy()
        ref_bf16 = torch.from_numpy(ref).to(torch.bfloat16).float().numpy()
        np.testing.assert_array_equal(got, ref_bf16)

    kq8 = _make_q8_0_kv_bytes(k_f32)
    vq8 = _make_q8_0_kv_bytes(v_f32)
    ref_q8 = np.concatenate(
        [
            dequantize_hybrid_kv_to_f32(kq8, HybridKvType.Q8_0, 19, 2, 64),
            dequantize_hybrid_kv_to_f32(vq8, HybridKvType.Q8_0, 19, 2, 64),
        ],
        axis=-1,
    )
    got_q8 = (
        dequant_hybrid_q8_0_kv_batched(
            torch.from_numpy(np.frombuffer(kq8, dtype=np.uint8).copy())
            .reshape(1, 19, 2, 2, 34)
            .to(dev),
            torch.from_numpy(np.frombuffer(vq8, dtype=np.uint8).copy())
            .reshape(1, 19, 2, 2, 34)
            .to(dev),
            torch.bfloat16,
        )[0]
        .float()
        .cpu()
        .numpy()
    )
    np.testing.assert_array_equal(
        got_q8, torch.from_numpy(ref_q8).to(torch.bfloat16).float().numpy()
    )

    # F3: Scatter > 65,535 tokens across 2 homogeneous BF16 layers
    for n_tok in (65535, 65536, 65537):
        bs = 16
        n_blks = (n_tok + bs - 1) // bs + 1
        c0 = torch.zeros((n_blks, 1, bs, 32), dtype=torch.bfloat16, device=dev)
        c1 = torch.zeros((n_blks, 1, bs, 32), dtype=torch.bfloat16, device=dev)
        s0 = torch.randn((n_tok, 1, 32), dtype=torch.bfloat16, device=dev)
        s1 = torch.randn((n_tok, 1, 32), dtype=torch.bfloat16, device=dev)
        pos = torch.arange(n_tok, dtype=torch.int64, device=dev)
        kb = pos // bs
        so = pos % bs
        scatter_kv_layers_batched([c0, c1], [s0, s1], kb, so)
        assert torch.equal(c0.transpose(1, 2)[kb, so], s0)
        assert torch.equal(c1.transpose(1, 2)[kb, so], s1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_cuda_kernels_fallback_when_has_triton_false(monkeypatch: pytest.MonkeyPatch):
    """Verify CUDA dequant and batched scatter fall back cleanly to PyTorch
    device ops instead of crashing when HAS_TRITON is False."""
    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_kernels as mk
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page import (
        quantize_mkkv_tensor,
    )

    monkeypatch.setattr(mk, "HAS_TRITON", False)
    dev = torch.device("cuda")
    rng = np.random.default_rng(2027)
    k_f32 = rng.standard_normal((8, 2, 64)).astype(np.float32)
    v_f32 = rng.standard_normal((8, 2, 64)).astype(np.float32)

    for quant, fn in (
        (KvQuantKind.INT8_G32, mk.dequant_mkkv_int8_g32_kv_batched),
        (KvQuantKind.INT4_G32, mk.dequant_mkkv_int4_g32_kv_batched),
    ):
        kd, ks = quantize_mkkv_tensor(k_f32, quant)
        vd, vs = quantize_mkkv_tensor(v_f32, quant)
        ref = np.concatenate(
            [
                dequantize_mkkv_tensor(kd, ks, quant, (8, 2, 64)),
                dequantize_mkkv_tensor(vd, vs, quant, (8, 2, 64)),
            ],
            axis=-1,
        )
        shape_q = (1, 8, 2, 2, 32) if quant is KvQuantKind.INT8_G32 else (1, 8, 2, 32)
        kq = (
            torch.from_numpy(np.frombuffer(kd, dtype=np.int8).copy())
            .reshape(shape_q)
            .to(dev)
        )
        vq = (
            torch.from_numpy(np.frombuffer(vd, dtype=np.int8).copy())
            .reshape(shape_q)
            .to(dev)
        )
        ks_t = (
            torch.from_numpy(np.frombuffer(ks, dtype="<i2").copy())
            .reshape(1, 8, 2, 2)
            .to(dev)
        )
        vs_t = (
            torch.from_numpy(np.frombuffer(vs, dtype="<i2").copy())
            .reshape(1, 8, 2, 2)
            .to(dev)
        )
        got = fn(kq, ks_t, vq, vs_t, torch.bfloat16)[0].float().cpu().numpy()
        np.testing.assert_array_equal(
            got, torch.from_numpy(ref).to(torch.bfloat16).float().numpy()
        )

    kq8 = _make_q8_0_kv_bytes(k_f32)
    vq8 = _make_q8_0_kv_bytes(v_f32)
    ref_q8 = np.concatenate(
        [
            dequantize_hybrid_kv_to_f32(kq8, HybridKvType.Q8_0, 8, 2, 64),
            dequantize_hybrid_kv_to_f32(vq8, HybridKvType.Q8_0, 8, 2, 64),
        ],
        axis=-1,
    )
    got_q8 = (
        mk.dequant_hybrid_q8_0_kv_batched(
            torch.from_numpy(np.frombuffer(kq8, dtype=np.uint8).copy())
            .reshape(1, 8, 2, 2, 34)
            .to(dev),
            torch.from_numpy(np.frombuffer(vq8, dtype=np.uint8).copy())
            .reshape(1, 8, 2, 2, 34)
            .to(dev),
            torch.bfloat16,
        )[0]
        .float()
        .cpu()
        .numpy()
    )
    np.testing.assert_array_equal(
        got_q8, torch.from_numpy(ref_q8).to(torch.bfloat16).float().numpy()
    )

    c0 = torch.zeros((2, 1, 16, 32), dtype=torch.bfloat16, device=dev)
    c1 = torch.zeros((2, 1, 16, 32), dtype=torch.bfloat16, device=dev)
    s0 = torch.randn((8, 1, 32), dtype=torch.bfloat16, device=dev)
    s1 = torch.randn((8, 1, 32), dtype=torch.bfloat16, device=dev)
    kb = torch.zeros((8,), dtype=torch.int64, device=dev)
    so = torch.arange(8, dtype=torch.int64, device=dev)
    mk.scatter_kv_layers_batched([c0, c1], [s0, s1], kb, so)
    assert torch.equal(c0.transpose(1, 2)[kb, so], s0)
    assert torch.equal(c1.transpose(1, 2)[kb, so], s1)


def test_recurrent_int8_staging_single_host_sync_and_triton_scatter_ast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify F10 (single tensor __bool__ host sync for standalone INT8
    dequantization and for homogeneous + heterogeneous multi-layer recurrent
    staging) and F9 (no unsupported Triton AST Delete nodes in
    _scatter_kv_layers_batched_kernel)."""
    import ast
    import inspect

    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_kernels import (
        _scatter_kv_layers_batched_kernel,
        dequant_hybrid_int8_g32_recurrent_batched,
    )

    # F9: Verify _scatter_kv_layers_batched_kernel has no unsupported AST Delete
    # nodes (and compile offline Triton AST if triton.compiler is available).
    fn_obj = getattr(
        _scatter_kv_layers_batched_kernel, "fn", _scatter_kv_layers_batched_kernel
    )
    fn_src = inspect.getsource(fn_obj)
    tree = ast.parse(fn_src)
    assert not any(isinstance(node, ast.Delete) for node in ast.walk(tree))

    # F10: Count torch.Tensor.__bool__ invocations across standalone & staged paths.
    orig_bool = torch.Tensor.__bool__
    bool_count = 0

    def _counting_bool(self):
        nonlocal bool_count
        bool_count += 1
        return orig_bool(self)

    monkeypatch.setattr(torch.Tensor, "__bool__", _counting_bool)

    rng = np.random.default_rng(777)
    for n_el in (32, 37):
        raw_rec = encode_recurrent_state(
            rng.standard_normal(n_el).astype(np.float32),
            HybridRecurrentQuant.INT8_G32,
        )
        raw_t = torch.from_numpy(
            np.frombuffer(raw_rec, dtype=np.uint8).copy()
        ).unsqueeze(0)
        for dt in (torch.float32, torch.bfloat16):
            bool_count = 0
            dequant_hybrid_int8_g32_recurrent_batched(raw_t, n_el, dt)
            assert bool_count == 1, f"expected 1 sync for n_el={n_el} dt={dt}"

    # Multi-layer homogeneous & heterogeneous _stage_mamba_layers_batched: 1 sync!
    qpage = _make_qwen4_page(n_pos=16, kv_type=HybridKvType.F16, head_dim=64, has_mtp=0)
    qhdr = qpage.header
    qblob = qpage.encode(HybridRecurrentQuant.INT8_G32)
    qdec = decode_mhsp(qblob, decode_recurrent_states=False)
    gdn_state = qdec.layers[1].gdn
    assert gdn_state is not None and gdn_state.raw_state_bytes is not None

    for hetero in (False, True):
        cfg = _make_hybrid_vllm_config(
            kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
            block_size=16,
        )
        spec_a = MambaSpec(
            block_size=16,
            shapes=(
                (qhdr.gdn_dconv - 1, qhdr.gdn_c),
                (qhdr.gdn_nv, qhdr.gdn_dv, qhdr.gdn_dk),
            ),
            dtypes=(torch.float32, torch.float32),
            mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        )
        spec_b = MambaSpec(
            block_size=16,
            shapes=(
                (qhdr.gdn_dconv - 1, qhdr.gdn_c),
                (qhdr.gdn_nv, qhdr.gdn_dv, qhdr.gdn_dk),
            ),
            dtypes=(torch.bfloat16, torch.bfloat16)
            if hetero
            else (torch.float32, torch.float32),
            mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        )
        max_p = max(spec_a.page_size_bytes, spec_b.page_size_bytes)
        spec_a = replace(spec_a, page_size_padded=max_p)
        spec_b = replace(spec_b, page_size_padded=max_p)
        kv_cfg, caches = allocate_kv_caches(
            cfg,
            [
                make_kv_cache_group(
                    ["model.layers.0.linear_attn"],
                    spec_a,
                    manager_config=MambaManager.config(enable_prefix_caching=True),
                ),
                make_kv_cache_group(
                    ["model.layers.1.linear_attn"],
                    spec_b,
                    manager_config=MambaManager.config(enable_prefix_caching=True),
                ),
            ],
            num_blocks=4,
            device="cpu",
        )
        w = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
        w.register_kv_caches(caches)
        b0 = w._resolve_mamba_binding(0)
        b1 = w._resolve_mamba_binding(1)
        assert b0 is not None and b1 is not None
        task = MongrelKVLoadTask(
            req_id=f"sync-h{int(hetero)}",
            start_token=0,
            num_tokens=16,
            block_ids_by_group=((1,), (1,)),
            pages=(),
            loaded_group_ids=(0, 1),
        )
        bool_count = 0
        w._stage_mamba_layers_batched(
            [
                (b0, gdn_state.conv_state, gdn_state.raw_state_bytes, None),
                (b1, gdn_state.conv_state, gdn_state.raw_state_bytes, None),
            ],
            conv_shape_sd=(qhdr.gdn_dconv - 1, qhdr.gdn_c),
            ssm_shape_src=(qhdr.gdn_nv, qhdr.gdn_dv, qhdr.gdn_dk),
            recurrent_quant=HybridRecurrentQuant.INT8_G32,
            task=task,
            end_token=16,
            tp_rank=0,
            tp_size=1,
            conv_component_spec=("replicated", ()),
            allow_gdn_transpose=False,
        )
        assert bool_count == 1, f"expected 1 sync for hetero={hetero}, got {bool_count}"


def test_warmup_mongrelkv_kernels_cpu_noop_and_specialization_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify warmup_mongrelkv_kernels skips gracefully on CPU/non-Triton,
    specializes every unique model KV geometry (multi-head_dim SWA + Global,
    HND + NHD) without mutating kv_caches, and MongrelKVConnector.register_kv_caches
    invokes and deduplicates startup warmup cleanly."""
    import inspect

    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector as mc_mod
    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_kernels as mk_mod
    import vllm.v1.worker.gpu.block_table as bt_mod

    # All 3 dequant kernels must avoid specializing n_rows so 1 warmup binary
    # covers every runtime batch size with zero recompilation.

    for k in (
        mk_mod._dequant_int8_g32_kv_kernel,
        mk_mod._dequant_int4_g32_kv_kernel,
        mk_mod._dequant_q8_0_kv_kernel,
    ):
        if mk_mod.HAS_TRITON:
            assert "n_rows" in set(getattr(k, "do_not_specialize", ()))
        else:
            assert '"n_rows"' in inspect.getsource(k)

    # CPU / None -> safe 0-launch no-op
    assert mk_mod.warmup_mongrelkv_kernels(None) == 0
    cpu_cache = torch.zeros((2, 4, 16, 128), dtype=torch.bfloat16)
    assert mk_mod.warmup_mongrelkv_kernels({"layer.0": cpu_cache}) == 0

    # Mocked GPU geometry test: Gemma4-like dual geometry (SWA H=8,D=256 +
    # Global H=2,D=512, both HND & NHD) + non-KV Mamba tensor ignored!
    launches: list[tuple[str, dict[str, Any]]] = []

    def _make_stub(name: str):
        class _Stub:
            def __getitem__(self, _grid):
                def _call(*_args, **kwargs):
                    launches.append((name, dict(kwargs)))

                return _call

        return _Stub()

    scatter_calls: list[tuple[tuple[int, ...], tuple[int, ...], torch.dtype]] = []

    def _fake_scatter(kv_caches, src_tensors, _kb, _so, **_kw):
        assert len(kv_caches) == 2 and len(src_tensors) == 2
        assert kv_caches[0] is not kv_caches[1]
        scatter_calls.append(
            (
                tuple(kv_caches[0].shape),
                tuple(kv_caches[0].stride()),
                kv_caches[0].dtype,
            )
        )
        return []

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    def _as_fake_cuda(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_FakeCudaTensor)

    swa_t = _as_fake_cuda(torch.full((4, 8, 64, 512), 1.5, dtype=torch.bfloat16))
    swa_dup = _as_fake_cuda(torch.full((4, 8, 64, 512), 1.5, dtype=torch.bfloat16))
    glob_nhd = _as_fake_cuda(
        torch.full((4, 64, 2, 1024), 2.5, dtype=torch.bfloat16).transpose(1, 2)
    )
    mamba_t = _as_fake_cuda(torch.zeros((4, 16, 64), dtype=torch.float32))
    swa_snap = swa_t.clone()
    glob_snap = glob_nhd.clone()

    monkeypatch.setattr(mk_mod, "HAS_TRITON", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        mk_mod, "_dequant_int8_g32_kv_kernel", _make_stub("dequant_int8")
    )
    monkeypatch.setattr(
        mk_mod, "_dequant_int4_g32_kv_kernel", _make_stub("dequant_int4")
    )
    monkeypatch.setattr(mk_mod, "_dequant_q8_0_kv_kernel", _make_stub("dequant_q8_0"))
    monkeypatch.setattr(mk_mod, "scatter_kv_layers_batched", _fake_scatter)
    monkeypatch.setattr(
        bt_mod, "_prepare_group_seq_lens_kernel", _make_stub("prepare_gsl")
    )

    n_launched = mk_mod.warmup_mongrelkv_kernels(
        {
            "layer.0": swa_t,
            "layer.1": swa_dup,
            "layer.5": glob_nhd,
            "layer.mamba": mamba_t,
        }
    )
    # 2 unique dequant head_dims (256, 512) * 3 kernels = 6
    # + 2 unique scatter geometries (SWA HND, Global NHD) = 2
    # + 2 prepare_group_seq_lens (HAS_KV_POS_SKIP False/True) = 2 -> 10 total!
    assert n_launched == 10
    assert {
        (kw["HEAD_DIM"], kw["GROUPS_PER_HEAD"], kw["GROUPS_PER_BLOCK"])
        for name, kw in launches
        if name == "dequant_int8"
    } == {(256, 8, 32), (512, 16, 32)}
    assert {
        (kw["HEAD_DIM"], kw["GROUPS_PER_HEAD"])
        for name, kw in launches
        if name == "dequant_q8_0"
    } == {(256, 8), (512, 16)}
    assert {
        kw["HAS_KV_POS_SKIP"] for name, kw in launches if name == "prepare_gsl"
    } == {False, True}
    # Verify HND vs NHD strides preserved on 1-block dummy scatter destinations!
    assert len(scatter_calls) == 2
    assert scatter_calls[0] == (
        (1, 8, 64, 512),
        (8 * 64 * 512, 64 * 512, 512, 1),
        torch.bfloat16,
    )
    assert scatter_calls[1] == (
        (1, 2, 64, 1024),
        (2 * 64 * 1024, 1024, 2 * 1024, 1),
        torch.bfloat16,
    )
    # Never mutates real KV caches!
    assert torch.equal(swa_t, swa_snap)
    assert torch.equal(glob_nhd, glob_snap)

    # Verify MongrelKVConnector.register_kv_caches triggers warmup once per
    # unique geometry and respects kernel_config.enable_jit_warmup=False.
    warmup_calls: list[set[str] | None] = []

    def _recording_warmup(_kv_caches, *, attn_layer_names=None, **_kw):
        warmup_calls.append(
            set(attn_layer_names) if attn_layer_names is not None else None
        )
        return 4

    monkeypatch.setattr(mc_mod, "warmup_mongrelkv_kernels", _recording_warmup)
    cfg = create_vllm_config(
        block_size=16,
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
    )
    kv_cfg, caches = allocate_kv_caches(
        cfg,
        [
            make_kv_cache_group(
                ["model.layers.0.self_attn"],
                AttentionSpec(
                    block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
                ),
            )
        ],
        num_blocks=4,
        device="cpu",
    )
    worker_conn = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker_conn.register_kv_caches(caches)
    assert warmup_calls == [{"model.layers.0.self_attn"}]
    # Re-registering identical geometry is deduplicated
    worker_conn.register_kv_caches(caches)
    assert len(warmup_calls) == 1

    # Disabled enable_jit_warmup skips warmup_mongrelkv_kernels
    cfg_no_jit = create_vllm_config(
        block_size=16,
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
    )
    cfg_no_jit.kernel_config.enable_jit_warmup = False
    worker_conn2 = MongrelKVConnector(cfg_no_jit, KVConnectorRole.WORKER, kv_cfg)
    worker_conn2.register_kv_caches(caches)
    assert len(warmup_calls) == 1


# ---------------------------------------------------------------------------
# Speculative Decoding (MTP + DFlash / DFlash2) Support Tests
# ---------------------------------------------------------------------------


def test_kv_cache_group_draft_layer_names_preservation_and_serialization():
    """KVCacheGroup.draft_layer_names preserves draft ownership through
    from_layers(), for_layers(), deepcopy, replace, and asdict while leaving
    KVCacheLayerConfig equality/grouping behavior untouched."""
    import copy
    from dataclasses import asdict

    from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig

    spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    mgr = FullAttentionManager.config()
    lc_target = KVCacheLayerConfig(mgr, spec, is_draft=False)
    lc_draft = KVCacheLayerConfig(mgr, spec, is_draft=True)
    # is_draft has compare=False so mixed target+MTP grouping is unchanged.
    assert lc_target == lc_draft

    mixed = KVCacheGroup.from_layers(
        {
            "model.layers.0.self_attn.attn": lc_target,
            "mtp.layers.40.self_attn.attn": lc_draft,
        }
    )
    assert mixed.draft_layer_names == frozenset({"mtp.layers.40.self_attn.attn"})

    # Stage-local projection intersects draft_layer_names cleanly.
    target_only = mixed.for_layers({"model.layers.0.self_attn.attn"})
    assert target_only.layer_names == ["model.layers.0.self_attn.attn"]
    assert target_only.draft_layer_names == frozenset()

    draft_only_proj = mixed.for_layers({"mtp.layers.40.self_attn.attn"})
    assert draft_only_proj.draft_layer_names == frozenset(
        {"mtp.layers.40.self_attn.attn"}
    )

    # deepcopy, replace, and asdict preserve draft_layer_names.
    for cloned in (copy.deepcopy(mixed), replace(mixed)):
        assert cloned == mixed
        assert cloned.draft_layer_names == frozenset({"mtp.layers.40.self_attn.attn"})
    assert asdict(mixed)["draft_layer_names"] == frozenset(
        {"mtp.layers.40.self_attn.attn"}
    )

    # Draft-only DFlash group & legacy positional constructor default.
    dflash_grp = KVCacheGroup.from_layers(
        {
            "draft.layers.0.self_attn": KVCacheLayerConfig(
                DFlashSlidingWindowManager.config(sliding_window=128),
                spec,
                is_draft=True,
            )
        }
    )
    assert dflash_grp.draft_layer_names == frozenset({"draft.layers.0.self_attn"})
    legacy_grp = KVCacheGroup({"layer.0": spec}, mgr, 16)
    assert legacy_grp.draft_layer_names == frozenset()


def _make_real_mtp_spec_config(
    *,
    method: str = "mtp",
    num_speculative_tokens: int = 3,
    **extra: Any,
) -> Any:
    from types import SimpleNamespace

    from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig

    attrs: dict[str, Any] = {
        "method": method,
        "num_speculative_tokens": num_speculative_tokens,
        "rejection_sample_method": "standard",
        "prefill_skip_draft_verification": False,
        "prefill_context_kv_only": False,
        "num_speculative_tokens_per_batch_size": None,
        "enable_adaptive_verification": False,
        "disable_by_batch_size": None,
        "max_num_new_slots_for_drafting": 0,
        "max_model_len": None,
        "draft_model_config": None,
        "use_multi_module_mtp": lambda: False,
        "uses_dynamic_speculative_decoding": lambda: False,
    }
    attrs.update(extra)
    sc = SimpleNamespace(**attrs)
    sc.speculator_config = MTPSpeculatorConfig(sc)
    return sc


def _make_real_dflash_spec_config(
    *,
    num_speculative_tokens: int = 7,
    block_size: int | None = 8,
    dflash2: bool = True,
    sample_from_anchor: bool | None = None,
    architectures: list[str] | None = None,
    model_type: str = "qwen3_dflash2",
    **extra: Any,
) -> Any:
    from types import SimpleNamespace

    from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig

    dflash_cfg: dict[str, Any] = {"target_layer_ids": [19, 23, 27, 31, 35]}
    if block_size is not None:
        dflash_cfg["block_size"] = block_size
    if sample_from_anchor is not None:
        dflash_cfg["sample_from_anchor"] = sample_from_anchor
    archs = architectures or (
        ["DFlash2DraftModel"] if dflash2 else ["DFlashDraftModel"]
    )
    draft_mc = SimpleNamespace(
        architectures=archs,
        hf_config=SimpleNamespace(
            architectures=archs,
            model_type=model_type,
            dflash_config=dflash_cfg,
        ),
    )
    sc = SimpleNamespace(
        method="dflash",
        num_speculative_tokens=num_speculative_tokens,
        rejection_sample_method="standard",
        prefill_skip_draft_verification=False,
        prefill_context_kv_only=False,
        num_speculative_tokens_per_batch_size=None,
        enable_adaptive_verification=False,
        disable_by_batch_size=None,
        max_num_new_slots_for_drafting=0,
        max_model_len=None,
        draft_model_config=draft_mc,
        uses_dynamic_speculative_decoding=lambda: False,
        **extra,
    )
    cls = DFlash2SpeculatorConfig if dflash2 else DFlashSpeculatorConfig
    sc.speculator_config = cls(sc)
    return sc


def test_speculative_decoding_topology_allowlist_and_fail_closed_matrix(
    tmp_path: Path,
):
    """Verify strict speculative topology allowlist: exact resolved
    MTPSpeculatorConfig / DFlashSpeculatorConfig / DFlash2SpeculatorConfig pass,
    while unverified methods, missing or spoofed speculator_config, derived
    subclasses, missing DFlash block_size, shared-KV draft aliases, hybrid
    MKKV, or unsafe options fail closed."""
    from types import SimpleNamespace

    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.dspine.config import DSpineSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.gemma4.config import (
        Gemma4MTPSpeculatorConfig,
    )
    from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.config import (
        MultiModuleMTPSpeculatorConfig,
    )

    kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=16, seed=77)
    blob_mkkv = encode_mkkv_v1(
        scope="fa_5_11_17_23", quant=KvQuantKind.BF16, n_tokens=16, layers_kv=kv
    )
    (tmp_path / "m.mkkv").write_bytes(blob_mkkv)

    base_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    # Pure full-attention target group (no target SWA) to test allowlist directly.
    attn_spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    kv_cfg, _ = allocate_kv_caches(
        base_cfg,
        [
            KVCacheGroup.from_layers(
                {
                    "model.layers.0.self_attn": KVCacheLayerConfig(
                        FullAttentionManager.config(), attn_spec
                    ),
                    "mtp.layers.40.self_attn": KVCacheLayerConfig(
                        FullAttentionManager.config(), attn_spec, is_draft=True
                    ),
                }
            )
        ],
        num_blocks=16,
        device="cpu",
    )

    # Spoofed same-named classes MUST be rejected by exact class identity checks.
    class MTPSpeculatorConfig:
        pass

    class DFlash2SpeculatorConfig:
        num_query_tokens = 8

    def _make_conn(spec_obj: Any, *, cfg_mutator=None, custom_kv_cfg=None):
        cfg = _make_hybrid_vllm_config(
            kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
            block_size=16,
        )
        cfg.speculative_config = spec_obj
        if cfg_mutator is not None:
            cfg_mutator(cfg)
        return MongrelKVConnector(
            cfg, KVConnectorRole.SCHEDULER, custom_kv_cfg or kv_cfg
        )

    # 1. Verified allowlist passes _check_supported_execution_topology().
    for ok_spec in (
        _make_real_mtp_spec_config(
            method="mtp", num_speculative_tokens=3, kv_cache_dtype="bfloat16"
        ),
        _make_real_mtp_spec_config(method="qwen4_exp_mtp", num_speculative_tokens=1),
        _make_real_dflash_spec_config(
            num_speculative_tokens=7,
            block_size=8,
            dflash2=False,
            model_type="qwen3_dflash",
        ),
        _make_real_dflash_spec_config(
            num_speculative_tokens=7,
            block_size=8,
            dflash2=True,
        ),
        _make_real_dflash_spec_config(
            num_speculative_tokens=8,
            block_size=8,
            dflash2=True,
            sample_from_anchor=True,
        ),
    ):
        _make_conn(ok_spec)._check_supported_execution_topology()

    # 2. Every unverified method / config / option fails closed.
    def _with_subcls(base_sc: Any, sub_cls: type) -> Any:
        base_sc.speculator_config = sub_cls(base_sc)
        return base_sc

    rejected_cases: list[tuple[Any, str]] = [
        (SimpleNamespace(method="ngram", num_speculative_tokens=3), "method"),
        (SimpleNamespace(method="suffix", num_speculative_tokens=3), "method"),
        (SimpleNamespace(method="draft_model", num_speculative_tokens=3), "method"),
        (SimpleNamespace(method="eagle", num_speculative_tokens=3), "method"),
        (SimpleNamespace(method="eagle3", num_speculative_tokens=3), "method"),
        (SimpleNamespace(method="dspark", num_speculative_tokens=3), "method"),
        (
            SimpleNamespace(
                method="mtp", custom_method="my_plugin", num_speculative_tokens=3
            ),
            "custom",
        ),
        (SimpleNamespace(method="mtp", num_speculative_tokens=0), "positive integer"),
        (
            SimpleNamespace(method="mtp", num_speculative_tokens=True),
            "positive integer",
        ),
        (
            SimpleNamespace(
                method="mtp",
                num_speculative_tokens=3,
                rejection_sample_method="block",
            ),
            "rejection_sample_method",
        ),
        (
            SimpleNamespace(
                method="mtp",
                num_speculative_tokens=3,
                prefill_context_kv_only=True,
            ),
            "prefill_context_kv_only",
        ),
        (
            SimpleNamespace(
                method="mtp",
                num_speculative_tokens=3,
                prefill_skip_draft_verification=True,
            ),
            "prefill_skip_draft_verification",
        ),
        (
            SimpleNamespace(
                method="mtp",
                num_speculative_tokens=3,
                target_lm_head_quantization="fp8",
            ),
            "target_lm_head_quantization",
        ),
        (
            SimpleNamespace(
                method="dflash",
                num_speculative_tokens=7,
                draft_decode_context_parallel_size=2,
            ),
            "draft context parallelism",
        ),
        (
            SimpleNamespace(
                method="dflash",
                num_speculative_tokens=7,
                draft_tensor_parallel_size=2,
            ),
            "draft_tensor_parallel_size",
        ),
        (
            SimpleNamespace(
                method="dflash",
                num_speculative_tokens=7,
                kv_cache_dtype="fp8",
            ),
            "kv_cache_dtype",
        ),
        # Missing speculator_config fails closed (never assumed valid).
        (
            SimpleNamespace(method="mtp", num_speculative_tokens=3),
            "resolved speculative speculator_config",
        ),
        (
            SimpleNamespace(
                method="dflash",
                num_speculative_tokens=7,
                speculator_config=None,
            ),
            "resolved speculative speculator_config",
        ),
        # Spoofed same-named classes fail closed.
        (
            SimpleNamespace(
                method="mtp",
                num_speculative_tokens=3,
                speculator_config=MTPSpeculatorConfig(),
            ),
            "exact MTPSpeculatorConfig",
        ),
        (
            SimpleNamespace(
                method="dflash",
                num_speculative_tokens=7,
                speculator_config=DFlash2SpeculatorConfig(),
                draft_model_config=SimpleNamespace(
                    architectures=["DFlash2DraftModel"],
                    hf_config=SimpleNamespace(dflash_config={"block_size": 8}),
                ),
            ),
            "exact DFlashSpeculatorConfig or DFlash2SpeculatorConfig",
        ),
        # Real unsupported subclasses fail closed.
        (
            _with_subcls(
                _make_real_mtp_spec_config(num_speculative_tokens=3),
                MultiModuleMTPSpeculatorConfig,
            ),
            "exact MTPSpeculatorConfig",
        ),
        (
            _make_real_mtp_spec_config(
                num_speculative_tokens=3,
                use_multi_module_mtp=lambda: True,
            ),
            "MultiModuleMTPSpeculator",
        ),
        (
            _with_subcls(
                _make_real_mtp_spec_config(num_speculative_tokens=1),
                Gemma4MTPSpeculatorConfig,
            ),
            "exact MTPSpeculatorConfig",
        ),
        (
            _make_real_mtp_spec_config(
                num_speculative_tokens=1,
                draft_model_config=SimpleNamespace(
                    architectures=["Gemma4MTPModel"],
                    hf_config=SimpleNamespace(model_type="gemma4_mtp"),
                ),
            ),
            "Gemma4MTPModel",
        ),
        (
            _with_subcls(
                _make_real_dflash_spec_config(num_speculative_tokens=7),
                DSpineSpeculatorConfig,
            ),
            "DSpineSpeculatorConfig",
        ),
        (
            _with_subcls(
                _make_real_dflash_spec_config(num_speculative_tokens=7),
                DSparkSpeculatorConfig,
            ),
            "DSparkSpeculatorConfig",
        ),
        (
            _make_real_dflash_spec_config(
                num_speculative_tokens=7,
                architectures=["DFlash2RicursiveDraftModel"],
            ),
            "DFlash2RicursiveDraftModel",
        ),
        # Missing mandatory trained block_size in DFlash draft config fails closed.
        (
            _make_real_dflash_spec_config(num_speculative_tokens=7, block_size=None),
            "missing or invalid trained block_size",
        ),
        # DFlash2 trained block_size=8 mismatches num_speculative_tokens=8 (needs 7)
        (
            _make_real_dflash_spec_config(num_speculative_tokens=8, block_size=8),
            "block_size=8",
        ),
    ]
    for bad_spec, err_pat in rejected_cases:
        with pytest.raises(MongrelKVCodecError, match=err_pat):
            _make_conn(bad_spec)._check_supported_execution_topology()

    # HiSparse + spec decode fails closed
    with pytest.raises(MongrelKVCodecError, match="HiSparse"):
        _make_conn(
            _make_real_mtp_spec_config(num_speculative_tokens=3),
            cfg_mutator=lambda c: setattr(
                c.attention_config, "hisparse_config", object()
            ),
        )._check_supported_execution_topology()

    # ReplaySSM + spec decode fails closed
    with pytest.raises(MongrelKVCodecError, match="ReplaySSM"):
        _make_conn(
            _make_real_mtp_spec_config(num_speculative_tokens=3),
            cfg_mutator=lambda c: setattr(c.cache_config, "use_replayssm", True),
        )._check_supported_execution_topology()

    # Shared-KV draft alias (e.g. Gemma4 MTP style) fails closed on topology check
    with pytest.raises(MongrelKVCodecError, match="shares KV cache"):
        _make_conn(
            _make_real_mtp_spec_config(num_speculative_tokens=1),
            cfg_mutator=lambda c: (
                c.compilation_config.static_forward_context.__setitem__(
                    "mtp.layers.40.self_attn",
                    SimpleNamespace(
                        is_draft_layer=True,
                        kv_sharing_target_layer_name="model.layers.0.self_attn",
                    ),
                )
            ),
        )._check_supported_execution_topology()

    # Compact SWA skips combined with speculative decoding fail closed
    bolt_kv_cfg, _ = _make_bolt_hybrid_kv_cache_config(base_cfg, num_blocks=32)
    swa_spec_conn = _make_conn(
        _make_real_mtp_spec_config(num_speculative_tokens=1),
        custom_kv_cfg=bolt_kv_cfg,
    )
    req_swa = create_request(num_tokens=20, max_tokens=1)
    req_swa.kv_transfer_params = {"mongrel_kv_page": "m.mkkv"}
    with pytest.raises(MongrelKVCodecError, match="target SWA"):
        swa_spec_conn.on_new_request(req_swa)

    # Speculative MKKV injection on hybrid target (with Mamba/GDN or QSA indexer
    # caches) fails closed even if all global attention layers are covered!
    mkkv_attn_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=BOLT_KV_HEADS,
        head_size=BOLT_GLOBAL_HEAD_DIM,
        dtype=torch.bfloat16,
    )
    mkkv_gdn_spec = MambaSpec(
        shapes=((3 + 1, 64), (4, 8, 8)),
        dtypes=(torch.float32, torch.float32),
        block_size=16,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    max_hyb_p = max(mkkv_attn_spec.page_size_bytes, mkkv_gdn_spec.page_size_bytes)
    hybrid_mkkv_kv_cfg, _ = allocate_kv_caches(
        base_cfg,
        [
            make_kv_cache_group(
                [f"model.layers.{lid}.self_attn" for lid in (5, 11, 17, 23)],
                replace(mkkv_attn_spec, page_size_padded=max_hyb_p),
                manager_cls=FullAttentionManager,
            ),
            make_kv_cache_group(
                ["model.layers.0.linear_attn"],
                replace(mkkv_gdn_spec, page_size_padded=max_hyb_p),
                manager_cls=MambaManager,
            ),
        ],
        num_blocks=16,
        device="cpu",
    )
    hyb_mkkv_conn = _make_conn(
        _make_real_mtp_spec_config(num_speculative_tokens=1),
        custom_kv_cfg=hybrid_mkkv_kv_cfg,
    )
    req_hyb_mkkv = create_request(num_tokens=20, max_tokens=1)
    req_hyb_mkkv.kv_transfer_params = {"mongrel_kv_page": "m.mkkv"}
    with pytest.raises(MongrelKVCodecError, match="recurrent/indexer"):
        hyb_mkkv_conn.on_new_request(req_hyb_mkkv)

    # Speculative MKKV with QSA indexer cache also fails closed!
    idx_spec = MLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=32,
        dtype=torch.bfloat16,
        tokens_per_state=4,
        cache_role=SparseCacheRole.INDEXER,
    )
    max_idx_p = max(mkkv_attn_spec.page_size_bytes, idx_spec.page_size_bytes)
    idx_mkkv_kv_cfg, _ = allocate_kv_caches(
        base_cfg,
        [
            make_kv_cache_group(
                [f"model.layers.{lid}.self_attn" for lid in (5, 11, 17, 23)],
                replace(mkkv_attn_spec, page_size_padded=max_idx_p),
                manager_cls=FullAttentionManager,
            ),
            make_kv_cache_group(
                ["model.layers.5.self_attn.indexer.compressed_k_cache"],
                replace(idx_spec, page_size_padded=max_idx_p),
                manager_cls=FullAttentionManager,
            ),
        ],
        num_blocks=16,
        device="cpu",
    )
    idx_mkkv_conn = _make_conn(
        _make_real_mtp_spec_config(num_speculative_tokens=1),
        custom_kv_cfg=idx_mkkv_kv_cfg,
    )
    with pytest.raises(MongrelKVCodecError, match="recurrent/indexer"):
        idx_mkkv_conn.on_new_request(req_hyb_mkkv)

    # Nonzero pos_offset combined with speculative decoding fails closed
    pure_mkkv_kv_cfg, _ = allocate_kv_caches(
        base_cfg,
        [
            make_kv_cache_group(
                [f"model.layers.{lid}.self_attn" for lid in (5, 11, 17, 23)],
                AttentionSpec(
                    block_size=16,
                    num_kv_heads=BOLT_KV_HEADS,
                    head_size=BOLT_GLOBAL_HEAD_DIM,
                    dtype=torch.bfloat16,
                ),
                manager_cls=FullAttentionManager,
            )
        ],
        num_blocks=16,
        device="cpu",
    )
    pos_conn = _make_conn(
        _make_real_mtp_spec_config(num_speculative_tokens=1),
        custom_kv_cfg=pure_mkkv_kv_cfg,
    )
    req_off = create_request(num_tokens=48, max_tokens=1)
    req_off.kv_transfer_params = {"mongrel_kv_page": "m.mkkv", "pos_offset": 16}
    with pytest.raises(MongrelKVCodecError, match="pos_offset=0"):
        pos_conn.on_new_request(req_off)


@pytest.mark.parametrize("num_spec", [1, 3, 7])
@pytest.mark.parametrize("dim_first", [False, True])
def test_qwen4_mtp_spec_decode_mhsp_inject_capture_conv_capacity_and_draft_zeroing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    num_spec: int,
    dim_first: bool,
):
    """End-to-end Qwen4 + MTP speculative MHSP test:
    - Mixed target+MTP attention, compressed QSA, and circular raw QSA (with
      packed int64 MRoPE tail) groups.
    - Enlarged speculative GDN and PLE conv_state capacity (L + K, both SD & DS).
    - Cold load AND hydrated-cache hit both populate target states cleanly,
      zero GDN/PLE speculative extension slots [L : L+K], zero readable draft
      MTP caches (preserving boundary suffix slots and physical block 0),
      and isolate per-request salts.
    - Capture extracts exact logical [:L] conv state even when unused [L : L+K]
      slots contain NaNs, and excludes MTP draft layers."""
    from vllm.distributed.kv_transfer.kv_connector.v1 import (
        mongrelkv_connector as mc_mod,
    )
    from vllm.model_executor.layers.mamba import mamba_utils as mamba_utils_mod
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig

    monkeypatch.setattr(mamba_utils_mod, "is_conv_state_dim_first", lambda: dim_first)
    monkeypatch.setattr(mc_mod, "is_conv_state_dim_first", lambda: dim_first)

    block_size = 8
    n_pos = (
        12  # deliberately crosses block boundary (block 0 full + block 1 slots [0:4])
    )
    page = _make_qwen4_page(n_pos=n_pos, kv_type=HybridKvType.F16, has_mtp=0)
    hdr = page.header
    mhsp_bytes = page.encode(HybridRecurrentQuant.INT8_G32)
    (tmp_path / "qwen4_mtp.mhsp").write_bytes(mhsp_bytes)

    # Also write a has_mtp=1 page to verify explicit MTP payloads fail closed
    # when speculative decoding is active.
    page_with_mtp = _make_qwen4_page(n_pos=n_pos, kv_type=HybridKvType.F16, has_mtp=1)
    (tmp_path / "qwen4_has_mtp.mhsp").write_bytes(
        page_with_mtp.encode(HybridRecurrentQuant.INT8_G32)
    )

    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=block_size,
    )
    cfg.speculative_config = _make_real_mtp_spec_config(
        method="mtp", num_speculative_tokens=num_spec
    )

    attn_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=hdr.n_kv_heads,
        head_size=hdr.head_dim,
        dtype=torch.bfloat16,
    )
    comp_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=hdr.idx_hd,
        dtype=torch.bfloat16,
        tokens_per_state=hdr.idx_kpool,
        cache_role=SparseCacheRole.INDEXER,
    )
    # QSA raw circular buffer with packed int64 MRoPE position tail (+12 BF16)
    raw_head_size = ((hdr.idx_hd + 3) // 4) * 4 + 12
    raw_cap = 16
    raw_spec = AttentionSpec(
        block_size=raw_cap,
        num_kv_heads=1,
        head_size=raw_head_size,
        head_size_v=0,
        dtype=torch.bfloat16,
    )
    gdn_l = hdr.gdn_dconv - 1
    gdn_c = hdr.gdn_c
    gdn_conv_shape = (
        (gdn_c, gdn_l + num_spec) if dim_first else (gdn_l + num_spec, gdn_c)
    )
    gdn_spec = MambaSpec(
        shapes=(gdn_conv_shape, (hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk)),
        dtypes=(torch.float32, torch.float32),
        block_size=block_size,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    ple_l = (hdr.ple_conv_k - 1) * hdr.ple_ngram
    ple_d = hdr.hc * hdr.hidden
    ple_conv_shape = (
        (ple_d, ple_l + num_spec) if dim_first else (ple_l + num_spec, ple_d)
    )
    ple_spec = MambaSpec(
        shapes=(ple_conv_shape,),
        dtypes=(torch.float32,),
        block_size=block_size,
        mamba_type=MambaAttentionBackendEnum.SHORT_CONV,
        tp_replicated=True,
    )

    # Pad page sizes so all groups allocate cleanly in one KVCacheConfig
    all_specs = [attn_spec, comp_spec, raw_spec, gdn_spec, ple_spec]
    max_p = max(s.page_size_bytes for s in all_specs)
    attn_spec = replace(attn_spec, page_size_padded=max_p)
    comp_spec = replace(comp_spec, page_size_padded=max_p)
    raw_spec = replace(raw_spec, page_size_padded=max_p)
    gdn_spec = replace(gdn_spec, page_size_padded=max_p)
    ple_spec = replace(ple_spec, page_size_padded=max_p)

    tgt_comp_name = "model.layers.0.self_attn.indexer.compressed_key_cache"
    mtp_comp_name = "mtp.layers.40.self_attn.indexer.compressed_key_cache"
    groups = [
        KVCacheGroup.from_layers(
            {
                "model.layers.0.self_attn.attn": KVCacheLayerConfig(
                    FullAttentionManager.config(), attn_spec, is_draft=False
                ),
                "mtp.layers.40.self_attn.attn": KVCacheLayerConfig(
                    FullAttentionManager.config(), attn_spec, is_draft=True
                ),
            }
        ),
        KVCacheGroup.from_layers(
            {
                tgt_comp_name: KVCacheLayerConfig(
                    FullAttentionManager.config(), comp_spec, is_draft=False
                ),
                mtp_comp_name: KVCacheLayerConfig(
                    FullAttentionManager.config(), comp_spec, is_draft=True
                ),
            }
        ),
        KVCacheGroup.from_layers(
            {
                "model.layers.0.self_attn.indexer.raw_key_cache": KVCacheLayerConfig(
                    CircularBufferManager.config(), raw_spec, is_draft=False
                ),
                "mtp.layers.40.self_attn.indexer.raw_key_cache": KVCacheLayerConfig(
                    CircularBufferManager.config(), raw_spec, is_draft=True
                ),
            }
        ),
        KVCacheGroup.from_layers(
            {
                "model.layers.1.linear_attn": KVCacheLayerConfig(
                    MambaManager.config(enable_prefix_caching=True),
                    gdn_spec,
                    is_draft=False,
                )
            }
        ),
        KVCacheGroup.from_layers(
            {
                "model.layers.0.ple_conv": KVCacheLayerConfig(
                    MambaManager.config(enable_prefix_caching=True),
                    ple_spec,
                    is_draft=False,
                )
            }
        ),
    ]
    kv_cfg, kv_caches = allocate_kv_caches(cfg, groups, num_blocks=32, device="cpu")
    sched_conn = MongrelKVConnector(cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    worker_conn = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker_conn.register_kv_caches(kv_caches)

    # Draft bindings are cleanly partitioned from target bindings
    assert set(sched_conn._draft_layer_bindings) == {
        "mtp.layers.40.self_attn.attn",
        "mtp.layers.40.self_attn.indexer.compressed_key_cache",
        "mtp.layers.40.self_attn.indexer.raw_key_cache",
    }
    assert not (set(sched_conn._draft_layer_bindings) & set(sched_conn._layer_bindings))

    # Explicit MTP payload (has_mtp=1) fails closed under speculative decoding
    req_bad_mtp = create_request(num_tokens=n_pos + 2, max_tokens=1)
    req_bad_mtp.prompt_token_ids = list(page.tok_hist) + [98, 99]
    req_bad_mtp.kv_transfer_params = {"mongrel_kv_page": "qwen4_has_mtp.mhsp"}
    with pytest.raises(MongrelKVCodecError, match="has_mtp"):
        sched_conn.on_new_request(req_bad_mtp)

    # Missing prompt_token_ids fails closed under speculative MHSP
    req_no_toks = create_request(num_tokens=n_pos + 2, max_tokens=1)
    req_no_toks.prompt_token_ids = None
    req_no_toks.kv_transfer_params = {"mongrel_kv_page": "qwen4_mtp.mhsp"}
    with pytest.raises(MongrelKVSecurityError, match="prompt_token_ids"):
        sched_conn.on_new_request(req_no_toks)

    # Helper to poison all draft + target caches and run full load
    salts: list[str] = []
    for run_idx, block_offset in enumerate((1, 12)):
        req = create_request(
            request_id=100 + run_idx,
            num_tokens=n_pos + 3,
            max_tokens=1,
        )
        req.prompt_token_ids = list(page.tok_hist) + [97, 98, 99]
        req.kv_transfer_params = {"mongrel_kv_page": "qwen4_mtp.mhsp"}
        sched_conn.on_new_request(req)
        assert req.cache_salt is not None
        salts.append(req.cache_salt)

        # Synthetic local hit (> 0) must fail closed via request-scoped rejection
        if run_idx == 0:
            matched_err, load_err_async = sched_conn.get_num_new_matched_tokens(req, 4)
            assert (matched_err, load_err_async) == (None, False)
            assert sched_conn.is_request_rejected(req.request_id)
            assert sched_conn._prepared_plans[req.request_id].deferred_error is not None
            taken = sched_conn.take_rejected_requests()
            assert req.request_id in taken

        matched, load_async = sched_conn.get_num_new_matched_tokens(req, 0)
        assert (matched, load_async) == (n_pos, False)

        # Allocate disjoint HMA physical block IDs per group (block 0 untouched).
        a0, a1 = block_offset, block_offset + 1
        c0, c1 = block_offset + 2, block_offset + 3
        r0 = block_offset + 4
        g0, g1 = block_offset + 5, block_offset + 6
        p0, p1 = block_offset + 7, block_offset + 8
        blks_by_grp = (
            (a0, a1),  # Group 0: QSA + MTP attn
            (c0, c1),  # Group 1: QSA + MTP compressed indexer
            (r0,),  # Group 2: QSA + MTP circular raw indexer
            (g0, g1),  # Group 3: GDN Mamba (n_pos=12 -> col 1 = g1)
            (p0, p1),  # Group 4: PLE Mamba (n_pos=12 -> col 1 = p1)
        )

        # Poison physical block 0, draft caches (NaN + boundary suffix sentinel),
        # and target Mamba conv buffers (NaN) before load.
        mtp_attn = kv_caches["mtp.layers.40.self_attn.attn"]
        mtp_comp = kv_caches["mtp.layers.40.self_attn.indexer.compressed_key_cache"]
        mtp_raw = kv_caches["mtp.layers.40.self_attn.indexer.raw_key_cache"]
        mtp_attn[0].fill_(9.25)
        mtp_attn[a0].fill_(float("nan"))
        mtp_attn[a1, :, :4, :].fill_(float("nan"))
        mtp_attn[a1, :, 4:, :].fill_(7.75)
        mtp_comp[0].fill_(9.25)
        mtp_comp[c0].fill_(float("nan"))
        mtp_comp[c1].fill_(float("nan"))
        mtp_raw[0].fill_(9.25)
        mtp_raw[r0].fill_(float("nan"))
        kv_caches["model.layers.1.linear_attn"][g1].view(torch.uint8).fill_(0xFF)
        kv_caches["model.layers.0.ple_conv"][p1].view(torch.uint8).fill_(0xFF)

        plan = sched_conn._prepared_plans[req.request_id]
        task = MongrelKVLoadTask(
            req_id=req.request_id,
            start_token=0,
            num_tokens=n_pos,
            block_ids_by_group=blks_by_grp,
            pages=plan.pages,
            loaded_group_ids=plan.loaded_group_ids,
            tenant_id=plan.tenant_id,
            first_step_end_token=n_pos + 3,  # still in col 1 (14 // 8 == 1)
        )
        worker_conn.bind_connector_metadata(MongrelKVConnectorMetadata(loads=[task]))
        worker_conn.start_load_kv(
            ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
        )
        assert req.request_id in worker_conn._last_loaded_req_ids
        assert worker_conn._worker_hydrated_cache.entry_count == 1

        # Draft MTP attention: [0, 12) zeroed, [12, 16) intact, block 0 intact.
        assert torch.all(mtp_attn[a0] == 0)
        assert torch.all(mtp_attn[a1, :, :4, :] == 0)
        assert torch.all(mtp_attn[a1, :, 4:, :] == 7.75)
        assert torch.all(mtp_attn[0] == 9.25)

        # Draft MTP compressed indexer: pooled [0, 6) zeroed (c0 has 4, c1[:2] has 2).
        assert torch.all(mtp_comp[c0] == 0)
        assert torch.all(mtp_comp[c1, :, :2, :] == 0)
        assert torch.all(mtp_comp[0] == 9.25)

        # Draft MTP raw indexer circular block (keys + MRoPE tail) completely zeroed.
        assert torch.all(mtp_raw[r0] == 0)
        assert torch.all(mtp_raw[0] == 9.25)

        # Target GDN & PLE conv logical [:L] matches page; [L : L+K] is zeroed.
        gdn_conv_v, gdn_ssm_v = gdn_spec.split_states(
            kv_caches["model.layers.1.linear_attn"]
        )
        ple_conv_v = ple_spec.split_states(kv_caches["model.layers.0.ple_conv"])[0]
        exp_gdn_conv = page.layers[1].gdn.conv_state.reshape(gdn_l, gdn_c)
        exp_ple_conv = page.ple_conv.reshape(ple_l, ple_d)
        if not dim_first:
            np.testing.assert_allclose(
                gdn_conv_v[g1, :gdn_l, :].numpy(), exp_gdn_conv, atol=1e-5
            )
            assert torch.all(gdn_conv_v[g1, gdn_l:, :] == 0)
            np.testing.assert_allclose(
                ple_conv_v[p1, :ple_l, :].numpy(), exp_ple_conv, atol=1e-5
            )
            assert torch.all(ple_conv_v[p1, ple_l:, :] == 0)
        else:
            np.testing.assert_allclose(
                gdn_conv_v[g1, :, :gdn_l].numpy(), exp_gdn_conv.T, atol=1e-5
            )
            assert torch.all(gdn_conv_v[g1, :, gdn_l:] == 0)
            np.testing.assert_allclose(
                ple_conv_v[p1, :, :ple_l].numpy(), exp_ple_conv.T, atol=1e-5
            )
            assert torch.all(ple_conv_v[p1, :, ple_l:] == 0)
        assert torch.all(torch.isfinite(gdn_ssm_v[g1]))

        # Poison unused speculative conv extension slots [L : L+K] with NaNs and
        # verify MHSP capture extracts exact logical [:L] without failing or
        # including draft MTP layers!
        if run_idx == 1:
            if not dim_first:
                gdn_conv_v[g1, gdn_l:, :].fill_(float("nan"))
                ple_conv_v[p1, ple_l:, :].fill_(float("nan"))
            else:
                gdn_conv_v[g1, :, gdn_l:].fill_(float("nan"))
                ple_conv_v[p1, :, ple_l:].fill_(float("nan"))
            extracted = worker_conn.extract_mhsp_page(
                blks_by_grp,
                n_pos=n_pos,
                tmax=64,
                tok_hist=page.tok_hist,
                model_fingerprint=page.envelope.model_fingerprint,
                tokenizer_fingerprint=page.envelope.tokenizer_fingerprint,
                kv_type=HybridKvType.F16,
                recurrent_quant=HybridRecurrentQuant.INT8_G32,
                hidden=hdr.hidden,
                hc=hdr.hc,
                ple_conv_k=hdr.ple_conv_k,
                ple_ngram=hdr.ple_ngram,
                gdn_nk=hdr.gdn_nk,
                gdn_nv=hdr.gdn_nv,
                gdn_dk=hdr.gdn_dk,
                gdn_dv=hdr.gdn_dv,
                gdn_dconv=hdr.gdn_dconv,
                vocab=hdr.vocab,
            )
            dec = decode_mhsp(extracted)
            assert dec.header.n_qsa == 1
            assert dec.header.n_gdn == 1
            assert dec.header.has_mtp == 0
            assert len(dec.layers) == 2
            np.testing.assert_allclose(
                dec.layers[1].gdn.conv_state.reshape(gdn_l, gdn_c),
                exp_gdn_conv,
                atol=1e-5,
            )
            np.testing.assert_allclose(
                dec.ple_conv.reshape(ple_l, ple_d), exp_ple_conv, atol=1e-5
            )

    # Distinct requests received unique per-request isolation salts (no local reuse).
    assert salts[0] != salts[1]


def test_qwen4_dflash2_spec_decode_mhsp_null_blocks_tail_zeroing_and_alias_guard(
    tmp_path: Path,
):
    """End-to-end Qwen4 + DFlash2 (`block_size=8`, `num_speculative_tokens=7`):
    - Draft-only DFlashSlidingWindowManager group is NOT treated as target
      unpopulated SWA (`request.sparse_kv_group_skips is None`).
    - Leading unbacked NULL_BLOCK_ID (0) slots in DFlash block table NEVER
      touch physical block 0.
    - Backed tail prefix slots in [0, n_pos) are zeroed on BOTH cold loads and
      hydrated-cache hits, while suffix slots [n_pos, ...) stay untouched.
    - Shared-KV draft tensor aliasing fails closed BEFORE mutating target KV."""
    from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig

    block_size = 8
    num_spec = 7
    n_pos = 20  # 3 logical blocks: [0..8), [8..16), [16..20) + suffix [20..24)
    page = _make_qwen4_page(n_pos=n_pos, kv_type=HybridKvType.Q8_0, has_mtp=0)
    hdr = page.header
    (tmp_path / "qwen4_dflash2.mhsp").write_bytes(
        page.encode(HybridRecurrentQuant.INT8_G32)
    )

    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=block_size,
    )
    cfg.speculative_config = _make_real_dflash_spec_config(
        num_speculative_tokens=num_spec, block_size=8, dflash2=True
    )

    attn_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=hdr.n_kv_heads,
        head_size=hdr.head_dim,
        dtype=torch.bfloat16,
    )
    gdn_spec = MambaSpec(
        shapes=(
            (hdr.gdn_dconv - 1 + num_spec, hdr.gdn_c),
            (hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk),
        ),
        dtypes=(torch.float32, torch.float32),
        block_size=block_size,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    ple_spec = MambaSpec(
        shapes=(
            ((hdr.ple_conv_k - 1) * hdr.ple_ngram + num_spec, hdr.hc * hdr.hidden),
        ),
        dtypes=(torch.float32,),
        block_size=block_size,
        mamba_type=MambaAttentionBackendEnum.SHORT_CONV,
        tp_replicated=True,
    )
    dflash_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.bfloat16,
    )
    max_p = max(s.page_size_bytes for s in (attn_spec, gdn_spec, ple_spec, dflash_spec))
    attn_spec = replace(attn_spec, page_size_padded=max_p)
    gdn_spec = replace(gdn_spec, page_size_padded=max_p)
    ple_spec = replace(ple_spec, page_size_padded=max_p)
    dflash_spec = replace(dflash_spec, page_size_padded=max_p)

    groups = [
        KVCacheGroup.from_layers(
            {
                "model.layers.0.self_attn.attn": KVCacheLayerConfig(
                    FullAttentionManager.config(), attn_spec
                )
            }
        ),
        KVCacheGroup.from_layers(
            {
                "model.layers.1.linear_attn": KVCacheLayerConfig(
                    MambaManager.config(enable_prefix_caching=True), gdn_spec
                )
            }
        ),
        KVCacheGroup.from_layers(
            {
                "model.layers.0.ple_conv": KVCacheLayerConfig(
                    MambaManager.config(enable_prefix_caching=True), ple_spec
                )
            }
        ),
        KVCacheGroup.from_layers(
            {
                "draft.layers.0.self_attn": KVCacheLayerConfig(
                    DFlashSlidingWindowManager.config(sliding_window=16),
                    dflash_spec,
                    is_draft=True,
                ),
                "draft.layers.1.self_attn": KVCacheLayerConfig(
                    DFlashSlidingWindowManager.config(sliding_window=16),
                    dflash_spec,
                    is_draft=True,
                ),
            }
        ),
    ]
    kv_cfg, kv_caches = allocate_kv_caches(cfg, groups, num_blocks=24, device="cpu")
    sched_conn = MongrelKVConnector(cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    worker_conn = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker_conn.register_kv_caches(kv_caches)

    for run_idx, base_blk in enumerate((1, 10)):
        req = create_request(
            request_id=200 + run_idx,
            num_tokens=n_pos + 3,
            max_tokens=1,
        )
        req.prompt_token_ids = list(page.tok_hist) + [91, 92, 93]
        req.kv_transfer_params = {"mongrel_kv_page": "qwen4_dflash2.mhsp"}
        sched_conn.on_new_request(req)
        # DFlash draft SWA must NOT produce target sparse_kv_group_skips!
        assert req.sparse_kv_group_skips is None

        matched, _ = sched_conn.get_num_new_matched_tokens(req, 0)
        assert matched == n_pos

        # DFlash block table: logical block 0 is NULL_BLOCK_ID (0),
        # logical block 1 (base_blk+4) and logical block 2 (base_blk+5) are backed.
        d_b1, d_b2 = base_blk + 4, base_blk + 5
        blks_by_grp = (
            (base_blk, base_blk + 1, base_blk + 2),  # Target QSA
            (base_blk, base_blk + 1, base_blk + 2),  # Target GDN (col 2)
            (base_blk, base_blk + 1, base_blk + 2),  # Target PLE (col 2)
            (0, d_b1, d_b2),  # Draft DFlash2 (block 0 null!)
        )
        for dname in ("draft.layers.0.self_attn", "draft.layers.1.self_attn"):
            dc = kv_caches[dname]
            dc[0].fill_(11.5)
            dc[d_b1].fill_(float("nan"))
            dc[d_b2, :, :4, :].fill_(float("nan"))
            dc[d_b2, :, 4:, :].fill_(5.25)

        plan = sched_conn._prepared_plans[req.request_id]
        task = MongrelKVLoadTask(
            req_id=req.request_id,
            start_token=0,
            num_tokens=n_pos,
            block_ids_by_group=blks_by_grp,
            pages=plan.pages,
            loaded_group_ids=plan.loaded_group_ids,
            tenant_id=plan.tenant_id,
            first_step_end_token=n_pos + 3,
        )
        worker_conn.bind_connector_metadata(MongrelKVConnectorMetadata(loads=[task]))
        worker_conn.start_load_kv(
            ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
        )
        assert req.request_id in worker_conn._last_loaded_req_ids
        assert worker_conn._worker_hydrated_cache.entry_count == 1

        for dname in ("draft.layers.0.self_attn", "draft.layers.1.self_attn"):
            dc = kv_caches[dname]
            assert torch.all(dc[0] == 11.5)  # physical block 0 untouched!
            assert torch.all(dc[d_b1] == 0)  # backed prefix block zeroed!
            assert torch.all(dc[d_b2, :, :4, :] == 0)  # boundary prefix slots zeroed!
            assert torch.all(dc[d_b2, :, 4:, :] == 5.25)  # suffix slots untouched!

    # Alias guard: if a draft cache aliases a target KV tensor, worker MUST
    # fail closed BEFORE mutating target KV.
    target_snap = kv_caches["model.layers.0.self_attn.attn"].clone()
    aliased_caches = dict(kv_caches)
    aliased_caches["draft.layers.0.self_attn"] = kv_caches[
        "model.layers.0.self_attn.attn"
    ]
    worker_conn.register_kv_caches(aliased_caches)
    worker_conn._raise_on_worker_error = True
    plan0 = sched_conn._prepared_plans["id-200"]
    bad_task = MongrelKVLoadTask(
        req_id="alias-test",
        start_token=0,
        num_tokens=n_pos,
        block_ids_by_group=((1, 2, 3), (1, 2, 3), (1, 2, 3), (0, 4, 5)),
        pages=plan0.pages,
        loaded_group_ids=plan0.loaded_group_ids,
        tenant_id=plan0.tenant_id,
    )
    worker_conn.bind_connector_metadata(MongrelKVConnectorMetadata(loads=[bad_task]))
    with pytest.raises(MongrelKVCodecError, match="aliases a target KV"):
        worker_conn.start_load_kv(
            ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
        )
    assert torch.equal(kv_caches["model.layers.0.self_attn.attn"], target_snap)


@pytest.mark.parametrize("n_pos", [7, 8, 9])
def test_mamba_prefix_cache_boundary_crossing_dual_hydration_and_no_scratch_fallback(
    tmp_path: Path,
    n_pos: int,
):
    """Verify Mamba state hydration across block boundaries B-1, B, B+1:
    - When enable_prefix_caching=True and first_step_end_token crosses a Mamba
      block boundary, BOTH src_bid and run_bid are hydrated on cold loads AND
      hydrated-cache hits (fixing preprocess_state() -> start_load_kv() ordering).
    - When enable_prefix_caching=False with speculative scratch blocks,
      resolver deterministically selects column 0 and NEVER falls back to
      speculative scratch blocks."""
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig

    block_size = 8
    page = _make_qwen4_page(n_pos=n_pos, kv_type=HybridKvType.F16, has_mtp=0)
    hdr = page.header
    (tmp_path / f"b_{n_pos}.mhsp").write_bytes(
        page.encode(HybridRecurrentQuant.INT8_G32)
    )

    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "raise_on_worker_error": True,
        },
        block_size=block_size,
    )

    cfg.speculative_config = _make_real_mtp_spec_config(
        method="mtp", num_speculative_tokens=3
    )
    attn_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=hdr.n_kv_heads,
        head_size=hdr.head_dim,
        dtype=torch.bfloat16,
    )
    gdn_spec = MambaSpec(
        shapes=(
            (hdr.gdn_dconv - 1 + 3, hdr.gdn_c),
            (hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk),
        ),
        dtypes=(torch.float32, torch.float32),
        block_size=block_size,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    ple_spec = MambaSpec(
        shapes=(((hdr.ple_conv_k - 1) * hdr.ple_ngram + 3, hdr.hc * hdr.hidden),),
        dtypes=(torch.float32,),
        block_size=block_size,
        mamba_type=MambaAttentionBackendEnum.SHORT_CONV,
        tp_replicated=True,
    )
    max_p = max(s.page_size_bytes for s in (attn_spec, gdn_spec, ple_spec))
    attn_spec = replace(attn_spec, page_size_padded=max_p)
    gdn_spec = replace(gdn_spec, page_size_padded=max_p)
    ple_spec = replace(ple_spec, page_size_padded=max_p)

    # 1) enable_prefix_caching=True with first_step_end_token = n_pos + 2
    groups_pc = [
        KVCacheGroup.from_layers(
            {
                "model.layers.0.self_attn": KVCacheLayerConfig(
                    FullAttentionManager.config(), attn_spec
                )
            }
        ),
        KVCacheGroup.from_layers(
            {
                "model.layers.1.linear_attn": KVCacheLayerConfig(
                    MambaManager.config(enable_prefix_caching=True), gdn_spec
                )
            }
        ),
        KVCacheGroup.from_layers(
            {
                "model.layers.0.ple_conv": KVCacheLayerConfig(
                    MambaManager.config(enable_prefix_caching=True), ple_spec
                )
            }
        ),
    ]
    kv_cfg_pc, caches_pc = allocate_kv_caches(
        cfg, groups_pc, num_blocks=32, device="cpu"
    )
    sched_pc = MongrelKVConnector(cfg, KVConnectorRole.SCHEDULER, kv_cfg_pc)
    worker_pc = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg_pc)
    worker_pc.register_kv_caches(caches_pc)

    exp_conv = page.layers[1].gdn.conv_state.reshape(hdr.gdn_dconv - 1, hdr.gdn_c)
    exp_ple = page.ple_conv.reshape(
        (hdr.ple_conv_k - 1) * hdr.ple_ngram, hdr.hc * hdr.hidden
    )

    # Run twice: run 0 = cold load, run 1 = hydrated hit (disjoint HMA block IDs).
    for run_idx, base in enumerate((1, 10)):
        a0, a1 = base, base + 1
        g0, g1 = base + 2, base + 3
        p0, p1 = base + 4, base + 5
        req = create_request(
            request_id=300 + n_pos * 10 + run_idx,
            num_tokens=n_pos + 2,
            max_tokens=1,
        )
        req.prompt_token_ids = list(page.tok_hist) + [88, 89]
        req.kv_transfer_params = {"mongrel_kv_page": f"b_{n_pos}.mhsp"}
        sched_pc.on_new_request(req)
        plan = sched_pc._prepared_plans[req.request_id]
        gdn_conv_v, gdn_ssm_v = gdn_spec.split_states(
            caches_pc["model.layers.1.linear_attn"]
        )
        ple_conv_v = ple_spec.split_states(caches_pc["model.layers.0.ple_conv"])[0]
        gdn_conv_v[g0].fill_(-99.0)
        gdn_conv_v[g1].fill_(-88.0)
        ple_conv_v[p0].fill_(-99.0)
        ple_conv_v[p1].fill_(-88.0)

        task = MongrelKVLoadTask(
            req_id=req.request_id,
            start_token=0,
            num_tokens=n_pos,
            block_ids_by_group=((a0, a1), (g0, g1), (p0, p1)),
            pages=plan.pages,
            loaded_group_ids=plan.loaded_group_ids,
            tenant_id=plan.tenant_id,
            first_step_end_token=n_pos + 2,
        )
        worker_pc.bind_connector_metadata(MongrelKVConnectorMetadata(loads=[task]))
        worker_pc.start_load_kv(
            ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
        )
        assert worker_pc._worker_hydrated_cache.entry_count == 1

        src_col = (n_pos - 1) // block_size
        run_col = (n_pos + 2 - 1) // block_size
        cols_expected = {src_col, run_col}
        for col, g_bid, p_bid in ((0, g0, p0), (1, g1, p1)):
            if col in cols_expected:
                np.testing.assert_allclose(
                    gdn_conv_v[g_bid, : hdr.gdn_dconv - 1, :].numpy(),
                    exp_conv,
                    atol=1e-5,
                )
                np.testing.assert_allclose(
                    ple_conv_v[
                        p_bid, : (hdr.ple_conv_k - 1) * hdr.ple_ngram, :
                    ].numpy(),
                    exp_ple,
                    atol=1e-5,
                )
                assert torch.all(torch.isfinite(gdn_ssm_v[g_bid]))
            else:
                # Uninvolved block remains untouched
                assert torch.all(gdn_conv_v[g_bid] == -99.0)
                assert torch.all(ple_conv_v[p_bid] == -99.0)

    # Crossing into a missing/null run_bid fails closed before mutating cache
    if n_pos in (7, 8):
        plan0 = sched_pc._prepared_plans[f"id-{300 + n_pos * 10}"]
        bad_cross = MongrelKVLoadTask(
            req_id="pc-bad-cross",
            start_token=0,
            num_tokens=n_pos,
            block_ids_by_group=((1, 2), (3, 0), (5, 6)),  # GDN col 1 is NULL!
            pages=plan0.pages,
            loaded_group_ids=plan0.loaded_group_ids,
            tenant_id=plan0.tenant_id,
            first_step_end_token=n_pos + 2,
        )
        worker_pc.bind_connector_metadata(MongrelKVConnectorMetadata(loads=[bad_cross]))
        with pytest.raises(MongrelKVCodecError, match="Invalid Mamba destination"):
            worker_pc.start_load_kv(
                ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
            )

    # 2) enable_prefix_caching=False with speculative scratch blocks:
    # ALWAYS pick column 0 (live state), NEVER fall back to scratch blocks!
    groups_nopc = [
        KVCacheGroup.from_layers(
            {
                "model.layers.0.self_attn": KVCacheLayerConfig(
                    FullAttentionManager.config(), attn_spec
                )
            }
        ),
        KVCacheGroup.from_layers(
            {
                "model.layers.1.linear_attn": KVCacheLayerConfig(
                    MambaManager.config(
                        enable_prefix_caching=False, num_speculative_blocks=3
                    ),
                    gdn_spec,
                )
            }
        ),
        KVCacheGroup.from_layers(
            {
                "model.layers.0.ple_conv": KVCacheLayerConfig(
                    MambaManager.config(
                        enable_prefix_caching=False, num_speculative_blocks=3
                    ),
                    ple_spec,
                )
            }
        ),
    ]
    kv_cfg_nopc, caches_nopc = allocate_kv_caches(
        cfg, groups_nopc, num_blocks=16, device="cpu"
    )
    worker_nopc = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg_nopc)
    worker_nopc.register_kv_caches(caches_nopc)
    gdn_conv_n = gdn_spec.split_states(caches_nopc["model.layers.1.linear_attn"])[0]
    gdn_conv_n[3].fill_(-77.0)  # live block
    gdn_conv_n[4].fill_(42.0)  # speculative scratch 1
    gdn_conv_n[5].fill_(43.0)  # speculative scratch 2

    plan_n = sched_pc._prepared_plans[f"id-{300 + n_pos * 10}"]
    task_nopc = MongrelKVLoadTask(
        req_id="nopc-live",
        start_token=0,
        num_tokens=n_pos,
        block_ids_by_group=((1, 2), (3, 4, 5), (6, 7, 8)),
        pages=plan_n.pages,
        loaded_group_ids=plan_n.loaded_group_ids,
        tenant_id=plan_n.tenant_id,
        first_step_end_token=n_pos + 2,
    )
    worker_nopc.bind_connector_metadata(MongrelKVConnectorMetadata(loads=[task_nopc]))
    worker_nopc.start_load_kv(
        ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    )
    # Live block 3 hydrated; speculative scratch blocks 4 & 5 UNTOUCHED!
    np.testing.assert_allclose(
        gdn_conv_n[3, : hdr.gdn_dconv - 1, :].numpy(), exp_conv, atol=1e-5
    )
    assert torch.all(gdn_conv_n[4] == 42.0)
    assert torch.all(gdn_conv_n[5] == 43.0)

    # Null live block (col 0 == 0) MUST fail closed instead of picking scratch block 5!
    bad_nopc = replace(task_nopc, block_ids_by_group=((1, 2), (0, 4, 5), (6, 7, 8)))
    worker_nopc.bind_connector_metadata(MongrelKVConnectorMetadata(loads=[bad_nopc]))
    with pytest.raises(MongrelKVCodecError, match="Invalid Mamba destination"):
        worker_nopc.start_load_kv(
            ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
        )


def test_speculative_recurrent_capture_endpoint_and_verification_step_fail_closed(
    tmp_path: Path,
):
    """Under speculative decoding, recurrent MHSP/CHSP capture MUST:
    1) Reject n_tokens != request.num_tokens in _prepare_capture_plan.
    2) Fail closed on overshoot (computed_after > target_end_token) in
       build_connector_meta -> wait_for_save().
    3) Fail closed on speculative verification steps
       (scheduled_spec_decode_tokens non-empty) in build_connector_meta."""
    from types import SimpleNamespace

    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig

    block_size = 8
    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_capture_dirs": [str(tmp_path)]},
        block_size=block_size,
    )

    cfg.speculative_config = _make_real_mtp_spec_config(
        method="mtp", num_speculative_tokens=3
    )
    attn_spec = AttentionSpec(
        block_size=block_size, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    gdn_spec = MambaSpec(
        shapes=((2 + 3, 64), (4, 8, 8)),
        dtypes=(torch.float32, torch.float32),
        block_size=block_size,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    max_p = max(attn_spec.page_size_bytes, gdn_spec.page_size_bytes)
    attn_spec = replace(attn_spec, page_size_padded=max_p)
    gdn_spec = replace(gdn_spec, page_size_padded=max_p)
    groups = [
        KVCacheGroup.from_layers(
            {
                "model.layers.0.self_attn": KVCacheLayerConfig(
                    FullAttentionManager.config(), attn_spec
                )
            }
        ),
        KVCacheGroup.from_layers(
            {
                "model.layers.1.linear_attn": KVCacheLayerConfig(
                    MambaManager.config(enable_prefix_caching=True), gdn_spec
                )
            }
        ),
    ]
    kv_cfg, kv_caches = allocate_kv_caches(cfg, groups, num_blocks=32, device="cpu")
    sched = MongrelKVConnector(cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    worker = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    # 1) Partial-prompt recurrent capture rejected up front under spec decode
    req_partial = create_request(request_id=401, num_tokens=12, max_tokens=1)
    req_partial.prompt_token_ids = list(range(12))
    req_partial.kv_transfer_params = {
        "mongrel_kv_capture": {"format": "mhsp", "n_tokens": 8}
    }
    with pytest.raises(MongrelKVCodecError, match="exact prompt-end"):
        sched.on_new_request(req_partial)

    # 2) Overshoot (computed_after > target_end_token) emits forced_error and
    # fails closed in wait_for_save()
    req_over = create_request(request_id=402, num_tokens=8, max_tokens=2)
    req_over.prompt_token_ids = list(range(8))
    req_over.kv_transfer_params = {
        "mongrel_kv_capture": {"format": "mhsp", "n_tokens": 8}
    }
    sched.on_new_request(req_over)
    sched_out_over = SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id=req_over.request_id,
                block_ids=((1, 2), (1, 2)),
                num_computed_tokens=0,
            )
        ],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[], new_block_ids=[], num_computed_tokens=[]
        ),
        num_scheduled_tokens={req_over.request_id: 9},  # overshoots target_end_token=8!
        scheduled_spec_decode_tokens={},
    )
    meta_over = sched.build_connector_meta(sched_out_over)
    assert len(meta_over.captures) == 1
    assert meta_over.captures[0].forced_error is not None
    assert "overshot" in meta_over.captures[0].forced_error
    worker.bind_connector_metadata(meta_over)
    worker.wait_for_save()
    assert worker.get_captured_result(req_over.request_id) is None
    assert req_over.request_id in worker._failed_captures

    # 3) Speculative verification step emits forced_error and fails closed
    req_specstep = create_request(request_id=403, num_tokens=8, max_tokens=2)
    req_specstep.prompt_token_ids = list(range(8))
    req_specstep.kv_transfer_params = {
        "mongrel_kv_capture": {"format": "mhsp", "n_tokens": 8}
    }
    sched.on_new_request(req_specstep)
    sched_out_spec = SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id=req_specstep.request_id,
                block_ids=((3,), (3,)),
                num_computed_tokens=4,
            )
        ],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[], new_block_ids=[], num_computed_tokens=[]
        ),
        num_scheduled_tokens={req_specstep.request_id: 4},
        scheduled_spec_decode_tokens={req_specstep.request_id: [101, 102, 103]},
    )
    meta_spec = sched.build_connector_meta(sched_out_spec)
    assert len(meta_spec.captures) == 1
    assert meta_spec.captures[0].forced_error is not None
    assert "speculative verification" in meta_spec.captures[0].forced_error
    worker.bind_connector_metadata(meta_spec)
    worker.wait_for_save()
    assert worker.get_captured_result(req_specstep.request_id) is None
    assert req_specstep.request_id in worker._failed_captures


def test_spec_decode_codex_p1_regressions_tp_gdn_max_hit_failed_load_and_conv_ambiguity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Regression coverage for all 5 Codex peer-review P1 findings:
    1) Scheduler-side TP-sharded GDN conv validation uses configured TP size.
    2) Failed synchronous load suppresses capture on the same step (with TP
       cross-rank failure agreement) so incomplete state is never persisted.
    3) Speculative local-prefix rejection at maximum local hit
       (num_computed_tokens == request.num_tokens - 1) still emits a
       forced-error load task in build_connector_meta().
    4) Capture under num_spec > 0 without explicit kernel dim / hf_config fails
       closed instead of subtracting num_spec and truncating unextended conv.
    5) Non-speculative partial-prompt recurrent MHSP capture fails closed at
       admission consistently with overshoot rejection."""
    from types import SimpleNamespace

    from vllm.distributed.kv_transfer.kv_connector.v1 import (
        mongrelkv_connector as mc_mod,
    )
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig

    block_size = 8
    n_pos = 8
    page = _make_qwen4_page(n_pos=n_pos, kv_type=HybridKvType.F16, has_mtp=0)
    hdr = page.header
    (tmp_path / "tp_qwen4.mhsp").write_bytes(page.encode(HybridRecurrentQuant.INT8_G32))

    # 1) Scheduler-side TP=2 GDN conv validation (dist_tp=1, parallel_config.tp=2)
    tp_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=block_size,
    )
    tp_cfg.parallel_config.tensor_parallel_size = 2
    attn_tp = AttentionSpec(
        block_size=block_size,
        num_kv_heads=hdr.n_kv_heads // 2,
        head_size=hdr.head_dim,
        dtype=torch.bfloat16,
    )
    gdn_tp = MambaSpec(
        shapes=(
            (hdr.gdn_dconv - 1, hdr.gdn_c // 2),
            (hdr.gdn_nv // 2, hdr.gdn_dv, hdr.gdn_dk),
        ),
        dtypes=(torch.float32, torch.float32),
        block_size=block_size,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    max_p_tp = max(attn_tp.page_size_bytes, gdn_tp.page_size_bytes)
    attn_tp = replace(attn_tp, page_size_padded=max_p_tp)
    gdn_tp = replace(gdn_tp, page_size_padded=max_p_tp)
    tp_kv_cfg, _ = allocate_kv_caches(
        tp_cfg,
        [
            KVCacheGroup.from_layers(
                {
                    "model.layers.0.self_attn": KVCacheLayerConfig(
                        FullAttentionManager.config(), attn_tp
                    )
                }
            ),
            KVCacheGroup.from_layers(
                {
                    "model.layers.1.linear_attn": KVCacheLayerConfig(
                        MambaManager.config(enable_prefix_caching=True), gdn_tp
                    )
                }
            ),
        ],
        num_blocks=8,
        device="cpu",
    )
    tp_sched = MongrelKVConnector(tp_cfg, KVConnectorRole.SCHEDULER, tp_kv_cfg)
    req_tp = create_request(request_id=501, num_tokens=n_pos + 2, max_tokens=1)
    req_tp.prompt_token_ids = list(page.tok_hist) + [91, 92]
    req_tp.kv_transfer_params = {"mongrel_kv_page": "tp_qwen4.mhsp"}
    tp_sched.on_new_request(req_tp)  # succeeds with local gdn_c // 2

    # 2) Failed sync load suppresses capture (including TP rank disagreement)
    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "allowed_capture_dirs": [str(tmp_path)],
            "raise_on_worker_error": False,
        },
        block_size=block_size,
    )

    cfg.speculative_config = _make_real_mtp_spec_config(
        method="mtp", num_speculative_tokens=3
    )
    attn_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=hdr.n_kv_heads,
        head_size=hdr.head_dim,
        dtype=torch.bfloat16,
    )
    gdn_spec = MambaSpec(
        shapes=(
            (hdr.gdn_dconv - 1 + 3, hdr.gdn_c),
            (hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk),
        ),
        dtypes=(torch.float32, torch.float32),
        block_size=block_size,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    max_p = max(attn_spec.page_size_bytes, gdn_spec.page_size_bytes)
    attn_spec = replace(attn_spec, page_size_padded=max_p)
    gdn_spec = replace(gdn_spec, page_size_padded=max_p)
    kv_cfg, kv_caches = allocate_kv_caches(
        cfg,
        [
            KVCacheGroup.from_layers(
                {
                    "model.layers.0.self_attn": KVCacheLayerConfig(
                        FullAttentionManager.config(), attn_spec
                    ),
                    "mtp.layers.40.self_attn": KVCacheLayerConfig(
                        FullAttentionManager.config(), attn_spec, is_draft=True
                    ),
                }
            ),
            KVCacheGroup.from_layers(
                {
                    "model.layers.1.linear_attn": KVCacheLayerConfig(
                        MambaManager.config(enable_prefix_caching=True), gdn_spec
                    )
                }
            ),
        ],
        num_blocks=16,
        device="cpu",
    )
    sched = MongrelKVConnector(cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    worker = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    # 3) Real end-to-end Scheduler request-scoped local-prefix rejection:
    #    - Never raises out of schedule() (unrelated sibling request keeps
    #      running and generates tokens normally!).
    #    - Covers partial hit, max hit (num_computed_tokens == num_tokens - 1),
    #      AND fine-grained Mamba sub-block partial-tail hit where
    #      hash_block_size < scheduler_block_size drops external tokens to 0!
    req_max = create_request(request_id=502, num_tokens=n_pos + 1, max_tokens=1)
    req_max.prompt_token_ids = list(page.tok_hist) + [99]
    req_max.kv_transfer_params = {"mongrel_kv_page": "tp_qwen4.mhsp"}
    sched.on_new_request(req_max)
    assert sched.get_num_new_matched_tokens(req_max, n_pos) == (None, False)
    assert sched.is_request_rejected(req_max.request_id)
    rejected_direct = sched.take_rejected_requests()
    assert req_max.request_id in rejected_direct
    assert "local prefix-cache" in rejected_direct[req_max.request_id]

    e2e_sched = _make_hybrid_scheduler(cfg, kv_cfg)
    toks_part = list(page.tok_hist) + [91, 92, 93, 94]
    req_part = _create_request_with_tokens(
        toks_part, max_tokens=1, block_size=block_size, request_id="e2e-part"
    )
    req_part.kv_transfer_params = {"mongrel_kv_page": "tp_qwen4.mhsp"}
    # Warm block 0 under req_part's computed isolation salt via a standard req.
    e2e_sched.add_request(req_part)
    req_warm = _create_request_with_tokens(
        toks_part, max_tokens=1, block_size=block_size, request_id="e2e-warm1"
    )
    req_warm.cache_salt = req_part.cache_salt
    req_warm.block_hashes.clear()
    req_warm.update_block_hashes()
    e2e_sched.waiting.remove_request(req_part)
    e2e_sched.requests[req_warm.request_id] = req_warm
    e2e_sched.waiting.add_request(req_warm)
    warm_out = e2e_sched.schedule()
    e2e_sched.update_from_output(warm_out, create_model_runner_output(reqs=[req_warm]))
    e2e_sched.finish_requests([req_warm.request_id], RequestStatus.FINISHED_ABORTED)

    # Add req_part AND an unrelated healthy sibling request in the same batch:
    # req_part is rejected cleanly via FINISHED_ERROR without crashing schedule(),
    # while req_sibling runs normally and produces tokens!
    req_sibling = _create_request_with_tokens(
        [201, 202, 203, 204, 205, 206, 207, 208, 209],
        max_tokens=1,
        block_size=block_size,
        request_id="e2e-sibling",
    )
    e2e_sched.waiting.add_request(req_part)
    e2e_sched.add_request(req_sibling)
    sched_out_p = e2e_sched.schedule()
    assert [r.req_id for r in sched_out_p.scheduled_new_reqs] == ["e2e-sibling"]
    mro_sib = create_model_runner_output(reqs=[req_sibling])
    eng_outs = e2e_sched.update_from_output(sched_out_p, mro_sib)
    assert req_part.request_id not in e2e_sched.requests
    out_by_id = {ro.request_id: ro for eo in eng_outs.values() for ro in eo.outputs}
    assert out_by_id["e2e-part"].new_token_ids == []
    assert out_by_id["e2e-part"].error is not None
    assert "local prefix-cache" in out_by_id["e2e-part"].error.message
    assert len(out_by_id["e2e-sibling"].new_token_ids) == 1
    assert out_by_id["e2e-sibling"].error is None

    # Real Scheduler at max local hit (num_tokens=9, real 8-tok hit -> max_ext=0)
    # alongside a healthy sibling: schedule() does NOT raise; only req_max_e2e
    # fails with FINISHED_ERROR while req_sibling2 succeeds normally!
    toks_max = list(page.tok_hist) + [99]
    req_max_e2e = _create_request_with_tokens(
        toks_max, max_tokens=1, block_size=block_size, request_id="e2e-max"
    )
    req_max_e2e.kv_transfer_params = {"mongrel_kv_page": "tp_qwen4.mhsp"}
    e2e_sched.add_request(req_max_e2e)
    req_warm2 = _create_request_with_tokens(
        toks_max, max_tokens=1, block_size=block_size, request_id="e2e-warm2"
    )
    req_warm2.cache_salt = req_max_e2e.cache_salt
    req_warm2.block_hashes.clear()
    req_warm2.update_block_hashes()
    e2e_sched.waiting.remove_request(req_max_e2e)
    e2e_sched.requests[req_warm2.request_id] = req_warm2
    e2e_sched.waiting.add_request(req_warm2)
    warm_out2 = e2e_sched.schedule()
    e2e_sched.update_from_output(
        warm_out2, create_model_runner_output(reqs=[req_warm2])
    )
    e2e_sched.finish_requests([req_warm2.request_id], RequestStatus.FINISHED_ABORTED)
    req_sibling2 = _create_request_with_tokens(
        [301, 302, 303, 304, 305, 306, 307, 308, 309],
        max_tokens=1,
        block_size=block_size,
        request_id="e2e-sibling2",
    )
    e2e_sched.waiting.add_request(req_max_e2e)
    e2e_sched.add_request(req_sibling2)
    sched_out_m = e2e_sched.schedule()
    assert [r.req_id for r in sched_out_m.scheduled_new_reqs] == ["e2e-sibling2"]
    eng_outs_m = e2e_sched.update_from_output(
        sched_out_m, create_model_runner_output(reqs=[req_sibling2])
    )
    assert req_max_e2e.request_id not in e2e_sched.requests
    out_m = {ro.request_id: ro for eo in eng_outs_m.values() for ro in eo.outputs}
    assert out_m["e2e-max"].new_token_ids == []
    assert out_m["e2e-max"].error is not None
    assert len(out_m["e2e-sibling2"].new_token_ids) == 1

    # Real Scheduler with different hash_block_size (8) vs scheduler block_size (16):
    # Fine-grained local partial_tail=8 causes block_aligned_local=0 and drops
    # external_tokens=8 (<= partial_tail) to 0. update_state_after_alloc MUST
    # reject ONLY that request before forwarding it!
    sub_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "raise_on_worker_error": False,
        },
        block_size=8,
    )
    sub_cfg.speculative_config = _make_real_mtp_spec_config(
        method="mtp", num_speculative_tokens=3
    )
    sub_attn_spec = AttentionSpec(
        block_size=8,
        num_kv_heads=hdr.n_kv_heads,
        head_size=hdr.head_dim,
        dtype=torch.bfloat16,
    )
    sub_gdn_spec = MambaSpec(
        shapes=(
            (hdr.gdn_dconv - 1 + 3, hdr.gdn_c),
            (hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk),
        ),
        dtypes=(torch.float32, torch.float32),
        block_size=16,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    sub_max_p = max(sub_attn_spec.page_size_bytes, sub_gdn_spec.page_size_bytes)
    sub_kv_cfg, _ = allocate_kv_caches(
        sub_cfg,
        [
            KVCacheGroup.from_layers(
                {
                    "model.layers.0.self_attn": KVCacheLayerConfig(
                        FullAttentionManager.config(),
                        replace(sub_attn_spec, page_size_padded=sub_max_p),
                    )
                }
            ),
            KVCacheGroup.from_layers(
                {
                    "model.layers.1.linear_attn": KVCacheLayerConfig(
                        MambaManager.config(enable_prefix_caching=True),
                        replace(sub_gdn_spec, page_size_padded=sub_max_p),
                    )
                }
            ),
        ],
        num_blocks=16,
        device="cpu",
    )
    sub_sched = _make_hybrid_scheduler(sub_cfg, sub_kv_cfg)
    assert sub_sched.block_size == 16  # lcm(8, 16) != hash block_size 8
    toks_sub = list(page.tok_hist) + [401, 402, 403, 404, 405, 406, 407, 408, 409]
    req_sub = _create_request_with_tokens(
        toks_sub, max_tokens=1, block_size=8, request_id="e2e-subtail"
    )
    req_sub.kv_transfer_params = {"mongrel_kv_page": "tp_qwen4.mhsp"}
    sub_sched.add_request(req_sub)
    req_warm_sub = _create_request_with_tokens(
        toks_sub, max_tokens=1, block_size=8, request_id="e2e-warm-sub"
    )
    req_warm_sub.cache_salt = req_sub.cache_salt
    req_warm_sub.block_hashes.clear()
    req_warm_sub.update_block_hashes()
    sub_sched.waiting.remove_request(req_sub)
    sub_sched.requests[req_warm_sub.request_id] = req_warm_sub
    sub_sched.waiting.add_request(req_warm_sub)
    warm_sub_out = sub_sched.schedule()
    sub_sched.update_from_output(
        warm_sub_out, create_model_runner_output(reqs=[req_warm_sub])
    )
    sub_sched.finish_requests([req_warm_sub.request_id], RequestStatus.FINISHED_ABORTED)
    # Force a real sub-block 8-tok partial_tail (block_aligned_local=0, partial_tail=8)
    # equal to ext_tokens=8 so scheduler drops num_external_computed_tokens to 0.
    orig_local_hit = sub_sched._get_local_prefix_cache_hit

    def _force_partial_tail_hit(request, max_cache_hit_length):
        if request.request_id == "e2e-subtail":
            blocks_hit, _, shared, diverged = orig_local_hit(
                request, max_cache_hit_length
            )
            return blocks_hit, 8, shared, diverged
        return orig_local_hit(request, max_cache_hit_length)

    monkeypatch.setattr(
        sub_sched, "_get_local_prefix_cache_hit", _force_partial_tail_hit
    )
    req_sub_sib = _create_request_with_tokens(
        [501, 502, 503, 504, 505, 506, 507, 508, 509],
        max_tokens=1,
        block_size=8,
        request_id="e2e-sub-sib",
    )
    sub_sched.waiting.add_request(req_sub)
    sub_sched.add_request(req_sub_sib)
    sub_out = sub_sched.schedule()
    assert [r.req_id for r in sub_out.scheduled_new_reqs] == ["e2e-sub-sib"]
    assert not sub_sched.kv_cache_manager.get_block_ids("e2e-subtail")[0]
    sub_eng_outs = sub_sched.update_from_output(
        sub_out, create_model_runner_output(reqs=[req_sub_sib])
    )
    sub_by_id = {ro.request_id: ro for eo in sub_eng_outs.values() for ro in eo.outputs}
    assert "e2e-subtail" not in sub_sched.requests
    assert sub_by_id["e2e-subtail"].new_token_ids == []
    assert sub_by_id["e2e-subtail"].error is not None
    assert "local prefix-cache" in sub_by_id["e2e-subtail"].error.message
    assert len(sub_by_id["e2e-sub-sib"].new_token_ids) == 1
    monkeypatch.undo()

    # Verify rejected subtail request published ZERO APC entries for its
    # unexecuted continuation (a fresh matching request with the same salt and
    # fresh continuation tokens sees NO cached continuation blocks in APC).
    toks_sub_check = list(page.tok_hist) + [401, 402, 403, 404, 405, 406, 407, 408, 409]
    req_apc_probe = _create_request_with_tokens(
        toks_sub_check, max_tokens=1, block_size=8, request_id="e2e-apc-probe"
    )
    req_apc_probe.cache_salt = req_sub.cache_salt
    req_apc_probe.block_hashes.clear()
    req_apc_probe.update_block_hashes()
    # Pre-warmed request only had tokens [0..16], so valid shared prefix is preserved
    # while unexecuted tail from a rejected request is never published.
    # Also test a fresh salt with unique tokens [600..616] rejected via
    # validate_resolved_match: subsequent lookup MUST find 0 cached tokens!
    toks_unwarmed = list(page.tok_hist) + [601, 602, 603, 604, 605, 606, 607, 608, 609]
    req_sub2 = _create_request_with_tokens(
        toks_unwarmed, max_tokens=1, block_size=8, request_id="e2e-subtail-apc"
    )
    req_sub2.kv_transfer_params = {"mongrel_kv_page": "tp_qwen4.mhsp"}
    sub_sched.add_request(req_sub2)
    orig_local_hit2 = sub_sched._get_local_prefix_cache_hit

    def _force_subtail2(request, max_cache_hit_length):
        if request.request_id == "e2e-subtail-apc":
            return sub_sched.kv_cache_manager.empty_kv_cache_blocks, 8, None, False
        return orig_local_hit2(request, max_cache_hit_length)

    monkeypatch.setattr(sub_sched, "_get_local_prefix_cache_hit", _force_subtail2)
    sub_out2 = sub_sched.schedule()
    assert sub_out2.scheduled_new_reqs == []
    sub_sched.update_from_output(sub_out2, create_model_runner_output(reqs=[]))
    monkeypatch.undo()
    req_after_rej = _create_request_with_tokens(
        toks_unwarmed, max_tokens=1, block_size=8, request_id="e2e-after-rej"
    )
    req_after_rej.cache_salt = req_sub2.cache_salt
    req_after_rej.block_hashes.clear()
    req_after_rej.update_block_hashes()
    _, apc_hit_toks, _ = sub_sched.kv_cache_manager.get_computed_blocks(req_after_rej)
    assert apc_hit_toks == 0

    # Defense-in-depth post-allocation rejection with positive external tokens:
    # evicts BOTH newly allocated external blocks AND new_blocks from APC while
    # preserving any pre-existing valid local hit blocks!
    toks_post_rej = list(page.tok_hist) + [611, 612, 613, 614, 615, 616, 617, 618, 619]
    req_post_rej = _create_request_with_tokens(
        toks_post_rej, max_tokens=1, block_size=8, request_id="e2e-post-alloc-rej"
    )
    req_post_rej.kv_transfer_params = {"mongrel_kv_page": "tp_qwen4.mhsp"}
    sub_sched.add_request(req_post_rej)
    orig_update_after_alloc = sub_sched.connector.update_state_after_alloc

    def _reject_after_alloc(request, blocks, num_external_tokens):
        orig_update_after_alloc(request, blocks, num_external_tokens)
        if request.request_id == "e2e-post-alloc-rej":
            assert num_external_tokens == n_pos  # positive external blocks allocated!
            sub_sched.connector._reject_request(
                request.request_id, "simulated post-alloc rejection"
            )

    monkeypatch.setattr(
        sub_sched.connector, "update_state_after_alloc", _reject_after_alloc
    )
    post_out = sub_sched.schedule()
    assert post_out.scheduled_new_reqs == []
    sub_sched.update_from_output(post_out, create_model_runner_output(reqs=[]))
    monkeypatch.undo()
    req_after_post_rej = _create_request_with_tokens(
        toks_post_rej, max_tokens=1, block_size=8, request_id="e2e-after-post-rej"
    )
    req_after_post_rej.cache_salt = req_post_rej.cache_salt
    req_after_post_rej.block_hashes.clear()
    req_after_post_rej.update_block_hashes()
    _, apc_post_hit_toks, _ = sub_sched.kv_cache_manager.get_computed_blocks(
        req_after_post_rej
    )
    assert apc_post_hit_toks == 0

    # MultiConnector forwards both pre-alloc rejection paths (get_num_new_matched_tokens
    # and validate_resolved_match) and aggregates take_rejected_requests()!
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
    )

    mc_wrapper = object.__new__(MultiConnector)
    mc_wrapper._connectors = [sched]
    mc_wrapper._range_load = False
    mc_wrapper._requests_to_connector = {}
    req_mc1 = _create_request_with_tokens(
        list(page.tok_hist) + [701, 702],
        max_tokens=1,
        block_size=block_size,
        request_id="mc-rej-match",
    )
    req_mc1.kv_transfer_params = {"mongrel_kv_page": "tp_qwen4.mhsp"}
    mc_wrapper.on_new_request(req_mc1)
    assert mc_wrapper.get_num_new_matched_tokens(req_mc1, n_pos) == (None, False)
    assert mc_wrapper.is_request_rejected("mc-rej-match") is True
    mc_taken1 = mc_wrapper.take_rejected_requests()
    assert "mc-rej-match" in mc_taken1
    assert mc_wrapper.is_request_rejected("mc-rej-match") is False

    req_mc2 = _create_request_with_tokens(
        list(page.tok_hist) + [703, 704],
        max_tokens=1,
        block_size=block_size,
        request_id="mc-rej-resolved",
    )
    req_mc2.kv_transfer_params = {"mongrel_kv_page": "tp_qwen4.mhsp"}
    mc_wrapper.on_new_request(req_mc2)
    assert mc_wrapper.get_num_new_matched_tokens(req_mc2, 0) == (n_pos, False)
    assert mc_wrapper.validate_resolved_match(req_mc2, 8, 0) is False
    assert mc_wrapper.is_request_rejected("mc-rej-resolved") is True
    mc_taken2 = mc_wrapper.take_rejected_requests()
    assert "mc-rej-resolved" in mc_taken2

    # 2a) Two-step chunked prefill: step 1 fails load + drains transfer results;
    #     step 2 runs capture-only final chunk -> MUST still abort capture!
    plan_bad = sched._prepared_plans[req_max.request_id]
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector import (
        MongrelKVCaptureTask,
    )

    fail_load = MongrelKVLoadTask(
        req_id="combo-fail",
        start_token=0,
        num_tokens=n_pos,
        block_ids_by_group=((1,), (2,)),
        pages=plan_bad.pages,
        loaded_group_ids=plan_bad.loaded_group_ids,
        tenant_id=plan_bad.tenant_id,
        forced_error="simulated draft-zeroing failure",
    )
    combo_cap = MongrelKVCaptureTask(
        req_id="combo-fail",
        page_format="mhsp",
        start_token=0,
        n_tokens=n_pos,
        block_ids_by_group=((1,), (2,)),
        output_path="should_not_exist.mhsp",
        tmax=32,
        tok_hist=tuple(int(t) for t in page.tok_hist),
        gdn_dconv=hdr.gdn_dconv,
    )
    # Step 1: load fails and transfer results are drained before step 2
    worker.bind_connector_metadata(MongrelKVConnectorMetadata(loads=[fail_load]))
    worker.start_load_kv(
        ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    )
    tr_step1 = worker.get_transfer_results(set())
    assert "combo-fail" in tr_step1.failed_sync_recving
    assert not worker._failed_sync_recving
    # Step 2: capture-only final chunk scheduled while failed load is still in flight
    worker.bind_connector_metadata(MongrelKVConnectorMetadata(captures=[combo_cap]))
    worker.start_load_kv(
        ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    )
    worker.wait_for_save()
    assert worker.get_captured_result("combo-fail") is None
    assert "combo-fail" in worker._failed_captures
    assert not (tmp_path / "should_not_exist.mhsp").exists()
    # Finishing the request cleans up _failed_load_req_ids cleanly
    worker.get_transfer_results({"combo-fail"})
    assert "combo-fail" not in worker._failed_load_req_ids

    # 2b) TP=2 failure agreement uses cpu_group (never CPU tensor on CUDA comm)
    cpu_group_sentinel = object()
    called_with_cpu_group: list[object] = []

    def _fake_all_gather_obj(out_list, obj, group=None):
        called_with_cpu_group.append(group)
        out_list[0] = bool(obj)
        out_list[1] = True  # peer rank 1 failed its synchronous load

    fake_tp_group = SimpleNamespace(
        cpu_group=cpu_group_sentinel,
        device=torch.device("cuda:0"),
        all_gather=lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("must not call CUDA device all_gather for bool flags")
        ),
    )
    from vllm.distributed import parallel_state as ps_mod

    monkeypatch.setattr(mc_mod, "_get_tp_rank_and_size", lambda: (0, 2))
    monkeypatch.setattr(ps_mod, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(ps_mod, "get_tp_group", lambda: fake_tp_group)
    monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_all_gather_obj)
    worker._failed_load_req_ids.clear()
    worker._failed_sync_recving.clear()
    tp_cap = replace(combo_cap, req_id="tp-peer-fail", output_path="tp_abort.mhsp")
    worker.bind_connector_metadata(MongrelKVConnectorMetadata(captures=[tp_cap]))
    worker.wait_for_save()
    assert called_with_cpu_group == [cpu_group_sentinel]
    assert worker.get_captured_result("tp-peer-fail") is None
    assert "tp-peer-fail" in worker._failed_captures
    assert not (tmp_path / "tp_abort.mhsp").exists()
    monkeypatch.undo()

    # 2c) TP=2 rank-local NaN before dependent all_gather: BOTH rank 0 (NaN)
    #     and rank 1 (clean) abort before entering _tp_all_gather_numpy (no deadlock!)
    def _run_two_rank_nan_check(inject_nan_fn, run_fn, match_str: str) -> None:
        all_gather_called = False

        def _forbid_gather(*_a, **_kw):
            nonlocal all_gather_called
            all_gather_called = True
            raise AssertionError("TP all_gather must not run after rank-local NaN")

        # Save original caches, corrupt rank 0 only, verify both ranks abort cleanly.
        orig_attn = kv_caches["model.layers.0.self_attn"].clone()
        orig_gdn = kv_caches["model.layers.1.linear_attn"].clone()
        try:
            inject_nan_fn()
            # Rank 0 sees local NaN, rank 1 sees clean tensors; both exchange
            # errors via cpu_group all_gather_object.
            peer_msgs: list[str | None] = [None, None]
            for rank_idx, has_nan in ((0, True), (1, False)):
                if not has_nan:
                    kv_caches["model.layers.0.self_attn"].copy_(orig_attn)
                    kv_caches["model.layers.1.linear_attn"].copy_(orig_gdn)

                def _sim_obj_gather(out_list, obj, group=None, _r=rank_idx):
                    assert group is cpu_group_sentinel
                    peer_msgs[_r] = obj
                    out_list[0] = peer_msgs[0]
                    out_list[1] = peer_msgs[1]

                monkeypatch.setattr(
                    mc_mod, "_get_tp_rank_and_size", lambda _r=rank_idx: (_r, 2)
                )
                monkeypatch.setattr(
                    ps_mod, "model_parallel_is_initialized", lambda: True
                )
                monkeypatch.setattr(ps_mod, "get_tp_group", lambda: fake_tp_group)
                monkeypatch.setattr(
                    torch.distributed, "all_gather_object", _sim_obj_gather
                )
                monkeypatch.setattr(mc_mod, "_tp_all_gather_numpy", _forbid_gather)
                with pytest.raises(MongrelKVCodecError, match=match_str):
                    run_fn()
                monkeypatch.undo()
            assert not all_gather_called
        finally:
            kv_caches["model.layers.0.self_attn"].copy_(orig_attn)
            kv_caches["model.layers.1.linear_attn"].copy_(orig_gdn)

    # Hydrate finite values into blocks 1 (attn) and 2 (gdn) first.
    kv_caches["model.layers.0.self_attn"].zero_()
    kv_caches["model.layers.1.linear_attn"].zero_()
    attn_binding = worker._layer_bindings["model.layers.0.self_attn"]
    gdn_binding = worker._layer_bindings["model.layers.1.linear_attn"]
    _run_two_rank_nan_check(
        lambda: kv_caches["model.layers.0.self_attn"][1].fill_(float("nan")),
        lambda: worker._read_attention_kv_f32(
            attn_binding, ((1,), (2,)), start_token=0, n_tokens=n_pos, tp_size=2
        ),
        "non-finite|peer rank failed",
    )
    assert isinstance(gdn_binding.spec, MambaSpec)
    _run_two_rank_nan_check(
        lambda: gdn_binding.spec.split_states(kv_caches["model.layers.1.linear_attn"])[
            0
        ][2].fill_(float("nan")),
        lambda: worker._read_mamba_state_f32(
            gdn_binding,
            ((1,), (2,)),
            end_token=n_pos,
            tp_size=2,
            expect_ssm=True,
            conv_state_len=hdr.gdn_dconv - 1,
            conv_component_spec=(
                "gdn",
                (hdr.gdn_nk, hdr.gdn_nv, hdr.gdn_dk, hdr.gdn_dv),
            ),
        ),
        "non-finite|peer rank failed",
    )

    # 2c-ii) Asymmetric staging failure inside _tp_all_gather_numpy on rank 0
    #        synchronizes via cpu_group BEFORE tp_group.all_gather is entered!
    gather_called_stage = False
    stage_peer_msgs: list[str | None] = [None, None]
    for rank_idx, fail_stage in ((0, True), (1, False)):

        def _stage_obj_gather(out_list, obj, group=None, _r=rank_idx):
            assert group is cpu_group_sentinel
            stage_peer_msgs[_r] = obj
            out_list[0] = stage_peer_msgs[0]
            out_list[1] = stage_peer_msgs[1]

        bad_dev = "invalid_device:99" if fail_stage else torch.device("cpu")
        stage_tp_group = SimpleNamespace(
            cpu_group=cpu_group_sentinel,
            device=bad_dev,
            all_gather=lambda *_a, **_kw: (_ for _ in ()).throw(
                AssertionError("must not enter tp_group.all_gather on staging failure")
            ),
        )
        monkeypatch.setattr(ps_mod, "model_parallel_is_initialized", lambda: True)
        monkeypatch.setattr(ps_mod, "get_tp_group", lambda _g=stage_tp_group: _g)
        monkeypatch.setattr(torch.distributed, "all_gather_object", _stage_obj_gather)
        with pytest.raises(MongrelKVCodecError):
            mc_mod._tp_all_gather_numpy(np.zeros((2, 2), dtype=np.float32), tp_size=2)
        monkeypatch.undo()
    assert not gather_called_stage

    # 2c-iii) Single combined KV collective in _read_attention_kv_f32 (never 2
    #         separate K/V collectives) + asymmetric post-conv failure synced
    #         before SSM collective in _read_mamba_state_f32!
    attn_gather_calls = 0

    def _single_kv_gather(arr: np.ndarray, *, tp_size: int):
        nonlocal attn_gather_calls
        attn_gather_calls += 1
        return [arr.copy() for _ in range(tp_size)]

    ok_obj_gather = lambda out_list, obj, group=None: (  # noqa: E731
        out_list.__setitem__(0, obj),
        out_list.__setitem__(1, obj),
    )
    monkeypatch.setattr(ps_mod, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(ps_mod, "get_tp_group", lambda: fake_tp_group)
    monkeypatch.setattr(torch.distributed, "all_gather_object", ok_obj_gather)
    monkeypatch.setattr(mc_mod, "_tp_all_gather_numpy", _single_kv_gather)
    k_g, v_g = worker._read_attention_kv_f32(
        attn_binding, ((1,), (2,)), start_token=0, n_tokens=n_pos, tp_size=2
    )
    assert attn_gather_calls == 1
    assert k_g.shape == (n_pos, hdr.n_kv_heads * 2, hdr.head_dim)
    assert v_g.shape == (n_pos, hdr.n_kv_heads * 2, hdr.head_dim)
    monkeypatch.undo()

    # Asymmetric post-conv-gather error on rank 0 aborts rank 1 BEFORE SSM gather
    ssm_gather_entered = False
    post_conv_msgs: list[str | None] = [None, None]
    for rank_idx, fail_after_conv in ((0, True), (1, False)):
        call_idx = 0

        def _conv_then_forbid_ssm(
            arr: np.ndarray, *, tp_size: int, _fail=fail_after_conv
        ):
            nonlocal call_idx, ssm_gather_entered
            call_idx += 1
            if call_idx == 1:
                if _fail:
                    raise MongrelKVCodecError("rank-0 post-conv copy OOM")
                return [arr.copy() for _ in range(tp_size)]
            ssm_gather_entered = True
            raise AssertionError("SSM gather must not run after peer conv failure")

        sync_calls = 0

        def _sync_two_phase(out_list, obj, group=None, _r=rank_idx):
            nonlocal sync_calls
            sync_calls += 1
            if sync_calls == 1:
                # Phase 1 (pre-conv): both ranks healthy
                out_list[0] = None
                out_list[1] = None
            else:
                # Phase 2 (pre-SSM): rank 0 propagates post_conv_err to rank 1
                post_conv_msgs[_r] = obj
                out_list[0] = post_conv_msgs[0]
                out_list[1] = post_conv_msgs[1]

        monkeypatch.setattr(ps_mod, "model_parallel_is_initialized", lambda: True)
        monkeypatch.setattr(ps_mod, "get_tp_group", lambda: fake_tp_group)
        monkeypatch.setattr(torch.distributed, "all_gather_object", _sync_two_phase)
        monkeypatch.setattr(mc_mod, "_tp_all_gather_numpy", _conv_then_forbid_ssm)
        with pytest.raises(MongrelKVCodecError, match="post-conv copy OOM|peer rank"):
            worker._read_mamba_state_f32(
                gdn_binding,
                ((1,), (2,)),
                end_token=n_pos,
                tp_size=2,
                expect_ssm=True,
                conv_state_len=hdr.gdn_dconv - 1,
                conv_component_spec=(
                    "gdn",
                    (hdr.gdn_nk, hdr.gdn_nv, hdr.gdn_dk, hdr.gdn_dv),
                ),
            )
        monkeypatch.undo()
    assert not ssm_gather_entered

    # 2c-iv) Asymmetric two-layer failure inside extract_mhsp_page() itself:
    #        (a) rank-0 layer-0 reconstruction error aborts rank 1 BEFORE layer 1
    #            (GDN) collective runs;
    #        (b) encode_hybrid_kv_tensor() ONLY runs in Phase 2 AFTER every layer
    #            collective has already completed, so an asymmetric encode OOM on
    #            rank 0 cannot strand rank 1 in any collective!
    layer1_entered = False
    recon_peer_msgs: list[str | None] = [None, None]
    for rank_idx, fail_layer0_recon in ((0, True), (1, False)):
        orig_concat = np.concatenate

        def _fail_rank0_concat(
            arrays, *args, _fail=fail_layer0_recon, _orig=orig_concat, **kwargs
        ):
            if _fail:
                raise RuntimeError("rank-0 post-gather reconstruction OOM")
            return _orig(arrays, *args, **kwargs)

        sync_step = 0

        def _sync_layer0_recon(out_list, obj, group=None, _r=rank_idx):
            nonlocal sync_step
            sync_step += 1
            if sync_step == 1:
                out_list[0] = None
                out_list[1] = None
            else:
                recon_peer_msgs[_r] = obj
                out_list[0] = recon_peer_msgs[0]
                out_list[1] = recon_peer_msgs[1]

        orig_read_mamba = worker._read_mamba_state_f32

        def _forbid_layer1_mamba(*args, _orig=orig_read_mamba, **kwargs):
            nonlocal layer1_entered
            layer1_entered = True
            return _orig(*args, **kwargs)

        monkeypatch.setattr(
            mc_mod, "_get_tp_rank_and_size", lambda _r=rank_idx: (_r, 2)
        )
        monkeypatch.setattr(ps_mod, "model_parallel_is_initialized", lambda: True)
        monkeypatch.setattr(ps_mod, "get_tp_group", lambda: fake_tp_group)
        monkeypatch.setattr(torch.distributed, "all_gather_object", _sync_layer0_recon)
        monkeypatch.setattr(
            mc_mod,
            "_tp_all_gather_numpy",
            lambda arr, *, tp_size: [arr.copy() for _ in range(tp_size)],
        )
        monkeypatch.setattr(np, "concatenate", _fail_rank0_concat)
        monkeypatch.setattr(worker, "_read_mamba_state_f32", _forbid_layer1_mamba)
        with pytest.raises(
            (MongrelKVCodecError, RuntimeError),
            match="post-gather reconstruction OOM|peer rank",
        ):
            worker.extract_mhsp_page(
                ((1,), (2,)),
                n_pos=n_pos,
                tmax=32,
                tok_hist=page.tok_hist,
                model_fingerprint=page.envelope.model_fingerprint,
                tokenizer_fingerprint=page.envelope.tokenizer_fingerprint,
                gdn_dconv=hdr.gdn_dconv,
                gdn_nk=hdr.gdn_nk * 2,
                gdn_nv=hdr.gdn_nv * 2,
                gdn_dk=hdr.gdn_dk,
                gdn_dv=hdr.gdn_dv,
            )
        monkeypatch.undo()
    assert not layer1_entered

    # Verify Phase 1 / Phase 2 ordering in extract_mhsp_page(): all 3 TP
    # collectives (QSA KV, GDN conv, GDN SSM) complete BEFORE the first
    # encode_hybrid_kv_tensor call, so a rank-0 encode OOM leaves 0 collectives
    # pending for rank 1!
    phase_events: list[str] = []

    def _record_gather(arr: np.ndarray, *, tp_size: int):
        phase_events.append("collective")
        return [arr.copy() for _ in range(tp_size)]

    def _fail_encode(*_a, **_kw):
        phase_events.append("encode")
        raise MemoryError("simulated rank-0 encode OOM")

    monkeypatch.setattr(mc_mod, "_get_tp_rank_and_size", lambda: (0, 2))
    monkeypatch.setattr(ps_mod, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(ps_mod, "get_tp_group", lambda: fake_tp_group)
    monkeypatch.setattr(torch.distributed, "all_gather_object", ok_obj_gather)
    monkeypatch.setattr(mc_mod, "_tp_all_gather_numpy", _record_gather)
    monkeypatch.setattr(mc_mod, "encode_hybrid_kv_tensor", _fail_encode)
    with pytest.raises(MemoryError, match="simulated rank-0 encode OOM"):
        worker.extract_mhsp_page(
            ((1,), (2,)),
            n_pos=n_pos,
            tmax=32,
            tok_hist=page.tok_hist,
            model_fingerprint=page.envelope.model_fingerprint,
            tokenizer_fingerprint=page.envelope.tokenizer_fingerprint,
            gdn_dconv=hdr.gdn_dconv,
            gdn_nk=hdr.gdn_nk * 2,
            gdn_nv=hdr.gdn_nv * 2,
            gdn_dk=hdr.gdn_dk,
            gdn_dv=hdr.gdn_dv,
        )
    monkeypatch.undo()
    assert phase_events == ["collective", "collective", "collective", "encode"]

    # Asymmetric np.zeros MemoryError inside _read_qsa_indexer_f32 synchronizes
    # via _tp_sync_local_error so rank 1 aborts instead of deadlocking.
    idx_peer_msgs: list[str | None] = [None, None]
    for rank_idx, fail_alloc in ((0, True), (1, False)):
        orig_zeros = np.zeros

        def _fail_rank0_zeros(*args, _fail=fail_alloc, _orig=orig_zeros, **kwargs):
            if _fail:
                raise MemoryError("rank-0 indexer ring alloc OOM")
            return _orig(*args, **kwargs)

        def _sync_idx_alloc(out_list, obj, group=None, _r=rank_idx):
            assert group is cpu_group_sentinel
            idx_peer_msgs[_r] = obj
            out_list[0] = idx_peer_msgs[0]
            out_list[1] = idx_peer_msgs[1]

        monkeypatch.setattr(ps_mod, "model_parallel_is_initialized", lambda: True)
        monkeypatch.setattr(ps_mod, "get_tp_group", lambda: fake_tp_group)
        monkeypatch.setattr(torch.distributed, "all_gather_object", _sync_idx_alloc)
        monkeypatch.setattr(np, "zeros", _fail_rank0_zeros)
        with pytest.raises(
            (MongrelKVCodecError, MemoryError),
            match="indexer ring alloc OOM|peer rank",
        ):
            worker._read_qsa_indexer_f32(
                None, None, ((1,), (2,)), n_pos=n_pos, idx_hd=8, idx_kpool=4, tp_size=2
            )
        monkeypatch.undo()

    # 2d) Recompute policy (kv_load_failure_policy='recompute'):
    #     Attempt 1 fails load -> Attempt 1 capture aborts -> Scheduler restarts
    #     with skip_reading_external_kv=True -> Attempt 2 sends
    #     cleared_failed_load_req_ids -> worker clears failure marker and
    #     Attempt 2 captures cleanly!
    rec_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "allowed_capture_dirs": [str(tmp_path)],
            "raise_on_worker_error": False,
        },
        kv_load_failure_policy="recompute",
        block_size=block_size,
    )
    rec_cfg.speculative_config = _make_real_mtp_spec_config(
        method="mtp", num_speculative_tokens=3
    )
    rec_kv_cfg, rec_kv_caches = allocate_kv_caches(
        rec_cfg,
        [
            KVCacheGroup.from_layers(
                {
                    "model.layers.0.self_attn": KVCacheLayerConfig(
                        FullAttentionManager.config(), attn_spec
                    )
                }
            ),
            KVCacheGroup.from_layers(
                {
                    "model.layers.1.linear_attn": KVCacheLayerConfig(
                        MambaManager.config(enable_prefix_caching=True), gdn_spec
                    )
                }
            ),
        ],
        num_blocks=16,
        device="cpu",
    )
    rec_sched = _make_hybrid_scheduler(rec_cfg, rec_kv_cfg)
    rec_worker = MongrelKVConnector(rec_cfg, KVConnectorRole.WORKER, rec_kv_cfg)
    rec_worker.register_kv_caches(rec_kv_caches)
    rec_kv_caches["model.layers.0.self_attn"].zero_()
    rec_kv_caches["model.layers.1.linear_attn"].zero_()
    toks_rec = list(page.tok_hist) + [71, 72, 73, 74]
    req_rec = _create_request_with_tokens(
        toks_rec, max_tokens=1, block_size=block_size, request_id="recompute-cap"
    )
    req_rec.kv_transfer_params = {
        "mongrel_kv_page": "tp_qwen4.mhsp",
        "mongrel_kv_capture": {
            "format": "mhsp",
            "n_tokens": len(toks_rec),
            "output_path": "recompute_ok.mhsp",
            "gdn_dconv": hdr.gdn_dconv,
        },
    }
    rec_sched.add_request(req_rec)
    out_att1 = rec_sched.schedule()
    meta_att1 = out_att1.kv_connector_metadata
    assert isinstance(meta_att1, MongrelKVConnectorMetadata)
    assert len(meta_att1.loads) == 1 and len(meta_att1.captures) == 1
    assert meta_att1.captures[0].forced_error is None
    # Force Attempt 1's load to fail on the worker.
    meta_att1_fail = replace(
        meta_att1,
        loads=[replace(meta_att1.loads[0], forced_error="transient load failure")],
    )
    rec_worker.bind_connector_metadata(meta_att1_fail)
    rec_worker.start_load_kv(
        ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    )
    rec_worker.wait_for_save()
    assert rec_worker.get_captured_result("recompute-cap") is None
    assert not (tmp_path / "recompute_ok.mhsp").exists()
    tr_att1 = rec_worker.get_transfer_results(set())
    assert "recompute-cap" in tr_att1.failed_sync_recving
    assert "recompute-cap" in rec_worker._failed_load_req_ids
    mro_att1 = create_model_runner_output(reqs=[req_rec])
    mro_att1.kv_connector_output = KVConnectorOutput(
        failed_sync_recving=tr_att1.failed_sync_recving
    )
    rec_sched.update_from_output(out_att1, mro_att1)
    assert req_rec.has_failed_kv_load is True

    # Attempt 2: recomputed from scratch (chunked under Mamba prefix caching:
    # chunk 1 clears worker failure marker, final chunk captures cleanly!).
    out_att2 = rec_sched.schedule()
    meta_att2 = out_att2.kv_connector_metadata
    assert isinstance(meta_att2, MongrelKVConnectorMetadata)
    assert meta_att2.loads == []
    assert "recompute-cap" in meta_att2.cleared_failed_load_req_ids
    rec_worker.bind_connector_metadata(meta_att2)
    rec_worker.start_load_kv(
        ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    )
    rec_worker.wait_for_save()
    assert "recompute-cap" not in rec_worker._failed_load_req_ids
    if not meta_att2.captures:
        mro_att2 = create_model_runner_output(reqs=[req_rec])
        mro_att2.sampled_token_ids = [[]]
        rec_sched.update_from_output(out_att2, mro_att2)
        out_att3 = rec_sched.schedule()
        meta_att3 = out_att3.kv_connector_metadata
        assert isinstance(meta_att3, MongrelKVConnectorMetadata)
        assert len(meta_att3.captures) == 1
        assert meta_att3.captures[0].forced_error is None
        rec_worker.bind_connector_metadata(meta_att3)
        rec_worker.start_load_kv(
            ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
        )
        rec_worker.wait_for_save()
    assert rec_worker.get_captured_result("recompute-cap") is not None
    assert (tmp_path / "recompute_ok.mhsp").exists()

    # 4) Ambiguous conv kernel dim under num_spec > 0 fails closed (never truncates!)
    with pytest.raises(MongrelKVCodecError, match="linear_conv_kernel_dim"):
        worker.extract_mhsp_page(
            ((1,), (2,)),
            n_pos=n_pos,
            tmax=32,
            tok_hist=page.tok_hist,
            model_fingerprint=page.envelope.model_fingerprint,
            tokenizer_fingerprint=page.envelope.tokenizer_fingerprint,
            # gdn_dconv omitted and hf_config has no linear_conv_kernel_dim
        )

    # 5) Non-speculative partial-prompt recurrent MHSP capture fails closed at admission
    nonspec_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_capture_dirs": [str(tmp_path)]},
        block_size=block_size,
    )
    nonspec_sched = MongrelKVConnector(nonspec_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    req_ns_part = create_request(request_id=503, num_tokens=12, max_tokens=1)
    req_ns_part.prompt_token_ids = list(range(12))
    req_ns_part.kv_transfer_params = {
        "mongrel_kv_capture": {"format": "mhsp", "n_tokens": 8}
    }
    with pytest.raises(MongrelKVCodecError, match="exact prompt-end"):
        nonspec_sched.on_new_request(req_ns_part)


def test_long_context_capacity_profile_config_and_codecs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify opt-in long-context capacity profiles match llama.cpp parity:
    - Normative default stays 256 MiB wire / 256 MiB decoded.
    - Opt-in long_context=True or VLLM_MONGRELKV_LONG_CONTEXT=1 raises defaults
      to 3 GiB wire / 8 GiB decoded.
    - Explicit overrides are strictly validated and clamped fail-closed to hard
      ceilings (3 GiB wire / 8 GiB decoded).
    - MKKV, MHSP, CHSP codecs and MongrelKVConnector enforce the configured
      limits and fold them into the scheduler/worker policy digest.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector import (
        MongrelKVConnectorConfig,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page import (
        HARD_MAX_MONGREL_KV_BLOB_BYTES,
        HARD_MAX_MONGREL_KV_DECODED_BYTES,
        LONG_CONTEXT_MAX_MONGREL_KV_BLOB_BYTES,
        LONG_CONTEXT_MAX_MONGREL_KV_DECODED_BYTES,
        MAX_MONGREL_KV_BLOB_BYTES,
        MAX_MONGREL_KV_DECODED_BYTES,
        decode_any_page_metadata,
    )

    for env_k in (
        "VLLM_MONGRELKV_LONG_CONTEXT",
        "VLLM_MONGRELKV_MAX_BLOB_BYTES",
        "VLLM_MONGRELKV_MAX_DECODED_BYTES",
        "MONGRELKV_MAX_BLOB_BYTES",
        "MONGRELKV_MAX_DECODED_BYTES",
    ):
        monkeypatch.delenv(env_k, raising=False)

    # 1) Default profile (1 GiB wire / 4 GiB decoded)
    default_cfg = MongrelKVConnectorConfig.from_extra_config({})
    assert default_cfg.long_context is False
    assert (
        default_cfg.max_page_bytes
        == MAX_MONGREL_KV_BLOB_BYTES
        == 1 * 1024 * 1024 * 1024
    )
    assert (
        default_cfg.max_decoded_bytes
        == MAX_MONGREL_KV_DECODED_BYTES
        == 4 * 1024 * 1024 * 1024
    )

    # Cross-engine MONGRELKV_MAX_* fallback env vars work and fail closed
    monkeypatch.setenv("MONGRELKV_MAX_BLOB_BYTES", str(512 * 1024 * 1024))
    monkeypatch.setenv("MONGRELKV_MAX_DECODED_BYTES", str(2 * 1024**3))
    env_fb_cfg = MongrelKVConnectorConfig.from_extra_config({})
    assert env_fb_cfg.max_page_bytes == 512 * 1024 * 1024
    assert env_fb_cfg.max_decoded_bytes == 2 * 1024**3
    monkeypatch.setenv("VLLM_MONGRELKV_MAX_BLOB_BYTES", str(256 * 1024 * 1024))
    with pytest.raises(ValueError, match="Conflicting"):
        MongrelKVConnectorConfig.from_extra_config({})
    monkeypatch.delenv("VLLM_MONGRELKV_MAX_BLOB_BYTES")
    monkeypatch.delenv("MONGRELKV_MAX_BLOB_BYTES")
    monkeypatch.delenv("MONGRELKV_MAX_DECODED_BYTES")

    # 2) Opt-in long_context via extra_config and via env var
    lc_cfg = MongrelKVConnectorConfig.from_extra_config({"long_context": True})
    assert lc_cfg.long_context is True
    assert (
        lc_cfg.max_page_bytes == LONG_CONTEXT_MAX_MONGREL_KV_BLOB_BYTES == 3 * 1024**3
    )
    assert (
        lc_cfg.max_decoded_bytes
        == LONG_CONTEXT_MAX_MONGREL_KV_DECODED_BYTES
        == 8 * 1024**3
    )

    monkeypatch.setenv("VLLM_MONGRELKV_LONG_CONTEXT", "1")
    lc_env_cfg = MongrelKVConnectorConfig.from_extra_config({})
    assert lc_env_cfg.long_context is True
    assert lc_env_cfg.max_page_bytes == LONG_CONTEXT_MAX_MONGREL_KV_BLOB_BYTES
    assert lc_env_cfg.max_decoded_bytes == LONG_CONTEXT_MAX_MONGREL_KV_DECODED_BYTES

    # Explicit extra_config long_context=False overrides env var
    lc_override_false = MongrelKVConnectorConfig.from_extra_config(
        {"long_context": False}
    )
    assert lc_override_false.long_context is False
    assert lc_override_false.max_page_bytes == MAX_MONGREL_KV_BLOB_BYTES
    monkeypatch.delenv("VLLM_MONGRELKV_LONG_CONTEXT")

    # 3) Explicit bounded overrides & fail-closed rejection beyond hard ceilings
    custom_cfg = MongrelKVConnectorConfig.from_extra_config(
        {"max_page_bytes": 512 * 1024 * 1024, "max_decoded_bytes": 1024**3}
    )
    assert custom_cfg.max_page_bytes == 512 * 1024 * 1024
    assert custom_cfg.max_decoded_bytes == 1024**3

    for bad_extra in (
        {"long_context": "yes"},
        {"max_page_bytes": 0},
        {"max_page_bytes": True},
        {"max_page_bytes": HARD_MAX_MONGREL_KV_BLOB_BYTES + 1},
        {"max_decoded_bytes": 0},
        {"max_decoded_bytes": HARD_MAX_MONGREL_KV_DECODED_BYTES + 1},
    ):
        with pytest.raises(ValueError):
            MongrelKVConnectorConfig.from_extra_config(bad_extra)

    monkeypatch.setenv("VLLM_MONGRELKV_LONG_CONTEXT", "maybe")
    with pytest.raises(ValueError, match="boolean"):
        MongrelKVConnectorConfig.from_extra_config({})
    monkeypatch.delenv("VLLM_MONGRELKV_LONG_CONTEXT")

    monkeypatch.setenv(
        "VLLM_MONGRELKV_MAX_BLOB_BYTES", str(HARD_MAX_MONGREL_KV_BLOB_BYTES + 1)
    )
    with pytest.raises(ValueError):
        MongrelKVConnectorConfig.from_extra_config({})
    monkeypatch.delenv("VLLM_MONGRELKV_MAX_BLOB_BYTES")

    # 4) Codec limit enforcement across MKKV, MHSP, and CHSP (tight limit fails,
    #    raised limit passes, hard-max overflow fails closed)
    layers_kv = _make_synthetic_layer_kv(
        (0, 1), n_tokens=16, n_kv_heads=2, head_dim=64, seed=901
    )
    # Decoded FP32 = 2 * 2 * 16 * 2 * 64 * 4 = 32768 B; wire INT8_G32 ~ 9 KiB
    mkkv_blob = encode_mkkv_v2(
        scope=SCOPE_GENERIC_GLOBAL,
        n_tokens=16,
        layers_kv=layers_kv,
        layer_quants={0: KvQuantKind.INT8_G32, 1: KvQuantKind.INT8_G32},
        n_kv_heads=2,
        max_blob_bytes=16384,
        max_decoded_bytes=65536,
    )
    with pytest.raises(MongrelKVCodecError, match="decoded FP32 size"):
        decode_mkkv(mkkv_blob, max_blob_bytes=16384, max_decoded_bytes=16384)
    with pytest.raises(MongrelKVCodecError, match="blob length"):
        decode_mkkv(
            mkkv_blob, max_blob_bytes=len(mkkv_blob) - 1, max_decoded_bytes=65536
        )
    dec_mkkv = decode_mkkv(mkkv_blob, max_blob_bytes=16384, max_decoded_bytes=65536)
    assert dec_mkkv.n_tokens == 16

    qpage = _make_qwen4_page(n_pos=8, kv_type=HybridKvType.Q8_0, has_mtp=0)
    qblob = qpage.encode(
        HybridRecurrentQuant.INT8_G32,
        max_blob_bytes=LONG_CONTEXT_MAX_MONGREL_KV_BLOB_BYTES,
        max_decoded_bytes=LONG_CONTEXT_MAX_MONGREL_KV_DECODED_BYTES,
    )
    with pytest.raises(MongrelKVCodecError, match="exceeds"):
        decode_mhsp(qblob, max_blob_bytes=len(qblob) - 1)
    assert (
        decode_mhsp(
            qblob,
            max_blob_bytes=LONG_CONTEXT_MAX_MONGREL_KV_BLOB_BYTES,
            max_decoded_bytes=LONG_CONTEXT_MAX_MONGREL_KV_DECODED_BYTES,
        ).envelope.n_pos
        == 8
    )

    cpage = _make_cascade_page(n_pos=8, kv_type=HybridKvType.Q8_0, n_mamba=1, n_attn=1)
    cblob = cpage.encode(
        HybridRecurrentQuant.INT8_G32,
        max_blob_bytes=LONG_CONTEXT_MAX_MONGREL_KV_BLOB_BYTES,
        max_decoded_bytes=LONG_CONTEXT_MAX_MONGREL_KV_DECODED_BYTES,
    )
    with pytest.raises(MongrelKVCodecError, match="exceeds"):
        decode_chsp(cblob, max_blob_bytes=len(cblob) - 1)
    assert (
        decode_chsp(
            cblob,
            max_blob_bytes=LONG_CONTEXT_MAX_MONGREL_KV_BLOB_BYTES,
            max_decoded_bytes=LONG_CONTEXT_MAX_MONGREL_KV_DECODED_BYTES,
        ).envelope.n_pos
        == 8
    )

    # Hard ceiling cannot be bypassed at codec layer
    with pytest.raises(MongrelKVCodecError, match="max_blob_bytes"):
        decode_mkkv(mkkv_blob, max_blob_bytes=HARD_MAX_MONGREL_KV_BLOB_BYTES + 1)
    with pytest.raises(MongrelKVCodecError, match="max_decoded_bytes"):
        decode_mkkv(mkkv_blob, max_decoded_bytes=HARD_MAX_MONGREL_KV_DECODED_BYTES + 1)

    # 5) Real >256 MiB decoded FP32 MKKV v2 (INT4_G32: ~35 MiB wire, ~260 MiB FP32):
    #    now succeeds out of the box under the raised 4 GiB default decoded cap
    #    (unblocking 30B-35B models at 4K-24K context), while still failing closed
    #    under an explicit tighter 256 MiB cap and succeeding under long_context!
    big_n_tokens = 16640  # 2 * 16640 * 4 * 512 * 4 = 272,629,760 B (> 256 MiB)
    big_kv = {
        0: (
            np.zeros((big_n_tokens, 4, 512), dtype=np.float32),
            np.zeros((big_n_tokens, 4, 512), dtype=np.float32),
        )
    }
    with pytest.raises(MongrelKVCodecError, match="decoded FP32 size"):
        encode_mkkv_v2(
            scope=SCOPE_GENERIC_GLOBAL,
            n_tokens=big_n_tokens,
            layers_kv=big_kv,
            layer_quants={0: KvQuantKind.INT4_G32},
            n_kv_heads=4,
            max_decoded_bytes=256 * 1024 * 1024,
        )
    big_blob = encode_mkkv_v2(
        scope=SCOPE_GENERIC_GLOBAL,
        n_tokens=big_n_tokens,
        layers_kv=big_kv,
        layer_quants={0: KvQuantKind.INT4_G32},
        n_kv_heads=4,
    )
    with pytest.raises(MongrelKVCodecError, match="decoded FP32 size"):
        decode_mkkv(big_blob, max_decoded_bytes=256 * 1024 * 1024)
    big_dec_default = decode_any_page_metadata(big_blob)
    assert isinstance(big_dec_default, MkkvPage)
    assert big_dec_default.n_tokens == big_n_tokens
    assert big_dec_default.decoded_f32_bytes > 256 * 1024 * 1024
    assert big_dec_default.decoded_f32_bytes <= MAX_MONGREL_KV_DECODED_BYTES
    big_dec = decode_any_page_metadata(
        big_blob,
        max_blob_bytes=LONG_CONTEXT_MAX_MONGREL_KV_BLOB_BYTES,
        max_decoded_bytes=LONG_CONTEXT_MAX_MONGREL_KV_DECODED_BYTES,
    )
    assert isinstance(big_dec, MkkvPage)
    assert big_dec.n_tokens == big_n_tokens
    assert big_dec.decoded_f32_bytes <= LONG_CONTEXT_MAX_MONGREL_KV_DECODED_BYTES

    # 6) Policy digest distinguishes default vs long_context connectors
    cfg_def = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=16,
    )
    cfg_lc = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "long_context": True,
        },
        block_size=16,
    )
    kv_cfg, _ = _make_bolt_hybrid_kv_cache_config(
        cfg_def, num_blocks=8, dtype=torch.bfloat16
    )
    c_def = MongrelKVConnector(cfg_def, KVConnectorRole.SCHEDULER, kv_cfg)
    c_lc = MongrelKVConnector(cfg_lc, KVConnectorRole.SCHEDULER, kv_cfg)
    assert c_def._policy_digest != c_lc._policy_digest
    assert c_lc._max_page_bytes == LONG_CONTEXT_MAX_MONGREL_KV_BLOB_BYTES
    assert c_lc._max_decoded_bytes == LONG_CONTEXT_MAX_MONGREL_KV_DECODED_BYTES

    # Setting max_page_bytes < 64 MiB without explicit max_inline_bytes clamps
    # the default inline cap cleanly instead of failing initialization.
    cfg_small = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "max_page_bytes": 16 * 1024 * 1024,
        },
        block_size=16,
    )
    c_small = MongrelKVConnector(cfg_small, KVConnectorRole.SCHEDULER, kv_cfg)
    assert c_small._max_page_bytes == 16 * 1024 * 1024
    assert c_small._max_inline_bytes == 16 * 1024 * 1024


def test_mamba_prefill_checkpoint_split_bypass_for_mhsp_loads(tmp_path: Path):
    """Non-aligned MHSP external loads complete suffix prefill in a single
    scheduled step instead of forcing intermediate Mamba block-boundary splits,
    while preserving budget caps, dual-block hydration, and ordinary APC."""
    block_size = 16
    n_pos = 7  # intentionally mid-block (not a multiple of block_size=16)
    page = _make_qwen4_page(
        n_pos=n_pos,
        kv_type=HybridKvType.Q8_0,
        head_dim=64,
        gdn_nv=4,
        gdn_dk=8,
        gdn_dv=16,
        has_mtp=0,
    )
    mhsp_bytes = page.encode(HybridRecurrentQuant.INT8_G32)
    (tmp_path / "midblock.mhsp").write_bytes(mhsp_bytes)

    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=block_size,
    )
    hdr = page.header
    attn_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=hdr.n_kv_heads,
        head_size=hdr.head_dim,
        dtype=torch.bfloat16,
    )
    gdn_spec = MambaSpec(
        block_size=block_size,
        shapes=((hdr.gdn_dconv - 1, hdr.gdn_c), (hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk)),
        dtypes=(torch.float32, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    max_page = max(attn_spec.page_size_bytes, gdn_spec.page_size_bytes)
    if attn_spec.page_size_bytes < max_page:
        attn_spec = replace(attn_spec, page_size_padded=max_page)
    if gdn_spec.page_size_bytes < max_page:
        gdn_spec = replace(gdn_spec, page_size_padded=max_page)

    groups = [
        make_kv_cache_group(
            ["model.layers.0.self_attn"], attn_spec, manager_cls=FullAttentionManager
        ),
        make_kv_cache_group(
            ["model.layers.1.linear_attn"],
            gdn_spec,
            manager_config=MambaManager.config(enable_prefix_caching=True),
        ),
    ]
    kv_cfg, kv_caches = allocate_kv_caches(cfg, groups, num_blocks=32, device="cpu")
    sched = _make_hybrid_scheduler(cfg, kv_cfg)
    worker = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    # Suffix spans 38 tokens (7 -> 45, crossing Mamba block boundaries 16 & 32).
    suffix_ids = list(range(100, 138))
    req = _create_request_with_tokens(
        page.tok_hist.tolist() + suffix_ids, max_tokens=1, block_size=block_size
    )
    req.kv_transfer_params = {"mongrel_kv_page": "midblock.mhsp"}
    sched.add_request(req)
    assert sched.connector.can_skip_mamba_prefill_checkpoints(req)

    sched_out = sched.schedule()
    assert sched_out.num_scheduled_tokens[req.request_id] == len(suffix_ids)
    meta = sched_out.kv_connector_metadata
    assert meta is not None and len(meta.loads) == 1
    assert meta.loads[0].first_step_end_token == n_pos + len(suffix_ids)

    # Hydrate and verify BOTH column 0 (src) and column 2 (running block for 45)
    # received the injected GDN state (crossing columns 0 -> 2 cleanly).
    worker.bind_connector_metadata(meta)
    worker.start_load_kv(_make_dummy_forward_context())
    xfer = worker.get_transfer_results(set())
    worker.clear_connector_metadata()
    assert xfer.failed_sync_recving == set()

    gdn_blks = sched_out.scheduled_new_reqs[0].block_ids[1]
    assert len(gdn_blks) == 3  # cols 0, 1(null), 2
    assert gdn_blks[1] == 0  # skipped middle column is null
    assert gdn_blks[0] > 0 and gdn_blks[2] > 0
    gdn_views = gdn_spec.split_states(kv_caches["model.layers.1.linear_attn"])
    assert torch.allclose(gdn_views[1][gdn_blks[0]], gdn_views[1][gdn_blks[2]])

    # Ordinary non-MongrelKV request must NOT trigger the bypass.
    req_plain = _create_request_with_tokens(
        list(range(200, 245)), max_tokens=1, block_size=block_size
    )
    sched.add_request(req_plain)
    assert not sched.connector.can_skip_mamba_prefill_checkpoints(req_plain)

    # Shared-prefix junction strictly inside (start, end) MUST still stop cleanly.
    req_junc = _create_request_with_tokens(
        page.tok_hist.tolist() + list(range(300, 338)),
        max_tokens=1,
        block_size=block_size,
    )
    req_junc.kv_transfer_params = {"mongrel_kv_page": "midblock.mhsp"}
    req_junc.shared_prefix_boundary = 24  # strictly inside (7, 45)
    sched.add_request(req_junc)
    assert sched.connector.can_skip_mamba_prefill_checkpoints(req_junc)
    split = sched._mamba_block_aligned_split(
        req_junc,
        num_new_tokens=38,
        num_new_local_computed_tokens=0,
        num_external_computed_tokens=n_pos,
    )
    assert n_pos + split < n_pos + 38


@pytest.mark.parametrize("n_pos", [8, 9, 10, 11])
@pytest.mark.parametrize("kv_type", [HybridKvType.F16, HybridKvType.Q8_0])
def test_vllm_mtp_sidecar_codec_and_security_fail_closed(
    n_pos: int, kv_type: HybridKvType
):
    """VMTP v1 binary codec round-trips all 4 P % 4 residues (F16 & Q8_0,
    with and without indexer) and fails closed on every corruption vector."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page import (
        VllmMtpSidecar,
        decode_vllm_mtp_sidecar,
        encode_hybrid_kv_tensor,
        encode_vllm_mtp_sidecar,
    )

    n_valid = n_pos - 1
    n_kv_heads, head_dim = 2, 64
    idx_hd, idx_kpool = 32, 4
    n_groups = n_valid // idx_kpool
    n_open = n_valid - n_groups * idx_kpool
    rng = np.random.default_rng(1000 + n_pos)
    k_f32 = rng.standard_normal((n_valid, n_kv_heads, head_dim)).astype(np.float32)
    v_f32 = rng.standard_normal((n_valid, n_kv_heads, head_dim)).astype(np.float32)
    comp = rng.standard_normal((n_groups, idx_hd)).astype(np.float32)
    open_raw = rng.standard_normal((n_open, idx_hd)).astype(np.float32)

    sc = VllmMtpSidecar(
        parent_mhsp_sha256=bytes([0x11]) * 32,
        prefix_token_sha256=bytes([0x22]) * 32,
        model_fingerprint=bytes([0x33]) * 32,
        adapter_fingerprint=bytes([0x44]) * 32,
        n_pos=n_pos,
        n_valid_tokens=n_valid,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        kv_type=kv_type,
        has_indexer=True,
        idx_hd=idx_hd,
        idx_kpool=idx_kpool,
        n_complete_groups=n_groups,
        n_open_raw=n_open,
        k_bytes=encode_hybrid_kv_tensor(k_f32, kv_type),
        v_bytes=encode_hybrid_kv_tensor(v_f32, kv_type),
        compressed_f32=comp,
        open_raw_f32=open_raw,
    )
    blob = encode_vllm_mtp_sidecar(sc)
    dec = decode_vllm_mtp_sidecar(blob, validate_numeric=True)
    assert dec.n_pos == n_pos and dec.n_valid_tokens == n_valid
    assert dec.n_complete_groups == n_groups and dec.n_open_raw == n_open
    assert dec.k_bytes == sc.k_bytes and dec.v_bytes == sc.v_bytes
    assert dec.compressed_f32 is not None and np.array_equal(dec.compressed_f32, comp)
    assert dec.open_raw_f32 is not None and np.array_equal(dec.open_raw_f32, open_raw)

    # Flipped byte fails SHA-256 trailer check
    tampered = bytearray(blob)
    tampered[20] ^= 0x01
    with pytest.raises(MongrelKVSecurityError, match="SHA-256"):
        decode_vllm_mtp_sidecar(bytes(tampered))

    # Truncated & trailing bytes fail closed
    with pytest.raises(MongrelKVCodecError):
        decode_vllm_mtp_sidecar(blob[:64])
    with pytest.raises(MongrelKVSecurityError):
        decode_vllm_mtp_sidecar(blob + b"\x00")

    # Also verify has_indexer=False round-trip
    sc_no_idx = VllmMtpSidecar(
        parent_mhsp_sha256=bytes([0x11]) * 32,
        prefix_token_sha256=bytes([0x22]) * 32,
        model_fingerprint=bytes([0x33]) * 32,
        adapter_fingerprint=bytes([0x44]) * 32,
        n_pos=n_pos,
        n_valid_tokens=n_valid,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        kv_type=kv_type,
        has_indexer=False,
        idx_hd=0,
        idx_kpool=0,
        n_complete_groups=0,
        n_open_raw=0,
        k_bytes=sc.k_bytes,
        v_bytes=sc.v_bytes,
        compressed_f32=None,
        open_raw_f32=None,
    )
    dec_no_idx = decode_vllm_mtp_sidecar(
        encode_vllm_mtp_sidecar(sc_no_idx), validate_numeric=True
    )
    assert not dec_no_idx.has_indexer
    assert dec_no_idx.compressed_f32 is None and dec_no_idx.open_raw_f32 is None

    # Non-finite indexer fails closed on encode
    if n_groups > 0:
        bad_comp = comp.copy()
        bad_comp[0, 0] = np.nan
        with pytest.raises(MongrelKVCodecError, match="non-finite"):
            encode_vllm_mtp_sidecar(replace(sc, compressed_f32=bad_comp))


@pytest.mark.parametrize("n_pos", [12, 13, 14, 15])
def test_qwen4_mtp_sidecar_e2e_capture_cold_hydrated_and_poison(
    tmp_path: Path, n_pos: int
):
    """End-to-end Qwen4 MTP sidecar capture + cold load + hydrated-cache hit
    across all 4 P % 4 residues:
    - Parent .mhsp remains 100% normative has_mtp=0.
    - Draft KV [0..P-2], compressed QSA [0..complete_groups-1], and open-group
      raw QSA ring [open_start..P-2] (with packed MRoPE) are restored accurately.
    - Boundary slot P-1, incomplete compressed group, and all unused raw ring
      slots are strictly zeroed even when destination blocks are pre-poisoned.
    - enable_mtp_sidecar=False and missing sidecar fall back to zeroed draft;
      corrupted/mismatched/symlinked sidecars fail closed."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page import (
        VLLM_MTP_SIDECAR_SUFFIX,
        decode_any_page,
    )
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig

    block_size = 8
    idx_hd = 16
    idx_kpool = 4
    raw_cap = 8
    head_dim = 32
    n_kv_heads = 2
    num_spec = 3

    page = _make_qwen4_page(
        n_pos=n_pos,
        kv_type=HybridKvType.F16,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        idx_hd=idx_hd,
        idx_kpool=idx_kpool,
        has_mtp=0,
    )
    hdr = page.header
    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "allowed_capture_dirs": [str(tmp_path)],
        },
        block_size=block_size,
    )
    cfg.speculative_config = _make_real_mtp_spec_config(
        method="mtp", num_speculative_tokens=num_spec
    )

    attn_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=n_kv_heads,
        head_size=head_dim,
        dtype=torch.bfloat16,
    )
    comp_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=idx_hd,
        dtype=torch.bfloat16,
        tokens_per_state=idx_kpool,
        cache_role=SparseCacheRole.INDEXER,
    )
    rope_off = ((idx_hd + 3) // 4) * 4
    raw_head_size = rope_off + 12
    raw_spec = AttentionSpec(
        block_size=raw_cap,
        num_kv_heads=1,
        head_size=raw_head_size,
        head_size_v=0,
        dtype=torch.bfloat16,
    )
    gdn_l = hdr.gdn_dconv - 1
    gdn_spec = MambaSpec(
        block_size=block_size,
        shapes=((gdn_l + num_spec, hdr.gdn_c), (hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk)),
        dtypes=(torch.float32, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    max_page = max(
        attn_spec.page_size_bytes,
        comp_spec.page_size_bytes,
        raw_spec.page_size_bytes,
        gdn_spec.page_size_bytes,
    )
    attn_spec = replace(attn_spec, page_size_padded=max_page)
    comp_spec = replace(comp_spec, page_size_padded=max_page)
    raw_spec = replace(raw_spec, page_size_padded=max_page)
    gdn_spec = replace(gdn_spec, page_size_padded=max_page)

    full_mgr = FullAttentionManager.config()
    circ_mgr = CircularBufferManager.config()
    groups = [
        KVCacheGroup.from_layers(
            {
                "model.layers.0.self_attn": KVCacheLayerConfig(
                    full_mgr, attn_spec, is_draft=False
                ),
                "mtp.layers.0.self_attn": KVCacheLayerConfig(
                    full_mgr, attn_spec, is_draft=True
                ),
            }
        ),
        KVCacheGroup.from_layers(
            {
                "model.layers.0.self_attn.indexer.compressed_k_cache": (
                    KVCacheLayerConfig(full_mgr, comp_spec, is_draft=False)
                ),
                "mtp.layers.0.self_attn.indexer.compressed_k_cache": (
                    KVCacheLayerConfig(full_mgr, comp_spec, is_draft=True)
                ),
            }
        ),
        KVCacheGroup.from_layers(
            {
                "model.layers.0.self_attn.indexer.raw_k_cache": KVCacheLayerConfig(
                    circ_mgr, raw_spec, is_draft=False
                ),
                "mtp.layers.0.self_attn.indexer.raw_k_cache": KVCacheLayerConfig(
                    circ_mgr, raw_spec, is_draft=True
                ),
            }
        ),
        make_kv_cache_group(
            ["model.layers.1.linear_attn"],
            gdn_spec,
            manager_config=MambaManager.config(enable_prefix_caching=True),
        ),
    ]
    kv_cfg, kv_caches = allocate_kv_caches(cfg, groups, num_blocks=48, device="cpu")
    worker = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    # Seed source blocks with DISJOINT physical block IDs per KV group
    # (unified hybrid KV cache shares the physical page pool across groups)
    # and poison slot P-1 / incomplete compressed group / non-open raw slots
    # to prove they are NEVER captured or restored.
    src_blks = ((1, 2), (3, 4), (5,), (6, 7))
    kv_caches["model.layers.0.self_attn"].zero_()
    kv_caches["model.layers.0.self_attn.indexer.compressed_k_cache"].zero_()
    kv_caches["model.layers.0.self_attn.indexer.raw_k_cache"].zero_()
    kv_caches["model.layers.1.linear_attn"].zero_()

    draft_kv = kv_caches["mtp.layers.0.self_attn"]
    draft_comp = kv_caches["mtp.layers.0.self_attn.indexer.compressed_k_cache"]
    draft_raw = kv_caches["mtp.layers.0.self_attn.indexer.raw_k_cache"]
    draft_kv.zero_()
    draft_comp.zero_()
    draft_raw.zero_()

    n_valid = n_pos - 1
    n_groups = n_valid // idx_kpool
    open_start = n_groups * idx_kpool
    exp_draft_kv: dict[int, torch.Tensor] = {}
    for p in range(n_pos):
        b = src_blks[0][p // block_size]
        s = p % block_size
        val = torch.full(
            (n_kv_heads, 2 * head_dim),
            777.0 if p == n_pos - 1 else float(p + 1) * 0.25,
            dtype=torch.bfloat16,
        )
        draft_kv[b, :, s, :] = val
        if p < n_valid:
            exp_draft_kv[p] = val.clone()

    num_comp_states = int(comp_spec.num_states)
    exp_draft_comp: dict[int, torch.Tensor] = {}
    for g in range(n_groups + 1):
        b = src_blks[1][g // num_comp_states]
        s = g % num_comp_states
        cval = torch.full(
            (1, idx_hd),
            888.0 if g == n_groups else float(g + 1) * 0.5,
            dtype=torch.bfloat16,
        )
        draft_comp[b, :, s, :] = cval
        if g < n_groups:
            exp_draft_comp[g] = cval.clone()

    exp_draft_raw: dict[int, torch.Tensor] = {}
    src_raw_blk = src_blks[2][0]
    draft_raw[src_raw_blk].fill_(555.0)
    for p in range(open_start, n_valid):
        slot = p % raw_cap
        rval = torch.full((idx_hd,), float(p + 10) * 0.125, dtype=torch.bfloat16)
        draft_raw[src_raw_blk, 0, slot, :idx_hd] = rval
        exp_draft_raw[p] = rval.clone()

    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector import (
        MongrelKVCaptureTask,
    )

    cap_task = MongrelKVCaptureTask(
        req_id=f"cap-{n_pos}",
        page_format="mhsp",
        start_token=0,
        n_tokens=n_pos,
        block_ids_by_group=src_blks,
        output_path="cap.mhsp",
        kv_type="f16",
        recurrent_quant="int8_g32",
        tmax=64,
        tok_hist=tuple(page.tok_hist.tolist()),
        model_fingerprint=page.envelope.model_fingerprint,
        tokenizer_fingerprint=page.envelope.tokenizer_fingerprint,
        adapter_fingerprint=page.envelope.adapter_fingerprint,
        hidden=hdr.hidden,
        vocab=hdr.vocab,
        hc=hdr.hc,
        ple_conv_k=hdr.ple_conv_k,
        ple_ngram=hdr.ple_ngram,
        idx_hd=idx_hd,
        idx_kpool=idx_kpool,
        gdn_nk=hdr.gdn_nk,
        gdn_nv=hdr.gdn_nv,
        gdn_dk=hdr.gdn_dk,
        gdn_dv=hdr.gdn_dv,
        gdn_dconv=hdr.gdn_dconv,
    )
    cap_res = worker._execute_capture_task(cap_task)
    parent_path = tmp_path / "cap.mhsp"
    sidecar_path = tmp_path / f"cap.mhsp{VLLM_MTP_SIDECAR_SUFFIX}"
    assert parent_path.exists() and sidecar_path.exists()
    assert cap_res["mtp_sidecar_sha256"] == compute_sha256_hex(
        sidecar_path.read_bytes()
    )

    # Parent MHSP must remain 100% normative has_mtp=0!
    parent_dec = decode_any_page(parent_path.read_bytes())
    assert isinstance(parent_dec, Qwen4StatePage)
    assert parent_dec.header.has_mtp == 0

    sched = _make_hybrid_scheduler(cfg, kv_cfg)
    for pass_name in ("cold", "hydrated"):
        # Pre-poison every possible free draft cache block before cold & hydrated loads.
        for blk_i in range(1, 48):
            draft_kv[blk_i].fill_(999.0)
            draft_comp[blk_i].fill_(999.0)
            draft_raw[blk_i].fill_(999.0)

        req = _create_request_with_tokens(
            page.tok_hist.tolist() + [41, 42, 43, 44],
            max_tokens=1,
            block_size=block_size,
        )
        req.kv_transfer_params = {
            "mongrel_kv_page": "cap.mhsp",
            "mtp_sidecar_sha256": cap_res["mtp_sidecar_sha256"],
        }
        sched.add_request(req)
        sched_out = sched.schedule()
        dst_blks = sched_out.scheduled_new_reqs[0].block_ids
        # Verify the allocated destination blocks are indeed pre-poisoned.
        assert all(b > 0 for grp in dst_blks[:3] for b in grp)
        assert torch.all(draft_kv[dst_blks[0][0]] == 999.0)

        if pass_name == "hydrated":
            assert len(worker._worker_hydrated_cache._entries) >= 1
            # Prove hydrated cache hit serves draft state without touching disk.
            sidecar_saved = sidecar_path.read_bytes()
            sidecar_path.unlink()
            try:
                worker.bind_connector_metadata(sched_out.kv_connector_metadata)
                worker.start_load_kv(_make_dummy_forward_context())
                xfer = worker.get_transfer_results(set())
                worker.clear_connector_metadata()
            finally:
                sidecar_path.write_bytes(sidecar_saved)
        else:
            worker.bind_connector_metadata(sched_out.kv_connector_metadata)
            worker.start_load_kv(_make_dummy_forward_context())
            xfer = worker.get_transfer_results(set())
            worker.clear_connector_metadata()
        assert xfer.failed_sync_recving == set(), f"{pass_name} failed: {xfer}"

        # 1) Draft attention KV: [0..P-2] restored, slot P-1 strictly zeroed
        for p in range(n_pos):
            b = dst_blks[0][p // block_size]
            s = p % block_size
            got = draft_kv[b, :, s, :]
            if p < n_valid:
                assert torch.equal(got, exp_draft_kv[p]), f"{pass_name} kv p={p}"
            else:
                assert torch.all(got == 0), f"{pass_name} boundary P-1 not zeroed"

        # 2) Draft compressed QSA: [0..n_groups-1] restored, tail group zeroed
        p_end_groups = (n_pos + idx_kpool - 1) // idx_kpool
        for g in range(p_end_groups):
            b = dst_blks[1][g // num_comp_states]
            s = g % num_comp_states
            got = draft_comp[b, :, s, :]
            if g < n_groups:
                assert torch.equal(got, exp_draft_comp[g]), f"{pass_name} comp g={g}"
            else:
                assert torch.all(got == 0), f"{pass_name} incomplete group {g} not zero"

        # 3) Draft raw QSA ring: ONLY [open_start..P-2] restored + MRoPE; all others 0
        rb = dst_blks[2][0]
        restored_slots = {p % raw_cap: p for p in range(open_start, n_valid)}
        for slot in range(raw_cap):
            if slot in restored_slots:
                p = restored_slots[slot]
                assert torch.equal(draft_raw[rb, 0, slot, :idx_hd], exp_draft_raw[p])
                mrope = draft_raw[rb, 0, slot, rope_off:].contiguous().view(torch.int64)
                assert mrope.tolist() == [p, p, p]
            else:
                assert torch.all(draft_raw[rb, 0, slot, :] == 0), (
                    f"{pass_name} unused raw slot {slot} not zeroed"
                )
        sched.finish_requests(req.request_id, RequestStatus.FINISHED_STOPPED)

    # 4) enable_mtp_sidecar=False falls back to all-zero draft caches
    cfg_off = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "allowed_capture_dirs": [str(tmp_path)],
            "enable_mtp_sidecar": False,
        },
        block_size=block_size,
    )
    cfg_off.speculative_config = _make_real_mtp_spec_config(
        method="mtp", num_speculative_tokens=num_spec
    )
    sched_off = _make_hybrid_scheduler(cfg_off, kv_cfg)
    worker_off = MongrelKVConnector(cfg_off, KVConnectorRole.WORKER, kv_cfg)
    worker_off.register_kv_caches(kv_caches)
    req_off = _create_request_with_tokens(
        page.tok_hist.tolist() + [41, 42], max_tokens=1, block_size=block_size
    )
    req_off.kv_transfer_params = {"mongrel_kv_page": "cap.mhsp"}
    sched_off.add_request(req_off)
    out_off = sched_off.schedule()
    worker_off.bind_connector_metadata(out_off.kv_connector_metadata)
    worker_off.start_load_kv(_make_dummy_forward_context())
    assert worker_off.get_transfer_results(set()).failed_sync_recving == set()
    worker_off.clear_connector_metadata()
    off_blks = out_off.scheduled_new_reqs[0].block_ids
    assert torch.all(draft_kv[off_blks[0][0]] == 0)
    assert torch.all(draft_raw[off_blks[2][0]] == 0)

    # 5) Tampered sidecar fails closed on scheduler prepare
    orig_sidecar_bytes = sidecar_path.read_bytes()
    bad = bytearray(orig_sidecar_bytes)
    bad[10] ^= 0xFF
    sidecar_path.write_bytes(bytes(bad))
    req_bad = _create_request_with_tokens(
        page.tok_hist.tolist() + [41, 42], max_tokens=1, block_size=block_size
    )
    req_bad.kv_transfer_params = {"mongrel_kv_page": "cap.mhsp"}
    with pytest.raises(MongrelKVSecurityError, match="SHA-256"):
        sched.add_request(req_bad)

    # 6) Worker-side TOCTOU: sidecar valid at schedule time, tampered before worker load
    sidecar_path.write_bytes(orig_sidecar_bytes)
    req_toctou = _create_request_with_tokens(
        page.tok_hist.tolist() + [41, 42], max_tokens=1, block_size=block_size
    )
    req_toctou.kv_transfer_params = {"mongrel_kv_page": "cap.mhsp"}
    sched.add_request(req_toctou)
    out_toctou = sched.schedule()
    sidecar_path.write_bytes(bytes(bad))
    worker_fresh = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker_fresh.register_kv_caches(kv_caches)
    worker_fresh.bind_connector_metadata(out_toctou.kv_connector_metadata)
    worker_fresh.start_load_kv(_make_dummy_forward_context())
    xfer_toctou = worker_fresh.get_transfer_results(set())
    worker_fresh.clear_connector_metadata()
    assert req_toctou.request_id in xfer_toctou.failed_sync_recving
    sched.finish_requests(req_toctou.request_id, RequestStatus.FINISHED_STOPPED)

    # 7) Missing sidecar: fails closed when digest requested; zero-fallback when omitted
    sidecar_path.unlink()
    req_req_sha = _create_request_with_tokens(
        page.tok_hist.tolist() + [41, 42], max_tokens=1, block_size=block_size
    )
    req_req_sha.kv_transfer_params = {
        "mongrel_kv_page": "cap.mhsp",
        "mtp_sidecar_sha256": cap_res["mtp_sidecar_sha256"],
    }
    with pytest.raises(MongrelKVSecurityError, match="missing"):
        sched.add_request(req_req_sha)

    req_no_sc = _create_request_with_tokens(
        page.tok_hist.tolist() + [41, 42], max_tokens=1, block_size=block_size
    )
    req_no_sc.kv_transfer_params = {"mongrel_kv_page": "cap.mhsp"}
    sched.add_request(req_no_sc)
    out_no_sc = sched.schedule()
    worker_fresh.bind_connector_metadata(out_no_sc.kv_connector_metadata)
    worker_fresh.start_load_kv(_make_dummy_forward_context())
    assert worker_fresh.get_transfer_results(set()).failed_sync_recving == set()
    worker_fresh.clear_connector_metadata()
    no_sc_blks = out_no_sc.scheduled_new_reqs[0].block_ids
    assert torch.all(draft_kv[no_sc_blks[0][0]] == 0)
    assert torch.all(draft_raw[no_sc_blks[2][0]] == 0)
    sched.finish_requests(req_no_sc.request_id, RequestStatus.FINISHED_STOPPED)

    # 8) Overwriting cap.mhsp with capture_mtp=False removes stale sidecar
    sidecar_path.write_bytes(orig_sidecar_bytes)
    assert sidecar_path.exists()
    cap_no_mtp = replace(cap_task, capture_mtp=False)
    worker._execute_capture_task(cap_no_mtp)
    assert not sidecar_path.exists()

    # 9) Strict capture_mtp boolean parsing and disabled-server fail-closed
    req_str_flag = _create_request_with_tokens(
        page.tok_hist.tolist(), max_tokens=1, block_size=block_size
    )
    req_str_flag.kv_transfer_params = {
        "mongrel_kv_capture": {
            "format": "mhsp",
            "output_path": "cap.mhsp",
            "n_tokens": n_pos,
            "capture_mtp": "false",
        }
    }
    with pytest.raises(MongrelKVCodecError, match="must be a bool"):
        sched.add_request(req_str_flag)

    req_force_off = _create_request_with_tokens(
        page.tok_hist.tolist(), max_tokens=1, block_size=block_size
    )
    req_force_off.kv_transfer_params = {
        "mongrel_kv_capture": {
            "format": "mhsp",
            "output_path": "cap.mhsp",
            "n_tokens": n_pos,
            "capture_mtp": True,
        }
    }
    with pytest.raises(MongrelKVCodecError, match="enable_mtp_sidecar=False"):
        sched_off.add_request(req_force_off)

    # 10) immutable_page_cache=True caches verified .vllm_mtp digest on scheduler
    #     without re-reading disk on subsequent requests (while still rejecting
    #     mismatched expected_mtp_sidecar_sha256).
    worker._execute_capture_task(cap_task)
    assert sidecar_path.exists()
    cfg_imm = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "immutable_page_cache": True,
        },
        block_size=block_size,
    )
    cfg_imm.speculative_config = _make_real_mtp_spec_config(
        method="mtp", num_speculative_tokens=num_spec
    )
    sched_imm = _make_hybrid_scheduler(cfg_imm, kv_cfg)
    req_imm1 = _create_request_with_tokens(
        page.tok_hist.tolist() + [41, 42], max_tokens=1, block_size=block_size
    )
    req_imm1.kv_transfer_params = {"mongrel_kv_page": "cap.mhsp"}
    sched_imm.add_request(req_imm1)
    # Remove sidecar from disk; immutable scheduler snapshot must still hit
    # without disk I/O, and must still reject wrong expected sha256.
    saved_sc = sidecar_path.read_bytes()
    sidecar_path.unlink()
    try:
        req_imm2 = _create_request_with_tokens(
            page.tok_hist.tolist() + [41, 42], max_tokens=1, block_size=block_size
        )
        req_imm2.kv_transfer_params = {"mongrel_kv_page": "cap.mhsp"}
        sched_imm.add_request(req_imm2)
        plan2 = sched_imm.connector._prepared_plans[req_imm2.request_id]
        assert plan2.pages[0].mtp_sidecar_sha256 == compute_sha256_hex(saved_sc)

        req_imm_bad = _create_request_with_tokens(
            page.tok_hist.tolist() + [41, 42], max_tokens=1, block_size=block_size
        )
        req_imm_bad.kv_transfer_params = {
            "mongrel_kv_page": "cap.mhsp",
            "mtp_sidecar_sha256": "0" * 64,
        }
        with pytest.raises(MongrelKVSecurityError, match="SHA-256 mismatch"):
            sched_imm.add_request(req_imm_bad)
    finally:
        sidecar_path.write_bytes(saved_sc)


def test_amd_qsa_sparse_config_and_cdna3_beta_warmup_dtype(monkeypatch):
    """Verify AMD QSA sparse profile helper and CDNA3 beta float32 warmup."""
    import sys
    import types

    from vllm.platforms import current_platform

    if not current_platform.is_rocm() and "vllm.platforms.rocm" not in sys.modules:
        fake_rocm = types.ModuleType("vllm.platforms.rocm")
        fake_rocm.get_cdna_version = lambda: 3  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", fake_rocm)

    from vllm.model_executor.warmup.jit_warmup import WarmupChoices
    from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
    from vllm.models.qwen4_exp.amd.ops.qsa import _select_amd_qsa_sparse_config
    from vllm.triton_utils import HAS_TRITON

    # CDNA3 BF16 profiles (MI325X Qwen4-35B-A3B: 16 q_heads, 2 kv_heads, topk=2051)
    cfgs = {
        _select_amd_qsa_sparse_config(rows, 2, 8, 2051, torch.bfloat16, 3, is_rocm=True)
        for rows in (1, 4, 16, 32, 64, 128, 512, 2048)
    }
    assert len(cfgs) >= 4
    assert all(c[5] == 1 for c in cfgs)  # partial_stages == 1 on ROCm

    # Verify warmup_amd_qsa_mqa_paged passes int64 query_positions_ptr and
    # covers num_requests=(1, 7, 16) + columns=(1, 64, 65).
    import vllm.models.qwen4_exp.amd.ops.qsa as amd_qsa_mod

    mqa_calls: list[tuple[tuple, dict]] = []
    rows_calls: list[tuple[tuple, dict]] = []

    class _FakeKernel:
        def __init__(self, sink):
            self._sink = sink

        def warmup(self, *args, **kwargs):
            self._sink.append((args, kwargs))

    monkeypatch.setattr(amd_qsa_mod, "HAS_TRITON", True)
    monkeypatch.setattr(amd_qsa_mod, "get_cdna_version", lambda: 3)
    monkeypatch.setattr(amd_qsa_mod, "_qsa_mqa_paged_kernel", _FakeKernel(mqa_calls))
    monkeypatch.setattr(
        amd_qsa_mod, "_qsa_mqa_paged_rows_kernel", _FakeKernel(rows_calls)
    )
    monkeypatch.setattr(
        amd_qsa_mod, "triton", types.SimpleNamespace(next_power_of_2=lambda n: n)
    )
    fake_k = torch.zeros((4, 8, 1, 16), dtype=torch.bfloat16)
    fake_bt = torch.zeros((4, 4), dtype=torch.int32)
    warmed = amd_qsa_mod.warmup_amd_qsa_mqa_paged(
        fake_k, fake_bt, num_heads=16, head_dim=16, compress_ratio=4
    )
    assert "mqa_tiled" in warmed and "mqa_rows" in warmed
    assert mqa_calls and rows_calls
    # 5th positional arg (index 4) is query_positions_ptr -> must be torch.int64
    assert all(args[4].dtype == torch.int64 for args, _ in mqa_calls)
    assert all(args[4].dtype == torch.int64 for args, _ in rows_calls)
    # num_requests (index 20 in tiled, 19 in rows) covers (1, 7, 16)
    assert {args[20] for args, _ in mqa_calls} == {1, 7, 16}
    assert {args[19] for args, _ in rows_calls} == {1, 7, 16}
    # columns (index 18 in tiled, 17 in rows) covers (1, 64, 65)
    assert {args[18] for args, _ in mqa_calls} == {1, 64, 65}
    assert {args[17] for args, _ in rows_calls} == {1, 64, 65}

    # CDNA3 recompute_w_u_fwd warmup covers torch.float32 beta from fused prefill
    if HAS_TRITON:
        from vllm.third_party.flash_linear_attention.ops.cdna3 import (
            _recompute_w_u_warmup_inputs,
        )

        wu = _recompute_w_u_warmup_inputs(
            dtype=torch.bfloat16, H=32, Hg=16, K=128, V=128
        )
        beta_spec = wu["beta"]
        assert isinstance(beta_spec, WarmupChoices)
        dtypes = {
            v.dtype for v in beta_spec.values if isinstance(v, TritonWarmupTensor)
        }
        assert torch.float32 in dtypes and torch.bfloat16 in dtypes
    else:
        # CPU-only venv without Triton: verify the helper source declares float32 beta
        import inspect
        from pathlib import Path as _Path

        cdna3_src = (
            _Path(__file__).resolve().parents[4]
            / "vllm/third_party/flash_linear_attention/ops/cdna3.py"
        ).read_text(encoding="utf-8")
        assert "def _recompute_w_u_warmup_inputs" in cdna3_src
        assert "TritonWarmupTensor(torch.float32, shape=(1, BT, H))" in cdna3_src
        assert inspect.isfunction(_select_amd_qsa_sparse_config)


def test_worker_hydrated_cache_2gib_default_and_lru_stats():
    """Verify default worker hydrated cache fits 16 x ~100 MiB hybrid pages (2 GiB)
    and _BoundedLruCache tracks exact hits, misses, evictions, and resident bytes."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector import (
        MongrelKVConnectorConfig,
        _BoundedLruCache,
    )

    cfg = MongrelKVConnectorConfig.from_extra_config({})
    assert cfg.worker_hydrated_cache_max_bytes == 2 * 1024 * 1024 * 1024
    assert cfg.worker_hydrated_cache_max_entries == 16
    assert cfg.async_capture_max_inflight_bytes == 512 * 1024 * 1024
    cfg_lc = MongrelKVConnectorConfig.from_extra_config({"long_context": True})
    assert cfg_lc.async_capture_max_inflight_bytes == 2 * 1024 * 1024 * 1024

    cache: _BoundedLruCache[str, str] = _BoundedLruCache(max_entries=2, max_bytes=100)
    assert cache.get("a") is None
    assert cache.put("a", "va", 60) is True
    assert cache.get("a") == "va"
    assert cache.put("b", "vb", 60) is True  # evicts "a" due to byte cap
    assert cache.get("a") is None
    assert cache.get("b") == "vb"

    st = cache.stats()
    assert st == {
        "entries": 1,
        "resident_bytes": 60,
        "max_entries": 2,
        "max_bytes": 100,
        "hits": 2,
        "misses": 2,
        "evictions": 1,
    }

    disabled: _BoundedLruCache[str, str] = _BoundedLruCache(max_entries=0, max_bytes=0)
    assert disabled.get("x") is None
    assert disabled.put("x", "vx", 10) is False
    assert disabled.misses == 1
    assert disabled.hits == 0
    assert disabled.evictions == 0


def test_readinto_confined_disk_reads_and_toctou_size_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify single-allocation readinto(bytearray) confined reads, pre-faulted
    tenant-isolated scratch reuse, zero-copy memoryview codec parsing, and
    fail-closed TOCTOU handling (file grew, shrunk, oversize, symlink, FIFO)."""
    import io

    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector import (
        _BoundedReadBufferPool,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page import (
        read_bounded_regular_file,
        read_confined_page_blob,
    )

    dir1 = tmp_path / "dir1"
    dir2 = tmp_path / "dir2"
    dir1.mkdir()
    dir2.mkdir()

    # 1) Normal reads: empty, small, and multi-MiB via readinto(bytearray)
    empty_p = dir1 / "empty.bin"
    empty_p.write_bytes(b"")
    data_empty, _ = read_confined_page_blob("empty.bin", [dir1])
    assert data_empty == b""

    payload = (b"MongrelKV-readinto-block!" * 100_000)[: 2 * 1024 * 1024 + 137]
    big_p = dir1 / "big.bin"
    big_p.write_bytes(payload)
    got_big, _ = read_confined_page_blob("big.bin", [dir1])
    assert isinstance(got_big, bytearray)
    assert bytes(got_big) == payload

    # 2) Pre-faulted scratch_buf reuse + tenant isolation + active-export safety
    pool = _BoundedReadBufferPool(max_bytes=4 * 1024 * 1024)
    with pool.lease("tenant_a") as lease1:
        assert lease1.buf is None
        b1, _ = read_confined_page_blob("big.bin", [dir1], scratch_buf=lease1.buf)
        lease1.record(b1)
        assert isinstance(b1, bytearray)
        b1 = b""
    assert pool._buf is not None and len(pool._buf) == len(payload)

    with pool.lease("tenant_a") as lease2:
        assert lease2.buf is not None
        b2, _ = read_confined_page_blob("big.bin", [dir1], scratch_buf=lease2.buf)
        assert isinstance(b2, memoryview) and b2.readonly
        assert b2 == payload
        b2.release()

    # Switching tenant discards tenant_a's buffer (zero cross-tenant remanence).
    with pool.lease("tenant_b") as lease_b:
        assert lease_b.buf is None

    # Active exported memoryview prevents returning buffer to pool on release.
    leaked_mv: memoryview | None = None
    with pool.lease("tenant_c") as lease_c:
        b3, _ = read_confined_page_blob("big.bin", [dir1], scratch_buf=lease_c.buf)
        lease_c.record(b3)
        leaked_mv = memoryview(b3)[:16]
    assert pool._buf is None
    leaked_mv.release()

    # 3) Zero-copy memoryview decoding across MKKV, MHSP, CHSP, and VMTP
    #    (verify decoded payload views share exact backing buffer memory!)
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page import (
        VllmMtpSidecar,
        decode_vllm_mtp_sidecar,
        encode_hybrid_kv_tensor,
        encode_vllm_mtp_sidecar,
    )

    mkkv_ba = bytearray(
        encode_mkkv_v1(
            scope="donor_23_only",
            quant=KvQuantKind.BF16,
            n_tokens=4,
            layers_kv=_make_bolt_synthetic_kv(
                scope="donor_23_only", n_tokens=4, seed=7
            ),
        )
    )
    mkkv_dec = decode_mkkv(memoryview(mkkv_ba).toreadonly())
    assert mkkv_dec.n_tokens == 4
    assert np.shares_memory(
        np.frombuffer(mkkv_ba, dtype=np.uint8),
        np.frombuffer(mkkv_dec.layers[0].k_data, dtype=np.uint8),
    )

    mhsp_ba = bytearray(
        _make_qwen4_page(n_pos=8, kv_type=HybridKvType.Q8_0, has_mtp=0).encode(
            HybridRecurrentQuant.INT8_G32
        )
    )
    mhsp_dec = decode_mhsp(
        memoryview(mhsp_ba).toreadonly(), decode_recurrent_states=False
    )
    assert mhsp_dec.envelope.n_pos == 8
    assert mhsp_dec.layers[0].k_bytes is not None
    assert np.shares_memory(
        np.frombuffer(mhsp_ba, dtype=np.uint8),
        np.frombuffer(mhsp_dec.layers[0].k_bytes, dtype=np.uint8),
    )
    assert (
        mhsp_dec.layers[1].gdn is not None
        and mhsp_dec.layers[1].gdn.raw_state_bytes is not None
    )
    assert np.shares_memory(
        np.frombuffer(mhsp_ba, dtype=np.uint8),
        np.frombuffer(mhsp_dec.layers[1].gdn.raw_state_bytes, dtype=np.uint8),
    )

    chsp_ba = bytearray(
        _make_cascade_page(
            n_pos=8, kv_type=HybridKvType.F16, n_mamba=1, n_attn=1
        ).encode(HybridRecurrentQuant.INT8_G32)
    )
    chsp_dec = decode_chsp(
        memoryview(chsp_ba).toreadonly(), decode_recurrent_states=False
    )
    assert chsp_dec.envelope.n_pos == 8
    assert np.shares_memory(
        np.frombuffer(chsp_ba, dtype=np.uint8),
        np.frombuffer(chsp_dec.attn_layers[0].k_bytes, dtype=np.uint8),
    )
    assert chsp_dec.mamba_layers[0].raw_state_bytes is not None
    assert np.shares_memory(
        np.frombuffer(chsp_ba, dtype=np.uint8),
        np.frombuffer(chsp_dec.mamba_layers[0].raw_state_bytes, dtype=np.uint8),
    )

    vmtp_kv_z = encode_hybrid_kv_tensor(
        np.zeros((7, 2, 32), dtype=np.float32), HybridKvType.Q8_0
    )
    vmtp_ba = bytearray(
        encode_vllm_mtp_sidecar(
            VllmMtpSidecar(
                parent_mhsp_sha256=b"\x11" * 32,
                prefix_token_sha256=b"\x22" * 32,
                model_fingerprint=b"\x33" * 32,
                adapter_fingerprint=b"\x00" * 32,
                n_pos=8,
                n_valid_tokens=7,
                n_kv_heads=2,
                head_dim=32,
                kv_type=HybridKvType.Q8_0,
                has_indexer=False,
                idx_hd=0,
                idx_kpool=0,
                n_complete_groups=0,
                n_open_raw=0,
                k_bytes=vmtp_kv_z,
                v_bytes=vmtp_kv_z,
            )
        )
    )
    vmtp_dec = decode_vllm_mtp_sidecar(memoryview(vmtp_ba).toreadonly())
    assert np.shares_memory(
        np.frombuffer(vmtp_ba, dtype=np.uint8),
        np.frombuffer(vmtp_dec.k_bytes, dtype=np.uint8),
    )
    assert np.shares_memory(
        np.frombuffer(vmtp_ba, dtype=np.uint8),
        np.frombuffer(vmtp_dec.v_bytes, dtype=np.uint8),
    )
    del mkkv_dec, mhsp_dec, chsp_dec, vmtp_dec

    # 4) Oversize, symlink, and non-regular (directory/FIFO) fail closed
    with pytest.raises(MongrelKVCodecError, match="exceeds"):
        read_confined_page_blob("big.bin", [dir1], max_page_bytes=len(payload) - 1)

    sym_p = dir1 / "link.bin"
    sym_p.symlink_to(big_p)
    with pytest.raises(MongrelKVSecurityError, match="symlink"):
        read_confined_page_blob("link.bin", [dir1])

    sub_dir = dir1 / "subdir"
    sub_dir.mkdir()
    with pytest.raises(MongrelKVSecurityError, match="regular file"):
        read_bounded_regular_file(sub_dir)

    fifo_p = dir1 / "pipe.bin"
    os.mkfifo(fifo_p)
    with pytest.raises(MongrelKVSecurityError, match="regular file"):
        read_confined_page_blob("pipe.bin", [dir1])

    # 5) TOCTOU file-shrunk during read fails closed and NEVER falls back to dir2
    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page as mp_mod

    race_p = dir1 / "race.bin"
    race_p.write_bytes(b"0123456789ABCDEF")
    (dir2 / "race.bin").write_bytes(b"fallback-must-not-be-used")

    orig_fileio = io.FileIO

    class _ShrunkFileIO(orig_fileio):
        def readinto(self, buf):
            # Simulate concurrent truncation between fstat() and readinto()
            os.truncate(race_p, 4)
            return super().readinto(buf)

    monkeypatch.setattr(mp_mod.io, "FileIO", _ShrunkFileIO)
    with pytest.raises(MongrelKVSecurityError, match="truncated during read"):
        read_confined_page_blob("race.bin", [dir1, dir2])

    # 6) TOCTOU file-grew during read (within max_bytes -> SecurityError;
    #    exceeding max_bytes -> CodecError; empty file growing -> SecurityError)
    class _GrewFileIO(orig_fileio):
        def __init__(self, fd, *args, **kwargs):
            super().__init__(fd, *args, **kwargs)
            self._grew = False

        def read(self, size=-1):
            if size == 1 and not self._grew:
                self._grew = True
                return b"X"
            return super().read(size)

    race_p.write_bytes(b"0123456789ABCDEF")
    monkeypatch.setattr(mp_mod.io, "FileIO", _GrewFileIO)
    with pytest.raises(MongrelKVSecurityError, match="grew during read"):
        read_confined_page_blob("race.bin", [dir1, dir2], max_page_bytes=1024)
    with pytest.raises(MongrelKVCodecError, match="exceeds"):
        read_confined_page_blob("race.bin", [dir1], max_page_bytes=16)
    with pytest.raises(MongrelKVSecurityError, match="grew during read"):
        read_confined_page_blob("empty.bin", [dir1], max_page_bytes=1024)
    monkeypatch.setattr(mp_mod.io, "FileIO", orig_fileio)


def test_long_context_320mib_staging_slab_default_and_override(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify staging_slab_max_bytes defaults to 64 MiB normally and 320 MiB
    when long_context=True (unless explicitly overridden by user config)."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector import (
        DEFAULT_STAGING_SLAB_MAX_BYTES,
        LONG_CONTEXT_STAGING_SLAB_MAX_BYTES,
        MongrelKVConnectorConfig,
    )

    monkeypatch.delenv("VLLM_MONGRELKV_LONG_CONTEXT", raising=False)

    def_cfg = MongrelKVConnectorConfig.from_extra_config({})
    assert def_cfg.long_context is False
    assert (
        def_cfg.staging_slab_max_bytes
        == DEFAULT_STAGING_SLAB_MAX_BYTES
        == (64 * 1024 * 1024)
    )

    lc_cfg = MongrelKVConnectorConfig.from_extra_config({"long_context": True})
    assert lc_cfg.long_context is True
    assert (
        lc_cfg.staging_slab_max_bytes
        == LONG_CONTEXT_STAGING_SLAB_MAX_BYTES
        == (320 * 1024 * 1024)
    )

    monkeypatch.setenv("VLLM_MONGRELKV_LONG_CONTEXT", "1")
    lc_env_cfg = MongrelKVConnectorConfig.from_extra_config({})
    assert lc_env_cfg.staging_slab_max_bytes == 320 * 1024 * 1024
    monkeypatch.delenv("VLLM_MONGRELKV_LONG_CONTEXT")

    # Explicit user values override both defaults cleanly (including 0).
    ovr_lc = MongrelKVConnectorConfig.from_extra_config(
        {"long_context": True, "staging_slab_max_bytes": 128 * 1024 * 1024}
    )
    assert ovr_lc.staging_slab_max_bytes == 128 * 1024 * 1024

    ovr_zero = MongrelKVConnectorConfig.from_extra_config(
        {"long_context": True, "staging_slab_max_bytes": 0}
    )
    assert ovr_zero.staging_slab_max_bytes == 0

    ovr_def = MongrelKVConnectorConfig.from_extra_config(
        {"long_context": False, "staging_slab_max_bytes": 320 * 1024 * 1024}
    )
    assert ovr_def.staging_slab_max_bytes == 320 * 1024 * 1024


@pytest.mark.parametrize("kv_type", [HybridKvType.Q8_0, HybridKvType.F16])
def test_vmtp_single_pass_sha256_metadata_decode_and_batched_dequant_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kv_type: HybridKvType
):
    """Verify VMTP single-pass SHA-256 (1x sched + 1x worker, 0 payload copies
    on scheduler), batched slab+dequant parity vs legacy _dequant_hybrid_kv_into,
    and fail-closed NaN/Inf rejection without corrupting live draft KV."""
    import hashlib

    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector as mc_mod
    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page as mp_mod
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page import (
        VLLM_MTP_SIDECAR_SUFFIX,
        VllmMtpSidecar,
        decode_vllm_mtp_sidecar,
        encode_hybrid_kv_tensor,
        encode_vllm_mtp_sidecar,
    )
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig

    n_pos = 14
    n_valid = n_pos - 1
    block_size = 8
    head_dim = 64
    n_kv_heads = 2
    idx_hd = 16
    idx_kpool = 4
    raw_cap = 8
    num_spec = 3

    page = _make_qwen4_page(
        n_pos=n_pos,
        kv_type=kv_type,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        idx_hd=idx_hd,
        idx_kpool=idx_kpool,
        has_mtp=0,
    )
    hdr = page.header
    mhsp_blob = page.encode(HybridRecurrentQuant.INT8_G32)
    mhsp_path = tmp_path / "draft_batched.mhsp"
    mhsp_path.write_bytes(mhsp_blob)
    mhsp_sha_bytes = hashlib.sha256(mhsp_blob).digest()

    rng = np.random.default_rng(2027)
    dk_f32 = rng.normal(0.0, 0.5, size=(n_valid, n_kv_heads, head_dim)).astype(
        np.float32
    )
    dv_f32 = rng.normal(0.0, 0.5, size=(n_valid, n_kv_heads, head_dim)).astype(
        np.float32
    )
    k_wire = encode_hybrid_kv_tensor(dk_f32, kv_type)
    v_wire = encode_hybrid_kv_tensor(dv_f32, kv_type)
    n_groups = n_valid // idx_kpool
    n_open = n_valid - n_groups * idx_kpool
    comp = rng.normal(0.0, 0.25, size=(n_groups, idx_hd)).astype(np.float32)
    open_raw = rng.normal(0.0, 0.25, size=(n_open, idx_hd)).astype(np.float32)

    sc = VllmMtpSidecar(
        parent_mhsp_sha256=mhsp_sha_bytes,
        prefix_token_sha256=page.envelope.prefix_token_sha256,
        model_fingerprint=page.envelope.model_fingerprint,
        adapter_fingerprint=page.envelope.adapter_fingerprint,
        n_pos=n_pos,
        n_valid_tokens=n_valid,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        kv_type=kv_type,
        has_indexer=True,
        idx_hd=idx_hd,
        idx_kpool=idx_kpool,
        n_complete_groups=n_groups,
        n_open_raw=n_open,
        k_bytes=k_wire,
        v_bytes=v_wire,
        compressed_f32=comp,
        open_raw_f32=open_raw,
    )
    vmtp_blob = encode_vllm_mtp_sidecar(sc)
    vmtp_path = tmp_path / f"draft_batched.mhsp{VLLM_MTP_SIDECAR_SUFFIX}"
    vmtp_path.write_bytes(vmtp_blob)

    # 1) Metadata-only decode checks framing + returns exact full blob SHA-256
    meta_sc = decode_vllm_mtp_sidecar(
        vmtp_blob, validate_numeric=False, decode_tensors=False
    )
    assert meta_sc.tensors_decoded is False
    assert meta_sc.k_bytes == b"" and meta_sc.v_bytes == b""
    assert meta_sc.compressed_f32 is None and meta_sc.open_raw_f32 is None
    assert meta_sc.blob_sha256_hex == compute_sha256_hex(vmtp_blob)

    # 2) Build scheduler + worker and verify 1x SHA-256 on scheduler + 1x on
    #    worker, batched dequant path used (legacy _stage_hybrid_kv_write NOT
    #    called), and exact bitwise parity vs _dequant_hybrid_kv_into!
    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=block_size,
    )
    cfg.speculative_config = _make_real_mtp_spec_config(
        method="mtp", num_speculative_tokens=num_spec
    )
    attn_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=n_kv_heads,
        head_size=head_dim,
        dtype=torch.bfloat16,
    )
    comp_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=idx_hd,
        dtype=torch.bfloat16,
        tokens_per_state=idx_kpool,
        cache_role=SparseCacheRole.INDEXER,
    )
    rope_off = ((idx_hd + 3) // 4) * 4
    raw_spec = AttentionSpec(
        block_size=raw_cap,
        num_kv_heads=1,
        head_size=rope_off + 12,
        head_size_v=0,
        dtype=torch.bfloat16,
    )
    gdn_spec = MambaSpec(
        block_size=block_size,
        shapes=(
            (hdr.gdn_dconv - 1 + num_spec, hdr.gdn_c),
            (hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk),
        ),
        dtypes=(torch.float32, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    max_p = max(
        attn_spec.page_size_bytes,
        comp_spec.page_size_bytes,
        raw_spec.page_size_bytes,
        gdn_spec.page_size_bytes,
    )
    attn_spec = replace(attn_spec, page_size_padded=max_p)
    comp_spec = replace(comp_spec, page_size_padded=max_p)
    raw_spec = replace(raw_spec, page_size_padded=max_p)
    gdn_spec = replace(gdn_spec, page_size_padded=max_p)
    full_mgr = FullAttentionManager.config()
    circ_mgr = CircularBufferManager.config()
    groups = [
        KVCacheGroup.from_layers(
            {
                "model.layers.0.self_attn": KVCacheLayerConfig(
                    full_mgr, attn_spec, is_draft=False
                ),
                "mtp.layers.0.self_attn": KVCacheLayerConfig(
                    full_mgr, attn_spec, is_draft=True
                ),
            }
        ),
        KVCacheGroup.from_layers(
            {
                "model.layers.0.self_attn.indexer.compressed_k_cache": (
                    KVCacheLayerConfig(full_mgr, comp_spec, is_draft=False)
                ),
                "mtp.layers.0.self_attn.indexer.compressed_k_cache": (
                    KVCacheLayerConfig(full_mgr, comp_spec, is_draft=True)
                ),
            }
        ),
        KVCacheGroup.from_layers(
            {
                "model.layers.0.self_attn.indexer.raw_k_cache": KVCacheLayerConfig(
                    circ_mgr, raw_spec, is_draft=False
                ),
                "mtp.layers.0.self_attn.indexer.raw_k_cache": KVCacheLayerConfig(
                    circ_mgr, raw_spec, is_draft=True
                ),
            }
        ),
        make_kv_cache_group(
            ["model.layers.1.linear_attn"],
            gdn_spec,
            manager_config=MambaManager.config(enable_prefix_caching=True),
        ),
    ]
    kv_cfg, kv_caches = allocate_kv_caches(cfg, groups, num_blocks=32, device="cpu")
    sched = _make_hybrid_scheduler(cfg, kv_cfg)
    worker = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    # Count SHA-256 passes over the VMTP payload (body_len == len(vmtp_blob) - 32)
    vmtp_hash_calls = 0
    orig_sha256 = mp_mod.hashlib.sha256

    def _counting_sha256(data=b"", *args, **kwargs):
        nonlocal vmtp_hash_calls
        if len(data) in (len(vmtp_blob), len(vmtp_blob) - 32):
            vmtp_hash_calls += 1
        return orig_sha256(data, *args, **kwargs)

    monkeypatch.setattr(mp_mod.hashlib, "sha256", _counting_sha256)
    # Fail if legacy unbatched _stage_hybrid_kv_write is invoked on worker
    monkeypatch.setattr(
        worker,
        "_stage_hybrid_kv_write",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("Legacy _stage_hybrid_kv_write must not run for VMTP")
        ),
    )

    req = _create_request_with_tokens(
        page.tok_hist.tolist() + [41, 42], max_tokens=1, block_size=block_size
    )
    req.kv_transfer_params = {
        "mongrel_kv_page": "draft_batched.mhsp",
        "mtp_sidecar_sha256": meta_sc.blob_sha256_hex,
    }
    sched.add_request(req)
    assert vmtp_hash_calls == 1, (
        f"Expected 1 scheduler VMTP SHA-256, got {vmtp_hash_calls}"
    )

    sched_out = sched.schedule()
    dst_blks = sched_out.scheduled_new_reqs[0].block_ids
    worker.bind_connector_metadata(sched_out.kv_connector_metadata)
    worker.start_load_kv(_make_dummy_forward_context())
    xfer = worker.get_transfer_results(set())
    worker.clear_connector_metadata()
    assert xfer.failed_sync_recving == set()
    assert vmtp_hash_calls == 2, (
        f"Expected 2 total VMTP SHA-256 (1 sched + 1 worker), got {vmtp_hash_calls}"
    )

    # Bit-exact parity against legacy _dequant_hybrid_kv_into reference
    ref_kv = torch.empty((n_valid, n_kv_heads, 2 * head_dim), dtype=torch.bfloat16)
    mc_mod._dequant_hybrid_kv_into(
        k_wire,
        kv_type,
        (n_valid, n_kv_heads, head_dim),
        h0=0,
        h1=n_kv_heads,
        target_dtype=torch.bfloat16,
        target_device=torch.device("cpu"),
        out_slice=ref_kv[:, :, :head_dim],
        what="ref K",
    )
    mc_mod._dequant_hybrid_kv_into(
        v_wire,
        kv_type,
        (n_valid, n_kv_heads, head_dim),
        h0=0,
        h1=n_kv_heads,
        target_dtype=torch.bfloat16,
        target_device=torch.device("cpu"),
        out_slice=ref_kv[:, :, head_dim:],
        what="ref V",
    )
    draft_kv = kv_caches["mtp.layers.0.self_attn"]
    for p in range(n_pos):
        b = dst_blks[0][p // block_size]
        s = p % block_size
        if p < n_valid:
            assert torch.equal(draft_kv[b, :, s, :], ref_kv[p])
        else:
            assert torch.all(draft_kv[b, :, s, :] == 0)
    sched.finish_requests(req.request_id, RequestStatus.FINISHED_STOPPED)

    # 3) NaN/Inf in VMTP K payload MUST fail closed with ZERO live draft KV
    #    writes and ZERO worker hydrated-cache pollution!
    bad_k = bytearray(k_wire)
    if kv_type is HybridKvType.Q8_0:
        # Poison Q8_0 FP16 scale of block 0 to +Inf (0x7C00 LE -> 0x00, 0x7C)
        bad_k[0] = 0x00
        bad_k[1] = 0x7C
    else:
        # Poison FP16 element 0 to NaN (0x7E00 LE -> 0x00, 0x7E)
        bad_k[0] = 0x00
        bad_k[1] = 0x7E
    bad_vmtp = encode_vllm_mtp_sidecar(replace(sc, k_bytes=bytes(bad_k)))
    vmtp_path.write_bytes(bad_vmtp)
    monkeypatch.setattr(mp_mod.hashlib, "sha256", orig_sha256)

    worker_poison = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker_poison.register_kv_caches(kv_caches)
    sentinel = 123.0
    for blk_i in range(1, 32):
        draft_kv[blk_i].fill_(sentinel)

    req_bad = _create_request_with_tokens(
        page.tok_hist.tolist() + [41, 42], max_tokens=1, block_size=block_size
    )
    req_bad.kv_transfer_params = {"mongrel_kv_page": "draft_batched.mhsp"}
    sched.add_request(req_bad)
    out_bad = sched.schedule()
    bad_blks = out_bad.scheduled_new_reqs[0].block_ids
    worker_poison.bind_connector_metadata(out_bad.kv_connector_metadata)
    worker_poison.start_load_kv(_make_dummy_forward_context())
    xfer_bad = worker_poison.get_transfer_results(set())
    worker_poison.clear_connector_metadata()
    assert req_bad.request_id in xfer_bad.failed_sync_recving
    assert worker_poison._worker_hydrated_cache.entry_count == 0
    for b in bad_blks[0]:
        assert torch.all(draft_kv[b] == sentinel)


def test_qsa_indexer_single_pass_h2d_shared_slot_cache_and_single_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify 2+ QSA layers share slot_idx_cache on cold & hydrated loads so
    compressed indexers batch into ONE scatter_kv_layers_batched call, stage
    each tensor once (zero duplicate H2D), execute at most 1 aggregated Phase-1
    host sync across QSA KV + indexers + GDN, and record 1 cache miss on cold."""
    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector as mc_mod
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_kernels import (
        StagingSlabPool,
    )

    n_pos = 16
    block_size = 8
    head_dim = 64
    n_kv_heads = 2
    idx_hd = 16
    idx_kpool = 4
    raw_cap = 8

    # Construct a 4-layer MHSP v2 page: 2 QSA layers (0, 2) + 2 GDN layers (1, 3)
    hdr = Qwen4Header(
        hidden=8,
        n_layers=4,
        n_qsa=2,
        n_gdn=2,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        idx_hd=idx_hd,
        idx_kpool=idx_kpool,
        ple_index=0,
        hc=2,
        gdn_nk=2,
        gdn_nv=4,
        gdn_dk=8,
        gdn_dv=8,
        gdn_dconv=3,
        ple_conv_k=2,
        ple_ngram=2,
        vocab=100,
        kv_type=HybridKvType.Q8_0,
        has_mtp=0,
    )
    rng = np.random.default_rng(314)
    n_pool = n_pos // idx_kpool
    ring_el = hdr.indexer_ring_elements()
    pooled_el = n_pool * idx_hd
    conv_el = hdr.gdn_conv_elements()
    state_el = hdr.gdn_state_elements()
    layers: list[Qwen4LayerState] = []
    for lid in range(4):
        if lid in (0, 2):
            kf = rng.normal(0.0, 0.4, size=(n_pos, n_kv_heads, head_dim)).astype(
                np.float32
            )
            vf = rng.normal(0.0, 0.4, size=(n_pos, n_kv_heads, head_dim)).astype(
                np.float32
            )
            layers.append(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=lid,
                        layer_type=MHSP_LAYER_TYPE_QSA,
                        presence=MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                        pool_stride=idx_kpool,
                        n_pool=n_pool,
                    ),
                    k_bytes=_make_q8_0_kv_bytes(kf),
                    v_bytes=_make_q8_0_kv_bytes(vf),
                    indexer=Qwen4IndexerState(
                        ring=rng.normal(0.0, 0.3, size=ring_el).astype(np.float32),
                        pooled_keys=rng.normal(0.0, 0.3, size=pooled_el).astype(
                            np.float32
                        ),
                    ),
                )
            )
        else:
            layers.append(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=lid,
                        layer_type=MHSP_LAYER_TYPE_GDN,
                        presence=MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                        pool_stride=1,
                        n_pool=n_pos,
                    ),
                    gdn=Qwen4GdnState(
                        conv_state=rng.normal(0.0, 0.2, size=conv_el).astype(
                            np.float32
                        ),
                        state=rng.normal(0.0, 0.5, size=state_el).astype(np.float32),
                    ),
                )
            )
    tok_hist = np.arange(1, n_pos + 1, dtype=np.int32)
    env = HybridEnvelope(
        magic=MHSP_MAGIC,
        version=HybridRecurrentQuant.INT8_G32.wire_version,
        flags=HybridRecurrentQuant.INT8_G32.wire_flags,
        header_bytes=HYBRID_ENVELOPE_BYTES + len(hdr.encode()),
        payload_bytes=0,
        n_pos=n_pos,
        tmax=64,
        model_fingerprint=b"\x11" * 32,
        tokenizer_fingerprint=b"\x22" * 32,
        adapter_fingerprint=b"\x00" * 32,
        prefix_token_sha256=hashlib.sha256(
            np.ascontiguousarray(tok_hist, dtype="<u4").tobytes()
        ).digest(),
    )
    page = Qwen4StatePage(
        envelope=env,
        header=hdr,
        layers=tuple(layers),
        ple_conv=np.zeros(hdr.ple_conv_elements(), dtype=np.float32),
        tok_hist=tok_hist,
        last_h_nextn=np.zeros(hdr.nextn_elements(), dtype=np.float32),
    )
    mhsp_path = tmp_path / "multi_qsa.mhsp"
    mhsp_path.write_bytes(page.encode(HybridRecurrentQuant.INT8_G32))

    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "immutable_page_cache": True,
        },
        block_size=block_size,
    )
    attn_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=n_kv_heads,
        head_size=head_dim,
        dtype=torch.bfloat16,
    )
    comp_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=idx_hd,
        dtype=torch.bfloat16,
        tokens_per_state=idx_kpool,
        cache_role=SparseCacheRole.INDEXER,
    )
    rope_off = ((idx_hd + 3) // 4) * 4
    raw_spec = AttentionSpec(
        block_size=raw_cap,
        num_kv_heads=1,
        head_size=rope_off + 12,
        head_size_v=0,
        dtype=torch.bfloat16,
    )
    gdn_spec = MambaSpec(
        block_size=block_size,
        shapes=((hdr.gdn_dconv - 1, hdr.gdn_c), (hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk)),
        dtypes=(torch.float32, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    max_p = max(
        attn_spec.page_size_bytes,
        comp_spec.page_size_bytes,
        raw_spec.page_size_bytes,
        gdn_spec.page_size_bytes,
    )
    attn_spec = replace(attn_spec, page_size_padded=max_p)
    comp_spec = replace(comp_spec, page_size_padded=max_p)
    raw_spec = replace(raw_spec, page_size_padded=max_p)
    gdn_spec = replace(gdn_spec, page_size_padded=max_p)

    kv_cfg, kv_caches = allocate_kv_caches(
        cfg,
        [
            make_kv_cache_group(
                ["model.layers.0.self_attn", "model.layers.2.self_attn"],
                attn_spec,
            ),
            make_kv_cache_group(
                [
                    "model.layers.0.self_attn.indexer.compressed_k_cache",
                    "model.layers.2.self_attn.indexer.compressed_k_cache",
                ],
                comp_spec,
            ),
            make_kv_cache_group(
                [
                    "model.layers.0.self_attn.indexer.raw_k_cache",
                    "model.layers.2.self_attn.indexer.raw_k_cache",
                ],
                raw_spec,
                manager_config=CircularBufferManager.config(),
            ),
            make_kv_cache_group(
                ["model.layers.1.linear_attn", "model.layers.3.linear_attn"],
                gdn_spec,
                manager_config=MambaManager.config(enable_prefix_caching=True),
            ),
        ],
        num_blocks=40,
        device="cpu",
    )
    sched = _make_hybrid_scheduler(cfg, kv_cfg)
    worker = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    # Record scatter_kv_layers_batched batches + Tensor.__bool__ host syncs
    scatter_groups: list[tuple[int, int, list[int]]] = []
    orig_scatter = mc_mod.scatter_kv_layers_batched

    def _recording_scatter(caches_arg, srcs_arg, kb_arg, so_arg, **kw):
        scatter_groups.append(
            (len(caches_arg), int(kb_arg.numel()), [id(s) for s in srcs_arg])
        )
        return orig_scatter(caches_arg, srcs_arg, kb_arg, so_arg, **kw)

    monkeypatch.setattr(mc_mod, "scatter_kv_layers_batched", _recording_scatter)

    # Verify grouped slab packing produces exact contiguous views (0 torch.stack)
    pool_test = StagingSlabPool(max_slab_bytes=1024 * 1024)
    a0 = np.arange(12, dtype=np.uint8)
    a1 = np.arange(12, 24, dtype=np.uint8)
    b0 = np.arange(100, 106, dtype=np.uint8)
    dev_u8, g_spans = pool_test.copy_grouped_chunks_to_device(
        [[a0, a1], [b0]], torch.device("cpu")
    )
    assert g_spans[0] == (0, 24)
    assert g_spans[1][0] % 16 == 0 and g_spans[1][1] == 6
    assert torch.equal(
        dev_u8[g_spans[0][0] : g_spans[0][0] + g_spans[0][1]].reshape(2, 12),
        torch.tensor([a0.tolist(), a1.tolist()], dtype=torch.uint8),
    )

    # Cold load: expect 1 miss (not 2!), 2 batched scatter calls (2L QSA KV +
    # 2L QSA compressed indexers), and single-pass shared tensors with cache.
    req1 = _create_request_with_tokens(
        tok_hist.tolist() + [41, 42], max_tokens=1, block_size=block_size
    )
    req1.kv_transfer_params = {"mongrel_kv_page": "multi_qsa.mhsp"}
    sched.add_request(req1)
    out1 = sched.schedule()

    orig_bool = torch.Tensor.__bool__
    bool_calls = 0

    def _counting_bool(self):
        nonlocal bool_calls
        bool_calls += 1
        return orig_bool(self)

    # Count only Phase-1 flush + non-raw-ring syncs AND verify zero torch.stack
    # on large KV/GDN payload tensors (only tiny 1D bool flag stack allowed!).
    orig_stack = torch.stack
    non_bool_stacks: list[tuple[torch.dtype, tuple[int, ...]]] = []

    def _checking_stack(tensors, *args, **kwargs):
        if tensors and tensors[0].dtype != torch.bool:
            non_bool_stacks.append((tensors[0].dtype, tuple(tensors[0].shape)))
        return orig_stack(tensors, *args, **kwargs)

    worker.bind_connector_metadata(out1.kv_connector_metadata)
    monkeypatch.setattr(torch.Tensor, "__bool__", _counting_bool)
    monkeypatch.setattr(torch, "stack", _checking_stack)
    try:
        worker.start_load_kv(_make_dummy_forward_context())
    finally:
        monkeypatch.setattr(torch.Tensor, "__bool__", orig_bool)
        monkeypatch.setattr(torch, "stack", orig_stack)
    assert worker.get_transfer_results(set()).failed_sync_recving == set()
    assert non_bool_stacks == [], f"Unexpected payload torch.stack: {non_bool_stacks}"
    worker.clear_connector_metadata()

    # Worker hydrated cache must record exactly 1 miss (no double-counting!)
    stats_after_cold = worker.get_cache_stats()["worker_hydrated_cache"]
    assert stats_after_cold["misses"] == 1
    assert stats_after_cold["entries"] == 1

    # Both QSA KV (2 layers, 16 tokens) AND compressed indexers (2 layers,
    # 4 pooled groups) MUST batch into 2-layer scatter calls!
    assert len(scatter_groups) == 2
    assert {(n_l, n_t) for n_l, n_t, _ in scatter_groups} == {(2, n_pos), (2, n_pool)}

    # Cached attn_sources tensors must be the EXACT same objects passed to
    # Phase-2 scatter (zero duplicate device uploads!).
    cached_entry = next(iter(worker._worker_hydrated_cache._entries.values()))[0]
    cached_src_ids = {id(t) for _, t, _ in cached_entry.attn_sources}
    scattered_src_ids = {tid for _, _, ids in scatter_groups for tid in ids}
    assert scattered_src_ids == cached_src_ids

    # 2 raw indexer CPU finite checks + 1 aggregated Phase-1 check across all
    # 2 QSA Q8_0 KV + 2 QSA compressed indexers + 2 GDN INT8_G32 + convs!
    assert bool_calls <= 3, f"Expected <=3 Tensor.__bool__ calls, got {bool_calls}"

    sched.finish_requests(req1.request_id, RequestStatus.FINISHED_STOPPED)

    # Warm hydrated cache hit (fresh scheduler bypasses HBM APC to exercise
    # worker hydrated-cache materialization): compressed indexers MUST ALSO
    # batch into 1 call!
    scatter_groups.clear()
    sched2 = _make_hybrid_scheduler(cfg, kv_cfg)
    req2 = _create_request_with_tokens(
        tok_hist.tolist() + [43, 44], max_tokens=1, block_size=block_size
    )
    req2.kv_transfer_params = {"mongrel_kv_page": "multi_qsa.mhsp"}
    sched2.add_request(req2)
    out2 = sched2.schedule()
    worker.bind_connector_metadata(out2.kv_connector_metadata)
    worker.start_load_kv(_make_dummy_forward_context())
    assert worker.get_transfer_results(set()).failed_sync_recving == set()
    worker.clear_connector_metadata()

    assert len(scatter_groups) == 2
    assert {(n_l, n_t) for n_l, n_t, _ in scatter_groups} == {(2, n_pos), (2, n_pool)}
    assert worker.get_cache_stats()["worker_hydrated_cache"]["hits"] == 1
    sched2.finish_requests(req2.request_id, RequestStatus.FINISHED_STOPPED)


def test_worker_and_scheduler_read_buf_pool_reuse_across_cold_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """M1 regression test: verify pre-faulted _BoundedReadBufferPool actually
    retains and reuses the exact bytearray across consecutive cold MHSP (+VMTP),
    CHSP, and MKKV loads with hydrated-cache disabled (no leaked memoryviews)."""
    import hashlib

    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector as mc_mod
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page import (
        VLLM_MTP_SIDECAR_SUFFIX,
        VllmMtpSidecar,
        encode_hybrid_kv_tensor,
        encode_vllm_mtp_sidecar,
    )
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig

    # 1) MHSP + VMTP: 2 consecutive cold loads with hydrated cache disabled
    n_pos = 12
    block_size = 8
    head_dim = 64
    n_kv_heads = 2
    idx_hd = 16
    idx_kpool = 4
    raw_cap = 8
    num_spec = 2
    page = _make_qwen4_page(
        n_pos=n_pos,
        kv_type=HybridKvType.Q8_0,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        idx_hd=idx_hd,
        idx_kpool=idx_kpool,
        has_mtp=0,
    )
    hdr = page.header
    mhsp_bytes = page.encode(HybridRecurrentQuant.INT8_G32)
    (tmp_path / "reuse.mhsp").write_bytes(mhsp_bytes)

    nv = n_pos - 1
    kv_w = encode_hybrid_kv_tensor(
        np.zeros((nv, n_kv_heads, head_dim), dtype=np.float32), HybridKvType.Q8_0
    )
    ng = nv // idx_kpool
    no = nv - ng * idx_kpool
    vmtp_bytes = encode_vllm_mtp_sidecar(
        VllmMtpSidecar(
            parent_mhsp_sha256=hashlib.sha256(mhsp_bytes).digest(),
            prefix_token_sha256=page.envelope.prefix_token_sha256,
            model_fingerprint=page.envelope.model_fingerprint,
            adapter_fingerprint=page.envelope.adapter_fingerprint,
            n_pos=n_pos,
            n_valid_tokens=nv,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            kv_type=HybridKvType.Q8_0,
            has_indexer=True,
            idx_hd=idx_hd,
            idx_kpool=idx_kpool,
            n_complete_groups=ng,
            n_open_raw=no,
            k_bytes=kv_w,
            v_bytes=kv_w,
            compressed_f32=np.zeros((ng, idx_hd), dtype=np.float32),
            open_raw_f32=np.zeros((no, idx_hd), dtype=np.float32),
        )
    )
    (tmp_path / f"reuse.mhsp{VLLM_MTP_SIDECAR_SUFFIX}").write_bytes(vmtp_bytes)

    cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "worker_hydrated_cache_max_bytes": 0,
            "worker_hydrated_cache_max_entries": 0,
        },
        block_size=block_size,
    )
    cfg.speculative_config = _make_real_mtp_spec_config(
        method="mtp", num_speculative_tokens=num_spec
    )
    attn_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=n_kv_heads,
        head_size=head_dim,
        dtype=torch.bfloat16,
    )
    comp_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=idx_hd,
        dtype=torch.bfloat16,
        tokens_per_state=idx_kpool,
        cache_role=SparseCacheRole.INDEXER,
    )
    rope_off = ((idx_hd + 3) // 4) * 4
    raw_spec = AttentionSpec(
        block_size=raw_cap,
        num_kv_heads=1,
        head_size=rope_off + 12,
        head_size_v=0,
        dtype=torch.bfloat16,
    )
    gdn_spec = MambaSpec(
        block_size=block_size,
        shapes=(
            (hdr.gdn_dconv - 1 + num_spec, hdr.gdn_c),
            (hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk),
        ),
        dtypes=(torch.float32, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    max_p = max(
        attn_spec.page_size_bytes,
        comp_spec.page_size_bytes,
        raw_spec.page_size_bytes,
        gdn_spec.page_size_bytes,
    )
    attn_spec = replace(attn_spec, page_size_padded=max_p)
    comp_spec = replace(comp_spec, page_size_padded=max_p)
    raw_spec = replace(raw_spec, page_size_padded=max_p)
    gdn_spec = replace(gdn_spec, page_size_padded=max_p)
    full_mgr = FullAttentionManager.config()
    circ_mgr = CircularBufferManager.config()
    groups = [
        KVCacheGroup.from_layers(
            {
                "model.layers.0.self_attn": KVCacheLayerConfig(
                    full_mgr, attn_spec, is_draft=False
                ),
                "mtp.layers.0.self_attn": KVCacheLayerConfig(
                    full_mgr, attn_spec, is_draft=True
                ),
            }
        ),
        KVCacheGroup.from_layers(
            {
                "model.layers.0.self_attn.indexer.compressed_k_cache": (
                    KVCacheLayerConfig(full_mgr, comp_spec, is_draft=False)
                ),
                "mtp.layers.0.self_attn.indexer.compressed_k_cache": (
                    KVCacheLayerConfig(full_mgr, comp_spec, is_draft=True)
                ),
            }
        ),
        KVCacheGroup.from_layers(
            {
                "model.layers.0.self_attn.indexer.raw_k_cache": KVCacheLayerConfig(
                    circ_mgr, raw_spec, is_draft=False
                ),
                "mtp.layers.0.self_attn.indexer.raw_k_cache": KVCacheLayerConfig(
                    circ_mgr, raw_spec, is_draft=True
                ),
            }
        ),
        make_kv_cache_group(
            ["model.layers.1.linear_attn"],
            gdn_spec,
            manager_config=MambaManager.config(enable_prefix_caching=True),
        ),
    ]
    kv_cfg, kv_caches = allocate_kv_caches(cfg, groups, num_blocks=32, device="cpu")
    worker = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)

    blob_reads: list[tuple[int | None, bool, int]] = []
    sidecar_reads: list[tuple[int | None, bool]] = []
    orig_read_blob = mc_mod.read_confined_page_blob
    orig_read_opt = mc_mod.read_confined_optional_sidecar_blob

    def _spy_blob(*args, **kwargs):
        sb = kwargs.get("scratch_buf")
        data, path = orig_read_blob(*args, **kwargs)
        blob_reads.append(
            (id(sb) if sb is not None else None, isinstance(data, memoryview), id(data))
        )
        return data, path

    def _spy_opt(*args, **kwargs):
        sb = kwargs.get("scratch_buf")
        out = orig_read_opt(*args, **kwargs)
        if out is not None:
            sidecar_reads.append(
                (id(sb) if sb is not None else None, isinstance(out[0], memoryview))
            )
        return out

    monkeypatch.setattr(mc_mod, "read_confined_page_blob", _spy_blob)
    monkeypatch.setattr(mc_mod, "read_confined_optional_sidecar_blob", _spy_opt)

    for run_idx in range(2):
        sched = _make_hybrid_scheduler(cfg, kv_cfg)
        req = _create_request_with_tokens(
            page.tok_hist.tolist() + [41, 42 + run_idx],
            max_tokens=1,
            block_size=block_size,
        )
        req.kv_transfer_params = {
            "tenant_id": "t_reuse",
            "mongrel_kv_page": "reuse.mhsp",
        }
        sched.add_request(req)
        out = sched.schedule()
        worker.bind_connector_metadata(out.kv_connector_metadata)
        worker.start_load_kv(_make_dummy_forward_context())
        assert worker.get_transfer_results(set()).failed_sync_recving == set()
        worker.clear_connector_metadata()
        assert worker._read_buf_pool._buf is not None
        sched.finish_requests(req.request_id, RequestStatus.FINISHED_STOPPED)

    # 1st MHSP read allocated bytearray; 2nd MHSP read reused that EXACT buffer
    # as a readonly memoryview (zero surviving exports from qsa_kv_items/gdn!).
    assert len(blob_reads) == 2
    first_buf_id = blob_reads[0][2]
    assert blob_reads[0][0] is None and blob_reads[0][1] is False
    assert blob_reads[1][0] == first_buf_id and blob_reads[1][1] is True
    # Both scheduler and worker VMTP reads reused their pool buffers too!
    worker_sidecar_reads = [r for r in sidecar_reads if r[0] == first_buf_id]
    assert len(worker_sidecar_reads) == 2
    assert all(is_mv for _, is_mv in worker_sidecar_reads)

    # 2) CHSP: 2 consecutive cold loads reuse exact same scratch bytearray
    cpage = _make_cascade_page(n_pos=8, kv_type=HybridKvType.F16, n_mamba=1, n_attn=1)
    chdr = cpage.header
    (tmp_path / "reuse.chsp").write_bytes(cpage.encode(HybridRecurrentQuant.INT8_G32))
    cfg_c = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "worker_hydrated_cache_max_bytes": 0,
            "worker_hydrated_cache_max_entries": 0,
        },
        block_size=8,
    )
    c_attn_spec = AttentionSpec(
        block_size=8,
        num_kv_heads=chdr.n_kv_heads,
        head_size=chdr.head_dim,
        dtype=torch.bfloat16,
    )
    c_mamba_spec = MambaSpec(
        block_size=8,
        shapes=(
            (chdr.ssm_conv_kernel - 1, chdr.conv_dim),
            (chdr.ssm_n_heads, chdr.ssm_head_dim, chdr.ssm_state_size),
        ),
        dtypes=(torch.float32, torch.float32),
        mamba_type=MambaAttentionBackendEnum.MAMBA2,
    )
    c_max_p = max(c_attn_spec.page_size_bytes, c_mamba_spec.page_size_bytes)
    c_attn_spec = replace(c_attn_spec, page_size_padded=c_max_p)
    c_mamba_spec = replace(c_mamba_spec, page_size_padded=c_max_p)
    c_kv_cfg, c_caches = allocate_kv_caches(
        cfg_c,
        [
            make_kv_cache_group(
                ["model.layers.0.mixer"],
                c_mamba_spec,
                manager_config=MambaManager.config(enable_prefix_caching=True),
            ),
            make_kv_cache_group(["model.layers.1.self_attn"], c_attn_spec),
        ],
        num_blocks=16,
        device="cpu",
    )
    c_worker = MongrelKVConnector(cfg_c, KVConnectorRole.WORKER, c_kv_cfg)
    c_worker.register_kv_caches(c_caches)
    blob_reads.clear()
    for run_idx in range(2):
        c_sched = _make_hybrid_scheduler(cfg_c, c_kv_cfg)
        creq = _create_request_with_tokens(
            list(range(1, 12 + run_idx)), max_tokens=1, block_size=8
        )
        creq.kv_transfer_params = {
            "tenant_id": "t_chsp",
            "mongrel_kv_page": "reuse.chsp",
        }
        c_sched.add_request(creq)
        cout = c_sched.schedule()
        c_worker.bind_connector_metadata(cout.kv_connector_metadata)
        c_worker.start_load_kv(_make_dummy_forward_context())
        assert c_worker.get_transfer_results(set()).failed_sync_recving == set()
        c_worker.clear_connector_metadata()
        c_sched.finish_requests(creq.request_id, RequestStatus.FINISHED_STOPPED)
    assert len(blob_reads) == 2
    assert blob_reads[1][0] == blob_reads[0][2] and blob_reads[1][1] is True

    # 3) MKKV: 2 consecutive cold loads reuse exact same scratch bytearray
    mkkv_bytes = encode_mkkv_v1(
        scope="fa_5_11_17_23",
        quant=KvQuantKind.INT8_G32,
        n_tokens=16,
        layers_kv=_make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=16, seed=11),
    )
    (tmp_path / "reuse.mkkv").write_bytes(mkkv_bytes)
    cfg_m = create_vllm_config(
        kv_connector="MongrelKVConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "worker_hydrated_cache_max_bytes": 0,
            "worker_hydrated_cache_max_entries": 0,
            "strict_disk_reverify": True,
        },
        block_size=16,
    )
    m_kv_cfg, m_caches = _make_bolt_hybrid_kv_cache_config(
        cfg_m, num_blocks=16, dtype=torch.bfloat16
    )
    m_worker = MongrelKVConnector(cfg_m, KVConnectorRole.WORKER, m_kv_cfg)
    m_worker.register_kv_caches(m_caches)
    blob_reads.clear()
    bundle_reads: list[tuple[int | None, bool, int]] = []
    orig_read_bundle = mc_mod.read_confined_page_bundle

    def _spy_bundle(*args, **kwargs):
        sb = kwargs.get("scratch_buf")
        out = orig_read_bundle(*args, **kwargs)
        bundle_reads.append(
            (
                id(sb) if sb is not None else None,
                isinstance(out[0], memoryview),
                id(out[0]),
            )
        )
        return out

    monkeypatch.setattr(mc_mod, "read_confined_page_bundle", _spy_bundle)
    m_sched = _make_hybrid_scheduler(cfg_m, m_kv_cfg)
    for run_idx in range(2):
        # Different continuation prompt & reset prefix cache -> 2 cold scheduler
        # reads + 2 cold worker reads on the exact same scheduler & worker!
        m_sched.reset_prefix_cache()
        mreq = _create_request_with_tokens(
            list(range(1, 21 + run_idx)), max_tokens=1, block_size=16
        )
        mreq.kv_transfer_params = {
            "tenant_id": "t_mkkv",
            "mongrel_kv_page": "reuse.mkkv",
        }
        m_sched.add_request(mreq)
        mout = m_sched.schedule()
        m_worker.bind_connector_metadata(mout.kv_connector_metadata)
        m_worker.start_load_kv(_make_dummy_forward_context())
        assert m_worker.get_transfer_results(set()).failed_sync_recving == set()
        m_worker.clear_connector_metadata()
        m_sched.finish_requests(mreq.request_id, RequestStatus.FINISHED_STOPPED)
    assert len(blob_reads) == 2
    assert blob_reads[1][0] == blob_reads[0][2] and blob_reads[1][1] is True
    assert len(bundle_reads) == 2
    assert bundle_reads[1][0] == bundle_reads[0][2] and bundle_reads[1][1] is True


def test_staging_slab_grouped_packing_boundaries_and_stream_safety(
    monkeypatch: pytest.MonkeyPatch,
):
    """M2 + L3 regression tests: boundary coverage for copy_grouped_chunks_to_device
    and cross-stream synchronization guard in StagingSlabPool."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_kernels import (
        StagingSlabPool,
    )

    cpu = torch.device("cpu")
    pool = StagingSlabPool(max_slab_bytes=1024, num_slabs=2)

    # 1) Empty input and empty-only groups
    dev_empty, sp_empty = pool.copy_grouped_chunks_to_device([], cpu)
    assert dev_empty.numel() == 0 and sp_empty == []
    dev_eg, sp_eg = pool.copy_grouped_chunks_to_device([[], []], cpu)
    assert dev_eg.numel() == 0 and sp_eg == [(0, 0), (0, 0)]

    # 2) Leading, middle, and trailing empty groups + mixed uint8/int16/float32
    u8_a = np.array([1, 2, 3, 4, 5], dtype=np.uint8)
    u8_b = np.array([6, 7, 8], dtype=np.uint8)
    i16_a = np.array([-3, 17, 4096], dtype="<i2")
    i16_b = np.array([100, -200, 300], dtype="<i2")
    f32_a = np.array([1.25, -2.5], dtype="<f4")
    f32_b = np.array([3.75, 0.5], dtype="<f4")

    groups = [[], [u8_a, u8_b], [], [i16_a, i16_b], [f32_a, f32_b], []]
    dev_u8, spans = pool.copy_grouped_chunks_to_device(groups, cpu)
    assert len(spans) == len(groups)
    for off, _ln in spans:
        assert off % 16 == 0
    assert spans[0][1] == 0 and spans[2][1] == 0 and spans[5][1] == 0

    g_u8 = dev_u8[spans[1][0] : spans[1][0] + spans[1][1]].numpy()
    assert np.array_equal(g_u8, np.concatenate([u8_a, u8_b]))
    g_i16 = (
        dev_u8[spans[3][0] : spans[3][0] + spans[3][1]]
        .view(torch.int16)
        .reshape(2, 3)
        .numpy()
    )
    assert np.array_equal(g_i16, np.stack([i16_a, i16_b], axis=0))
    g_f32 = (
        dev_u8[spans[4][0] : spans[4][0] + spans[4][1]]
        .view(torch.float32)
        .reshape(2, 2)
        .numpy()
    )
    assert np.array_equal(g_f32, np.stack([f32_a, f32_b], axis=0))

    # 3) Oversized fallback & zero-capacity pool + ring wraparound
    big_chunk = np.arange(2048, dtype=np.uint8)
    alloc_before = pool.alloc_count
    dev_big, sp_big = pool.copy_grouped_chunks_to_device([[big_chunk]], cpu)
    assert pool.alloc_count == alloc_before + 1
    assert np.array_equal(
        dev_big[sp_big[0][0] : sp_big[0][0] + sp_big[0][1]].numpy(), big_chunk
    )

    pool_zero = StagingSlabPool(max_slab_bytes=0, num_slabs=1)
    dev_z, sp_z = pool_zero.copy_grouped_chunks_to_device([[u8_a, u8_b]], cpu)
    assert np.array_equal(
        dev_z[sp_z[0][0] : sp_z[0][0] + sp_z[0][1]].numpy(),
        np.concatenate([u8_a, u8_b]),
    )

    # 1-slot wraparound: independently cloned outputs survive overwrite
    pool_1 = StagingSlabPool(max_slab_bytes=256, num_slabs=1)
    d1, s1 = pool_1.copy_grouped_chunks_to_device([[u8_a]], cpu)
    owned1 = d1[s1[0][0] : s1[0][0] + s1[0][1]].clone()
    d2, s2 = pool_1.copy_grouped_chunks_to_device([[u8_b]], cpu)
    assert pool_1.reuse_hits == 1
    assert np.array_equal(owned1.numpy(), u8_a)
    assert np.array_equal(d2[s2[0][0] : s2[0][0] + s2[0][1]].numpy(), u8_b)

    # 4) Cross-stream synchronization guard in StagingSlabPool (mocked CUDA)
    class _FakeEvent:
        def __init__(self) -> None:
            self.recorded: list[Any] = []
            self.synced = 0

        def query(self) -> bool:
            return True

        def synchronize(self) -> None:
            self.synced += 1

        def record(self, stream=None) -> None:
            self.recorded.append(stream)

    class _FakeStream:
        def __init__(self, sid: int) -> None:
            self.sid = sid
            self.synced = 0

        def synchronize(self) -> None:
            self.synced += 1

    stream_a = _FakeStream(1)
    stream_b = _FakeStream(2)
    cur_stream = [stream_a]
    orig_empty = torch.empty

    def _fake_empty(*size, **kwargs):
        kwargs = dict(kwargs)
        kwargs.pop("pin_memory", None)
        if kwargs.get("device") is not None and kwargs["device"].type == "cuda":
            kwargs["device"] = torch.device("cpu")
        return orig_empty(*size, **kwargs)

    recorded_streams: list[Any] = []
    monkeypatch.setattr(torch, "empty", _fake_empty)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: cur_stream[0])
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(
        torch.Tensor, "record_stream", lambda self, s: recorded_streams.append(s)
    )

    pool_s = StagingSlabPool(max_slab_bytes=256, num_slabs=1)
    fake_cuda = torch.device("cuda:0")
    pool_s.copy_grouped_chunks_to_device([[u8_a]], fake_cuda)
    assert stream_a.synced == 0
    assert recorded_streams == []
    # Same-stream reuse: does NOT synchronize stream_a (FIFO stream ordering).
    pool_s.copy_grouped_chunks_to_device([[u8_b]], fake_cuda)
    assert stream_a.synced == 0
    assert recorded_streams == []
    # Different-stream reuse: MUST synchronize stream_a and record_stream(stream_b)!
    cur_stream[0] = stream_b
    pool_s.copy_grouped_chunks_to_device([[u8_a]], fake_cuda)
    assert stream_a.synced == 1
    assert recorded_streams == [stream_b]


def test_qsa_compressed_indexer_cuda_grouped_fp32_fp8_and_q8_triton_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """M3 + L1 regression tests:
    - Mocked-CUDA grouped compressed-indexer staging (1 copy_grouped_chunks_to_device
      call, deferred out_checks, NaN/Inf fail-closed).
    - FP32 and FP8 compressed-indexer fallback scatter + NaN/Inf fail-closed.
    - Triton _dequant_q8_0_kv_kernel fused bad_flag rejection (standalone &
      deferred)."""
    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_kernels as mk_mod

    # 1) FP32 and (when available) FP8 compressed-indexer staging & scatter
    idx_dtypes: list[torch.dtype] = [torch.float32]
    if hasattr(torch, "float8_e4m3fn"):
        idx_dtypes.append(torch.float8_e4m3fn)

    for dt in idx_dtypes:
        cfg = _make_hybrid_vllm_config(
            kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
            block_size=8,
        )
        comp_spec = MLAAttentionSpec(
            block_size=8,
            num_kv_heads=1,
            head_size=16,
            dtype=dt,
            tokens_per_state=4,
            cache_role=SparseCacheRole.INDEXER,
        )
        kv_cfg, caches = allocate_kv_caches(
            cfg,
            [
                make_kv_cache_group(
                    [
                        "model.layers.0.self_attn.indexer.compressed_k_cache",
                        "model.layers.2.self_attn.indexer.compressed_k_cache",
                    ],
                    comp_spec,
                )
            ],
            num_blocks=8,
            device="cpu",
        )
        w = MongrelKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
        w.register_kv_caches(caches)
        b0 = w._layer_bindings["model.layers.0.self_attn.indexer.compressed_k_cache"]
        b2 = w._layer_bindings["model.layers.2.self_attn.indexer.compressed_k_cache"]
        task = MongrelKVLoadTask(
            req_id=f"idx-{dt}",
            start_token=0,
            num_tokens=16,
            block_ids_by_group=((1, 2),),
            pages=(),
            loaded_group_ids=(0,),
        )
        arr0 = np.full((4, 16), 0.25, dtype=np.float32)
        arr2 = np.full((4, 16), -0.5, dtype=np.float32)
        slot_cache: dict[
            tuple[int, int, int, int, int, int], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        staged = w._stage_qsa_compressed_indexers_batched(
            [(b0, arr0, 4), (b2, arr2, 4)],
            idx_hd=16,
            idx_kpool=4,
            task=task,
            slot_idx_cache=slot_cache,
        )
        assert len(staged) == 2
        assert staged[0][2] is staged[1][2] and staged[0][3] is staged[1][3]
        assert staged[0][4].dtype == dt and staged[1][4].dtype == dt
        mk_mod.scatter_kv_layers_batched(
            [staged[0][1], staged[1][1]],
            [staged[0][4], staged[1][4]],
            staged[0][2],
            staged[0][3],
        )
        # Non-finite input fails closed
        bad_arr = arr0.copy()
        bad_arr[0, 0] = np.nan
        with pytest.raises(MongrelKVCodecError, match="non-finite"):
            w._stage_qsa_compressed_indexers_batched(
                [(b0, bad_arr, 4)],
                idx_hd=16,
                idx_kpool=4,
                task=task,
            )

    # 2) Mocked-CUDA grouped compressed-indexer staging path
    class _FakeCudaDevice:
        type = "cuda"

    fake_cuda_dev = _FakeCudaDevice()

    class _FakeCudaCache(torch.Tensor):
        @property
        def device(self):  # type: ignore[override]
            return fake_cuda_dev

        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    cfg_g = _make_hybrid_vllm_config(
        kv_connector_extra_config={"allowed_page_dirs": [str(tmp_path)]},
        block_size=8,
    )
    comp_bf16 = MLAAttentionSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=16,
        dtype=torch.bfloat16,
        tokens_per_state=4,
        cache_role=SparseCacheRole.INDEXER,
    )
    kv_cfg_g, caches_g = allocate_kv_caches(
        cfg_g,
        [
            make_kv_cache_group(
                [
                    "model.layers.0.self_attn.indexer.compressed_k_cache",
                    "model.layers.2.self_attn.indexer.compressed_k_cache",
                ],
                comp_bf16,
            )
        ],
        num_blocks=8,
        device="cpu",
    )
    w_g = MongrelKVConnector(cfg_g, KVConnectorRole.WORKER, kv_cfg_g)
    fake_caches = {k: v.as_subclass(_FakeCudaCache) for k, v in caches_g.items()}
    w_g._kv_caches = fake_caches
    grouped_calls: list[int] = []
    orig_grouped = w_g._staging_pool.copy_grouped_chunks_to_device

    def _spy_grouped(groups_arg, _dev_arg):
        grouped_calls.append(len(groups_arg[0]))
        return orig_grouped(groups_arg, torch.device("cpu"))

    monkeypatch.setattr(
        w_g._staging_pool, "copy_grouped_chunks_to_device", _spy_grouped
    )
    b0_g = w_g._layer_bindings["model.layers.0.self_attn.indexer.compressed_k_cache"]
    b2_g = w_g._layer_bindings["model.layers.2.self_attn.indexer.compressed_k_cache"]
    task_g = MongrelKVLoadTask(
        req_id="idx-cuda-mock",
        start_token=0,
        num_tokens=16,
        block_ids_by_group=((1, 2),),
        pages=(),
        loaded_group_ids=(0,),
    )
    deferred_checks: list[tuple[str, torch.Tensor]] = []
    staged_g = w_g._stage_qsa_compressed_indexers_batched(
        [
            (b0_g, np.full((4, 16), 0.5, dtype=np.float32), 4),
            (b2_g, np.full((4, 16), 1.5, dtype=np.float32), 4),
        ],
        idx_hd=16,
        idx_kpool=4,
        task=task_g,
        out_checks=deferred_checks,
    )
    assert grouped_calls == [2]
    assert len(staged_g) == 2 and len(deferred_checks) == 2
    mk_mod.flush_validation_checks(deferred_checks)

    # 3) Triton fused Q8_0 bad_flag detection (standalone + deferred out_checks)
    class _FakeCudaU8(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    def _make_q8_stub(*, set_bad: bool):
        class _Stub:
            def __getitem__(self, _grid):
                def _call(_k, _v, out_t, bad_flag_t, _n_rows, **_kw):
                    out_t.zero_()
                    if set_bad:
                        bad_flag_t[0] = 1

                return _call

        return _Stub()

    k_u8 = torch.zeros((1, 2, 2, 2, 34), dtype=torch.uint8).as_subclass(_FakeCudaU8)
    v_u8 = torch.zeros((1, 2, 2, 2, 34), dtype=torch.uint8).as_subclass(_FakeCudaU8)
    monkeypatch.setattr(mk_mod, "HAS_TRITON", True)
    monkeypatch.setattr(mk_mod, "_dequant_q8_0_kv_kernel", _make_q8_stub(set_bad=False))
    ok_out = mk_mod.dequant_hybrid_q8_0_kv_batched(k_u8, v_u8, torch.bfloat16)
    assert ok_out.shape == (1, 2, 2, 128)

    monkeypatch.setattr(mk_mod, "_dequant_q8_0_kv_kernel", _make_q8_stub(set_bad=True))
    with pytest.raises(MongrelKVCodecError, match="non-finite FP16 scale"):
        mk_mod.dequant_hybrid_q8_0_kv_batched(k_u8, v_u8, torch.bfloat16)

    q8_checks: list[tuple[str, torch.Tensor]] = []
    mk_mod.dequant_hybrid_q8_0_kv_batched(
        k_u8, v_u8, torch.bfloat16, out_checks=q8_checks
    )
    assert len(q8_checks) == 1
    with pytest.raises(MongrelKVCodecError, match="non-finite FP16 scale"):
        mk_mod.flush_validation_checks(q8_checks)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required")
def test_gpu_cold_load_grouped_staging_triton_q8_bad_flag_and_cross_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Live GPU verification (executed on MI325X / CUDA GPUs):
    - Fused Triton Q8_0 bad_flag parity & fail-closed rejection on NaN/Inf scale.
    - 1-slot StagingSlabPool cross-stream parity across two CUDA/HIP streams.
    - Real GPU 2-layer QSA compressed-indexer grouped staging, batched Triton
      scatter dispatch, cold-vs-warm parity, and NaN fail-closed."""
    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_kernels as mk_mod
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector import (
        _HydratedPageEntry,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_kernels import (
        StagingSlabPool,
        dequant_hybrid_q8_0_kv_batched,
        flush_validation_checks,
        scatter_kv_layers_batched,
    )

    dev = torch.device("cuda")
    rng = np.random.default_rng(99)
    k_f32 = rng.normal(0.0, 0.5, size=(16, 2, 64)).astype(np.float32)
    v_f32 = rng.normal(0.0, 0.5, size=(16, 2, 64)).astype(np.float32)
    k_raw = np.frombuffer(_make_q8_0_kv_bytes(k_f32), dtype=np.uint8).reshape(
        1, 16, 2, 2, 34
    )
    v_raw = np.frombuffer(_make_q8_0_kv_bytes(v_f32), dtype=np.uint8).reshape(
        1, 16, 2, 2, 34
    )
    k_cpu = torch.from_numpy(k_raw.copy())
    v_cpu = torch.from_numpy(v_raw.copy())
    ref = dequant_hybrid_q8_0_kv_batched(k_cpu, v_cpu, torch.bfloat16)

    q8_triton_launches = 0
    if mk_mod.HAS_TRITON:
        orig_q8_kernel = mk_mod._dequant_q8_0_kv_kernel

        class _CountingQ8Kernel:
            def __getitem__(self, grid):
                launcher = orig_q8_kernel[grid]

                def _call(*args, **kwargs):
                    nonlocal q8_triton_launches
                    q8_triton_launches += 1
                    return launcher(*args, **kwargs)

                return _call

        monkeypatch.setattr(mk_mod, "_dequant_q8_0_kv_kernel", _CountingQ8Kernel())

    checks: list[tuple[str, torch.Tensor]] = []
    got = dequant_hybrid_q8_0_kv_batched(
        k_cpu.to(dev), v_cpu.to(dev), torch.bfloat16, out_checks=checks
    )
    flush_validation_checks(checks)
    assert torch.equal(got.cpu(), ref)
    if mk_mod.HAS_TRITON:
        assert q8_triton_launches == 1

    bad_k = k_cpu.clone()
    bad_k[0, 5, 1, 1, 0] = 0x00
    bad_k[0, 5, 1, 1, 1] = 0x7C  # +Inf FP16 scale
    with pytest.raises(MongrelKVCodecError, match="non-finite FP16 scale"):
        dequant_hybrid_q8_0_kv_batched(bad_k.to(dev), v_cpu.to(dev), torch.bfloat16)

    # 1-slot StagingSlabPool across two independent GPU streams
    pool = StagingSlabPool(max_slab_bytes=64 * 1024, num_slabs=1)
    s1 = torch.cuda.Stream(device=dev)
    s2 = torch.cuda.Stream(device=dev)
    arr1 = np.full(4096, 0x33, dtype=np.uint8)
    arr2 = np.full(4096, 0x55, dtype=np.uint8)
    with torch.cuda.stream(s1):
        d1, sp1 = pool.copy_grouped_chunks_to_device([[arr1]], dev)
        out1 = d1[sp1[0][0] : sp1[0][0] + sp1[0][1]].clone()
    with torch.cuda.stream(s2):
        d2, sp2 = pool.copy_grouped_chunks_to_device([[arr2]], dev)
        out2 = d2[sp2[0][0] : sp2[0][0] + sp2[0][1]].clone()
    pool.clear()
    torch.accelerator.synchronize()
    assert np.array_equal(out1.cpu().numpy(), arr1)
    assert np.array_equal(out2.cpu().numpy(), arr2)

    # Real GPU 2-layer QSA compressed-indexer grouped staging + batched Triton
    # scatter dispatch + warm-cache materialization parity + NaN fail-closed!
    cfg_g = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(tmp_path)],
            "immutable_page_cache": True,
        },
        block_size=8,
    )
    comp_bf16 = MLAAttentionSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=32,
        dtype=torch.bfloat16,
        tokens_per_state=4,
        cache_role=SparseCacheRole.INDEXER,
    )
    kv_cfg_g, caches_g = allocate_kv_caches(
        cfg_g,
        [
            make_kv_cache_group(
                [
                    "model.layers.0.self_attn.indexer.compressed_k_cache",
                    "model.layers.2.self_attn.indexer.compressed_k_cache",
                ],
                comp_bf16,
            )
        ],
        num_blocks=8,
        device=str(dev),
    )
    w_g = MongrelKVConnector(cfg_g, KVConnectorRole.WORKER, kv_cfg_g)
    w_g.register_kv_caches(caches_g)
    b0 = w_g._layer_bindings["model.layers.0.self_attn.indexer.compressed_k_cache"]
    b2 = w_g._layer_bindings["model.layers.2.self_attn.indexer.compressed_k_cache"]

    grouped_sizes: list[int] = []
    orig_grouped = w_g._staging_pool.copy_grouped_chunks_to_device

    def _spy_grouped(groups_arg, dev_arg):
        grouped_sizes.append(len(groups_arg[0]))
        return orig_grouped(groups_arg, dev_arg)

    monkeypatch.setattr(
        w_g._staging_pool, "copy_grouped_chunks_to_device", _spy_grouped
    )

    scatter_triton_launches = 0
    if mk_mod.HAS_TRITON:
        orig_sc_kernel = mk_mod._scatter_kv_layers_batched_kernel

        class _CountingScatterKernel:
            def __getitem__(self, grid):
                launcher = orig_sc_kernel[grid]

                def _call(*args, **kwargs):
                    nonlocal scatter_triton_launches
                    scatter_triton_launches += 1
                    return launcher(*args, **kwargs)

                return _call

        monkeypatch.setattr(
            mk_mod, "_scatter_kv_layers_batched_kernel", _CountingScatterKernel()
        )

    arr0 = rng.normal(0.0, 0.5, size=(4, 32)).astype(np.float32)
    arr2 = rng.normal(0.0, 0.5, size=(4, 32)).astype(np.float32)
    task_cold = MongrelKVLoadTask(
        req_id="gpu-idx-cold",
        start_token=0,
        num_tokens=16,
        block_ids_by_group=((1, 2),),
        pages=(),
        loaded_group_ids=(0,),
    )
    slot_cache: dict[
        tuple[int, int, int, int, int, int], tuple[torch.Tensor, torch.Tensor]
    ] = {}
    gpu_checks: list[tuple[str, torch.Tensor]] = []
    staged_gpu = w_g._stage_qsa_compressed_indexers_batched(
        [(b0, arr0, 4), (b2, arr2, 4)],
        idx_hd=32,
        idx_kpool=4,
        task=task_cold,
        slot_idx_cache=slot_cache,
        out_checks=gpu_checks,
    )
    flush_validation_checks(gpu_checks)
    assert grouped_sizes == [2]
    assert len(staged_gpu) == 2
    assert staged_gpu[0][2] is staged_gpu[1][2] and staged_gpu[0][3] is staged_gpu[1][3]
    assert staged_gpu[0][4].is_cuda and staged_gpu[1][4].is_cuda

    kb_dev = staged_gpu[0][2].to(dev)
    so_dev = staged_gpu[0][3].to(dev)
    scatter_kv_layers_batched(
        [staged_gpu[0][1], staged_gpu[1][1]],
        [staged_gpu[0][4], staged_gpu[1][4]],
        kb_dev,
        so_dev,
    )
    if mk_mod.HAS_TRITON:
        assert scatter_triton_launches == 1

    # Warm-hit load through the real _worker_hydrated_cache ->
    # _materialize_hydrated_cache_hit() -> Phase-2 scatter grouping path into
    # blocks (3, 4) must share slot_idx_cache across layers, dispatch 1 batched
    # Triton scatter, and match cold output bit-for-bit.
    warm_page_spec = MongrelKVPageLoadSpec(
        source_kind="file",
        token_offset=0,
        n_tokens=16,
        expected_sha256="a" * 64,
        expected_crc32=0x12345678,
        magic=MHSP_MAGIC,
        path=str(tmp_path / "cached_gpu_idx.mhsp"),
        scheduler_policy_digest=w_g._policy_digest,
        immutable_snapshot=True,
    )
    entry_bytes = sum(t.numel() * t.element_size() for _, _, _, _, t in staged_gpu)
    cache_key = w_g._build_worker_hydrated_cache_key(
        tenant_id="default",
        spec=warm_page_spec,
        tp_rank=0,
        tp_size=1,
    )
    w_g._worker_hydrated_cache.put(
        cache_key,
        _HydratedPageEntry(
            magic=MHSP_MAGIC,
            n_tokens=16,
            mkkv_has_local_layers=False,
            attn_sources=tuple((ln, src_t, True) for ln, _, _, _, src_t in staged_gpu),
            block_sources=(),
            total_bytes=entry_bytes,
        ),
        entry_bytes,
    )

    materialize_calls = 0
    orig_materialize = w_g._materialize_hydrated_cache_hit

    def _spy_materialize(*args, **kwargs):
        nonlocal materialize_calls
        materialize_calls += 1
        hit_attn, hit_blocks = orig_materialize(*args, **kwargs)
        assert hit_blocks == []
        assert len(hit_attn) == 2
        assert hit_attn[0][2] is hit_attn[1][2]
        assert hit_attn[0][3] is hit_attn[1][3]
        return hit_attn, hit_blocks

    monkeypatch.setattr(w_g, "_materialize_hydrated_cache_hit", _spy_materialize)

    task_warm = MongrelKVLoadTask(
        req_id="gpu-idx-warm",
        start_token=0,
        num_tokens=16,
        block_ids_by_group=((3, 4),),
        pages=(warm_page_spec,),
        loaded_group_ids=(0,),
    )
    w_g._execute_load_task(task_warm)
    torch.accelerator.synchronize()
    assert materialize_calls == 1
    assert w_g._worker_hydrated_cache.stats()["hits"] == 1
    assert grouped_sizes == [2]
    if mk_mod.HAS_TRITON:
        assert scatter_triton_launches == 2
    for c_t in caches_g.values():
        assert torch.equal(c_t[1], c_t[3])
        assert torch.equal(c_t[2], c_t[4])

    # NaN in GPU grouped staging fails closed via flush_validation_checks
    bad_arr = arr0.copy()
    bad_arr[1, 3] = np.nan
    bad_checks: list[tuple[str, torch.Tensor]] = []
    w_g._stage_qsa_compressed_indexers_batched(
        [(b0, bad_arr, 4), (b2, arr2, 4)],
        idx_hd=32,
        idx_kpool=4,
        task=task_warm,
        out_checks=bad_checks,
    )
    with pytest.raises(MongrelKVCodecError, match="non-finite"):
        flush_validation_checks(bad_checks)


def _make_stat_test_mhsp_fixture(
    page_dir: Path,
    *,
    extra_config: dict[str, Any] | None = None,
    seed: int = 211,
):
    """Build a compact MHSP page file + matching scheduler/worker connectors."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page import (
        MHSP_LAYER_TYPE_GDN,
        MHSP_LAYER_TYPE_QSA,
        MHSP_PRESENCE_CONV,
        MHSP_PRESENCE_GDN,
        MHSP_PRESENCE_KV,
        HybridEnvelope,
        HybridKvType,
        HybridRecurrentQuant,
        Qwen4GdnState,
        Qwen4Header,
        Qwen4LayerRow,
        Qwen4LayerState,
        Qwen4StatePage,
        encode_hybrid_kv_tensor,
    )

    rng = np.random.default_rng(seed)
    n_pos = 16
    tok_hist = np.arange(10, 10 + n_pos, dtype=np.int32)
    prefix_sha = hashlib.sha256(
        np.ascontiguousarray(tok_hist, dtype="<u4").tobytes()
    ).digest()
    hdr = Qwen4Header(
        hidden=16,
        n_layers=2,
        n_qsa=1,
        n_gdn=1,
        n_kv_heads=1,
        head_dim=32,
        idx_hd=16,
        idx_kpool=4,
        ple_index=0,
        hc=1,
        gdn_nk=1,
        gdn_nv=1,
        gdn_dk=4,
        gdn_dv=4,
        gdn_dconv=4,
        ple_conv_k=2,
        ple_ngram=1,
        vocab=256,
        kv_type=HybridKvType.F16,
        has_mtp=0,
        enable_thinking=0,
        reserved=0,
    )
    k_arr = rng.standard_normal((n_pos, 1, 32)).astype(np.float32) * 0.25
    v_arr = rng.standard_normal((n_pos, 1, 32)).astype(np.float32) * 0.25
    gdn_conv = rng.standard_normal((hdr.gdn_dconv - 1, hdr.gdn_c)).astype(np.float32)
    gdn_ssm = rng.standard_normal((hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk)).astype(
        np.float32
    )
    mhsp_page = Qwen4StatePage(
        envelope=HybridEnvelope(
            magic=b"MHSP",
            version=HybridRecurrentQuant.INT8_G32.wire_version,
            flags=HybridRecurrentQuant.INT8_G32.wire_flags,
            header_bytes=168,
            payload_bytes=0,
            n_pos=n_pos,
            tmax=64,
            model_fingerprint=b"\x31" * 32,
            tokenizer_fingerprint=b"\x32" * 32,
            adapter_fingerprint=b"\x00" * 32,
            prefix_token_sha256=prefix_sha,
        ),
        header=hdr,
        layers=(
            Qwen4LayerState(
                row=Qwen4LayerRow(
                    layer_id=0,
                    layer_type=MHSP_LAYER_TYPE_QSA,
                    presence=MHSP_PRESENCE_KV,
                    pool_stride=1,
                    n_pool=n_pos,
                ),
                k_bytes=encode_hybrid_kv_tensor(k_arr, HybridKvType.F16),
                v_bytes=encode_hybrid_kv_tensor(v_arr, HybridKvType.F16),
            ),
            Qwen4LayerState(
                row=Qwen4LayerRow(
                    layer_id=1,
                    layer_type=MHSP_LAYER_TYPE_GDN,
                    presence=MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                    pool_stride=1,
                    n_pool=n_pos,
                ),
                gdn=Qwen4GdnState(
                    conv_state=gdn_conv.reshape(-1),
                    state=gdn_ssm.reshape(-1),
                ),
            ),
        ),
        ple_conv=np.zeros(hdr.ple_conv_elements(), dtype=np.float32),
        tok_hist=tok_hist,
        last_h_nextn=np.zeros(hdr.nextn_elements(), dtype=np.float32),
    )
    mhsp_blob = mhsp_page.encode(HybridRecurrentQuant.INT8_G32)
    mhsp_file = page_dir / f"stat_page_{seed}.mhsp"
    mhsp_file.write_bytes(mhsp_blob)

    qsa_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=32,
        dtype=torch.float32,
    )
    gdn_spec = MambaSpec(
        shapes=((hdr.gdn_dconv - 1, hdr.gdn_c), (hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk)),
        dtypes=(torch.float32, torch.float32),
        block_size=16,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    max_pg = max(qsa_spec.page_size_bytes, gdn_spec.page_size_bytes)
    qsa_spec = replace(qsa_spec, page_size_padded=max_pg)
    gdn_spec = replace(gdn_spec, page_size_padded=max_pg)
    groups = [
        make_kv_cache_group(
            ["model.layers.0.self_attn"],
            qsa_spec,
            manager_cls=FullAttentionManager,
        ),
        make_kv_cache_group(
            ["model.layers.1.linear_attn"],
            gdn_spec,
            manager_config=MambaManager.config(enable_prefix_caching=True),
        ),
    ]
    cfg_extra = {
        "allowed_page_dirs": [str(page_dir)],
        "require_manifest": False,
        "immutable_page_cache": False,
    }
    if extra_config:
        cfg_extra.update(extra_config)
    vllm_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config=cfg_extra, block_size=16
    )
    kv_cfg, kv_caches = allocate_kv_caches(
        vllm_cfg, groups, num_blocks=16, device="cpu"
    )
    sched = MongrelKVConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    worker = MongrelKVConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)
    prompt = tok_hist.tolist() + [99, 100]
    return mhsp_file, mhsp_blob, prompt, sched, worker, kv_caches


def test_stat_verified_hydrated_fast_path_default_zero_disk_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Under default immutable_page_cache=False (strict_disk_reverify=False),
    settled warm hits skip 100% of page disk reads and re-hashing on BOTH
    scheduler and worker while storing tiny metadata only (zero raw blobs)."""
    import time

    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector as conn_mod

    page_dir = tmp_path / "stat_fast"
    page_dir.mkdir()
    mhsp_file, mhsp_blob, prompt, sched, worker, kv_caches = (
        _make_stat_test_mhsp_fixture(page_dir, seed=301)
    )
    # Age file past the coarse POSIX timestamp racy-clean window (50 ms).
    time.sleep(0.06)

    assert sched._immutable_page_cache is False
    assert sched._strict_disk_reverify is False
    assert sched._connector_config.stat_path_cache_max_entries == 1024

    # 1) Cold scheduler admission + worker hydration -> 1 disk read each.
    req1 = _create_request_with_tokens(prompt, block_size=16)
    req1.kv_transfer_params = {
        "tenant_id": "ta",
        "mongrel_kv_page": str(mhsp_file),
    }
    sched.on_new_request(req1)
    plan1 = sched._prepared_plans[req1.request_id]
    assert plan1.pages[0].immutable_snapshot is False
    assert sched._stat_path_cache.entry_count == 1
    assert sched.stats()["scheduler_stat_path_cache"]["stat_misses"] == 1
    assert sched.stats()["scheduler_stat_path_cache"]["stat_hits"] == 0

    task1 = MongrelKVLoadTask(
        req_id="stat-req-1",
        start_token=0,
        num_tokens=16,
        block_ids_by_group=((1,), (1,)),
        pages=plan1.pages,
        loaded_group_ids=plan1.loaded_group_ids,
        tenant_id="ta",
    )
    worker._execute_load_task(task1)
    assert worker._worker_hydrated_cache.entry_count == 1
    assert worker._worker_stat_path_cache.entry_count == 1
    assert worker.stats()["worker_stat_path_cache"]["stat_misses"] == 1
    assert worker.stats()["worker_stat_path_cache"]["stat_hits"] == 0
    # Verify metadata cache NEVER retains raw page blob bytes (tiny metadata only).
    assert worker._worker_stat_path_cache.total_bytes < len(mhsp_blob)

    # 2) Warm hit into fresh blocks (2, 2): ZERO disk reads on scheduler AND worker!
    orig_bundle = conn_mod.read_confined_page_bundle
    orig_blob = conn_mod.read_confined_page_blob
    bundle_reads = 0
    blob_reads = 0

    def _cnt_bundle(*args, **kwargs):
        nonlocal bundle_reads
        bundle_reads += 1
        return orig_bundle(*args, **kwargs)

    def _cnt_blob(*args, **kwargs):
        nonlocal blob_reads
        blob_reads += 1
        return orig_blob(*args, **kwargs)

    monkeypatch.setattr(conn_mod, "read_confined_page_bundle", _cnt_bundle)
    monkeypatch.setattr(conn_mod, "read_confined_page_blob", _cnt_blob)

    req2 = _create_request_with_tokens(prompt, block_size=16)
    req2.kv_transfer_params = {
        "tenant_id": "ta",
        "mongrel_kv_page": str(mhsp_file),
        "sha256": plan1.pages[0].expected_sha256,
        "crc32": plan1.pages[0].expected_crc32,
    }
    sched.on_new_request(req2)
    plan2 = sched._prepared_plans[req2.request_id]
    assert bundle_reads == 0
    assert sched.stats()["scheduler_stat_path_cache"]["stat_hits"] == 1

    task2 = MongrelKVLoadTask(
        req_id="stat-req-2",
        start_token=0,
        num_tokens=16,
        block_ids_by_group=((2,), (2,)),
        pages=plan2.pages,
        loaded_group_ids=plan2.loaded_group_ids,
        tenant_id="ta",
    )
    worker._execute_load_task(task2)
    assert blob_reads == 0
    assert worker.stats()["worker_stat_path_cache"]["stat_hits"] == 1
    assert worker.stats()["worker_hydrated_cache"]["hits"] == 1
    assert torch.equal(
        kv_caches["model.layers.0.self_attn"][1],
        kv_caches["model.layers.0.self_attn"][2],
    )
    assert torch.equal(
        kv_caches["model.layers.1.linear_attn"][1],
        kv_caches["model.layers.1.linear_attn"][2],
    )

    # 3) Different tenant misses tenant "ta" stat/hydrated caches -> full disk read!
    req_tb = _create_request_with_tokens(prompt, block_size=16)
    req_tb.kv_transfer_params = {
        "tenant_id": "tb",
        "mongrel_kv_page": str(mhsp_file),
    }
    sched.on_new_request(req_tb)
    assert bundle_reads == 1
    task_tb = MongrelKVLoadTask(
        req_id="stat-req-tb",
        start_token=0,
        num_tokens=16,
        block_ids_by_group=((3,), (3,)),
        pages=sched._prepared_plans[req_tb.request_id].pages,
        loaded_group_ids=plan2.loaded_group_ids,
        tenant_id="tb",
    )
    worker._execute_load_task(task_tb)
    assert blob_reads == 1


def test_stat_verified_fast_path_pin_mismatch_and_strict_disk_reverify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify constant-time SHA-256/CRC32 pin enforcement on cached stat hits
    and verify strict_disk_reverify=True forces full disk reads on every hit."""
    import time

    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector as conn_mod

    page_dir = tmp_path / "stat_pins"
    page_dir.mkdir()
    mhsp_file, _, prompt, sched, worker, _ = _make_stat_test_mhsp_fixture(
        page_dir, seed=302
    )
    time.sleep(0.06)

    # Warm both scheduler and worker caches.
    req1 = _create_request_with_tokens(prompt, block_size=16)
    req1.kv_transfer_params = {"tenant_id": "ta", "mongrel_kv_page": str(mhsp_file)}
    sched.on_new_request(req1)
    plan1 = sched._prepared_plans[req1.request_id]
    worker._execute_load_task(
        MongrelKVLoadTask(
            req_id="pin-1",
            start_token=0,
            num_tokens=16,
            block_ids_by_group=((1,), (1,)),
            pages=plan1.pages,
            loaded_group_ids=plan1.loaded_group_ids,
            tenant_id="ta",
        )
    )

    # Wrong SHA-256 / CRC32 pins MUST fail closed on cached hit (both sides)!
    req_bad_sha = _create_request_with_tokens(prompt, block_size=16)
    req_bad_sha.kv_transfer_params = {
        "tenant_id": "ta",
        "mongrel_kv_page": str(mhsp_file),
        "sha256": "0" * 64,
    }
    with pytest.raises(MongrelKVSecurityError, match="SHA-256"):
        sched.on_new_request(req_bad_sha)

    req_bad_crc = _create_request_with_tokens(prompt, block_size=16)
    req_bad_crc.kv_transfer_params = {
        "tenant_id": "ta",
        "mongrel_kv_page": str(mhsp_file),
        "crc32": (plan1.pages[0].expected_crc32 ^ 0x1),
    }
    with pytest.raises(MongrelKVSecurityError, match="CRC32"):
        sched.on_new_request(req_bad_crc)

    bad_sha_spec = replace(plan1.pages[0], expected_sha256="f" * 64)
    with pytest.raises(MongrelKVSecurityError, match="SHA-256"):
        worker._execute_load_task(
            MongrelKVLoadTask(
                req_id="pin-bad-sha",
                start_token=0,
                num_tokens=16,
                block_ids_by_group=((2,), (2,)),
                pages=(bad_sha_spec,),
                loaded_group_ids=plan1.loaded_group_ids,
                tenant_id="ta",
            )
        )

    bad_crc_spec = replace(
        plan1.pages[0], expected_crc32=(plan1.pages[0].expected_crc32 ^ 0xFF)
    )
    with pytest.raises(MongrelKVSecurityError, match="CRC32"):
        worker._execute_load_task(
            MongrelKVLoadTask(
                req_id="pin-bad-crc",
                start_token=0,
                num_tokens=16,
                block_ids_by_group=((2,), (2,)),
                pages=(bad_crc_spec,),
                loaded_group_ids=plan1.loaded_group_ids,
                tenant_id="ta",
            )
        )

    # strict_disk_reverify=True escape hatch forces full disk reads every time.
    page_dir2 = tmp_path / "stat_strict"
    page_dir2.mkdir()
    mhsp_file2, _, prompt2, sched_s, worker_s, _ = _make_stat_test_mhsp_fixture(
        page_dir2, extra_config={"strict_disk_reverify": True}, seed=303
    )
    time.sleep(0.06)

    req_s1 = _create_request_with_tokens(prompt2, block_size=16)
    req_s1.kv_transfer_params = {"tenant_id": "ta", "mongrel_kv_page": str(mhsp_file2)}
    sched_s.on_new_request(req_s1)
    plan_s1 = sched_s._prepared_plans[req_s1.request_id]
    worker_s._execute_load_task(
        MongrelKVLoadTask(
            req_id="strict-1",
            start_token=0,
            num_tokens=16,
            block_ids_by_group=((1,), (1,)),
            pages=plan_s1.pages,
            loaded_group_ids=plan_s1.loaded_group_ids,
            tenant_id="ta",
        )
    )

    orig_bundle = conn_mod.read_confined_page_bundle
    orig_blob = conn_mod.read_confined_page_blob
    s_bundle_reads = 0
    s_blob_reads = 0

    def _s_bundle(*args, **kwargs):
        nonlocal s_bundle_reads
        s_bundle_reads += 1
        return orig_bundle(*args, **kwargs)

    def _s_blob(*args, **kwargs):
        nonlocal s_blob_reads
        s_blob_reads += 1
        return orig_blob(*args, **kwargs)

    monkeypatch.setattr(conn_mod, "read_confined_page_bundle", _s_bundle)
    monkeypatch.setattr(conn_mod, "read_confined_page_blob", _s_blob)

    req_s2 = _create_request_with_tokens(prompt2, block_size=16)
    req_s2.kv_transfer_params = {"tenant_id": "ta", "mongrel_kv_page": str(mhsp_file2)}
    sched_s.on_new_request(req_s2)
    worker_s._execute_load_task(
        MongrelKVLoadTask(
            req_id="strict-2",
            start_token=0,
            num_tokens=16,
            block_ids_by_group=((2,), (2,)),
            pages=sched_s._prepared_plans[req_s2.request_id].pages,
            loaded_group_ids=plan_s1.loaded_group_ids,
            tenant_id="ta",
        )
    )
    assert s_bundle_reads == 1
    assert s_blob_reads == 1
    assert sched_s.stats()["scheduler_stat_path_cache"]["stat_hits"] == 0
    assert worker_s.stats()["worker_stat_path_cache"]["stat_hits"] == 0


def test_stat_verified_fast_path_detects_inplace_mtime_restore_and_symlink(
    tmp_path: Path,
):
    """Critical TOCTOU test:
    1) Same-size in-place overwrite + os.utime() restoring EXACT original
       (atime_ns, mtime_ns) MUST still be caught via st_ctime_ns change on
       BOTH scheduler and worker (evicting stale metadata and failing closed).
    2) Replacing a previously cached regular file with a symlink MUST fail
       closed immediately with MongrelKVSecurityError.
    3) Adding a sibling manifest file MUST invalidate scheduler stat cache."""
    import time

    page_dir = tmp_path / "stat_toctou"
    page_dir.mkdir()
    mhsp_file, mhsp_blob, prompt, sched, worker, _ = _make_stat_test_mhsp_fixture(
        page_dir, seed=304
    )
    time.sleep(0.06)
    orig_st = os.stat(mhsp_file)

    # Warm scheduler + worker stat caches and confirm a warm hit first.
    req1 = _create_request_with_tokens(prompt, block_size=16)
    req1.kv_transfer_params = {"tenant_id": "ta", "mongrel_kv_page": str(mhsp_file)}
    sched.on_new_request(req1)
    plan1 = sched._prepared_plans[req1.request_id]
    task1 = MongrelKVLoadTask(
        req_id="toctou-1",
        start_token=0,
        num_tokens=16,
        block_ids_by_group=((1,), (1,)),
        pages=plan1.pages,
        loaded_group_ids=plan1.loaded_group_ids,
        tenant_id="ta",
    )
    worker._execute_load_task(task1)

    req_warm = _create_request_with_tokens(prompt, block_size=16)
    req_warm.kv_transfer_params = {
        "tenant_id": "ta",
        "mongrel_kv_page": str(mhsp_file),
    }
    sched.on_new_request(req_warm)
    worker._execute_load_task(replace(task1, req_id="toctou-warm"))
    assert sched.stats()["scheduler_stat_path_cache"]["stat_hits"] == 1
    assert worker.stats()["worker_stat_path_cache"]["stat_hits"] == 1

    # In-place same-size overwrite (preserving st_dev, st_ino, st_size)
    # followed by os.utime restoring exact original atime_ns + mtime_ns!
    tampered = bytearray(mhsp_blob)
    tampered[0] ^= 0xFF  # corrupt magic while keeping exact same byte length
    with open(mhsp_file, "r+b") as fh:
        fh.seek(0)
        fh.write(tampered)
        fh.flush()
    os.utime(mhsp_file, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))

    after_st = os.stat(mhsp_file)
    assert after_st.st_dev == orig_st.st_dev
    assert after_st.st_ino == orig_st.st_ino
    assert after_st.st_size == orig_st.st_size
    assert after_st.st_mtime_ns == orig_st.st_mtime_ns
    assert after_st.st_ctime_ns != orig_st.st_ctime_ns

    # Scheduler MUST detect ctime_ns change, evict stale metadata, and reject!
    req_bad = _create_request_with_tokens(prompt, block_size=16)
    req_bad.kv_transfer_params = {"tenant_id": "ta", "mongrel_kv_page": str(mhsp_file)}
    with pytest.raises(MongrelKVCodecError):
        sched.on_new_request(req_bad)
    assert sched.stats()["scheduler_stat_path_cache"]["stat_stale"] == 1
    assert sched._stat_path_cache.entry_count == 0

    # Worker MUST ALSO detect ctime_ns change, evict stale metadata, and reject!
    with pytest.raises(MongrelKVSecurityError, match="SHA-256"):
        worker._execute_load_task(replace(task1, req_id="toctou-worker-bad"))
    assert worker.stats()["worker_stat_path_cache"]["stat_stale"] == 1
    assert worker._worker_stat_path_cache.entry_count == 0

    # Restore valid file, age, re-warm, then replace with a symlink -> reject!
    mhsp_file.write_bytes(mhsp_blob)
    time.sleep(0.06)
    req_rw = _create_request_with_tokens(prompt, block_size=16)
    req_rw.kv_transfer_params = {"tenant_id": "ta", "mongrel_kv_page": str(mhsp_file)}
    sched.on_new_request(req_rw)
    plan_rw = sched._prepared_plans[req_rw.request_id]
    worker._execute_load_task(replace(task1, req_id="toctou-rw", pages=plan_rw.pages))
    assert sched._stat_path_cache.entry_count == 1
    assert worker._worker_stat_path_cache.entry_count == 1

    real_target = page_dir / "real_target.mhsp"
    mhsp_file.rename(real_target)
    mhsp_file.symlink_to(real_target)

    req_sym = _create_request_with_tokens(prompt, block_size=16)
    req_sym.kv_transfer_params = {"tenant_id": "ta", "mongrel_kv_page": str(mhsp_file)}
    with pytest.raises(MongrelKVSecurityError, match="symlink"):
        sched.on_new_request(req_sym)
    with pytest.raises(MongrelKVSecurityError, match="symlink"):
        worker._execute_load_task(
            replace(task1, req_id="toctou-sym", pages=plan_rw.pages)
        )

    # Restore regular file, warm scheduler, then add an invalid sibling manifest
    # -> scheduler stat cache MUST detect the new sidecar and fail closed!
    mhsp_file.unlink()
    real_target.rename(mhsp_file)
    time.sleep(0.06)
    req_m0 = _create_request_with_tokens(prompt, block_size=16)
    req_m0.kv_transfer_params = {"tenant_id": "ta", "mongrel_kv_page": str(mhsp_file)}
    sched.on_new_request(req_m0)
    assert sched._stat_path_cache.entry_count == 1

    bad_manifest = mhsp_file.with_suffix(".manifest.json")
    bad_manifest.write_text('{"bogus": true}', encoding="utf-8")
    req_m1 = _create_request_with_tokens(prompt, block_size=16)
    req_m1.kv_transfer_params = {"tenant_id": "ta", "mongrel_kv_page": str(mhsp_file)}
    with pytest.raises(MongrelKVError):
        sched.on_new_request(req_m1)
    assert sched.stats()["scheduler_stat_path_cache"]["stat_stale"] >= 2


def test_stat_verified_fast_path_torn_read_guard_and_hydrated_miss_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify:
    1) Pre/post os.fstat(fd) mismatch during a torn read returns stable_stat=None
       so the stat metadata cache is NEVER poisoned.
    2) A worker hydrated-cache miss evicts stale stat metadata fail-closed and
       falls back to full disk read + SHA-256 verification."""
    import stat as stat_mod
    import time

    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector as conn_mod
    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page as page_mod

    page_dir = tmp_path / "stat_torn"
    page_dir.mkdir()
    mhsp_file, _, prompt, sched, worker, _ = _make_stat_test_mhsp_fixture(
        page_dir, seed=305
    )
    time.sleep(0.06)

    # 1) Simulate a torn read: os.fstat returns a different st_ctime_ns on the
    #    second call for the same fd.
    orig_fstat = os.fstat
    fstat_calls = 0

    def _torn_fstat(fd: int):
        nonlocal fstat_calls
        res = orig_fstat(fd)
        if stat_mod.S_ISREG(res.st_mode):
            fstat_calls += 1
            if fstat_calls % 2 == 0:

                class _ModifiedStat:
                    st_mode = res.st_mode
                    st_dev = res.st_dev
                    st_ino = res.st_ino
                    st_size = res.st_size
                    st_mtime_ns = res.st_mtime_ns
                    st_ctime_ns = res.st_ctime_ns + 1_000_000

                return _ModifiedStat()
        return res

    monkeypatch.setattr(page_mod.os, "fstat", _torn_fstat)
    stat_box: list[Any] = []
    blob, _ = page_mod.read_confined_page_blob(mhsp_file, [page_dir], stat_out=stat_box)
    assert len(blob) > 0
    assert stat_box == [None]

    req_torn = _create_request_with_tokens(prompt, block_size=16)
    req_torn.kv_transfer_params = {"tenant_id": "ta", "mongrel_kv_page": str(mhsp_file)}
    sched.on_new_request(req_torn)
    # Torn read MUST NOT poison scheduler stat metadata cache!
    assert sched._stat_path_cache.entry_count == 0
    monkeypatch.setattr(page_mod.os, "fstat", orig_fstat)

    # 2) Normal cold load populates both hydrated cache and worker stat cache.
    req1 = _create_request_with_tokens(prompt, block_size=16)
    req1.kv_transfer_params = {"tenant_id": "ta", "mongrel_kv_page": str(mhsp_file)}
    sched.on_new_request(req1)
    plan1 = sched._prepared_plans[req1.request_id]
    task1 = MongrelKVLoadTask(
        req_id="miss-1",
        start_token=0,
        num_tokens=16,
        block_ids_by_group=((1,), (1,)),
        pages=plan1.pages,
        loaded_group_ids=plan1.loaded_group_ids,
        tenant_id="ta",
    )
    worker._execute_load_task(task1)
    assert worker._worker_hydrated_cache.entry_count == 1
    assert worker._worker_stat_path_cache.entry_count == 1

    # Simulate LRU eviction from _worker_hydrated_cache ONLY while stat cache
    # still holds the metadata entry -> MUST evict stat metadata and fall back
    # to full disk read!
    worker._worker_hydrated_cache.clear()
    orig_blob = conn_mod.read_confined_page_blob
    fallback_reads = 0

    def _cnt_fb(*args, **kwargs):
        nonlocal fallback_reads
        fallback_reads += 1
        return orig_blob(*args, **kwargs)

    monkeypatch.setattr(conn_mod, "read_confined_page_blob", _cnt_fb)
    worker._execute_load_task(replace(task1, req_id="miss-2"))
    assert fallback_reads == 1
    assert worker._worker_hydrated_cache.entry_count == 1
    assert worker._worker_stat_path_cache.entry_count == 1
    assert worker.stats()["worker_stat_path_cache"]["stat_misses"] == 2
    assert worker.stats()["worker_stat_path_cache"]["stat_hits"] == 0


def test_async_capture_bit_exact_parity_mkkv_and_mhsp(tmp_path: Path):
    """Verify bit-exact identical .mkkv and .mhsp bytes (and manifests) between
    sync capture (async_capture=False) and async capture (async_capture=True),
    even when live KV blocks are immediately overwritten after wait_for_save()."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector import (
        MongrelKVCaptureTask,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page import (
        HybridKvType,
        HybridRecurrentQuant,
        Qwen4Header,
        decode_any_page,
    )

    # --- Part A: MKKV v2 sync vs async bit-exact parity ---
    cap_sync_dir = tmp_path / "mkkv_sync"
    cap_async_dir = tmp_path / "mkkv_async"
    cap_sync_dir.mkdir()
    cap_async_dir.mkdir()

    n_tokens = 16
    syn_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=n_tokens, seed=411)

    def _run_mkkv_cap(
        cap_dir: Path, *, async_mode: bool
    ) -> tuple[bytes, dict[str, Any]]:
        vllm_cfg = _make_hybrid_vllm_config(
            kv_connector_extra_config={
                "allowed_page_dirs": [str(cap_dir)],
                "allowed_capture_dirs": [str(cap_dir)],
                "require_manifest": False,
                "async_capture": async_mode,
                "async_capture_workers": 2,
            },
            block_size=16,
        )
        kv_cfg, caches = _make_bolt_hybrid_kv_cache_config(
            vllm_cfg, num_blocks=16, dtype=torch.float32
        )
        worker = MongrelKVConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
        worker.register_kv_caches(caches)
        blk_id = 1
        for lid, (k_arr, v_arr) in syn_kv.items():
            cache = caches[f"model.layers.{lid}.self_attn.attn"]
            kv_cat = np.concatenate([k_arr, v_arr], axis=-1)
            cache[blk_id] = torch.from_numpy(
                np.ascontiguousarray(kv_cat.transpose(1, 0, 2))
            )
        task = MongrelKVCaptureTask(
            req_id="cap-mkkv-1",
            page_format="mkkv",
            start_token=0,
            n_tokens=n_tokens,
            block_ids_by_group=((blk_id,), (blk_id,)),
            output_path="page_v2.mkkv",
            write_manifest=True,
            raw_source_bytes=b"hello mongrelkv",
            scope="fa_5_11_17_23",
            mkkv_version=2,
            mkkv_quant="int4_g32",
            mkkv_layer_quants=(
                (23, "int8_g32"),
                (5, "int4_g32"),
                (11, "int4_g32"),
                (17, "int4_g32"),
            ),
        )
        worker.bind_connector_metadata(MongrelKVConnectorMetadata(captures=[task]))
        worker.wait_for_save()
        # Immediately poison live KV cache blocks after wait_for_save() returns!
        # Async capture MUST already have detached its host snapshot.
        for lid in syn_kv:
            caches[f"model.layers.{lid}.self_attn.attn"][blk_id].fill_(-999.0)
        xfer = worker.get_transfer_results(set())
        assert xfer.finished_sending == set()
        worker.clear_connector_metadata()

        if async_mode:
            assert worker.wait_for_async_captures(timeout=10.0) is True
            done_send, done_recv = worker.get_finished(set())
            assert done_send == {"cap-mkkv-1"}
            assert done_recv is None
            assert worker.get_finished(set()) == (None, None)
            assert worker.stats()["async_capture"]["completed"] == 1
            assert worker.stats()["async_capture"]["failed"] == 0
        else:
            assert worker.get_finished(set()) == (None, None)

        res = worker.get_captured_result("cap-mkkv-1")
        assert res is not None
        worker.shutdown()
        return (cap_dir / "page_v2.mkkv").read_bytes(), res

    sync_mkkv_bytes, sync_mkkv_res = _run_mkkv_cap(cap_sync_dir, async_mode=False)
    async_mkkv_bytes, async_mkkv_res = _run_mkkv_cap(cap_async_dir, async_mode=True)
    assert async_mkkv_bytes == sync_mkkv_bytes
    assert async_mkkv_res["sha256"] == sync_mkkv_res["sha256"]
    assert async_mkkv_res["crc32"] == sync_mkkv_res["crc32"]
    assert (cap_async_dir / "page_v2.manifest.json").read_bytes() == (
        cap_sync_dir / "page_v2.manifest.json"
    ).read_bytes()
    assert decode_any_page(async_mkkv_bytes).n_tokens == n_tokens

    # --- Part B: MHSP v2 sync vs async bit-exact parity ---
    mhsp_sync_dir = tmp_path / "mhsp_sync"
    mhsp_async_dir = tmp_path / "mhsp_async"
    mhsp_sync_dir.mkdir()
    mhsp_async_dir.mkdir()

    rng = np.random.default_rng(412)
    tok_hist = tuple(range(100, 100 + n_tokens))
    hdr = Qwen4Header(
        hidden=16,
        n_layers=2,
        n_qsa=1,
        n_gdn=1,
        n_kv_heads=1,
        head_dim=32,
        idx_hd=16,
        idx_kpool=4,
        ple_index=0,
        hc=1,
        gdn_nk=1,
        gdn_nv=1,
        gdn_dk=4,
        gdn_dv=4,
        gdn_dconv=4,
        ple_conv_k=2,
        ple_ngram=1,
        vocab=256,
        kv_type=HybridKvType.F16,
        has_mtp=0,
        enable_thinking=0,
        reserved=0,
    )
    qsa_kv = rng.standard_normal((1, n_tokens, 64)).astype(np.float32) * 0.25
    gdn_conv = rng.standard_normal((hdr.gdn_dconv - 1, hdr.gdn_c)).astype(np.float32)
    gdn_ssm = rng.standard_normal((hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk)).astype(
        np.float32
    )

    def _run_mhsp_cap(cap_dir: Path, *, async_mode: bool) -> bytes:
        qsa_spec = AttentionSpec(
            block_size=16, num_kv_heads=1, head_size=32, dtype=torch.float32
        )
        gdn_spec = MambaSpec(
            shapes=(
                (hdr.gdn_dconv - 1, hdr.gdn_c),
                (hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk),
            ),
            dtypes=(torch.float32, torch.float32),
            block_size=16,
            mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        )
        max_pg = max(qsa_spec.page_size_bytes, gdn_spec.page_size_bytes)
        qsa_spec = replace(qsa_spec, page_size_padded=max_pg)
        gdn_spec = replace(gdn_spec, page_size_padded=max_pg)
        groups = [
            make_kv_cache_group(
                ["model.layers.0.self_attn"],
                qsa_spec,
                manager_cls=FullAttentionManager,
            ),
            make_kv_cache_group(
                ["model.layers.1.linear_attn"],
                gdn_spec,
                manager_config=MambaManager.config(enable_prefix_caching=True),
            ),
        ]
        vllm_cfg = _make_hybrid_vllm_config(
            kv_connector_extra_config={
                "allowed_page_dirs": [str(cap_dir)],
                "allowed_capture_dirs": [str(cap_dir)],
                "require_manifest": False,
                "async_capture": async_mode,
            },
            block_size=16,
        )
        kv_cfg, caches = allocate_kv_caches(
            vllm_cfg, groups, num_blocks=8, device="cpu"
        )
        worker = MongrelKVConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
        worker.register_kv_caches(caches)
        caches["model.layers.0.self_attn"][1] = torch.from_numpy(qsa_kv.copy())
        c_view, s_view = gdn_spec.split_states(caches["model.layers.1.linear_attn"])
        c_view[1].copy_(torch.from_numpy(gdn_conv))
        s_view[1].copy_(torch.from_numpy(gdn_ssm))

        task = MongrelKVCaptureTask(
            req_id="cap-mhsp-1",
            page_format="mhsp",
            start_token=0,
            n_tokens=n_tokens,
            block_ids_by_group=((1,), (1,)),
            output_path="page_v2.mhsp",
            write_manifest=True,
            kv_type="f16",
            recurrent_quant=HybridRecurrentQuant.INT8_G32.value,
            tmax=64,
            tok_hist=tok_hist,
            model_fingerprint=b"\x41" * 32,
            tokenizer_fingerprint=b"\x42" * 32,
            hidden=hdr.hidden,
            vocab=hdr.vocab,
            hc=hdr.hc,
            ple_conv_k=hdr.ple_conv_k,
            ple_ngram=hdr.ple_ngram,
            idx_hd=hdr.idx_hd,
            idx_kpool=hdr.idx_kpool,
            gdn_nk=hdr.gdn_nk,
            gdn_nv=hdr.gdn_nv,
            gdn_dk=hdr.gdn_dk,
            gdn_dv=hdr.gdn_dv,
            gdn_dconv=hdr.gdn_dconv,
        )
        worker.bind_connector_metadata(MongrelKVConnectorMetadata(captures=[task]))
        worker.wait_for_save()
        caches["model.layers.0.self_attn"][1].fill_(-777.0)
        c_view[1].fill_(-777.0)
        s_view[1].fill_(-777.0)
        worker.clear_connector_metadata()
        if async_mode:
            assert worker.wait_for_async_captures(timeout=10.0) is True
        worker.shutdown()
        return (cap_dir / "page_v2.mhsp").read_bytes()

    sync_mhsp = _run_mhsp_cap(mhsp_sync_dir, async_mode=False)
    async_mhsp = _run_mhsp_cap(mhsp_async_dir, async_mode=True)
    assert async_mhsp == sync_mhsp
    assert decode_any_page(async_mhsp).envelope.n_pos == n_tokens


def test_async_capture_backpressure_atomic_publish_and_inline_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify:
    1) wait_for_save() returns non-blocking while background write is gated.
    2) No partial target file is visible before atomic rename completes.
    3) Bounded backpressure strictly caps peak_inflight_tasks and
       peak_inflight_bytes under burst load.
    4) Oversized single snapshot drains and falls back inline without deadlock."""
    import threading
    import time

    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector import (
        MongrelKVCaptureTask,
    )

    cap_dir = tmp_path / "bp_caps"
    cap_dir.mkdir()
    n_tokens = 16
    syn_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=n_tokens, seed=413)
    one_snap_bytes = sum(k.nbytes + v.nbytes for k, v in syn_kv.values())

    vllm_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(cap_dir)],
            "allowed_capture_dirs": [str(cap_dir)],
            "require_manifest": False,
            "async_capture": True,
            "async_capture_workers": 2,
            "async_capture_max_inflight_tasks": 2,
            "async_capture_max_inflight_bytes": one_snap_bytes * 2,
        },
        block_size=16,
    )
    kv_cfg, caches = _make_bolt_hybrid_kv_cache_config(
        vllm_cfg, num_blocks=16, dtype=torch.float32
    )
    worker = MongrelKVConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(caches)
    for lid, (k_arr, v_arr) in syn_kv.items():
        cache = caches[f"model.layers.{lid}.self_attn.attn"]
        kv_cat = np.concatenate([k_arr, v_arr], axis=-1)
        cache[1] = torch.from_numpy(np.ascontiguousarray(kv_cat.transpose(1, 0, 2)))

    gate = threading.Event()
    started = threading.Event()
    orig_write = worker._write_confined_file_atomic

    def _gated_write(rel_path: str, payload: bytes) -> Path:
        started.set()
        gate.wait(timeout=5.0)
        return orig_write(rel_path, payload)

    monkeypatch.setattr(worker, "_write_confined_file_atomic", _gated_write)

    def _make_task(idx: int) -> MongrelKVCaptureTask:
        return MongrelKVCaptureTask(
            req_id=f"bp-{idx}",
            page_format="mkkv",
            start_token=0,
            n_tokens=n_tokens,
            block_ids_by_group=((1,), (1,)),
            output_path=f"bp_{idx}.mkkv",
            scope="fa_5_11_17_23",
            mkkv_version=1,
            mkkv_quant="bf16",
        )

    # First 2 submissions return immediately (non-blocking) while gated!
    t0 = time.monotonic()
    for i in range(2):
        worker.bind_connector_metadata(
            MongrelKVConnectorMetadata(captures=[_make_task(i)])
        )
        worker.wait_for_save()
        worker.clear_connector_metadata()
    assert (time.monotonic() - t0) < 1.0
    assert started.wait(timeout=2.0)
    # Atomic publish guarantee: neither final target file exists while gated!
    assert not (cap_dir / "bp_0.mkkv").exists()
    assert not (cap_dir / "bp_1.mkkv").exists()
    assert worker.stats()["async_capture"]["inflight_tasks"] == 2
    assert worker.stats()["async_capture"]["inflight_bytes"] == one_snap_bytes * 2

    # 3rd..5th submissions in a producer thread hit backpressure until gate opens.
    producer_done = threading.Event()

    def _submit_more() -> None:
        for i in range(2, 5):
            worker.bind_connector_metadata(
                MongrelKVConnectorMetadata(captures=[_make_task(i)])
            )
            worker.wait_for_save()
            worker.clear_connector_metadata()
        producer_done.set()

    prod = threading.Thread(target=_submit_more)
    prod.start()
    deadline = time.monotonic() + 5.0
    while (
        worker.stats()["async_capture"]["backpressure_waits"] < 1
        and time.monotonic() < deadline
    ):
        time.sleep(0.01)
    assert worker.stats()["async_capture"]["backpressure_waits"] >= 1
    assert not producer_done.is_set()
    # Release gate -> all 5 captures drain cleanly within strict caps!
    gate.set()
    prod.join(timeout=10.0)
    assert producer_done.is_set()
    assert worker.wait_for_async_captures(timeout=10.0) is True

    st = worker.stats()["async_capture"]
    assert st["completed"] == 5
    assert st["failed"] == 0
    assert st["inflight_tasks"] == 0
    assert st["inflight_bytes"] == 0
    assert st["peak_inflight_tasks"] <= 2
    assert st["peak_inflight_bytes"] <= one_snap_bytes * 2
    assert st["backpressure_waits"] >= 1
    for i in range(5):
        p = cap_dir / f"bp_{i}.mkkv"
        assert p.is_file()
        assert decode_mkkv(p.read_bytes()).n_tokens == n_tokens
    # Zero leftover temp files in capture directory.
    assert not [f for f in cap_dir.iterdir() if ".tmp." in f.name]
    worker.shutdown()

    # Tiny byte budget (< 1 snapshot) -> drains and runs inline fallback cleanly.
    vllm_cfg_tiny = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(cap_dir)],
            "allowed_capture_dirs": [str(cap_dir)],
            "require_manifest": False,
            "async_capture": True,
            "async_capture_max_inflight_bytes": 64,
        },
        block_size=16,
    )
    worker_tiny = MongrelKVConnector(vllm_cfg_tiny, KVConnectorRole.WORKER, kv_cfg)
    worker_tiny.register_kv_caches(caches)
    worker_tiny.bind_connector_metadata(
        MongrelKVConnectorMetadata(
            captures=[
                replace(_make_task(99), req_id="bp-inline", output_path="inline.mkkv")
            ]
        )
    )
    worker_tiny.wait_for_save()
    worker_tiny.clear_connector_metadata()
    assert worker_tiny.stats()["async_capture"]["sync_fallbacks"] == 1
    assert worker_tiny.stats()["async_capture"]["completed"] == 1
    assert (cap_dir / "inline.mkkv").is_file()
    worker_tiny.shutdown()


def test_async_capture_error_isolation_and_shutdown_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify:
    1) A background write error is isolated (does not crash live steps or
       sibling captures, leaves zero partial files, releases byte budget, and
       is recorded in get_capture_failure()).
    2) shutdown() drains pending background captures cleanly and is idempotent."""
    import time

    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector import (
        MongrelKVCaptureTask,
    )

    cap_dir = tmp_path / "err_caps"
    cap_dir.mkdir()
    n_tokens = 16
    syn_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=n_tokens, seed=414)

    vllm_cfg = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(cap_dir)],
            "allowed_capture_dirs": [str(cap_dir)],
            "require_manifest": False,
            "async_capture": True,
            "async_capture_workers": 2,
        },
        block_size=16,
    )
    kv_cfg, caches = _make_bolt_hybrid_kv_cache_config(
        vllm_cfg, num_blocks=16, dtype=torch.float32
    )
    worker = MongrelKVConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(caches)
    for lid, (k_arr, v_arr) in syn_kv.items():
        cache = caches[f"model.layers.{lid}.self_attn.attn"]
        kv_cat = np.concatenate([k_arr, v_arr], axis=-1)
        cache[1] = torch.from_numpy(np.ascontiguousarray(kv_cat.transpose(1, 0, 2)))

    orig_write = worker._write_confined_file_atomic

    def _flaky_write(rel_path: str, payload: bytes) -> Path:
        if rel_path == "fail_me.mkkv":
            raise OSError("simulated disk full")
        if rel_path == "slow_drain.mkkv":
            time.sleep(0.08)
        return orig_write(rel_path, payload)

    monkeypatch.setattr(worker, "_write_confined_file_atomic", _flaky_write)

    t_fail = MongrelKVCaptureTask(
        req_id="cap-fail",
        page_format="mkkv",
        start_token=0,
        n_tokens=n_tokens,
        block_ids_by_group=((1,), (1,)),
        output_path="fail_me.mkkv",
        scope="fa_5_11_17_23",
        mkkv_version=1,
        mkkv_quant="bf16",
    )
    t_ok = replace(t_fail, req_id="cap-ok", output_path="ok_page.mkkv")

    worker.bind_connector_metadata(MongrelKVConnectorMetadata(captures=[t_fail, t_ok]))
    worker.wait_for_save()
    worker.clear_connector_metadata()
    assert worker.wait_for_async_captures(timeout=10.0) is True

    assert not (cap_dir / "fail_me.mkkv").exists()
    assert (cap_dir / "ok_page.mkkv").is_file()
    assert worker.get_capture_failure("cap-fail") is not None
    assert "simulated disk full" in (worker.get_capture_failure("cap-fail") or "")
    assert worker.get_captured_result("cap-ok") is not None
    st = worker.stats()["async_capture"]
    assert st["failed"] == 1
    assert st["completed"] == 1
    assert st["inflight_tasks"] == 0
    assert st["inflight_bytes"] == 0

    # Submit a delayed capture and immediately call shutdown() -> MUST drain!
    t_drain = replace(t_fail, req_id="cap-drain", output_path="slow_drain.mkkv")
    worker.bind_connector_metadata(MongrelKVConnectorMetadata(captures=[t_drain]))
    worker.wait_for_save()
    worker.clear_connector_metadata()
    assert not (cap_dir / "slow_drain.mkkv").exists()
    worker.shutdown()
    assert (cap_dir / "slow_drain.mkkv").is_file()
    assert decode_mkkv((cap_dir / "slow_drain.mkkv").read_bytes()).n_tokens == n_tokens
    # Idempotent double shutdown
    worker.shutdown()
    # Zero leftover temp files
    assert not [f for f in cap_dir.iterdir() if ".tmp." in f.name]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP GPU")
def test_cuda_triton_stat_verified_and_async_capture_bit_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """GPU end-to-end test: verifies single-sync CUDA pinned-D2H async capture
    bit-exact parity against sync capture, followed by Triton INT8 dequant +
    scatter cold load and zero-disk-read stat-verified hydrated-first warm hit."""
    import time

    import vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector as conn_mod
    from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_connector import (
        MongrelKVCaptureTask,
    )

    cap_dir = tmp_path / "cuda_caps"
    cap_dir.mkdir()
    n_tokens = 32
    block_size = 16
    syn_kv = _make_bolt_synthetic_kv(scope="fa_5_11_17_23", n_tokens=n_tokens, seed=509)

    vllm_cfg_sync = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(cap_dir)],
            "allowed_capture_dirs": [str(cap_dir)],
            "require_manifest": False,
            "immutable_page_cache": False,
            "async_capture": False,
        },
        block_size=block_size,
    )
    kv_cfg, src_caches = _make_bolt_hybrid_kv_cache_config(
        vllm_cfg_sync, num_blocks=16, dtype=torch.bfloat16, device="cuda"
    )
    for lid, (k_arr, v_arr) in syn_kv.items():
        cache = src_caches[f"model.layers.{lid}.self_attn.attn"]
        kv_cat = np.concatenate([k_arr, v_arr], axis=-1)
        t_gpu = torch.from_numpy(kv_cat).to(device="cuda", dtype=torch.bfloat16)
        cache[1].copy_(t_gpu[:16].transpose(0, 1))
        cache[2].copy_(t_gpu[16:32].transpose(0, 1))
    torch.accelerator.synchronize()

    w_sync = MongrelKVConnector(vllm_cfg_sync, KVConnectorRole.WORKER, kv_cfg)
    w_sync.register_kv_caches(src_caches)
    t_sync = MongrelKVCaptureTask(
        req_id="cuda-sync",
        page_format="mkkv",
        start_token=0,
        n_tokens=n_tokens,
        block_ids_by_group=((1, 2), (1, 2)),
        output_path="cuda_sync.mkkv",
        scope="fa_5_11_17_23",
        mkkv_version=2,
        mkkv_quant="int8_g32",
    )
    w_sync.bind_connector_metadata(MongrelKVConnectorMetadata(captures=[t_sync]))
    w_sync.wait_for_save()
    w_sync.clear_connector_metadata()

    vllm_cfg_async = _make_hybrid_vllm_config(
        kv_connector_extra_config={
            "allowed_page_dirs": [str(cap_dir)],
            "allowed_capture_dirs": [str(cap_dir)],
            "require_manifest": False,
            "immutable_page_cache": False,
            "async_capture": True,
            "async_capture_workers": 2,
        },
        block_size=block_size,
    )
    w_async = MongrelKVConnector(vllm_cfg_async, KVConnectorRole.WORKER, kv_cfg)
    w_async.register_kv_caches(src_caches)
    t_async = replace(t_sync, req_id="cuda-async", output_path="cuda_async.mkkv")
    w_async.bind_connector_metadata(MongrelKVConnectorMetadata(captures=[t_async]))
    w_async.wait_for_save()
    w_async.clear_connector_metadata()
    assert w_async.wait_for_async_captures(timeout=15.0) is True
    w_async.shutdown()

    sync_bytes = (cap_dir / "cuda_sync.mkkv").read_bytes()
    async_bytes = (cap_dir / "cuda_async.mkkv").read_bytes()
    assert async_bytes == sync_bytes

    # Age past racy-clean window; test Triton cold load + stat-verified hit.
    time.sleep(0.06)
    page_path = cap_dir / "cuda_async.mkkv"
    sched = MongrelKVConnector(vllm_cfg_sync, KVConnectorRole.SCHEDULER, kv_cfg)
    _, dst_caches = _make_bolt_hybrid_kv_cache_config(
        vllm_cfg_sync, num_blocks=16, dtype=torch.bfloat16, device="cuda"
    )
    w_load = MongrelKVConnector(vllm_cfg_sync, KVConnectorRole.WORKER, kv_cfg)
    w_load.register_kv_caches(dst_caches)

    req1 = create_request(num_tokens=n_tokens + 8, max_tokens=1, block_size=block_size)
    req1.kv_transfer_params = {
        "tenant_id": "cuda-t",
        "mongrel_kv_page": str(page_path),
    }
    sched.on_new_request(req1)
    plan1 = sched._prepared_plans[req1.request_id]
    w_load._execute_load_task(
        MongrelKVLoadTask(
            req_id="cuda-load-1",
            start_token=0,
            num_tokens=n_tokens,
            block_ids_by_group=((1, 2), (1, 2)),
            pages=plan1.pages,
            loaded_group_ids=plan1.loaded_group_ids,
            tenant_id="cuda-t",
        )
    )
    torch.accelerator.synchronize()

    orig_bundle = conn_mod.read_confined_page_bundle
    orig_blob = conn_mod.read_confined_page_blob
    b_reads = 0
    f_reads = 0

    def _cb(*a, **kw):
        nonlocal b_reads
        b_reads += 1
        return orig_bundle(*a, **kw)

    def _cf(*a, **kw):
        nonlocal f_reads
        f_reads += 1
        return orig_blob(*a, **kw)

    monkeypatch.setattr(conn_mod, "read_confined_page_bundle", _cb)
    monkeypatch.setattr(conn_mod, "read_confined_page_blob", _cf)

    req2 = create_request(num_tokens=n_tokens + 8, max_tokens=1, block_size=block_size)
    req2.kv_transfer_params = {
        "tenant_id": "cuda-t",
        "mongrel_kv_page": str(page_path),
    }
    sched.on_new_request(req2)
    plan2 = sched._prepared_plans[req2.request_id]
    w_load._execute_load_task(
        MongrelKVLoadTask(
            req_id="cuda-load-2",
            start_token=0,
            num_tokens=n_tokens,
            block_ids_by_group=((3, 4), (3, 4)),
            pages=plan2.pages,
            loaded_group_ids=plan2.loaded_group_ids,
            tenant_id="cuda-t",
        )
    )
    torch.accelerator.synchronize()
    assert b_reads == 0
    assert f_reads == 0
    assert sched.stats()["scheduler_stat_path_cache"]["stat_hits"] == 1
    assert w_load.stats()["worker_stat_path_cache"]["stat_hits"] == 1
    assert w_load.stats()["worker_hydrated_cache"]["hits"] == 1
    for lid in syn_kv:
        c = dst_caches[f"model.layers.{lid}.self_attn.attn"]
        assert torch.equal(c[1], c[3])
        assert torch.equal(c[2], c[4])


def test_multi_connector_can_skip_mamba_prefill_checkpoints_delegation():
    """MultiConnector delegates can_skip_mamba_prefill_checkpoints to the
    chosen synchronous single child and fails closed on unmapped, rejected,
    async, offset-start, or multi-connector range-load plans."""
    from unittest.mock import MagicMock

    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVLoadRange
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        ConnectorLoad,
        MultiConnector,
        RequestLoadPlan,
    )

    def _child(*, skip: bool, rejected: bool = False) -> MagicMock:
        c = MagicMock()
        c.can_skip_mamba_prefill_checkpoints.return_value = skip
        c.is_request_rejected.return_value = rejected
        return c

    req = create_request(num_tokens=64, max_tokens=1, block_size=16)

    # 1) Standard first-hit mode
    mc = object.__new__(MultiConnector)
    c0 = _child(skip=True)
    c1 = _child(skip=False)
    mc._connectors = [c0, c1]
    mc._range_load = False
    mc._requests_to_connector = {}
    mc._load_plans = {}

    assert mc.can_skip_mamba_prefill_checkpoints(req) is False

    mc._requests_to_connector[req.request_id] = 0
    assert mc.can_skip_mamba_prefill_checkpoints(req) is True

    mc._requests_to_connector[req.request_id] = 1
    assert mc.can_skip_mamba_prefill_checkpoints(req) is False

    # Rejected by any child -> fail closed
    mc._requests_to_connector[req.request_id] = 0
    c1.is_request_rejected.return_value = True
    assert mc.can_skip_mamba_prefill_checkpoints(req) is False
    c1.is_request_rejected.return_value = False

    # 2) Range-load mode
    mc._range_load = True
    mc._load_plans = {}
    assert mc.can_skip_mamba_prefill_checkpoints(req) is False

    # Single sync assignment starting at token 0 -> delegates to child 0
    mc._load_plans[req.request_id] = RequestLoadPlan(
        assignments=(ConnectorLoad(0, KVLoadRange(0, 32), False),),
        is_async=False,
        fallback_index=0,
        load_modes=(False, False),
    )
    assert mc.can_skip_mamba_prefill_checkpoints(req) is True

    # Async plan -> fail closed
    mc._load_plans[req.request_id] = RequestLoadPlan(
        assignments=(ConnectorLoad(0, KVLoadRange(0, 32), False),),
        is_async=True,
        fallback_index=0,
        load_modes=(True, False),
    )
    assert mc.can_skip_mamba_prefill_checkpoints(req) is False

    # Non-zero start_token (partial local prefix) -> fail closed
    mc._load_plans[req.request_id] = RequestLoadPlan(
        assignments=(ConnectorLoad(0, KVLoadRange(16, 48), True),),
        is_async=False,
        fallback_index=0,
        load_modes=(False, False),
    )
    assert mc.can_skip_mamba_prefill_checkpoints(req) is False

    # Multi-connector split plan -> fail closed
    mc._load_plans[req.request_id] = RequestLoadPlan(
        assignments=(
            ConnectorLoad(0, KVLoadRange(0, 16), True),
            ConnectorLoad(1, KVLoadRange(16, 32), True),
        ),
        is_async=False,
        fallback_index=1,
        load_modes=(False, False),
    )
    assert mc.can_skip_mamba_prefill_checkpoints(req) is False
