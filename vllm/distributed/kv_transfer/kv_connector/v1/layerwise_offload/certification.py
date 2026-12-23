# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fail-closed execution-path certification for LayerwiseOffloadConnector."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import regex as re

from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled
from vllm.config import CUDAGraphMode, get_layers_from_vllm_config
from vllm.model_executor.layers.attention.attention import Attention
from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.platforms import current_platform

from .config import (
    is_cpu_attn_backend,
    is_rocm_shuffle_kv_enabled,
    validate_common_vllm_config,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_UNIT_INDEX_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)(?:\.|$)")


def extract_decoder_unit_key(layer_name: str, fallback_idx: int = 0) -> tuple[int, int]:
    """Extract `(decoder_unit_idx, sub_stage)` in forward execution order."""
    m = _UNIT_INDEX_RE.search(layer_name)
    unit_idx = int(m.group(1)) if m is not None else fallback_idx
    if ".indexer" in layer_name or layer_name.endswith(".k_cache"):
        return (unit_idx, 0)
    if "summary" in layer_name or "tail" in layer_name:
        return (unit_idx, 2)
    return (unit_idx, 1)


def _check_layer_kv_layout(
    layer_name: str, backend: Any, impl: Any = None
) -> str | None:
    b_cls = backend if isinstance(backend, type) else type(backend)
    mro_names = {c.__name__ for c in getattr(b_cls, "__mro__", ())} | (
        {c.__name__ for c in type(impl).__mro__} if impl is not None else set()
    )
    get_name = getattr(backend, "get_name", None)
    b_name = str(get_name()).upper() if callable(get_name) else ""
    if (
        is_cpu_attn_backend(backend)
        or "CPU_ATTN" in b_name
        or "CPUAttentionBackend" in mro_names
        or "CPUAttentionBackendImpl" in mro_names
    ):
        return f"{layer_name} uses unsupported CPU_ATTN layout"
    supports_kv = getattr(backend, "supports_kv_connector", None)
    if callable(supports_kv) and supports_kv() is False:
        return f"{layer_name} backend sets supports_kv_connector()=False"
    if bool(getattr(impl, "_shuffle_kv_layout", False)) or (
        any("Aiter" in n for n in mro_names)
        and (
            not bool(getattr(backend, "supports_kv_cache_update_bypass", True))
            or is_rocm_shuffle_kv_enabled()
        )
    ):
        return f"{layer_name} uses incompatible ROCm AITER shuffled KV layout"
    if bool(getattr(impl, "_soa_store", False)):
        return f"{layer_name} uses incompatible SoA block layout"
    return None


def is_layer_dense_certified(layer_name: str, mod: Any) -> tuple[bool, str]:
    """Check whether `mod` is certified for split pre-write/post-write KV hooks."""
    if isinstance(mod, MambaBase):
        return True, "gpu_resident_mamba"
    mod_cls = type(mod)
    explicit = bool(mod_cls.__dict__.get("_layerwise_dense_certified_cls_", False))

    if isinstance(mod, Attention):
        if not (explicit or mod_cls.forward is Attention.forward):
            return False, f"{layer_name} ({mod_cls.__qualname__}) overrides forward"
        if getattr(mod, "kv_cache_update_bypass", False):
            return False, f"{layer_name} sets kv_cache_update_bypass=True"
        backend = getattr(mod, "attn_backend", None)
        if err := _check_layer_kv_layout(
            layer_name, backend, getattr(mod, "impl", None)
        ):
            return False, err
        if getattr(mod, "kv_sharing_target_layer_name", None) is None:
            if getattr(backend, "forward_includes_kv_cache_update", False):
                return False, f"{layer_name} sets forward_includes_kv_cache_update=True"
        elif getattr(mod, "writes_shared_kv_cache", False):
            return False, f"{layer_name} sets writes_shared_kv_cache=True"
        return True, "certified_attention"

    if isinstance(mod, MLAAttention):
        if not (explicit or mod_cls.forward is MLAAttention.forward):
            return False, f"{layer_name} ({mod_cls.__qualname__}) overrides forward"
        if (
            mod_cls.__module__.startswith("vllm.models.deepseek_v32")
            and not current_platform.is_cuda()
        ):
            return False, f"{layer_name} ({mod_cls.__qualname__}) requires CUDA"
        if getattr(mod, "hisparse_cache", None) is not None:
            return False, f"{layer_name} uses HiSparse cache"
        if err := _check_layer_kv_layout(
            layer_name, getattr(mod, "attn_backend", None), getattr(mod, "impl", None)
        ):
            return False, err
        if getattr(mod, "kv_sharing_target_layer_name", None) and getattr(
            mod, "writes_shared_kv_cache", False
        ):
            return False, f"{layer_name} sets writes_shared_kv_cache=True"
        indexer = getattr(mod, "indexer", None)
        indexer_op = getattr(indexer, "indexer_op", None) if indexer else None
        if indexer_op is not None and (
            getattr(indexer_op, "skip_k_cache_insert", False)
            or getattr(indexer_op, "use_fp4_cache", False)
        ):
            return False, f"{layer_name} indexer_op bypasses hooked KV insert"
        if indexer is not None:
            idx_cls = type(indexer)
            idx_ok = bool(
                idx_cls.__dict__.get("_layerwise_dense_certified_cls_", False)
            ) and (
                not idx_cls.__module__.startswith("vllm.models.deepseek_v32")
                or current_platform.is_cuda()
            )
            builtin = (
                idx_cls.__name__ == "Indexer"
                and idx_cls.__module__ == "vllm.model_executor.models.deepseek_v2"
                and indexer_op is not None
                and current_platform.is_cuda()
            )
            if not (idx_ok or builtin):
                return (
                    False,
                    f"{layer_name} indexer ({idx_cls.__qualname__}) uncertified",
                )
        return True, "certified_mla_attention"

    if (
        mod_cls.__name__ == "DeepseekV32IndexerCache"
        and mod_cls.__module__ == "vllm.model_executor.models.deepseek_v2"
    ):
        if not (explicit or current_platform.is_cuda()):
            return False, f"{layer_name} DeepseekV32IndexerCache requires CUDA"
        return True, "certified_deepseek_v32_indexer_cache"

    if explicit:
        if getattr(mod, "hisparse_cache", None) is not None:
            return False, f"{layer_name} uses HiSparse cache"
        if err := _check_layer_kv_layout(
            layer_name, getattr(mod, "attn_backend", None), getattr(mod, "impl", None)
        ):
            return False, err
        return True, "explicit_certified_layer"

    return False, f"{layer_name} ({mod_cls.__qualname__}) is not certified"


def certify_dense_layerwise_execution(
    vllm_config: VllmConfig,
    attn_layers: Mapping[str, Any] | None = None,
) -> None:
    """Fail-fast startup certification for dense layerwise KV lifecycle."""
    validate_common_vllm_config(vllm_config)
    if attn_layers is None:
        attn_layers = get_layers_from_vllm_config(
            vllm_config, cast(type[Any], AttentionLayerBase)
        )

    comp_cfg = getattr(vllm_config, "compilation_config", None)
    if comp_cfg is not None:
        pass_cfg = getattr(comp_cfg, "pass_config", None)
        if pass_cfg is not None and any(
            getattr(pass_cfg, f, False)
            for f in (
                "fuse_rope_kvcache",
                "fuse_qk_norm_rope_kvcache",
                "fuse_rope_kvcache_cat_mla",
                "fuse_attn_quant",
            )
        ):
            raise ValueError("Fused rope/kvcache/quant passes are incompatible.")
        cg_mode = getattr(comp_cfg, "cudagraph_mode", CUDAGraphMode.NONE)
        if cg_mode != CUDAGraphMode.NONE:
            breakable_on = is_breakable_cudagraph_enabled(comp_cfg)
            breakable_ok = bool(attn_layers) and all(
                isinstance(m, MambaBase)
                or bool(
                    type(m).__dict__.get(
                        "_layerwise_breakable_cg_certified_cls_", False
                    )
                )
                or (
                    type(m).__name__ == "DeepseekV32IndexerCache"
                    and type(m).__module__ == "vllm.model_executor.models.deepseek_v2"
                    and current_platform.is_cuda()
                )
                for m in attn_layers.values()
            )
            if cg_mode != CUDAGraphMode.PIECEWISE or (
                breakable_on and not breakable_ok
            ):
                raise ValueError(f"Requires PIECEWISE CUDA graphs, got {cg_mode}.")
            if getattr(comp_cfg, "use_inductor_graph_partition", False):
                raise ValueError("use_inductor_graph_partition=True is incompatible.")
            raw_ops = getattr(comp_cfg, "splitting_ops", None)
            if raw_ops is not None and not breakable_on:
                req_ops: set[str] = set()
                for mod in attn_layers.values():
                    if bool(
                        type(mod).__dict__.get(
                            "_layerwise_breakable_cg_certified_cls_", False
                        )
                    ):
                        if getattr(mod, "indexer", None) is not None:
                            req_ops.add("vllm::sparse_attn_indexer")
                    elif isinstance(mod, Attention):
                        req_ops |= {
                            "vllm::unified_kv_cache_update",
                            "vllm::unified_attention_with_output",
                        }
                    elif isinstance(mod, MLAAttention):
                        req_ops |= {
                            "vllm::unified_mla_kv_cache_update",
                            "vllm::unified_mla_attention_with_output",
                        }
                        if getattr(mod, "indexer", None) is not None:
                            req_ops.add("vllm::sparse_attn_indexer")
                    elif type(mod).__name__ == "DeepseekV32IndexerCache":
                        req_ops.add("vllm::sparse_attn_indexer")
                if not attn_layers:
                    req_ops |= {
                        "vllm::unified_kv_cache_update",
                        "vllm::unified_mla_kv_cache_update",
                        "vllm::unified_attention_with_output",
                        "vllm::unified_mla_attention_with_output",
                        "vllm::sparse_attn_indexer",
                    }
                if missing := sorted(req_ops - set(raw_ops)):
                    raise ValueError(f"Missing PIECEWISE splitting_ops: {missing}.")

    failures = [
        reason
        for name, mod in attn_layers.items()
        if not (res := is_layer_dense_certified(name, mod))[0] and (reason := res[1])
    ]
    if failures:
        raise ValueError("Uncertified model layers: " + "; ".join(failures[:6]))
