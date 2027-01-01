# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight cache fingerprinting (`WeightCacheKey` and per-config sub-keys)."""

import glob
import json
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, is_dataclass
from typing import TYPE_CHECKING, Any

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

import vllm.version
from vllm.config.utils import normalize_value
from vllm.preload.utils import get_engine_dp_placement
from vllm.utils.hashing import safe_hash

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig


def _hash_quant_config(quant_config: Any, runtime_quant_config: Any = None) -> str:
    if hasattr(quant_config, "to_dict"):
        quant_config = quant_config.to_dict()
    payload = json.dumps(
        {
            "checkpoint": quant_config,
            "runtime": normalize_value(runtime_quant_config),
        },
        sort_keys=True,
        default=str,
    )
    return safe_hash(payload.encode(), usedforsecurity=False).hexdigest()


def hash_rope_parameters(model_config: "ModelConfig") -> str:
    """Fingerprint the text RoPE parameters used to construct cached buffers."""

    def normalize_numbers(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: normalize_numbers(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [normalize_numbers(item) for item in value]
        # JSON distinguishes 10000 from 10000.0, but RoPE does not.
        return int(value) if isinstance(value, float) and value.is_integer() else value

    text_config = model_config.hf_text_config
    parameters = {
        "rope_parameters": getattr(text_config, "rope_parameters", None),
        "max_position_embeddings": getattr(
            text_config, "max_position_embeddings", None
        ),
    }
    payload = json.dumps(normalize_numbers(parameters), sort_keys=True)
    return safe_hash(payload.encode(), usedforsecurity=False).hexdigest()


_TENSOR_HEAD_BYTES = 1024
# Bounded concurrency for the sampled reads. On NFS each pread costs one RPC
# RTT, so sequential sampling of a K3-scale checkpoint (~70k tensors) would
# take over a minute at 1 ms RTT; 32 in-flight reads keep that at a few
# seconds without hammering the server.
_FINGERPRINT_READ_WORKERS = 32


def _mix_safetensors_fingerprint(
    path: str, hasher: Any, pool: ThreadPoolExecutor
) -> None:
    """Mix one shard's layout and sampled weight bytes into `hasher`.

    The header carries tensor names, dtypes, shapes and offsets but no weight
    values, so hashing it alone gives a base model and its fine-tune the same
    key (#59647). Sampling the head of every tensor's data region catches
    value-only changes within that region at the cost of one small read per
    tensor, and stays stable for byte-identical copies in different
    directories. The reads go through `pool` but are mixed in sorted-name
    order, so the digest is identical to sequential sampling.
    """
    hasher.update(str(os.path.getsize(path)).encode())
    with open(path, "rb") as f:
        size_bytes = f.read(8)
        (header_len,) = struct.unpack("<Q", size_bytes)
        header = f.read(header_len)
        hasher.update(size_bytes)
        hasher.update(header)
        try:
            entries = json.loads(header)
        except json.JSONDecodeError:
            return
        data_start = 8 + header_len
        plan = []
        for name in sorted(entries):
            offsets = entries[name].get("data_offsets")
            if not offsets:
                continue
            plan.append(
                (
                    data_start + offsets[0],
                    min(_TENSOR_HEAD_BYTES, offsets[1] - offsets[0]),
                )
            )
        fd = f.fileno()
        samples = pool.map(lambda spec: os.pread(fd, spec[1], spec[0]), plan)
        for sample in samples:
            hasher.update(sample)


def hash_checkpoint(model: str) -> str | None:
    """Fingerprint checkpoint content from local safetensors files.

    Hashes each shard's metadata plus sampled tensor bytes so a daemon and an
    engine pointing at identical weights in different directories produce the
    same key, while a difference within any tensor's sampled head produces a
    different key.
    Returns None when local safetensors files can't be located (e.g. an
    undownloaded Hugging Face repo id), leaving the caller to fall back to the
    model path.
    """
    if not os.path.isdir(model):
        return None
    files = glob.glob(os.path.join(model, "*.safetensors"))
    if os.path.isfile(os.path.join(model, SAFE_WEIGHTS_INDEX_NAME)):
        from vllm.model_executor.model_loader.weight_utils import (
            filter_duplicate_safetensors_files,
        )

        files = filter_duplicate_safetensors_files(
            files, model, SAFE_WEIGHTS_INDEX_NAME
        )
    if not files:
        return None
    hasher = safe_hash(b"", usedforsecurity=False)
    with ThreadPoolExecutor(max_workers=_FINGERPRINT_READ_WORKERS) as pool:
        for path in sorted(files, key=os.path.basename):
            hasher.update(os.path.basename(path).encode())
            _mix_safetensors_fingerprint(path, hasher, pool)
    return hasher.hexdigest()


def resolve_checkpoint(model_config: "ModelConfig") -> str:
    """Identify a checkpoint by its safetensors content hash or fallback path."""
    path = getattr(model_config, "model_weights", None) or model_config.model
    return hash_checkpoint(path) or path


@dataclass(frozen=True, slots=True, config=ConfigDict(extra="forbid"))
class ModelKey:
    checkpoint: str
    arch: str
    revision: str | None
    dtype: str
    quantization: str | None
    quant_config_hash: str
    rope_parameters_hash: str
    is_draft: bool = False
    language_model_only: bool = False
    mm_encoder_only: bool = False
    mm_disabled_modalities: tuple[str, ...] = ()

    @classmethod
    def from_config(
        cls, model_config: "ModelConfig", *, is_draft: bool = False
    ) -> "ModelKey":
        hf_config = model_config.hf_config
        mm_config = model_config.multimodal_config
        mm_limits = mm_config.limit_per_prompt if mm_config else {}
        return cls(
            checkpoint=resolve_checkpoint(model_config),
            arch=",".join(getattr(hf_config, "architectures", None) or []),
            revision=model_config.revision,
            dtype=str(model_config.dtype),
            quantization=model_config.quantization,
            quant_config_hash=_hash_quant_config(
                quant_config=getattr(hf_config, "quantization_config", None),
                runtime_quant_config=model_config.quantization_config,
            ),
            rope_parameters_hash=hash_rope_parameters(model_config),
            is_draft=is_draft,
            language_model_only=bool(mm_config and mm_config.language_model_only),
            mm_encoder_only=bool(mm_config and mm_config.mm_encoder_only),
            mm_disabled_modalities=tuple(
                sorted(m for m, opts in mm_limits.items() if opts.count == 0)
            ),
        )


@dataclass(frozen=True, slots=True, config=ConfigDict(extra="forbid"))
class ParallelKey:
    tp_size: int
    tp_rank: int
    pp_size: int = 1
    pp_rank: int = 0
    dp_size: int = 1
    dp_rank: int = 0
    enable_expert_parallel: bool = False
    expert_placement_strategy: str = "linear"

    @classmethod
    def from_config(
        cls, vllm_config: "VllmConfig", *, is_draft: bool = False
    ) -> "ParallelKey":
        parallel_config = vllm_config.parallel_config
        tp_size = parallel_config.tensor_parallel_size
        rank = parallel_config.rank
        dp_size, dp_rank = get_engine_dp_placement(
            vllm_config, parallel_config.data_parallel_rank
        )
        return cls(
            tp_size=tp_size,
            tp_rank=rank % tp_size,
            pp_size=1 if is_draft else parallel_config.pipeline_parallel_size,
            pp_rank=0 if is_draft else rank // tp_size,
            dp_size=dp_size,
            dp_rank=dp_rank,
            enable_expert_parallel=parallel_config.enable_expert_parallel,
            expert_placement_strategy=parallel_config.expert_placement_strategy,
        )


@dataclass(frozen=True, slots=True, config=ConfigDict(extra="forbid"))
class CacheKey:
    kv_cache_dtype: str
    kv_cache_dtype_skip_layers: tuple[str, ...]
    kv_cache_dtype_per_layer: tuple[tuple[int, str], ...] = ()
    sliding_window_cache_dtype: str | None = None
    indexer_kv_dtype: str = "auto"

    @classmethod
    def from_config(cls, vllm_config: "VllmConfig") -> "CacheKey":
        cache_config = vllm_config.cache_config
        attention_config = vllm_config.attention_config
        return cls(
            kv_cache_dtype=cache_config.cache_dtype,
            kv_cache_dtype_skip_layers=tuple(
                sorted(set(cache_config.kv_cache_dtype_skip_layers))
            ),
            kv_cache_dtype_per_layer=tuple(
                sorted(cache_config.resolved_kv_cache_dtype_per_layer.items())
            ),
            sliding_window_cache_dtype=cache_config.sliding_window_cache_dtype,
            indexer_kv_dtype=(
                attention_config.indexer_kv_dtype
                if attention_config is not None
                else "auto"
            ),
        )


@dataclass(frozen=True, slots=True, config=ConfigDict(extra="forbid"))
class KernelKey:
    """Kernel backends pick the processed weight layout (e.g. shuffled or
    repacked), so weights processed for one backend are wrong for another."""

    moe_backend: str = "auto"
    linear_backend: str = "auto"
    linear_backend_per_quant: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_config(cls, vllm_config: "VllmConfig") -> "KernelKey":
        kernel_config = vllm_config.kernel_config
        if kernel_config is None:
            return cls()
        return cls(
            moe_backend=kernel_config.moe_backend,
            linear_backend=kernel_config.linear_backend,
            linear_backend_per_quant=tuple(
                sorted((kernel_config.linear_backend_per_quant or {}).items())
            ),
        )


@dataclass(frozen=True, slots=True, config=ConfigDict(extra="forbid"))
class EngramKey:
    cpu_offload: bool = False
    dp_shared_memory: bool = False
    embedding_across_dp: bool = False

    @classmethod
    def from_config(cls, vllm_config: "VllmConfig") -> "EngramKey":
        engram_config = vllm_config.engram_config
        if engram_config is None:
            return cls()
        return cls(
            cpu_offload=bool(engram_config.cpu_offload),
            dp_shared_memory=bool(engram_config.dp_shared_memory),
            embedding_across_dp=bool(engram_config.embedding_across_dp),
        )


@dataclass(frozen=True, slots=True, config=ConfigDict(extra="forbid"))
class WeightCacheKey:
    """Fingerprint of the cached weights, grouped by owning config.

    Any mismatch between the daemon's and the engine's fingerprint means the
    cached weights cannot be reused and the engine must load from disk.
    """

    vllm_version: str
    model: ModelKey
    parallel: ParallelKey
    cache: CacheKey
    kernel: KernelKey
    engram: EngramKey

    @classmethod
    def from_vllm_config(
        cls,
        vllm_config: "VllmConfig",
        model_config: "ModelConfig | None" = None,
        *,
        is_draft: bool = False,
    ) -> "WeightCacheKey":
        """Build the fingerprint for this rank's shard from `vllm_config`.

        Must be called before weight loading: process_weights_after_loading
        may mutate hf_config.quantization_config, which would change the hash.
        """
        target_model_config = model_config or vllm_config.model_config
        return cls(
            vllm_version=vllm.version.__version__,
            model=ModelKey.from_config(target_model_config, is_draft=is_draft),
            parallel=ParallelKey.from_config(vllm_config, is_draft=is_draft),
            cache=CacheKey.from_config(vllm_config),
            kernel=KernelKey.from_config(vllm_config),
            engram=EngramKey.from_config(vllm_config),
        )

    def mismatched_fields(self, other: "WeightCacheKey") -> list[str]:
        mismatched: list[str] = []
        for f in fields(self):
            a, b = getattr(self, f.name), getattr(other, f.name)
            if a == b:
                continue
            if type(a) is type(b) and is_dataclass(a) and not isinstance(a, type):
                mismatched.extend(
                    f"{f.name}.{sub.name}"
                    for sub in fields(a)
                    if getattr(a, sub.name) != getattr(b, sub.name)
                )
            else:
                mismatched.append(f.name)
        return mismatched
