# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Load offline attention configs without runtime benchmarking."""

import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from vllm.logger import init_logger

logger = init_logger(__name__)
_BUNDLED_DIR = Path(__file__).parent / "configs" / "unified_attention"
_override: dict | None = None


@dataclass(frozen=True)
class AttentionConfig:
    block_m: int
    tile_size: int
    num_warps: int | None = None
    num_stages: int | None = None
    grf_mode: str | None = None

    def launch_kwargs(self, backend: str) -> dict:
        options: dict[str, int | str | None] = {
            "num_warps": self.num_warps,
            "num_stages": self.num_stages,
        }
        if backend == "xpu":
            options["grf_mode"] = self.grf_mode
        return {name: value for name, value in options.items() if value is not None}


@dataclass(frozen=True)
class AttentionStaticKey:
    block_size: int
    head_size: int
    num_queries_per_kv: int
    use_td: bool
    use_softcap: bool
    sliding_window: int
    dtypes: tuple[str, ...]  # Q, K, V, output.

    def __post_init__(self):
        if (
            not isinstance(self.dtypes, (tuple, list))
            or len(self.dtypes) != 4
            or any(not isinstance(dtype, str) for dtype in self.dtypes)
        ):
            raise ValueError("Expected Q, K, V and output dtype names")
        object.__setattr__(self, "dtypes", tuple(self.dtypes))


@dataclass(frozen=True)
class AttentionDynamicKey:
    is_3d: bool
    q_len_bucket: int
    kv_len_bucket: int
    num_seqs: int
    query_work: int

    def regime(self) -> tuple:
        return (
            self.is_3d,
            self.q_len_bucket,
            self.kv_len_bucket,
        )


AttentionKey = tuple[AttentionStaticKey, AttentionDynamicKey]


def supports_profile_layout(q, k, v) -> bool:
    num_query_heads, head_size = q.shape[1:]
    num_kv_heads = k.shape[2]
    qkv_stride = ((num_query_heads + 2 * num_kv_heads) * head_size, head_size, 1)
    interleaved_stride = (
        v.shape[1] * num_kv_heads * 2 * head_size,
        num_kv_heads * 2 * head_size,
        2 * head_size,
        1,
    )
    return (q.is_contiguous() or q.stride() == qkv_stride) and (
        (k.is_contiguous() and v.is_contiguous())
        or k.stride() == v.stride() == interleaved_stride
    )


def make_attention_key(
    *,
    q,
    k,
    v,
    out,
    seqused_k,
    max_seqlen_q,
    max_seqlen_k,
    window_size,
    softcap,
    use_td=False,
    is_3d,
    **_unused,
) -> AttentionKey:
    """Derive the selection key from attention inputs without running a kernel."""
    num_seqs = len(seqused_k)
    sliding_window_val = 1 + window_size[0] if window_size[0] >= 0 else 0
    return (
        AttentionStaticKey(
            block_size=v.shape[1],
            head_size=q.shape[2],
            num_queries_per_kv=q.shape[1] // k.shape[2],
            use_td=use_td,
            use_softcap=softcap > 0,
            sliding_window=max(0, sliding_window_val),
            dtypes=tuple(
                str(tensor.dtype).removeprefix("torch.") for tensor in (q, k, v, out)
            ),
        ),
        AttentionDynamicKey(
            is_3d=is_3d,
            q_len_bucket=sum(max_seqlen_q > bound for bound in (1, 16, 512)),
            kv_len_bucket=sum(
                max_seqlen_k > bound for bound in (256, 1024, 4096, 8192)
            ),
            num_seqs=num_seqs,
            query_work=q.shape[0] * q.shape[1],
        ),
    )


def validate_config(
    config: AttentionConfig,
    static: AttentionStaticKey,
    backend: str,
) -> bool:
    """Check launch structure before benchmarking or applying a profile."""
    if static.num_queries_per_kv <= 0:
        return False
    if type(config.block_m) is not int or config.block_m not in (16, 32, 64, 128):
        return False
    if type(config.tile_size) is not int or config.tile_size not in (
        16,
        32,
        64,
        128,
        256,
    ):
        return False
    heads = static.num_queries_per_kv
    if config.block_m < heads:
        return False
    if config.num_warps is not None and (
        type(config.num_warps) is not int
        or config.num_warps not in (1, 2, 4, 8, 16, 32)
    ):
        return False
    if config.num_stages is not None and (
        type(config.num_stages) is not int or config.num_stages not in (1, 2, 3, 4)
    ):
        return False
    if config.grf_mode is not None and type(config.grf_mode) is not str:
        return False
    if backend != "xpu" and config.grf_mode not in (None, "default"):
        return False
    if static.use_td and (
        static.block_size < config.tile_size or static.block_size % config.tile_size
    ):
        return False
    return not static.dtypes[0].startswith("float8_") or config.tile_size >= 32


def is_tuning() -> bool:
    return _override is not None


@contextmanager
def override_config(config: AttentionConfig | None = None):
    """Capture a workload key and force a config; None selects the heuristic."""
    global _override
    previous = _override
    state = {"config": config, "key": None}
    _override = state
    try:
        yield state
    finally:
        _override = previous


def profile_filename(device_name: str, static_key: AttentionStaticKey) -> str:
    device = device_name.replace(" ", "_")
    dtype = hashlib.sha256(
        json.dumps(static_key.dtypes, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:8]
    return (
        f"H={static_key.head_size},G={static_key.num_queries_per_kv}"
        f",B={static_key.block_size},dev={device},dt={dtype}"
        f",td={int(static_key.use_td)}"
        f",sc={int(static_key.use_softcap)},w={static_key.sliding_window}.json"
    )


def parse_profile(
    data: dict, device_name: str, static_key: AttentionStaticKey, backend: str
) -> dict:
    if (
        data["device_name"] != device_name
        or AttentionStaticKey(**data["static_key"]) != static_key
    ):
        raise ValueError("profile device or static key mismatch")
    tables = {}
    for entry in data["entries"]:
        dynamic = AttentionDynamicKey(**entry["key"])
        if (
            dynamic.query_work <= 0
            or dynamic.num_seqs <= 0
            or dynamic.q_len_bucket not in range(4)
            or dynamic.kv_len_bucket not in range(5)
        ):
            raise ValueError("invalid dynamic key")
        config = (
            AttentionConfig(**entry["config"]) if entry["config"] is not None else None
        )
        if config is not None and not validate_config(config, static_key, backend):
            raise ValueError("invalid attention config")
        anchors = tables.setdefault(dynamic.regime(), {}).setdefault(
            dynamic.num_seqs, {}
        )
        if dynamic.query_work in anchors:
            raise ValueError("duplicate query-work point")
        anchors[dynamic.query_work] = config
    return tables


@lru_cache
def _load_profiles(
    backend: str, index: int, static_key: AttentionStaticKey, folder: str | None
):
    import torch

    device_name = getattr(torch, backend).get_device_name(index)
    filename = profile_filename(device_name, static_key)
    paths = [Path(folder) / filename] if folder else []
    paths.append(_BUNDLED_DIR / filename)
    profiles = []
    for path in paths:
        try:
            with path.open() as source:
                profiles.append(
                    parse_profile(json.load(source), device_name, static_key, backend)
                )
            logger.info_once("Loaded unified attention configs from %s", path)
        except FileNotFoundError:
            continue
        except (OSError, KeyError, TypeError, ValueError) as error:
            logger.warning("Ignoring attention profile %s: %s", path, error)
    return tuple(profiles)


def clear_profile_cache():
    """Reload config files after replacing offline profiles."""
    _load_profiles.cache_clear()


def resolve_config(
    key: AttentionKey,
    device,
    *,
    eligible: bool = True,
):
    if _override is not None:
        _override["key"] = key
        config = _override["config"]
        if config is not None and (
            not eligible or not validate_config(config, key[0], device.type)
        ):
            raise ValueError("Forced attention config is invalid for this workload")
        return config
    if not eligible or device.type != "xpu":
        return None
    return load_config(key, device, os.environ.get("VLLM_TUNED_CONFIG_FOLDER"))


def load_config(key: AttentionKey, device, folder: str | None = None):
    """Select a saved config; the tuner can call this for CUDA explicitly."""
    static, workload = key
    index = device.index
    if index is None:
        import torch

        index = getattr(torch, device.type).current_device()
    for tables in _load_profiles(device.type, index, static, folder):
        table = tables.get(workload.regime())
        if table is None:
            continue
        # TODO: Evaluate joint seq-count/query-work selection.
        num_seqs = min(table, key=lambda n: (abs(n - workload.num_seqs), n))
        choices = table[num_seqs]
        work = min(choices, key=lambda w: (abs(w - workload.query_work), w))
        return choices[work]
    return None
