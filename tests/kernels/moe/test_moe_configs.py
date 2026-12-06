# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Static validation for fused_moe tuned JSON config files (CPU-only)."""

from __future__ import annotations

import json
from pathlib import Path

import regex as re

CONFIGS_DIR = (
    Path(__file__).resolve().parents[3]
    / "vllm"
    / "model_executor"
    / "layers"
    / "fused_moe"
    / "configs"
)

# Matches filenames produced by get_config_file_name() in fused_moe.py
# (plus optional _down suffix) and try_get_optimal_config() in
# fused_flydsl_moe.py (,backend=flydsl).
_FILENAME_RE = re.compile(
    r"^E=(?P<E>\d+),N=(?P<N>\d+),device_name=(?P<device>[^,\s]+?)"
    r"(?:,dtype=(?P<dtype>[^,\s]+?))?"
    r"(?:,block_shape=\[(?P<bn>\d+),(?P<bk>\d+)\])?"
    r"(?:,backend=(?P<backend>[^,\s]+?))?"
    r"(?P<down>_down)?\.json$"
)

# Valid dtype selectors produced by _get_config_dtype_str() in config.py
# (plus int8_w8a8 used by existing INT8 W8A8 tuned tables and nvfp4_emulation
# used by experts/nvfp4_emulation_moe.py).
_VALID_DTYPES = frozenset(
    {
        "fp8_w8a8",
        "fp8_w8a16",
        "int8_w8a8",
        "int8_w8a16",
        "int4_w4a16",
        "float32",
        "nvfp4_emulation",
    }
)
_VALID_BACKENDS = frozenset({"flydsl"})

# Tracked in open PR #67701; remove once renamed to include dtype=fp8_w8a8.
_LEGACY_BLOCK_SHAPE_WITHOUT_DTYPE = frozenset(
    {"E=256,N=1024,device_name=AMD_Instinct_MI325X,block_shape=[128,128].json"}
)

_METADATA_KEYS = frozenset({"triton_version"})
_CONFLICT_MARKERS = ("<<<<<<<", "=======", ">>>>>>>")
_BLOCK_SIZE_FIELDS = ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K")
_POSITIVE_INT_FIELDS = ("GROUP_SIZE_M", "num_warps", "num_stages")


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _parse_json_with_dup_check(raw: str) -> tuple[object, list[str]]:
    dup_keys: list[str] = []

    def _hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
        out: dict[str, object] = {}
        for k, v in pairs:
            if k in out:
                dup_keys.append(k)
            out[k] = v
        return out

    return json.loads(raw, object_pairs_hook=_hook), dup_keys


def _iter_config_jsons() -> list[Path]:
    paths = sorted(CONFIGS_DIR.glob("*.json"))
    assert paths, f"No fused_moe config JSON files found under {CONFIGS_DIR}"
    return paths


def test_fused_moe_config_filenames_match_runtime_lookup():
    """Every JSON filename must match the runtime lookup grammar so tuned
    configs are never silently unreachable."""
    errors: list[str] = []
    for path in _iter_config_jsons():
        name = path.name
        match = _FILENAME_RE.match(name)
        if match is None:
            errors.append(f"{name}: does not match runtime filename format")
            continue

        e_val = int(match.group("E"))
        n_val = int(match.group("N"))
        if e_val <= 0 or n_val <= 0:
            errors.append(f"{name}: E and N must be positive integers")

        device = match.group("device")
        if "H200" in device.split("_") and device != "NVIDIA_H200":
            errors.append(
                f"{name}: device_name={device!r} is unreachable "
                "(get_config_file_name normalizes H200 devices to 'NVIDIA_H200')"
            )

        dtype = match.group("dtype")
        if dtype is not None and dtype not in _VALID_DTYPES:
            errors.append(
                f"{name}: invalid dtype={dtype!r} "
                f"(expected one of {sorted(_VALID_DTYPES)} or omit for bf16/fp16)"
            )

        backend = match.group("backend")
        if backend is not None and backend not in _VALID_BACKENDS:
            errors.append(
                f"{name}: invalid backend={backend!r} "
                f"(expected one of {sorted(_VALID_BACKENDS)})"
            )

        bn = match.group("bn")
        bk = match.group("bk")
        if bn is not None:
            if int(bn) <= 0 or int(bk) <= 0:
                errors.append(
                    f"{name}: block_shape=[{bn},{bk}] must use positive integers"
                )
            if dtype is None and name not in _LEGACY_BLOCK_SHAPE_WITHOUT_DTYPE:
                errors.append(
                    f"{name}: block_shape requires a quantized dtype selector"
                )

    assert not errors, "Invalid fused_moe config filenames:\n" + "\n".join(errors)


def test_fused_moe_configs_valid_json_and_schema():
    """Every config JSON must parse cleanly without duplicate keys or git
    conflict markers, and contain valid positive-integer batch size entries."""
    errors: list[str] = []
    for path in _iter_config_jsons():
        name = path.name
        raw = path.read_text(encoding="utf-8")
        for marker in _CONFLICT_MARKERS:
            if marker in raw:
                errors.append(f"{name}: contains git conflict marker {marker!r}")

        try:
            data, dup_keys = _parse_json_with_dup_check(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"{name}: invalid JSON ({exc})")
            continue

        if dup_keys:
            errors.append(f"{name}: duplicate JSON keys: {dup_keys[:5]}")

        if not isinstance(data, dict) or not data:
            errors.append(f"{name}: top-level JSON must be a non-empty object")
            continue

        batch_entries = {k: v for k, v in data.items() if k not in _METADATA_KEYS}
        if not batch_entries:
            errors.append(f"{name}: contains no batch-size tuning entries")
            continue

        for bs_key, cfg in batch_entries.items():
            if not bs_key.isdigit() or int(bs_key) <= 0:
                errors.append(
                    f"{name}: batch-size key {bs_key!r} must be a positive integer"
                )
                continue
            if not isinstance(cfg, dict) or not cfg:
                errors.append(f"{name}[{bs_key}]: entry must be a non-empty object")
                continue

            for field in _BLOCK_SIZE_FIELDS:
                if field in cfg:
                    val = cfg[field]
                    if (
                        not isinstance(val, int)
                        or isinstance(val, bool)
                        or not _is_power_of_two(val)
                    ):
                        errors.append(
                            f"{name}[{bs_key}].{field}={val!r} must be a power of 2"
                        )

            for field in _POSITIVE_INT_FIELDS:
                if field in cfg:
                    val = cfg[field]
                    if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
                        errors.append(
                            f"{name}[{bs_key}].{field}={val!r} must be a positive int"
                        )

            if (
                "num_warps" in cfg
                and isinstance(cfg["num_warps"], int)
                and not isinstance(cfg["num_warps"], bool)
                and not _is_power_of_two(cfg["num_warps"])
            ):
                errors.append(
                    f"{name}[{bs_key}].num_warps={cfg['num_warps']!r} "
                    "must be a power of 2"
                )

    assert not errors, "Invalid fused_moe config contents:\n" + "\n".join(errors)
