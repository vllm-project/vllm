# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the FlashInfer XQA NVFP4 32-bit KV pool overflow guard."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm.v1.attention.backends import flashinfer as fi_backend
from vllm.v1.worker.gpu.model_runner import GPUModelRunner


def test_xqa_nvfp4_max_safe_blocks_matches_32gib_limit() -> None:
    # 256 KiB block, head_size=128 -> 8-byte scale head -> stride_page=32768
    # -> 2^32 // 32768 == 131,072 blocks (32 GiB).
    assert fi_backend.xqa_nvfp4_max_safe_blocks(256 * 1024, 128) == 131_072
    assert fi_backend.xqa_nvfp4_max_safe_blocks(256 * 1024, 64) == 65_536
    assert fi_backend.xqa_nvfp4_max_safe_blocks(256 * 1024, 256) == 262_144
    # Non-power-of-two block stride: 240 KiB (e.g. 40-layer pool), head_size=128
    # -> stride_page=30720 -> 2^32 // 30720 == 139,810 blocks.
    assert fi_backend.xqa_nvfp4_max_safe_blocks(240 * 1024, 128) == 139_810
    assert 139_810 * 240 * 1024 <= 32 * 1024**3


@pytest.mark.parametrize(
    ("block_stride_bytes", "head_size"),
    [
        (0, 128),
        (-1, 128),
        (256 * 1024, 0),
        (256 * 1024, 15),
        (4, 128),
    ],
)
def test_xqa_nvfp4_max_safe_blocks_invalid_inputs(
    block_stride_bytes: int, head_size: int
) -> None:
    assert fi_backend.xqa_nvfp4_max_safe_blocks(block_stride_bytes, head_size) is None
    assert (
        fi_backend.warn_if_xqa_nvfp4_kv_pool_overflows_32bit(
            200_000, block_stride_bytes, head_size
        )
        is False
    )


def test_warn_if_xqa_nvfp4_kv_pool_overflows_32bit(monkeypatch) -> None:
    warnings: list[tuple[str, tuple[object, ...]]] = []

    def _capture(msg: str, *args: object) -> None:
        warnings.append((msg, args))

    monkeypatch.setattr(fi_backend.logger, "warning_once", _capture)

    block_bytes = 256 * 1024
    # Exactly at the 32 GiB boundary: no overflow, no warning.
    assert (
        fi_backend.warn_if_xqa_nvfp4_kv_pool_overflows_32bit(131_072, block_bytes, 128)
        is False
    )
    assert warnings == []

    # One block past 32 GiB: warns with the exact safe memory cap.
    assert (
        fi_backend.warn_if_xqa_nvfp4_kv_pool_overflows_32bit(131_073, block_bytes, 128)
        is True
    )
    assert len(warnings) == 1
    msg, args = warnings[0]
    rendered = msg % args
    assert "131073 blocks" in rendered
    assert "131072 blocks" in rendered
    assert "--kv-cache-memory-bytes 34359738368" in rendered
    assert "vllm#77946" in rendered
    assert "flashinfer#11310" in rendered

    # Non-power-of-two 240 KiB block stride: 139,810 safe, 139,811 warns.
    warnings.clear()
    stride_240k = 240 * 1024
    assert (
        fi_backend.warn_if_xqa_nvfp4_kv_pool_overflows_32bit(139_810, stride_240k, 128)
        is False
    )
    assert warnings == []
    assert (
        fi_backend.warn_if_xqa_nvfp4_kv_pool_overflows_32bit(139_811, stride_240k, 128)
        is True
    )
    assert len(warnings) == 1
    rendered_240k = warnings[0][0] % warnings[0][1]
    assert "--kv-cache-memory-bytes 34359705600" in rendered_240k

    # 48 GiB pool also triggers.
    assert (
        fi_backend.warn_if_xqa_nvfp4_kv_pool_overflows_32bit(196_608, block_bytes, 128)
        is True
    )


def test_model_runner_warn_hook_checks_xqa_nvfp4_and_speculator_groups(
    monkeypatch,
) -> None:
    calls: list[tuple[int, int, int]] = []

    def _capture(num_blocks: int, block_stride_bytes: int, head_size: int) -> bool:
        calls.append((num_blocks, block_stride_bytes, head_size))
        return True

    monkeypatch.setattr(
        fi_backend, "warn_if_xqa_nvfp4_kv_pool_overflows_32bit", _capture
    )

    class _FakeTensor:
        def __init__(self, num_blocks: int, block_stride_bytes: int) -> None:
            self.ndim = 4
            self.shape = (num_blocks, 2, 64, 128)
            self._stride0 = block_stride_bytes

        def stride(self, dim: int) -> int:
            assert dim == 0
            return self._stride0

        def element_size(self) -> int:
            return 1

    # Case A: non-XQA and non-NVFP4 groups must not warn even with huge pools.
    runner_a = SimpleNamespace(
        attn_groups=[
            [
                SimpleNamespace(
                    metadata_builders=[
                        SimpleNamespace(use_xqa=False, is_kvcache_nvfp4=True)
                    ],
                    kv_cache_spec=SimpleNamespace(head_size=128),
                    layer_names=["layer0"],
                ),
                SimpleNamespace(
                    metadata_builders=[
                        SimpleNamespace(use_xqa=True, is_kvcache_nvfp4=False)
                    ],
                    kv_cache_spec=SimpleNamespace(head_size=128),
                    layer_names=["layer1"],
                ),
            ]
        ],
        speculator=None,
    )
    kv_dict_a = {
        "layer0": _FakeTensor(200_000, 256 * 1024),
        "layer1": _FakeTensor(200_000, 256 * 1024),
    }
    GPUModelRunner._warn_if_xqa_nvfp4_kv_pool_overflows(runner_a, kv_dict_a)
    assert calls == []

    # Case B: XQA + NVFP4 main group warns once.
    runner_b = SimpleNamespace(
        attn_groups=[
            [
                SimpleNamespace(
                    metadata_builders=[
                        SimpleNamespace(use_xqa=True, is_kvcache_nvfp4=True)
                    ],
                    kv_cache_spec=SimpleNamespace(head_size=128),
                    layer_names=["main0", "main1"],
                )
            ]
        ],
        speculator=None,
    )
    kv_dict_b = {
        "main0": _FakeTensor(131_073, 256 * 1024),
        "main1": _FakeTensor(131_073, 256 * 1024),
    }
    GPUModelRunner._warn_if_xqa_nvfp4_kv_pool_overflows(runner_b, kv_dict_b)
    assert calls == [(131_073, 256 * 1024, 128)]

    # Case C: speculator group with head_dim on builder and no head_size on spec.
    calls.clear()
    runner_c = SimpleNamespace(
        attn_groups=[],
        speculator=SimpleNamespace(
            attn_groups=[
                [
                    SimpleNamespace(
                        metadata_builders=[
                            SimpleNamespace(
                                use_xqa=True, is_kvcache_nvfp4=True, head_dim=128
                            )
                        ],
                        kv_cache_spec=SimpleNamespace(),
                        layer_names=["draft0"],
                    )
                ]
            ]
        ),
    )
    kv_dict_c = {"draft0": _FakeTensor(131_073, 256 * 1024)}
    GPUModelRunner._warn_if_xqa_nvfp4_kv_pool_overflows(runner_c, kv_dict_c)
    assert calls == [(131_073, 256 * 1024, 128)]
