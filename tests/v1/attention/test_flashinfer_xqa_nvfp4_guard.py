# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the FlashInfer XQA NVFP4 32-bit KV pool overflow guard."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.v1.attention.backends import flashinfer as fi_backend
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheTensor
from vllm.v1.worker.gpu.attn_utils import warn_if_xqa_nvfp4_kv_cache_overflows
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


def _set_layout(runner: SimpleNamespace) -> None:
    runner.cache_config = SimpleNamespace(kv_cache_layout="BLHNC")
    runner.kv_cache_config = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer0"],
                AttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=128, dtype=torch.uint8
                ),
            )
        ],
    )


def test_model_runner_warn_hook_checks_xqa_nvfp4_and_speculator_groups(
    monkeypatch,
) -> None:
    calls: list[tuple[int, int, int]] = []

    def _capture(
        num_blocks: int,
        block_stride_bytes: int,
        head_size: int,
        *,
        suggest_default_layout: bool = False,
    ) -> bool:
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
    _set_layout(runner_a)
    kv_dict_a = {
        "layer0": _FakeTensor(200_000, 256 * 1024),
        "layer1": _FakeTensor(200_000, 256 * 1024),
    }
    warn_if_xqa_nvfp4_kv_cache_overflows(runner_a, kv_dict_a)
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
    _set_layout(runner_b)
    kv_dict_b = {
        "main0": _FakeTensor(131_073, 256 * 1024),
        "main1": _FakeTensor(131_073, 256 * 1024),
    }
    warn_if_xqa_nvfp4_kv_cache_overflows(runner_b, kv_dict_b)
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
    _set_layout(runner_c)
    kv_dict_c = {"draft0": _FakeTensor(131_073, 256 * 1024)}
    warn_if_xqa_nvfp4_kv_cache_overflows(runner_c, kv_dict_c)
    assert calls == [(131_073, 256 * 1024, 128)]


def _xqa_group(layers: list[str], *, use_xqa: bool = True, nvfp4: bool = True):
    return SimpleNamespace(
        backend=fi_backend.FlashInferBackend,
        metadata_builders=[SimpleNamespace(use_xqa=use_xqa, is_kvcache_nvfp4=nvfp4)],
        kv_cache_spec=AttentionSpec(
            block_size=16, num_kv_heads=1, head_size=128, dtype=torch.uint8
        ),
        layer_names=layers,
    )


def _kv_view(num_blocks: int, stride: int = 256 * 1024) -> torch.Tensor:
    # Only metadata is inspected; a meta tensor avoids allocating a large pool.
    return torch.empty(1, dtype=torch.uint8, device="meta").as_strided(
        (num_blocks, 2, 16, 128), (stride, 2048, 128, 1)
    )


def _capture_warnings(monkeypatch) -> list[str]:
    warnings: list[str] = []

    def capture(msg: str, *args: object) -> None:
        warnings.append(msg % args)

    monkeypatch.setattr(fi_backend.logger, "warning_once", capture)
    return warnings


@pytest.mark.parametrize(
    ("final_blocks", "rebuild_views", "blocks_per_page", "should_warn"),
    [
        (12689, True, 1, False),
        (12689, False, 1, False),
        (12945, True, 1, False),
        (13000, True, 1, True),
        (13000, False, 1, True),
        (4000, False, 2, False),
        (7000, False, 2, True),
    ],
)
def test_extensible_pool_warns_only_for_final_committed_blocks(
    monkeypatch,
    final_blocks: int,
    rebuild_views: bool,
    blocks_per_page: int,
    should_warn: bool,
) -> None:
    from vllm.v1.kv_cache_interface import KVCacheMemory, KVCacheViews
    from vllm.v1.kv_cache_layout import KVCacheLayout
    from vllm.v1.worker import extensible_kv_cache

    warnings = _capture_warnings(monkeypatch)
    monkeypatch.setattr(extensible_kv_cache, "bind_kv_caches", lambda views, *a: views)
    monkeypatch.setattr(
        extensible_kv_cache, "ensure_kv_transfer_initialized", lambda *a: None
    )
    monkeypatch.setattr(extensible_kv_cache, "has_kv_transfer_group", lambda: False)
    monkeypatch.setattr(extensible_kv_cache, "get_kv_connector", lambda *a: None)

    # Pool geometry from the reported false warning: limit is 12,945 blocks.
    stride = 34358722560 // 12945
    limit = fi_backend.xqa_nvfp4_max_safe_blocks(stride, 128)
    assert limit == 12945

    capacity = 13507
    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.uint8
    )
    layout = KVCacheLayout.BLHNC
    config = KVCacheConfig(
        num_blocks=capacity,
        kv_cache_tensors=[
            KVCacheTensor(
                size=capacity * stride,
                layers=["layer0"],
                layer_stride=0,
                block_stride=stride,
            )
        ],
        kv_cache_groups=[new_kv_cache_group(["layer0"], spec)],
    )

    class _Extensible:
        capacity_blocks = capacity
        num_committed_blocks = 2
        physical_bytes = 0

        def commit(self, num_blocks, **kwargs):
            self.num_committed_blocks = num_blocks

        def committed_kv_cache_tensors(self, *args):
            return []

        def committed_memory(self, memory):
            return memory

        def committed_views(self, *args):
            if not rebuild_views:
                return None
            return {
                "layer0": _kv_view(self.num_committed_blocks * blocks_per_page, stride)
            }

    runner = SimpleNamespace(
        extensible_kv_cache=_Extensible(),
        kv_cache_config=config,
        cache_config=SimpleNamespace(
            kv_cache_layout=layout.name, get_resolved_kv_cache_layout=lambda: layout
        ),
        vllm_config=SimpleNamespace(
            attention_config=SimpleNamespace(hisparse_config=None),
            kv_transfer_config=None,
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
        kernel_block_sizes=None,
        attn_groups=[[_xqa_group(["layer0"])]],
        speculator=None,
        device=torch.device("meta"),
        output_copy_stream=None,
        kv_caches_by_layer=KVCacheViews(
            {"layer0": _kv_view(capacity * blocks_per_page, stride)},
            KVCacheMemory((), (), (), {}),
            (),
        ),
    )

    extensible_kv_cache.extend_kv_cache(runner, config, final_blocks)

    actual_blocks = final_blocks * blocks_per_page
    assert bool(warnings) == should_warn
    if warnings:
        assert len(warnings) == 1
        assert f"has {actual_blocks} blocks" in warnings[0]
        assert f"has {capacity * blocks_per_page} blocks" not in warnings[0]


@pytest.mark.parametrize(
    ("layout", "kv_heads", "backend_supports_default", "expect_hint"),
    [
        ("BLHNC", (1,), True, True),
        ("BLNHC", (1,), True, True),
        ("BLHNC", (1, 2), True, False),
        ("BLHNC", (1,), False, False),
        ("LBNHC", (1,), True, False),
    ],
)
def test_warning_suggests_default_layout_only_when_available(
    monkeypatch,
    layout: str,
    kv_heads: tuple[int, ...],
    backend_supports_default: bool,
    expect_hint: bool,
) -> None:
    from vllm.v1.kv_cache_layout import KVCacheLayout

    warnings = _capture_warnings(monkeypatch)
    groups = [
        new_kv_cache_group(
            [f"layer{i}"],
            AttentionSpec(
                block_size=16,
                num_kv_heads=heads,
                head_size=128,
                dtype=torch.uint8,
            ),
        )
        for i, heads in enumerate(kv_heads)
    ]
    group = _xqa_group(["layer0"])
    if not backend_supports_default:
        group.backend = SimpleNamespace(
            supported_kv_cache_layouts=lambda: (
                KVCacheLayout.BLHNC,
                KVCacheLayout.LBHNC,
            )
        )
    runner = SimpleNamespace(
        attn_groups=[[group]],
        speculator=None,
        cache_config=SimpleNamespace(kv_cache_layout=layout),
        kv_cache_config=KVCacheConfig(
            num_blocks=131073, kv_cache_tensors=[], kv_cache_groups=groups
        ),
    )
    warn_if_xqa_nvfp4_kv_cache_overflows(runner, {"layer0": _kv_view(131073)})
    assert len(warnings) == 1
    assert "--kv-cache-memory-bytes 34359738368" in warnings[0]
    assert ("VLLM_KV_CACHE_LAYOUT=LBNHC" in warnings[0]) == expect_hint
    if expect_hint:
        assert "default layout" in warnings[0]


@pytest.mark.parametrize(
    ("blocks", "extensible", "profiling", "should_warn"),
    [
        (131072, False, False, False),
        (131073, False, False, True),
        (131073, True, False, False),
        (131073, False, True, False),
    ],
)
def test_initialize_kv_cache_checks_only_final_fixed_pool(
    monkeypatch,
    blocks: int,
    extensible: bool,
    profiling: bool,
    should_warn: bool,
) -> None:
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    import vllm.v1.worker.gpu.model_runner as mr

    warnings = _capture_warnings(monkeypatch)
    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.uint8
    )
    group = new_kv_cache_group(["layer0"], spec)
    config = KVCacheConfig(
        num_blocks=blocks, kv_cache_tensors=[], kv_cache_groups=[group]
    )
    cache = _kv_view(blocks)

    runner = MagicMock()
    runner.speculator = None
    runner.vocab_size = 32000
    runner.max_model_len = 128
    runner.is_encoder_decoder = False
    runner.parallel_config.cp_kv_cache_interleave_size = 1
    runner.device = torch.device("meta")
    runner.cache_config.kv_cache_layout = "BLHNC"
    runner.cache_config.kv_cache_host_pinned = False
    runner.cache_config.kv_sharing_fast_prefill = False
    runner.jit_warmup_registry.activate.side_effect = nullcontext

    monkeypatch.setattr(
        mr,
        "init_attn_backend",
        lambda *a, **k: ([[_xqa_group(["layer0"])]], MagicMock(), [16]),
    )
    monkeypatch.setattr(
        mr, "maybe_create_adaptive_verification_manager", lambda **k: None
    )
    for name in (
        "BlockTables",
        "maybe_build_ubatch_runner",
        "initialize_mamba_ssu_backend",
        "is_breakable_cudagraph_enabled",
        "has_compiled_submodule",
        "ModelCudaGraphManager",
        "check_attention_cp_compatibility",
        "get_kv_connector",
        "kv_cache_export_handle_types",
        "ExtensibleKVCache",
    ):
        monkeypatch.setattr(mr, name, MagicMock())
    monkeypatch.setattr(mr, "attach_aux_output_connector", lambda *a: None)
    monkeypatch.setattr(mr, "init_kv_cache", lambda *a, **k: {"layer0": cache})

    GPUModelRunner.initialize_kv_cache(
        runner, config, is_profiling=profiling, extensible=extensible
    )
    assert bool(warnings) == should_warn
    if warnings:
        assert len(warnings) == 1
        assert f"has {blocks} blocks" in warnings[0]
