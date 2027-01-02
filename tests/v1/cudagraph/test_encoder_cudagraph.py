# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for EncoderCudaGraphManager.

Test organization:
  No GPU required:
    - TestFindBudgetGraph      — greedy budget selection logic
    - TestGetCumulativeStats   — hit/miss rate statistics
    - TestGetInputModality     — modality routing from mm_kwargs keys
    - TestSupportsBatch        — precomputed embeddings skip the graph
    - TestDefaultBudgetTable   — subdivided default budgets, user overrides
    - TestQwen2VLEncoderCudaGraphMixin — shared Qwen2-VL-style select logic
  GPU required:
    - TestEncoderCudaGraphCaptureReplay — capture, replay, fallback, counters
    - TestEncoderCudaGraphVideoReplay   — video modality capture, replay
    - TestSharedCaptureBuffers          — automatic cross-budget buffer sharing
    - TestSharedBufferFallback          — incompatible buffers keep own allocation
"""

from collections.abc import Hashable
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.model_executor.models.encoder_cudagraph_utils import (
    Qwen2VLEncoderCudaGraphMixin,
)
from vllm.model_executor.models.interfaces import SupportsEncoderCudaGraph
from vllm.platforms import current_platform
from vllm.v1.worker.encoder_cudagraph import (
    EncoderCudaGraphManager,
    MultiTowerEncoderCudaGraphManager,
    create_encoder_cudagraph_manager,
)
from vllm.v1.worker.encoder_cudagraph_defs import (
    EncoderCudaGraphCaptureInputs,
    EncoderCudaGraphConfig,
    EncoderCudaGraphReplayBuffers,
    EncoderItemSpec,
)

HAS_DEVICE_GRAPH = current_platform.is_cuda_alike() or current_platform.is_xpu()

if current_platform.is_xpu():
    from vllm.v1.worker.xpu_model_runner import _torch_cuda_wrapper

    # Route torch.cuda graph/stream APIs to torch.xpu, as XPUModelRunner does.
    with _torch_cuda_wrapper():
        pass

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _MockCompilationConfig:
    """Minimal mock for VllmConfig.compilation_config."""

    def __init__(
        self,
        token_budgets: list[int] | None = None,
        max_mm_items: int = 0,
        max_token_budget: int | None = None,
    ):
        self.encoder_cudagraph_token_budgets = token_budgets or []
        self.encoder_cudagraph_max_vision_items_per_batch = max_mm_items
        self.encoder_cudagraph_max_frames_per_batch = None
        self.encoder_cudagraph_max_token_budget = max_token_budget


class _MockMultimodalConfig:
    mm_encoder_tp_mode = "replicate"

    def get_limit_per_prompt(self, modality: str) -> int:
        # Image-only mocks — return 0 for "video" to short-circuit the
        # max_frames_per_batch branch, so tests don't need a video-frame mock.
        return 0


class _MockModelConfig:
    multimodal_config = _MockMultimodalConfig()


class _MockParallelConfig:
    tensor_parallel_size = 1


class _MockVllmConfig:
    """Minimal mock for VllmConfig used in __init__ tests."""

    def __init__(
        self,
        token_budgets: list[int] | None = None,
        max_mm_items: int = 0,
        max_token_budget: int | None = None,
    ):
        self.compilation_config = _MockCompilationConfig(
            token_budgets, max_mm_items, max_token_budget
        )
        self.model_config = _MockModelConfig()
        self.parallel_config = _MockParallelConfig()


class _MockModel(SupportsEncoderCudaGraph):
    """Minimal mock implementing SupportsEncoderCudaGraph for __init__."""

    def __init__(
        self,
        min_budget: int = 4,
        max_budget: int = 128,
    ):
        self._min_budget = min_budget
        self._max_budget = max_budget

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        return EncoderCudaGraphConfig(
            modalities=["image"],
            buffer_keys=[
                "pixel_values",
                "dummy_buf",
            ],
            out_hidden_size=32,
        )

    def get_encoder_cudagraph_budget_range(self, vllm_config):
        return (self._min_budget, self._max_budget)

    def get_max_frames_per_video(self) -> int:
        return 0

    def get_encoder_cudagraph_item_specs(
        self, mm_kwargs: dict[str, Any]
    ) -> list[EncoderItemSpec]:
        return []

    def prepare_encoder_cudagraph_capture_inputs(
        self,
        token_budget: int,
        max_batch_size: int,
        max_frames_per_batch: int,
        device: torch.device,
        dtype: torch.dtype,
        path: str = "default",
        axis_keys: tuple[Hashable, ...] | None = None,
    ) -> EncoderCudaGraphCaptureInputs:
        return EncoderCudaGraphCaptureInputs(values={})

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> EncoderCudaGraphReplayBuffers:
        return EncoderCudaGraphReplayBuffers(values={})

    def encoder_cudagraph_forward(
        self, values: dict[str, torch.Tensor], path: str = "default"
    ) -> torch.Tensor:
        return torch.zeros(0)

    def encoder_eager_forward(
        self, mm_kwargs: dict[str, Any], path: str = "default"
    ) -> torch.Tensor:
        return torch.zeros(0)

    def select_encoder_cudagraph_items(
        self, mm_kwargs: dict[str, Any], indices: list[int]
    ) -> dict[str, Any]:
        return {}


def _make_manager_with_budgets(budgets: list[int]) -> EncoderCudaGraphManager:
    """Create a minimal EncoderCudaGraphManager with only token_budgets set.

    Skips the parts of __init__ that require a real VllmConfig / model
    by patching the attributes directly after construction.
    """
    from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphConfig

    mgr = object.__new__(EncoderCudaGraphManager)
    mgr.token_budgets = sorted(budgets)
    mgr.path_token_budgets = {"default": mgr.token_budgets}
    mgr.max_batch_size = 16
    mgr.use_dp = False
    mgr.config = EncoderCudaGraphConfig(
        modalities=["image"],
        buffer_keys=[],
        out_hidden_size=32,
    )
    mgr.budget_graphs = {"default": {}}
    mgr.graph_pool = None
    mgr._shared_input_buffers = {}
    mgr._shared_output_buffers = {}
    mgr._shared_input_keys = {}
    mgr._capture_axes = ()
    mgr.graph_hits = 0
    mgr.graph_misses = 0
    mgr.log_stats_interval = 100
    mgr.config = EncoderCudaGraphConfig(
        modalities=["image"],
        buffer_keys=[],
        out_hidden_size=32,
    )
    return mgr


# ---------------------------------------------------------------------------
# _generate_budgets
# ---------------------------------------------------------------------------


class TestGenerateBudgets:
    """Auto-generate subdivided budgets from min to max."""

    def test_64_to_16384(self):
        """Quarter-octave steps to 1024, steps of 128 to 2560, then 1/8 octave."""
        result = EncoderCudaGraphManager._generate_budgets(64, 16384)
        assert result == [
            64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512,
            640, 768, 896, 1024,
            *range(1152, 2560 + 1, 128),
            2816, 3072, 3456, 3840, 4224, 4608, 5120, 5632, 6144, 6784, 7424,
            8192, 8960, 9856, 10752, 11776, 12928, 14208, 15616, 16384,
        ]  # fmt: skip

    def test_cap(self):
        result = EncoderCudaGraphManager._generate_budgets(64, 16384, cap=5120)
        assert result[-1] == 5120
        assert result[:-1] == [
            b for b in EncoderCudaGraphManager._generate_budgets(64, 16384) if b < 5120
        ]

    def test_cap_below_min_keeps_min(self):
        assert EncoderCudaGraphManager._generate_budgets(6000, 16384, cap=5120) == [
            6000
        ]

    def test_includes_off_grid_min_max(self):
        result = EncoderCudaGraphManager._generate_budgets(100, 2000)
        assert result[0] == 100
        assert result[-1] == 2000
        assert result == sorted(set(result))
        assert {128, 160, 1024, 1152, 1920} <= set(result)

    def test_min_equals_max(self):
        assert EncoderCudaGraphManager._generate_budgets(64, 64) == [64]

    def test_small_range(self):
        result = EncoderCudaGraphManager._generate_budgets(4, 128)
        assert result[0] == 4
        assert result[-1] == 128
        assert result == sorted(set(result))
        assert {8, 16, 32, 64} <= set(result)


def test_item_multiple_budgets_fit_fixed_size_items():
    """Paths with fixed-size items get budgets that hold N items exactly."""
    budgets = EncoderCudaGraphManager._item_multiple_budgets(169, 2560)
    assert budgets == [169 * n for n in range(1, 16)]
    budgets = EncoderCudaGraphManager._item_multiple_budgets(81, 2560)
    assert all(b % 81 == 0 for b in budgets)
    assert budgets[:16] == [81 * n for n in range(1, 17)]
    assert budgets[-1] == 81 * (2560 // 81)


# ---------------------------------------------------------------------------
# _replay_exceeds_capture
# ---------------------------------------------------------------------------


class TestReplayExceedsCapture:
    """Replay tensors must fit the fixed capture-buffer leading dimension."""

    def test_fits_when_src_shorter_or_equal(self):
        input_buffers = {"cu_seqlens": torch.zeros(33, dtype=torch.int32)}
        replay_values = {"cu_seqlens": torch.arange(33, dtype=torch.int32)}
        assert not EncoderCudaGraphManager._replay_exceeds_capture(
            input_buffers, replay_values
        )

    def test_exceeds_when_src_longer(self):
        input_buffers = {"cu_seqlens": torch.zeros(33, dtype=torch.int32)}
        replay_values = {"cu_seqlens": torch.arange(67, dtype=torch.int32)}
        assert EncoderCudaGraphManager._replay_exceeds_capture(
            input_buffers, replay_values
        )

    def test_ignores_missing_and_scalar_buffers(self):
        input_buffers = {
            "cu_seqlens": torch.zeros(33, dtype=torch.int32),
            "max_seqlen": torch.tensor(16),
        }
        replay_values = {
            "cu_seqlens": None,
            "max_seqlen": torch.tensor(8),
            "other": torch.arange(100, dtype=torch.int32),
        }
        assert not EncoderCudaGraphManager._replay_exceeds_capture(
            input_buffers, replay_values
        )


# ---------------------------------------------------------------------------
# _find_smallest_fitting_budget_given_tokens
# ---------------------------------------------------------------------------


class TestFindBudgetGraph:
    """Budget greedy selection: smallest budget >= total_tokens."""

    @pytest.mark.parametrize(
        "total_tokens,budgets,expected",
        [
            # Exact match
            (2048, [2048, 4096, 8192], 2048),
            # Below smallest budget — picks smallest
            (100, [2048, 4096, 8192], 2048),
            # Zero tokens — picks smallest
            (0, [2048, 4096, 8192], 2048),
            # Between budgets — picks next one up
            (2049, [2048, 4096, 8192], 4096),
            (4097, [2048, 4096, 8192], 8192),
            # Exceeds all budgets — returns None (eager fallback)
            (9000, [2048, 4096, 8192], None),
            # Single budget, fits
            (1000, [2048], 2048),
            # Single budget, does not fit
            (3000, [2048], None),
        ],
    )
    def test_find_budget(self, total_tokens, budgets, expected):
        mgr = _make_manager_with_budgets(budgets)
        result = mgr._find_smallest_fitting_budget_given_tokens(total_tokens)
        assert result == expected

    def test_budgets_are_sorted(self):
        """Manager always sorts budgets ascending at init."""
        mgr = _make_manager_with_budgets([8192, 2048, 4096])
        assert mgr.token_budgets == [2048, 4096, 8192]
        # Budget selection still works correctly after sorting
        assert mgr._find_smallest_fitting_budget_given_tokens(3000) == 4096

    def test_num_graphs_to_capture_tracks_budgets(self):
        mgr = _make_manager_with_budgets([8192, 2048, 4096])
        assert mgr.get_num_graphs_to_capture() == 3

    def test_capture_skipped_without_supported_modalities(self):
        mgr = _make_manager_with_budgets([2048, 4096])
        mgr.config.modalities = []
        mgr.model = None  # capture must not touch the model

        assert mgr.get_num_graphs_to_capture() == 0
        mgr.capture(graph_pool=object())
        assert not mgr.is_captured()


# ---------------------------------------------------------------------------
# _execute_local dispatch: one replay per path (no GPU required)
# ---------------------------------------------------------------------------


def _run_packing(
    mgr: EncoderCudaGraphManager, specs: list[EncoderItemSpec]
) -> list[tuple[list[int], str, int]]:
    """Run _execute_local with graph replay and postprocess mocked out.

    Returns:
        (batch_indices, path, token_budget) for every graph replay.

    """
    mgr.model = MagicMock()

    runs: list[tuple[list[int], str, int]] = []

    def fake_run(mm_kwargs, token_budget, path="default", axis_keys=()):
        runs.append((list(mm_kwargs["indices"]), path, token_budget))
        n_tokens = sum(
            specs[i].get_path_output_tokens(path) for i in mm_kwargs["indices"]
        )
        return torch.zeros(n_tokens, 32)

    def fake_postprocess(
        graph_outputs,
        batch_indices,
        per_item_out_tokens,
        outputs_by_orig_idx,
        clone,
        batch_mm_kwargs,
    ):
        for i in batch_indices:
            outputs_by_orig_idx[i] = torch.zeros(per_item_out_tokens[i], 32)

    mgr.model.postprocess_encoder_output = fake_postprocess
    with (
        patch.object(mgr, "_get_item_specs", lambda mm_kwargs: specs),
        patch.object(
            mgr,
            "_select_items",
            lambda mm_kwargs, indices: ({"indices": indices}, ()),
        ),
        patch.object(mgr, "_run_budget_graph", fake_run),
    ):
        result = mgr._execute_local({})
    assert len(result) == len(specs)
    return runs


class TestExecuteLocalDispatch:
    """The whole batch replays the smallest fitting budget once, else runs eager."""

    @staticmethod
    def _spec(tokens: int) -> EncoderItemSpec:
        return EncoderItemSpec(input_size=tokens, output_tokens=tokens)

    def test_whole_batch_uses_smallest_fitting_budget(self):
        mgr = _make_manager_with_budgets([256, 4096, 8192])
        runs = _run_packing(mgr, [self._spec(4000), self._spec(200)])
        assert runs == [([0, 1], "default", 8192)]

    def test_batch_beyond_largest_budget_runs_eager(self):
        mgr = _make_manager_with_budgets([256, 4096])
        runs = _run_packing(mgr, [self._spec(100), self._spec(9000)])
        assert runs == []
        assert mgr.graph_misses == 2

    def test_batch_beyond_max_batch_size_runs_eager(self):
        mgr = _make_manager_with_budgets([1024, 4096])
        mgr.max_batch_size = 3
        runs = _run_packing(mgr, [self._spec(100)] * 4)
        assert runs == []
        assert mgr.graph_misses == 4

    def test_one_replay_per_path(self):
        mgr = _make_manager_with_budgets([256, 4096, 8192])
        mgr.path_token_budgets = {
            "a": [0, 256, 4096, 8192],
            "b": [256, 4096, 8192],
        }
        specs = [
            EncoderItemSpec(
                input_size=300,
                output_tokens=300,
                path_output_tokens={"a": 200, "b": 100},
            ),
            EncoderItemSpec(
                input_size=4000,
                output_tokens=4000,
                path_output_tokens={"a": 0, "b": 4000},
            ),
        ]
        runs = _run_packing(mgr, specs)
        # Largest item first.
        assert runs == [([1, 0], "a", 256), ([1, 0], "b", 8192)]


# ---------------------------------------------------------------------------
# get_cumulative_stats
# ---------------------------------------------------------------------------


class TestGetCumulativeStats:
    """Statistics tracking and reporting."""

    def test_initial_stats_are_zero(self):
        mgr = _make_manager_with_budgets([2048])
        stats = mgr.get_cumulative_stats()
        assert stats["graph_hits"] == 0
        assert stats["graph_misses"] == 0
        assert stats["hit_rate"] == 0.0

    def test_hit_rate_calculation(self):
        mgr = _make_manager_with_budgets([2048])
        mgr.graph_hits = 75
        mgr.graph_misses = 25
        stats = mgr.get_cumulative_stats()
        assert stats["graph_hits"] == 75
        assert stats["graph_misses"] == 25
        assert stats["hit_rate"] == pytest.approx(0.75)

    def test_all_hits(self):
        mgr = _make_manager_with_budgets([2048])
        mgr.graph_hits = 100
        mgr.graph_misses = 0
        assert mgr.get_cumulative_stats()["hit_rate"] == pytest.approx(1.0)

    def test_all_misses(self):
        mgr = _make_manager_with_budgets([2048])
        mgr.graph_hits = 0
        mgr.graph_misses = 50
        assert mgr.get_cumulative_stats()["hit_rate"] == pytest.approx(0.0)

    def test_stats_report_budget_info(self):
        budgets = [2048, 4096, 8192]
        mgr = _make_manager_with_budgets(budgets)
        stats = mgr.get_cumulative_stats()
        assert stats["num_budgets"] == 0  # no graphs captured yet
        assert stats["token_budgets"] == budgets


# ---------------------------------------------------------------------------
# GPU fixtures and helpers
# ---------------------------------------------------------------------------

# Mock encoder parameters (kept small for fast capture)
_SPATIAL_MERGE = 2
_HIDDEN = 32
_PATCH_SIZE = 4  # H/W per patch in grid_thw units
_TEMPORAL_PATCH = 1
_IN_CHANNELS = 3
# flattened_patch_size = in_channels * temporal_patch * patch_size^2
_FLAT = _IN_CHANNELS * _TEMPORAL_PATCH * _PATCH_SIZE * _PATCH_SIZE  # 48

# Test budgets: small to keep capture fast
_BUDGETS = [16, 64]
_MAX_BATCH = 4


def _count_input_patches(grid_thw_list: list[list[int]]) -> int:
    return sum(t * h * w for t, h, w in grid_thw_list)


def _count_output_tokens(
    grid_thw_list: list[list[int]], spatial_merge_size: int
) -> int:
    m = spatial_merge_size
    return sum(t * (h // m) * (w // m) for t, h, w in grid_thw_list)


class SimpleMockViTModel(torch.nn.Module, SupportsEncoderCudaGraph):
    """Minimal ViT model for CUDA graph tests.

    Implements the SupportsEncoderCudaGraph protocol by providing
    all required methods. The forward pass projects patches and
    simulates spatial merge by averaging groups of m^2 patches.
    """

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(_FLAT, _HIDDEN)
        self.spatial_merge_size = _SPATIAL_MERGE
        self.out_hidden_size = _HIDDEN

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        return EncoderCudaGraphConfig(
            modalities=["image"],
            buffer_keys=["dummy_buf"],
            out_hidden_size=_HIDDEN,
        )

    def get_max_frames_per_video(self) -> int:
        return self.get_encoder_cudagraph_config().max_frames_per_video

    def get_input_modality(
        self,
        mm_kwargs: dict[str, Any],
    ) -> str:
        return "image"

    def get_encoder_cudagraph_budget_range(
        self,
        vllm_config,
    ) -> tuple[int, int]:
        # For tests: min=4, max=128 (small values for fast capture)
        return (4, 128)

    def get_encoder_cudagraph_item_specs(
        self,
        mm_kwargs: dict[str, Any],
    ) -> list[EncoderItemSpec]:
        m = _SPATIAL_MERGE
        return [
            EncoderItemSpec(
                input_size=t * h * w,
                output_tokens=t * (h // m) * (w // m),
            )
            for t, h, w in mm_kwargs["image_grid_thw"]
        ]

    def select_encoder_cudagraph_items(
        self,
        mm_kwargs: dict[str, Any],
        indices: list[int],
    ) -> dict[str, Any]:
        grid_thw = mm_kwargs["image_grid_thw"]
        pixel_values = mm_kwargs["pixel_values"]

        if len(indices) == 0:
            return {
                "pixel_values": pixel_values[:0],
                "image_grid_thw": [],
            }

        patches_per_item = [t * h * w for t, h, w in grid_thw]
        cum_patches = [0]
        for p in patches_per_item:
            cum_patches.append(cum_patches[-1] + p)

        selected_pv = torch.cat(
            [pixel_values[cum_patches[i] : cum_patches[i + 1]] for i in indices]
        )
        selected_grid = [grid_thw[i] for i in indices]
        return {
            "pixel_values": selected_pv,
            "image_grid_thw": selected_grid,
        }

    def prepare_encoder_cudagraph_capture_inputs(
        self,
        token_budget: int,
        max_batch_size: int,
        max_frames_per_batch: int,
        device: torch.device,
        dtype: torch.dtype,
        path: str = "default",
        axis_keys: tuple[Hashable, ...] | None = None,
    ) -> EncoderCudaGraphCaptureInputs:
        per_image_output = token_budget // max_batch_size
        grid_config = [
            [1, _SPATIAL_MERGE, per_image_output * _SPATIAL_MERGE]
            for _ in range(max_batch_size)
        ]
        total_patches = _count_input_patches(grid_config)
        dummy_pixel_values = torch.randn(
            total_patches, _FLAT, device=device, dtype=dtype
        )
        n_out = _count_output_tokens(grid_config, _SPATIAL_MERGE)
        dummy_buf = torch.zeros(n_out, _HIDDEN, device=device, dtype=dtype)
        return EncoderCudaGraphCaptureInputs(
            values={
                "pixel_values": dummy_pixel_values,
                "dummy_buf": dummy_buf,
            },
        )

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> EncoderCudaGraphReplayBuffers:
        grid_thw = mm_kwargs["image_grid_thw"]
        n_out = _count_output_tokens(grid_thw, _SPATIAL_MERGE)
        p = next(self.parameters())
        dummy_buf = torch.zeros(n_out, _HIDDEN, device=p.device, dtype=p.dtype)
        return EncoderCudaGraphReplayBuffers(
            values={
                "pixel_values": mm_kwargs["pixel_values"],
                "dummy_buf": dummy_buf,
            }
        )

    def encoder_cudagraph_forward(
        self,
        values: dict[str, torch.Tensor],
        path: str = "default",
    ) -> torch.Tensor:
        return self._forward(values["pixel_values"])

    def encoder_eager_forward(
        self,
        mm_kwargs: dict[str, Any],
        path: str = "default",
    ) -> torch.Tensor:
        return self._forward(mm_kwargs["pixel_values"])

    def _forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        m2 = _SPATIAL_MERGE**2
        out = self.proj(pixel_values)
        n_out = out.shape[0] // m2
        return out[: n_out * m2].view(n_out, m2, _HIDDEN).mean(dim=1)


def _make_manager_for_gpu(
    model: SimpleMockViTModel,
    token_budgets: list[int],
    max_batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    max_frames_per_batch: int | None = None,
) -> EncoderCudaGraphManager:
    """Create EncoderCudaGraphManager bypassing VllmConfig for GPU tests."""
    mgr = object.__new__(EncoderCudaGraphManager)
    mgr.token_budgets = sorted(token_budgets)
    mgr.path_token_budgets = {"default": mgr.token_budgets}
    mgr.max_batch_size = max_batch_size
    mgr.max_frames_per_batch = (
        max_frames_per_batch if max_frames_per_batch is not None else max_batch_size * 2
    )
    mgr.use_dp = False
    mgr.budget_graphs = {"default": {}}
    mgr.graph_pool = None
    mgr._shared_input_buffers = {}
    mgr._shared_output_buffers = {}
    mgr._shared_input_keys = {}
    mgr._capture_axes = ()
    mgr.graph_hits = 0
    mgr.graph_misses = 0
    mgr.log_stats_interval = 100
    mgr.model = model
    mgr.config = model.get_encoder_cudagraph_config()
    mgr.device = device
    mgr.dtype = dtype
    return mgr


def _make_pixel_values(
    grid_thw_list: list[list[int]],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Random pixel_values matching the total input patch count."""
    n = _count_input_patches(grid_thw_list)
    return torch.randn(n, _FLAT, device=device, dtype=dtype)


def _make_mm_kwargs(
    grid_thw_list: list[list[int]],
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Create mm_kwargs for testing."""
    return {
        "pixel_values": _make_pixel_values(grid_thw_list, device, dtype),
        "image_grid_thw": grid_thw_list,
    }


def _make_video_mm_kwargs(
    grid_thw_list: list[list[int]],
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Create video mm_kwargs (pixel_values_videos / video_grid_thw) for testing."""
    return {
        "pixel_values_videos": _make_pixel_values(grid_thw_list, device, dtype),
        "video_grid_thw": grid_thw_list,
    }


# ---------------------------------------------------------------------------
# GPU tests — capture, replay, fallback, counters, chunking
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_DEVICE_GRAPH, reason="Requires CUDA, ROCm or XPU graph")
class TestEncoderCudaGraphCaptureReplay:
    def setup_method(self):
        self.device = torch.device(current_platform.device_type, 0)
        self.dtype = torch.float16
        self.model = SimpleMockViTModel().to(self.device).half()
        self.mgr = _make_manager_for_gpu(
            self.model, _BUDGETS, _MAX_BATCH, self.device, self.dtype
        )
        self.graph_pool = current_platform.graph_pool_handle()
        self.mgr.capture(graph_pool=self.graph_pool)

    # --- capture ---

    def test_capture_creates_one_graph_per_budget(self):
        assert len(self.mgr.budget_graphs["default"]) == len(_BUDGETS)
        assert set(self.mgr.budget_graphs["default"].keys()) == set(_BUDGETS)

    def test_capture_uses_supplied_graph_pool(self):
        assert self.mgr.graph_pool is self.graph_pool

    def test_clear_releases_graphs_and_pool(self):
        self.mgr.clear()
        assert self.mgr.budget_graphs == {"default": {}}
        assert self.mgr.graph_pool is None
        assert not self.mgr.is_captured()
        assert not self.mgr._shared_input_buffers
        assert not self.mgr._shared_output_buffers
        assert not self.mgr._shared_input_keys

    def test_capture_failure_cleans_up_partial_state_and_allows_retry(self):
        class _FailOnceCaptureModel(SimpleMockViTModel):
            def __init__(self, fail_budget: int):
                super().__init__()
                self.fail_budget = fail_budget
                self.failed = False

            def prepare_encoder_cudagraph_capture_inputs(
                self, token_budget: int, *args, **kwargs
            ) -> EncoderCudaGraphCaptureInputs:
                if token_budget == self.fail_budget and not self.failed:
                    self.failed = True
                    raise RuntimeError("injected capture failure")
                return super().prepare_encoder_cudagraph_capture_inputs(
                    token_budget, *args, **kwargs
                )

        model = _FailOnceCaptureModel(fail_budget=_BUDGETS[0]).to(self.device).half()
        mgr = _make_manager_for_gpu(
            model, _BUDGETS, _MAX_BATCH, self.device, self.dtype
        )

        # Budgets capture largest-first: _BUDGETS[-1] succeeds and populates
        # budget_graphs and shared buffers before _BUDGETS[0] raises.
        with pytest.raises(RuntimeError, match="injected capture failure"):
            mgr.capture(graph_pool=current_platform.graph_pool_handle())

        assert not mgr.is_captured()
        assert mgr.graph_pool is None
        assert mgr.budget_graphs == {"default": {}}
        assert not mgr._shared_input_buffers
        assert not mgr._shared_output_buffers
        assert not mgr._shared_input_keys

        # Retrying capture on the same manager must succeed cleanly and replay
        # accurately for every budget.
        retry_pool = current_platform.graph_pool_handle()
        mgr.capture(graph_pool=retry_pool)
        assert mgr.is_captured()
        assert mgr.graph_pool is retry_pool
        assert set(mgr.budget_graphs["default"]) == set(_BUDGETS)

        for grid_thw in ([[1, 4, 4]], [[1, 16, 16]]):
            mm_kwargs = _make_mm_kwargs(grid_thw, self.device, self.dtype)
            with torch.inference_mode():
                expected = model.encoder_eager_forward(mm_kwargs)
                (actual,) = mgr.execute(mm_kwargs)
            torch.testing.assert_close(actual, expected)

    def test_recapture_after_clear_and_direct_recapture(self):
        first_in = _make_mm_kwargs([[1, 4, 4]], self.device, self.dtype)
        with torch.inference_mode():
            (first_out,) = self.mgr.execute(first_in)
            first_saved = first_out.clone()
        hits_before = self.mgr.graph_hits
        assert hits_before == 1

        torch.accelerator.synchronize()
        self.mgr.clear()
        assert not self.mgr.is_captured()

        pool_after_clear = current_platform.graph_pool_handle()
        self.mgr.capture(graph_pool=pool_after_clear)
        assert self.mgr.is_captured()
        assert self.mgr.graph_pool is pool_after_clear

        fresh_in = _make_mm_kwargs([[1, 4, 4]], self.device, self.dtype)
        large_in = _make_mm_kwargs([[1, 16, 16]], self.device, self.dtype)
        with torch.inference_mode():
            for mm_kwargs in (fresh_in, large_in):
                expected = self.model.encoder_eager_forward(mm_kwargs)
                (actual,) = self.mgr.execute(mm_kwargs)
                torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(first_out, first_saved, rtol=0, atol=0)
        assert self.mgr.graph_hits == hits_before + 2

        # Direct recapture without an explicit clear() must replace stale
        # shared buffers and graph state rather than reusing them across pools.
        shared_before_direct = self.mgr._shared_input_buffers[("default", ())]
        torch.accelerator.synchronize()
        direct_pool = current_platform.graph_pool_handle()
        self.mgr.capture(graph_pool=direct_pool)
        assert self.mgr.graph_pool is direct_pool
        assert self.mgr._shared_input_buffers[("default", ())] is not (
            shared_before_direct
        )
        with torch.inference_mode():
            expected = self.model.encoder_eager_forward(fresh_in)
            (actual,) = self.mgr.execute(fresh_in)
            torch.testing.assert_close(actual, expected)

    # --- output shape ---

    def test_execute_returns_one_tensor_per_image(self):
        grid_thw = [[1, 4, 4], [1, 4, 4]]
        mm_kwargs = _make_mm_kwargs(grid_thw, self.device, self.dtype)
        result = self.mgr.execute(mm_kwargs)
        assert result is not None
        assert len(result) == 2

    def test_execute_output_tokens_per_image(self):
        # [1,4,4] → 1*(4//2)*(4//2) = 4 tokens; [1,8,8] → 16 tokens
        grid_thw = [[1, 4, 4], [1, 8, 8]]
        mm_kwargs = _make_mm_kwargs(grid_thw, self.device, self.dtype)
        result = self.mgr.execute(mm_kwargs)
        assert result is not None
        assert result[0].shape == (4, _HIDDEN)
        assert result[1].shape == (16, _HIDDEN)

    # --- budget fallback ---

    def test_eager_fallback_when_tokens_exceed_all_budgets(self):
        # [1,18,18] → 1*(18//2)*(18//2) = 81 tokens > max budget 64.
        grid_thw = [[1, 18, 18]]
        mm_kwargs = _make_mm_kwargs(grid_thw, self.device, self.dtype)
        result = self.mgr.execute(mm_kwargs)
        assert result is not None
        assert len(result) == 1
        # Eager output: SimpleMockViTModel produces n_out = 81 tokens
        assert result[0].shape == (81, _HIDDEN)
        assert self.mgr.graph_misses == 1

    def test_eager_fallback_when_replay_buffer_exceeds_capture(self):
        # Capture-sized inputs replay normally; force an oversized leading
        # dimension on a captured buffer so replay must fall back to eager
        # instead of raising in the padded copy.
        grid_thw = [[1, 4, 4]]
        mm_kwargs = _make_mm_kwargs(grid_thw, self.device, self.dtype)
        real_prepare = self.model.prepare_encoder_cudagraph_replay_buffers

        def oversized_prepare(*args, **kwargs):
            replay = real_prepare(*args, **kwargs)
            captured = next(iter(self.mgr.budget_graphs["default"].values()))
            key = "pixel_values"
            overflow = captured.input_buffers[key].shape[0] + 8
            replay.values[key] = torch.randn(
                overflow,
                _FLAT,
                device=self.device,
                dtype=self.dtype,
            )
            return replay

        with patch.object(
            self.model,
            "prepare_encoder_cudagraph_replay_buffers",
            side_effect=oversized_prepare,
        ):
            result = self.mgr.execute(mm_kwargs)

        assert result is not None
        assert len(result) == 1
        assert result[0].shape == (4, _HIDDEN)
        assert self.mgr.graph_hits == 0
        assert self.mgr.graph_misses == 1

    # --- counters ---

    def test_hit_counter_increments_by_num_images(self):
        grid_thw = [[1, 4, 4], [1, 4, 4]]
        mm_kwargs = _make_mm_kwargs(grid_thw, self.device, self.dtype)
        self.mgr.execute(mm_kwargs)
        assert self.mgr.graph_hits == 2

    def test_miss_counter_increments_by_num_images(self):
        grid_thw = [[1, 18, 18]]  # 81 tokens > 64
        mm_kwargs = _make_mm_kwargs(grid_thw, self.device, self.dtype)
        self.mgr.execute(mm_kwargs)
        assert self.mgr.graph_misses == 1

    def test_eager_when_images_exceed_max_batch(self):
        # 8 images > max_batch_size=4 → the whole batch runs eagerly.
        n_images = _MAX_BATCH * 2
        grid_thw = [[1, 4, 4]] * n_images
        mm_kwargs = _make_mm_kwargs(grid_thw, self.device, self.dtype)
        result = self.mgr.execute(mm_kwargs)
        assert result is not None
        assert len(result) == n_images
        for out in result:
            assert out.shape == (4, _HIDDEN)
        assert self.mgr.graph_misses == n_images


# ---------------------------------------------------------------------------
# E-only capture and output lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_DEVICE_GRAPH, reason="Requires CUDA, ROCm or XPU graph")
@pytest.mark.usefixtures("dist_init", "workspace_init")
@pytest.mark.parametrize("profile_only", [False, True])
@torch.inference_mode()
def test_eonly_capture_preserves_outputs_across_replay_and_fallback(profile_only):
    """The E-only entry captures only the encoder and preserves cached outputs."""
    from vllm.distributed.ec_transfer.ec_connector.base import (
        ECConnectorBase,
        ECConnectorMetadata,
    )
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.ec_connector import ActiveECConnector
    from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner
    from vllm.v1.worker.mm_encoder_model_runner import MMEncoderModelRunner
    from vllm.v1.worker.workspace import lock_workspace

    device = torch.device(current_platform.device_type, 0)
    dtype = torch.float16
    model = SimpleMockViTModel().to(device).half()
    manager = _make_manager_for_gpu(model, _BUDGETS, _MAX_BATCH, device, dtype)
    encoder = object.__new__(EncoderRunner)
    encoder.device = device
    encoder.cudagraph_manager = manager
    runner = object.__new__(MMEncoderModelRunner)
    runner.model_state = SimpleNamespace(encoder_runner=encoder)
    # No decoder manager is installed: capture must be encoder-only.
    with patch(
        "vllm.v1.worker.mm_encoder_model_runner.lock_workspace", wraps=lock_workspace
    ) as lock:
        runner.capture_model(profile_only=profile_only)
        assert lock.call_count == int(not profile_only)
    assert len(manager.budget_graphs["default"]) == len(_BUDGETS)

    cache: dict[str, torch.Tensor] = {}
    pending_sends: dict[str, torch.Tensor] = {}
    connector = MagicMock(spec=ECConnectorBase)
    connector.is_producer = True
    connector.is_consumer = False
    connector.get_finished.return_value = (None, None)
    connector.save_caches.side_effect = lambda *, encoder_cache, mm_hash: (
        pending_sends.update({mm_hash: encoder_cache[mm_hash]})
    )
    with patch(
        "vllm.v1.worker.gpu.ec_connector.get_ec_transfer", return_value=connector
    ):
        ec = ActiveECConnector(SimpleNamespace(), cache)
    scheduled = cast(
        SchedulerOutput,
        SimpleNamespace(
            ec_connector_metadata=ECConnectorMetadata(), finished_req_ids=frozenset()
        ),
    )
    saved_outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
    # Mixed sizes: 64 is the boundary, 81 falls back.
    for grids in ([[1, 8, 8], [1, 4, 4]], [[1, 16, 16]], [[1, 18, 18]], [[1, 4, 4]]):
        inputs = _make_mm_kwargs(grids, device, dtype)
        expected = model.encoder_eager_forward(inputs).split(
            [t * (h // 2) * (w // 2) for t, h, w in grids]
        )
        with ec.maybe_get_output(scheduled) as ec_output:
            outputs = manager.execute(inputs)
            assert outputs is not None
            cache[str(len(cache))] = outputs[0]
        assert ec_output is not None
        assert ec_output.finished_sending is None
        assert outputs is not None
        for actual, eager in zip(outputs, expected):
            torch.testing.assert_close(actual, eager)
        for previous, snapshot in saved_outputs:
            torch.testing.assert_close(previous, snapshot, rtol=0, atol=0)
        saved_outputs.extend((output, output.clone()) for output in outputs)
    assert manager.graph_hits == 4
    assert manager.graph_misses == 1
    assert pending_sends.keys() == cache.keys()
    connector.get_finished.return_value = (set(cache), None)
    with ec.maybe_get_output(scheduled) as ec_output:
        pass
    assert ec_output is not None
    assert ec_output.finished_sending == set(cache)


def test_eonly_without_encoder_graph_skips_capture():
    from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner
    from vllm.v1.worker.mm_encoder_model_runner import MMEncoderModelRunner

    encoder = object.__new__(EncoderRunner)
    encoder.cudagraph_manager = None
    runner = object.__new__(MMEncoderModelRunner)
    runner.model_state = SimpleNamespace(encoder_runner=encoder)
    assert runner.capture_model() == 0


# ---------------------------------------------------------------------------
# SimpleMockViTVideoModel — extends SimpleMockViTModel with video support
# ---------------------------------------------------------------------------


class SimpleMockViTVideoModel(SimpleMockViTModel):
    """ViT mock that supports both image and video modalities.

    Reuses SimpleMockViTModel's NN weights and _forward() logic.
    Only the protocol methods that are key-dependent are overridden.
    """

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        return EncoderCudaGraphConfig(
            modalities=["image", "video"],
            buffer_keys=["dummy_buf"],
            out_hidden_size=_HIDDEN,
        )

    def get_input_modality(self, mm_kwargs: dict[str, Any]) -> str:
        return "video" if "video_grid_thw" in mm_kwargs else "image"

    # ------------------------------------------------------------------
    # Private helpers — route to the correct mm_kwargs keys
    # ------------------------------------------------------------------

    def _get_grid_thw(self, mm_kwargs: dict[str, Any]) -> list[list[int]]:
        key = (
            "video_grid_thw"
            if self.get_input_modality(mm_kwargs) == "video"
            else "image_grid_thw"
        )
        return mm_kwargs[key]

    def _get_pixel_values(self, mm_kwargs: dict[str, Any]) -> torch.Tensor:
        key = (
            "pixel_values_videos"
            if self.get_input_modality(mm_kwargs) == "video"
            else "pixel_values"
        )
        return mm_kwargs[key]

    # ------------------------------------------------------------------
    # Protocol overrides that depend on modality keys
    # ------------------------------------------------------------------

    def get_encoder_cudagraph_item_specs(
        self,
        mm_kwargs: dict[str, Any],
    ) -> list[EncoderItemSpec]:
        m = _SPATIAL_MERGE
        return [
            EncoderItemSpec(
                input_size=t * h * w,
                output_tokens=t * (h // m) * (w // m),
            )
            for t, h, w in self._get_grid_thw(mm_kwargs)
        ]

    def select_encoder_cudagraph_items(
        self, mm_kwargs: dict[str, Any], indices: list[int]
    ) -> dict[str, Any]:
        modality = self.get_input_modality(mm_kwargs)
        pv_key = "pixel_values_videos" if modality == "video" else "pixel_values"
        grid_key = "video_grid_thw" if modality == "video" else "image_grid_thw"

        grid_thw = self._get_grid_thw(mm_kwargs)
        pixel_values = self._get_pixel_values(mm_kwargs)

        if len(indices) == 0:
            return {pv_key: pixel_values[:0], grid_key: []}

        patches_per_item = [t * h * w for t, h, w in grid_thw]
        cum_patches = [0]
        for p in patches_per_item:
            cum_patches.append(cum_patches[-1] + p)

        selected_pv = torch.cat(
            [pixel_values[cum_patches[i] : cum_patches[i + 1]] for i in indices]
        )
        return {pv_key: selected_pv, grid_key: [grid_thw[i] for i in indices]}

    def prepare_encoder_cudagraph_capture_inputs(
        self,
        token_budget: int,
        max_batch_size: int,
        max_frames_per_batch: int,
        device: torch.device,
        dtype: torch.dtype,
        path: str = "default",
        axis_keys: tuple[Hashable, ...] | None = None,
    ) -> EncoderCudaGraphCaptureInputs:
        per_item_output = token_budget // max_batch_size
        frames_per_item = max_frames_per_batch // max_batch_size
        if frames_per_item > 1:
            # Video-format capture: size cu_seqlens for T frames per item.
            tokens_per_frame = (
                per_item_output + frames_per_item - 1
            ) // frames_per_item
            grid_config = [
                [frames_per_item, _SPATIAL_MERGE, tokens_per_frame * _SPATIAL_MERGE]
                for _ in range(max_batch_size)
            ]
        else:
            grid_config = [
                [1, _SPATIAL_MERGE, per_item_output * _SPATIAL_MERGE]
                for _ in range(max_batch_size)
            ]
        total_patches = _count_input_patches(grid_config)
        # Use pixel_values (image key) for capture — same patch shape as video.
        dummy_pixel_values = torch.randn(
            total_patches, _FLAT, device=device, dtype=dtype
        )
        n_out = _count_output_tokens(grid_config, _SPATIAL_MERGE)
        dummy_buf = torch.zeros(n_out, _HIDDEN, device=device, dtype=dtype)
        return EncoderCudaGraphCaptureInputs(
            values={
                "pixel_values": dummy_pixel_values,
                "dummy_buf": dummy_buf,
            },
        )

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> EncoderCudaGraphReplayBuffers:
        n_out = _count_output_tokens(self._get_grid_thw(mm_kwargs), _SPATIAL_MERGE)
        p = next(self.parameters())
        dummy_buf = torch.zeros(n_out, _HIDDEN, device=p.device, dtype=p.dtype)
        return EncoderCudaGraphReplayBuffers(
            values={
                "pixel_values": self._get_pixel_values(mm_kwargs),
                "dummy_buf": dummy_buf,
            }
        )

    def encoder_cudagraph_forward(
        self,
        values: dict[str, torch.Tensor],
        path: str = "default",
    ) -> torch.Tensor:
        return self._forward(values["pixel_values"])

    def encoder_eager_forward(
        self,
        mm_kwargs: dict[str, Any],
        path: str = "default",
    ) -> torch.Tensor:
        return self._forward(self._get_pixel_values(mm_kwargs))


# ---------------------------------------------------------------------------
# No-GPU tests — get_input_modality routing
# ---------------------------------------------------------------------------


class TestGetInputModality:
    """get_input_modality returns correct modality based on mm_kwargs keys."""

    def test_image_only_model_always_returns_image(self):
        model = SimpleMockViTModel()
        mm_kwargs = {
            "pixel_values": torch.zeros(1, _FLAT),
            "image_grid_thw": [[1, 4, 4]],
        }
        assert model.get_input_modality(mm_kwargs) == "image"

    def test_video_model_returns_image_for_image_kwargs(self):
        model = SimpleMockViTVideoModel()
        mm_kwargs = {
            "pixel_values": torch.zeros(1, _FLAT),
            "image_grid_thw": [[1, 4, 4]],
        }
        assert model.get_input_modality(mm_kwargs) == "image"

    def test_video_model_returns_video_for_video_kwargs(self):
        model = SimpleMockViTVideoModel()
        mm_kwargs = {
            "pixel_values_videos": torch.zeros(8, _FLAT),
            "video_grid_thw": [[2, 4, 4]],
        }
        assert model.get_input_modality(mm_kwargs) == "video"


# ---------------------------------------------------------------------------
# No-GPU tests — precomputed embeddings never take the graph path
# ---------------------------------------------------------------------------


class TestSupportsBatch:
    """supports_batch keeps graph replay to batches that run the encoder."""

    @pytest.mark.parametrize(
        "modality,keys,expected",
        [
            ("image", ["pixel_values", "image_grid_thw"], True),
            ("image", ["pixel_values_flat", "image_num_patches"], True),
            ("video", ["pixel_values_videos", "video_grid_thw"], True),
            # Phi-4MM's pixel input: match the exact key, not a suffix.
            ("image", ["input_image_embeds", "image_sizes"], True),
            ("image", ["image_embeds"], False),
            ("video", ["video_embeds"], False),
            ("image", ["image_embeds", "image_grid_thw"], False),
            ("video", ["video_embeds", "video_grid_thw"], False),
            ("audio", ["input_features"], False),
        ],
    )
    def test_supports_batch(self, modality, keys, expected):
        mgr = _make_manager_with_budgets([16])
        mgr.config = EncoderCudaGraphConfig(
            modalities=["image", "video"], buffer_keys=[], out_hidden_size=32
        )
        mm_kwargs = {key: torch.zeros(1) for key in keys}
        assert mgr.supports_batch(modality, mm_kwargs) is expected


# ---------------------------------------------------------------------------
# No-GPU tests — Qwen2VLEncoderCudaGraphMixin
# ---------------------------------------------------------------------------


class _Qwen2VLHost(Qwen2VLEncoderCudaGraphMixin):
    def __init__(self):
        self.visual = SimpleNamespace(spatial_merge_size=2)

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        return EncoderCudaGraphConfig(
            modalities=["image", "video"],
            buffer_keys=["pixel_values", "cu_seqlens"],
            out_hidden_size=12,
            max_frames_per_video=self.get_max_frames_per_video(),
        )

    def get_max_frames_per_video(self) -> int:
        return 3


@pytest.mark.parametrize(
    ("max_num_batched_tokens", "max_model_len"), [(8192, 4096), (2048, 32768)]
)
def test_default_budget_range(max_num_batched_tokens, max_model_len):
    """Models without their own override budget from 64 up to the smaller of
    max_num_batched_tokens and max_model_len."""
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        model_config=SimpleNamespace(max_model_len=max_model_len),
    )
    budget_range = SupportsEncoderCudaGraph.get_encoder_cudagraph_budget_range(
        cast(Any, None), cast(Any, vllm_config)
    )
    assert budget_range == (64, min(max_num_batched_tokens, max_model_len))


class TestQwen2VLEncoderCudaGraphMixin:
    """Shared logic used by models with a Qwen2-VL-style vision tower."""

    def test_select_slices_items_by_patch_count(self):
        host = _Qwen2VLHost()
        grid = [[2, 2, 4], [1, 2, 2], [1, 4, 2]]
        pixel_values = torch.arange(28).unsqueeze(1)
        mm_kwargs = {"pixel_values_videos": pixel_values, "video_grid_thw": grid}

        specs = host.get_encoder_cudagraph_item_specs(mm_kwargs)
        assert [s.output_tokens for s in specs] == [4, 1, 2]

        selected = host.select_encoder_cudagraph_items(mm_kwargs, [2, 0])
        assert selected["video_grid_thw"] == [[1, 4, 2], [2, 2, 4]]
        expected = torch.cat([pixel_values[20:], pixel_values[:16]])
        assert torch.equal(selected["pixel_values_videos"], expected)

        empty = host.select_encoder_cudagraph_items(mm_kwargs, [])
        assert empty["video_grid_thw"] == []
        assert empty["pixel_values_videos"].shape == (0, 1)


# ---------------------------------------------------------------------------
# GPU tests — DeepSeek-VL2 batched-tile encoder CUDA graph
# ---------------------------------------------------------------------------

# DeepSeek-VL2 mock constants (kept small for fast capture)
_DSV2_H = 2  # projector output side per tile (h = w)
_DSV2_DIM = 16  # hidden size
_DSV2_IMG_SIZE = 4  # each tile is 4×4 pixels
_DSV2_BUDGETS = [16, 64]
_DSV2_MAX_BATCH = 4


def _dsv2_output_tokens(tw: int, th: int) -> int:
    """Expected output tokens for an image with (tw, th) local tiles."""
    h = w = _DSV2_H
    return h * (w + 1) + th * h * (tw * w + 1) + 1


def _make_deepseek_vl2_mm_kwargs(
    spatial_crops: list[list[int]],
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """spatial_crops: [[tw, th], ...] per image."""
    total_tiles = sum(1 + int(tw) * int(th) for tw, th in spatial_crops)
    pixel_values = torch.randn(
        total_tiles, 3, _DSV2_IMG_SIZE, _DSV2_IMG_SIZE, device=device, dtype=dtype
    )
    return {
        "pixel_values": pixel_values,
        "images_spatial_crop": torch.tensor(
            spatial_crops, dtype=torch.long, device=device
        ),
    }


class MockDeepseekVL2Model(torch.nn.Module, SupportsEncoderCudaGraph):
    """Mock of DeepseekVLV2ForCausalLM for CUDA graph tests.

    Simulates the batched-tile ViT pattern: pixel_values is
    [N_tiles, 3, H, W], output is assembled with newlines and
    view-separator in postprocess_encoder_output.
    """

    def __init__(self):
        super().__init__()
        hw = _DSV2_H * _DSV2_H
        in_features = 3 * _DSV2_IMG_SIZE * _DSV2_IMG_SIZE
        self.proj = torch.nn.Linear(in_features, hw * _DSV2_DIM)
        self.image_newline = torch.nn.Parameter(torch.randn(_DSV2_DIM))
        self.view_seperator = torch.nn.Parameter(torch.randn(_DSV2_DIM))
        self.global_view_pos = "head"

    def get_max_frames_per_video(self) -> int:
        return 1

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        return EncoderCudaGraphConfig(
            modalities=["image"],
            buffer_keys=["pixel_values"],
            out_hidden_size=_DSV2_DIM,
        )

    def get_encoder_cudagraph_budget_range(self, vllm_config) -> tuple[int, int]:
        return (_dsv2_output_tokens(1, 1), 128)

    def get_encoder_cudagraph_item_specs(
        self, mm_kwargs: dict[str, Any]
    ) -> list[EncoderItemSpec]:
        h = w = _DSV2_H
        specs = []
        for row in mm_kwargs["images_spatial_crop"].tolist():
            tw, th = int(row[0]), int(row[1])
            if tw == 0 or th == 0:
                break
            specs.append(
                EncoderItemSpec(
                    input_size=1 + tw * th,
                    output_tokens=h * (w + 1) + th * h * (tw * w + 1) + 1,
                )
            )
        return specs

    def select_encoder_cudagraph_items(
        self, mm_kwargs: dict[str, Any], indices: list[int]
    ) -> dict[str, Any]:
        pixel_values = mm_kwargs["pixel_values"]
        images_spatial_crop = mm_kwargs["images_spatial_crop"]

        if not indices:
            return {
                "pixel_values": pixel_values[:0],
                "images_spatial_crop": images_spatial_crop[:0],
            }

        tiles_per_image = [
            1 + int(row[0]) * int(row[1]) for row in images_spatial_crop.tolist()
        ]
        cum = [0]
        for t in tiles_per_image:
            cum.append(cum[-1] + t)

        selected_pv = torch.cat([pixel_values[cum[i] : cum[i + 1]] for i in indices])
        return {
            "pixel_values": selected_pv,
            "images_spatial_crop": images_spatial_crop[list(indices)],
        }

    def prepare_encoder_cudagraph_capture_inputs(
        self,
        token_budget: int,
        max_batch_size: int,
        max_frames_per_batch: int,
        device: torch.device,
        dtype: torch.dtype,
        path: str = "default",
        axis_keys: tuple[Hashable, ...] | None = None,
    ) -> EncoderCudaGraphCaptureInputs:
        hw = _DSV2_H * _DSV2_H
        max_tiles = (token_budget + hw - 1) // hw
        dummy = torch.randn(
            max_tiles, 3, _DSV2_IMG_SIZE, _DSV2_IMG_SIZE, device=device, dtype=dtype
        )
        return EncoderCudaGraphCaptureInputs(values={"pixel_values": dummy})

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> EncoderCudaGraphReplayBuffers:
        return EncoderCudaGraphReplayBuffers(
            values={"pixel_values": mm_kwargs["pixel_values"]}
        )

    def _tile_forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Project tiles: [N, 3, H, W] → [N, hw, DIM]."""
        n = pixel_values.shape[0]
        flat = pixel_values.view(n, -1)
        hw = _DSV2_H * _DSV2_H
        return self.proj(flat).view(n, hw, _DSV2_DIM)

    def encoder_cudagraph_forward(
        self, values: dict[str, torch.Tensor], path: str = "default"
    ) -> torch.Tensor:
        return self._tile_forward(values["pixel_values"])

    def encoder_eager_forward(
        self, mm_kwargs: dict[str, Any], path: str = "default"
    ) -> torch.Tensor:
        # Manager always runs `postprocess_encoder_output` after this, whether
        # the batch went through eager or CUDA graph replay, so this must
        # return the same raw per-tile shape as `encoder_cudagraph_forward`.
        return self._tile_forward(mm_kwargs["pixel_values"])

    def postprocess_encoder_output(
        self,
        outputs: dict[str, torch.Tensor],
        indices: list[int],
        per_item_out_tokens: list[int],
        dest: dict[int, torch.Tensor] | list[torch.Tensor | None],
        clone: bool = False,
        batch_mm_kwargs: dict[str, Any] | None = None,
    ) -> None:
        assert batch_mm_kwargs is not None
        output = outputs["default"]
        images_spatial_crop = batch_mm_kwargs["images_spatial_crop"]
        _, hw, n_dim = output.shape
        h = w = int(hw**0.5)

        tile_offset = 0
        for rank, img_idx in enumerate(indices):
            tw = int(images_spatial_crop[rank][0])
            th = int(images_spatial_crop[rank][1])
            n_tiles = 1 + tw * th
            tiles = output[tile_offset : tile_offset + n_tiles]
            tile_offset += n_tiles

            global_f = tiles[0].view(h, w, n_dim)
            newline_g = self.image_newline.view(1, 1, n_dim).expand(h, 1, n_dim)
            global_f = torch.cat([global_f, newline_g], dim=1).view(-1, n_dim)

            local_f = tiles[1:].view(th, tw, h, w, n_dim)
            local_f = local_f.permute(0, 2, 1, 3, 4).reshape(th * h, tw * w, n_dim)
            newline_l = self.image_newline.view(1, 1, n_dim).expand(th * h, 1, n_dim)
            local_f = torch.cat([local_f, newline_l], dim=1).view(-1, n_dim)

            if self.global_view_pos == "head":
                emb = torch.cat([global_f, self.view_seperator[None], local_f])
            else:
                emb = torch.cat([local_f, self.view_seperator[None], global_f])

            if isinstance(dest, dict):
                dest[img_idx] = emb.clone() if clone else emb
            else:
                dest[rank] = emb.clone() if clone else emb


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Requires CUDA or ROCm graph"
)
class TestDeepseekVL2CudaGraph:
    """CUDA graph tests for the batched-tile encoder pattern (DeepSeek-VL2)."""

    def setup_method(self):
        self.device = torch.device("cuda:0")
        self.dtype = torch.float16
        self.model = MockDeepseekVL2Model().to(self.device).half()
        self.mgr = _make_manager_for_gpu(
            self.model, _DSV2_BUDGETS, _DSV2_MAX_BATCH, self.device, self.dtype
        )
        self.graph_pool = current_platform.graph_pool_handle()
        self.mgr.capture(graph_pool=self.graph_pool)

    def test_capture_creates_one_graph_per_budget(self):
        assert set(self.mgr.budget_graphs["default"].keys()) == set(_DSV2_BUDGETS)

    def test_execute_returns_one_tensor_per_image(self):
        mm_kwargs = _make_deepseek_vl2_mm_kwargs(
            [[1, 1], [1, 1]], self.device, self.dtype
        )
        result = self.mgr.execute(mm_kwargs)
        assert result is not None
        assert len(result) == 2

    def test_output_tokens_1x1_tile(self):
        # global=h*(w+1)=2*3=6, local=1*2*(1*2+1)=6, sep=1 → 13
        expected = _dsv2_output_tokens(1, 1)
        mm_kwargs = _make_deepseek_vl2_mm_kwargs([[1, 1]], self.device, self.dtype)
        result = self.mgr.execute(mm_kwargs)
        assert result is not None
        assert result[0].shape == (expected, _DSV2_DIM)

    def test_output_tokens_2x1_tile(self):
        # global=6, local=1*2*(2*2+1)=10, sep=1 → 17
        expected = _dsv2_output_tokens(2, 1)
        mm_kwargs = _make_deepseek_vl2_mm_kwargs([[2, 1]], self.device, self.dtype)
        result = self.mgr.execute(mm_kwargs)
        assert result is not None
        assert result[0].shape == (expected, _DSV2_DIM)

    def test_output_tokens_multi_image(self):
        # Image 0: tw=1,th=1 → 13;  Image 1: tw=2,th=1 → 17
        e0 = _dsv2_output_tokens(1, 1)
        e1 = _dsv2_output_tokens(2, 1)
        mm_kwargs = _make_deepseek_vl2_mm_kwargs(
            [[1, 1], [2, 1]], self.device, self.dtype
        )
        result = self.mgr.execute(mm_kwargs)
        assert result is not None
        assert result[0].shape == (e0, _DSV2_DIM)
        assert result[1].shape == (e1, _DSV2_DIM)

    def test_eager_fallback_when_tokens_exceed_all_budgets(self):
        # tw=4,th=4: global=6, local=4*2*(4*2+1)=72, sep=1 → 79 > max budget 64
        tw, th = 4, 4
        expected = _dsv2_output_tokens(tw, th)
        assert expected > _DSV2_BUDGETS[-1], "test precondition: must exceed max budget"
        mm_kwargs = _make_deepseek_vl2_mm_kwargs([[tw, th]], self.device, self.dtype)
        result = self.mgr.execute(mm_kwargs)
        assert result is not None
        assert len(result) == 1
        assert result[0].shape == (expected, _DSV2_DIM)
        assert self.mgr.graph_misses >= 1

    def test_graph_hit_counter(self):
        mm_kwargs = _make_deepseek_vl2_mm_kwargs(
            [[1, 1], [1, 1]], self.device, self.dtype
        )
        self.mgr.execute(mm_kwargs)
        assert self.mgr.graph_hits == 2


# ---------------------------------------------------------------------------
# GPU tests — video capture, replay, fallback, and mixed image+video
# ---------------------------------------------------------------------------

_VIDEO_MAX_BATCH = 4
_VIDEO_MAX_FRAMES = 8  # 2 frames per item at max_batch_size=4


@pytest.mark.skipif(not HAS_DEVICE_GRAPH, reason="Requires CUDA, ROCm or XPU graph")
class TestEncoderCudaGraphVideoReplay:
    def setup_method(self):
        self.device = torch.device(current_platform.device_type, 0)
        self.dtype = torch.float16
        self.model = SimpleMockViTVideoModel().to(self.device).half()
        self.mgr = _make_manager_for_gpu(
            self.model,
            _BUDGETS,
            _VIDEO_MAX_BATCH,
            self.device,
            self.dtype,
            max_frames_per_batch=_VIDEO_MAX_FRAMES,
        )
        self.graph_pool = current_platform.graph_pool_handle()
        self.mgr.capture(graph_pool=self.graph_pool)

    # --- capture ---

    def test_capture_creates_one_graph_per_budget(self):
        assert len(self.mgr.budget_graphs["default"]) == len(_BUDGETS)
        assert set(self.mgr.budget_graphs["default"].keys()) == set(_BUDGETS)

    def test_frame_slots_capped_by_budget(self):
        """A large per-video frame limit must not inflate small graphs."""
        mgr = _make_manager_for_gpu(
            self.model,
            _BUDGETS,
            _VIDEO_MAX_BATCH,
            self.device,
            self.dtype,
            max_frames_per_batch=1000,
        )
        mgr.capture(graph_pool=current_platform.graph_pool_handle())
        for budget, meta in mgr.budget_graphs["default"].items():
            assert meta.max_frames_per_batch == budget
        grid_thw = [[2, 4, 4], [1, 4, 4]]
        result = mgr.execute(_make_video_mm_kwargs(grid_thw, self.device, self.dtype))
        assert result is not None
        assert [r.shape[0] for r in result] == [8, 4]

    # --- output shape ---

    def test_video_execute_returns_one_tensor_per_video(self):
        # T=2, 4x4 → 2*(4//2)*(4//2) = 8 tokens per video
        grid_thw = [[2, 4, 4], [2, 4, 4]]
        mm_kwargs = _make_video_mm_kwargs(grid_thw, self.device, self.dtype)
        result = self.mgr.execute(mm_kwargs)
        assert result is not None
        assert len(result) == 2

    def test_video_output_tokens_per_item(self):
        # T=2,4x4 → 8 tokens; T=1,4x4 → 4 tokens
        grid_thw = [[2, 4, 4], [1, 4, 4]]
        mm_kwargs = _make_video_mm_kwargs(grid_thw, self.device, self.dtype)
        result = self.mgr.execute(mm_kwargs)
        assert result is not None
        assert result[0].shape == (8, _HIDDEN)
        assert result[1].shape == (4, _HIDDEN)

    # --- budget fallback ---

    def test_video_eager_fallback_when_tokens_exceed_all_budgets(self):
        # T=2, 18x18 → 2*(18//2)*(18//2) = 162 tokens > max budget 64
        grid_thw = [[2, 18, 18]]
        mm_kwargs = _make_video_mm_kwargs(grid_thw, self.device, self.dtype)
        result = self.mgr.execute(mm_kwargs)
        assert result is not None
        assert len(result) == 1
        assert result[0].shape == (162, _HIDDEN)
        assert self.mgr.graph_misses == 1

    # --- counters ---

    def test_video_hit_counter_increments_by_num_videos(self):
        grid_thw = [[2, 4, 4], [1, 4, 4]]
        mm_kwargs = _make_video_mm_kwargs(grid_thw, self.device, self.dtype)
        self.mgr.execute(mm_kwargs)
        assert self.mgr.graph_hits == 2

    def test_video_miss_counter_increments_for_oversized_video(self):
        grid_thw = [[2, 18, 18]]  # 162 tokens > 64
        mm_kwargs = _make_video_mm_kwargs(grid_thw, self.device, self.dtype)
        self.mgr.execute(mm_kwargs)
        assert self.mgr.graph_misses == 1

    # --- image and video sharing the same manager ---

    def test_image_and_video_share_manager(self):
        """Image and video inputs can both be executed through the same manager."""
        img_grid = [[1, 4, 4], [1, 4, 4]]
        img_result = self.mgr.execute(
            _make_mm_kwargs(img_grid, self.device, self.dtype)
        )

        vid_grid = [[2, 4, 4]]
        vid_result = self.mgr.execute(
            _make_video_mm_kwargs(vid_grid, self.device, self.dtype)
        )

        assert len(img_result) == 2
        assert len(vid_result) == 1
        assert img_result[0].shape == (4, _HIDDEN)
        assert vid_result[0].shape == (8, _HIDDEN)


# ---------------------------------------------------------------------------
# __init__ invariant validation tests (no GPU required)
# ---------------------------------------------------------------------------


class TestInitInvariantValidation:
    """Ensure max_batch_size <= min(token_budgets) for all config paths."""

    def _make_mgr(
        self,
        token_budgets=None,
        max_mm_items=0,
        min_budget=4,
        max_budget=128,
    ):
        vllm_config = _MockVllmConfig(token_budgets, max_mm_items)
        model = _MockModel(min_budget, max_budget)
        return EncoderCudaGraphManager(
            vllm_config=vllm_config,
            device=torch.device("cpu"),
            dtype=torch.float32,
            model=model,
        )

    # --- Finding 1: fully auto-inferred ---

    def test_auto_inferred_invariant_holds(self):
        mgr = self._make_mgr(min_budget=64, max_budget=16384)
        assert mgr.max_batch_size <= min(mgr.token_budgets)

    def test_auto_inferred_small_range(self):
        mgr = self._make_mgr(min_budget=4, max_budget=128)
        assert mgr.max_batch_size <= min(mgr.token_budgets)

    # --- Finding 2: fully user-specified, bad combo ---

    def test_user_specified_bad_combo_raises(self):
        with pytest.raises(ValueError, match="must be <= smallest token budget"):
            self._make_mgr(token_budgets=[64], max_mm_items=256)

    def test_user_specified_valid_combo(self):
        mgr = self._make_mgr(token_budgets=[64, 128], max_mm_items=32)
        assert mgr.max_batch_size == 32
        assert mgr.token_budgets == [64, 128]

    def test_user_specified_exact_boundary(self):
        # max_mm_items == min(budgets) is OK (per_image_output = 1)
        mgr = self._make_mgr(token_budgets=[64, 128], max_mm_items=64)
        assert mgr.max_batch_size == 64

    # --- Finding 3: user provides only max_mm_items ---

    def test_user_max_mm_items_only_adjusts_budgets(self):
        # model min_budget=64, user max_mm_items=128 → budgets start at 128
        mgr = self._make_mgr(max_mm_items=128, min_budget=64, max_budget=16384)
        assert mgr.max_batch_size == 128
        assert min(mgr.token_budgets) >= 128

    def test_user_max_mm_items_above_max_budget(self):
        mgr = self._make_mgr(max_mm_items=256, min_budget=64, max_budget=128)
        assert mgr.max_batch_size == 128
        assert mgr.token_budgets == [128]

    def test_user_max_mm_items_smaller_than_min_budget(self):
        # max_mm_items=2, model min=4 → budgets start at 4 (>= 2), OK
        mgr = self._make_mgr(max_mm_items=2, min_budget=4, max_budget=128)
        assert mgr.max_batch_size == 2
        assert min(mgr.token_budgets) >= 2

    # --- Finding 4: user provides only budgets ---

    def test_user_budgets_only_caps_max_batch_size(self):
        # user budgets start at 32, model min_budget=64
        # without fix: max_batch_size = min(128//64, 64) = 2 → OK
        # but if user budgets=[16, 64]:
        # without fix: max_batch_size = min(128//4, 4) = 4 > 16? No.
        # Let's use a case that triggers it:
        # model min=64, max=16384 → max_budget//min_budget = 256
        # user budgets=[32, 64] → min = 32
        # without fix: max_batch_size = min(256, 64) = 64 > 32 → BUG
        # with fix: max_batch_size = min(256, 32) = 32 → OK
        mgr = self._make_mgr(token_budgets=[32, 64], min_budget=64, max_budget=16384)
        assert mgr.max_batch_size <= min(mgr.token_budgets)
        assert mgr.max_batch_size == 32

    # --- Finding 5/6: bad model budget range ---

    def test_zero_min_budget_raises(self):
        with pytest.raises(ValueError, match="Both must be positive"):
            self._make_mgr(min_budget=0, max_budget=128)

    def test_negative_max_budget_raises(self):
        with pytest.raises(ValueError, match="Both must be positive"):
            self._make_mgr(min_budget=4, max_budget=-1)

    def test_min_greater_than_max_raises(self):
        with pytest.raises(ValueError, match="min_budget=200 > max_budget=100"):
            self._make_mgr(min_budget=200, max_budget=100)

    # --- Finding 7: user-provided budgets with non-positive values ---

    def test_user_budgets_zero_raises(self):
        """Non-positive budgets should be caught at config validation."""
        from vllm.config.compilation import CompilationConfig

        with pytest.raises(ValueError, match="must be positive"):
            CompilationConfig(encoder_cudagraph_token_budgets=[0, 128])

    def test_user_budgets_negative_raises(self):
        from vllm.config.compilation import CompilationConfig

        with pytest.raises(ValueError, match="must be positive"):
            CompilationConfig(encoder_cudagraph_token_budgets=[-1, 64])

    @pytest.mark.parametrize("max_token_budget", [0, -1])
    def test_invalid_max_token_budget_rejected_before_model_load(
        self, max_token_budget, tmp_path
    ):
        """Reject invalid caps before inspecting the empty model directory."""
        from vllm import LLM

        with pytest.raises(
            ValueError, match="encoder_cudagraph_max_token_budget must be positive"
        ):
            LLM(
                model=str(tmp_path),
                compilation_config={
                    "cudagraph_mm_encoder": True,
                    "encoder_cudagraph_max_token_budget": max_token_budget,
                },
            )

    @pytest.mark.parametrize("max_token_budget", [None, 1, 5120])
    def test_valid_max_token_budget_preserved(self, max_token_budget):
        from vllm.config.compilation import CompilationConfig

        config = CompilationConfig(encoder_cudagraph_max_token_budget=max_token_budget)
        assert config.encoder_cudagraph_max_token_budget == max_token_budget


# ---------------------------------------------------------------------------
# FlashInfer cu_seqlens replay padding (no GPU required)
# ---------------------------------------------------------------------------


class TestFlashInferCuSeqlensPadding:
    """A replay pads its cu_seqlens into the buffer captured at a larger batch
    size. The padded buffer must equal the cu_seqlens computed for the same
    inputs at the capture batch size. FlashInfer packs the q/k/o and v offsets
    into one tensor and splits it at its midpoint, so each half has to stay in
    its own half of the capture buffer."""

    HIDDEN_SIZE = 16

    def _cu_seqlens(self, flashinfer: bool, seq_lens: list[int], pad_to: int):
        import numpy as np

        from vllm.model_executor.layers.attention.mm_encoder_attention import (
            MMEncoderAttention,
        )
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        backend = (
            AttentionBackendEnum.FLASHINFER
            if flashinfer
            else AttentionBackendEnum.FLASH_ATTN
        )
        cu_seqlens = np.concatenate([[0], np.cumsum(seq_lens)]).astype(np.int32)
        cu_seqlens = np.concatenate(
            [cu_seqlens, np.full(pad_to - len(seq_lens), cu_seqlens[-1], np.int32)]
        )
        return MMEncoderAttention.maybe_recompute_cu_seqlens(
            backend,
            cu_seqlens,
            self.HIDDEN_SIZE,
            1,
            torch.device("cpu"),
        )

    @staticmethod
    def _padding_fn(model: str, flashinfer: bool):
        from vllm.model_executor.models.glm4_1v import (
            Glm4vForConditionalGeneration,
        )
        from vllm.model_executor.models.kimi_k25 import (
            KimiK25ForConditionalGeneration,
        )
        from vllm.model_executor.models.qwen2_vl import (
            Qwen2VLForConditionalGeneration,
        )
        from vllm.model_executor.models.qwen3_vl import (
            Qwen3VLForConditionalGeneration,
        )
        from vllm.models.kimi_k3.nvidia.model import KimiK3ForConditionalGeneration
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        backend = (
            AttentionBackendEnum.FLASHINFER
            if flashinfer
            else AttentionBackendEnum.FLASH_ATTN
        )
        if model.startswith("kimi"):
            cls = {
                "kimi_k25": KimiK25ForConditionalGeneration,
                "kimi_k3": KimiK3ForConditionalGeneration,
            }[model]
            attn = SimpleNamespace(attn_backend=backend)
            encoder = SimpleNamespace(blocks=[SimpleNamespace(attn=attn)])
            stub = SimpleNamespace(
                vision_tower=SimpleNamespace(encoder=encoder),
                config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=8)),
                hidden_size=8,
            )
        else:
            cls = {
                "qwen2_vl": Qwen2VLForConditionalGeneration,
                "qwen3_vl": Qwen3VLForConditionalGeneration,
                "glm4v": Glm4vForConditionalGeneration,
            }[model]
            stub = SimpleNamespace(
                is_multimodal_pruning_enabled=False,
                get_max_frames_per_video=lambda: 16,
                visual=SimpleNamespace(attn_backend=backend, out_hidden_size=8),
            )
        config = cls.get_encoder_cudagraph_config(cast(Any, stub))
        # Same lookup as EncoderCudaGraphManager replay.
        return EncoderCudaGraphManager._get_padding_logic(config, "cu_seqlens")

    # (seq_lens, replay batch size, capture batch size). The FlashInfer batch
    # buckets are 8, 16, 32 and 64.
    CASES = [
        ([49], 2, 16),  # bucket 8 replayed into bucket 16
        ([49, 196], 2, 16),
        ([64] * 9, 9, 32),  # bucket 16 replayed into bucket 32
        ([49] * 3, 3, 8),  # same bucket
        ([49], 1, 9),  # Kimi-K2.5: unpadded replay into max_batch_size + 1
    ]

    @pytest.mark.parametrize(
        ("model", "flashinfer"),
        [
            *(
                (m, fi)
                for m in ("qwen3_vl", "glm4v", "kimi_k25", "kimi_k3")
                for fi in (True, False)
            ),
            ("qwen2_vl", False),  # no FlashInfer ViT path
        ],
    )
    @pytest.mark.parametrize(("seq_lens", "replay_batch", "capture_batch"), CASES)
    def test_replay_padding_matches_capture_size_metadata(
        self,
        model: str,
        flashinfer: bool,
        seq_lens: list[int],
        replay_batch: int,
        capture_batch: int,
    ):
        capture = self._cu_seqlens(flashinfer, [49] * capture_batch, capture_batch)
        replay = self._cu_seqlens(flashinfer, seq_lens, replay_batch)
        want = self._cu_seqlens(flashinfer, seq_lens, capture_batch)
        assert want.shape == capture.shape

        buf = torch.full_like(capture, -1)
        self._padding_fn(model, flashinfer)(buf, replay)
        assert torch.equal(buf, want)

    def test_oot_attention_owns_padding(self, monkeypatch):
        from vllm.model_executor.custom_op import op_registry_oot
        from vllm.model_executor.layers.attention import MMEncoderAttention

        def oot_padding(dst: torch.Tensor, src: torch.Tensor) -> None:
            pass

        class OOTMMEncoderAttention(MMEncoderAttention):
            @classmethod
            def get_cu_seqlens_padding_logics(cls, attn_backend, *keys):
                return dict.fromkeys(keys, oot_padding)

        monkeypatch.setitem(
            op_registry_oot, MMEncoderAttention.__name__, OOTMMEncoderAttention
        )
        assert self._padding_fn("qwen3_vl", flashinfer=False) is oot_padding


# ---------------------------------------------------------------------------
# Default budget table (no GPU required)
# ---------------------------------------------------------------------------


class TestDefaultBudgetTable:
    """The subdivided budget table is the default for every model."""

    def _make_mgr(
        self,
        token_budgets=None,
        max_mm_items: int = 0,
        min_budget: int = 64,
        max_budget: int = 16384,
        max_token_budget: int | None = None,
    ):
        vllm_config = _MockVllmConfig(token_budgets, max_mm_items, max_token_budget)
        model = _MockModel(min_budget, max_budget)
        return EncoderCudaGraphManager(
            vllm_config=vllm_config,
            device=torch.device("cpu"),
            dtype=torch.float32,
            model=model,
        )

    def test_default_is_subdivided_table(self):
        mgr = self._make_mgr()
        assert mgr.token_budgets == EncoderCudaGraphManager._generate_budgets(64, 16384)
        assert len(mgr.token_budgets) == 49

    def test_max_token_budget_caps_auto_budgets(self):
        mgr = self._make_mgr(max_token_budget=5120)
        assert mgr.token_budgets == EncoderCudaGraphManager._generate_budgets(
            64, 16384, cap=5120
        )
        assert mgr.token_budgets[-1] == 5120

    def test_user_budgets_ignore_max_token_budget(self):
        mgr = self._make_mgr(token_budgets=[64, 8192], max_token_budget=5120)
        assert mgr.token_budgets == [64, 8192]

    def test_user_max_mm_items_only_still_subdivided(self):
        mgr = self._make_mgr(max_mm_items=128)
        assert mgr.max_batch_size == 128
        assert mgr.token_budgets == EncoderCudaGraphManager._generate_budgets(
            128, 16384
        )

    def test_user_budgets_override_default_table(self):
        mgr = self._make_mgr(token_budgets=[64, 256])
        assert mgr.token_budgets == [64, 256]


# ---------------------------------------------------------------------------
# Cross-budget buffer sharing (GPU): the manager shares prefix-compatible
# capture buffers with no model cooperation
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_DEVICE_GRAPH, reason="Requires CUDA, ROCm or XPU graph")
class TestSharedCaptureBuffers:
    """All budgets capture into prefix views of one max-size buffer set."""

    def setup_method(self):
        self.device = torch.device(current_platform.device_type, 0)
        self.dtype = torch.float16
        self.model = SimpleMockViTModel().to(self.device).half()
        self.mgr = _make_manager_for_gpu(
            self.model, _BUDGETS, _MAX_BATCH, self.device, self.dtype
        )
        self.graph_pool = current_platform.graph_pool_handle()
        self.mgr.capture(graph_pool=self.graph_pool)

    def test_input_buffers_share_one_storage(self):
        metas = list(self.mgr.budget_graphs["default"].values())
        assert len(metas) == len(_BUDGETS)
        for key in ("pixel_values", "dummy_buf"):
            storages = {
                m.input_buffers[key].untyped_storage().data_ptr() for m in metas
            }
            assert len(storages) == 1

    def test_small_budget_buffers_are_prefix_views(self):
        small = self.mgr.budget_graphs["default"][_BUDGETS[0]]
        large = self.mgr.budget_graphs["default"][_BUDGETS[-1]]
        for key in ("pixel_values", "dummy_buf"):
            assert small.input_buffers[key].shape[0] < large.input_buffers[key].shape[0]
            # Views start at the head of the shared buffer.
            assert (
                small.input_buffers[key].data_ptr()
                == large.input_buffers[key].data_ptr()
            )

    def test_output_buffers_share_storage_with_prefix_slice(self):
        by_budget = {
            m.token_budget: m for m in self.mgr.budget_graphs["default"].values()
        }
        storages = {
            m.output_buffer.untyped_storage().data_ptr() for m in by_budget.values()
        }
        assert len(storages) == 1
        small = by_budget[_BUDGETS[0]].output_buffer
        large = by_budget[_BUDGETS[-1]].output_buffer
        assert 0 < small.shape[0] < large.shape[0]
        assert small.data_ptr() == large.data_ptr()

    def test_replay_large_then_small_no_contamination(self):
        # Alternate large-budget and small-budget batches; every output must
        # match the eager forward despite the graphs sharing buffers.
        for grid_thw in ([[1, 8, 8], [1, 8, 8]], [[1, 4, 4]], [[1, 8, 8]]):
            mm_kwargs = _make_mm_kwargs(grid_thw, self.device, self.dtype)
            expected = self.model.encoder_eager_forward(mm_kwargs).split(
                [t * (h // 2) * (w // 2) for t, h, w in grid_thw]
            )
            outputs = self.mgr.execute(mm_kwargs)
            assert len(outputs) == len(grid_thw)
            for actual, eager in zip(outputs, expected):
                torch.testing.assert_close(actual, eager)
        assert self.mgr.graph_hits == 4

    def test_replay_without_shared_buffer_raises(self):
        # Smaller budgets overwrote dummy_buf's capture-time contents, so a
        # replay that leaves it out must fail loudly.
        prepare = self.model.prepare_encoder_cudagraph_replay_buffers

        def without_dummy_buf(*args, **kwargs):
            replay = prepare(*args, **kwargs)
            replay.values["dummy_buf"] = None
            return replay

        mm_kwargs = _make_mm_kwargs([[1, 4, 4]], self.device, self.dtype)
        with (
            patch.object(
                self.model,
                "prepare_encoder_cudagraph_replay_buffers",
                side_effect=without_dummy_buf,
            ),
            pytest.raises(RuntimeError, match="'dummy_buf' is shared"),
        ):
            self.mgr.execute(mm_kwargs)

    def test_clear_releases_shared_buffers(self):
        self.mgr.clear()
        assert self.mgr._shared_input_buffers == {}
        assert self.mgr._shared_output_buffers == {}
        assert self.mgr._shared_input_keys == {}


class VarShapeMockViTModel(SimpleMockViTModel):
    """Adds capture buffers that exercise the sharing fallback.

    `scalar` is 0-dim and holds its budget, and `odd_buf` changes its
    trailing dimension per budget; both must keep their own allocation.
    """

    def prepare_encoder_cudagraph_capture_inputs(
        self,
        token_budget: int,
        max_batch_size: int,
        max_frames_per_batch: int,
        device: torch.device,
        dtype: torch.dtype,
        path: str = "default",
        axis_keys: tuple[Hashable, ...] | None = None,
    ) -> EncoderCudaGraphCaptureInputs:
        inputs = super().prepare_encoder_cudagraph_capture_inputs(
            token_budget,
            max_batch_size,
            max_frames_per_batch,
            device,
            dtype,
            path,
            axis_keys,
        )
        n_rows = inputs.values["pixel_values"].shape[0]
        inputs.values["scalar"] = torch.full(
            (), float(token_budget), device=device, dtype=torch.float32
        )
        inputs.values["odd_buf"] = torch.zeros(
            n_rows, token_budget, device=device, dtype=dtype
        )
        return inputs


@pytest.mark.skipif(not HAS_DEVICE_GRAPH, reason="Requires CUDA, ROCm or XPU graph")
class TestSharedBufferFallback:
    """Non-prefix-compatible buffers keep their own per-budget allocation."""

    def setup_method(self):
        self.device = torch.device(current_platform.device_type, 0)
        self.dtype = torch.float16
        self.model = VarShapeMockViTModel().to(self.device).half()
        self.mgr = _make_manager_for_gpu(
            self.model, _BUDGETS, _MAX_BATCH, self.device, self.dtype
        )
        self.graph_pool = current_platform.graph_pool_handle()
        self.mgr.capture(graph_pool=self.graph_pool)

    def test_scalar_buffers_keep_own_value(self):
        metas = list(self.mgr.budget_graphs["default"].values())
        assert [float(m.input_buffers["scalar"]) for m in metas] == [
            float(m.token_budget) for m in metas
        ]

    def test_incompatible_trailing_dim_keeps_own_allocation(self):
        metas = list(self.mgr.budget_graphs["default"].values())
        storages = {
            m.input_buffers["odd_buf"].untyped_storage().data_ptr() for m in metas
        }
        assert len(storages) == len(_BUDGETS)
        # Prefix-compatible keys of the same model are still shared.
        shared = {
            m.input_buffers["pixel_values"].untyped_storage().data_ptr() for m in metas
        }
        assert len(shared) == 1

    def test_replay_matches_eager(self):
        grid_thw = [[1, 8, 8], [1, 4, 4]]
        mm_kwargs = _make_mm_kwargs(grid_thw, self.device, self.dtype)
        expected = self.model.encoder_eager_forward(mm_kwargs).split(
            [t * (h // 2) * (w // 2) for t, h, w in grid_thw]
        )
        outputs = self.mgr.execute(mm_kwargs)
        for actual, eager in zip(outputs, expected):
            torch.testing.assert_close(actual, eager)


def test_step3_vl_postprocess_clones_global_only_item():
    """With clone=True, an image without local patches must not alias the
    global graph output, which later replays overwrite."""
    from vllm.model_executor.models.step3_vl import Step3VLForConditionalGeneration

    model = SimpleNamespace(img_output_tokens=4, patch_output_tokens=1)
    global_out = torch.randn(4, _HIDDEN)
    dest: dict[int, torch.Tensor] = {}
    Step3VLForConditionalGeneration.postprocess_encoder_output(
        model,
        {"global": global_out},
        indices=[0],
        per_item_out_tokens=[],
        dest=dest,
        clone=True,
        batch_mm_kwargs={"num_patches": [0]},
    )
    assert torch.equal(dest[0], global_out)
    assert dest[0].data_ptr() != global_out.data_ptr()


class TestKimiVLCaptureMaxSeqlen:
    """Kimi-VL bakes max_seqlen into the graph at capture. MoonViT attention
    runs on pre-merge patches, so it must cover the patches of one image that
    uses the whole token budget."""

    @staticmethod
    def _captured_max_seqlen(token_budget: int, max_batch_size: int) -> int:
        from vllm.model_executor.models.kimi_vl import (
            KimiVLForConditionalGeneration as KimiVL,
        )

        def prepare_encoder_metadata(grid_hws_list, *, max_seqlen_override, **_):
            return {"max_seqlen": torch.tensor(max_seqlen_override)}

        fake = SimpleNamespace(
            config=SimpleNamespace(
                vision_config=SimpleNamespace(merge_kernel_size=(2, 2), patch_size=14)
            ),
            vision_tower=SimpleNamespace(
                patch_embed=SimpleNamespace(
                    input_norm=SimpleNamespace(input_dtype=None)
                ),
                encoder=SimpleNamespace(
                    rope_2d=SimpleNamespace(max_height=512, max_width=512)
                ),
                prepare_encoder_metadata=prepare_encoder_metadata,
            ),
        )
        inputs = KimiVL.prepare_encoder_cudagraph_capture_inputs(
            cast(Any, fake),
            token_budget,
            max_batch_size,
            0,
            torch.device("cpu"),
            torch.float32,
        )
        return int(inputs.values["max_seqlen"])

    @pytest.mark.parametrize("token_budget", [64, 256, 1024])
    def test_covers_one_image_using_the_whole_budget(self, token_budget):
        # One image of token_budget merged tokens has token_budget * 2 * 2 patches.
        full_budget_image_patches = token_budget * 2 * 2
        assert self._captured_max_seqlen(token_budget, 4) >= full_budget_image_patches


# ---------------------------------------------------------------------------
# Qwen3-Omni audio encoder
# ---------------------------------------------------------------------------


_SMALL_QWEN3_OMNI_AUDIO_CONFIG: dict[str, Any] = {
    "d_model": 128,
    "encoder_layers": 2,
    "encoder_attention_heads": 2,
    "encoder_ffn_dim": 256,
    "downsample_hidden_size": 32,
    "output_dim": 96,
}


def _make_qwen3_omni_audio_host(device: torch.device, dtype: torch.dtype):
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
        Qwen3OmniMoeAudioEncoderConfig,
        Qwen3OmniMoeThinkerConfig,
    )

    from vllm.model_executor.models.qwen3_omni_moe_thinker import (
        Qwen3OmniMoeAudioEncoder,
        Qwen3OmniMoeAudioEncoderCudaGraphMixin,
        Qwen3OmniMoeConditionalGenerationMixin,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    class _Qwen3OmniAudioHost(
        Qwen3OmniMoeAudioEncoderCudaGraphMixin,
        Qwen3OmniMoeConditionalGenerationMixin,
    ):
        def __init__(self, audio_tower, config):
            self.audio_tower = audio_tower
            self.config = config

    # Real defaults for the chunk/window sizes; small widths and depth.
    audio_config = Qwen3OmniMoeAudioEncoderConfig(**_SMALL_QWEN3_OMNI_AUDIO_CONFIG)
    torch.manual_seed(0)
    with set_default_torch_dtype(dtype), torch.device(device):
        audio_tower = Qwen3OmniMoeAudioEncoder(audio_config)
    audio_tower.requires_grad_(False)
    for param in audio_tower.parameters():
        param.normal_(0.0, 0.05)
    config = Qwen3OmniMoeThinkerConfig(audio_config=audio_config.to_dict())
    return _Qwen3OmniAudioHost(audio_tower.eval(), config)


def _make_audio_mm_kwargs(
    feature_lens: list[int], device: torch.device, dtype: torch.dtype
) -> dict[str, Any]:
    return {
        "input_audio_features": torch.randn(
            128, sum(feature_lens), device=device, dtype=dtype
        ),
        "audio_feature_lengths": torch.tensor(feature_lens),
        "feature_attention_mask": (
            torch.arange(max(feature_lens))[None, :]
            < torch.tensor(feature_lens)[:, None]
        ),
    }


class TestQwen3OmniAudioEncoderCudaGraphMixin:
    """Host-side logic of the Qwen3-Omni audio tower integration."""

    @pytest.fixture(autouse=True)
    def _host(self, dist_init):
        self.host = _make_qwen3_omni_audio_host(torch.device("cpu"), torch.float32)
        self.tower = self.host.audio_tower

    def test_window_is_n_window_infer_frames(self):
        # n_window=50 -> 100-frame chunks of 13 tokens; 800 frames per window.
        assert self.tower.window_aftercnn == 13 * 8

    def test_metadata_splits_items_into_windows(self):
        metadata = self.tower.prepare_encoder_metadata([250, 13, 104])
        assert metadata["cu_seqlens"].tolist() == [0, 104, 208, 250, 263, 367]

    def test_metadata_pads_with_empty_windows(self):
        metadata = self.tower.prepare_encoder_metadata(
            [250], max_num_windows=6, max_seqlen_override=104
        )
        assert metadata["cu_seqlens"].tolist() == [0, 104, 208, 250, 250, 250, 250]

    def test_item_specs_match_encoder_output_lengths(self):
        from vllm.model_executor.models.qwen3_omni_moe_thinker import (
            _get_feat_extract_output_lengths,
        )

        feature_lens = [1000, 250, 37]
        mm_kwargs = _make_audio_mm_kwargs(
            feature_lens, torch.device("cpu"), torch.float32
        )
        specs = self.host.get_encoder_cudagraph_item_specs(mm_kwargs)
        expected = _get_feat_extract_output_lengths(torch.tensor(feature_lens))
        assert [s.input_size for s in specs] == feature_lens
        assert [s.output_tokens for s in specs] == expected.tolist()

    def test_select_items_slices_features_per_item(self):
        feature_lens = [1000, 250, 37]
        mm_kwargs = _make_audio_mm_kwargs(
            feature_lens, torch.device("cpu"), torch.float32
        )
        features = mm_kwargs["input_audio_features"]
        selected = self.host.select_encoder_cudagraph_items(mm_kwargs, [2, 0])
        assert selected["audio_feature_lengths"].tolist() == [37, 1000]
        assert selected["feature_attention_mask"].sum(-1).tolist() == [37, 1000]
        torch.testing.assert_close(
            selected["input_audio_features"],
            torch.cat([features[:, 1250:1287], features[:, :1000]], dim=-1),
            rtol=0,
            atol=0,
        )

    @pytest.mark.parametrize("token_budget", [104, 1000, 5120])
    def test_capture_windows_cover_any_replay(self, token_budget):
        max_batch_size = 8
        capture = self.host.prepare_encoder_cudagraph_capture_inputs(
            token_budget, max_batch_size, 0, torch.device("cpu"), torch.float32
        )
        capture_windows = capture.values["cu_seqlens"].numel()
        assert capture.values["hidden_states"].shape == (token_budget, 128)
        # Worst case: every item has one partial window.
        lens = [1] * (max_batch_size - 1) + [token_budget - max_batch_size + 1]
        replay = self.tower.prepare_encoder_metadata(lens)
        assert replay["cu_seqlens"].numel() <= capture_windows


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA graphs")
class TestQwen3OmniAudioEncoderCudaGraphReplay:
    """Graph replay matches the eager audio tower on the same inputs."""

    @pytest.fixture(autouse=True)
    def _host(self, dist_init, workspace_init):
        self.device = torch.device("cuda", 0)
        self.dtype = torch.bfloat16
        self.host = _make_qwen3_omni_audio_host(self.device, self.dtype)
        self.mgr = _make_manager_for_gpu(
            cast(Any, self.host), [104, 512, 1024], 8, self.device, self.dtype
        )
        self.mgr.capture(graph_pool=current_platform.graph_pool_handle())

    def _eager(self, mm_kwargs: dict[str, Any]) -> list[torch.Tensor]:
        lens = [
            s.output_tokens
            for s in self.host.get_encoder_cudagraph_item_specs(mm_kwargs)
        ]
        return list(self.host.encoder_eager_forward(mm_kwargs).split(lens))

    def test_audio_modality_is_graphed(self):
        assert self.mgr.config.modalities == ["audio"]
        assert self.mgr.supports_batch(
            "audio", _make_audio_mm_kwargs([100], self.device, self.dtype)
        )

    @pytest.mark.parametrize(
        "feature_lens",
        [[100], [37], [3000, 250, 37], [1600, 1600, 801, 100, 99, 1, 2, 3]],
    )
    def test_replay_matches_eager(self, feature_lens):
        mm_kwargs = _make_audio_mm_kwargs(feature_lens, self.device, self.dtype)
        expected = self._eager(mm_kwargs)
        misses = self.mgr.graph_misses
        result = self.mgr.execute(mm_kwargs)
        assert self.mgr.graph_misses == misses
        assert result is not None and len(result) == len(expected)
        for out, ref in zip(result, expected):
            torch.testing.assert_close(out, ref)

    def test_replay_does_not_read_stale_rows(self):
        # A large batch leaves its rows in the shared buffers; a smaller
        # replay through the same graph must not attend to them.
        big = _make_audio_mm_kwargs([3000, 3000], self.device, self.dtype)
        small = _make_audio_mm_kwargs([900], self.device, self.dtype)
        self.mgr.execute(big)
        result = self.mgr.execute(small)
        assert result is not None
        torch.testing.assert_close(result[0], self._eager(small)[0])

    @pytest.mark.parametrize(
        "feature_lens", [[10000], [100, 10000, 250], [100, 250] * 5]
    )
    def test_oversized_batch_falls_back_to_eager(self, feature_lens):
        """Overflow preserves clip order, independent storage, and output lifetime."""
        mm_kwargs = _make_audio_mm_kwargs(feature_lens, self.device, self.dtype)
        expected = self._eager(mm_kwargs)
        misses = self.mgr.graph_misses
        result = self.mgr.execute(mm_kwargs)
        assert self.mgr.graph_misses == misses + len(feature_lens)
        assert result is not None and len(result) == len(expected)
        self.mgr.execute(_make_audio_mm_kwargs([100], self.device, self.dtype))
        for out, ref in zip(result, expected):
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
            assert out.untyped_storage().nbytes() == out.numel() * out.element_size()


# ---------------------------------------------------------------------------
# Multi-tower encoder CUDA graphs
# ---------------------------------------------------------------------------


class _ConfigurableTower(_MockModel):
    """Protocol implementation with configurable modalities for CPU tests."""

    def __init__(
        self,
        modalities: list[str],
        min_budget: int = 4,
        max_budget: int = 128,
    ):
        super().__init__(min_budget=min_budget, max_budget=max_budget)
        self._modalities = modalities

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        return EncoderCudaGraphConfig(
            modalities=list(self._modalities),
            buffer_keys=["dummy_buf"],
            out_hidden_size=32,
        )

    def get_encoder_cudagraph_budget_range(self, vllm_config):
        assert self._modalities, "inactive towers must not be initialized"
        return super().get_encoder_cudagraph_budget_range(vllm_config)


class _MultiTowerModel:
    supports_multi_tower_encoder_cudagraph = True

    def __init__(self, towers: list[_ConfigurableTower]):
        self._towers = towers

    def get_encoder_cudagraph_towers(self):
        return self._towers


def _make_encoder_vllm_config(
    model_dir,
    dtype: torch.dtype = torch.float32,
    *,
    token_budgets: list[int] | None = None,
    max_vision_items: int = 0,
    max_frames_per_batch: int | None = None,
    limit_mm_per_prompt: dict[str, int] | None = None,
    mm_encoder_attn_backend: str | None = None,
    skip_tokenizer_init: bool = False,
):
    from vllm.config import CompilationConfig, ModelConfig, VllmConfig

    mc_kwargs: dict[str, Any] = {
        "model": str(model_dir),
        "dtype": "bfloat16" if dtype == torch.bfloat16 else "float32",
        "max_model_len": 2048,
        "limit_mm_per_prompt": limit_mm_per_prompt or {},
        "skip_tokenizer_init": skip_tokenizer_init,
    }
    if mm_encoder_attn_backend is not None:
        mc_kwargs["mm_encoder_attn_backend"] = mm_encoder_attn_backend
    return VllmConfig(
        model_config=ModelConfig(**mc_kwargs),
        compilation_config=CompilationConfig(
            cudagraph_mm_encoder=True,
            encoder_cudagraph_token_budgets=token_budgets or [104, 256],
            encoder_cudagraph_max_vision_items_per_batch=max_vision_items,
            encoder_cudagraph_max_frames_per_batch=max_frames_per_batch,
        ),
    )


class TestMultiTowerEncoderCudaGraphManager:
    """Factory and routing logic for `MultiTowerEncoderCudaGraphManager`."""

    @pytest.fixture
    def vllm_config(self, tmp_path):
        from transformers import Gemma3Config

        Gemma3Config(architectures=["Gemma3ForConditionalGeneration"]).save_pretrained(
            tmp_path
        )
        return _make_encoder_vllm_config(
            tmp_path, token_budgets=[16, 32], skip_tokenizer_init=True
        )

    def test_returns_none_when_all_towers_inactive(self, vllm_config):
        """A multi-tower model whose towers have no graph modalities gets no manager."""
        empty_model = _MultiTowerModel([_ConfigurableTower([]), _ConfigurableTower([])])
        assert (
            create_encoder_cudagraph_manager(
                vllm_config, torch.device("cpu"), torch.float32, empty_model
            )
            is None
        )

    def test_skips_inactive_towers_and_routes_modalities(self, vllm_config):
        """Active towers get one manager shared by their modalities; inactive
        towers are never initialized and unknown/precomputed inputs stay eager."""
        active_model = _MultiTowerModel(
            [
                _ConfigurableTower([]),
                _ConfigurableTower(["audio"], min_budget=16, max_budget=64),
                _ConfigurableTower(["image", "video"], min_budget=8, max_budget=64),
            ]
        )
        multi = create_encoder_cudagraph_manager(
            vllm_config, torch.device("cpu"), torch.float32, active_model
        )
        assert isinstance(multi, MultiTowerEncoderCudaGraphManager)
        assert [mgr.config.modalities for mgr in multi.managers] == [
            ["audio"],
            ["image", "video"],
        ]
        assert multi.get_num_graphs_to_capture() == 4
        assert multi.supports_batch("video", {})
        assert not multi.supports_batch("image", {"image_embeds": None})
        assert not multi.supports_batch("other", {})


# ---------------------------------------------------------------------------
# Qwen3-Omni dual-tower encoder CUDA graph integration
# ---------------------------------------------------------------------------


def _write_small_qwen3_omni_model_dir(model_dir, *, with_processor: bool = False):
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
        Qwen3OmniMoeThinkerConfig,
    )

    out_dim = _SMALL_QWEN3_OMNI_AUDIO_CONFIG["output_dim"]
    Qwen3OmniMoeThinkerConfig(
        audio_config=_SMALL_QWEN3_OMNI_AUDIO_CONFIG,
        vision_config={
            "depth": 2,
            "hidden_size": 288,
            "intermediate_size": 256,
            "num_heads": 4,
            "patch_size": 4,
            "out_hidden_size": out_dim,
            "deepstack_visual_indexes": [0, 1],
            "image_size": 16,
            "apply_vit_abs_pos_embed": True,
        },
        text_config={
            "vocab_size": 256,
            "hidden_size": out_dim,
            "moe_intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 24,
            "num_experts": 2,
            "num_experts_per_tok": 1,
        },
        architectures=["Qwen3OmniMoeThinkerForConditionalGeneration"],
    ).save_pretrained(model_dir)
    if with_processor:
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import (
            Qwen2VLImageProcessor,
            Qwen2VLVideoProcessor,
            Qwen3OmniMoeProcessor,
            TokenizersBackend,
            WhisperFeatureExtractor,
        )

        special_tokens = {
            "image_token": "<|image_pad|>",
            "audio_token": "<|audio_pad|>",
            "video_token": "<|video_pad|>",
            "vision_bos_token": "<|vision_start|>",
            "vision_eos_token": "<|vision_end|>",
            "audio_bos_token": "<|audio_start|>",
            "audio_eos_token": "<|audio_end|>",
        }
        vocab = {t: i for i, t in enumerate(("<unk>", *special_tokens.values()))}
        tokenizer = TokenizersBackend(
            tokenizer_object=Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>")),
            unk_token="<unk>",
            extra_special_tokens=special_tokens,
        )
        proc_kwargs = {"patch_size": 4, "merge_size": 2, "temporal_patch_size": 2}
        Qwen3OmniMoeProcessor(
            image_processor=Qwen2VLImageProcessor(**proc_kwargs),
            video_processor=Qwen2VLVideoProcessor(
                **proc_kwargs, size={"shortest_edge": 64, "longest_edge": 256}
            ),
            feature_extractor=WhisperFeatureExtractor(feature_size=128),
            tokenizer=tokenizer,
        ).save_pretrained(model_dir)
    return model_dir


def _build_real_qwen3_omni_thinker(
    model_dir,
    device: torch.device,
    dtype: torch.dtype,
    **config_kwargs: Any,
):
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.models.qwen3_omni_moe_thinker import (
        Qwen3OmniMoeThinkerForConditionalGeneration as Thinker,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    vllm_config = _make_encoder_vllm_config(model_dir, dtype, **config_kwargs)
    torch.manual_seed(0)
    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(dtype),
        torch.device(device),
    ):
        model = Thinker(  # ty: ignore[abstract-class-instantiation]
            vllm_config=vllm_config
        )
        model = model.to(device).eval()
        model.requires_grad_(False)
        for p in model.parameters():
            p.normal_(0.0, 0.05)
    return model, vllm_config


def _make_qwen3_omni_vision_mm_kwargs(
    modality: str, grid_thw: list[list[int]], device: torch.device
) -> dict[str, Any]:
    num_patches = sum(t * h * w for t, h, w in grid_thw)
    pv_key = "pixel_values" if modality == "image" else "pixel_values_videos"
    return {
        pv_key: torch.randint(
            0, 256, (num_patches, 3 * 2 * 4 * 4), device=device, dtype=torch.uint8
        ),
        f"{modality}_grid_thw": torch.tensor(grid_thw),
    }


def test_qwen3_omni_audio_disabled_init(dist_init, tmp_path):
    """`limit_mm_per_prompt={"audio": 0}` builds the audio tower on the meta
    device; disabled and `TORCH_SDPA` adapters report no graph modalities."""
    from vllm.model_executor.models.utils import StageMissingLayer

    model, _ = _build_real_qwen3_omni_thinker(
        _write_small_qwen3_omni_model_dir(tmp_path),
        torch.device("cpu"),
        torch.float32,
        limit_mm_per_prompt={"audio": 0},
        mm_encoder_attn_backend="TORCH_SDPA",
        skip_tokenizer_init=True,
    )
    assert isinstance(model.audio_tower, StageMissingLayer)
    audio_adapter, vision_adapter = model.get_encoder_cudagraph_towers()
    assert audio_adapter.get_encoder_cudagraph_config().modalities == []
    assert vision_adapter.get_encoder_cudagraph_config().modalities == []


def test_qwen3_omni_vision_frame_slot_cap_and_override(dist_init, tmp_path):
    """Auto-inferred vision frame slots scale down with token budget, while an
    explicit `encoder_cudagraph_max_frames_per_batch` override is honored."""
    device, dtype = torch.device("cpu"), torch.float32
    model_dir = _write_small_qwen3_omni_model_dir(tmp_path)
    common: dict[str, Any] = {
        "limit_mm_per_prompt": {"image": 2, "video": 2, "audio": 0},
        "mm_encoder_attn_backend": "TORCH_SDPA",
        "skip_tokenizer_init": True,
    }
    for override, checks in (
        (None, ((104, 512, 4), (256, 512, 8))),
        (32, ((104, 32, 32),)),
    ):
        model, _ = _build_real_qwen3_omni_thinker(
            model_dir, device, dtype, max_frames_per_batch=override, **common
        )
        _, vision_adapter = model.get_encoder_cudagraph_towers()
        for budget, max_frames, expected_slots in checks:
            inputs = vision_adapter.prepare_encoder_cudagraph_capture_inputs(
                budget, 4, max_frames, device, dtype
            )
            assert inputs.values["cu_seqlens"].numel() == expected_slots + 1


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA graphs")
class TestQwen3OmniDualTowerEncoderCudaGraph:
    """Dual-tower audio + vision CUDA graph execution on real Qwen3-Omni."""

    @pytest.fixture(autouse=True)
    def _setup(self, dist_init, workspace_init, tmp_path):
        self.device = torch.device("cuda", 0)
        self.dtype = torch.bfloat16
        self.model, vllm_config = _build_real_qwen3_omni_thinker(
            _write_small_qwen3_omni_model_dir(tmp_path, with_processor=True),
            self.device,
            self.dtype,
            limit_mm_per_prompt={"image": 2, "video": 2, "audio": 2},
            max_vision_items=4,
        )
        mgr = create_encoder_cudagraph_manager(
            vllm_config, self.device, self.dtype, self.model
        )
        assert isinstance(mgr, MultiTowerEncoderCudaGraphManager)
        self.mgr = mgr
        self.audio_mgr, self.vision_mgr = mgr.managers
        self.mgr.capture(graph_pool=current_platform.graph_pool_handle())

    def test_replay_matches_eager(self):
        """Audio and vision towers share one pool, match eager across audio,
        image, and video batches, and retain earlier outputs."""
        assert self.audio_mgr.config.modalities == ["audio"]
        assert self.vision_mgr.config.modalities == ["image", "video"]
        assert self.audio_mgr.graph_pool is self.vision_mgr.graph_pool

        batches = (
            ("audio", _make_audio_mm_kwargs([300, 150], self.device, self.dtype)),
            (
                "image",
                _make_qwen3_omni_vision_mm_kwargs(
                    "image", [[1, 4, 8], [1, 8, 8]], self.device
                ),
            ),
            ("audio", _make_audio_mm_kwargs([500], self.device, self.dtype)),
            (
                "video",
                _make_qwen3_omni_vision_mm_kwargs("video", [[3, 4, 8]], self.device),
            ),
        )
        retained: list[tuple[torch.Tensor, torch.Tensor]] = []
        with torch.inference_mode():
            for modality, mm_kwargs in batches:
                actuals = self.mgr.execute(mm_kwargs, modality=modality)
                for prev, snapshot in retained:
                    torch.testing.assert_close(prev, snapshot, rtol=0, atol=0)
                refs = self.model.embed_multimodal(**mm_kwargs)
                assert refs is not None
                for actual, ref in zip(actuals, refs, strict=True):
                    assert torch.isfinite(actual).all() and ref.abs().max() > 0
                    # Two BF16 ulps at the output scale: replay runs padded GEMMs.
                    bound = 2 * ref.abs().max().item() * 2**-7
                    torch.testing.assert_close(actual, ref, rtol=0, atol=bound)
                retained.extend((t, t.clone()) for t in actuals)
        assert (self.audio_mgr.graph_hits, self.vision_mgr.graph_hits) == (3, 3)
        assert self.audio_mgr.graph_misses == self.vision_mgr.graph_misses == 0

    def test_vision_frame_overflow_falls_back_to_eager(self):
        """Videos fitting the token budget but exceeding frame slots fall back."""
        # 40 tokens fits the 104-token budget, but 10 frames exceeds its capped slots.
        mm_kwargs = _make_qwen3_omni_vision_mm_kwargs(
            "video", [[10, 4, 4]], self.device
        )
        with torch.inference_mode():
            actuals = self.mgr.execute(mm_kwargs, modality="video")
            refs = self.model.embed_multimodal(**mm_kwargs)
        assert refs is not None
        for actual, ref in zip(actuals, refs, strict=True):
            torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        assert (self.audio_mgr.graph_hits, self.vision_mgr.graph_hits) == (0, 0)
        assert (self.audio_mgr.graph_misses, self.vision_mgr.graph_misses) == (0, 1)


# ---------------------------------------------------------------------------
# Qwen2-Audio encoder
# ---------------------------------------------------------------------------


def _make_qwen2_audio_host(device: torch.device, dtype: torch.dtype):
    from transformers.models.qwen2_audio import (
        Qwen2AudioConfig,
        Qwen2AudioEncoderConfig,
    )

    from vllm.model_executor.models.qwen2_audio import (
        Qwen2AudioEncoder,
        Qwen2AudioForConditionalGeneration,
        Qwen2AudioMultiModalProjector,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    class _Qwen2AudioHost(Qwen2AudioForConditionalGeneration):
        def __init__(self, audio_tower, multi_modal_projector, config):
            torch.nn.Module.__init__(self)
            self.audio_tower = audio_tower
            self.multi_modal_projector = multi_modal_projector
            self.config = config

        def get_max_frames_per_video(self) -> int:
            raise AssertionError("Qwen2-Audio only supports audio")

        def get_mm_lora_token_counts(self, **kwargs: object) -> tuple[int, int | None]:
            raise AssertionError("Encoder CUDA graph tests do not use MM LoRA")

    audio_config = Qwen2AudioEncoderConfig(
        num_mel_bins=128,
        d_model=128,
        encoder_layers=2,
        encoder_attention_heads=2,
        encoder_ffn_dim=256,
        max_source_positions=1500,
    )
    text_config = {"hidden_size": 96}
    torch.manual_seed(0)
    with set_default_torch_dtype(dtype), torch.device(device):
        audio_tower = Qwen2AudioEncoder(audio_config)
        projector = Qwen2AudioMultiModalProjector(
            audio_config.d_model, text_config["hidden_size"]
        )
    audio_tower.requires_grad_(False)
    projector.requires_grad_(False)
    for param in (*audio_tower.parameters(), *projector.parameters()):
        param.normal_(0.0, 0.05)
    config = Qwen2AudioConfig(
        audio_config=audio_config.to_dict(),
        text_config=text_config,
    )
    return _Qwen2AudioHost(audio_tower.eval(), projector.eval(), config)


def _make_qwen2_audio_mm_kwargs(
    feature_lens: list[int], device: torch.device, dtype: torch.dtype
) -> dict[str, Any]:
    num_audios = len(feature_lens)
    input_features = torch.randn(num_audios, 128, 3000, device=device, dtype=dtype)
    mask = torch.arange(3000)[None, :] < torch.tensor(feature_lens)[:, None]
    return {
        "input_features": input_features,
        "feature_attention_mask": mask.to(dtype=torch.long),
    }


class TestQwen2AudioEncoderCudaGraph:
    """Host-side logic of the Qwen2-Audio audio tower integration."""

    @pytest.fixture(autouse=True)
    def _host(self, dist_init):
        self.host = _make_qwen2_audio_host(torch.device("cpu"), torch.float32)
        self.tower = self.host.audio_tower

    def test_metadata_pads_with_empty_sequences(self):
        metadata = self.tower.prepare_encoder_metadata(
            [250, 100], max_num_seqs=5, max_seqlen_override=1500
        )
        assert metadata["cu_seqlens"].tolist() == [0, 250, 350, 350, 350, 350]
        assert metadata["max_seqlen"].item() == 1500

    def test_item_specs_match_encoder_output_lengths(self):
        from vllm.model_executor.models.qwen2_audio import (
            _get_feat_extract_output_lengths,
        )

        feature_lens = [3000, 1001, 250, 37]
        mm_kwargs = _make_qwen2_audio_mm_kwargs(
            feature_lens, torch.device("cpu"), torch.float32
        )
        specs = self.host.get_encoder_cudagraph_item_specs(mm_kwargs)
        _, expected = _get_feat_extract_output_lengths(torch.tensor(feature_lens))
        assert [s.input_size for s in specs] == feature_lens
        assert [s.output_tokens for s in specs] == expected.tolist()

    def test_select_items_slices_features_per_item(self):
        feature_lens = [3000, 250, 37]
        mm_kwargs = _make_qwen2_audio_mm_kwargs(
            feature_lens, torch.device("cpu"), torch.float32
        )
        selected = self.host.select_encoder_cudagraph_items(mm_kwargs, [2, 0])
        assert selected["feature_attention_mask"].sum(-1).tolist() == [37, 3000]
        torch.testing.assert_close(
            selected["input_features"],
            mm_kwargs["input_features"][[2, 0]],
            rtol=0,
            atol=0,
        )

    @pytest.mark.parametrize("token_budget", [64, 512, 2048])
    def test_capture_buffers_cover_any_replay(self, token_budget):
        max_batch_size = 8
        capture = self.host.prepare_encoder_cudagraph_capture_inputs(
            token_budget, max_batch_size, 0, torch.device("cpu"), torch.float32
        )
        max_items = min(max_batch_size, token_budget)
        assert capture.values["hidden_states"].shape == (
            2 * token_budget + max_items,
            128,
        )
        # Worst case: max_items clips where every clip has an odd pre-pool length.
        out_lens = [1] * (max_items - 1) + [token_budget - max_items + 1]
        token_lens = [2 * o + 1 for o in out_lens]
        assert sum(token_lens) <= capture.values["hidden_states"].shape[0]
        replay = self.tower.prepare_encoder_metadata(token_lens)
        assert replay["cu_seqlens"].numel() <= capture.values["cu_seqlens"].numel()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA graphs")
class TestQwen2AudioEncoderCudaGraphReplay:
    """Graph replay matches the eager Qwen2-Audio tower on the same inputs."""

    @pytest.fixture(autouse=True)
    def _host(self, dist_init, workspace_init):
        self.device = torch.device("cuda", 0)
        self.dtype = torch.bfloat16
        self.host = _make_qwen2_audio_host(self.device, self.dtype)
        self.mgr = _make_manager_for_gpu(
            cast(Any, self.host), [64, 512, 1024], 8, self.device, self.dtype
        )
        self.mgr.capture(graph_pool=current_platform.graph_pool_handle())

    def _eager(self, mm_kwargs: dict[str, Any]) -> list[torch.Tensor]:
        audio_input = self.host._parse_and_validate_audio_input(**mm_kwargs)
        assert audio_input is not None
        out = self.host._process_audio_input(audio_input)
        return list(out)

    def test_audio_modality_is_graphed(self):
        assert self.mgr.config.modalities == ["audio"]
        assert self.mgr.supports_batch(
            "audio", _make_qwen2_audio_mm_kwargs([100], self.device, self.dtype)
        )

    @pytest.mark.parametrize(
        "feature_lens",
        [[100], [37], [3000, 250, 37], [1600, 801, 100, 99, 51, 23, 15, 7]],
    )
    def test_replay_matches_eager(self, feature_lens):
        mm_kwargs = _make_qwen2_audio_mm_kwargs(feature_lens, self.device, self.dtype)
        expected = self._eager(mm_kwargs)
        misses = self.mgr.graph_misses
        result = self.mgr.execute(mm_kwargs)
        assert self.mgr.graph_misses == misses
        assert result is not None and len(result) == len(expected)
        for out, ref in zip(result, expected):
            torch.testing.assert_close(out, ref, atol=2e-3, rtol=1.6e-2)

    def test_replay_does_not_read_stale_rows(self):
        big = _make_qwen2_audio_mm_kwargs([3000, 1000], self.device, self.dtype)
        small = _make_qwen2_audio_mm_kwargs([250], self.device, self.dtype)
        self.mgr.execute(big)
        result = self.mgr.execute(small)
        assert result is not None
        torch.testing.assert_close(
            result[0], self._eager(small)[0], atol=2e-3, rtol=1.6e-2
        )

    @pytest.mark.parametrize("feature_lens", [[3000, 3000], [100, 250] * 5])
    def test_oversized_batch_falls_back_to_eager(self, feature_lens):
        """Overflow preserves clip order, independent storage, and output lifetime."""
        mm_kwargs = _make_qwen2_audio_mm_kwargs(feature_lens, self.device, self.dtype)
        expected = self._eager(mm_kwargs)
        misses = self.mgr.graph_misses
        result = self.mgr.execute(mm_kwargs)
        assert self.mgr.graph_misses == misses + len(feature_lens)
        assert result is not None and len(result) == len(expected)
        self.mgr.execute(_make_qwen2_audio_mm_kwargs([100], self.device, self.dtype))
        for out, ref in zip(result, expected):
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
            assert out.untyped_storage().nbytes() == out.numel() * out.element_size()


# ---------------------------------------------------------------------------
# Nemotron-Parse encoder
# ---------------------------------------------------------------------------


def _make_nemotron_parse_host(
    device: torch.device,
    dtype: torch.dtype,
    *,
    mm_device_do_normalize: bool = False,
):
    from types import SimpleNamespace

    from vllm.model_executor.layers.fusion.mm_input_norm import (
        FusedMMInputNorm,
        IdentityInputNorm,
    )
    from vllm.model_executor.models.nemotron_parse import (
        NemotronParseForConditionalGeneration,
        RadioWithNeck,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    class _NemotronParseHost(NemotronParseForConditionalGeneration):
        def __init__(self, encoder, input_norm, config):
            torch.nn.Module.__init__(self)
            self.encoder = encoder
            self.input_norm = input_norm
            self.config = config
            self.vision_config = config.encoder

        def get_max_frames_per_video(self) -> int:
            raise AssertionError("Nemotron-Parse only supports images")

        def get_mm_lora_token_counts(self, **kwargs: object) -> tuple[int, int | None]:
            raise AssertionError("Encoder CUDA graph tests do not use MM LoRA")

    # Small fixed canvas (64x64, patch_size=16 -> (64/16)*(64/64)+1 = 5 tokens/img).
    # RadioWithNeck uses fixed 1280/3840->1024 neck projections (vit_huge + 3 teachers);
    # keep 2 transformer layers for fast unit tests.
    encoder_args = {
        "model": "vit_huge_patch16_224",
        "cpe_max_size": 64,
        "cls_token_per_teacher": True,
        "teachers": [{"name": "t0"}, {"name": "t1"}, {"name": "t2"}],
    }
    config = SimpleNamespace(
        image_size=(64, 64),
        encoder=SimpleNamespace(patch_size=16, args=encoder_args),
        decoder=SimpleNamespace(d_model=1024),
    )
    torch.manual_seed(0)
    with set_default_torch_dtype(dtype), torch.device(device):
        encoder = RadioWithNeck(config=config)
        encoder.model_encoder.encoder.layer = encoder.model_encoder.encoder.layer[:2]
        input_norm = (
            FusedMMInputNorm(
                image_mean=(0.48145466, 0.4578275, 0.40821073),
                image_std=(0.26862954, 0.26130258, 0.27577711),
                rescale_factor=1.0 / 255.0,
            )
            if mm_device_do_normalize
            else IdentityInputNorm()
        )
    encoder.requires_grad_(False)
    for param in encoder.parameters():
        param.normal_(0.0, 0.02)
    return _NemotronParseHost(encoder.eval(), input_norm, config)


def _make_nemotron_parse_mm_kwargs(
    num_images: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    uint8: bool = False,
) -> dict[str, Any]:
    if uint8:
        pixel_values = torch.randint(
            0, 256, (num_images, 3, 64, 64), device=device, dtype=torch.uint8
        )
    else:
        pixel_values = torch.randn(num_images, 3, 64, 64, device=device, dtype=dtype)
    return {"pixel_values": pixel_values}


class TestNemotronParseEncoderCudaGraph:
    """Host-side logic of the Nemotron-Parse vision encoder integration."""

    @pytest.fixture(autouse=True)
    def _host(self, dist_init):
        self.host = _make_nemotron_parse_host(
            torch.device("cpu"), torch.float32, mm_device_do_normalize=True
        )

    def test_config_uses_item_multiple_budget(self):
        cfg = self.host.get_encoder_cudagraph_config()
        assert cfg.modalities == ["image"]
        assert cfg.out_hidden_size == 1024
        assert cfg.paths["default"].min_token_budget == 5

    def test_item_specs_and_select_items(self):
        mm_kwargs = _make_nemotron_parse_mm_kwargs(
            3, torch.device("cpu"), torch.float32, uint8=True
        )
        specs = self.host.get_encoder_cudagraph_item_specs(mm_kwargs)
        assert [(s.input_size, s.output_tokens) for s in specs] == [(5, 5)] * 3
        selected = self.host.select_encoder_cudagraph_items(mm_kwargs, [2, 0])
        torch.testing.assert_close(
            selected["pixel_values"],
            mm_kwargs["pixel_values"][[2, 0]],
            rtol=0,
            atol=0,
        )

    @pytest.mark.parametrize("num_images", [1, 2, 4])
    def test_capture_inputs_preserve_uint8_dtype(self, num_images):
        capture = self.host.prepare_encoder_cudagraph_capture_inputs(
            num_images * 5, 4, 0, torch.device("cpu"), torch.bfloat16
        )
        assert capture.values["pixel_values"].shape == (num_images, 3, 64, 64)
        assert capture.values["pixel_values"].dtype == torch.uint8


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA graphs")
@pytest.mark.parametrize("mm_device_do_normalize", [False, True])
class TestNemotronParseEncoderCudaGraphReplay:
    """Graph replay matches the eager Nemotron-Parse encoder on bf16 and uint8."""

    @pytest.fixture(autouse=True)
    def _setup(self, dist_init, workspace_init, mm_device_do_normalize):
        self.device = torch.device("cuda", 0)
        self.dtype = torch.bfloat16
        self.uint8 = mm_device_do_normalize
        self.host = _make_nemotron_parse_host(
            self.device, self.dtype, mm_device_do_normalize=mm_device_do_normalize
        )
        self.mgr = _make_manager_for_gpu(
            cast(Any, self.host), [5, 10, 20], 4, self.device, self.dtype
        )
        self.mgr.capture(graph_pool=current_platform.graph_pool_handle())

    def _eager(self, mm_kwargs: dict[str, Any]) -> list[torch.Tensor]:
        image_input = self.host._parse_and_validate_image_input(**mm_kwargs)
        assert image_input is not None
        out = self.host._process_image_input(image_input)
        return [out[i] for i in range(out.shape[0])]

    @pytest.mark.parametrize("num_images", [1, 2, 3, 4])
    def test_replay_matches_eager(self, num_images):
        mm_kwargs = _make_nemotron_parse_mm_kwargs(
            num_images, self.device, self.dtype, uint8=self.uint8
        )
        expected = self._eager(mm_kwargs)
        misses = self.mgr.graph_misses
        result = self.mgr.execute(mm_kwargs)
        assert self.mgr.graph_misses == misses
        assert result is not None and len(result) == num_images
        for out, ref in zip(result, expected):
            torch.testing.assert_close(out, ref, atol=2e-3, rtol=1.6e-2)

    def test_oversized_batch_falls_back_to_eager(self):
        mm_kwargs = _make_nemotron_parse_mm_kwargs(
            5, self.device, self.dtype, uint8=self.uint8
        )
        expected = self._eager(mm_kwargs)
        misses = self.mgr.graph_misses
        result = self.mgr.execute(mm_kwargs)
        assert self.mgr.graph_misses == misses + 5
        assert result is not None and len(result) == 5
        for out, ref in zip(result, expected):
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
            assert out.untyped_storage().nbytes() == out.numel() * out.element_size()


# ---------------------------------------------------------------------------
# PaddleOCR-VL vision encoder
# ---------------------------------------------------------------------------

_PADDLEOCR_DEVICE = torch.device("cuda")
_PADDLEOCR_DTYPE = torch.float32
_PADDLEOCR_PATCH_SIZE = 14
_PADDLEOCR_MAX_BATCH_SIZE = 4

_PADDLEOCR_BATCH_SMALL = [(1, 2, 2), (1, 4, 2)]
_PADDLEOCR_BATCH_MIXED = [(1, 4, 6), (1, 8, 4), (1, 2, 2)]
_PADDLEOCR_BATCH_FULL = [(1, 10, 8), (1, 4, 4), (1, 2, 6), (1, 2, 2)]


def _make_paddleocr_vl_model(attn_backend=None):
    from transformers.models.paddleocr_vl.configuration_paddleocr_vl import (
        PaddleOCRVLConfig,
    )

    from vllm.config import MultiModalConfig, get_current_vllm_config
    from vllm.model_executor.models.paddleocr_vl import (
        PaddleOCRVLForConditionalGeneration,
        Projector,
        SiglipVisionModel,
    )

    config = PaddleOCRVLConfig(
        vision_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "image_size": 56,
            "patch_size": _PADDLEOCR_PATCH_SIZE,
        },
        text_config={"hidden_size": 32},
    )
    vllm_config = get_current_vllm_config()
    old_model_config = vllm_config.model_config
    if attn_backend is not None:
        vllm_config.model_config = cast(
            Any,
            SimpleNamespace(
                multimodal_config=MultiModalConfig(mm_encoder_attn_backend=attn_backend)
            ),
        )
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(_PADDLEOCR_DTYPE)
    try:
        with torch.device(_PADDLEOCR_DEVICE):
            model = object.__new__(PaddleOCRVLForConditionalGeneration)
            torch.nn.Module.__init__(model)
            model.config = config
            model.visual = SiglipVisionModel(config.vision_config)
            model.mlp_AR = Projector(config.text_config, config.vision_config)
    finally:
        torch.set_default_dtype(old_dtype)
        vllm_config.model_config = old_model_config

    if attn_backend is not None:
        assert model.visual.vision_model.encoder.attn_backend == attn_backend

    torch.manual_seed(0)
    for param in model.parameters():
        torch.nn.init.normal_(param, std=0.05)
    return model.eval()


def _make_paddleocr_mm_kwargs(
    grids: list[tuple[int, int, int]],
) -> dict[str, torch.Tensor]:
    num_patches = sum(t * h * w for t, h, w in grids)
    return {
        "pixel_values": torch.randn(
            num_patches,
            3,
            _PADDLEOCR_PATCH_SIZE,
            _PADDLEOCR_PATCH_SIZE,
            device=_PADDLEOCR_DEVICE,
            dtype=_PADDLEOCR_DTYPE,
        ),
        "image_grid_thw": torch.tensor(grids, dtype=torch.long),
    }


def _copy_paddleocr_replay_buffers(
    buffers: dict[str, torch.Tensor], replay: dict[str, torch.Tensor | None]
) -> None:
    for key, buf in buffers.items():
        src = replay.get(key)
        if src is None:
            continue
        if src.ndim == 0:
            buf.copy_(src)
        else:
            EncoderCudaGraphManager._copy_padded_buffer(buf, src)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Vision rotary embeddings and CUDA graphs require CUDA or ROCm.",
)
class TestPaddleOCRVLEncoderCudaGraph:
    """Encoder CUDA graph parity, guard, and budget tests for PaddleOCR-VL."""

    @pytest.mark.parametrize(
        "grids",
        [_PADDLEOCR_BATCH_SMALL, _PADDLEOCR_BATCH_MIXED, _PADDLEOCR_BATCH_FULL],
    )
    @torch.inference_mode()
    def test_cudagraph_forward_matches_eager(self, dist_init, grids):
        """Graph forward matches eager forward and direct visual + projector calls."""
        model = _make_paddleocr_vl_model()
        torch.manual_seed(1)
        mm_kwargs = _make_paddleocr_mm_kwargs(grids)

        eager = model.encoder_eager_forward(mm_kwargs)
        # Direct visual() with encoder_metadata=None shares prepare_encoder_metadata().
        direct_vis = model.visual(
            mm_kwargs["pixel_values"], image_grid_thw=mm_kwargs["image_grid_thw"]
        )
        per_image = direct_vis.split([t * h * w for t, h, w in grids])
        direct_proj = torch.cat(
            model.mlp_AR(per_image, mm_kwargs["image_grid_thw"]), dim=0
        )

        replay = model.prepare_encoder_cudagraph_replay_buffers(
            mm_kwargs, _PADDLEOCR_MAX_BATCH_SIZE, _PADDLEOCR_MAX_BATCH_SIZE
        ).values
        graph = model.encoder_cudagraph_forward(dict(replay))

        num_tokens = sum(t * (h // 2) * (w // 2) for t, h, w in grids)
        assert eager.shape == (
            num_tokens,
            model.config.get_text_config().hidden_size,
        )
        torch.testing.assert_close(direct_proj, eager, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(graph, eager, atol=1e-4, rtol=1e-4)

    @torch.inference_mode()
    def test_padded_capture_replay_matches_eager(self, dist_init):
        """Captured graph padded to a larger budget replays smaller batches cleanly."""
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        model = _make_paddleocr_vl_model(AttentionBackendEnum.TRITON_ATTN)
        token_budget = 64
        capture = model.prepare_encoder_cudagraph_capture_inputs(
            token_budget,
            _PADDLEOCR_MAX_BATCH_SIZE,
            _PADDLEOCR_MAX_BATCH_SIZE,
            _PADDLEOCR_DEVICE,
            _PADDLEOCR_DTYPE,
        ).values
        buffers = dict(capture)

        model.encoder_cudagraph_forward(dict(buffers))
        torch.accelerator.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = model.encoder_cudagraph_forward(dict(buffers))
        assert output.shape[0] == token_budget

        torch.manual_seed(1)
        for grids in (_PADDLEOCR_BATCH_MIXED, _PADDLEOCR_BATCH_FULL):
            mm_kwargs = _make_paddleocr_mm_kwargs(grids)
            eager = model.encoder_eager_forward(mm_kwargs)
            replay = model.prepare_encoder_cudagraph_replay_buffers(
                mm_kwargs, _PADDLEOCR_MAX_BATCH_SIZE, _PADDLEOCR_MAX_BATCH_SIZE
            ).values
            _copy_paddleocr_replay_buffers(buffers, replay)
            graph.replay()
            torch.testing.assert_close(
                output[: eager.shape[0]], eager, atol=1e-4, rtol=1e-4
            )

    def test_unsupported_attn_backend_raises(self, dist_init):
        """Non-capturable ViT attention backends raise a clear ValueError."""
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        model = _make_paddleocr_vl_model(AttentionBackendEnum.TORCH_SDPA)
        with pytest.raises(ValueError, match="cudagraph_mm_encoder is not supported"):
            model.get_encoder_cudagraph_config()

    def test_dynamic_fp8_attn_raises(self, dist_init, monkeypatch):
        """Dynamic FP8 ViT attention mutates host amax state and must be rejected."""
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        model = _make_paddleocr_vl_model(AttentionBackendEnum.TRITON_ATTN)
        # Default / static FP8 (_fp8_dynamic_scale=False) is allowed.
        cfg = model.get_encoder_cudagraph_config()
        assert cfg.modalities == ["image"]

        monkeypatch.setattr(
            model.visual.vision_model.encoder.layers[0].self_attn.attn,
            "_fp8_dynamic_scale",
            True,
        )
        with pytest.raises(ValueError, match="dynamic FP8"):
            model.get_encoder_cudagraph_config()

    def test_budget_range_uses_min_pixels(self, dist_init):
        """Default min_pixels=147384 sets min_budget=188 and skips tiny buckets."""
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        model = _make_paddleocr_vl_model(AttentionBackendEnum.TRITON_ATTN)

        def _make_cfg(mm_processor_kwargs: dict[str, Any]):
            return SimpleNamespace(
                compilation_config=SimpleNamespace(
                    encoder_cudagraph_token_budgets=[],
                    encoder_cudagraph_max_vision_items_per_batch=0,
                    encoder_cudagraph_max_frames_per_batch=None,
                    encoder_cudagraph_max_token_budget=5120,
                ),
                scheduler_config=SimpleNamespace(max_num_batched_tokens=5120),
                model_config=SimpleNamespace(
                    model=None,
                    max_model_len=131072,
                    trust_remote_code=False,
                    multimodal_config=SimpleNamespace(
                        mm_processor_kwargs=mm_processor_kwargs,
                        mm_encoder_tp_mode="replicate",
                        get_limit_per_prompt=lambda _mod: 0,
                    ),
                ),
                parallel_config=SimpleNamespace(tensor_parallel_size=1),
            )

        default_cfg = _make_cfg({})
        assert model.get_encoder_cudagraph_budget_range(cast(Any, default_cfg)) == (
            188,
            5120,
        )
        mgr = EncoderCudaGraphManager(
            cast(Any, default_cfg), _PADDLEOCR_DEVICE, _PADDLEOCR_DTYPE, model
        )
        assert mgr.token_budgets[0] == 188
        assert mgr.max_batch_size == 27

        # Explicit mm_processor_kwargs overrides min_pixels cleanly.
        assert model.get_encoder_cudagraph_budget_range(
            cast(Any, _make_cfg({"min_pixels": 50176}))
        ) == (64, 5120)
        assert model.get_encoder_cudagraph_budget_range(
            cast(Any, _make_cfg({"size": {"shortest_edge": 50176}}))
        ) == (64, 5120)

    @torch.inference_mode()
    def test_budget_overflow_fallback_and_continuous_replay(self, dist_init):
        """Manager hits graph on continuous small replays and falls back on overflow."""
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        model = _make_paddleocr_vl_model(AttentionBackendEnum.TRITON_ATTN)
        mock_cfg = SimpleNamespace(
            compilation_config=SimpleNamespace(
                encoder_cudagraph_token_budgets=[16],
                encoder_cudagraph_max_vision_items_per_batch=_PADDLEOCR_MAX_BATCH_SIZE,
                encoder_cudagraph_max_frames_per_batch=None,
                encoder_cudagraph_max_token_budget=16,
            ),
            model_config=SimpleNamespace(
                multimodal_config=SimpleNamespace(
                    mm_encoder_tp_mode="replicate",
                    get_limit_per_prompt=lambda _mod: 0,
                )
            ),
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
        )
        mgr = EncoderCudaGraphManager(
            cast(Any, mock_cfg), _PADDLEOCR_DEVICE, _PADDLEOCR_DTYPE, model
        )
        capture_stream = torch.cuda.Stream()
        with torch.cuda.stream(capture_stream):
            mgr.capture(current_platform.graph_pool_handle())
        capture_stream.synchronize()
        assert mgr.is_captured()

        # Continuous replays within budget [16] must hit the captured graph.
        for seed in (10, 11):
            torch.manual_seed(seed)
            mm_small = _make_paddleocr_mm_kwargs(_PADDLEOCR_BATCH_SMALL)
            eager = model.encoder_eager_forward(mm_small)
            out = torch.cat(mgr.execute(mm_small), dim=0)
            torch.testing.assert_close(out, eager, atol=1e-4, rtol=1e-4)
        assert mgr.graph_hits == 2 * len(_PADDLEOCR_BATCH_SMALL)
        assert mgr.graph_misses == 0

        # Batch exceeding max budget [16] (30 tokens) must fall back cleanly to eager.
        torch.manual_seed(12)
        mm_big = _make_paddleocr_mm_kwargs(_PADDLEOCR_BATCH_FULL)
        eager_big = model.encoder_eager_forward(mm_big)
        out_big = torch.cat(mgr.execute(mm_big), dim=0)
        torch.testing.assert_close(out_big, eager_big, atol=1e-4, rtol=1e-4)
        assert mgr.graph_misses == len(_PADDLEOCR_BATCH_FULL)
