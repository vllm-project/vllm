# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Autotuning of the Inkling2 XPU kernels.

Run without `VLLM_TRITON_FORCE_FIRST_CONFIG`: each tuned launch times its
configs on a fresh key (no pick from memory or disk) and its pick passes the
launch's reference test. The other files of this package can run with
`VLLM_TRITON_FORCE_FIRST_CONFIG=1` (the fixed launch configs, no timing).
"""

from collections.abc import Callable
from typing import Any

import pytest
import torch

from tests.models.inkling2 import test_core_ops
from tests.models.inkling2.xpu import test_attention, test_moe, test_ops
from tests.models.inkling2.xpu.utils import REL_EXTENT
from vllm.models.inkling2.xpu.ops import attention as attention_ops
from vllm.models.inkling2.xpu.ops import linear as linear_ops
from vllm.models.inkling2.xpu.ops import moe as moe_ops
from vllm.models.inkling2.xpu.ops import nvfp4_moe
from vllm.models.inkling2.xpu.ops import rel_attention as rel_ops
from vllm.models.inkling2.xpu.ops import sconv as sconv_ops
from vllm.triton_utils import force_first_config

requires_tuning = pytest.mark.skipif(
    force_first_config.is_installed(),
    reason="VLLM_TRITON_FORCE_FIRST_CONFIG=1 replaces the autotuner",
)


def _nvfp4_tuner(split: bool):
    """The NVFP4 expert GEMM tuner of a split-dots (1 token) or default
    (3072 tokens) Mini batch: the batch's config tile first."""
    if split:
        config = nvfp4_moe.split_dots_config(1, 8, 128)
    else:
        config = nvfp4_moe.default_config(3072, 128)
    fixed = (
        config["BLOCK_SIZE_N"],
        config["BLOCK_SIZE_K"],
        config["num_warps"],
        config["num_stages"],
    )
    return nvfp4_moe._nvfp4_moe_kernel_tuned(split, fixed), fixed


def _rel_prefill():
    test_attention.test_rel_attention_matches_reference(12, 2, 64, None, "prefill")


def _rel_decode():
    test_attention.test_rel_decode_attention_matches_reference(
        24, 8, None, [1] * 4, [1, 200, 1025, 3000], 128, 9
    )


def _rel_window_decode():
    test_attention.test_rel_decode_attention_matches_reference(
        24, 8, REL_EXTENT - 1, [1] * 4, [1, 200, 1025, 3000], 64, 64
    )


def _nvfp4_experts(tokens: int):
    test_moe.test_xpu_experts_match_reference("nvfp4", "mini", tokens)


# (tuner, the reference test that launches it on a fresh key).
TUNED_LAUNCHES: dict[str, tuple[Callable[[], Any], Callable[[], None]]] = {
    "rel_attention_prefill": (
        lambda: rel_ops._rel_attention_tuner(32, True),
        _rel_prefill,
    ),
    "rel_attention_decode": (lambda: rel_ops._rel_attention_tuner(16), _rel_decode),
    "rel_decode_combine": (
        attention_ops._rel_decode_combine_kernel_tuned,
        _rel_window_decode,
    ),
    "k_group": (
        # 37 tokens at N = 128: a regime that tunes (`_FIXED_ONLY_ABOVE_N`).
        lambda: linear_ops._k_group_kernel_tuned(128),
        lambda: test_ops.test_k_group_partials_match_ordered_groups(
            37, 128, 4608, torch.float32
        ),
    ),
    "short_conv": (
        lambda: sconv_ops._sconv_kernel_tuned(True),
        lambda: test_core_ops.test_short_conv_chunked_matches_full_sequence(
            False, test_core_ops.LONG_STEPS
        ),
    ),
    "select_experts": (
        lambda: moe_ops._select_kernel_tuned(True),
        lambda: test_moe.test_select_experts_matches_torch(4608, 384, 64, False),
    ),
    "nvfp4_split_dots": (lambda: _nvfp4_tuner(True)[0], lambda: _nvfp4_experts(1)),
    "nvfp4_default": (lambda: _nvfp4_tuner(False)[0], lambda: _nvfp4_experts(3072)),
}


@requires_tuning
@pytest.mark.parametrize("launch", list(TUNED_LAUNCHES))
def test_tuned_launch_times_configs_and_matches_reference(
    monkeypatch, tmp_path, launch
):
    """The tuned launch times more than one config of a fresh key (an empty
    Triton cache dir and in-memory cache) and its pick passes the launch's
    reference test."""
    get_tuner, run_reference = TUNED_LAUNCHES[launch]
    tuner = get_tuner()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    tuner.cache.clear()
    before = getattr(tuner, "configs_timings", None)
    run_reference()
    timings = getattr(tuner, "configs_timings", None)
    assert timings is not None and timings is not before, "no tuning ran"
    assert len(timings) > 1, timings
