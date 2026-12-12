# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`kimi_k3_mega_moe` is only another name of `flashinfer_moe_ep_cutedsl`."""

import pytest

from vllm.config import KernelConfig
from vllm.config.kernel import (
    FLASHINFER_MOE_EP_CUTEDSL,
    MOE_BACKEND_ALIASES,
    normalize_moe_backend,
)

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("value", ["kimi_k3_mega_moe", "Kimi-K3-Mega-MoE"])
def test_kimi_k3_mega_moe_is_an_alias(value):
    config = KernelConfig(moe_backend=value)
    assert config.moe_backend == FLASHINFER_MOE_EP_CUTEDSL
    assert normalize_moe_backend(value) == FLASHINFER_MOE_EP_CUTEDSL


def test_aliases_name_real_backends():
    for backend in MOE_BACKEND_ALIASES.values():
        assert KernelConfig(moe_backend=backend).moe_backend == backend


@pytest.mark.parametrize(
    "value", ["auto", "flashinfer_moe_ep_cutedsl", "deep_gemm_mega_moe", "triton"]
)
def test_other_backends_are_unchanged(value):
    assert KernelConfig(moe_backend=value).moe_backend == value
    assert KernelConfig(moe_backend=value.upper()).moe_backend == value


def test_unknown_backend_is_still_refused():
    with pytest.raises(ValueError):
        KernelConfig(moe_backend="kimi_k3_mega_moe_v2")


def test_cli_maps_the_alias():
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(["--moe-backend", "kimi_k3_mega_moe"])
    assert args.moe_backend == FLASHINFER_MOE_EP_CUTEDSL
    args = parser.parse_args(["--moe-backend", "Flashinfer-MoE-EP-CuteDSL"])
    assert args.moe_backend == FLASHINFER_MOE_EP_CUTEDSL
