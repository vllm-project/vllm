# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 specialized decode on CPU: the sequence-parallel (SP) gating of the C768
decode role (TP4 = DCP4 x DP4, EP16 over the SM107 MegaMoE `kimi_k3_mega_moe`,
DSpark k7, per-tensor FP8 KV on FlashInfer sparse trtllm-gen, FP32 KDA state).

The SP topology (`runtime.sp_topology`) holds over any native MegaMoE (DeepGEMM or
the SM107 one), so the hybrid step's `deep_gemm_mega_moe` requirement does not
refuse it; `runtime.sp_unsupported` names every setting off the role, including
FlashInfer sparse's "auto" kernel resolving to prims_ts under DCP (the SP DSA core
runs trtllm-gen, so the stock steps must too). Stand-in configs; ported from the development branch's
tests/models/kimi_k3/nvidia/specialized_decode/test_specialized_decode_sp_gating.py on this branch's config surface."""

import math
from types import SimpleNamespace

import pytest
import torch

from vllm.config.kernel import FLASHINFER_MOE_EP_CUTEDSL, normalize_moe_backend
from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107 import (
    experts as X,
)
from vllm.models.kimi_k3.nvidia.specialized_decode import runtime
from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import (
    sp_layout,
    sp_topology,
    sp_unsupported,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla import flashinfer_mla_sparse
from vllm.v1.attention.backends.registry import AttentionBackendEnum

pytestmark = pytest.mark.cpu_test

K = 7
Q = K + 1
# The C768 decode role's captured rows: every lcm(q8, TP4) = 8 rows up to B72 x q8.
C768_ROWS = tuple(range(8, 72 * Q + 1, 8))


def deployment(tp=4, dcp=4, dp=4, ep=True, **overrides):
    """A vllm_config stand-in for the C768 decode role; `overrides` replace
    `section.field` values (e.g. `{"cache_config.cache_dtype": "fp8_ds_mla"}`)."""
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            decode_context_parallel_size=dcp,
            prefill_context_parallel_size=1,
            data_parallel_size=dp,
            pipeline_parallel_size=1,
            enable_expert_parallel=ep,
            all2all_backend="allgather_reducescatter",
            enable_eplb=False,
        ),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(dsa_config=SimpleNamespace()),
        ),
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=list(C768_ROWS),
            max_cudagraph_capture_size=C768_ROWS[-1],
            decode_cudagraph_capture_request_sizes=None,
        ),
        speculative_config=SimpleNamespace(
            method="dspark",
            num_speculative_tokens=K,
            rejection_sample_method="synthetic",
        ),
        cache_config=SimpleNamespace(cache_dtype="fp8"),
        kernel_config=SimpleNamespace(
            moe_backend=normalize_moe_backend("kimi_k3_mega_moe"),
            flashinfer_sparse_mla_kernel="trtllm",
        ),
        attention_config=SimpleNamespace(
            backend=AttentionBackendEnum.FLASHINFER_MLA_SPARSE
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=72),
        kv_transfer_config=None,
        additional_config={"decode_backend": "sm107_specialized"},
    )
    for path, value in overrides.items():
        section, name = path.split(".")
        setattr(getattr(config, section), name, value)
    return config


@pytest.fixture(autouse=True)
def rubin(monkeypatch):
    """A Rubin (SM107) device, the deployment's KDA dtypes and stock FlashInfer
    sparse resolving to trtllm-gen."""
    monkeypatch.setattr(X, "is_sm107_device", lambda: True)
    monkeypatch.setattr(
        current_platform, "is_device_capability", lambda cc: tuple(cc) == (10, 7)
    )
    monkeypatch.setattr(
        runtime, "kda_dtypes", lambda config: (torch.bfloat16, torch.float32)
    )
    monkeypatch.setattr(flashinfer_mla_sparse, "use_prims_ts", lambda c, d: False)


def test_c768_decode_role_is_the_sp_topology():
    """C768's decode role over the SM107 MegaMoE is the SP topology and passes the
    SP gate (the hybrid step's deep_gemm_mega_moe rule does not apply to it)."""
    config = deployment()
    assert config.kernel_config.moe_backend == FLASHINFER_MOE_EP_CUTEDSL
    assert sp_layout(config) and sp_topology(config)
    assert sp_unsupported(config) is None


def test_deep_gemm_mega_moe_is_the_sp_topology_too():
    config = deployment(**{"kernel_config.moe_backend": "deep_gemm_mega_moe"})
    assert sp_topology(config) and sp_unsupported(config) is None


@pytest.mark.parametrize(
    "tp,dcp,ep,backend",
    [
        (4, 4, False, FLASHINFER_MOE_EP_CUTEDSL),  # TP4 without EP
        (4, 4, True, "deep_gemm"),  # not a native MegaMoE
        (4, 2, True, FLASHINFER_MOE_EP_CUTEDSL),  # DCP != TP
        (4, 1, True, FLASHINFER_MOE_EP_CUTEDSL),  # DCP1
        (8, 8, True, FLASHINFER_MOE_EP_CUTEDSL),  # other TP sizes
    ],
)
def test_other_topologies_are_not_sp(tp, dcp, ep, backend):
    config = deployment(
        tp=tp, dcp=dcp, ep=ep, **{"kernel_config.moe_backend": backend}
    )
    assert not sp_topology(config)


def test_sm107_megamoe_off_rubin_is_not_sp(monkeypatch):
    """The SM107 MegaMoE backend is native only on an SM107 device."""
    monkeypatch.setattr(X, "is_sm107_device", lambda: False)
    assert not sp_topology(deployment())


@pytest.mark.parametrize(
    "overrides,cause",
    [
        ({"cache_config.cache_dtype": "fp8_ds_mla"}, "per-tensor fp8"),
        (
            {"attention_config.backend": AttentionBackendEnum.FLASHMLA_SPARSE},
            "FLASHINFER_MLA_SPARSE",
        ),
        ({"kernel_config.flashinfer_sparse_mla_kernel": "prims_ts"}, "prims_ts"),
        ({"speculative_config.num_speculative_tokens": 8}, "1..7 draft tokens"),
        ({"speculative_config.method": "eagle3"}, "DSpark"),
        ({"scheduler_config.max_num_seqs": 160}, "1024 verify rows"),
    ],
)
def test_sp_refuses_other_than_the_c768_role(overrides, cause):
    reason = sp_unsupported(deployment(**overrides))
    assert reason is not None and cause in reason, reason


def test_sp_refuses_auto_resolving_to_prims_ts(monkeypatch):
    """"auto" resolving to prims_ts under DCP4 (stock FlashInfer sparse) is refused,
    as D did: the SP DSA core runs trtllm-gen. "trtllm" keeps the role."""
    monkeypatch.setattr(flashinfer_mla_sparse, "use_prims_ts", lambda c, d: True)
    auto = deployment(**{"kernel_config.flashinfer_sparse_mla_kernel": "auto"})
    reason = sp_unsupported(auto)
    assert reason is not None and "prims_ts" in reason, reason
    monkeypatch.setattr(flashinfer_mla_sparse, "use_prims_ts", lambda c, d: False)
    assert sp_unsupported(auto) is None


def test_sp_refuses_off_rubin(monkeypatch):
    monkeypatch.setattr(current_platform, "is_device_capability", lambda cc: False)
    assert "Rubin SM107" in sp_unsupported(deployment())


def test_sp_refuses_bf16_kda_state(monkeypatch):
    monkeypatch.setattr(
        runtime, "kda_dtypes", lambda config: (torch.bfloat16, torch.bfloat16)
    )
    assert "FP32 recurrent" in sp_unsupported(deployment())


@pytest.mark.parametrize("k", range(1, 8))
def test_sp_serves_dspark_k1_to_k7_on_aligned_graphs(k):
    """DSpark k = 1..7 (q2..q8) on SP: every captured row count a multiple of
    lcm(q, 4)."""
    q = k + 1
    step = math.lcm(q, 4)
    top = 576 - 576 % step
    config = deployment(
        **{
            "speculative_config.num_speculative_tokens": k,
            "compilation_config.cudagraph_capture_sizes": list(
                range(step, top + 1, step)
            ),
            "compilation_config.max_cudagraph_capture_size": top,
            "scheduler_config.max_num_seqs": top // q,
        }
    )
    assert sp_unsupported(config) is None, sp_unsupported(config)


def test_sp_refuses_unaligned_capture_rows():
    """q6 (k5) on capture sizes every 4: they round up to whole q6 requests (6, 18,
    ...) that do not split over TP4 (rows must be multiples of lcm(6, 4) = 12)."""
    config = deployment(
        **{
            "speculative_config.num_speculative_tokens": 5,
            "compilation_config.cudagraph_capture_sizes": list(range(4, 385, 4)),
            "compilation_config.max_cudagraph_capture_size": 384,
            "scheduler_config.max_num_seqs": 64,
        }
    )
    reason = sp_unsupported(config)
    assert reason is not None and "do not split over TP4" in reason, reason
