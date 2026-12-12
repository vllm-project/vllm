# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The `sm107_specialized` prefill warmup runs against the layer's real conv cache
in both VLLM_SSM_CONV_STATE_LAYOUT layouts, touches only the null cache line, and
runs from `kimi_k3_triton_warmup` only when the KDA layer selects the backend."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.mamba import mamba_utils
from vllm.platforms import current_platform

# Per-rank KDA shapes (head_dim 128, kernel 4), a few cache lines.
H, D, K, LINES = 4, 128, 4, 3
P = H * D


def _conv_cache(layout: str, device) -> torch.Tensor:
    shape = (LINES, 3 * P, K - 1) if layout == "DS" else (LINES, K - 1, 3 * P)
    return torch.zeros(shape, dtype=torch.bfloat16, device=device)


def _layer(conv_state, rec_state, device, specialized_prefill=True):
    return SimpleNamespace(
        kv_cache=[conv_state, rec_state],
        local_projection_size=P,
        local_num_heads=H,
        head_dim=D,
        # KDA pads the projection rows to 16 elements (kda.py in_proj_padding).
        in_proj_padding=-(4 * P + D + H) % 16,
        conv1d=SimpleNamespace(
            weight=torch.zeros((3 * P, 1, K), dtype=torch.bfloat16, device=device)
        ),
        o_norm=SimpleNamespace(
            weight=torch.ones(D, dtype=torch.bfloat16, device=device), eps=1e-5
        ),
        specialized_prefill=specialized_prefill,
    )


@pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.has_device_capability(100)),
    reason="Kimi K3 specialized prefill targets SM100+",
)
@pytest.mark.parametrize("layout", ["SD", "DS"])
def test_warm_prefill_glue_runs(monkeypatch, layout):
    from vllm.models.kimi_k3.nvidia.specialized_prefill.warmup import (
        warm_prefill_glue,
    )

    monkeypatch.setattr(mamba_utils, "get_conv_state_layout", lambda: layout)
    device = torch.device("cuda")
    conv_state = _conv_cache(layout, device)
    rec_state = torch.zeros((LINES, H, D, D), dtype=torch.float32, device=device)
    conv_state.fill_(1.0)
    layer = _layer(conv_state, rec_state, device)
    worker = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))
    warm_prefill_glue(worker, layer)  # type: ignore[arg-type]
    torch.cuda.synchronize()
    # Every call targets the null cache line: the cache is left untouched.
    assert bool((conv_state == 1.0).all())
    assert not rec_state.any()


@pytest.mark.cpu_test
@pytest.mark.parametrize("selected", [False, True])
def test_triton_warmup_gates_on_selection(monkeypatch, selected):
    from vllm.model_executor.warmup import kimi_k3_triton_warmup as kw
    from vllm.models.kimi_k3.nvidia.specialized_prefill import warmup

    layer = SimpleNamespace(specialized_prefill=selected)
    calls = []
    monkeypatch.setattr(kw.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(kw.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(kw, "_get_kda_layer", lambda worker: layer)
    monkeypatch.setattr(kw, "_warm_attn_res", lambda worker: None)
    monkeypatch.setattr(kw, "_warm_recurrent_kda", lambda layer, dtype: None)
    monkeypatch.setattr(
        warmup, "warm_prefill_glue", lambda worker, layer: calls.append(layer)
    )
    worker = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))
    kw.kimi_k3_triton_warmup(worker)  # type: ignore[arg-type]
    assert calls == ([layer] if selected else [])
