# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The `sm107_specialized` prefill backend's DSpark drafter and aux-capture hooks
(CPU).

- The specialized GQA drafter's attention core runs the stock norms and the stock
  attention layer unless the prefill backend is selected; with it, calls the
  prefill kernels do not cover (short steps, no forward context) still take the
  stock path.
- The target's free aux capture (`_aux_from_next_attn_res`) is off without the
  prefill backend, and a layer hands its capture buffer to exactly one AttnRes
  call.
- The FlashInfer autotune warmup runs model-registered hooks (the Kimi K3 KDA
  QKVG tune registers itself on import); generic warmup code names no model.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.cpu_test

REPO = Path(__file__).resolve().parents[5]


class _Norm(torch.nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.variance_epsilon = 1e-6
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return x


def _attn(calls: list):
    def layer(q, k, v):
        calls.append((q.shape, k.shape, v.shape))
        return q

    return SimpleNamespace(
        q_size=8 * 4,
        kv_size=2 * 4,
        head_dim=4,
        q_norm=_Norm(4),
        k_norm=_Norm(4),
        rotary_emb=lambda positions, q, k: (q, k),
        v_scale=None,
        attn=layer,
    )


@pytest.fixture
def gqa():
    return pytest.importorskip(
        "vllm.models.kimi_k3.nvidia.specialized_decode.drafter.gqa"
    )


@pytest.mark.parametrize("prefill", [False, True])
def test_attention_core_keeps_stock_on_short_steps(gqa, monkeypatch, prefill):
    from vllm.models.kimi_k3.nvidia.ops import prefill_glue

    def never(*args, **kwargs):
        raise AssertionError("prefill kernel on an uncovered call")

    monkeypatch.setattr(prefill_glue, "rms_norm", never)
    calls: list = []
    attn = _attn(calls)
    qkv = torch.zeros(3, attn.q_size + 2 * attn.kv_size, dtype=torch.bfloat16)
    out = gqa.stock_attention_core(attn, qkv, torch.arange(3), prefill)
    assert out.shape == (3, attn.q_size)
    assert attn.q_norm.calls == attn.k_norm.calls == 1
    assert len(calls) == 1  # the stock attention layer ran


def test_split_kv_attention_needs_a_flash_attention_layer(gqa):
    """No FlashAttention 2 impl (or no forward context): stock path (None)."""
    layer = SimpleNamespace(impl=object(), layer_name="draft.0.attn")
    q = torch.zeros(2, 8, dtype=torch.bfloat16)
    assert gqa._split_kv_attention(layer, q, q, q) is None


def test_drafter_layers_default_to_stock(gqa):
    """The layers' flag defaults off; the model sets it from the prefill
    backend selection only."""
    src = Path(gqa.__file__).read_text()
    assert "self.prefill_kernels = False" in src
    assert "prefill_glue.selected(vllm_config)" in src


def _model_cls():
    model = pytest.importorskip("vllm.models.kimi_k3.nvidia.model")
    return model.KimiLinearModel, model.KimiDecoderLayer


def test_aux_capture_off_without_prefill_backend():
    model_cls, _ = _model_cls()
    stub = SimpleNamespace(
        specialized_prefill=False,
        use_attn_res=True,
        _aux_attn_res_stream=False,
        end_layer=4,
    )
    prefix = torch.zeros(4, 8)
    blocks = torch.zeros(4, 2, 8)
    assert not model_cls._aux_from_next_attn_res(stub, 1, prefix, blocks)
    stub.specialized_prefill = True
    assert not model_cls._aux_from_next_attn_res(stub, 1, None, blocks)
    stub._aux_attn_res_stream = True
    assert not model_cls._aux_from_next_attn_res(stub, 1, prefix, blocks)


def test_aux_prefix_out_is_taken_once():
    _, layer_cls = _model_cls()
    dst = torch.zeros(2, 8)
    stub = SimpleNamespace(_aux_prefix_out=dst, _aux_prefix_used=False)
    assert layer_cls._take_aux_prefix_out(stub) is dst
    assert stub._aux_prefix_used and stub._aux_prefix_out is None
    assert layer_cls._take_aux_prefix_out(stub) is None


def test_autotune_hooks_run_once_each(monkeypatch):
    from vllm.model_executor.warmup import autotune_hooks

    monkeypatch.setattr(autotune_hooks, "_HOOKS", [])
    seen = []

    def hook(model):
        seen.append(model)

    autotune_hooks.register_autotune_hook(hook)
    autotune_hooks.register_autotune_hook(hook)
    model = torch.nn.Linear(1, 1)
    autotune_hooks.run_autotune_hooks(model)
    assert seen == [model]


def test_kda_qkvg_tune_registers_on_import():
    gemm = pytest.importorskip("vllm.models.kimi_k3.nvidia.low_latency_gemm")
    from vllm.model_executor.warmup import autotune_hooks

    assert gemm.autotune_kda_qkvg in autotune_hooks.registered_autotune_hooks()


def test_generic_warmup_names_no_model():
    path = REPO / "vllm" / "model_executor" / "warmup" / "kernel_warmup.py"
    text = path.read_text()
    assert "kimi_k3_kda_qkvg" not in text
    assert "low_latency_gemm" not in text
    ast.parse(text)
