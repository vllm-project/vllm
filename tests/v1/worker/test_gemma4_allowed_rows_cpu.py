# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the Gemma 4 allowed-rows LM head fast path."""

import ast
import py_compile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
GEMMA4_PATH = ROOT / "vllm/model_executor/models/gemma4.py"
RUNNER_PATH = ROOT / "vllm/v1/worker/gpu/model_runner.py"
SAMPLER_PATH = ROOT / "vllm/v1/worker/gpu/sample/sampler.py"


def _method(path: Path, class_name: str, method_name: str, namespace: dict):
    tree = ast.parse(path.read_text())
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    fn = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name
    )
    fn.decorator_list = []
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    module = ast.fix_missing_locations(ast.Module(body=[future, fn], type_ignores=[]))
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[method_name]


@pytest.mark.parametrize("path", [GEMMA4_PATH, RUNNER_PATH, SAMPLER_PATH])
def test_touched_files_compile(path):
    py_compile.compile(str(path), doraise=True)


def test_compute_allowed_argmax_matches_full_mask_and_preserves_ties():
    compute = _method(
        GEMMA4_PATH,
        "Gemma4ForCausalLM",
        "compute_allowed_argmax",
        {"F": F, "torch": torch},
    )
    weight = torch.arange(384, dtype=torch.bfloat16).remainder(8).view(-1, 1)
    hidden = torch.tensor([[1.0], [-1.0], [0.0]], dtype=torch.bfloat16)
    allowed = [[3, 381], [6, 12, 18], [375, 3, 24]]
    union = sorted({tok for req in allowed for tok in req})
    row_ids = torch.tensor(union, dtype=torch.int64)
    row_mask = torch.tensor([[tok in req for tok in union] for req in allowed])

    model = SimpleNamespace(
        lm_head=SimpleNamespace(weight=weight),
        logits_processor=SimpleNamespace(soft_cap=30.0),
    )
    sampled, compact_logits = compute(model, hidden, row_ids, row_mask)
    assert sampled.dtype == torch.int64

    full_mask = torch.zeros(3, 384, dtype=torch.bool)
    for i, tokens in enumerate(allowed):
        full_mask[i, tokens] = True
    full_logits = ((F.linear(hidden, weight) / 30.0).tanh() * 30.0).masked_fill(
        ~full_mask, -torch.inf
    )
    torch.testing.assert_close(compact_logits, full_logits[:, union], rtol=0, atol=0)
    assert torch.equal(sampled, full_logits.argmax(dim=-1))


def test_sample_allowed_rows_fast_path_and_fallbacks():
    compute = _method(
        GEMMA4_PATH,
        "Gemma4ForCausalLM",
        "compute_allowed_argmax",
        {"F": F, "torch": torch},
    )

    class FakeSamplerOutput:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    ns = {
        "SamplerOutput": FakeSamplerOutput,
        "InputBatch": object,
        "async_tensor_h2d": lambda data, dtype=None, device=None: torch.as_tensor(
            data, dtype=dtype, device=device
        ),
        "get_num_sampled_and_rejected": lambda *args: (
            torch.ones(2, dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
        ),
        "np": np,
        "torch": torch,
    }
    sample_allowed = _method(RUNNER_PATH, "GPUModelRunner", "_sample_allowed_rows", ns)

    weight = torch.zeros(32, 2, dtype=torch.bfloat16)
    weight[5, 0] = 4.0
    weight[9, 0] = 6.0
    weight[12, 1] = 5.0
    model = SimpleNamespace(
        lm_head=SimpleNamespace(weight=weight),
        logits_processor=SimpleNamespace(soft_cap=30.0),
    )
    model.compute_allowed_argmax = lambda h, ids, mask: compute(model, h, ids, mask)

    runner = SimpleNamespace(
        allowed_rows_model=model,
        sampler=SimpleNamespace(allowed_rows=[[5, 9], [5, 12], None]),
        suppressed_output_ids=frozenset({9}),
        device=torch.device("cpu"),
        req_states=SimpleNamespace(
            prefill_len=SimpleNamespace(gpu=torch.zeros(3, dtype=torch.int32))
        ),
    )
    hidden = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.bfloat16)
    batch = SimpleNamespace(
        num_draft_tokens=0,
        num_reqs=2,
        logits_indices=torch.tensor([0, 1]),
        idx_mapping_np=np.array([0, 1], dtype=np.int32),
        idx_mapping=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([10, 10], dtype=torch.int32),
        cu_num_logits=torch.tensor([0, 1, 2], dtype=torch.int32),
    )

    # Token 9 is suppressed, so slot 0 picks 5; slot 1 picks 12.
    out = sample_allowed(runner, hidden, batch)
    assert out is not None
    assert out.sampled_token_ids.tolist() == [[5], [12]]

    # Mixed batch with a non-eligible slot falls back to full lm_head.
    mixed = SimpleNamespace(**(batch.__dict__ | {"idx_mapping_np": np.array([0, 2])}))
    assert sample_allowed(runner, hidden, mixed) is None

    # Speculative batches fall back to full lm_head.
    draft_batch = SimpleNamespace(**(batch.__dict__ | {"num_draft_tokens": 1}))
    assert sample_allowed(runner, hidden, draft_batch) is None

    # Union larger than 256 tokens falls back to full lm_head.
    runner.sampler.allowed_rows = [list(range(257)), [5, 12]]
    assert sample_allowed(runner, hidden, batch) is None


def test_allowed_rows_model_gate():
    gate = _method(
        RUNNER_PATH, "GPUModelRunner", "_allowed_rows_model", {"torch": torch}
    )

    def runner(enable_trace_replay=False, lora_config=None, watermark_config=None):
        return SimpleNamespace(
            model_config=SimpleNamespace(enable_trace_replay=enable_trace_replay),
            lora_config=lora_config,
            vllm_config=SimpleNamespace(watermark_config=watermark_config),
        )

    def language_model(dtype=torch.bfloat16, **processor):
        defaults = {"head_dtype": dtype, "scale": 1.0}
        return SimpleNamespace(
            compute_allowed_argmax=None,
            lm_head=SimpleNamespace(tp_size=1, weight=torch.zeros(1, dtype=dtype)),
            logits_processor=SimpleNamespace(**(defaults | processor)),
        )

    # ModelConfig.head_dtype defaults to the model dtype (bf16/fp16), not None.
    lm_bf16 = language_model(dtype=torch.bfloat16)
    assert gate(runner(), lm_bf16) is lm_bf16
    lm_fp16 = language_model(dtype=torch.float16)
    assert gate(runner(), lm_fp16) is lm_fp16
    lm_none = language_model(head_dtype=None)
    assert gate(runner(), lm_none) is lm_none

    assert gate(runner(), language_model(head_dtype=torch.float32)) is None
    assert gate(runner(), language_model(head_dtype=torch.float16)) is None
    assert gate(runner(), language_model(dtype=torch.float32)) is None
    assert gate(runner(), language_model(scale=2.0)) is None
    assert gate(runner(enable_trace_replay=True), lm_bf16) is None
    assert gate(runner(lora_config=object()), lm_bf16) is None
    assert gate(runner(watermark_config=object()), lm_bf16) is None
    assert gate(runner(), SimpleNamespace()) is None
