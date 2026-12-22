# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Teacher-forced correctness harness for Qwen3 RDNA dense specialized decode.

This is a developer-oriented real-model probe for the narrow PR #70237
deployment envelope:

- Qwen3-1.7B
- gfx1151
- BF16 weights / BF16 KV
- eager-only
- single request / single decode row

It compares stock and monokernel on the same forced decode trace and captures:

- returned hidden states
- returned logits
- logical KV contents reachable through the request's block table

The test patches the specialized path with a synchronized diagnostic return
boundary so the per-step hidden/logit/KV capture is reliable. That patch is
test-only; it is not a production runtime policy.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import types
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import MethodType
from typing import Any

import torch

MODEL = "Qwen/Qwen3-1.7B"
BACKEND = "ROCM_RDNA_ATTN"
PROMPT_TOKEN_IDS = list(range(1000, 1033))
MAX_OUTPUT_TOKENS = 5
MAX_MODEL_LEN = 64
BLOCK_SIZE = 16
NUM_KV_HEADS = 8
HEAD_DIM = 128


def _mkmod(name: str):
    mod = types.ModuleType(name)
    mod.__spec__ = ModuleSpec(name, loader=None)
    return mod


def _install_flash_attn_rotary_stub() -> None:
    rotary_mod = _mkmod("flash_attn.ops.triton.rotary")

    def apply_rotary(x, cos, sin, interleaved=False):
        cos = cos.unsqueeze(-2).to(x.dtype)
        sin = sin.unsqueeze(-2).to(x.dtype)
        if not interleaved:
            x1, x2 = torch.chunk(x, 2, dim=-1)
            o1 = x1 * cos - x2 * sin
            o2 = x2 * cos + x1 * sin
            return torch.cat((o1, o2), dim=-1)
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        return torch.stack((o1, o2), dim=-1).flatten(-2)

    rotary_mod.apply_rotary = apply_rotary
    flash_attn = _mkmod("flash_attn")
    flash_attn.ops = _mkmod("flash_attn.ops")
    flash_attn.ops.triton = _mkmod("flash_attn.ops.triton")
    flash_attn.ops.triton.rotary = rotary_mod
    sys.modules["flash_attn"] = flash_attn
    sys.modules["flash_attn.ops"] = flash_attn.ops
    sys.modules["flash_attn.ops.triton"] = flash_attn.ops.triton
    sys.modules["flash_attn.ops.triton.rotary"] = rotary_mod


def _subprocess_command(repo: str) -> list[str]:
    code = f"""
import sys, types, torch
from importlib.machinery import ModuleSpec
def _mkmod(name):
    m = types.ModuleType(name)
    m.__spec__ = ModuleSpec(name, loader=None)
    return m
sys.path[:] = [entry for entry in sys.path if entry != {repo!r}]
sys.path.insert(0, {repo!r})
rm = _mkmod('flash_attn.ops.triton.rotary')
def apply_rotary(x, cos, sin, interleaved=False):
    cos = cos.unsqueeze(-2).to(x.dtype)
    sin = sin.unsqueeze(-2).to(x.dtype)
    import torch as _t
    if not interleaved:
        x1, x2 = _t.chunk(x, 2, dim=-1)
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        return _t.cat((o1, o2), dim=-1)
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    return _t.stack((o1, o2), dim=-1).flatten(-2)
rm.apply_rotary = apply_rotary
fa = _mkmod('flash_attn')
fa.ops = _mkmod('flash_attn.ops')
fa.ops.triton = _mkmod('flash_attn.ops.triton')
fa.ops.triton.rotary = rm
sys.modules['flash_attn'] = fa
sys.modules['flash_attn.ops'] = fa.ops
sys.modules['flash_attn.ops.triton'] = fa.ops.triton
sys.modules['flash_attn.ops.triton.rotary'] = rm
import vllm._C_stable_libtorch
import vllm.platforms as platforms
from vllm.platforms.rocm import RocmPlatform
platforms.current_platform = RocmPlatform()
import vllm.model_executor.models.registry as r
r._run()
"""
    return [sys.executable, "-c", code]


def _prepare_runtime() -> None:
    repo = Path(__file__).resolve().parents[2]
    script_dir = str(Path(__file__).resolve().parent)
    tests_dir = str(Path(__file__).resolve().parents[1])
    sys.path[:] = [
        entry for entry in sys.path if entry not in (script_dir, tests_dir, "")
    ]
    repo_str = str(repo)
    sys.path[:] = [entry for entry in sys.path if entry != repo_str]
    sys.path.insert(0, repo_str)
    _install_flash_attn_rotary_stub()

    import vllm.platforms as platforms
    from vllm.platforms.rocm import RocmPlatform

    platforms.current_platform = RocmPlatform()

    import vllm.model_executor.models.registry as registry

    registry._SUBPROCESS_COMMAND = _subprocess_command(repo_str)


def _build_llm(*, monokernel: bool):
    from vllm import LLM
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    return LLM(
        model=MODEL,
        dtype="bfloat16",
        monokernel=monokernel,
        attention_backend=AttentionBackendEnum[BACKEND],
        async_scheduling=False,
        kv_cache_dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        block_size=BLOCK_SIZE,
        enable_prefix_caching=False,
        enable_extensible_kv_cache=False,
        max_num_seqs=1,
        enforce_eager=True,
        enable_chunked_prefill=False,
        gpu_memory_utilization=0.05,
        kv_cache_memory_bytes=512 * 1024 * 1024,
        enable_trace_replay=True,
    )


def _dispose_llm(llm) -> None:
    llm.llm_engine.engine_core.shutdown(timeout=60.0)
    del llm
    gc.collect()
    if torch.accelerator.is_available():
        torch.accelerator.empty_cache()


def _capture_model(worker):
    return worker.model_runner.get_model()


def _decode_metadata(layer_name):
    from vllm.forward_context import get_forward_context
    from vllm.models.qwen3.amd.specialized_decode.runtime.guards import (
        layer_attn_metadata,
    )

    context = get_forward_context()
    return (
        layer_attn_metadata(context.attn_metadata, layer_name),
        layer_attn_metadata(context.slot_mapping, layer_name),
    )


def _is_single_decode_step(metadata, slots, input_ids, positions, output) -> bool:
    return bool(
        metadata is not None
        and metadata.max_query_len == 1
        and metadata.num_actual_tokens == 1
        and metadata.max_seq_len >= len(PROMPT_TOKEN_IDS) + 1
        and isinstance(input_ids, torch.Tensor)
        and isinstance(positions, torch.Tensor)
        and isinstance(output, torch.Tensor)
        and input_ids.dtype == torch.int32
        and positions.dtype == torch.int64
        and input_ids.numel() == 1
        and positions.numel() == 1
        and output.ndim == 2
        and output.shape[0] == 1
        and slots is not None
        and slots.numel() == 1
        and getattr(metadata, "seq_lens", None) is not None
        and getattr(metadata, "block_table", None) is not None
    )


def _capture_install(worker) -> None:
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed

    model = _capture_model(worker)
    state = worker.model_runner.model_state

    old_hook = getattr(model, "_qwen3_dense_capture_hook", None)
    if old_hook is not None:
        old_hook.remove()
    old_compute_logits = getattr(state, "_qwen3_dense_capture_compute_logits", None)
    if old_compute_logits is not None:
        state.compute_sample_logits = old_compute_logits

    model._qwen3_dense_records = []
    model._qwen3_dense_pending = None

    def forward_hook(module, args, kwargs, output):
        input_ids = kwargs.get("input_ids", args[0] if len(args) > 0 else None)
        positions = kwargs.get("positions", args[1] if len(args) > 1 else None)
        layer_name = module.model.layers[0].self_attn.attn.layer_name
        metadata, slots = _decode_metadata(layer_name)
        if not _is_single_decode_step(metadata, slots, input_ids, positions, output):
            return
        with gpu_sync_allowed():
            seq_len = int(metadata.seq_lens[0].item())
            block_table = metadata.block_table[0].detach().cpu().clone()
            record = {
                "position": int(positions[0].item()),
                "input_id": int(input_ids[0].item()),
                "slot_mapping": int(slots[0].item()),
                "seq_len": seq_len,
                "block_table": block_table,
                "hidden": output[0].detach().float().cpu().clone(),
                "kv": tuple(
                    tuple(
                        tensor.detach().cpu().clone()
                        for tensor in _extract_logical_kv(
                            layer.self_attn.attn.kv_cache,
                            block_table,
                            seq_len,
                            layer.self_attn.attn.attn_backend.get_name(),
                        )
                    )
                    for layer in module.model.layers
                ),
            }
        module._qwen3_dense_records.append(record)
        module._qwen3_dense_pending = len(module._qwen3_dense_records) - 1

    original_compute_logits = state.compute_sample_logits

    def wrapped_compute_logits(
        this, hidden_states: torch.Tensor
    ) -> torch.Tensor | None:
        packed_vocab = getattr(this, "_packed_vocab_ready", False)
        logits = original_compute_logits(hidden_states)
        pending = model._qwen3_dense_pending
        if pending is not None and logits is not None:
            with gpu_sync_allowed():
                record = model._qwen3_dense_records[pending]
                record["logits"] = logits[0].detach().float().cpu().clone()
                record["packed_vocab_exact"] = False
                if packed_vocab:
                    dense = model.compute_logits(hidden_states)
                    assert dense is not None
                    record["packed_vocab_exact"] = torch.equal(
                        logits.view(torch.int16), dense.view(torch.int16)
                    )
            model._qwen3_dense_pending = None
        return logits

    model._qwen3_dense_capture_hook = model.register_forward_hook(
        forward_hook, with_kwargs=True
    )
    state._qwen3_dense_capture_compute_logits = original_compute_logits
    state.compute_sample_logits = MethodType(wrapped_compute_logits, state)


def _capture_fetch(worker):
    model = _capture_model(worker)
    specialized = getattr(model, "specialized_decode", None)
    steps = 0 if specialized is None else int(getattr(specialized, "_steps", 0))
    return {
        "records": list(getattr(model, "_qwen3_dense_records", [])),
        "specialized_steps": steps,
    }


def _greedy_trace() -> list[int]:
    from vllm import SamplingParams

    llm = _build_llm(monokernel=False)
    try:
        outputs = llm.generate(
            [{"prompt_token_ids": PROMPT_TOKEN_IDS}],
            SamplingParams(
                temperature=0.0,
                max_tokens=MAX_OUTPUT_TOKENS,
                detokenize=False,
                ignore_eos=True,
            ),
            use_tqdm=False,
        )
        return list(outputs[0].outputs[0].token_ids)
    finally:
        _dispose_llm(llm)


def _teacher_forced_capture(*, monokernel: bool, trace: list[int]):
    from vllm import SamplingParams

    llm = _build_llm(monokernel=monokernel)
    try:
        llm.collective_rpc(_capture_install)
        outputs = llm.generate(
            [{"prompt_token_ids": PROMPT_TOKEN_IDS}],
            SamplingParams(
                temperature=0.0,
                max_tokens=len(trace),
                trace_decode_token_ids=trace,
                detokenize=False,
                ignore_eos=True,
            ),
            use_tqdm=False,
        )
        capture = llm.collective_rpc(_capture_fetch)[0]
        return outputs[0], capture
    finally:
        _dispose_llm(llm)


def _tensor_metrics(ref: torch.Tensor, actual: torch.Tensor) -> dict[str, float]:
    ref = ref.float()
    actual = actual.float()
    diff = actual - ref
    cosine = torch.nn.functional.cosine_similarity(
        ref.flatten(), actual.flatten(), dim=0
    )
    return {
        "max_abs_error": float(diff.abs().max().item()),
        "mean_abs_error": float(diff.abs().mean().item()),
        "rmse": float(diff.square().mean().sqrt().item()),
        "relative_l2": float((diff.norm() / ref.norm().clamp_min(1e-12)).item()),
        "cosine_similarity": float(cosine.item()),
    }


def _topk_overlap(ref: torch.Tensor, actual: torch.Tensor, k: int) -> float:
    ref_top = set(ref.topk(k).indices.tolist())
    actual_top = set(actual.topk(k).indices.tolist())
    return float(len(ref_top & actual_top) / k)


def _extract_logical_kv(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_len: int,
    backend: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.v1.attention.ops.paged_attn import PagedAttention

    block_table = block_table.to(torch.int64)
    if backend == "ROCM_RDNA_ATTN":
        pos = torch.arange(seq_len, device=kv_cache.device)
        blocks = block_table.to(kv_cache.device)[pos // BLOCK_SIZE]
        kv = kv_cache[blocks, :, pos % BLOCK_SIZE, :]
        return kv[..., :HEAD_DIM], kv[..., HEAD_DIM:]
    key_cache, value_cache = PagedAttention.split_kv_cache(
        kv_cache.transpose(0, 1), NUM_KV_HEADS, HEAD_DIM
    )
    key_tokens = []
    value_tokens = []
    for token_idx in range(seq_len):
        physical_block = int(block_table[token_idx // BLOCK_SIZE].item())
        block_offset = token_idx % BLOCK_SIZE
        key = key_cache[physical_block, :, :, block_offset, :].reshape(
            NUM_KV_HEADS, HEAD_DIM
        )
        value = value_cache[physical_block, :, :, block_offset]
        key_tokens.append(key)
        value_tokens.append(value)
    return torch.stack(key_tokens), torch.stack(value_tokens)


def _compare_records(stock_records, mono_records) -> dict[str, object]:
    assert len(stock_records) == len(mono_records)
    per_step: list[dict[str, Any]] = []
    for stock, mono in zip(stock_records, mono_records, strict=True):
        meta = {key: int(stock[key]) for key in ("position", "input_id", "seq_len")}
        assert meta == {
            key: int(mono[key]) for key in ("position", "input_id", "seq_len")
        }
        for record in (stock, mono):
            pos = record["position"]
            expected_slot = int(record["block_table"][pos // BLOCK_SIZE]) * BLOCK_SIZE
            assert record["slot_mapping"] == expected_slot + pos % BLOCK_SIZE
        hidden = _tensor_metrics(stock["hidden"], mono["hidden"])
        logits = _tensor_metrics(stock["logits"], mono["logits"])
        logits["top1_agree"] = float(
            int(stock["logits"].argmax().item() == mono["logits"].argmax().item())
        )
        logits["top5_overlap"] = _topk_overlap(stock["logits"], mono["logits"], 5)

        kv_max_abs = 0.0
        kv_mean_abs = 0.0
        kv_layers = 0
        for stock_layer, mono_layer in zip(stock["kv"], mono["kv"], strict=True):
            stock_k, stock_v = stock_layer
            mono_k, mono_v = mono_layer
            k_metrics = _tensor_metrics(stock_k, mono_k)
            v_metrics = _tensor_metrics(stock_v, mono_v)
            kv_max_abs = max(
                kv_max_abs, k_metrics["max_abs_error"], v_metrics["max_abs_error"]
            )
            kv_mean_abs += k_metrics["mean_abs_error"] + v_metrics["mean_abs_error"]
            kv_layers += 2
        per_step.append(
            {
                "meta": meta,
                "hidden": hidden,
                "logits": logits,
                "kv": {
                    "max_abs_error": kv_max_abs,
                    "mean_abs_error": kv_mean_abs / max(kv_layers, 1),
                },
            }
        )

    return {
        "decode_steps": len(per_step),
        "max_hidden_abs_error": max(
            step["hidden"]["max_abs_error"] for step in per_step
        ),
        "max_logit_abs_error": max(
            step["logits"]["max_abs_error"] for step in per_step
        ),
        "max_kv_abs_error": max(step["kv"]["max_abs_error"] for step in per_step),
        "per_step": per_step,
    }


def _run_probe() -> dict[str, object]:
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_TARGET_DEVICE"] = "rocm"
    os.environ["VLLM_ROCM_USE_AITER"] = "0"
    _prepare_runtime()

    from vllm.models.qwen3.amd.specialized_decode.runtime.decode import (
        SpecializedDecode,
    )
    from vllm.platforms.rocm import on_gfx1151
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed

    if not on_gfx1151():
        raise RuntimeError("needs a single gfx1151 ROCm GPU")

    original_maybe_forward = SpecializedDecode.maybe_forward

    def synchronized_maybe_forward(self, *args, **kwargs):
        out = original_maybe_forward(self, *args, **kwargs)
        if out is not None:
            with gpu_sync_allowed():
                torch.accelerator.current_stream().synchronize()
            self.check_status()
        return out

    SpecializedDecode.maybe_forward = (  # type: ignore[method-assign]
        synchronized_maybe_forward
    )
    try:
        trace = _greedy_trace()
        stock_output, stock_capture = _teacher_forced_capture(
            monokernel=False, trace=trace
        )
        mono_output, mono_capture = _teacher_forced_capture(
            monokernel=True, trace=trace
        )

        expected = MAX_OUTPUT_TOKENS - 1
        counts = (len(stock_capture["records"]), len(mono_capture["records"]))
        if len(trace) != MAX_OUTPUT_TOKENS or counts != (expected, expected):
            raise AssertionError(
                f"Expected {expected} stock and native records, got {counts}"
            )
        if mono_capture["specialized_steps"] != expected:
            raise AssertionError("Trace did not run every decode step natively")
        return {
            "trace": trace,
            "stock_output_token_ids": list(stock_output.outputs[0].token_ids),
            "mono_output_token_ids": list(mono_output.outputs[0].token_ids),
            "stock_specialized_steps": stock_capture["specialized_steps"],
            "mono_specialized_steps": mono_capture["specialized_steps"],
            "stock_record_count": len(stock_capture["records"]),
            "mono_record_count": len(mono_capture["records"]),
            "packed_vocab_exact_steps": sum(
                record["packed_vocab_exact"] for record in mono_capture["records"]
            ),
            "summary": _compare_records(
                stock_capture["records"], mono_capture["records"]
            ),
        }
    finally:
        SpecializedDecode.maybe_forward = (  # type: ignore[method-assign]
            original_maybe_forward
        )


def test_qwen3_teacher_forced_decode_probe():
    import pytest

    if not torch.accelerator.is_available():
        pytest.skip("needs a CUDA/ROCm device")
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        pytest.skip("needs a single gfx1151 ROCm GPU")

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "qwen3_rdna_dense_correctness.json"
        env = os.environ.copy()
        env["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
        env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        env["VLLM_TARGET_DEVICE"] = "rocm"
        env["VLLM_ROCM_USE_AITER"] = "0"
        script_path = str(Path(__file__).resolve())
        repo_path = str(Path(__file__).resolve().parents[2])
        argv = [script_path, "--run-probe", "--output-json", str(output_path)]
        code = (
            "import runpy, sys, torch; "
            f"sys.path.insert(0, {repo_path!r}); "
            "import vllm._C_stable_libtorch; "
            f"sys.argv={argv!r}; "
            f"runpy.run_path({script_path!r}, run_name='__main__')"
        )
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                code,
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(output_path.read_text())

    assert payload["stock_output_token_ids"] == payload["trace"]
    assert payload["mono_output_token_ids"] == payload["trace"]
    assert payload["stock_specialized_steps"] == 0
    assert payload["mono_specialized_steps"] >= len(payload["trace"]) - 1
    assert payload["stock_record_count"] == len(payload["trace"]) - 1
    assert payload["mono_record_count"] == len(payload["trace"]) - 1
    assert payload["packed_vocab_exact_steps"] == len(payload["trace"]) - 1

    summary = payload["summary"]
    assert all(step["logits"]["top1_agree"] == 1.0 for step in summary["per_step"])
    assert summary["max_hidden_abs_error"] <= 0.5
    assert summary["max_logit_abs_error"] <= 0.25
    assert summary["max_kv_abs_error"] <= 8.0
    assert "max_hidden_abs_error" in proc.stdout


def main() -> None:
    global MODEL, BACKEND
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-probe", action="store_true")
    parser.add_argument("--output-json")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument(
        "--backend", choices=["ROCM_RDNA_ATTN", "ROCM_ATTN"], default=BACKEND
    )
    args = parser.parse_args()
    if not args.run_probe:
        raise SystemExit("expected --run-probe")

    MODEL, BACKEND = args.model, args.backend
    payload = _run_probe()
    text = json.dumps(payload, indent=2)
    if args.output_json:
        Path(args.output_json).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
