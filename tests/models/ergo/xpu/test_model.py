# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo on XPU at model level: the platform dispatch and its import
isolation, and a tiny engine covering every layer type (dense/MoE x
sliding-RoPE/global-NoPE) through the paged KV cache, against an fp32 torch
reference."""

import json
import subprocess
import sys

import pytest
import torch

from tests.models.ergo.xpu.utils import (
    TINY_CONFIG,
    random_checkpoint,
    ref_logprobs,
    requires_xpu,
)
from tests.utils import multi_gpu_marks
from vllm import SamplingParams

pytestmark = requires_xpu

_ISOLATION_PROBE = """
import json, sys
import vllm.models.ergo.xpu.model
from vllm.models import ergo

cls = ergo.ErgoForCausalLM
print("PROBE=" + json.dumps({"module": cls.__module__, "modules": sorted(sys.modules)}))
"""
# Ergo modules XPU may load: the shared ones and the XPU package.
_ALLOWED_ERGO = ("configs", "strict_thinking", "xpu")
# Importable on XPU, so its absence shows the XPU model does not pull it in.
_TRTLLM_MXFP4 = "vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe"


def test_xpu_dispatch_imports_no_cuda_code():
    """On XPU the package export resolves to `xpu/model.py`, and importing it
    (in a fresh interpreter) loads no Ergo module outside the shared ones and
    `xpu/` (e.g. none of `nvidia/`), nor the TRTLLM-Gen MXFP4 experts the
    CUDA model hooks into on SM100."""
    result = subprocess.run(
        [sys.executable, "-c", _ISOLATION_PROBE],
        capture_output=True,
        text=True,
        check=True,
    )
    line = next(x for x in result.stdout.splitlines() if x.startswith("PROBE="))
    probe = json.loads(line.removeprefix("PROBE="))
    assert probe["module"] == "vllm.models.ergo.xpu.model"
    loaded = [
        name
        for name in probe["modules"]
        if name == _TRTLLM_MXFP4
        or (
            name.startswith("vllm.models.ergo.")
            and name.split(".")[3] not in _ALLOWED_ERGO
        )
    ]
    assert not loaded, loaded


# Longer than the 33-token window and than one 256-token prefill chunk.
PROMPT_LEN = 298
DECODE_STEPS = 16
# About 2x the measured errors, and 5x below the smallest error of a
# reference with one architectural detail wrong (sliding window off by one:
# mean 0.16).
MEAN_BOUND, MAX_BOUND = 0.03, 0.1


def _engine_kwargs(**kwargs):
    return {
        "load_format": "auto",
        "skip_tokenizer_init": True,
        "dtype": "bfloat16",
        "max_model_len": 1024,
        "max_num_seqs": 4,
        "max_num_batched_tokens": 256,
        "enable_chunked_prefill": True,
        "enable_prefix_caching": False,
        "enforce_eager": True,
        "gpu_memory_utilization": 0.1,
        **kwargs,
    }


def _experts_classes(model) -> set[str]:
    return {
        type(m.quant_method.moe_kernel.fused_experts).__name__
        for m in model.modules()
        if getattr(getattr(m, "quant_method", None), "moe_kernel", None) is not None
    }


def _expert_maps(model) -> list[list[int] | None]:
    return [
        None if m.expert_map is None else m.expert_map.tolist()
        for m in model.modules()
        if getattr(getattr(m, "quant_method", None), "moe_kernel", None) is not None
    ]


def _eplb_maps(model) -> list[list[list[int]]]:
    return [
        m.eplb_state.logical_to_physical_map.tolist()
        for m in model.modules()
        if getattr(getattr(m, "eplb_state", None), "logical_to_physical_map", None)
        is not None
    ]


def _count_hook_calls(model) -> None:
    """Counts the Python calls of every layer's `post_gemm2_hook` (a spy on
    the public hook; there is no public graph-replay counter). A replayed
    graph runs the captured kernels without calling it."""
    for m in model.modules():
        kernel = getattr(getattr(m, "quant_method", None), "moe_kernel", None)
        if kernel is None:
            continue
        fused, hook = kernel.fused_experts, kernel.fused_experts.post_gemm2_hook

        def counted(*args, _fused=fused, _hook=hook):
            _fused.hook_calls += 1
            _hook(*args)

        fused.hook_calls = 0
        fused.post_gemm2_hook = counted


def _hook_calls(model) -> list[int]:
    return [
        m.quant_method.moe_kernel.fused_experts.hook_calls
        for m in model.modules()
        if getattr(getattr(m, "quant_method", None), "moe_kernel", None) is not None
    ]


_TP2 = multi_gpu_marks(num_gpus=2)
# EPLB with a rearrangement every 8 engine steps, so the run covers placements
# after expert weights (and the per-expert norm scales with them) moved.
_EPLB = {
    "enable_expert_parallel": True,
    "enable_eplb": True,
    "eplb_config": {
        "num_redundant_experts": 2,
        "window_size": 8,
        "step_interval": 8,
        "use_async": False,
    },
}


@pytest.mark.parametrize(
    "tp,extra",
    [
        pytest.param(1, {}, id="tp1"),
        pytest.param(2, {}, marks=_TP2, id="tp2"),
        pytest.param(2, {"enable_expert_parallel": True}, marks=_TP2, id="tp2-ep"),
        pytest.param(2, _EPLB, marks=_TP2, id="tp2-eplb"),
        # Graph mode, the XPU default.
        pytest.param(1, {"enforce_eager": False}, id="tp1-graph"),
        pytest.param(2, {"enforce_eager": False}, marks=_TP2, id="tp2-graph"),
    ],
)
def test_tiny_model_matches_torch_reference(
    vllm_runner, tmp_path, enable_pickle, tp, extra
):
    """Seeded random weights, every layer type: the logprobs of a chunked
    prefill longer than the sliding window and of the greedy decode steps
    after it (which read the KV cache of both attention types) match an fp32
    torch reference written from the architecture, with the default XPU
    experts: TP-sharded (whose hook all-reduces the routes before the norm),
    expert-parallel (whose hook skips the remote routes of the expert map),
    with EPLB rearranging the experts, and in graph mode. `TritonExperts` is
    covered at TP 1 by `test_moe.py`."""
    prompt = [(7 * t + 3) % TINY_CONFIG["vocab_size"] for t in range(PROMPT_LEN)]
    w = random_checkpoint(tmp_path, TINY_CONFIG)
    kwargs = _engine_kwargs(tensor_parallel_size=tp, **extra)
    with vllm_runner(str(tmp_path), **kwargs) as vllm:
        assert vllm.llm.apply_model(_experts_classes) == [{"XPUExperts"}] * tp
        maps = vllm.llm.apply_model(_expert_maps)
        if extra.get("enable_expert_parallel"):
            # Every rank holds remote experts, which its hook must skip.
            assert all(m is not None and -1 in m for r in maps for m in r), maps
        placement = vllm.llm.apply_model(_eplb_maps)
        vllm.llm.apply_model(_count_hook_calls)
        out = vllm.llm.generate(
            [{"prompt_token_ids": prompt}],
            SamplingParams(
                max_tokens=DECODE_STEPS,
                temperature=0,
                ignore_eos=True,
                logprobs=0,
                prompt_logprobs=0,
            ),
        )[0]
        calls = {c for r in vllm.llm.apply_model(_hook_calls) for c in r}
        # Eager runs the hook in every forward; in graph mode only the two
        # prefill chunks (mixed batches) do, the decode steps replay a graph.
        chunks = -(-PROMPT_LEN // kwargs["max_num_batched_tokens"])
        expected = chunks if not kwargs["enforce_eager"] else chunks + DECODE_STEPS - 1
        assert calls == {expected}, calls
        if extra.get("enable_eplb"):
            # The decode steps after a rearrangement ran on moved experts.
            assert vllm.llm.apply_model(_eplb_maps) != placement
    gen = list(out.outputs[0].token_ids)
    tokens = prompt + gen
    got = [lps[t].logprob for lps, t in zip(out.prompt_logprobs[1:], prompt[1:])]
    got += [lps[t].logprob for lps, t in zip(out.outputs[0].logprobs, gen)]
    ref = ref_logprobs(w, TINY_CONFIG, tokens)[:-1]
    ref = ref[torch.arange(len(tokens) - 1), torch.tensor(tokens[1:])]
    err = (torch.tensor(got) - ref).abs()
    prefill, decode = err[: PROMPT_LEN - 1], err[PROMPT_LEN - 1 :]
    for e in (prefill, decode):
        assert e.mean() < MEAN_BOUND and e.max() < MAX_BOUND, (e.mean(), e.max())
