# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Beam on XPU at model level: the platform dispatch and its import isolation,
and LoRA."""

import json
import subprocess
import sys

import pytest

from tests.models.test_beam_construction import TINY_CONFIG
from vllm import LLM, SamplingParams
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_xpu(), reason="Beam XPU")

_ISOLATION_PROBE = """
import json, sys
from vllm.models import beam

exports = {name: getattr(beam, name) for name in beam.__all__}
origin = {
    name: getattr(value, "__module__", None) or value.__name__
    for name, value in exports.items()
}
print("PROBE=" + json.dumps({"origin": origin, "modules": sorted(sys.modules)}))
"""
_FORBIDDEN_MODULES = ("vllm.models.beam.nvidia", "vllm.models.beam.amd")


def test_xpu_dispatch_imports_no_vendor_package():
    """On XPU every export of `vllm.models.beam` (both model classes, the kernel
    modules and their package-level aliases) resolves to `beam/xpu/`, and
    importing it in a fresh interpreter loads neither the NVIDIA nor the AMD
    copy."""
    result = subprocess.run(
        [sys.executable, "-c", _ISOLATION_PROBE],
        capture_output=True,
        text=True,
        check=True,
    )
    line = next(x for x in result.stdout.splitlines() if x.startswith("PROBE="))
    probe = json.loads(line.removeprefix("PROBE="))
    outside = {
        name: module
        for name, module in probe["origin"].items()
        if not module.startswith("vllm.models.beam.xpu.")
    }
    assert not outside, outside
    loaded = [
        name
        for name in probe["modules"]
        if any(name == m or name.startswith(m + ".") for m in _FORBIDDEN_MODULES)
    ]
    assert not loaded, loaded


@pytest.mark.usefixtures("enable_pickle")
def test_beam_generates_with_lora(tmp_path):
    """The XPU model supports LoRA: it builds with `enable_lora` (graph mode,
    dummy weights) and generates."""
    (tmp_path / "config.json").write_text(json.dumps(TINY_CONFIG))
    llm = LLM(
        model=str(tmp_path),
        load_format="dummy",
        skip_tokenizer_init=True,
        max_model_len=256,
        max_num_seqs=1,
        max_num_batched_tokens=256,
        kv_cache_memory_bytes=16 * 1024**2,
        gpu_memory_utilization=0.25,
        enable_lora=True,
    )
    outputs = llm.generate(
        {"prompt_token_ids": [5, 6, 7, 8]},
        SamplingParams(max_tokens=8, ignore_eos=True),
    )
    assert len(outputs[0].outputs[0].token_ids) == 8
