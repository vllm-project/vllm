# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""--enable-cuda-graph-persistence on one GPU. Without Foundry the engine
starts natively. With Foundry, SAVE and LOAD generate like a native start with
FULL decode graphs, LOAD restores instead of capturing, and an archive of
another configuration starts natively. Builds on the round-trip test of #66472.
"""

import importlib.util
import logging

import pytest
import regex as re

from tests.models.utils import check_logprobs_close
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Foundry needs CUDA"
)

MODEL = "Qwen/Qwen3-0.6B"
PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "List the first ten prime numbers:",
    "Why is the sky blue?",
]


def _has_foundry() -> bool:
    return importlib.util.find_spec("foundry") is not None


@pytest.mark.skipif(_has_foundry(), reason="Foundry is installed")
def test_without_foundry_the_flag_starts_natively(vllm_runner, caplog_mp_spawn):
    with (
        caplog_mp_spawn(logging.INFO) as log,
        vllm_runner(
            MODEL,
            max_model_len=512,
            max_num_seqs=4,
            gpu_memory_utilization=0.5,
            compilation_config={"cudagraph_capture_sizes": [1, 2, 4]},
            cuda_graph_persistence="auto",
        ) as llm,
    ):
        outputs = llm.generate_greedy(PROMPTS, max_tokens=8)
    assert "vllm[foundry]" in log.text and "natively" in log.text
    assert all(text for _, text in outputs)


@pytest.mark.parametrize("breakable", [False, True], ids=["full", "breakable"])
def test_save_and_load_match_native(
    vllm_runner, caplog_mp_spawn, tmp_path, monkeypatch, breakable
):
    pytest.importorskip("foundry.integration.vllm.api", reason="needs foundry-core")
    # The native start tunes FlashInfer and stores the tactics here; SAVE and
    # LOAD serve them without tuning.
    monkeypatch.setenv("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path / "tactics"))
    toml = tmp_path / "foundry.toml"
    toml.write_text(f'workspace_root = "{tmp_path / "archive"}"\n')

    # breakable: FULL decode graphs plus breakable PIECEWISE graphs for the
    # prefill batches (the default for frontier models on NVIDIA).
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "1" if breakable else "0")
    compilation_config = {
        "mode": 0,
        "cudagraph_mode": "FULL_AND_PIECEWISE" if breakable else "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64] if breakable else [1, 2, 4],
    }

    def run(mode=None, utilization=0.5):
        flags = {}
        if mode is not None:
            flags = {
                "cuda_graph_persistence": mode,
                "cuda_graph_persistence_config": str(toml),
            }
        (tmp_path / "vllm.log").unlink(missing_ok=True)
        with (
            caplog_mp_spawn(logging.INFO) as log,
            vllm_runner(
                MODEL,
                max_model_len=512,
                max_num_seqs=4,
                gpu_memory_utilization=utilization,
                compilation_config=compilation_config,
                kernel_config={"enable_jit_warmup": False},
                # Pinned by --cuda-graph-persistence; native runs alike.
                enable_extensible_kv_cache=False,
                **flags,
            ) as llm,
        ):
            outputs = llm.generate_greedy_logprobs(
                PROMPTS, max_tokens=24, num_logprobs=5
            )
        return outputs, log.text

    native, _ = run()
    saved, save_log = run("auto")
    loaded, load_log = run("auto")
    num_saved = re.search(r"init summary: save, (\d+) graphs saved", save_log)
    num_restored = re.search(r"init summary: load, (\d+) graphs restored", load_log)
    assert num_saved and num_restored
    assert int(num_saved[1]) == int(num_restored[1]) > 0
    assert "FlashInfer tactics" in save_log and "FlashInfer tactics" in load_log
    if breakable:
        saved_bcg = re.search(r"breakable \{'saved': (\d+)", save_log)
        restored_bcg = re.search(r"breakable \{'saved': 0, 'restored': (\d+)", load_log)
        assert saved_bcg and restored_bcg
        assert int(saved_bcg[1]) == int(restored_bcg[1]) > 0
    # SAVE captures, and LOAD replays, the kernels a native start captures.
    # Native starts themselves differ slightly from one start to the next.
    for name, outputs in (("save", saved), ("load", loaded)):
        check_logprobs_close(
            outputs_0_lst=native, outputs_1_lst=outputs, name_0="native", name_1=name
        )

    # Another KV cache size: the archive does not match this engine.
    mismatched, log = run("load", utilization=0.45)
    assert "unsupported at archive" in log
    assert "graphs restored" not in log
    check_logprobs_close(
        outputs_0_lst=native,
        outputs_1_lst=mismatched,
        name_0="native",
        name_1="mismatched",
    )
