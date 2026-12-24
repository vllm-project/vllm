# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""P2P KV-offload tier accuracy sweep for 4-GPU hosts, one test per config.

The step's environment picks the config group, as the deleted
config_sweep_accuracy_test.sh did:

  MLA / DP_EP / FEATURES  the MLA, DP-EP or cache-feature configs;
                          FAULTS the source-fault configs; otherwise the TP
                          configs plus the decoder-first proxy ordering.
  ATTENTION_BACKEND       --attention-backend for every config.

Each test runs run_accuracy_test.sh with its config's environment and
flags, which starts the prefill and decode servers and the proxy, runs
p2p_transfer_check.py and test_accuracy.py and stops them again. As one
test per config, CI can spread the configs over several jobs.
"""

import os
import subprocess
from pathlib import Path

import pytest

from vllm.platforms import current_platform

# The servers run in the script's own processes; this process starts no
# engine. The suites that collect this directory run on smaller hosts.
pytestmark = [
    pytest.mark.skip_global_cleanup,
    pytest.mark.skipif(
        current_platform.device_count() < 4, reason="needs a 4-GPU host"
    ),
]

RUN_ACCURACY_TEST = Path(__file__).parent / "run_accuracy_test.sh"

DENSE_MODEL = "meta-llama/Llama-3.2-1B-Instruct"
# deepseek-vl2-tiny is MoE but not MLA (use_mla=false); the smallest real MLA
# model is DeepSeek-V2-Lite.
MOE_MODEL = "deepseek-ai/deepseek-vl2-tiny"
MLA_MODEL = "deepseek-ai/DeepSeek-V2-Lite-Chat"
# Hybrid GatedDeltaNet + full attention: several KV cache groups plus SSM
# state.
HYBRID_MODEL = "Qwen/Qwen3.5-0.8B"
# Sliding window of 512 tokens, shorter than the transfer and gsm8k prompts,
# so out-of-window blocks are actually dropped.
SWA_MODEL = "google/gemma-3-1b-it"

# Mixed prefiller/decoder TP needs CANONICAL_LAYOUT=1: the direct host layout
# is not byte-identical across TP sizes, so the tier must either refuse the
# peer (default model runner) or, if it pairs them, hands over unusable KV.
TP_CONFIGS = [
    pytest.param(
        {"P2P_MODE": "pd", "MODEL_NAMES": DENSE_MODEL}, (), id="pd-p-tp1-d-tp1"
    ),
    pytest.param(
        {"P2P_MODE": "p2p", "MODEL_NAMES": DENSE_MODEL}, (), id="p2p-p-tp1-d-tp1"
    ),
    pytest.param(
        {
            "P2P_MODE": "pd",
            "CANONICAL_LAYOUT": "1",
            "PREFILLER_TP_SIZE": "1",
            "DECODER_TP_SIZE": "2",
            "MODEL_NAMES": DENSE_MODEL,
        },
        (),
        id="pd-p-tp1-d-tp2",
    ),
    pytest.param(
        {
            "P2P_MODE": "p2p",
            "CANONICAL_LAYOUT": "1",
            "PREFILLER_TP_SIZE": "2",
            "DECODER_TP_SIZE": "1",
            "MODEL_NAMES": DENSE_MODEL,
        },
        (),
        id="p2p-p-tp2-d-tp1",
    ),
    # Direct layout with mixed TP must fall back to recompute until that
    # layout is byte-portable across TP.
    pytest.param(
        {
            "P2P_MODE": "pd",
            "EXPECT_TRANSFER": "0",
            "PREFILLER_TP_SIZE": "1",
            "DECODER_TP_SIZE": "2",
            "MODEL_NAMES": DENSE_MODEL,
        },
        (),
        id="pd-direct-p-tp1-d-tp2",
    ),
    pytest.param(
        {
            "P2P_MODE": "pd",
            "NUM_PREFILL_INSTANCES": "2",
            "NUM_DECODE_INSTANCES": "2",
            "GPU_MEMORY_UTILIZATION": "0.4",
            "MODEL_NAMES": DENSE_MODEL,
        },
        (),
        id="pd-p2-d2",
    ),
]

# Decoder-first proxy ordering, run as a CLI flag rather than an env knob.
DECODER_FIRST_CONFIG = pytest.param(
    {"P2P_MODE": "pd", "MODEL_NAMES": DENSE_MODEL},
    ("--decoder-first",),
    id="pd-decoder-first",
)

MLA_CONFIGS = [
    pytest.param(
        {
            "P2P_MODE": "pd",
            "GPU_MEMORY_UTILIZATION": "0.8",
            "MODEL_NAMES": MLA_MODEL,
        },
        (),
        id="mla-pd-p-tp1-d-tp1",
    ),
    pytest.param(
        {
            "P2P_MODE": "p2p",
            "CANONICAL_LAYOUT": "1",
            "GPU_MEMORY_UTILIZATION": "0.8",
            "PREFILLER_TP_SIZE": "1",
            "DECODER_TP_SIZE": "2",
            "MODEL_NAMES": MLA_MODEL,
        },
        (),
        id="mla-p2p-p-tp1-d-tp2",
    ),
    pytest.param(
        {
            "P2P_MODE": "pd",
            "CANONICAL_LAYOUT": "1",
            "GPU_MEMORY_UTILIZATION": "0.8",
            "PREFILLER_TP_SIZE": "2",
            "DECODER_TP_SIZE": "1",
            "MODEL_NAMES": MLA_MODEL,
        },
        (),
        id="mla-pd-p-tp2-d-tp1",
    ),
]

DP_EP_CONFIGS = [
    # P-TP1, D-DPEP=2 (TP=1)
    pytest.param(
        {
            "DP_EP": "1",
            "P2P_MODE": "pd",
            "GPU_MEMORY_UTILIZATION": "0.8",
            "PREFILLER_TP_SIZE": "1",
            "DECODER_TP_SIZE": "2",
            "MODEL_NAMES": MOE_MODEL,
        },
        (),
        id="dp-ep-pd-p-tp1-d-dp2",
    ),
    # P-TP2, D-DPEP=2 (TP=1)
    pytest.param(
        {
            "DP_EP": "1",
            "P2P_MODE": "p2p",
            "CANONICAL_LAYOUT": "1",
            "GPU_MEMORY_UTILIZATION": "0.8",
            "PREFILLER_TP_SIZE": "2",
            "DECODER_TP_SIZE": "2",
            "MODEL_NAMES": MOE_MODEL,
        },
        (),
        id="dp-ep-p2p-p-tp2-d-dp2",
    ),
    # P-DP2 (dense replicas), D-TP1: the proxy pins each prefill to a replica
    pytest.param(
        {"P2P_MODE": "pd", "PREFILLER_DP_SIZE": "2", "MODEL_NAMES": DENSE_MODEL},
        (),
        id="pd-p-dp2-d-tp1",
    ),
]

FEATURE_CONFIGS = [
    pytest.param(
        {"P2P_MODE": "p2p", "MODEL_NAMES": HYBRID_MODEL},
        (),
        id="hybrid-qwen3.5-p2p",
    ),
    pytest.param({"P2P_MODE": "pd", "MODEL_NAMES": SWA_MODEL}, (), id="sw-gemma3-pd"),
    # fp8 pages through the canonical mixed-TP path that bf16 already covers.
    # fp8 KV selects FlashInfer on L4, whose kernel blocks top out at 64 tokens
    # before Blackwell; 128-token blocks get split, which canonical_layout
    # cannot yet certify, so use 64-token blocks.
    pytest.param(
        {
            "P2P_MODE": "pd",
            "CANONICAL_LAYOUT": "1",
            "PREFILLER_TP_SIZE": "1",
            "DECODER_TP_SIZE": "2",
            "PREFILL_BLOCK_SIZE": "64",
            "DECODE_BLOCK_SIZE": "64",
            "VLLM_SERVE_EXTRA_ARGS": "--kv-cache-dtype,fp8",
            "MODEL_NAMES": DENSE_MODEL,
        },
        (),
        id="fp8-pd-p-tp1-d-tp2",
    ),
]

# Two p2p sources, one decoder; prefiller 0 is the one faulted. Each case
# asserts time bounds and recovery instead of accuracy (p2p_fault_check.py).
FAULT_CONFIGS = [
    pytest.param(
        {
            "FAULT_CASE": "stall",
            "NUM_PREFILL_INSTANCES": "2",
            "MODEL_NAMES": DENSE_MODEL,
        },
        (),
        id="fault-stall",
    ),
    pytest.param(
        {
            "FAULT_CASE": "kill",
            "NUM_PREFILL_INSTANCES": "2",
            "MODEL_NAMES": DENSE_MODEL,
        },
        (),
        id="fault-kill",
    ),
    pytest.param(
        {
            "FAULT_CASE": "remove",
            "NUM_PREFILL_INSTANCES": "2",
            "MODEL_NAMES": DENSE_MODEL,
        },
        (),
        id="fault-remove",
    ),
]


def serve_flags(env: dict[str, str]) -> list[str]:
    """The run_accuracy_test.sh flags the step's environment asks for.

    Args:
        env: The step's environment.

    Returns:
        The --attention-backend flag, applied to every config.

    """
    if env.get("ATTENTION_BACKEND"):
        return ["--attention-backend", env["ATTENTION_BACKEND"]]
    return []


def selected_configs(env: dict[str, str]) -> list:
    """The configs the step's environment picks.

    Args:
        env: The step's environment.

    Returns:
        One group's configs, in the order the deleted script ran them.

    """
    if env.get("MLA"):
        return MLA_CONFIGS
    if env.get("DP_EP"):
        return DP_EP_CONFIGS
    if env.get("FEATURES"):
        return FEATURE_CONFIGS
    if env.get("FAULTS"):
        return FAULT_CONFIGS
    return TP_CONFIGS + [DECODER_FIRST_CONFIG]


# The group selectors are consumed here, not by run_accuracy_test.sh; DP_EP is
# also a knob there, set per config, so it must not leak from the step.
SELECTORS = ("MLA", "DP_EP", "FEATURES", "FAULTS")


@pytest.mark.parametrize("config,flags", selected_configs(dict(os.environ)))
def test_p2p_accuracy(config: dict[str, str], flags: tuple[str, ...]):
    env = {k: v for k, v in os.environ.items() if k not in SELECTORS}
    subprocess.run(
        ["bash", str(RUN_ACCURACY_TEST), *flags, *serve_flags(dict(os.environ))],
        env={**env, **config},
        check=True,
    )
