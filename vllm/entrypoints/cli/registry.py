# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import NamedTuple


class CommandSpec(NamedTuple):
    module: str
    help: str


# In the order displayed by top-level help.
CLI_COMMANDS = {
    "chat": CommandSpec(
        "openai", "Generate chat completions via the running API server."
    ),
    "complete": CommandSpec(
        "openai",
        "Generate text completions based on the given prompt "
        "via the running API server.",
    ),
    "serve": CommandSpec(
        "serve",
        "Launch a local OpenAI-compatible API server to serve LLM "
        "completions via HTTP.",
    ),
    "launch": CommandSpec("launch", "Launch individual vLLM components."),
    "bench": CommandSpec("benchmark.main", "vLLM bench subcommand."),
    "collect-env": CommandSpec(
        "collect_env", "Start collecting environment information."
    ),
    "download-kernels": CommandSpec(
        "download_kernels", "Install precompiled kernels for faster startup."
    ),
    "preload": CommandSpec(
        "preload", "Run the zero-CUDA WeightVault keepalive server for fast restarts."
    ),
    "run-batch": CommandSpec(
        "run_batch", "Run batch prompts and write results to file."
    ),
    "snapshot": CommandSpec(
        "snapshot", "Create, inspect, or restore an initialized vLLM snapshot."
    ),
}
