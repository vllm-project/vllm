# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare startup on one GPU with a common downloaded model snapshot."""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.resources import files
from pathlib import Path
from statistics import median
from threading import Event

import requests
import torch

from vllm.benchmarks.sweep.server import ServerProcess
from vllm.transformers_utils.repo_utils import hf_api
from vllm.utils.network_utils import get_open_port

MODEL = "Qwen/Qwen2.5-Omni-3B"
MODELS = files("vllm").joinpath("model_executor", "models")
KV_CACHE_MEMORY_BYTES = 2 * 2**30
SAMPLE_INTERVAL_S = 0.05
ORDER = ("baseline", "fixed", "fixed", "baseline") * 2
PROFILE_EXPRESSIONS = {
    "qwen2_audio.py": (
        "chunk_length = feature_extractor.chunk_length",
        "chunk_length = min(feature_extractor.chunk_length, 30)",
    ),
    "qwen2_5_omni_thinker.py": (
        "            feature_extractor.chunk_length * feature_extractor.sampling_rate",
        (
            "            min(\n"
            "                feature_extractor.chunk_length,\n"
            "                30,\n"
            "            )\n"
            "            * feature_extractor.sampling_rate"
        ),
    ),
}
SITECUSTOMIZE = """\
import sys
from importlib.util import spec_from_file_location
from pathlib import Path

class AudioProfileOverlay:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in (
            "vllm.model_executor.models.qwen2_audio",
            "vllm.model_executor.models.qwen2_5_omni_thinker",
        ):
            source = Path(__file__).with_name(fullname.rsplit(".", 1)[-1] + ".py")
            return spec_from_file_location(fullname, source)
        return None

sys.meta_path.insert(0, AudioProfileOverlay())
"""


def make_overlay(directory: Path, *, baseline: bool) -> list[str]:
    directory.mkdir()
    (directory / "sitecustomize.py").write_text(SITECUSTOMIZE)
    for filename, (fixed, previous) in PROFILE_EXPRESSIONS.items():
        source = (MODELS / filename).read_text()
        assert source.count(fixed) == 1, filename
        if baseline:
            source = source.replace(fixed, previous, 1)
        (directory / filename).write_text(source)

    pythonpath = os.pathsep.join(
        filter(None, (str(directory), os.getenv("PYTHONPATH")))
    )
    command = [
        "env",
        f"PYTHONPATH={pythonpath}",
        f"VLLM_CACHE_ROOT={directory / 'vllm-cache'}",
        "VLLM_WORKER_MULTIPROC_METHOD=spawn",
    ]
    subprocess.run(
        [
            *command,
            sys.executable,
            "-c",
            """\
import sys
from importlib.util import find_spec
from pathlib import Path

overlay = Path(sys.argv[1]).resolve()
for name in sys.argv[2:]:
    spec = find_spec(f"vllm.model_executor.models.{name}")
    assert Path(spec.origin).resolve().parent == overlay, spec.origin
""",
            str(directory),
            *[Path(filename).stem for filename in PROFILE_EXPRESSIONS],
        ],
        check=True,
    )
    return command


def run_startup(
    command: list[str], session: requests.Session
) -> dict[str, int | float]:
    free, total = torch.accelerator.get_memory_info(0)
    idle = total - free
    samples = [idle]
    stop_sampling = Event()

    def sample_memory() -> None:
        while not stop_sampling.wait(SAMPLE_INTERVAL_S):
            free, total = torch.accelerator.get_memory_info(0)
            samples.append(total - free)

    server = ServerProcess(command, [], show_stdout=True, session=session)
    with ThreadPoolExecutor(max_workers=1) as executor:
        sampler = executor.submit(sample_memory)
        try:
            server.start(dev_mode=False)
            server.wait_until_ready(
                timeout=300, poll_interval=SAMPLE_INTERVAL_S, request_timeout=1
            )
            ready_seconds = time.monotonic() - server.launch_time
            free, total = torch.accelerator.get_memory_info(0)
            samples.append(total - free)
        finally:
            stop_sampling.set()
            try:
                sampler.result()
            finally:
                forced_shutdown = server.stop(grace_period=30)
    assert not forced_shutdown, "Server needed SIGKILL after startup measurement"
    peak = max(samples)
    return {
        "ready_seconds": ready_seconds,
        "idle_bytes": idle,
        "peak_sampled_bytes": peak,
        "peak_above_idle_bytes": peak - idle,
        "sample_count": len(samples),
    }


def test_omni_audio_startup_comparison(tmp_path: Path) -> None:
    version = sys.version_info[:3]
    assert version >= (3, 14, 4) or (3, 13, 13) <= version < (3, 14)
    assert torch.accelerator.device_count() == 1, "Use one dedicated CUDA device"

    snapshot = hf_api().snapshot_download(
        MODEL,
        allow_patterns=["*.json", "*.jinja", "*.txt", "*.safetensors"],
        token=False,
    )
    processor_config = json.loads(
        (Path(snapshot) / "preprocessor_config.json").read_text()
    )
    assert processor_config["chunk_length"] > 30
    commands = {
        arm: make_overlay(tmp_path / arm, baseline=arm == "baseline")
        for arm in ("baseline", "fixed")
    }
    args = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        snapshot,
        "--host",
        "127.0.0.1",
        "--max-model-len",
        "16384",
        "--max-num-seqs",
        "2",
        "--kv-cache-memory-bytes",
        str(KV_CACHE_MEMORY_BYTES),
        "--enforce-eager",
        "--limit-mm-per-prompt",
        '{"audio":1,"image":0,"video":0}',
    ]
    print(
        json.dumps(
            {
                "model": MODEL,
                "revision": Path(snapshot).name,
                "commit": os.getenv("BUILDKITE_COMMIT"),
                "chunk_length": processor_config["chunk_length"],
                "device": torch.cuda.get_device_name(0),
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "sample_interval_seconds": SAMPLE_INTERVAL_S,
                "serve_args": args,
                "measurement_order": ORDER,
            }
        ),
        flush=True,
    )
    results: dict[str, list[dict[str, int | float]]] = {arm: [] for arm in commands}
    with requests.Session() as session:
        session.trust_env = False
        for iteration, arm in enumerate(("baseline", "fixed", *ORDER), start=-1):
            server_command = [*commands[arm], *args, "--port", str(get_open_port())]
            sample = run_startup(server_command, session)
            print(
                json.dumps({"arm": arm, "iteration": iteration, **sample}), flush=True
            )
            if iteration > 0:
                results[arm].append(sample)

    for arm, runs in results.items():
        summary = {
            key: median(run[key] for run in runs)
            for key in ("ready_seconds", "peak_sampled_bytes", "peak_above_idle_bytes")
        }
        print(
            json.dumps({"arm": arm, "samples": len(runs), "median": summary}),
            flush=True,
        )
