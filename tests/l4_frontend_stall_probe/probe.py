# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experiment only, not for merge: why does the Rust frontend stall on L4 CI hosts?

Alternates default runs with runs that disable transparent huge pages for
`vllm-rs` (`MIMALLOC_ALLOW_THP=0`), and records what the kernel did meanwhile.
Every result is one `PROBE {json}` line.
"""

import ctypes
import glob
import hashlib
import importlib.util
import json
import mmap
import os
import random
import resource
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import regex as re

MODEL = "Qwen/Qwen3.6-35B-A3B-FP8"
TEST = (
    "tests/v1/e2e/spec_decode/mtp/qwen3_5/test_mtp.py"
    "::test_moe_mtp_dp_survives_idle_transitions"
)
ARMS = {"default": {}, "nothp": {"MIMALLOC_ALLOW_THP": "0"}}
CONCURRENCY = 32
STEADY_PASSES = 24
MIB = 1 << 20
MADV_NOHUGEPAGE = 15
VMSTAT = re.compile(
    r"compact_(stall|fail|success|migrate_scanned|free_scanned|isolated)"
    r"|thp_fault_(alloc|fallback|fallback_charge)|allocstall_\w+"
    r"|pgscan_direct|pgsteal_direct|pgmigrate_(success|fail)|pswp(in|out)"
)
START = time.time()


def emit(kind, **fields):
    print(
        "PROBE",
        json.dumps({"kind": kind, "t": round(time.time() - START, 1), **fields}),
    )
    sys.stdout.flush()


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError as error:
        return f"<{type(error).__name__}>"


def vmstat():
    pairs = (line.split() for line in read("/proc/vmstat").splitlines())
    return {k: int(v) for k, v in pairs if VMSTAT.fullmatch(k)}


def delta(before, after):
    return {k: v - before.get(k, 0) for k, v in after.items() if v != before.get(k, 0)}


def host_facts():
    thp = "/sys/kernel/mm/transparent_hugepage"
    cgroup = "/sys/fs/cgroup"
    boot = read("/proc/sys/kernel/random/boot_id")
    emit(
        "host",
        host=hashlib.sha256(boot.encode()).hexdigest()[:10],
        uptime_h=round(float(read("/proc/uptime").split()[0]) / 3600, 1),
        kernel=read("/proc/sys/kernel/osrelease"),
        product=read("/sys/class/dmi/id/product_name"),
        page_size=mmap.PAGESIZE,
        cpus=len(os.sched_getaffinity(0)),
        cc=[c for c in ("gcc", "cc", "clang") if _which(c)],
        thp={
            k: read(f"{thp}/{k}")
            for k in ("enabled", "defrag", "hpage_pmd_size", "khugepaged/defrag")
        },
        sysctl={
            k: read(f"/proc/sys/vm/{k}")
            for k in (
                "compaction_proactiveness",
                "extfrag_threshold",
                "min_free_kbytes",
                "watermark_scale_factor",
                "swappiness",
            )
        },
        cgroup={
            k: read(f"{cgroup}/{k}")
            for k in ("memory.max", "memory.high", "cpu.max", "cpu.weight")
        },
    )


def _which(name):
    from shutil import which

    return which(name)


def host_state():
    keys = ("MemTotal", "MemFree", "MemAvailable", "Cached", "AnonHugePages", "Slab")
    meminfo = dict(line.split(":") for line in read("/proc/meminfo").splitlines())
    # Free blocks per order; order 9 is one 2 MiB huge page.
    buddy = [
        [line.split()[3], *map(int, line.split()[4:])]
        for line in read("/proc/buddyinfo").splitlines()
        if "Normal" in line
    ]
    emit(
        "state",
        mem_gib={k: round(int(meminfo[k].split()[0]) / MIB, 1) for k in keys},
        buddy=buddy,
        loadavg=read("/proc/loadavg"),
        cgroup_mem_gib=_gib(read("/sys/fs/cgroup/memory.current")),
        psi_mem=read("/proc/pressure/memory").replace("\n", " | "),
        psi_cpu=read("/proc/pressure/cpu").replace("\n", " | "),
        vmstat=vmstat(),
    )


def _gib(value):
    return round(int(value) / (1 << 30), 2) if value.isdigit() else value


# --- 1. Page-fault cost alone, with no vLLM code involved ---


def micro(arm):
    """32 threads each fault in a 32 MiB mapping, as fastokens' first encode does."""
    size = 32 * MIB
    huge = 2 * MIB
    advice = mmap.MADV_HUGEPAGE if arm == "huge" else MADV_NOHUGEPAGE
    maps = []
    for _ in range(CONCURRENCY):
        area = mmap.mmap(-1, size + huge, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        area.madvise(advice)
        address = ctypes.addressof(ctypes.c_char.from_buffer(area))
        maps.append((area, (address + huge - 1) // huge * huge))
    barrier = threading.Barrier(CONCURRENCY)

    def touch(address):
        times = []
        barrier.wait()
        for offset in range(0, size, huge):
            start = time.perf_counter()
            ctypes.memset(address + offset, 1, huge)
            times.append(time.perf_counter() - start)
        return times

    before, usage = vmstat(), resource.getrusage(resource.RUSAGE_SELF)
    start = time.perf_counter()
    with ThreadPoolExecutor(CONCURRENCY) as pool:
        times = list(pool.map(touch, [address for _, address in maps]))
    wall = time.perf_counter() - start
    after = resource.getrusage(resource.RUSAGE_SELF)
    blocks = sorted(t for per_thread in times for t in per_thread)
    emit(
        "micro",
        arm=arm,
        wall_s=round(wall, 3),
        block_ms={
            "p50": round(statistics.median(blocks) * 1e3, 3),
            "p99": round(blocks[int(len(blocks) * 0.99)] * 1e3, 3),
            "max": round(blocks[-1] * 1e3, 3),
        },
        sys_s=round(after.ru_stime - usage.ru_stime, 3),
        vmstat=delta(before, vmstat()),
    )


# --- What a vllm-rs process spends its time on ---


def usage_of(pid):
    """CPU time, faults, run-queue delay and memory, without taking mmap_lock."""
    try:
        fields = read(f"/proc/{pid}/stat").rsplit(")", 1)[1].split()
        lines = read(f"/proc/{pid}/status").splitlines()
        status = dict(line.split(":\t", 1) for line in lines if ":\t" in line)
        rss_mib = int(status["VmRSS"].split()[0]) // 1024
        delay = 0
        for path in glob.glob(f"/proc/{pid}/task/*/schedstat"):
            delay += int(read(path).split()[1])
    except (IndexError, KeyError, ValueError):
        return None
    tick = os.sysconf("SC_CLK_TCK")
    return {
        "user_s": int(fields[11]) / tick,
        "sys_s": int(fields[12]) / tick,
        "minflt": int(fields[7]),
        "majflt": int(fields[9]),
        "run_delay_s": round(delay / 1e9, 2),
        "rss_mib": rss_mib,
        "thp_enabled": status.get("THP_enabled", "?").strip(),
    }


def thread_states(pid):
    """Count threads by (state, kernel wait channel or stack top)."""
    counts = {}
    for task in glob.glob(f"/proc/{pid}/task/*"):
        stat = read(f"{task}/stat")
        if ")" not in stat:
            continue
        name = stat[stat.index("(") + 1 : stat.rindex(")")]
        state = stat.rsplit(")", 1)[1].split()[0]
        stack = [s.split()[-1] for s in read(f"{task}/stack").splitlines() if " " in s]
        where = " < ".join(stack[:6]) or read(f"{task}/wchan")
        if state == "S" and re.search("futex|ep_poll|nanosleep", where):
            continue  # Idle.
        key = f"{re.sub('[0-9]+', '', name)}:{state}:{where}"
        counts[key] = counts.get(key, 0) + 1
    return counts


class Watch(threading.Thread):
    """Sample every vllm-rs process until stopped; report each at its end."""

    def __init__(self, **labels):
        super().__init__(daemon=True)
        self.labels = labels
        self.stopping = threading.Event()
        self.seen = {}

    def run(self):
        while not self.stopping.wait(0.5):
            for path in glob.glob("/proc/[0-9]*/comm"):
                if read(path) != "vllm-rs":
                    continue
                pid = path.split("/")[2]
                usage = usage_of(pid)
                if usage is None:
                    continue
                entry = self.seen.setdefault(
                    pid, {"first": time.time(), "vm": vmstat(), "series": [], "at": 0}
                )
                now = round(time.time() - entry["first"], 1)
                entry["last"], entry["vm_end"] = usage, vmstat()
                if now >= entry["at"]:
                    entry["at"] = now + 5
                    entry["series"].append(
                        {
                            "s": now,
                            **usage,
                            "vm": delta(entry["vm"], entry["vm_end"]),
                            "threads": thread_states(pid),
                        }
                    )

    def finish(self):
        self.stopping.set()
        self.join()
        for pid, entry in self.seen.items():
            if len(entry["series"]) < 2:  # The launcher's dry run.
                continue
            emit("frontend", pid=pid, **self.labels, series=entry["series"])


# --- 2. A fresh frontend with no engine: startup, first burst, steady state ---


def vllm_rs():
    spec = importlib.util.find_spec("vllm")
    assert spec is not None and spec.submodule_search_locations
    return f"{spec.submodule_search_locations[0]}/vllm-rs"


def snapshot():
    if path := os.environ.get("PROBE_MODEL_DIR"):
        return path
    from vllm.model_executor.model_loader.weight_utils import download_weights_from_hf

    return download_weights_from_hf(MODEL, None, allow_patterns=["*.json", "*.jinja"])


def make_prompts(count, words):
    rng = random.Random(0)
    letters = "etaoinshrdlucmfwypvbgkjqxz"
    vocab = [
        "".join(rng.choices(letters, weights=range(26, 0, -1), k=rng.randint(2, 11)))
        for _ in range(200_000)
    ]
    return [" ".join(rng.choices(vocab, k=words)) for _ in range(count)]


def render(arm, model_dir, prompts):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    command = [vllm_rs(), "render", model_dir, "--host", "127.0.0.1"]
    command += ["--port", str(port), "--max-model-len", "32768"]
    command += ["--served-model-name", "m", "--language-model-only"]
    before = vmstat()
    start = time.perf_counter()
    process = subprocess.Popen(
        command,
        env={**os.environ, **ARMS[arm]},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    def post(prompt):
        body = {"model": "m", "prompt": prompt, "max_tokens": 1}
        request = urllib.request.Request(
            f"{base}/v1/completions/render",
            json.dumps(body).encode(),
            {"content-type": "application/json"},
        )
        sent = time.perf_counter()
        with urllib.request.urlopen(request, timeout=600) as response:
            response.read()
        return time.perf_counter() - sent

    try:
        while True:
            try:
                urllib.request.urlopen(f"{base}/health", timeout=5).read()
                break
            except OSError:
                if process.poll() is not None:
                    emit("render", arm=arm, error=f"exit {process.returncode}")
                    return
                time.sleep(0.02)
        ready = time.perf_counter() - start
        at_ready, vm_ready = usage_of(process.pid), vmstat()
        with ThreadPoolExecutor(CONCURRENCY) as pool:
            burst = list(
                pool.map(post, [f"Request {i}: continue." for i in range(CONCURRENCY)])
            )
            after_burst, vm_burst = usage_of(process.pid), vmstat()
            result = {}
            if prompts:
                list(pool.map(post, prompts[:CONCURRENCY]))  # Fill the word caches.
                used = usage_of(process.pid)
                begin = time.perf_counter()
                for _ in range(STEADY_PASSES):
                    list(pool.map(post, prompts))
                done = usage_of(process.pid)
                result = {
                    "steady_wall_s": round(time.perf_counter() - begin, 3),
                    "steady_cpu_s": round(
                        done["user_s"] + done["sys_s"] - used["user_s"] - used["sys_s"],
                        2,
                    ),
                }
        emit(
            "render",
            arm=arm,
            ready_s=round(ready, 2),
            burst_max_s=round(max(burst), 3),
            burst_p50_s=round(statistics.median(burst), 3),
            at_ready=at_ready,
            after_burst=after_burst,
            vm_startup=delta(before, vm_ready),
            vm_burst=delta(vm_ready, vm_burst),
            **result,
        )
    finally:
        process.terminate()
        process.wait()


# --- 3. The failing test itself ---


def full_test(arm):
    watch = Watch(arm=arm)
    watch.start()
    start = time.time()
    process = subprocess.Popen(
        ["pytest", "-v", "-s", TEST],
        env={**os.environ, **ARMS[arm]},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    latencies, stamps, servers = [], {}, []
    ansi = re.compile(r"\x1b\[[0-9;]*m")
    assert process.stdout is not None
    for line in process.stdout:
        line = ansi.sub("", line)
        if "Launching RemoteOpenAIServer" in line:
            latencies, stamps = [], {}
            servers.append({"latencies": latencies, "stamps": stamps})
        for key, text in (
            ("selected", "Frontend selection:"),
            ("tokenizer", "loading tokenizer with fastokens"),
            ("backend", "loaded text backend"),
            ("engines", "bootstrapped engines connected"),
            ("ready", "OpenAI server is ready"),
            ("sigterm", "Sent SIGTERM"),
        ):
            if text in line:
                stamps[key] = round(time.time() - start, 1)
        match = re.search(r'uri="/v1/completions".*latency=([\d.]+)(ms|s)', line)
        if match:
            latencies.append(float(match[1]) * (1e-3 if match[2] == "ms" else 1))
        if re.match(r"(FAILED|ERROR|=+ .* in )", line) or "Error:" in line:
            print(line, end="")
    code = process.wait()
    watch.finish()
    for index, server in enumerate(servers):
        times = server["latencies"]
        emit(
            "test",
            arm=arm,
            server=index,
            returncode=code,
            stamps=server["stamps"],
            completed=len(times),
            first_batch_max_s=round(max(times[:32]), 2) if times else None,
            later_max_s=round(max(times[32:]), 2) if times[32:] else None,
        )


def main():
    budget = float(os.environ.get("PROBE_MINUTES", "50")) * 60
    flip = int(os.environ.get("BUILDKITE_PARALLEL_JOB", "0")) % 2
    model_dir = snapshot()
    prompts = make_prompts(count=256, words=4000)
    host_facts()
    round_index = 0
    while time.time() - START < budget:
        order = list(ARMS)
        if (round_index + flip) % 2:
            order.reverse()
        host_state()
        for arm in ("huge", "small") if order[0] == "default" else ("small", "huge"):
            micro(arm)
        for repeat in range(4):
            for arm in order if repeat % 2 == 0 else reversed(order):
                render(arm, model_dir, prompts if repeat < 2 else None)
        if not os.environ.get("PROBE_SKIP_TEST"):
            for arm in order:
                if time.time() - START < budget:
                    full_test(arm)
        round_index += 1
    host_state()


if __name__ == "__main__":
    main()
