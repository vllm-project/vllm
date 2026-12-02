# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hardware and thread sampler started by the flight recorder, in its own process.

Run as a script (``python -I flight_sidecar.py``) so it imports neither vLLM nor
torch and never holds the engine's GIL. Every second it appends one JSON line to
``--out``: NVML readings sampled at ``--hz`` (SM and memory clocks, power, GPU
and memory utilization, PCIe traffic, temperature, clock-event reasons) and the
CPU share of each thread of the watched processes from ``/proc``, which include
the Rust frontend (``vllm-rs``) when it runs. It exits when the first watched
process does, and on SIGINT or SIGTERM.
"""

import argparse
import json
import os
import signal
import sys
import time

_CLOCK_TICKS = os.sysconf("SC_CLK_TCK")


def _rust_frontend_pids() -> list[int]:
    """Processes whose name starts with `vllm-rs`, the Rust frontend binary."""
    pids: list[int] = []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return pids
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/comm") as comm:
                if comm.read().startswith("vllm-rs"):
                    pids.append(int(entry))
        except OSError:
            continue
    return pids


def _thread_times(pid: int) -> dict[str, float]:
    """CPU seconds per thread of `pid`, keyed `pid/tid:name`."""
    times: dict[str, float] = {}
    task_dir = f"/proc/{pid}/task"
    try:
        tids = os.listdir(task_dir)
    except OSError:
        return times
    for tid in tids:
        try:
            with open(f"{task_dir}/{tid}/stat") as stat:
                raw = stat.read()
        except OSError:
            continue
        # The name sits in parentheses and may hold spaces; fields follow it.
        name = raw[raw.index("(") + 1 : raw.rindex(")")]
        fields = raw[raw.rindex(")") + 2 :].split()
        times[f"{pid}/{tid}:{name}"] = (
            int(fields[11]) + int(fields[12])
        ) / _CLOCK_TICKS
    return times


class _Gpu:
    def __init__(self, index: int):
        import pynvml

        self.nvml = pynvml
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        self.name = pynvml.nvmlDeviceGetName(self.handle)
        reasons = getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None)
        self._reasons = reasons or pynvml.nvmlDeviceGetCurrentClocksThrottleReasons

    def read(self) -> tuple[float, ...]:
        nvml, handle = self.nvml, self.handle
        util = nvml.nvmlDeviceGetUtilizationRates(handle)
        return (
            nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_SM),
            nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_MEM),
            nvml.nvmlDeviceGetPowerUsage(handle) / 1000,
            util.gpu,
            util.memory,
            nvml.nvmlDeviceGetPcieThroughput(handle, nvml.NVML_PCIE_UTIL_TX_BYTES),
            nvml.nvmlDeviceGetPcieThroughput(handle, nvml.NVML_PCIE_UTIL_RX_BYTES),
            nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU),
            self._reasons(handle),
        )


_GPU_FIELDS = (
    "sm_mhz",
    "mem_mhz",
    "power_w",
    "gpu_util",
    "mem_util",
    "pcie_tx_kbps",
    "pcie_rx_kbps",
    "temp_c",
)


def _summarize(samples: list[tuple[float, ...]]) -> dict[str, object]:
    summary: dict[str, object] = {"samples": len(samples)}
    for i, name in enumerate(_GPU_FIELDS):
        values = [sample[i] for sample in samples]
        summary[name] = round(sum(values) / len(values), 1)
        if name in ("sm_mhz", "power_w", "gpu_util"):
            summary[f"{name}_min"] = min(values)
            summary[f"{name}_max"] = max(values)
    reasons = 0
    for sample in samples:
        reasons |= int(sample[-1])
    summary["clock_event_reasons"] = reasons
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, action="append", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--hz", type=float, default=20.0)
    args = parser.parse_args()
    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    pids = args.pid + [pid for pid in _rust_frontend_pids() if pid not in args.pid]

    gpu = None
    error = None
    try:
        gpu = _Gpu(args.gpu)
    except Exception as failure:  # no NVML: keep the thread sampling
        error = f"{type(failure).__name__}: {failure}"
    period = 1.0 / args.hz
    with open(args.out, "a") as out:
        out.write(
            json.dumps(
                {
                    "t": time.monotonic(),
                    "wall": time.time(),
                    "start": True,
                    "pids": pids,
                    "gpu_name": gpu.name if gpu else None,
                    "nvml_error": error,
                }
            )
            + "\n"
        )
        out.flush()
        previous = {pid: _thread_times(pid) for pid in pids}
        previous_at = time.monotonic()
        while os.path.exists(f"/proc/{args.pid[0]}"):
            samples = []
            second_ends = time.monotonic() + 1.0
            while (now := time.monotonic()) < second_ends:
                if gpu is not None:
                    try:
                        samples.append(gpu.read())
                    except Exception:
                        gpu = None
                time.sleep(max(0.0, min(period, second_ends - now)))
            now = time.monotonic()
            elapsed = now - previous_at
            threads = {}
            for pid in pids:
                current = _thread_times(pid)
                for key, seconds in current.items():
                    share = (seconds - previous[pid].get(key, seconds)) / elapsed
                    if share >= 0.01:
                        threads[key] = round(share * 100, 1)
                previous[pid] = current
            previous_at = now
            line: dict[str, object] = {"t": now, "threads_cpu_pct": threads}
            if samples:
                line.update(_summarize(samples))
            out.write(json.dumps(line) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
