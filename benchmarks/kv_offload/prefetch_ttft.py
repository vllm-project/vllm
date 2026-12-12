# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""First-token latency of the KV offloading `kv.prefetch` hint.

The offloading connector can be told, ahead of a request, which block hashes
it should pull back from a slower tier into the GPU pool. This benchmark
measures what that hint does to the first token of a request whose prefix was
already offloaded.

Every measured request starts from an empty GPU prefix cache, so the only
difference between the arms is where its KV comes from:

* `A`  no offloading connector and no hint. The shared prefix is prefilled
  from scratch, which is the cost of recomputing it.
* `B`  offloading enabled, no hint. The prefix is found in the CPU tier and
  loaded on the ordinary synchronous path.
* `C`  offloading enabled, one `kv.prefetch` hint carried by a tiny carrier
  request. The engine is left idle between the carrier and the target.
* `De` like `C`, but the engine keeps stepping inside the lead window, which
  is what a busy server does while the connector still has pending work.

What this does NOT prove:

* It does not show the hint helps under concurrency, with another model, with
  another block size, or with more than one GPU.
* It does not measure throughput, tail latency beyond the requests run, or
  anything about a tier other than the one configured here.
* Arm `A` is a recompute baseline, not a like-for-like comparison against a
  server that has offloading switched off.
* A `hints_published` of 0 in arm `C` is a harness artifact: an idle engine
  never receives the worker's report. Arm `De` exists to show the hint
  settling, and the counter is only meaningful when the engine steps.
* The numbers are only comparable across arms, and across runs, when the
  `head` field matches.

Evidence rule: a run only counts as evidence when the reported `head` matches
the tree the script ran on. The head is `git rev-parse HEAD` of the checkout
that contains this file (or `--head`), and `tree_dirty` says whether the
working tree had uncommitted changes at run time.

Example:
    python benchmarks/kv_offload/prefetch_ttft.py --arm C \\
        --model /models/Qwen3-8B --num-requests 5 --prefix-tokens 16384 \\
        --output /tmp/prefetch_c.json

"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

ARMS: tuple[str, ...] = ("A", "B", "C", "De")

ARM_MEANING: dict[str, str] = {
    "A": "no offloading connector, no hint: the prefix is recomputed",
    "B": "offloading on, no hint: the ordinary synchronous load path",
    "C": "offloading on, one kv.prefetch hint, engine idle in the lead window",
    "De": "like C, with the engine stepped inside the lead window",
}

HINT_ACTION_TYPE = "kv.prefetch"
HINT_ACTION_VERSION = "1.0"
HINT_PROTOCOL_VERSION = "0.1"

OFFLOAD_BACKENDS = ("CPUOffloadingSpec", "TieringOffloadingSpec", "FSOffloadingSpec")

_ID_SUFFIX = re.compile(r"-[0-9a-f]{8}$")


def _base_id(request_id: str) -> str:
    """Strip the per-request suffix the engine adds before the scheduler."""
    return _ID_SUFFIX.sub("", request_id)


def engine_group(arm: str) -> str:
    """Engine configuration an arm needs: `plain` or `offload`.

    Args:
        arm: One of `ARMS`.

    Returns:
        The name of the engine configuration the arm must run on.

    """
    return "plain" if arm == "A" else "offload"


def group_arms_by_engine(arms: list[str]) -> list[list[str]]:
    """Split arms into runs that share one engine configuration.

    Args:
        arms: Arms in the order they should be measured.

    Returns:
        A list of arm lists, one per engine configuration, in order.

    """
    groups: dict[str, list[str]] = {}
    for arm in arms:
        groups.setdefault(engine_group(arm), []).append(arm)
    return list(groups.values())


def build_parser() -> argparse.ArgumentParser:
    """Build the command line of the benchmark.

    Returns:
        The argument parser, ready for `parse_args`.

    """
    parser = argparse.ArgumentParser(
        description="Measure first-token latency of the kv.prefetch hint.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--arm", choices=ARMS, help="Single arm to measure.")
    parser.add_argument(
        "--arms",
        nargs="+",
        help="Several arms, comma or space separated (default: all).",
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=5,
        help="Measured requests per arm (default: 5).",
    )
    parser.add_argument(
        "--prefix-tokens",
        type=int,
        default=16384,
        help="Tokens of the shared prefix (default: 16384).",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=64,
        help="Tokens per KV block (default: 64).",
    )
    parser.add_argument("--model", default="", help="Model path or name.")
    parser.add_argument(
        "--offload-backend",
        choices=OFFLOAD_BACKENDS,
        default="CPUOffloadingSpec",
        help="Offloading spec of the connector (default: CPUOffloadingSpec).",
    )
    parser.add_argument(
        "--cpu-offload-gb",
        type=float,
        default=6.0,
        help="GiB of the CPU offloading tier (default: 6).",
    )
    parser.add_argument(
        "--blocks-per-chunk",
        type=int,
        default=8,
        help="Offloading chunk size in blocks (default: 8).",
    )
    parser.add_argument(
        "--async-scheduling",
        action="store_true",
        help="Enable vLLM async scheduling.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Prompt seed.")
    parser.add_argument("--output", help="Write the JSON records here.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan and exit without loading a model.",
    )
    parser.add_argument(
        "--head",
        help="Commit to report instead of `git rev-parse HEAD`.",
    )
    parser.add_argument(
        "--hint-lead-seconds",
        type=float,
        default=2.0,
        help="Gap between the carrier and the target (default: 2.0).",
    )
    parser.add_argument(
        "--carrier-tokens",
        type=int,
        default=3,
        help="Tokens of the request that carries the hint (default: 3).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        help="Override the model's maximum sequence length.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.85,
        help="Fraction of GPU memory for weights and KV (default: 0.85).",
    )
    parser.add_argument("--dtype", default="float16", help="Weight dtype.")
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Run without CUDA graphs.",
    )
    parser.add_argument(
        "--settle-seconds",
        type=float,
        default=0.2,
        help="Pause between settling steps (default: 0.2).",
    )
    parser.add_argument(
        "--settle-rounds",
        type=int,
        default=120,
        help="Settling steps before giving up (default: 120).",
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run the arms here instead of in a child process per engine.",
    )
    parser.add_argument("--job-spec", help=argparse.SUPPRESS)
    parser.add_argument("--child-out", help=argparse.SUPPRESS)
    return parser


def resolve_arms(parser: argparse.ArgumentParser, args: Any) -> list[str]:
    """Resolve `--arm` and `--arms` into an ordered list of arms.

    Args:
        parser: The parser, used to report a usage error.
        args: Parsed arguments.

    Returns:
        The arms to measure, in order, without duplicates.

    """
    if args.arm and args.arms:
        parser.error("--arm and --arms are mutually exclusive")
    if args.arm:
        return [args.arm]
    if not args.arms:
        return list(ARMS)
    arms: list[str] = []
    for token in args.arms:
        for arm in token.split(","):
            arm = arm.strip()
            if not arm:
                continue
            if arm not in ARMS:
                parser.error(f"unknown arm {arm!r}, expected one of {ARMS}")
            if arm not in arms:
                arms.append(arm)
    return arms or list(ARMS)


def find_repo_root(start: str) -> str | None:
    """Walk up from `start` looking for a checkout.

    Args:
        start: Directory to start from.

    Returns:
        The checkout root, or None when there is none above `start`.

    """
    path = os.path.abspath(start)
    while True:
        if os.path.exists(os.path.join(path, ".git")):
            return path
        parent = os.path.dirname(path)
        if parent == path:
            return None
        path = parent


def repo_state(args: Any) -> dict[str, Any]:
    """Report the commit the run is evidence for.

    Args:
        args: Parsed arguments; `--head` overrides the git query.

    Returns:
        A dict with `head`, `tree_dirty` and `repo_root`.

    """
    root = find_repo_root(os.path.dirname(os.path.abspath(__file__)))
    if args.head:
        return {"head": args.head, "tree_dirty": None, "repo_root": root}
    if root is None:
        return {"head": "unknown", "tree_dirty": None, "repo_root": None}
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "head": head.stdout.strip() or "unknown",
        "tree_dirty": bool(status.stdout.strip()),
        "repo_root": root,
    }


def build_plan(args: Any, arms: list[str], repo: dict[str, Any]) -> dict[str, Any]:
    """Describe what a real run would do, without loading a model.

    Args:
        args: Parsed arguments.
        arms: The arms that would be measured.
        repo: The repository state to report.

    Returns:
        The plan, as a JSON-serializable dict.

    """
    return {
        "dry_run": True,
        "head": repo["head"],
        "tree_dirty": repo["tree_dirty"],
        "model": args.model,
        "prefix_tokens": args.prefix_tokens,
        "block_size": args.block_size,
        "num_requests": args.num_requests,
        "seed": args.seed,
        "async_scheduling": args.async_scheduling,
        "offload_backend": args.offload_backend,
        "cpu_offload_gb": args.cpu_offload_gb,
        "blocks_per_chunk": args.blocks_per_chunk,
        "hint_lead_seconds": args.hint_lead_seconds,
        "hint_envelope": {
            "protocol_version": HINT_PROTOCOL_VERSION,
            "action_type": HINT_ACTION_TYPE,
            "action_version": HINT_ACTION_VERSION,
            "payload_keys": ["block_hashes"],
            "payload_value": "hex of every full-block hash, in token order",
        },
        "arms": [
            {
                "arm": arm,
                "meaning": ARM_MEANING[arm],
                "engine_group": engine_group(arm),
                "hint": arm in ("C", "De"),
                "engine_stepped_in_window": arm == "De",
            }
            for arm in arms
        ],
    }


def make_prompt_ids(args: Any, vocab_size: int) -> list[int]:
    """Build the shared prefix as deterministic synthetic token ids.

    Args:
        args: Parsed arguments; `seed` and `prefix_tokens` are used.
        vocab_size: Exclusive upper bound of the token ids.

    Returns:
        A list of `prefix_tokens` token ids.

    """
    rng = random.Random(args.seed)
    return [rng.randrange(vocab_size) for _ in range(args.prefix_tokens)]


def build_prefetch_envelope(
    block_hashes: list[bytes], message_id: str, action_id: str
) -> Any:
    """Build the `kv.prefetch` hint envelope for a list of block hashes.

    Args:
        block_hashes: Per-block hashes, in token order.
        message_id: Identifier of the envelope.
        action_id: Identifier of the single action inside it.

    Returns:
        A `KvHintsEnvelope` carrying one `KvHintAction`.

    """
    from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope

    return KvHintsEnvelope(
        protocol_version=HINT_PROTOCOL_VERSION,
        message_id=message_id,
        actions=[
            KvHintAction(
                action_id=action_id,
                action_type=HINT_ACTION_TYPE,
                action_version=HINT_ACTION_VERSION,
                payload={"block_hashes": [h.hex() for h in block_hashes]},
            )
        ],
    )


def verify_hint_contract() -> dict[str, Any]:
    """Compare this script's hint constants with the connector's own.

    Returns:
        A dict naming the production constants and whether they match.

    """
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.prefetch import (
        PREFETCH_ACTION_TYPE,
        PREFETCH_ACTION_VERSION,
    )

    return {
        "action_type": PREFETCH_ACTION_TYPE,
        "action_version": PREFETCH_ACTION_VERSION,
        "matches_script": (
            PREFETCH_ACTION_TYPE == HINT_ACTION_TYPE
            and PREFETCH_ACTION_VERSION == HINT_ACTION_VERSION
        ),
    }


def _device_name() -> str:
    """Name of the accelerator the engine runs on.

    vLLM runs on CUDA, ROCm and Ascend NPU; `torch.cuda` is absent on a
    CPU-only torch build even when `torch_npu` drives the real device.
    """
    import torch  # deferred: this module imports without torch installed

    for module_name in ("npu", "cuda"):
        module = getattr(torch, module_name, None)
        if module is None or not module.is_available():
            continue
        try:
            return module.get_device_name(0)
        except Exception:  # pragma: no cover - driver specific
            return module_name
    return "cpu"


class PrefetchRunner:
    """One engine, the hooks that observe it, and the measurement loop.

    The scheduler-side objects are wrapped from the outside; no vLLM file is
    edited and no test-only module is imported.
    """

    def __init__(self, args: Any, offload: bool) -> None:
        """Create the runner.

        Args:
            args: Parsed arguments.
            offload: Whether the engine gets the offloading connector.

        """
        self.args = args
        self.offload = offload
        self.llm: Any = None
        self.eng: Any = None
        self.sched: Any = None
        self.cs: Any = None
        self.block_hashes: dict[str, list[bytes]] = {}
        self.live: set[str] = set()
        self.first_seen: dict[str, tuple[float, float]] = {}
        self.done: dict[str, dict[str, Any]] = {}
        self.t_submit: dict[str, float] = {}
        self.counters = {"published": 0, "drained": 0, "discarded": 0, "failed": 0}
        self.env_info: dict[str, Any] = {}
        self.hint_contract: dict[str, Any] = {}
        self.hint_roundtrip_ok: bool | None = None
        self._seq = 0

    def _next_id(self, prefix: str) -> str:
        """Return a request id no other request in this run uses."""
        self._seq += 1
        return f"{prefix}-{self._seq}"

    @property
    def vocab_size(self) -> int:
        """Size of the tokenizer vocabulary."""
        tokenizer = self.llm.get_tokenizer()
        return int(getattr(tokenizer, "vocab_size", 0) or len(tokenizer))

    def start(self) -> None:
        """Build the engine and wrap the scheduler-side objects."""
        os.environ.setdefault("VLLM_USE_V1", "1")
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

        import torch

        import vllm
        from vllm import LLM
        from vllm.config import KVTransferConfig

        args = self.args
        kv_transfer_config = None
        if self.offload:
            kv_transfer_config = KVTransferConfig(
                kv_connector="OffloadingConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "cpu_bytes_to_use": int(args.cpu_offload_gb * (1 << 30)),
                    "blocks_per_chunk": args.blocks_per_chunk,
                    "spec_name": args.offload_backend,
                },
            )
        kwargs: dict[str, Any] = {
            "model": args.model,
            "dtype": args.dtype,
            "block_size": args.block_size,
            "enable_prefix_caching": True,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "enforce_eager": args.enforce_eager,
            "async_scheduling": args.async_scheduling,
            "kv_transfer_config": kv_transfer_config,
        }
        if args.max_model_len is not None:
            kwargs["max_model_len"] = args.max_model_len
        self.llm = LLM(**kwargs)
        self.eng = self.llm.llm_engine
        core = getattr(self.eng.engine_core, "engine_core", self.eng.engine_core)
        self.sched = core.scheduler
        self.cs = getattr(self.sched.connector, "connector_scheduler", None)

        cache_config = self.eng.vllm_config.cache_config
        scheduler_config = self.eng.vllm_config.scheduler_config
        self.env_info = {
            "vllm": vllm.__version__,
            "torch": torch.__version__,
            "python": sys.version.split()[0],
            "device": _device_name(),
            "engine_core": type(core).__name__,
            "block_size": cache_config.block_size,
            "num_gpu_blocks": cache_config.num_gpu_blocks,
            "max_num_batched_tokens": scheduler_config.max_num_batched_tokens,
            "async_scheduling": scheduler_config.async_scheduling,
            "blocks_per_chunk": (
                None if self.cs is None else self.cs.config.blocks_per_chunk
            ),
        }
        if self.cs is not None:
            self.hint_contract = verify_hint_contract()
        self._hook()

    def _hook(self) -> None:
        """Wrap the scheduler-side calls the measurement reads."""
        scheduler = self.sched
        original_add = scheduler.add_request

        def add_request(request: Any) -> Any:
            hashes = list(getattr(request, "block_hashes", []) or [])
            self.block_hashes[request.request_id] = hashes
            self.block_hashes.setdefault(_base_id(request.request_id), hashes)
            return original_add(request)

        scheduler.add_request = add_request

        connector = self.cs
        if connector is None:
            return

        original_finish = connector._finish_prefetch_job

        def finish_prefetch_job(job_id: int, job_status: Any) -> Any:
            out = original_finish(job_id, job_status)
            if getattr(job_status, "failed", False):
                self.counters["failed"] += 1
            else:
                self.counters["published"] += 1
            return out

        connector._finish_prefetch_job = finish_prefetch_job

        original_discard = connector._discard_prefetch_job

        def discard_prefetch_job(job_id: int) -> Any:
            self.counters["discarded"] += 1
            return original_discard(job_id)

        connector._discard_prefetch_job = discard_prefetch_job

        original_drain = connector._drain_prefetch_hints

        def drain_prefetch_hints() -> Any:
            before = set(connector._prefetch_jobs)
            out = original_drain()
            self.counters["drained"] += len(set(connector._prefetch_jobs) - before)
            return out

        connector._drain_prefetch_hints = drain_prefetch_hints

    def submit(self, rid: str, token_ids: list[int], hints: Any = None) -> None:
        """Add one request and remember that it still has to finish.

        Args:
            rid: Request id.
            token_ids: Prompt token ids.
            hints: Optional `KvHintsEnvelope` to attach to the request.

        """
        from vllm import SamplingParams

        params = SamplingParams(max_tokens=1, temperature=0)
        self.live.add(rid)
        self.t_submit[rid] = time.perf_counter()
        self.eng.add_request(
            rid, {"prompt_token_ids": list(token_ids)}, params, kv_hints=hints
        )

    def pump(self, max_steps: int = 100000) -> int:
        """Step the engine until every tracked request has finished.

        Args:
            max_steps: Upper bound on engine steps before giving up.

        Returns:
            The number of steps taken.

        Raises:
            RuntimeError: If a tracked request never finished.

        """
        steps = 0
        while self.live and steps < max_steps:
            t0 = time.perf_counter()
            outputs = self.eng.step()
            t1 = time.perf_counter()
            steps += 1
            for out in outputs:
                rid = out.request_id
                if rid not in self.live:
                    continue
                self.first_seen.setdefault(rid, (t0, t1))
                if out.finished:
                    self.done[rid] = {
                        "t_first_step_start": self.first_seen[rid][0],
                        "t_first_step_end": self.first_seen[rid][1],
                        "num_cached_tokens": getattr(out, "num_cached_tokens", None),
                        "prompt_tokens": len(out.prompt_token_ids or []),
                    }
                    self.live.discard(rid)
        if self.live:
            raise RuntimeError(f"requests never finished: {sorted(self.live)[:5]}")
        return steps

    def _plan(self, block_hashes: list[bytes]) -> Any:
        """Plan the prefetch the hashes would produce, or None."""
        if self.cs is None:
            return None
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.prefetch import (
            plan_prefetch,
        )

        groups = self.cs._group_configs_by_id
        group_ids = tuple(sorted(groups))
        if not group_ids:
            return None
        return plan_prefetch(
            tuple(block_hashes),
            hashes_per_chunk=groups[group_ids[0]].hashes_per_chunk,
            blocks_per_chunk=self.cs.config.blocks_per_chunk,
            group_ids=group_ids,
        )

    def _probe(self) -> None:
        """Run one tiny request so the engine takes a step."""
        self.submit(self._next_id("probe"), [1, 2, 3])
        self.pump()
        time.sleep(self.args.settle_seconds)

    def _settle_stores(self, block_hashes: list[bytes]) -> None:
        """Step until the offloading tier serves every chunk of a prefix."""
        if self.cs is None:
            return
        from vllm.v1.kv_offload.base import LookupResult, ReqContext

        plan = self._plan(block_hashes)
        if plan is None:
            return
        keys = [key for group in plan.keys_by_group.values() for key in group]
        context = ReqContext(req_id="bench-probe")
        for _ in range(self.args.settle_rounds):
            self._probe()
            if all(
                self.cs.manager.lookup(key, context) is LookupResult.HIT for key in keys
            ):
                return

    def _settle_prefetch(self, tag: str) -> None:
        """Step until no prefetch hint or job is left in flight."""
        if self.cs is None:
            return
        for _ in range(self.args.settle_rounds):
            if not self.cs._prefetch_jobs and not self.cs._pending_prefetch_hints:
                return
            self._probe()

    def warm(self, token_ids: list[int]) -> list[bytes]:
        """Run one untimed request and return the prefix's block hashes.

        In the offloading configuration this also stores the prefix in the
        tier, so the measured arms find it there.

        Args:
            token_ids: Prompt token ids of the shared prefix.

        Returns:
            The per-block hashes the scheduler computed for the prefix.

        Raises:
            RuntimeError: If the scheduler reported no block hashes.

        """
        rid = "warm"
        self.submit(rid, token_ids)
        self.pump()
        hashes = self.block_hashes.get(rid) or []
        if not hashes:
            raise RuntimeError("the scheduler reported no block hashes")
        self._settle_stores(hashes)
        self._settle_prefetch("warm")
        if self.cs is not None:
            from vllm.distributed.kv_transfer.kv_connector.v1.offloading import (
                prefetch as offloading_prefetch,
            )

            envelope = build_prefetch_envelope(hashes, "bench-check", "pf-check")
            decoded = offloading_prefetch.decode_prefetch_hashes(envelope)
            self.hint_roundtrip_ok = tuple(decoded) == tuple(hashes)
        return hashes

    def measure(
        self, arm: str, token_ids: list[int], block_hashes: list[bytes]
    ) -> list[dict[str, Any]]:
        """Run one arm and return its per-request records.

        Args:
            arm: One of `ARMS`.
            token_ids: Prompt token ids of the shared prefix.
            block_hashes: The prefix's per-block hashes, for the hint.

        Returns:
            One record per measured request, in order.

        """
        records: list[dict[str, Any]] = []
        carrier_ids = [min(9707, self.vocab_size - 1)] * self.args.carrier_tokens
        for iteration in range(self.args.num_requests):
            before = dict(self.counters)
            self.llm.reset_prefix_cache()
            time.sleep(self.args.settle_seconds)
            carrier = None
            steps_in_window = 0
            if arm in ("C", "De"):
                envelope = build_prefetch_envelope(
                    block_hashes, f"{arm}-{iteration}", f"pf-{iteration}"
                )
                carrier = self._next_id(f"carrier-{arm}")
                self.submit(carrier, carrier_ids, hints=envelope)
                self.pump()
                deadline = time.perf_counter() + self.args.hint_lead_seconds
                if arm == "De":
                    while time.perf_counter() < deadline:
                        self.eng.step()
                        steps_in_window += 1
                else:
                    time.sleep(max(0.0, deadline - time.perf_counter()))
            rid = self._next_id(arm)
            self.submit(rid, token_ids)
            self.pump()
            done = self.done[rid]
            t0 = self.t_submit[rid]
            carrier_ttft = None
            if carrier is not None:
                carrier_ttft = (
                    self.done[carrier]["t_first_step_end"] - self.t_submit[carrier]
                )
            records.append(
                {
                    "iter": iteration,
                    "ttft_seconds": done["t_first_step_end"] - t0,
                    "ttft_lower_bound_seconds": done["t_first_step_start"] - t0,
                    "num_cached_tokens": done["num_cached_tokens"],
                    "prompt_tokens": done["prompt_tokens"],
                    "carrier_ttft_seconds": carrier_ttft,
                    "steps_in_window": steps_in_window,
                    "hints_published": self.counters["published"] - before["published"],
                    "hints_drained": self.counters["drained"] - before["drained"],
                    "hints_discarded": self.counters["discarded"] - before["discarded"],
                    "hints_failed": self.counters["failed"] - before["failed"],
                }
            )
            self._settle_prefetch(f"{arm}-{iteration}")
        return records

    def shutdown(self) -> None:
        """Drop the engine so a later group in this process can start one."""
        self.llm = None
        self.eng = None
        self.sched = None
        self.cs = None


def build_record(
    args: Any,
    arm: str,
    repo: dict[str, Any],
    per_request: list[dict[str, Any]],
    runner: PrefetchRunner,
) -> dict[str, Any]:
    """Assemble the JSON record of one arm.

    Args:
        args: Parsed arguments.
        arm: The arm that was measured.
        repo: The repository state to report.
        per_request: The per-request records of the arm.
        runner: The runner that measured it.

    Returns:
        The arm record, as a JSON-serializable dict.

    """
    latencies = [record["ttft_seconds"] for record in per_request]
    hinted = arm in ("C", "De")
    return {
        "arm": arm,
        "arm_meaning": ARM_MEANING[arm],
        "model": args.model,
        "prefix_tokens": args.prefix_tokens,
        "block_size": runner.env_info.get("block_size"),
        "num_requests": len(per_request),
        "first_token_latency_seconds": latencies,
        "ttft_median_seconds": statistics.median(latencies) if latencies else None,
        "ttft_mean_seconds": statistics.fmean(latencies) if latencies else None,
        "hints_published": sum(r["hints_published"] for r in per_request),
        "hints_drained": sum(r["hints_drained"] for r in per_request),
        "hints_discarded": sum(r["hints_discarded"] for r in per_request),
        "hints_failed": sum(r["hints_failed"] for r in per_request),
        "engine_stepped_in_window": arm == "De",
        "steps_in_window_total": sum(r["steps_in_window"] for r in per_request),
        "head": repo["head"],
        "tree_dirty": repo["tree_dirty"],
        "seed": args.seed,
        "async_scheduling": runner.env_info.get("async_scheduling"),
        "offload_backend": args.offload_backend if runner.offload else None,
        "cpu_offload_gb": args.cpu_offload_gb if runner.offload else 0.0,
        "blocks_per_chunk": runner.env_info.get("blocks_per_chunk"),
        "hint_lead_seconds": args.hint_lead_seconds if hinted else None,
        "hint_contract": runner.hint_contract,
        "hint_roundtrip_ok": runner.hint_roundtrip_ok,
        "requests": per_request,
        "environment": runner.env_info,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def run_group(args: Any, arms: list[str], repo: dict[str, Any]) -> list[dict[str, Any]]:
    """Measure a set of arms that share one engine configuration.

    Args:
        args: Parsed arguments.
        arms: The arms to measure; all must share an engine group.
        repo: The repository state to report.

    Returns:
        One record per arm, in the order the arms were given.

    Raises:
        RuntimeError: If the arms do not share an engine configuration.

    """
    if len({engine_group(arm) for arm in arms}) != 1:
        raise RuntimeError("arms of one run must share an engine configuration")
    runner = PrefetchRunner(args, offload=engine_group(arms[0]) == "offload")
    runner.start()
    token_ids = make_prompt_ids(args, runner.vocab_size)
    block_hashes = runner.warm(token_ids)
    records = [
        build_record(
            args, arm, repo, runner.measure(arm, token_ids, block_hashes), runner
        )
        for arm in arms
    ]
    runner.shutdown()
    return records


def run_group_child(
    args: Any, arms: list[str], repo: dict[str, Any]
) -> list[dict[str, Any]]:
    """Measure one engine group in a child process and read its records.

    Args:
        args: Parsed arguments.
        arms: The arms of the group.
        repo: The repository state to report.

    Returns:
        The records the child wrote.

    Raises:
        SystemExit: If the child failed or wrote nothing.

    """
    with tempfile.TemporaryDirectory() as tmp:
        spec = os.path.join(tmp, "job.json")
        out = os.path.join(tmp, "records.json")
        with open(spec, "w", encoding="utf-8") as handle:
            json.dump({"args": vars(args), "arms": arms, "repo": repo}, handle)
        command = [
            sys.executable,
            os.path.abspath(__file__),
            "--job-spec",
            spec,
            "--child-out",
            out,
        ]
        code = subprocess.run(command, env=os.environ.copy(), check=False).returncode
        if code != 0 or not os.path.exists(out):
            raise SystemExit(f"arm group {arms} failed with exit code {code}")
        with open(out, encoding="utf-8") as handle:
            return json.load(handle)


def run_child(args: Any) -> int:
    """Run the arms of one engine group in this process.

    Args:
        args: Parsed arguments; `job_spec` and `child_out` are required.

    Returns:
        The process exit code.

    """
    with open(args.job_spec, encoding="utf-8") as handle:
        payload = json.load(handle)
    child_args = argparse.Namespace(**payload["args"])
    child_args.job_spec = None
    child_args.child_out = None
    records = run_group(child_args, payload["arms"], payload["repo"])
    with open(args.child_out, "w", encoding="utf-8") as handle:
        json.dump(records, handle)
    return 0


def emit(records: list[dict[str, Any]], output: str | None) -> None:
    """Print every record and write them to `output` when given.

    Args:
        records: One record per arm.
        output: Path of the JSON file, or None to only print.

    """
    for record in records:
        print(json.dumps(record))
    if output:
        directory = os.path.dirname(os.path.abspath(output))
        os.makedirs(directory, exist_ok=True)
        with open(output, "w", encoding="utf-8") as handle:
            json.dump(records, handle, indent=2)


def main() -> int:
    """Parse the command line and measure the requested arms.

    Returns:
        The process exit code.

    """
    parser = build_parser()
    args = parser.parse_args()
    if args.job_spec:
        return run_child(args)
    arms = resolve_arms(parser, args)
    repo = repo_state(args)
    if args.dry_run:
        print(json.dumps(build_plan(args, arms, repo), indent=2))
        return 0
    if not args.model:
        parser.error("--model is required unless --dry-run is given")
    groups = group_arms_by_engine(arms)
    if args.in_process and len(groups) > 1:
        parser.error("--in-process needs arms of one engine configuration")
    if args.in_process:
        records = run_group(args, arms, repo)
    else:
        records = []
        for group in groups:
            records.extend(run_group_child(args, group, repo))
    emit(records, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
