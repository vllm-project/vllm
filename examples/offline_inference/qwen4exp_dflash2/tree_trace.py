"""Find tree-builder device kernels in a vLLM torch profiler trace."""

import gzip
import json
import re
from collections import Counter
from pathlib import Path


def kernel_witness(trace_dir: Path, width: int, tree: str) -> dict:
    counts = Counter()
    files = sorted(trace_dir.rglob("*.json.gz")) + sorted(
        trace_dir.rglob("*.trace.json")
    )
    for path in files:
        op = gzip.open if path.suffix == ".gz" else open
        with op(path, "rt") as stream:
            events = json.load(stream).get("traceEvents", [])
        counts.update(
            event["name"]
            for event in events
            if event.get("cat", "").lower() == "kernel"
        )
    patterns = {
        (8, "fused"): (r"^q38_async_v8$",),
        (8, "device"): (
            (r"build\s*<\s*6\s*>|ddtree_cu_\w*buildILi6E", r"q38_hybrid_repair")
        ),
        (16, "device"): (
            (
                r"build\s*<\s*4\s*,\s*4\s*,\s*16\s*>|guard_cu_\w*buildILi4ELi4ELi16E",
                r"q38_v16_repair",
            )
        ),
        (16, "native"): (
            (r"build\s*<\s*4\s*,\s*4\s*,\s*16\s*>|widths_cu_\w*buildILi4ELi4ELi16E",)
        ),
        (32, "native"): ((r"build\s*<\s*4\s*>\s*\(int,\s*int,|v32_cu_\w*buildILi4E",)),
        (64, "native"): (
            (r"build\s*<\s*4\s*,\s*10\s*,\s*64\s*>|widths_cu_\w*buildILi4ELi10ELi64E",)
        ),
    }
    if tree == "frozen":
        required = (r"_ddtree_build_kernel", r"_dyn_select_kernel")
    else:
        required = patterns[
            (width, "device" if width == 8 and tree == "native" else tree)
        ]
    groups = {
        pat: {name: n for name, n in counts.items() if re.search(pat, name)}
        for pat in required
    }
    families = {
        "ple_kv_v8": r"^q38_ple_kv_v8$",
        "qsa_tree_expand": r"qsa.*tree.*expand",
        "qsa_paged_gqa": r"qsa.*(?:paged|gqa).*",
        "gdn_tree": r"(?:gdn|delta_rule).*tree|tree.*(?:gdn|delta_rule)",
        "ple_tree": r"ple.*tree|tree.*ple",
        "causal_conv_tree": r"conv1d.*tree|tree.*conv1d",
    }
    target_kernels = {
        family: {
            name: count
            for name, count in counts.items()
            if re.search(pattern, name, re.IGNORECASE)
        }
        for family, pattern in families.items()
    }
    return {
        "observed_verify_kernels": target_kernels,
        "tree": tree,
        "width": width,
        "trace_files": [str(p.relative_to(trace_dir)) for p in files],
        "total_gpu_kernel_events": sum(counts.values()),
        "matched": groups,
        "passed": all(groups.values()),
    }
