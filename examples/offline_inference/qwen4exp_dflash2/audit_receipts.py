"""Recompute acceptance and throughput from the r22 E request records."""

import argparse
import json
import math
from pathlib import Path

CASES = (
    "mr8a",
    "mr8b",
    "f8a",
    "f8b",
    "k8a",
    "k8b",
    "mr16",
    "f16",
    "k16",
    "mr32",
    "f32",
    "k32",
    "mr64",
    "f64",
    "k64",
)


def audit(directory):
    arms = {}
    for case in CASES:
        path = directory / case
        groups = {}
        for name, n in (("c1", 32), ("zh", 16), ("zh2", 16)):
            r = json.loads((path / "bench" / (name + ".json")).read_text())
            output = sum(r["output_lens"])
            rate = output / r["duration"]
            if (
                not (
                    r["num_prompts"] == r["completed"] == n == len(r["generated_texts"])
                )
                or r["failed"]
                or any(r["errors"])
                or any(not t for t in r["generated_texts"])
                or output != r["total_output_tokens"]
                or not math.isclose(rate, r["output_throughput"])
                or not 0
                < r["spec_decode_accepted_tokens"]
                <= r["spec_decode_draft_tokens"]
            ):
                raise ValueError(f"Invalid request record in {case}/{name}")
            groups[name] = {
                "completed": n,
                "output_tokens": output,
                "seconds": r["duration"],
                "tok_s": rate,
                "drafted": r["spec_decode_draft_tokens"],
                "accepted": r["spec_decode_accepted_tokens"],
            }
        windows = []
        for rep in range(1, 4):
            r = json.loads((path / f"b1_r{rep}.json").read_text())
            w = r["per_request"][0]
            if (
                r["window_error"]
                or r["steps"] != 200
                or r["t_step_ms"] <= 0
                or w["ctx_start"] < 32000
                or w["ctx_end"] <= w["ctx_start"]
                or not r["requests"][0]["token_ids"]
            ):
                raise ValueError(f"Invalid B1 step window in {case}/r{rep}")
            windows.append(
                {
                    "ctx_start": w["ctx_start"],
                    "ctx_end": w["ctx_end"],
                    "steps": r["steps"],
                    "step_ms": r["t_step_ms"],
                }
            )
        arms[case] = {"groups": groups, "windows": windows}
    return {
        "arms": arms,
        "completed_chat_requests": sum(
            g["completed"] for r in arms.values() for g in r["groups"].values()
        ),
        "decode_windows": sum(len(r["windows"]) for r in arms.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = audit(a.directory)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"{len(result['arms'])} runs, "
        f"{result['completed_chat_requests']} chat requests, "
        f"{result['decode_windows']} decode windows"
    )
