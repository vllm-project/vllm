"""Generate a mixed-length, prefix-reusing request trace for UniBoost testing.

Simulates coding-agent multi-turn sessions: several long-lived sessions append
tool output every turn (prefix grows and is shared across turns), mixed with
one-shot cold prompts of varied length. Emits JSONL with arrival offsets.

Lengths are specified in approximate Qwen tokens and converted to filler words
using ~2.9 tokens per "wNNN" word (measured with the Qwen3 tokenizer).

Usage: python uniboost_trace.py <out.jsonl> [--requests 200] [--rate 1.5]
"""

import argparse
import json
import random

_WORDS = [f"w{i}" for i in range(2000)]
_TOKENS_PER_WORD = 3.5
_MAX_SESSION_TOKENS = 24000


def _filler_tokens(rng: random.Random, n_tokens: int) -> str:
    n_words = max(1, int(n_tokens / _TOKENS_PER_WORD))
    return " ".join(rng.choice(_WORDS) for _ in range(n_words))


def build(out_path: str, n_requests: int, rate: float, seed: int = 7) -> None:
    rng = random.Random(seed)
    n_sessions = max(4, n_requests // 20)
    # Each session: (system_prompt_tokens, list of turn strings, total tokens)
    sessions: dict[int, dict] = {}
    for sid in range(n_sessions):
        sys_tokens = rng.randint(150, 600)
        sessions[sid] = {
            "system": (
                f"You are a coding agent. Session {sid}. "
                f"{_filler_tokens(rng, sys_tokens)}"
            ),
            "system_tokens": sys_tokens,
            "turns": [],
            "tokens": sys_tokens,
        }

    rows = []
    t = 0.0
    for idx in range(n_requests):
        t += rng.expovariate(rate)
        # 60% agent turns reusing a session prefix, 40% cold one-shot prompts.
        if rng.random() < 0.6:
            sid = rng.randrange(n_sessions)
            s = sessions[sid]
            turn_tokens = rng.choice([60, 120, 240, 600, 1800, 4500, 12000])
            if s["tokens"] + turn_tokens > _MAX_SESSION_TOKENS:
                # Compact the session: keep only the system prompt.
                s["turns"] = []
                s["tokens"] = s["system_tokens"]
            turn = f"TOOL_OUTPUT_TURN_{idx}: {_filler_tokens(rng, turn_tokens)}"
            s["turns"].append(turn)
            s["tokens"] += turn_tokens
            prompt = "\n".join([s["system"], *s["turns"]]) + "\nContinue the task."
            kind = "agent"
        else:
            # Cold prompt: short/medium/long mix, skewed to long so long
            # prefills create head-of-line blocking.
            r = rng.random()
            if r < 0.35:
                n_tok = rng.randint(300, 1500)
            elif r < 0.7:
                n_tok = rng.randint(3000, 9000)
            else:
                n_tok = rng.randint(15000, 28000)
            prompt = _filler_tokens(rng, n_tok) + " Summarize and fix the bug."
            kind = "cold"
        rows.append(
            {
                "id": idx,
                "arrival_s": round(t, 6),
                "kind": kind,
                "prompt": prompt,
                "max_tokens": rng.choice([32, 64, 128, 256]),
            }
        )
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(
        "wrote", out_path, "requests:", len(rows), "makespan offered:", round(t, 1), "s"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--rate", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    build(a.out, a.requests, a.rate, a.seed)
