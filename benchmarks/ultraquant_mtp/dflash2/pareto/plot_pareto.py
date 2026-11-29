"""Plot throughput-vs-latency Pareto curves for the DFlash2 AgentX cells.

Reads pareto_data.json next to this file and writes agentx_pareto.png.
X is inter-token latency p50 (ms); Y is mean output throughput (tok/s).
"""

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
data = json.loads((HERE / "pareto_data.json").read_text())
cells = data["cells"]
models = list(dict.fromkeys(c["model"] for c in cells))
arms = [
    ("FP8", "#6b6b6b", "o", "FP8 + DFlash", -13),
    ("UQ packed", "#1f77b4", "s", "UQ packed + DFlash", 7),
]

fig, axes = plt.subplots(1, len(models), figsize=(12, 5), squeeze=False)
for ax, model in zip(axes[0], models):
    for arm, color, marker, label, dy in arms:
        rows = sorted(
            (c for c in cells if c["model"] == model and c["arm"] == arm),
            key=lambda c: c["conc"],
        )
        xs = [c["itl_p50"] for c in rows]
        ys = [c["out_tok_s"] for c in rows]
        ax.plot(xs, ys, color=color, marker=marker, lw=1.6, label=label)
        for c, x, y in zip(rows, xs, ys):
            ax.annotate(
                f"C{c['conc']}",
                (x, y),
                textcoords="offset points",
                xytext=(6, dy),
                fontsize=9,
                color=color,
            )
    ax.set_title(model)
    ax.set_xlabel("Inter-token latency p50 (ms)")
    ax.set_ylabel("Output throughput, mean (tok/s)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
fig.suptitle("AgentX seed 43, 600 s per cell, k=7, TP1, commit b07b62f2c4")
fig.tight_layout()
fig.savefig(HERE / "agentx_pareto.png", dpi=150)
print("wrote", HERE / "agentx_pareto.png")
