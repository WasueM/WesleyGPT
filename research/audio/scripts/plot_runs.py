# Wesley wrote this
"""
Loss curves for audio runs, one PNG: training loss, held-out text and image chat loss (the forgetting checks)
and held-out audio loss, one panel each, one line per run.

    python -m research.run vision+audio scripts.plot_runs --run shipped=logs/stage2.log,logs/wer-stage2.log \
        --run e1=logs/e1.log,logs/e1.wer.log --out curves.png

A run is name=training log[,WER log]; runs keep the order given, and so their colours.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from nanochat.audio import read_run_log  # noqa: E402

COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # the validated default categorical slots, in order
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

parser = argparse.ArgumentParser(description="Plot audio training runs")
parser.add_argument("--run", action="append", required=True, help="name=train.log[,wer.log]")
parser.add_argument("--out", required=True)
parser.add_argument("--smooth", type=float, default=0.9, help="EMA weight for the noisy training loss")
args = parser.parse_args()
assert len(args.run) <= len(COLOURS), f"at most {len(COLOURS)} runs per figure, got {len(args.run)}"

runs = []
for spec in args.run:
    name, paths = spec.split("=", 1)
    logs = paths.split(",")
    run = read_run_log(open(logs[0]).read())
    if len(logs) > 1:
        run["wer"] = read_run_log(open(logs[1]).read())["wer"]
    assert run["train"], f"{logs[0]} has no training lines"
    runs.append((name, run))

def smoothed(points, weight):
    out, value = [], points[0][1]
    for step, loss in points:
        value = weight * value + (1 - weight) * loss
        out.append((step, value))
    return out

panels = [
    ("Training loss (smoothed)", lambda r: smoothed(r["train"], args.smooth)),
    ("Held-out text chat loss: lower = less forgetting", lambda r: [(e["step"], e["text"]) for e in r["eval"]]),
    ("Held-out image chat loss: lower = less forgetting", lambda r: [(e["step"], e["image"]) for e in r["eval"] if e["image"] is not None]),
    ("Held-out audio loss, real clip", lambda r: [(e["step"], e["audio"]) for e in r["eval"] if e["audio"] is not None]),
]
fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), dpi=150)
for ax, (title, series) in zip(axes.flat, panels):
    for colour, (name, run) in zip(COLOURS, runs):
        points = series(run)
        if not points:
            continue
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=colour, linewidth=2, marker="o" if len(xs) < 40 else None, markersize=4)
        ax.annotate(name, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel("step", fontsize=8, color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
labels = [f"{name}  (WER {run['wer']:.1f}%)" if run["wer"] is not None else name for name, run in runs]
handles = [plt.Line2D([], [], color=c, linewidth=2) for c in COLOURS[:len(runs)]]
fig.legend(handles, labels, loc="lower center", ncol=len(runs), frameon=False, fontsize=9)
fig.suptitle("WesleyGPT d12 with ears: audio training runs", fontsize=12, color=INK, x=0.06, ha="left")
fig.tight_layout(rect=(0, 0.05, 1, 0.96))
fig.savefig(args.out)
print("wrote", args.out)
