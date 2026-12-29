# Wesley wrote this
"""
One stage of the audio encoder run as a PNG: training loss (smoothed) on the left, held-out scores on the right.
Stage 1: held-out MAE loss and the ESC-50 nearest-neighbour score. Stage 2: recall@1 both ways on Clotho test,
zero-shot ESC-50 and the same nearest-neighbour score, so the two stages' kNN numbers compare.

    python -m research.run vision+audio+siglip+audioenc scripts.audioenc_plot --log ~/queue/logs/audioenc-mae.log --out mae.png
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nanochat.audioenc import read_audioenc_log

COLOURS = ["#257de0", "#f47230", "#00b894", "#8e44ad"]  # the validated default categorical slots, in order (as siglip_plot)
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

parser = argparse.ArgumentParser(description="Plot one stage of the audio encoder run")
parser.add_argument("--log", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--smooth", type=float, default=0.95, help="EMA weight for the noisy training loss")
args = parser.parse_args()
with open(args.log) as f:
    run = read_audioenc_log(f.read())
assert run["train"], f"{args.log} has no training lines"
stage1 = bool(run["mae"])

fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
value, curve = run["train"][0][1], []
for step, loss in run["train"]:
    value = args.smooth * value + (1 - args.smooth) * loss
    curve.append((step, value))
left.plot(*zip(*curve), color=COLOURS[0], linewidth=2)
left.set_title(f"Training loss ({'MAE, hidden patches' if stage1 else 'sigmoid loss'}, smoothed): lower is better", color=INK, fontsize=10, loc="left")

if stage1:
    series = [("mae", "held-out MAE loss (lower is better)"), ("knn", "ESC-50 kNN accuracy (higher is better)")]
    evals = run["mae"]
    right.set_title("Held-out: AudioSet eval clips, ESC-50 (never trained on)", color=INK, fontsize=10, loc="left")
else:
    series = [("a2t_r1", "audio→text R@1"), ("t2a_r1", "text→audio R@1"), ("zero_shot", "zero-shot ESC-50"), ("knn", "ESC-50 kNN")]
    evals = run["clap"]
    right.set_title("Held-out scores: higher is better (Clotho test, ESC-50)", color=INK, fontsize=10, loc="left")
for colour, (key, name) in zip(COLOURS, series):
    points = [(e["step"], e[key]) for e in evals]
    right.plot(*zip(*points), color=colour, linewidth=2, marker="o", markersize=4, label=f"{name}: {points[-1][1]:.3f}")
right.set_ylim(0, max(1.02, max(e["mae"] for e in evals) * 1.05) if stage1 else 1.02)
right.legend(frameon=False, fontsize=9, loc="best")
for ax in (left, right):
    ax.set_xlabel("step (256 clips each, every clip seen once)", color=MUTED, fontsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
fig.tight_layout()
fig.savefig(args.out)
print(f"saved {args.out}: {len(run['train'])} training points, {len(evals)} evaluations")
