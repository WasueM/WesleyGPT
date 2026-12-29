# Wesley wrote this
"""
The encoder run's curves, one PNG: training loss (smoothed) and the held-out scores (recall@1 both ways and
zero-shot Imagenette), with SigLIP 2 base/16's scores on the same held-out data as dashed lines.

    python -m research.run vision+siglip scripts.siglip_plot --log ~/siglip-s16.log --out curves.png
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nanochat.siglip import read_siglip_log

COLOURS = ["#257de0", "#f47230", "#00b894"]  # the validated default categorical slots, in order
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SIGLIP2 = {"i2t_r1": 0.679, "t2i_r1": 0.675, "zero_shot": 0.994}  # scripts.siglip_reference, 2026-12-28

parser = argparse.ArgumentParser(description="Plot the encoder run")
parser.add_argument("--log", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--smooth", type=float, default=0.95, help="EMA weight for the noisy training loss")
args = parser.parse_args()
with open(args.log) as f:
    run = read_siglip_log(f.read())
assert run["train"], f"{args.log} has no training lines"

fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
value, curve = run["train"][0][1], []
for step, loss in run["train"]:
    value = args.smooth * value + (1 - args.smooth) * loss
    curve.append((step, value))
left.plot(*zip(*curve), color=COLOURS[0], linewidth=2)
left.set_title("Training loss (sigmoid loss, smoothed): lower is better", color=INK, fontsize=10, loc="left")

for colour, (key, name) in zip(COLOURS, [("i2t_r1", "image→text R@1"), ("t2i_r1", "text→image R@1"), ("zero_shot", "zero-shot Imagenette")]):
    points = [(e["step"], e[key]) for e in run["eval"]]
    right.plot(*zip(*points), color=colour, linewidth=2, marker="o", markersize=4, label=f"{name}: {points[-1][1]:.3f}")
    right.axhline(SIGLIP2[key], color=colour, linewidth=1, linestyle="--")
right.set_title("Held-out scores: higher is better (dashed = SigLIP 2 base/16)", color=INK, fontsize=10, loc="left")
right.set_ylim(0, 1.02)
right.legend(frameon=False, fontsize=9, loc="center left")
for ax in (left, right):
    ax.set_xlabel("step (256 image-caption pairs each, every pair seen once)", color=MUTED, fontsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
fig.tight_layout()
fig.savefig(args.out)
print(f"saved {args.out}: {len(run['train'])} training points, {len(run['eval'])} evaluations")
