# Wesley wrote this
"""Teach a text-pretrained GPT to read frozen SigLIP 2 features (arm A of wesley/TODO.md).

    python -m research.run vision scripts.vision_train \\
        --checkpoint-dir <base>/base_checkpoints/d12 --features <base>/vision_features/localized_narratives

Stage 1 (default): the GPT is frozen and only the Projector trains, so the GPT keeps every bit of
its text skill and the Projector learns to speak its language.
Stage 2 (--train-llm): the GPT trains as well, with its own optimizer at --llm-lr-scale of its
pretraining rates; start it from a stage 1 projector with --projector.

Every --eval-every steps it prints the held-out caption loss with real, shuffled and blank images
(blank - real is the Visual Information Gain) and a greedy caption for two held-out images.
"""
import argparse
import glob
import json
import os
import random
import time

import numpy as np
import torch
from nanochat.vision import (
    Eyes,
    caption_loss,
    describe,
    pack_rows,
    to_batch,
    visual_losses,
)

from nanochat.checkpoint_manager import build_model, find_last_step, save_checkpoint
from nanochat.common import autodetect_device_type, compute_init, get_base_dir, print0

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint-dir", required=True, help="a base_checkpoints/<tag> folder of a text model")
parser.add_argument("--step", type=int, default=-1, help="checkpoint step (-1 = last)")
parser.add_argument("--features", required=True, help="folder written by scripts.vision_features")
parser.add_argument("--projector", default="", help="start from this projector.pt (for stage 2)")
parser.add_argument("--train-llm", type=int, default=0, help="0 = stage 1 (projector only), 1 = stage 2")
parser.add_argument("--llm-lr-scale", type=float, default=0.1, help="stage 2: GPT learning rates as a fraction of pretraining's")
parser.add_argument("--lr", type=float, default=1e-3, help="projector learning rate")
parser.add_argument("--num-iterations", type=int, default=200)
parser.add_argument("--warmup-ratio", type=float, default=0.05)
parser.add_argument("--seq-len", type=int, default=-1, help="-1 = the GPT's own sequence_len")
parser.add_argument("--device-batch-size", type=int, default=8, help="rows per forward pass; lower it if memory runs out")
parser.add_argument("--grad-accum", type=int, default=4, help="forward passes per optimizer step")
parser.add_argument("--eval-every", type=int, default=50)
parser.add_argument("--eval-rows", type=int, default=16, help="held-out rows per evaluation")
parser.add_argument("--device-type", default="", help="cuda|cpu|mps (empty = autodetect)")
parser.add_argument("--tag", default="", help="output folder name (default: base tag + stage)")
args = parser.parse_args()

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
_, _, _, _, device = compute_init(device_type)
step = find_last_step(args.checkpoint_dir) if args.step < 0 else args.step
model, tokenizer, meta = build_model(args.checkpoint_dir, step, device, phase="train")
bos = tokenizer.get_bos_token_id()
seq_len = model.config.sequence_len if args.seq_len < 0 else args.seq_len

with open(os.path.join(args.features, "info.json")) as f:
    info = json.load(f)
eyes = Eyes(model, info["vision_dim"], info["grid"]).to(device)
if args.projector:
    eyes.load_state_dict(torch.load(args.projector, map_location=device))
blank = torch.from_numpy(np.load(os.path.join(args.features, "blank.npy"))).to(device)

# --- data: memory-mapped features, captions tokenized once; the last file is held out ---
shards = sorted(glob.glob(os.path.join(args.features, "feats_*.npy")))
assert len(shards) >= 2, f"need at least 2 feature files in {args.features} (the last is held out), found {len(shards)}"
feats = [np.load(path, mmap_mode="r") for path in shards]
where, captions = [], []
for s, path in enumerate(shards):
    with open(path.replace("feats_", "captions_").replace(".npy", ".json")) as f:
        texts = json.load(f)
    assert len(texts) == len(feats[s]), f"{path}: {len(feats[s])} images but {len(texts)} captions"
    where += [(s, r) for r in range(len(texts))]
    captions += texts
tokens = tokenizer.encode(captions)
val_start = len(where) - len(feats[-1])


def gather(images):
    return torch.from_numpy(np.stack([feats[where[i][0]][where[i][1]] for i in images.tolist()])).to(device)


def training_rows():
    order = list(range(val_start))
    for epoch in range(10**9):
        random.Random(epoch).shuffle(order)
        yield from pack_rows(((i, tokens[i]) for i in order), seq_len + 1, eyes.tokens_per_image, bos)


rows = training_rows()
val_rows = list(pack_rows(((i, tokens[i]) for i in range(val_start, len(where))), seq_len + 1, eyes.tokens_per_image, bos))[:args.eval_rows]
docs_per_epoch_tokens = sum(1 + eyes.tokens_per_image + min(len(tokens[i]), seq_len - eyes.tokens_per_image) for i in range(val_start))
tokens_per_step = args.device_batch_size * args.grad_accum * seq_len
print0(f"{val_start} training images, {len(where) - val_start} held out; {tokens_per_step:,} tokens per step; "
       f"{args.num_iterations} steps is about {args.num_iterations * tokens_per_step / docs_per_epoch_tokens:.1f} epochs")

# --- optimizers ---
model.requires_grad_(bool(args.train_llm))
optimizers = [torch.optim.AdamW(eyes.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)]
for group in optimizers[0].param_groups:
    group["initial_lr"] = group["lr"]
if args.train_llm:
    llm_optimizer = model.setup_optimizer()
    for group in llm_optimizer.param_groups:
        group["initial_lr"] *= args.llm_lr_scale
    optimizers.append(llm_optimizer)


def lr_multiplier(it):
    warmup = max(1, round(args.warmup_ratio * args.num_iterations))
    return (it + 1) / warmup if it < warmup else 1 - (it - warmup) / max(1, args.num_iterations - warmup)


def evaluate(it):
    model.eval()
    totals = {"real": 0.0, "shuffled": 0.0, "blank": 0.0}
    for i in range(0, len(val_rows), args.device_batch_size):
        idx, targets, mask, images = to_batch(val_rows[i:i + args.device_batch_size], device)
        for name, loss in visual_losses(model, eyes, idx, targets, mask, gather(images), blank).items():
            totals[name] += loss
    n = -(-len(val_rows) // args.device_batch_size)
    real, shuffled, empty = (totals[k] / n for k in ("real", "shuffled", "blank"))
    print0(f"step {it:05d} | held-out loss real {real:.4f} shuffled {shuffled:.4f} blank {empty:.4f} | "
           f"VIG {empty - real:+.4f} nats/token, from layout {shuffled - real:+.4f}")
    for i in (val_start, len(where) - 1):
        said = tokenizer.decode(describe(model, eyes, gather(torch.tensor([i])), bos))
        print0(f"    image {i}: model says {said!r}\n    {' ' * len(str(i))}        truth {captions[i][:120]!r}")
    model.train()


t0 = time.time()
for it in range(args.num_iterations):
    if it % args.eval_every == 0:
        evaluate(it)
    for _ in range(args.grad_accum):
        idx, targets, mask, images = to_batch([next(rows) for _ in range(args.device_batch_size)], device)
        loss = caption_loss(model, eyes, idx, targets, mask, gather(images))
        (loss / args.grad_accum).backward()
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lr_multiplier(it)
        optimizer.step()
    model.zero_grad(set_to_none=True)
    eyes.zero_grad(set_to_none=True)
    if it % 10 == 0:
        elapsed = time.time() - t0
        print0(f"step {it:05d} | loss {loss.item():.4f} | {(it + 1) * tokens_per_step / elapsed:,.0f} tok/s | {elapsed / 60:.1f} min")
evaluate(args.num_iterations)

tag = args.tag or f"{os.path.basename(os.path.normpath(args.checkpoint_dir))}-stage{2 if args.train_llm else 1}"
out_dir = os.path.join(get_base_dir(), "vision_checkpoints", tag)
os.makedirs(out_dir, exist_ok=True)
torch.save(eyes.state_dict(), os.path.join(out_dir, "projector.pt"))
with open(os.path.join(out_dir, "vision.json"), "w") as f:
    json.dump({**info, "base_checkpoint": os.path.abspath(args.checkpoint_dir), "base_step": step, **vars(args)}, f, indent=2)
if args.train_llm:
    save_checkpoint(out_dir, args.num_iterations, model.state_dict(), None, meta)
print0(f"saved to {out_dir}")
