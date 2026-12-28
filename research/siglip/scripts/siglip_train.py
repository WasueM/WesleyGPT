# Wesley wrote this
"""Train our own SigLIP-style image encoder from scratch on CC3M (roadmap step 2 of wesley/TODO.md).

    python -m research.run vision+siglip scripts.siglip_train                       # one pass of CC3M at batch 256
    python -m research.run vision+siglip scripts.siglip_train --resume 1            # carry on after a crash

Pairs stream from the hub and are decoded in --workers processes; nothing is stored. Every pair is shown at
most once (data_used.json holds the id of each), and the step count is sized to the fresh pairs left.
Every --eval-every steps it prints, on held-out data never trained on:
  - image->text and text->image recall@1/5 over the first --val-pairs of CC3M's validation split,
  - zero-shot accuracy on --zero-shot Imagenette photos, prompted "a photo of a {class}.".
scripts.siglip_reference prints the same numbers for SigLIP 2 base/16.
Saves <base>/siglip_checkpoints/<tag>/: encoder.pt (both towers), optim.pt, data_used.json, siglip.json.
"""
import argparse
import functools
import json
import math
import os
import time

import numpy as np
import torch
from nanochat.siglip import (
    PairStream,
    SigLIP,
    fit_steps,
    hub_shards,
    imagenette,
    in_batches,
    open_hub_file,
    record,
    retrieval_recall,
    save_atomic,
    take_pairs,
    text_batch,
    zero_shot_accuracy,
)
from nanochat.vision import read_ledger, room_left_gb

from nanochat.common import (
    COMPUTE_DTYPE,
    autodetect_device_type,
    compute_init,
    get_base_dir,
    print0,
)
from nanochat.optim import MuonAdamW
from nanochat.tokenizer import get_tokenizer

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--dataset", default="pixparse/cc3m-wds")
parser.add_argument("--shards", type=int, default=-1, help="train on only the first N training tars (-1 = all 576)")
parser.add_argument("--batch-size", type=int, default=256)
parser.add_argument("--num-iterations", type=int, default=-1, help="-1 = as many as one pass of the fresh pairs allows")
parser.add_argument("--warmup-steps", type=int, default=500)
parser.add_argument("--matrix-lr", type=float, default=0.02, help="Muon, for the image tower's blocks")
parser.add_argument("--adam-lr", type=float, default=1e-3, help="AdamW, for the patch embedding, positions, heads, temperature and bias")
parser.add_argument("--depth", type=int, default=12)
parser.add_argument("--width", type=int, default=384)
parser.add_argument("--text-depth", type=int, default=6)
parser.add_argument("--max-tokens", type=int, default=64, help="captions are cut to this many tokens")
parser.add_argument("--workers", type=int, default=8, help="processes decoding JPEGs")
parser.add_argument("--buffer", type=int, default=2000, help="pairs each worker holds to mix their order")
parser.add_argument("--eval-every", type=int, default=500)
parser.add_argument("--save-every", type=int, default=1000)
parser.add_argument("--val-pairs", type=int, default=1000)
parser.add_argument("--zero-shot", type=int, default=1000, help="Imagenette photos for the zero-shot check")
parser.add_argument("--device-type", default="", help="cuda|cpu|mps (empty = autodetect)")
parser.add_argument("--tag", default="siglip-s16")
parser.add_argument("--resume", type=int, default=0, help="1 = continue from the checkpoint in the tag's folder")
args = parser.parse_args()

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
_, _, _, _, device = compute_init(device_type)
tokenizer = get_tokenizer()
bos = tokenizer.get_bos_token_id()
out_dir = os.path.join(get_base_dir(), "siglip_checkpoints", args.tag)
os.makedirs(out_dir, exist_ok=True)

model = SigLIP(tokenizer.get_vocab_size(), depth=args.depth, width=args.width, heads=args.width // 64, text_depth=args.text_depth,
               text_width=args.width, embed_dim=args.width, max_tokens=args.max_tokens).to(device)
image_params = sum(p.numel() for p in model.image.parameters())
print0(f"image tower {image_params / 1e6:.1f}M parameters, text tower {sum(p.numel() for p in model.text.parameters()) / 1e6:.1f}M")

# --- optimizers: Muon for the blocks' matrices, AdamW for the rest, as gpt.py's setup_optimizer splits them ---
text_optimizer = model.text.setup_optimizer()
blocks = list(model.image.blocks.parameters())
groups = [{"kind": "adamw", "params": [model.image.patch_embed.weight, model.image.pos, model.image.head.weight, model.text_head.weight, model.log_temperature, model.bias],
           "lr": args.adam_lr, "betas": (0.9, 0.95), "eps": 1e-10, "weight_decay": 0.0}]
groups += [{"kind": "muon", "params": [p for p in blocks if p.shape == shape], "lr": args.matrix_lr, "momentum": 0.95, "ns_steps": 5, "beta2": 0.9, "weight_decay": 0.0}
           for shape in sorted({p.shape for p in blocks})]
image_optimizer = MuonAdamW(groups)
for group in image_optimizer.param_groups:
    group["initial_lr"] = group["lr"]
optimizers = [text_optimizer, image_optimizer]
assert sum(len(g["params"]) for o in optimizers for g in o.param_groups) == len(list(model.parameters())), "every parameter needs exactly one optimizer"

step, planned = 0, args.num_iterations
shown = set()
if args.resume:
    checkpoint = torch.load(os.path.join(out_dir, "encoder.pt"), map_location=device)
    model.load_state_dict(checkpoint["model"])
    for optimizer, state in zip(optimizers, torch.load(os.path.join(out_dir, "optim.pt"), map_location=device)):
        optimizer.load_state_dict(state)
    step = checkpoint["step"]
    planned = checkpoint["num_iterations"] if args.num_iterations < 0 else args.num_iterations  # the first run's schedule unless told otherwise
    shown = read_ledger([out_dir])["ids"]  # the ledger is written before the model, so it never misses a pair the model saw
    print0(f"resuming at step {step:,}, {len(shown):,} pairs already shown")

# --- data ---
names, lengths = hub_shards(args.dataset, "train")
names, lengths = (names, lengths) if args.shards < 0 else (names[:args.shards], lengths[:args.shards])
asked = planned if planned < 0 else planned - step
# shortcut: a few percent of web images fail to decode and are skipped, so fitting to one pass keeps 2% spare; a run
# that still runs dry ends early with a message and saves, rather than ever repeating a pair
fresh_steps = fit_steps(int(0.98 * sum(lengths)), len(shown), args.batch_size, asked)
num_iterations = step + fresh_steps
print0(f"{sum(lengths):,} pairs in {len(names)} shards, {len(shown):,} already shown: training steps {step:,} to {num_iterations:,} at batch {args.batch_size}")
opener = functools.partial(open_hub_file, args.dataset)
loader = torch.utils.data.DataLoader(PairStream(names, opener, set(shown), args.buffer), batch_size=args.batch_size,
                                     num_workers=args.workers, pin_memory=device_type == "cuda", persistent_workers=False,
                                     prefetch_factor=4 if args.workers else None)

val_names, _ = hub_shards(args.dataset, "validation")
val = take_pairs(val_names, opener, args.val_pairs)
val_pixels = torch.from_numpy(np.stack([pixels for _, pixels, _ in val]))
val_ids, val_lengths = text_batch(tokenizer.encode([caption for _, _, caption in val], prepend=bos), args.max_tokens, bos, "cpu")
zs_pixels, zs_labels, zs_names = imagenette(args.zero_shot)
zs_pixels = torch.from_numpy(zs_pixels)
prompts = text_batch(tokenizer.encode([f"a photo of a {name}." for name in zs_names], prepend=bos), args.max_tokens, bos, device)
print0(f"held out: {len(val)} CC3M validation pairs, {len(zs_labels)} Imagenette photos in {len(zs_names)} classes")

save_gb = sum(t.numel() * t.element_size() for t in model.state_dict().values()) * 3 / 1e9  # model + AdamW/Muon state


def lr_multiplier(it):
    if it < args.warmup_steps:
        return (it + 1) / args.warmup_steps
    return 0.5 * (1 + math.cos(math.pi * (it - args.warmup_steps) / max(1, num_iterations - args.warmup_steps)))


@torch.no_grad()
def evaluate(it):
    model.eval()
    images = in_batches(lambda x: model.image(x.to(device)), val_pixels, 128)
    texts = in_batches(lambda r: model.embed_texts(val_ids[r].to(device), val_lengths[r].to(device)), torch.arange(len(val)), 128)
    recall = retrieval_recall(images, texts)
    zero_shot = zero_shot_accuracy(in_batches(lambda x: model.image(x.to(device)), zs_pixels, 128), model.embed_texts(*prompts), zs_labels)
    print0(f"step {it:06d} | retrieval on {len(val)}: image->text R@1 {recall['i2t@1']:.3f} R@5 {recall['i2t@5']:.3f}, "
           f"text->image R@1 {recall['t2i@1']:.3f} R@5 {recall['t2i@5']:.3f} | zero-shot Imagenette {zero_shot:.3f} | "
           f"t {model.log_temperature.exp().item():.1f} b {model.bias.item():.2f}")
    model.train()


def save(it):
    room = room_left_gb([out_dir])
    assert room > 1.5 * save_gb, f"only {room:.1f} GB above the disk cushion, and a save takes {save_gb:.1f} GB: stopping with the step {it} save unwritten"
    save_atomic(os.path.join(out_dir, "data_used.json"), lambda f: f.write(json.dumps({"ids": sorted(shown), "pretraining_files": 0}).encode()))
    save_atomic(os.path.join(out_dir, "optim.pt"), lambda f: torch.save([o.state_dict() for o in optimizers], f))
    save_atomic(os.path.join(out_dir, "encoder.pt"), lambda f: torch.save({"model": model.state_dict(), "config": model.config, "step": it, "num_iterations": num_iterations}, f))
    with open(os.path.join(out_dir, "siglip.json"), "w") as f:
        json.dump({"step": it, "num_iterations": num_iterations, "image_params": image_params, **vars(args)}, f, indent=2)
    print0(f"saved step {it:,} to {out_dir}")


room = room_left_gb([out_dir])
assert room > 1.5 * save_gb, f"only {room:.1f} GB above the disk cushion, and each save takes {save_gb:.1f} GB: free space before training"
print0(f"every pair is shown at most once; compute in {COMPUTE_DTYPE}")
t0, waited, start = time.time(), 0.0, step
batches = iter(loader)
while step < num_iterations:
    if step % args.eval_every == 0:
        t_eval = time.time()
        evaluate(step)
        t0 += time.time() - t_eval  # the throughput below is training only
    t_wait = time.time()
    batch = next(batches, None)
    if batch is None:
        print0(f"the stream ran out of fresh pairs at step {step:,} of {num_iterations:,}: stopping here rather than repeat any")
        break
    pair_ids, pixels, captions = batch
    waited += time.time() - t_wait
    record(shown, pair_ids)
    ids, lens = text_batch(tokenizer.encode(list(captions), prepend=bos), args.max_tokens, bos, device)
    loss = model(pixels.to(device, non_blocking=True), ids, lens)
    loss.backward()
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lr_multiplier(step)
        optimizer.step()
    model.zero_grad(set_to_none=True)
    step += 1
    if step % 10 == 0 or step == start + 1:
        elapsed = time.time() - t0
        print0(f"step {step:06d} | loss {loss.item():.4f} | {(step - start) * args.batch_size / elapsed:,.1f} pairs/s | "
               f"waiting for data {100 * waited / elapsed:.0f}% | {elapsed / 60:.1f} min")
    if step % args.save_every == 0:
        save(step)
evaluate(step)
if step % args.save_every:
    save(step)
