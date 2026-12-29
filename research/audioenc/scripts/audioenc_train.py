# Wesley wrote this
"""Train our own audio encoder from scratch (arm C of "Audio in" in wesley/TODO.md), in two stages.

    R="python -m research.run vision+audio+siglip+audioenc"
    $R scripts.audioenc_train --stage 1 --tag audioenc-mae                          # fill in hidden spectrogram patches
    $R scripts.audioenc_train --stage 2 --init <base>/audioenc_checkpoints/audioenc-mae --tag audioenc-clap   # match clips to captions
    ... --resume 1                                                                  # carry on after a crash

Stage 1 (AudioMAE): 80% of each clip's 512 spectrogram patches are hidden and a small decoder guesses them
from the encoder's view of the rest. Data: AudioSet's unbalanced training clips (every kind of sound, about
half music or speech) plus LibriSpeech train.other.500 (read speech). Every --eval-every steps it prints the
MAE loss on held-out AudioSet eval clips and an ESC-50 nearest-neighbour score (no training: how well the
frozen vectors already sort 50 kinds of sound).
Stage 2 (CLAP, SigLIP's sigmoid loss): starts from stage 1's encoder and learns to match clips to captions.
Data: Freesound clips with their titles and descriptions (LAION-Audio-630K, the copy with ESC-50, FSD50K,
UrbanSound8K and Clotho removed), AudioCaps, Clotho train and valid, MACS and MusicCaps. Every --eval-every
steps: audio->text and text->audio recall@1/5 on --val-clips Clotho test clips, zero-shot ESC-50 ("This is a
sound of {class}."), and the same ESC-50 nearest-neighbour score as stage 1.

Clips stream from the hub and are decoded by ffmpeg in --workers processes; nothing is stored. Every clip is
shown at most once (data_used.json, which stage 2 starts from stage 1's), and the step count is sized to the
fresh clips left. Saves <base>/audioenc_checkpoints/<tag>/: encoder.pt, optim.pt, data_used.json, audioenc.json.
"""
import argparse
import json
import logging
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfApi
from nanochat.audioenc import (
    CLAP,
    MAE,
    ClipStream,
    esc50,
    hub_files,
    knn_accuracy,
    load_audio_encoder,
    log_mel,
    open_hub,
    take_clips,
)
from nanochat.siglip import (
    fit_steps,
    in_batches,
    record,
    retrieval_recall,
    save_atomic,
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

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--stage", type=int, required=True, choices=[1, 2])
parser.add_argument("--init", default="", help="stage 2: the stage 1 checkpoint folder whose encoder it starts from")
parser.add_argument("--audioset-files", type=int, default=125, help="stage 1: AudioSet unbal_train parquet files (2,000 clips, ~2.75 GB each)")
parser.add_argument("--librispeech-files", type=int, default=64, help="stage 1: LibriSpeech train.other.500 files (all 64 = 149k clips, 31 GB)")
parser.add_argument("--freesound-tars", type=int, default=460, help="stage 2: Freesound (no overlap) train_1 tars (~510 clips, ~0.73 GB each)")
parser.add_argument("--caption-files", type=int, default=-1, help="stage 2: at most this many files of each captioned CLAPv2 set (-1 = all)")
parser.add_argument("--batch-size", type=int, default=256)
parser.add_argument("--num-iterations", type=int, default=-1, help="-1 = as many as one pass of the fresh clips allows")
parser.add_argument("--warmup-steps", type=int, default=150)
parser.add_argument("--matrix-lr", type=float, default=0.02, help="Muon, for the transformer blocks")
parser.add_argument("--adam-lr", type=float, default=1e-3, help="AdamW, for patch embedding, positions, heads, mask token, temperature and bias")
parser.add_argument("--encoder-lr-scale", type=float, default=0.3, help="stage 2: the pretrained encoder's learning rates times this, so matching captions does not wash out what stage 1 learned")
parser.add_argument("--depth", type=int, default=12)
parser.add_argument("--width", type=int, default=384)
parser.add_argument("--decoder-depth", type=int, default=4)
parser.add_argument("--decoder-width", type=int, default=256)
parser.add_argument("--text-depth", type=int, default=6)
parser.add_argument("--max-tokens", type=int, default=64, help="captions are cut to this many tokens")
parser.add_argument("--checkpoint-blocks", type=int, default=1, help="1 = recompute blocks in backward to fit batch 256 in 12 GB (data is the limit, not compute)")
parser.add_argument("--workers", type=int, default=8, help="processes downloading and decoding clips")
parser.add_argument("--buffer", type=int, default=500, help="clips each worker holds to mix their order")
parser.add_argument("--eval-every", type=int, default=200)
parser.add_argument("--save-every", type=int, default=200)
parser.add_argument("--val-clips", type=int, default=-1, help="held-out clips (-1 = 256 AudioSet eval clips in stage 1, 1,000 Clotho test clips in stage 2)")
parser.add_argument("--esc50-clips", type=int, default=2000, help="ESC-50 clips for the nearest-neighbour and zero-shot checks, spread over its folds")
parser.add_argument("--device-type", default="", help="cuda|cpu|mps (empty = autodetect)")
parser.add_argument("--tag", default="")
parser.add_argument("--resume", type=int, default=0, help="1 = continue from the checkpoint in the tag's folder")
args = parser.parse_args()
for noisy in ("httpx", "httpx2", "huggingface_hub"):  # nanochat logs at INFO, and the hub clients would log every ranged request
    logging.getLogger(noisy).setLevel(logging.WARNING)
assert args.stage == 1 or args.init or args.resume, "stage 2 starts from a stage 1 encoder: pass --init <its checkpoint folder>"
tag = args.tag or ("audioenc-mae" if args.stage == 1 else "audioenc-clap")

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
_, _, _, _, device = compute_init(device_type)
if device_type != "cuda":
    from nanochat import flash_attention
    flash_attention.USE_FA3 = False
out_dir = os.path.join(get_base_dir(), "audioenc_checkpoints", tag)
os.makedirs(out_dir, exist_ok=True)

# --- model ---
if args.stage == 1:
    model = MAE(args.depth, args.width, args.width // 64, args.decoder_depth, args.decoder_width).to(device)
    encoder = model.encoder
    blocks = [*encoder.blocks.parameters(), *model.decoder.parameters()]
    rest = [encoder.patch_embed.weight, encoder.pos, model.decoder_embed.weight, model.mask_token, model.decoder_pos, model.predict.weight]
    optimizers, encoder_groups = [], []
else:
    from nanochat.tokenizer import get_tokenizer
    tokenizer = get_tokenizer()
    bos = tokenizer.get_bos_token_id()
    model = CLAP(tokenizer.get_vocab_size(), args.depth, args.width, args.width // 64, args.text_depth, args.width, args.width, args.max_tokens).to(device)
    encoder = model.audio
    if not args.resume:
        model.audio.load_state_dict(load_audio_encoder(args.init, device).state_dict())
        print0(f"audio tower from stage 1: {args.init}")
    blocks = list(encoder.blocks.parameters())
    rest = [model.audio_head.weight, model.text_head.weight, model.log_temperature, model.bias]
    optimizers = [model.text.setup_optimizer()]
encoder.checkpointing = bool(args.checkpoint_blocks)
encoder_params = sum(p.numel() for p in encoder.parameters())
print0(f"stage {args.stage}: encoder {encoder_params / 1e6:.1f}M parameters, whole model {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

# Muon for the blocks' matrices, AdamW for the rest, as siglip_train; in stage 2 the pretrained encoder learns slower
scale = args.encoder_lr_scale if args.stage == 2 else 1.0
groups = [{"kind": "adamw", "params": rest, "lr": args.adam_lr, "betas": (0.9, 0.95), "eps": 1e-10, "weight_decay": 0.0}]
if args.stage == 2:
    groups.append({"kind": "adamw", "params": [encoder.patch_embed.weight, encoder.pos], "lr": args.adam_lr * scale, "betas": (0.9, 0.95), "eps": 1e-10, "weight_decay": 0.0})
groups += [{"kind": "muon", "params": [p for p in blocks if p.shape == shape], "lr": args.matrix_lr * scale, "momentum": 0.95, "ns_steps": 5, "beta2": 0.9, "weight_decay": 0.0}
           for shape in sorted({p.shape for p in blocks})]
optimizers.append(MuonAdamW(groups))
for optimizer in optimizers:
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
assert sum(len(g["params"]) for o in optimizers for g in o.param_groups) == len(list(model.parameters())), "every parameter needs exactly one optimizer"

step, planned = 0, args.num_iterations
shown = read_ledger([args.init])["ids"] if args.stage == 2 and not args.resume else set()  # the encoder's whole history
if args.resume:
    saved = torch.load(os.path.join(out_dir, "encoder.pt"), map_location=device)
    model.load_state_dict(saved["model"])
    for optimizer, state in zip(optimizers, torch.load(os.path.join(out_dir, "optim.pt"), map_location=device)):
        optimizer.load_state_dict(state)
    step = saved["step"]
    planned = saved["num_iterations"] if args.num_iterations < 0 else args.num_iterations
    shown = read_ledger([out_dir])["ids"]  # written before the model, so it never misses a clip the model saw
    print0(f"resuming at step {step:,}, {len(shown):,} clips already shown")

# --- data ---
FREESOUND = "Meranti/CLAP_freesound"
FREESOUND_CLIPS = 460_801  # its README's count for freesound_no_overlap (train_1, train_2 and test together)


def capped(files, n):
    return files if n < 0 else files[:n]


def parquet_rows(repo, name):
    return pq.ParquetFile(open_hub(repo, name)).metadata.num_rows  # one request: the footer is in RangedFile's first fetch


if args.stage == 1:
    shards = [("agkphysics/AudioSet", f) for f in capped(hub_files("agkphysics/AudioSet", "data/unbal_train/", ".parquet"), args.audioset_files)]
    shards += [("openslr/librispeech_asr", f) for f in capped(hub_files("openslr/librispeech_asr", "all/train.other.500/", ".parquet"), args.librispeech_files)]
else:
    shards = [(FREESOUND, f) for f in capped(hub_files(FREESOUND, "freesound_no_overlap/train_1/", ".tar"), args.freesound_tars)]
    for repo, prefix in [("CLAPv2/AudioCaps", "data/train/"), ("CLAPv2/Clotho", "data/train/"), ("CLAPv2/Clotho", "data/valid/"),
                         ("CLAPv2/MACS", "data/train/"), ("CLAPv2/MusicCaps", "")]:
        shards += [(repo, f) for f in capped(hub_files(repo, prefix, ".parquet"), args.caption_files)]
random.Random(0).shuffle(shards)  # every worker gets a mix of the sources
with ThreadPoolExecutor(16) as pool:
    parquet_counts = list(pool.map(lambda s: parquet_rows(*s), [s for s in shards if not s[1].endswith(".tar")]))
tars = [s[1] for s in shards if s[1].endswith(".tar")]
if tars:
    sizes = {f.rfilename: f.size for f in HfApi().dataset_info(FREESOUND, files_metadata=True).siblings if f.rfilename.startswith("freesound_no_overlap/")}
    # shortcut: tars carry no count, so Freesound's is its README total split by bytes; a run that runs dry ends early and saves
    tar_count = round(FREESOUND_CLIPS * sum(sizes[t] for t in tars) / sum(v for k, v in sizes.items() if k.endswith(".tar")))
else:
    tar_count = 0
have = sum(parquet_counts) + tar_count
asked = planned if planned < 0 else planned - step
fresh_steps = fit_steps(int(0.98 * have), len(shown), args.batch_size, asked)  # 2% spare for clips ffmpeg cannot read or with no caption
num_iterations = step + fresh_steps
print0(f"{have:,} clips in {len(shards)} shards, {len(shown):,} already shown: training steps {step:,} to {num_iterations:,} at batch {args.batch_size}")
loader = torch.utils.data.DataLoader(ClipStream(shards, open_hub, set(shown), args.buffer, text_only=args.stage == 2), batch_size=args.batch_size,
                                     num_workers=args.workers, pin_memory=device_type == "cuda", prefetch_factor=4 if args.workers else None)

if args.stage == 1:
    val = take_clips([("agkphysics/AudioSet", f) for f in hub_files("agkphysics/AudioSet", "data/eval/", ".parquet")], open_hub, 256 if args.val_clips < 0 else args.val_clips)
else:
    val = take_clips([("CLAPv2/Clotho", f) for f in hub_files("CLAPv2/Clotho", "data/test/", ".parquet")], open_hub, 1000 if args.val_clips < 0 else args.val_clips, text_only=True)
    val_ids, val_lengths = text_batch(tokenizer.encode([text for _, _, text in val], prepend=bos), args.max_tokens, bos, "cpu")
val_samples = torch.from_numpy(np.stack([samples for _, samples, _ in val]))
esc_samples, esc_labels, esc_folds, esc_names = esc50(open_hub)
pick = np.linspace(0, len(esc_labels) - 1, args.esc50_clips).round().astype(int)
esc_samples, esc_labels, esc_folds = torch.from_numpy(esc_samples[pick]), [esc_labels[i] for i in pick], [esc_folds[i] for i in pick]
if args.stage == 2:
    prompts = text_batch(tokenizer.encode([f"This is a sound of {name}." for name in esc_names], prepend=bos), args.max_tokens, bos, device)
print0(f"held out: {len(val)} {'AudioSet eval' if args.stage == 1 else 'Clotho test'} clips, {len(esc_labels)} ESC-50 clips in {len(esc_names)} classes")

save_gb = sum(t.numel() * t.element_size() for t in model.state_dict().values()) * 3 / 1e9  # model + optimizer state


def lr_multiplier(it):
    if it < args.warmup_steps:
        return (it + 1) / args.warmup_steps
    return 0.5 * (1 + math.cos(math.pi * (it - args.warmup_steps) / max(1, num_iterations - args.warmup_steps)))


def mel(samples):
    return log_mel(samples.to(device, non_blocking=True))


@torch.no_grad()
def evaluate(it):
    model.eval()
    pooled = in_batches(lambda x: encoder.patch_features(mel(x)).mean(dim=1), esc_samples, 64)
    knn = knn_accuracy(pooled, esc_labels, esc_folds)
    if args.stage == 1:
        losses = [model(mel(val_samples[i:i + 64]), torch.Generator().manual_seed(i)).item() for i in range(0, len(val_samples), 64)]
        print0(f"step {it:06d} | held-out MAE loss {sum(losses) / len(losses):.4f} | ESC-50 kNN {knn:.3f}")
    else:
        audio = in_batches(lambda x: model.embed_audio(mel(x)), val_samples, 64)
        texts = in_batches(lambda r: model.embed_texts(val_ids[r].to(device), val_lengths[r].to(device)), torch.arange(len(val)), 128)
        recall = retrieval_recall(audio, texts)
        zero_shot = zero_shot_accuracy(in_batches(lambda x: model.embed_audio(mel(x)), esc_samples, 64), model.embed_texts(*prompts), esc_labels)
        print0(f"step {it:06d} | retrieval on {len(val)}: audio->text R@1 {recall['i2t@1']:.3f} R@5 {recall['i2t@5']:.3f}, "
               f"text->audio R@1 {recall['t2i@1']:.3f} R@5 {recall['t2i@5']:.3f} | zero-shot ESC-50 {zero_shot:.3f} | ESC-50 kNN {knn:.3f} | "
               f"t {model.log_temperature.exp().item():.1f} b {model.bias.item():.2f}")
    model.train()


def save(it):
    room = room_left_gb([out_dir])
    assert room > 1.5 * save_gb, f"only {room:.1f} GB above the disk cushion, and a save takes {save_gb:.1f} GB: stopping with the step {it} save unwritten"
    save_atomic(os.path.join(out_dir, "data_used.json"), lambda f: f.write(json.dumps({"ids": sorted(shown), "pretraining_files": 0}).encode()))
    save_atomic(os.path.join(out_dir, "optim.pt"), lambda f: torch.save([o.state_dict() for o in optimizers], f))
    kind = "mae" if args.stage == 1 else "clap"
    save_atomic(os.path.join(out_dir, "encoder.pt"), lambda f: torch.save({"model": model.state_dict(), "config": model.config, "kind": kind, "step": it, "num_iterations": num_iterations}, f))
    with open(os.path.join(out_dir, "audioenc.json"), "w") as f:
        json.dump({"step": it, "num_iterations": num_iterations, "encoder_params": encoder_params, "clips_shown": len(shown), **vars(args)}, f, indent=2)
    print0(f"saved step {it:,} to {out_dir}")


room = room_left_gb([out_dir])
assert room > 1.5 * save_gb, f"only {room:.1f} GB above the disk cushion, and each save takes {save_gb:.1f} GB: free space before training"
print0(f"every clip is shown at most once; compute in {COMPUTE_DTYPE}")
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
        print0(f"the stream ran out of fresh clips at step {step:,} of {num_iterations:,}: stopping here rather than repeat any")
        break
    clip_ids, samples, texts = batch
    waited += time.time() - t_wait
    record(shown, clip_ids)
    if args.stage == 1:
        loss = model(mel(samples))
    else:
        ids, lens = text_batch(tokenizer.encode(list(texts), prepend=bos), args.max_tokens, bos, device)
        loss = model(mel(samples), ids, lens)
    loss.backward()
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lr_multiplier(step)
        optimizer.step()
    model.zero_grad(set_to_none=True)
    step += 1
    if step % 10 == 0 or step == start + 1:
        elapsed = time.time() - t0
        print0(f"step {step:06d} | loss {loss.item():.4f} | {(step - start) * args.batch_size / elapsed:,.1f} clips/s | "
               f"waiting for data {100 * waited / elapsed:.0f}% | {elapsed / 60:.1f} min")
    if step % args.save_every == 0:
        save(step)
evaluate(step)
if step % args.save_every:
    save(step)
print0(f"done: step {step:,}, {len(shown):,} clips shown in this encoder's history, {(time.time() - t0) / 3600:.1f} h training")
