# Wesley wrote this
"""Teach the d12 that already sees (chatsft d12-vision) to hear too: arm A of the audio roadmap.

It starts from the finished vision chat model, so it is already an assistant with eyes:

  1. stage 1, GPT frozen: only the AudioProjector learns, so English and vision cannot change.
       --checkpoint-dir <vision>/chatsft_checkpoints/d12-vision --audio-features <librispeech> <audiocaps>
     saves ears.pt to audio_checkpoints/<tag>.
  2. stage 2, GPT learning too, at a low rate, on a mix of audio, image and text conversations:
       --train-llm 1 --ears <stage 1>/ears.pt --image-features <vqav2> <llava> ...
     saves the model, ears.pt and a copy of the vision projector to chatsft_checkpoints/<tag>.

Every row is one kind: audio, image (stage 2) or text conversations (stage 2), chosen at random
with --image-fraction and --text-fraction. The vision projector never trains here. Every
--eval-every steps it prints, on held-out data:
  - the text loss and the image loss against their starting values (the forgetting checks),
  - the audio loss with the real clip, with silence, and with each clip's tokens shuffled in time
    (silence - real is how much the sound tells the model; shuffled - real is how much order matters),
  - the model's answer for two held-out clips.
"""
import argparse
import collections
import itertools
import json
import os
import random
import shutil
import time
from contextlib import ExitStack

import torch
from nanochat.audio import (
    FRAMES_PER_SECOND,
    AudioStore,
    Ears,
    media_chat_doc,
    pack_media_rows,
    shuffle_within_clips,
    to_media_batch,
    with_media_slots,
)
from nanochat.vision import (
    Eyes,
    FeatureStore,
    check_one_pass,
    example_id,
    fit_iterations,
    fresh,
    read_ledger,
    room_left_gb,
    stream_tokens,
    write_ledger,
)

from nanochat import flash_attention
from nanochat.checkpoint_manager import build_model, find_last_step, save_checkpoint
from nanochat.common import autodetect_device_type, compute_init, get_base_dir, print0

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint-dir", required=True, help="the vision chat model: chatsft_checkpoints/<tag> with projector.pt and vision.json")
parser.add_argument("--step", type=int, default=-1, help="checkpoint step (-1 = last)")
parser.add_argument("--audio-features", nargs="+", required=True, help="folders written by scripts.audio_features")
parser.add_argument("--image-features", nargs="*", default=[], help="stage 2: image conversation folders from scripts.vision_features")
parser.add_argument("--ears", default="", help="ears.pt to start from (stage 2 needs stage 1's)")
parser.add_argument("--train-llm", type=int, default=0, help="0 = stage 1 (audio projector only), 1 = stage 2")
parser.add_argument("--text-fraction", type=float, default=-1, help="share of rows that are text chat (-1 = 0 / 0.4 for stage 1 / 2)")
parser.add_argument("--image-fraction", type=float, default=-1, help="share of rows that are image chat (-1 = 0 / 0.2 for stage 1 / 2)")
parser.add_argument("--text-tasks", default="smoltalk,mmlu,gsm8k", help="the text conversations mixed in")
parser.add_argument("--llm-lr-scale", type=float, default=0.2, help="GPT learning rates as a fraction of pretraining's; low, because the model is already an assistant")
parser.add_argument("--lr", type=float, default=-1, help="audio projector learning rate (-1 = 1e-3 / 3e-4 for stage 1 / 2)")
parser.add_argument("--num-iterations", type=int, default=300)
parser.add_argument("--fit-iterations", type=int, default=0, help="1 = when one pass of fresh data is short, cut --num-iterations to fit it instead of refusing")
parser.add_argument("--warmup-ratio", type=float, default=0.05)
parser.add_argument("--device-batch-size", type=int, default=4, help="rows per forward pass; lower it if memory runs out")
parser.add_argument("--grad-accum", type=int, default=8, help="forward passes per optimizer step")
parser.add_argument("--eval-every", type=int, default=50)
parser.add_argument("--eval-rows", type=int, default=16, help="held-out rows per evaluation, for each kind")
parser.add_argument("--device-type", default="", help="cuda|cpu|mps (empty = autodetect)")
parser.add_argument("--tag", default="", help="output folder name (default: start tag + -audio-stage<n>)")
args = parser.parse_args()

train_llm = bool(args.train_llm)
text_fraction = args.text_fraction if args.text_fraction >= 0 else (0.4 if train_llm else 0.0)
image_fraction = args.image_fraction if args.image_fraction >= 0 else (0.2 if train_llm else 0.0)
lr = args.lr if args.lr > 0 else (3e-4 if train_llm else 1e-3)
assert text_fraction + image_fraction < 1, "--text-fraction and --image-fraction leave no audio rows"
assert not (image_fraction and not args.image_features), "--image-fraction needs --image-features"
if not train_llm:
    assert text_fraction == image_fraction == 0, "stage 1 trains only the audio projector, so text and image rows would teach it nothing"
stage = f"stage{2 if train_llm else 1}"

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
_, _, _, _, device = compute_init(device_type)
if device.type != "cuda":
    flash_attention.USE_FA3 = False  # on a CUDA machine nanochat picks Flash Attention 3, which has no CPU kernel
step = find_last_step(args.checkpoint_dir) if args.step < 0 else args.step
model, tokenizer, meta = build_model(args.checkpoint_dir, step, device, phase="train")
bos = tokenizer.get_bos_token_id()
user_start, assistant_end = tokenizer.encode_special("<|user_start|>"), tokenizer.encode_special("<|assistant_end|>")
seq_len = model.config.sequence_len

with open(os.path.join(args.checkpoint_dir, "vision.json")) as f:
    vision = json.load(f)
eyes = Eyes(model, vision["vision_dim"], vision["grid"]).to(device)
eyes.load_state_dict(torch.load(os.path.join(args.checkpoint_dir, "projector.pt"), map_location=device))
eyes.requires_grad_(False)
audio = AudioStore(args.audio_features)
ears = Ears(model, audio.audio_dim, audio.stack).to(device)
if args.ears:
    ears.load_state_dict(torch.load(args.ears, map_location=device))
    print0(f"ears from {args.ears}")
else:
    assert not train_llm, "stage 2 starts from trained ears: run stage 1 first and pass --ears"
images = FeatureStore(args.image_features) if args.image_features else None
# the once-only rule holds across the model's whole history: what the GPT, eyes or ears ever trained on is never shown again
ledger = read_ledger([args.checkpoint_dir] + ([os.path.dirname(os.path.abspath(args.ears))] if args.ears else []))
shown = set()  # what this run's training streams have pulled


def conversation(turns, last_answer=None):
    messages = []
    for turn in turns:
        messages += [{"role": "user", "content": turn["user"]}, {"role": "assistant", "content": turn["assistant"]}]
    if last_answer is not None:
        messages[-1]["content"] = last_answer
    return {"messages": messages}


def audio_doc(i):
    ids, mask = tokenizer.render_conversation(conversation(audio.texts[i]), max_tokens=seq_len)
    return media_chat_doc(ids, mask, user_start, [("audio", i, audio.tokens(i))])


def image_doc(i):
    ids, mask = tokenizer.render_conversation(conversation(images.texts[i]), max_tokens=seq_len)
    return media_chat_doc(ids, mask, user_start, [("image", i, eyes.tokens_per_image)])


def one_pass(make, store):
    order = fresh(store.train, store.ids, ledger["ids"])
    random.Random(0).shuffle(order)
    return pack_media_rows((shown.add(store.ids[i]) or make(i) for i in order), seq_len + 1, bos)


from tasks.common import TaskMixture
from tasks.gsm8k import GSM8K
from tasks.mmlu import MMLU
from tasks.smoltalk import SmolTalk

TASKS = {
    "smoltalk": lambda split: SmolTalk(split=split),
    "mmlu": lambda split: MMLU(subset="all", split="auxiliary_train" if split == "train" else "test", stop=None if split == "train" else 5200),
    "gsm8k": lambda split: GSM8K(subset="main", split=split, stop=None if split == "train" else 420),
}
names = args.text_tasks.split(",")
assert not set(names) - set(TASKS), f"unknown --text-tasks {sorted(set(names) - set(TASKS))}; choose from {sorted(TASKS)}"
text_sets = {split: TaskMixture([TASKS[name](split) for name in names]) for split in ("train", "test")}


def text_rows(split):
    dataset = text_sets[split]

    def docs():
        taken = set(ledger["ids"]) if split == "train" else set()
        for i in range(len(dataset)):
            conversation = dataset[i]
            if split == "train":
                key = example_id("chat", json.dumps(conversation, sort_keys=True))
                if key in taken:
                    continue
                taken.add(key)
                shown.add(key)
            yield media_chat_doc(*tokenizer.render_conversation(conversation, max_tokens=seq_len), user_start, [])
    return pack_media_rows(docs(), seq_len + 1, bos)


def take(rows, n):
    return [row for _, row in zip(range(n), rows)]


val = {
    "audio": take(pack_media_rows((audio_doc(i) for i in audio.val), seq_len + 1, bos), args.eval_rows),
    "text": take(text_rows("test"), args.eval_rows),
}
if images:
    val["image"] = take(pack_media_rows((image_doc(i) for i in images.val), seq_len + 1, bos), args.eval_rows)
makers = {"audio": lambda: one_pass(audio_doc, audio)}
if text_fraction:
    makers["text"] = lambda: text_rows("train")
if image_fraction:
    makers["image"] = lambda: one_pass(image_doc, images)
weights = {"audio": 1 - text_fraction - image_fraction, "text": text_fraction, "image": image_fraction}
kinds = list(makers)
row_rng = random.Random(0)
rows_per_iteration = args.grad_accum * args.device_batch_size
plan = [row_rng.choices(kinds, [weights[k] for k in kinds])[0] for _ in range(args.num_iterations * rows_per_iteration)]
if args.fit_iterations:
    asked = collections.Counter(plan)
    have = {kind: sum(1 for _ in itertools.islice(make(), asked[kind])) for kind, make in makers.items()}  # counting past the full plan is wasted
    fit = fit_iterations(plan, rows_per_iteration, have)
    assert fit > 0, f"not one step of fresh data: one pass gives {have}"
    if fit < args.num_iterations:
        print0(f"one pass of fresh data covers {fit:,} of the {args.num_iterations:,} steps asked for ({have}); training {fit:,}")
        args.num_iterations = fit
        plan = plan[:fit * rows_per_iteration]
need = collections.Counter(plan)
check_one_pass(makers, need)
shown.clear()  # the check pulled every stream once; only training counts
print0("every example is shown at most once; this run takes " + ", ".join(f"{need[k]:,} {k} rows" for k in kinds))
room = room_left_gb([get_base_dir()])
save_gb = sum(t.numel() * t.element_size() for part in (model, ears) for t in part.state_dict().values()) / 1e9
assert room > 1.5 * save_gb, f"only {room:.1f} GB above the disk cushion, and the final save takes {save_gb:.1f} GB: free space before training"
streams = {kind: make() for kind, make in makers.items()}
plan = iter(plan)
tokens_per_step = args.device_batch_size * args.grad_accum * seq_len
hours = sum(audio.where[i][2] for i in audio.train) / FRAMES_PER_SECOND / 3600
print0(f"{stage}: {len(audio.train)} training clips ({hours:.1f} h), {len(audio.val)} held out; rows are "
       + ", ".join(f"{weights[k]:.0%} {k}" for k in kinds) + f"; {tokens_per_step:,} tokens per step")


def loss_on(idx, targets, masks, media, sound="real", picture="real"):
    """Loss on the graded tokens with every clip and image in place; sound and picture pick
    'real', or 'silence' / 'shuffled' and 'blank' for the measurements."""
    with ExitStack() as senses:
        if media["image"]:
            features = images.gather(torch.tensor(media["image"]), device)
            if picture == "blank":
                features = images.blank.to(device).expand_as(features)
            senses.enter_context(eyes.seeing(masks["image"], features))
        if media["audio"]:
            frames, lengths = audio.gather(media["audio"], device)
            if sound == "silence":
                frames = audio.silence(lengths, device)
            elif sound == "shuffled":
                frames = shuffle_within_clips(frames, lengths, audio.stack)
            senses.enter_context(ears.hearing(masks["audio"], frames))
        return model(idx, targets)


# --- optimizers ---
model.requires_grad_(train_llm)
optimizers = [torch.optim.AdamW(ears.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)]
for group in optimizers[0].param_groups:
    group["initial_lr"] = group["lr"]
if train_llm:
    llm_optimizer = model.setup_optimizer()
    for group in llm_optimizer.param_groups:
        group["initial_lr"] *= args.llm_lr_scale
    optimizers.append(llm_optimizer)


def lr_multiplier(it):
    warmup = max(1, round(args.warmup_ratio * args.num_iterations))
    return (it + 1) / warmup if it < warmup else 1 - (it - warmup) / max(1, args.num_iterations - warmup)


def mean_loss(rows, **variant):
    losses = [loss_on(*to_media_batch(rows[i:i + args.device_batch_size], device), **variant).item() for i in range(0, len(rows), args.device_batch_size)]
    return sum(losses) / len(losses)


def answer(i):
    """The model's greedy answer to held-out clip i's first question."""
    ids, _ = tokenizer.render_conversation(conversation(audio.texts[i][:1], last_answer=""))
    ids = ids[:-1]  # drop <|assistant_end|>: the model writes the answer from <|assistant_start|>
    ids, masks = with_media_slots(ids, [(ids.index(user_start) + 1, "audio", audio.tokens(i))], bos)
    frames, _ = audio.gather([i], device)
    hearing = ears.hearing(torch.tensor([masks["audio"]], device=device), frames)
    return tokenizer.decode(list(stream_tokens(model, ids, hearing, 80, {bos, assistant_end})))


first = {}


@torch.no_grad()
def evaluate(it):
    model.eval()
    now = {"text": mean_loss(val["text"])}
    if "image" in val:
        now["image"] = mean_loss(val["image"])
        blank = mean_loss(val["image"], picture="blank")
    real, silent, shuffled = (mean_loss(val["audio"], sound=s) for s in ("real", "silence", "shuffled"))
    first.update({k: v for k, v in now.items() if k not in first})
    kept = " | ".join(f"held-out {k} loss {v:.4f} ({100 * (v / first[k] - 1):+.2f}% vs start)" for k, v in now.items())
    vig = f" | VIG {blank - now['image']:+.4f}" if "image" in now else ""
    print0(f"step {it:05d} | {kept}{vig} | audio loss real {real:.4f} silence {silent:.4f} shuffled {shuffled:.4f} | "
           f"from the sound {silent - real:+.4f}, from its order {shuffled - real:+.4f}")
    for i in audio.val[:1] + audio.val[-1:]:
        print0(f"    clip {i}: asked {audio.texts[i][0]['user']!r}, model says {answer(i)[:160]!r}\n"
               f"        truth {audio.texts[i][0]['assistant'][:160]!r}")
    model.train()


t0 = time.time()
for it in range(args.num_iterations):
    if it % args.eval_every == 0:
        evaluate(it)
    for _ in range(args.grad_accum):
        rows = [next(streams[next(plan)]) for _ in range(args.device_batch_size)]
        loss = loss_on(*to_media_batch(rows, device))
        (loss / args.grad_accum).backward()
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lr_multiplier(it)
        optimizer.step()
    model.zero_grad(set_to_none=True)
    ears.zero_grad(set_to_none=True)
    if it % 10 == 0:
        elapsed = time.time() - t0
        print0(f"step {it:05d} | loss {loss.item():.4f} | {(it + 1) * tokens_per_step / elapsed:,.0f} tok/s | {elapsed / 60:.1f} min")
evaluate(args.num_iterations)

tag = args.tag or f"{os.path.basename(os.path.normpath(args.checkpoint_dir))}-audio-{stage}"
out_dir = os.path.join(get_base_dir(), "chatsft_checkpoints" if train_llm else "audio_checkpoints", tag)
os.makedirs(out_dir, exist_ok=True)
if train_llm:
    save_checkpoint(out_dir, args.num_iterations, model.state_dict(), None, meta)
    for name in ("projector.pt", "vision.json"):  # the eyes it was trained with travel with it
        shutil.copy(os.path.join(args.checkpoint_dir, name), out_dir)
torch.save(ears.state_dict(), os.path.join(out_dir, "ears.pt"))
write_ledger(out_dir, {"ids": ledger["ids"] | shown, "pretraining_files": ledger["pretraining_files"]})
with open(os.path.join(out_dir, "audio.json"), "w") as f:
    json.dump({"audio_dim": audio.audio_dim, "stack": audio.stack, "start_checkpoint": os.path.abspath(args.checkpoint_dir), "start_step": step, **vars(args)}, f, indent=2)
print0(f"saved to {out_dir}")
