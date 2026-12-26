# Wesley wrote this
"""Teach a text-pretrained GPT to use frozen SigLIP 2 features (arm A of wesley/TODO.md).

The order, each step starting from the last one's output:

  1. stage 1, captions, GPT frozen: only the Projector learns, so English cannot change.
       --mode caption --checkpoint-dir <base>/base_checkpoints/d12 --features <narratives> <sharegpt4v>
  2. stage 2, captions + plain text, GPT learning:
       --mode caption --train-llm 1 --projector <stage 1>/projector.pt ...
     saves to base_checkpoints/<tag>, so scripts.base_eval --model-tag <tag> can compare CORE with d12.
  3. SFT, image conversations + the usual chat mixture: becomes the assistant, with eyes.
       --mode chat --checkpoint-dir <base>/base_checkpoints/<stage 2 tag> --features <vqav2> <llava>
     saves to chatsft_checkpoints/<tag>.

Every row of a batch is either image rows or text rows; --text-fraction sets the share of text
rows (default 0 in stage 1, where text rows could teach a frozen GPT nothing, 0.6 in stage 2,
0.7 in SFT). Every --eval-every steps it prints, on held-out data:
  - the text loss, which must not rise much above the starting value (the forgetting check),
  - the graded loss with real, shuffled and blank images (blank - real is the Visual Information Gain),
  - the model's answer for two held-out images.
"""
import argparse
import json
import os
import random
import time

import pyarrow.parquet as pq
import torch
from nanochat.vision import (
    Eyes,
    FeatureStore,
    caption_doc,
    caption_loss,
    chat_doc,
    check_one_pass,
    describe,
    example_id,
    fresh,
    pack_rows,
    read_ledger,
    text_doc,
    to_batch,
    visual_losses,
    write_ledger,
)

from nanochat.checkpoint_manager import build_model, find_last_step, save_checkpoint
from nanochat.common import autodetect_device_type, compute_init, get_base_dir, print0
from nanochat.dataset import list_parquet_files, parquets_iter_batched

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--mode", choices=["caption", "chat"], default="caption")
parser.add_argument("--checkpoint-dir", required=True, help="the GPT to start from: base_checkpoints/<tag>")
parser.add_argument("--step", type=int, default=-1, help="checkpoint step (-1 = last)")
parser.add_argument("--features", nargs="+", required=True, help="folders written by scripts.vision_features")
parser.add_argument("--projector", default="", help="projector.pt to start from (default: the one in --checkpoint-dir, if any)")
parser.add_argument("--train-llm", type=int, default=0, help="caption mode: 0 = stage 1 (projector only), 1 = stage 2. Chat mode always trains the GPT")
parser.add_argument("--text-fraction", type=float, default=-1, help="share of rows that are text only (-1 = 0 / 0.6 / 0.7 for stage 1 / stage 2 / chat)")
parser.add_argument("--text-tasks", default="smoltalk,mmlu,gsm8k", help="chat mode: the text conversations mixed in")
parser.add_argument("--llm-lr-scale", type=float, default=-1, help="GPT learning rates as a fraction of pretraining's (-1 = 0.1 for stage 2, 0.8 for chat, as chat_sft)")
parser.add_argument("--lr", type=float, default=1e-3, help="projector learning rate")
parser.add_argument("--num-iterations", type=int, default=200)
parser.add_argument("--warmup-ratio", type=float, default=0.05)
parser.add_argument("--seq-len", type=int, default=-1, help="-1 = the GPT's own sequence_len")
parser.add_argument("--device-batch-size", type=int, default=8, help="rows per forward pass; lower it if memory runs out")
parser.add_argument("--grad-accum", type=int, default=4, help="forward passes per optimizer step")
parser.add_argument("--eval-every", type=int, default=50)
parser.add_argument("--eval-rows", type=int, default=16, help="held-out rows per evaluation, for images and for text")
parser.add_argument("--device-type", default="", help="cuda|cpu|mps (empty = autodetect)")
parser.add_argument("--tag", default="", help="output folder name (default: base tag + stage)")
args = parser.parse_args()

chat = args.mode == "chat"
train_llm = chat or bool(args.train_llm)
text_fraction = args.text_fraction if args.text_fraction >= 0 else (0.7 if chat else 0.6 if train_llm else 0.0)
llm_lr_scale = args.llm_lr_scale if args.llm_lr_scale >= 0 else (0.8 if chat else 0.1)
stage = "sft" if chat else f"stage{2 if train_llm else 1}"

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
_, _, _, _, device = compute_init(device_type)
step = find_last_step(args.checkpoint_dir) if args.step < 0 else args.step
model, tokenizer, meta = build_model(args.checkpoint_dir, step, device, phase="train")
bos = tokenizer.get_bos_token_id()
user_start, assistant_end = tokenizer.encode_special("<|user_start|>"), tokenizer.encode_special("<|assistant_end|>")
seq_len = model.config.sequence_len if args.seq_len < 0 else args.seq_len

store = FeatureStore(args.features)
eyes = Eyes(model, store.vision_dim, store.grid).to(device)
projector = args.projector or os.path.join(args.checkpoint_dir, "projector.pt")
if os.path.exists(projector):
    eyes.load_state_dict(torch.load(projector, map_location=device))
    print0(f"projector from {projector}")
else:
    assert not args.projector, f"--projector {args.projector} does not exist"
    assert not train_llm, "stage 2 and chat start from a trained projector: run stage 1 first and pass --projector"
tpi = eyes.tokens_per_image
# the once-only rule holds across the model's whole history: what the GPT or projector ever trained on is never shown again
ledger = read_ledger([args.checkpoint_dir] + ([os.path.dirname(os.path.abspath(args.projector))] if args.projector else []))
shown = {"ids": set(), "pretraining_files": ledger["pretraining_files"]}  # what this run's training streams have pulled


# --- image documents ---
def as_conversation(turns):
    messages = []
    for turn in turns:
        messages += [{"role": "user", "content": turn["user"]}, {"role": "assistant", "content": turn["assistant"]}]
    return {"messages": messages}


if chat:
    image_docs = {}
    for i in store.train + store.val:
        ids, mask = tokenizer.render_conversation(as_conversation(store.texts[i]), max_tokens=seq_len)
        image_docs[i] = chat_doc(i, ids, mask, user_start)
else:
    indices = store.train + store.val
    captions = tokenizer.encode([store.texts[i][0]["assistant"].strip() for i in indices])
    image_docs = {i: caption_doc(i, ids, bos) for i, ids in zip(indices, captions)}


def image_rows():
    order = fresh(store.train, store.ids, ledger["ids"])
    random.Random(0).shuffle(order)
    return pack_rows((shown["ids"].add(store.ids[i]) or image_docs[i] for i in order), seq_len + 1, tpi, bos)


# --- text documents: plain pretraining text for captions, the chat_sft mixture for chat ---
if chat:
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
    unknown = set(names) - set(TASKS)
    assert not unknown, f"unknown --text-tasks {sorted(unknown)}; choose from {sorted(TASKS)}"
    text_sets = {split: TaskMixture([TASKS[name](split) for name in names]) for split in ("train", "test")}

    def text_docs(split):
        dataset = text_sets["train" if split == "train" else "test"]
        taken = set(ledger["ids"]) if split == "train" else set()
        for i in range(len(dataset)):
            conversation = dataset[i]
            if split == "train":
                key = example_id("chat", json.dumps(conversation, sort_keys=True))
                if key in taken:
                    continue
                taken.add(key)
                shown["ids"].add(key)
            yield text_doc(*tokenizer.render_conversation(conversation, max_tokens=seq_len))
else:
    def text_docs(split):
        if split != "train":
            for texts in parquets_iter_batched(split):
                yield from (text_doc(ids) for ids in tokenizer.encode(texts, prepend=bos))
            return
        # pretraining read the files in order from the first, so the history's files are a count, not a list of documents
        start = ledger["pretraining_files"]
        for n, path in enumerate(list_parquet_files()[:-1][start:], start=start + 1):
            shown["pretraining_files"] = n
            parquet = pq.ParquetFile(path)
            for group in range(parquet.num_row_groups):
                yield from (text_doc(ids) for ids in tokenizer.encode(parquet.read_row_group(group).column("text").to_pylist(), prepend=bos))


def text_rows(split):
    return pack_rows(text_docs(split), seq_len + 1, tpi, bos)


def take(rows, n):
    return [row for _, row in zip(range(n), rows)]


val_image_rows = take(pack_rows((image_docs[i] for i in store.val), seq_len + 1, tpi, bos), args.eval_rows)
val_text_rows = take(text_rows("val"), args.eval_rows)
n_text = round(text_fraction * args.device_batch_size)
assert n_text < args.device_batch_size, f"--text-fraction {text_fraction} leaves no image rows in a batch of {args.device_batch_size}"
need = {"image": (args.device_batch_size - n_text) * args.grad_accum * args.num_iterations}
if n_text:
    need["text"] = n_text * args.grad_accum * args.num_iterations
check_one_pass({"image": image_rows, "text": lambda: text_rows("train")}, need)
shown = {"ids": set(), "pretraining_files": ledger["pretraining_files"]}  # the check pulled every stream once; only training counts
print0("every example is shown at most once; this run takes " + ", ".join(f"{n:,} {k} rows" for k, n in need.items()))
image_stream = image_rows()
text_stream = text_rows("train") if n_text else None
tokens_per_step = args.device_batch_size * args.grad_accum * seq_len
print0(f"{stage}: {len(store.train)} training images, {len(store.val)} held out; {n_text} of {args.device_batch_size} rows per batch are text; {tokens_per_step:,} tokens per step")

# --- optimizers ---
model.requires_grad_(train_llm)
optimizers = [torch.optim.AdamW(eyes.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)]
for group in optimizers[0].param_groups:
    group["initial_lr"] = group["lr"]
if train_llm:
    llm_optimizer = model.setup_optimizer()
    for group in llm_optimizer.param_groups:
        group["initial_lr"] *= llm_lr_scale
    optimizers.append(llm_optimizer)


def lr_multiplier(it):
    warmup = max(1, round(args.warmup_ratio * args.num_iterations))
    return (it + 1) / warmup if it < warmup else 1 - (it - warmup) / max(1, args.num_iterations - warmup)


def per_batch(rows, measure):
    batches = [to_batch(rows[i:i + args.device_batch_size], device) for i in range(0, len(rows), args.device_batch_size)]
    return [measure(*batch) for batch in batches]


def prompt_for(i):
    if not chat:
        return [bos], 1
    ids, _ = tokenizer.render_conversation(as_conversation([{**store.texts[i][0], "assistant": ""}]))
    ids = ids[:-1]  # drop <|assistant_end|>: the model writes the answer from <|assistant_start|>
    return ids, ids.index(user_start) + 1


first_text_loss = None


@torch.no_grad()
def evaluate(it):
    global first_text_loss
    model.eval()
    texts = per_batch(val_text_rows, lambda idx, targets, mask, images: model(idx, targets).item())
    text = sum(texts) / len(texts)
    first_text_loss = first_text_loss or text
    losses = per_batch(val_image_rows, lambda idx, targets, mask, images: visual_losses(model, eyes, idx, targets, mask, store.gather(images, device), store.blank))
    real, shuffled, empty = (sum(loss[k] for loss in losses) / len(losses) for k in ("real", "shuffled", "blank"))
    print0(f"step {it:05d} | held-out text loss {text:.4f} ({100 * (text / first_text_loss - 1):+.2f}% vs start) | "
           f"image loss real {real:.4f} shuffled {shuffled:.4f} blank {empty:.4f} | VIG {empty - real:+.4f}, from layout {shuffled - real:+.4f}")
    for i in store.val[:1] + store.val[-1:]:
        prompt, at = prompt_for(i)
        said = tokenizer.decode(describe(model, eyes, store.gather(torch.tensor([i]), device), prompt, at, bos, {bos, assistant_end}))
        asked = f"asked {store.texts[i][0]['user'][:80]!r}, " if chat else ""
        print0(f"    image {i}: {asked}model says {said[:160]!r}\n        truth {store.texts[i][0]['assistant'][:160]!r}")
    model.train()


t0 = time.time()
for it in range(args.num_iterations):
    if it % args.eval_every == 0:
        evaluate(it)
    for _ in range(args.grad_accum):
        rows = [next(text_stream) for _ in range(n_text)] + [next(image_stream) for _ in range(args.device_batch_size - n_text)]
        idx, targets, mask, images = to_batch(rows, device)
        loss = caption_loss(model, eyes, idx, targets, mask, store.gather(images, device))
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

tag = args.tag or f"{os.path.basename(os.path.normpath(args.checkpoint_dir))}-{stage}"
folder = {"stage1": "vision_checkpoints", "stage2": "base_checkpoints", "sft": "chatsft_checkpoints"}[stage]
out_dir = os.path.join(get_base_dir(), folder, tag)
if train_llm:
    save_checkpoint(out_dir, args.num_iterations, model.state_dict(), None, meta)
os.makedirs(out_dir, exist_ok=True)
torch.save(eyes.state_dict(), os.path.join(out_dir, "projector.pt"))
write_ledger(out_dir, {"ids": ledger["ids"] | shown["ids"], "pretraining_files": shown["pretraining_files"]})
with open(os.path.join(out_dir, "vision.json"), "w") as f:
    json.dump({"grid": store.grid, "vision_dim": store.vision_dim, "base_checkpoint": os.path.abspath(args.checkpoint_dir), "base_step": step, **vars(args)}, f, indent=2)
print0(f"saved to {out_dir}")
