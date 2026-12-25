# Wesley wrote this
"""Does the chat model read the picture, or answer from the question alone?

    python -m research.run vision scripts.vision_vqa_eval --checkpoint-dir <base>/chatsft_checkpoints/d12-vision \
        --features <base>/vision_features/vqav2 --device-type cpu

Every held-out VQAv2 question with a short answer is asked three times: with its own image, with
another image (the next one in the held-out set), and with a blank grey one. A model that reads the
picture is right far more often with its own image than with someone else's.

The questions where looking matters most are the ones the question alone gets wrong. "Prior" is
the answer most often given in training to questions that start with the same three words
("is the man", "how many people"); the prior-fail subset is every question where that answer is
wrong. There, a model that only knows the question can only be right by luck.
"""
import argparse
import collections
import re

import torch
from nanochat.vision import Eyes, FeatureStore, describe

from nanochat import flash_attention
from nanochat.checkpoint_manager import build_model, find_last_step
from nanochat.common import autodetect_device_type, compute_init

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint-dir", required=True, help="chatsft_checkpoints/<tag>, with its projector.pt")
parser.add_argument("--step", type=int, default=-1)
parser.add_argument("--features", required=True, help="the vqav2 folder written by scripts.vision_features")
parser.add_argument("--max-answer-words", type=int, default=3)
parser.add_argument("--limit", type=int, default=-1, help="questions to ask (-1 = all)")
parser.add_argument("--device-type", default="")
args = parser.parse_args()


def normalize(text):
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def question_of(user):
    return user.split("\n")[0]


def question_type(user):
    return " ".join(normalize(question_of(user)).split()[:3])


def answer_type(answer):
    a = normalize(answer)
    return "yes/no" if a in ("yes", "no") else "number" if a.isdigit() else "other"


store = FeatureStore([args.features])
asked = [(i, turn) for i in store.val for turn in store.texts[i]
         if len(normalize(turn["assistant"]).split()) <= args.max_answer_words]
asked = asked[:args.limit] if args.limit > 0 else asked
priors = collections.defaultdict(collections.Counter)
for i in store.train:
    for turn in store.texts[i]:
        priors[question_type(turn["user"])][normalize(turn["assistant"])] += 1


def prior(user):
    seen = priors.get(question_type(user))
    return seen.most_common(1)[0][0] if seen else ""


device_type = autodetect_device_type() if args.device_type == "" else args.device_type
_, _, _, _, device = compute_init(device_type)
if device.type != "cuda":
    flash_attention.USE_FA3 = False  # on a CUDA machine nanochat picks Flash Attention 3, which has no CPU kernel
step = find_last_step(args.checkpoint_dir) if args.step < 0 else args.step
model, tokenizer, _ = build_model(args.checkpoint_dir, step, device, phase="eval")
eyes = Eyes(model, store.vision_dim, store.grid).to(device)
eyes.load_state_dict(torch.load(f"{args.checkpoint_dir}/projector.pt", map_location=device))
bos = tokenizer.get_bos_token_id()
user_start, assistant_end = tokenizer.encode_special("<|user_start|>"), tokenizer.encode_special("<|assistant_end|>")
held_out = store.val


def answer(features, user):
    ids, _ = tokenizer.render_conversation({"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": ""}]})
    ids = ids[:-1]  # the model writes the answer from <|assistant_start|>
    return tokenizer.decode(describe(model, eyes, features, ids, ids.index(user_start) + 1, bos, {bos, assistant_end}, max_tokens=8))


CONDITIONS = ("own image", "other image", "blank")
right = collections.defaultdict(lambda: collections.Counter())  # (subset) -> condition -> count
total = collections.Counter()
examples = []
for n, (i, turn) in enumerate(asked):
    other = held_out[(held_out.index(i) + 1) % len(held_out)]
    images = {"own image": store.gather(torch.tensor([i]), device),
              "other image": store.gather(torch.tensor([other]), device),
              "blank": store.blank.to(device)}
    truth = normalize(turn["assistant"])
    said = {c: answer(images[c], turn["user"]) for c in CONDITIONS}
    subsets = ["all", answer_type(truth)] + (["prior fails"] if prior(turn["user"]) != truth else [])
    for subset in subsets:
        total[subset] += 1
        right[subset]["prior"] += prior(turn["user"]) == truth
        for c in CONDITIONS:
            right[subset][c] += normalize(said[c]) == truth
    if normalize(said["own image"]) == truth != normalize(said["other image"]) and len(examples) < 8:
        examples.append((question_of(turn["user"]), turn["assistant"], said["own image"], said["other image"]))
    if (n + 1) % 200 == 0:
        print(f"{n + 1}/{len(asked)} asked; own image {right['all']['own image'] / total['all']:.1%}", flush=True)

print(f"\n{len(asked)} questions on {len(held_out)} held-out images, answers of at most {args.max_answer_words} words, exact match")
print(f"{'subset':<12} {'n':>5} " + " ".join(f"{c:>12}" for c in ("prior",) + CONDITIONS))
for subset in ("all", "yes/no", "number", "other", "prior fails"):
    if total[subset]:
        print(f"{subset:<12} {total[subset]:>5} " + " ".join(f"{right[subset][c] / total[subset]:>12.1%}" for c in ("prior",) + CONDITIONS))
print("\nright with its own image, wrong with another one:")
for question, truth, own, other in examples:
    print(f"  {question!r}: truth {truth!r}, own image {own!r}, other image {other!r}")
