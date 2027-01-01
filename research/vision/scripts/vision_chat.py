# Wesley wrote this
"""Chat with the d12 that sees, one JSON line at a time: the home-PC API runs this as a worker.

    python -m research.run vision scripts.vision_chat --checkpoint-dir <base>/chatsft_checkpoints/d12-vision
    python -m research.run vision+siglip scripts.vision_chat --checkpoint-dir <siglip base>/chatsft_checkpoints/d12-ownvit --encoder <siglip base>/siglip_checkpoints/siglip-s16

Each line on stdin is one request:
    {"messages": [{"role": "user", "content": [{"type": "text", "text": "..."}, {"type": "image", "image": "/path.jpg"}]}, ...],
     "max_tokens": 512, "temperature": 0.6}
and the reply comes back as lines on stdout: {"text": "..."} pieces, then {"done": true, "length": bool}
(length = it ran into max_tokens), or {"error": "..."}. "ready" is printed once the model has loaded.

It runs on the CPU by default: the GPU belongs to training and the home LLM, and a d12 is small enough
that a reply still streams faster than you read. Each user turn's images go at the start of that turn,
the way training placed them.
"""
import argparse
import json
import os
import sys

import torch
from nanochat.vision import Eyes, stream_reply, with_image_slots
from PIL import Image

from nanochat import flash_attention
from nanochat.checkpoint_manager import build_model, find_last_step
from nanochat.common import compute_init

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint-dir", required=True, help="chatsft_checkpoints/<tag>, with projector.pt and vision.json")
parser.add_argument("--step", type=int, default=-1)
parser.add_argument("--encoder", default="google/siglip2-base-patch16-224", help="must be the one its features were made with: a hub model, or a scripts.siglip_train checkpoint folder (run as vision+siglip)")
parser.add_argument("--device-type", default="cpu")
parser.add_argument("--top-k", type=int, default=50)
args = parser.parse_args()

_, _, _, _, device = compute_init(args.device_type)
if device.type != "cuda":
    flash_attention.USE_FA3 = False  # on a CUDA machine nanochat picks Flash Attention 3, which has no CPU kernel
with open(f"{args.checkpoint_dir}/vision.json") as f:
    vision = json.load(f)
step = find_last_step(args.checkpoint_dir) if args.step < 0 else args.step
model, tokenizer, _ = build_model(args.checkpoint_dir, step, device, phase="eval")
eyes = Eyes(model, vision["vision_dim"], vision["grid"]).to(device)
eyes.load_state_dict(torch.load(f"{args.checkpoint_dir}/projector.pt", map_location=device))
if os.path.isdir(args.encoder):  # our own encoder, the same branch vision_features took to make its features
    import numpy as np
    from nanochat.siglip import load_image_tower, to_pixels
    tower = load_image_tower(args.encoder, device)

    def pixels_to_features(images):
        return tower.patch_features(torch.from_numpy(np.stack([to_pixels(image) for image in images])).to(device)).half()
else:
    from transformers import (  # after argparse so --help works without it
        AutoImageProcessor,
        SiglipVisionModel,
    )
    processor = AutoImageProcessor.from_pretrained(args.encoder)
    encoder = SiglipVisionModel.from_pretrained(args.encoder).to(device).eval()

    def pixels_to_features(images):
        pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        return encoder(pixel_values=pixels).last_hidden_state.half()  # features were saved as float16
bos = tokenizer.get_bos_token_id()
user_start, assistant_end = tokenizer.encode_special("<|user_start|>"), tokenizer.encode_special("<|assistant_end|>")


@torch.no_grad()
def encode(paths):
    return pixels_to_features([Image.open(path).convert("RGB") for path in paths])


def prompt_for(messages):
    """(ids, mask, image paths in order) for a chat whose next turn is the assistant's."""
    texts, paths, images_per_user_turn = [], [], []
    for message in messages:
        content = message["content"]
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        texts.append({"role": message["role"], "content": "\n".join(p["text"] for p in parts if p["type"] == "text")})
        if message["role"] == "user":
            images_per_user_turn.append([p["image"] for p in parts if p["type"] == "image"])
    ids, _ = tokenizer.render_conversation({"messages": texts + [{"role": "assistant", "content": ""}]}, max_tokens=10**9)
    ids = ids[:-1]  # drop <|assistant_end|>: the model writes the answer from <|assistant_start|>
    starts = [i for i, token in enumerate(ids) if token == user_start]
    ats = []
    for start, turn_paths in zip(starts, images_per_user_turn):
        ats += [start + 1] * len(turn_paths)
        paths += turn_paths
    ids, mask = with_image_slots(ids, ats, eyes.tokens_per_image, bos)
    return ids, mask, paths


def reply(request):
    ids, mask, paths = prompt_for(request["messages"])
    max_tokens = int(request.get("max_tokens", 512))
    room = model.config.sequence_len - len(ids)
    if room <= 0:
        raise ValueError(f"this chat is {len(ids)} tokens with its images; the model reads at most {model.config.sequence_len}. Start a new chat")
    max_tokens = min(max_tokens, room)
    features = encode(paths) if paths else None
    temperature = request.get("temperature")
    tokens, sent = [], ""
    for token in stream_reply(model, eyes, ids, mask, features, max_tokens, {bos, assistant_end},
                              temperature=0.6 if temperature is None else float(temperature), top_k=args.top_k):
        tokens.append(token)
        text = tokenizer.decode(tokens)
        if not text.endswith("\ufffd"):  # wait for the rest of a character split across tokens
            yield {"text": text[len(sent):]}
            sent = text
    yield {"done": True, "length": len(tokens) == max_tokens}


def send(line):
    sys.stdout.write(json.dumps(line) + "\n")
    sys.stdout.flush()


send({"ready": True})
for raw in sys.stdin:
    try:
        for line in reply(json.loads(raw)):
            send(line)
    except Exception as error:  # noqa: BLE001 - one bad request must not take the worker down; the API shows the message
        send({"error": f"{type(error).__name__}: {error}"})
