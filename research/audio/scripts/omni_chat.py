# Wesley wrote this
"""Chat with the d12 that sees and hears, one JSON line at a time: the home-PC API runs this as a worker.

    python -m research.run vision+audio scripts.omni_chat --checkpoint-dir <v+a>/chatsft_checkpoints/d12-vision-audio

The same protocol as scripts/vision_chat.py, plus audio parts. Each line on stdin is one request:
    {"messages": [{"role": "user", "content": [{"type": "text", "text": "..."}, {"type": "image", "image": "/a.jpg"},
                                               {"type": "audio", "audio": "/b.m4a"}]}, ...], "max_tokens": 512, "temperature": 0.6}
and the reply comes back as {"text": "..."} pieces, then {"done": true, "length": bool}, or {"error": "..."}.

Each user turn's images, then its clips, go at the start of that turn, the way training placed them.
Any format ffmpeg reads works. Whisper hears 30 s at a time, so a longer recording becomes several
clips in a row (12.5 tokens a second; the 2,048-token window holds about 2.5 minutes).
"""
import argparse
import json
import sys
from contextlib import ExitStack, contextmanager

import numpy as np
import torch
from nanochat.audio import (
    MAX_SECONDS,
    SAMPLE_RATE,
    Ears,
    WhisperFrames,
    decode_audio,
    with_media_slots,
)
from nanochat.vision import Eyes, stream_tokens
from PIL import Image

from nanochat import flash_attention
from nanochat.checkpoint_manager import build_model, find_last_step
from nanochat.common import compute_init

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint-dir", required=True, help="chatsft_checkpoints/<tag>, with projector.pt, vision.json, ears.pt and audio.json")
parser.add_argument("--step", type=int, default=-1)
parser.add_argument("--image-encoder", default="google/siglip2-base-patch16-224", help="must be the one its image features were made with")
parser.add_argument("--audio-encoder", default="openai/whisper-small", help="must be the one its audio features were made with")
parser.add_argument("--device-type", default="cpu")
parser.add_argument("--top-k", type=int, default=50)
args = parser.parse_args()

from transformers import (  # after argparse so --help works without it
    AutoImageProcessor,
    SiglipVisionModel,
)

_, _, _, _, device = compute_init(args.device_type)
if device.type != "cuda":
    flash_attention.USE_FA3 = False  # on a CUDA machine nanochat picks Flash Attention 3, which has no CPU kernel
with open(f"{args.checkpoint_dir}/vision.json") as f:
    vision = json.load(f)
with open(f"{args.checkpoint_dir}/audio.json") as f:
    audio = json.load(f)
step = find_last_step(args.checkpoint_dir) if args.step < 0 else args.step
model, tokenizer, _ = build_model(args.checkpoint_dir, step, device, phase="eval")
eyes = Eyes(model, vision["vision_dim"], vision["grid"]).to(device)
eyes.load_state_dict(torch.load(f"{args.checkpoint_dir}/projector.pt", map_location=device))
ears = Ears(model, audio["audio_dim"], audio["stack"]).to(device)
ears.load_state_dict(torch.load(f"{args.checkpoint_dir}/ears.pt", map_location=device))
processor = AutoImageProcessor.from_pretrained(args.image_encoder)
image_encoder = SiglipVisionModel.from_pretrained(args.image_encoder).to(device).eval()
whisper = WhisperFrames(args.audio_encoder, device, audio["stack"])
bos = tokenizer.get_bos_token_id()
user_start, assistant_end = tokenizer.encode_special("<|user_start|>"), tokenizer.encode_special("<|assistant_end|>")


@torch.no_grad()
def see(paths):
    images = [Image.open(path).convert("RGB") for path in paths]
    pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
    return image_encoder(pixel_values=pixels).last_hidden_state.half()  # features were saved as float16


def clips_of(path):
    """A recording as 30 s pieces of samples, the most Whisper hears at once."""
    samples = decode_audio(path)
    window = MAX_SECONDS * SAMPLE_RATE
    return [samples[i:i + window] for i in range(0, max(1, len(samples)), window)] or [np.zeros(SAMPLE_RATE, np.float32)]


def prompt_for(messages):
    """(ids, {kind: mask}, image paths, clip frames) for a chat whose next turn is the assistant's."""
    texts, per_turn = [], []
    for message in messages:
        content = message["content"]
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        texts.append({"role": message["role"], "content": "\n".join(p["text"] for p in parts if p["type"] == "text")})
        if message["role"] == "user":
            per_turn.append(([p["image"] for p in parts if p["type"] == "image"], [p["audio"] for p in parts if p["type"] == "audio"]))
    ids, _ = tokenizer.render_conversation({"messages": texts + [{"role": "assistant", "content": ""}]}, max_tokens=10**9)
    ids = ids[:-1]  # drop <|assistant_end|>: the model writes the answer from <|assistant_start|>
    starts = [i for i, token in enumerate(ids) if token == user_start]
    inserts, paths, clips = [], [], []
    for start, (images, recordings) in zip(starts, per_turn):
        inserts += [(start + 1, "image", eyes.tokens_per_image)] * len(images)
        paths += images
        for recording in recordings:
            for frames in whisper(clips_of(recording)):
                inserts.append((start + 1, "audio", len(frames) // ears.stack))
                clips.append(frames)
    ids, masks = with_media_slots(ids, inserts, bos)
    return ids, masks, paths, clips


def reply(request):
    ids, masks, paths, clips = prompt_for(request["messages"])
    room = model.config.sequence_len - len(ids)
    if room <= 0:
        raise ValueError(f"this chat is {len(ids)} tokens with its images and sound; the model reads at most {model.config.sequence_len}. Start a new chat")
    max_tokens = min(int(request.get("max_tokens", 512)), room)

    @contextmanager
    def senses():  # entered only for the prompt's one forward pass, inside stream_tokens' no_grad
        with ExitStack() as stack:
            if paths:
                stack.enter_context(eyes.seeing(torch.tensor([masks["image"]], device=device), see(paths)))
            if clips:
                stack.enter_context(ears.hearing(torch.tensor([masks["audio"]], device=device), torch.from_numpy(np.concatenate(clips)).to(device)))
            yield
    temperature = request.get("temperature")
    tokens, sent = [], ""
    for token in stream_tokens(model, ids, senses(), max_tokens, {bos, assistant_end},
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
