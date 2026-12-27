# Wesley wrote this
"""Word error rate of the d12 with ears on held-out speech (LibriSpeech test-clean features).

    python -m research.run vision+audio scripts.audio_eval --checkpoint-dir <v+a>/chatsft_checkpoints/d12-vision-audio \
        --features <v+a>/audio_features/librispeech-test.clean

Every clip is asked "Transcribe this audio." and answered greedily. WER is the words the model got
wrong (swapped, dropped or added) over the words actually spoken, summed over every clip, after
lowercasing and dropping punctuation. Stage 1 has no model of its own: pass the vision chat
model as --checkpoint-dir and stage 1's ears with --ears.
"""
import argparse
import json
import os

import torch
from nanochat.audio import AudioStore, Ears, with_media_slots, word_error_rate, words
from nanochat.vision import stream_tokens

from nanochat import flash_attention
from nanochat.checkpoint_manager import build_model, find_last_step
from nanochat.common import autodetect_device_type, compute_init

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint-dir", required=True)
parser.add_argument("--step", type=int, default=-1)
parser.add_argument("--ears", default="", help="default: ears.pt in --checkpoint-dir")
parser.add_argument("--features", required=True, help="an audio_features folder of speech")
parser.add_argument("--limit", type=int, default=500)
parser.add_argument("--prompt", default="Transcribe this audio.")
parser.add_argument("--device-type", default="")
parser.add_argument("--out", default="", help="also write every clip's answer here as JSON lines")
args = parser.parse_args()

_, _, _, _, device = compute_init(autodetect_device_type() if args.device_type == "" else args.device_type)
if device.type != "cuda":
    flash_attention.USE_FA3 = False  # on a CUDA machine nanochat picks Flash Attention 3, which has no CPU kernel
step = find_last_step(args.checkpoint_dir) if args.step < 0 else args.step
model, tokenizer, _ = build_model(args.checkpoint_dir, step, device, phase="eval")
store = AudioStore([args.features])
ears = Ears(model, store.audio_dim, store.stack).to(device)
ears.load_state_dict(torch.load(args.ears or os.path.join(args.checkpoint_dir, "ears.pt"), map_location=device))
bos = tokenizer.get_bos_token_id()
user_start, assistant_end = tokenizer.encode_special("<|user_start|>"), tokenizer.encode_special("<|assistant_end|>")
prompt, _ = tokenizer.render_conversation({"messages": [{"role": "user", "content": args.prompt}, {"role": "assistant", "content": ""}]})
prompt = prompt[:-1]  # drop <|assistant_end|>: the model writes the answer from <|assistant_start|>

edits = spoken = 0
if args.out:
    open(args.out, "w").close()  # start empty; each clip appends its own line, so a crash keeps what was scored
for n, i in enumerate((store.train + store.val)[:args.limit]):
    ids, masks = with_media_slots(prompt, [(prompt.index(user_start) + 1, "audio", store.tokens(i))], bos)
    frames, _ = store.gather([i], device)
    hearing = ears.hearing(torch.tensor([masks["audio"]], device=device), frames)
    said = tokenizer.decode(list(stream_tokens(model, ids, hearing, 160, {bos, assistant_end})))
    truth = store.texts[i][0]["assistant"]
    count = len(words(truth))
    edits += word_error_rate(truth, said) * count
    spoken += count
    if args.out:
        with open(args.out, "a") as out:
            out.write(json.dumps({"clip": i, "truth": truth, "said": said}) + "\n")
    if n < 5 or n % 100 == 0:
        print(f"{n:4d} | WER so far {100 * edits / spoken:.1f}% | truth {truth[:90]!r}\n     | said  {said[:90]!r}", flush=True)
print(f"WER {100 * edits / spoken:.1f}% over {n + 1} clips, {spoken} words ({args.prompt!r})")
