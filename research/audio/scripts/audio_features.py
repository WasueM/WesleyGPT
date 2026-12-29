# Wesley wrote this
"""Run frozen Whisper-small once over a speech or sound dataset and save its frames for audio_train.

    python -m research.run vision+audio scripts.audio_features --source librispeech:train.clean.100 --limit 20000

The encoder never trains in arm A, so running it once here saves it running every step. Parquet row
groups stream from the Hugging Face hub, so nothing is downloaded whole. Writes <base>/audio_features/<source>/:
    feats_00000.npy      every clip's frames joined, (frames, 768) float16, 25 a second
    clips_00000.json     per clip: where its frames start, how many, and its {"user", "assistant"} turns
    silence.npy          what the encoder makes of 30 s of silence, the "no information" input
    info.json            encoder, audio_dim and stack, which audio_train reads
An hour of audio takes about 140 MB. (With --encoder <a scripts.audioenc_train folder>, run as vision+audio+siglip+audioenc,
it writes our own encoder's 384-wide frames at 6.25 a second instead, about 17 MB an hour.)

Sources (check the licence before using one for anything but research):
    librispeech:<split>  openslr/librispeech_asr, read audiobooks, CC BY 4.0: transcribe the speech
    audiocaps:<split>    OpenSound/AudioCaps, 10 s YouTube clips with a written caption, CC BY-NC 4.0
    peoples:clean        MLCommons/peoples_speech, read and spoken English from the web, CC BY / CC BY-SA 4.0
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfApi, HfFileSystem
from nanochat.audio import (
    MAX_SECONDS,
    SAMPLE_RATE,
    WhisperFrames,
    decode_audio,
    sentence,
)
from nanochat.vision import CUSHION_EXIT, SAVE_RESERVE_GB, room_left_gb, save_shard

from nanochat.common import autodetect_device_type, get_base_dir

SPEECH_PROMPTS = ["Transcribe this audio.", "What does the speaker say?", "Write down exactly what is said.", "Please transcribe the recording."]
SOUND_PROMPTS = ["What do you hear?", "Describe this sound.", "What is happening in this audio clip?", "Describe the audio."]


def caption_sentence(text):
    text = text.strip()
    return text[:1].upper() + text[1:] + ("" if text.endswith((".", "!", "?")) else ".")


SOURCES = {  # name: (dataset, file prefix for a split, the text column, prompts, how the answer is written)
    "librispeech": ("openslr/librispeech_asr", "all/{split}/", "text", SPEECH_PROMPTS, sentence),
    "audiocaps": ("OpenSound/AudioCaps", "data/{split}-", "caption", SOUND_PROMPTS, caption_sentence),
    "peoples": ("MLCommons/peoples_speech", "{split}/train-", "text", SPEECH_PROMPTS, sentence),  # split: clean; lower-case, unpunctuated
}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--source", required=True, help="librispeech:<split>, audiocaps:<split> or peoples:clean, e.g. librispeech:train.clean.100")
parser.add_argument("--encoder", default="openai/whisper-small", help="a hub Whisper model, or a scripts.audioenc_train checkpoint folder (our own encoder)")
parser.add_argument("--stack", type=int, default=2, help="frames per GPT token (2 at 25 a second = 12.5 tokens a second)")
parser.add_argument("--limit", type=int, default=20_000, help="clips to encode")
parser.add_argument("--skip", type=int, default=0, help="rows to pass over first, so a second run of a source gets new clips")
parser.add_argument("--shard-size", type=int, default=1024, help="clips per file; the last file is held out for evaluation")
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--device-type", default="", help="cuda|cpu|mps (empty = autodetect)")
parser.add_argument("--out", default="", help="default: <base>/audio_features/<source>")
args = parser.parse_args()

name, _, split = args.source.partition(":")
assert name in SOURCES and split, f"--source must be one of {sorted(SOURCES)} then :<split>, got {args.source!r}"
dataset, prefix, text_column, prompts, answer = SOURCES[name]
device = torch.device(autodetect_device_type() if args.device_type == "" else args.device_type)
out_dir = args.out or os.path.join(get_base_dir(), "audio_features", args.source.replace(":", "-"))
os.makedirs(out_dir, exist_ok=True)
if os.path.isdir(args.encoder):  # our own encoder (arm C), run as vision+audio+siglip+audioenc: 6.25 frames a second instead of 25
    from nanochat.audioenc import EncoderFrames
    whisper = EncoderFrames(args.encoder, device, args.stack)
else:
    whisper = WhisperFrames(args.encoder, device, args.stack)


def rows(first):
    """(row number, audio bytes, text) for each row of the split from row `first` on, streamed one row group at a time."""
    fs = HfFileSystem()
    start = prefix.format(split=split)
    files = sorted(f for f in HfApi().list_repo_files(dataset, repo_type="dataset") if f.startswith(start) and f.endswith(".parquet"))
    assert files, f"no parquet files under {dataset}/{start}"
    n = 0
    for file in files:
        parquet = pq.ParquetFile(fs.open(f"datasets/{dataset}/{file}"))
        for group in range(parquet.num_row_groups):
            size = parquet.metadata.row_group(group).num_rows
            if n + size <= first:  # a resume after a crash skips whole groups by their row count instead of downloading them
                n += size
                continue
            for row in parquet.read_row_group(group, columns=["audio", text_column]).to_pylist():
                if n >= first:
                    yield n, row["audio"]["bytes"], row[text_column]
                n += 1


silence = whisper([np.zeros(MAX_SECONDS * SAMPLE_RATE, np.float32)])[0]
np.save(os.path.join(out_dir, "silence.npy"), silence)
with open(os.path.join(out_dir, "info.json"), "w") as f:
    json.dump({"encoder": args.encoder, "dataset": dataset, "source": args.source, "audio_dim": whisper.audio_dim, "stack": args.stack}, f, indent=2)

shard, feats, clips, done, skipped, seconds, next_row = 0, [], [], 0, 0, 0.0, args.skip
while True:  # a network drop killed a long run on 2026-12-26: carry on after the last whole shard, whose clips are written last
    try:
        with open(os.path.join(out_dir, f"clips_{shard:05d}.json")) as f:
            written = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        break
    done += len(written)
    next_row = written[-1]["row"] + 1 if "row" in written[-1] else args.skip + done  # older files have no row: assume none too long
    shard += 1
if done:
    print(f"resuming after {shard} whole shards, {done} clips, at row {next_row}", flush=True)


def flush_shard():
    global shard
    save_shard(os.path.join(out_dir, f"feats_{shard:05d}.npy"), np.concatenate(feats), os.path.join(out_dir, f"clips_{shard:05d}.json"), clips)
    print(f"shard {shard}: {len(clips)} clips, {done}/{args.limit} total, {seconds / 3600:.1f} h of audio, {skipped} too long", flush=True)
    shard += 1
    feats.clear()
    clips.clear()


def batches():
    batch = []
    for item in rows(next_row):
        batch.append(item)
        if len(batch) == args.batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


if room_left_gb([out_dir]) < SAVE_RESERVE_GB:
    print(f"no room above the disk cushion: not starting (have {done} clips)", flush=True)
    raise SystemExit(CUSHION_EXIT)
with ThreadPoolExecutor(8) as pool:  # ffmpeg runs as its own process, so threads decode in parallel
    for batch in batches():
        samples = list(pool.map(lambda item: decode_audio(item[1]), batch))
        keep = [(s, text, n) for s, (n, _, text) in zip(samples, batch) if len(s) <= MAX_SECONDS * SAMPLE_RATE]
        skipped += len(batch) - len(keep)
        keep = keep[:args.limit - done]
        for frames, (s, text, n) in zip(whisper([s for s, _, _ in keep]) if keep else [], keep):
            start = sum(len(f) for f in feats)
            clips.append({"start": start, "frames": len(frames), "row": n, "turns": [{"user": prompts[done % len(prompts)], "assistant": answer(text)}]})
            feats.append(frames)
            done += 1
            seconds += len(s) / SAMPLE_RATE
            if len(clips) == args.shard_size:
                flush_shard()
        if done == args.limit:
            break
        if not clips and room_left_gb([out_dir]) < SAVE_RESERVE_GB:  # checked between whole shards, so a stop never leaves half a shard
            print(f"stopping at the disk cushion after {done} clips: less than {SAVE_RESERVE_GB} GB left above it, kept for the trainer's save", flush=True)
            break
if clips:
    flush_shard()
cushion_stop = room_left_gb([out_dir]) < SAVE_RESERVE_GB and done < args.limit
print(f"wrote {done} clips ({seconds / 3600:.1f} h) of {whisper.audio_dim}-wide frames to {out_dir}")
if cushion_stop:
    raise SystemExit(CUSHION_EXIT)
