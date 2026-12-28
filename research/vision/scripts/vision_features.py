# Wesley wrote this
"""Run frozen SigLIP 2 once over FineVision images and save its patch vectors for vision_train.

    python -m research.run vision scripts.vision_features --config localized_narratives --limit 50000

The encoder never trains in arm A, so running it once here instead of every step saves about
half the training compute. Parquet row groups stream from the Hugging Face hub, so nothing is
downloaded whole. Writes <base>/vision_features/<config>/:
    feats_00000.npy      (images, patches, dim) float16, one file per --shard-size images
    texts_00000.json     each image's conversation, a list of {"user", "assistant"} turns
    blank.npy            a uniform grey image, the "no information" input for the VIG test
    info.json            encoder, grid and vision_dim, which vision_train reads
50,000 images at 224px take about 15 GB.

Needs transformers, which the base environment lacks:  uv pip install "transformers>=4.56"
(not for --encoder <our siglip_train checkpoint folder>, run as vision+siglip, which writes our ViT-S/16's vectors instead)
"""
import argparse
import io
import json
import math
import os

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfApi, HfFileSystem
from nanochat.vision import CUSHION_EXIT, SAVE_RESERVE_GB, room_left_gb, save_shard
from PIL import Image

from nanochat.common import autodetect_device_type, get_base_dir

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--dataset", default="HuggingFaceM4/FineVision")
parser.add_argument("--config", default="localized_narratives", help="FineVision subset: captions such as localized_narratives or sharegpt4v(coco), conversations such as vqav2 or LLaVA_Instruct_150K")
parser.add_argument("--encoder", default="google/siglip2-base-patch16-224", help="a hub model, or a scripts.siglip_train checkpoint folder")
parser.add_argument("--limit", type=int, default=50_000, help="images to encode")
parser.add_argument("--skip", type=int, default=0, help="usable rows to pass over first, so a second run of a subset gets new images")
parser.add_argument("--shard-size", type=int, default=1024, help="images per file; the last file is held out for evaluation")
parser.add_argument("--batch-size", type=int, default=64)
parser.add_argument("--device-type", default="", help="cuda|cpu|mps (empty = autodetect)")
parser.add_argument("--out", default="", help="default: <base>/vision_features/<config>")
args = parser.parse_args()

device = torch.device(autodetect_device_type() if args.device_type == "" else args.device_type)
out_dir = args.out or os.path.join(get_base_dir(), "vision_features", args.config)
os.makedirs(out_dir, exist_ok=True)
if os.path.isdir(args.encoder):  # our own encoder, a siglip_train checkpoint folder (run as vision+siglip)
    from nanochat.siglip import load_image_tower, to_pixels
    tower = load_image_tower(args.encoder, device)

    @torch.no_grad()
    def encode(images):
        return tower.patch_features(torch.from_numpy(np.stack([to_pixels(image) for image in images])).to(device)).half().cpu().numpy()
else:
    from transformers import (  # after argparse so --help works without it
        AutoImageProcessor,
        SiglipVisionModel,
    )
    processor = AutoImageProcessor.from_pretrained(args.encoder)
    encoder = SiglipVisionModel.from_pretrained(args.encoder, torch_dtype=torch.float16 if device.type == "cuda" else torch.float32).to(device).eval()

    @torch.no_grad()
    def encode(images):
        pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device, encoder.dtype)
        return encoder(pixel_values=pixels).last_hidden_state.half().cpu().numpy()


def rows():
    """(image bytes, turns) for each single-image row of the subset after --skip, streamed one row group at a time."""
    fs, usable = HfFileSystem(), 0
    files = sorted(f for f in HfApi().list_repo_files(args.dataset, repo_type="dataset") if f.startswith(f"{args.config}/") and f.endswith(".parquet"))
    assert files, f"no parquet files under {args.dataset}/{args.config}"
    for name in files:
        parquet = pq.ParquetFile(fs.open(f"datasets/{args.dataset}/{name}"))
        for group in range(parquet.num_row_groups):
            for row in parquet.read_row_group(group, columns=["images", "texts"]).to_pylist():
                if len(row["images"]) == 1 and row["texts"]:
                    usable += 1
                    if usable > args.skip + resumed:  # skipped rows are downloaded but never decoded
                        yield row["images"][0]["bytes"], row["texts"]


blank = encode([Image.new("RGB", (224, 224), (128, 128, 128))])
np.save(os.path.join(out_dir, "blank.npy"), blank)
patches, vision_dim = blank.shape[1:]
grid = math.isqrt(patches)
assert grid * grid == patches, f"{args.encoder} gives {patches} patches, not a square grid"
with open(os.path.join(out_dir, "info.json"), "w") as f:
    json.dump({"encoder": args.encoder, "dataset": args.dataset, "config": args.config, "grid": grid, "vision_dim": int(vision_dim)}, f, indent=2)

shard, feats, texts, batch, done = 0, [], [], [], 0
while True:  # a network drop killed a long run on 2026-12-26: carry on after the last whole shard, whose texts are written last
    try:
        with open(os.path.join(out_dir, f"texts_{shard:05d}.json")) as f:
            done += len(json.load(f))
    except (FileNotFoundError, json.JSONDecodeError):
        break
    shard += 1
resumed = done
if done:
    print(f"resuming after {shard} whole shards, {done} images", flush=True)


def flush_batch():
    feats.append(encode([Image.open(io.BytesIO(data)).convert("RGB") for data, _ in batch]))
    texts.extend(turns for _, turns in batch)
    batch.clear()


def flush_shard():
    global shard
    save_shard(os.path.join(out_dir, f"feats_{shard:05d}.npy"), np.concatenate(feats), os.path.join(out_dir, f"texts_{shard:05d}.json"), texts)
    print(f"shard {shard}: {len(texts)} images, {done}/{args.limit} total", flush=True)
    shard += 1
    feats.clear()
    texts.clear()


if room_left_gb([out_dir]) < SAVE_RESERVE_GB:
    print(f"no room above the disk cushion: not starting (have {done} images)", flush=True)
    raise SystemExit(CUSHION_EXIT)
for pair in rows():
    batch.append(pair)
    done += 1
    if len(batch) == args.batch_size or done == args.limit:
        flush_batch()
    if len(texts) >= args.shard_size or (done == args.limit and texts):
        flush_shard()
        if room_left_gb([out_dir]) < SAVE_RESERVE_GB:  # checked right after a whole shard, so a stop never leaves half a shard
            print(f"stopping at the disk cushion after {done} images: less than {SAVE_RESERVE_GB} GB left above it, kept for the trainer's save", flush=True)
            break
    if done == args.limit:
        break
if batch:
    flush_batch()
if texts:
    flush_shard()
cushion_stop = room_left_gb([out_dir]) < SAVE_RESERVE_GB and done < args.limit
print(f"wrote {done} images of {grid}x{grid} patches x {vision_dim} to {out_dir}")
if cushion_stop:
    raise SystemExit(CUSHION_EXIT)
