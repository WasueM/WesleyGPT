# Wesley wrote this
"""The held-out numbers siglip_train prints, measured on SigLIP 2 base/16, the encoder arm 1 used.

    python -m research.run vision+siglip scripts.siglip_reference

Same images, same captions, same prompts: the first --val-pairs of CC3M's validation split and --zero-shot
Imagenette photos, already squashed to 224px by the same code. Only the encoder and its tokenizer differ.
Needs transformers:  uv pip install "transformers>=4.56"
"""
import argparse
import functools

import numpy as np
import torch
from nanochat.siglip import (
    hub_shards,
    imagenette,
    in_batches,
    open_hub_file,
    retrieval_recall,
    take_pairs,
    zero_shot_accuracy,
)
from PIL import Image

from nanochat.common import autodetect_device_type

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--encoder", default="google/siglip2-base-patch16-224")
parser.add_argument("--dataset", default="pixparse/cc3m-wds")
parser.add_argument("--val-pairs", type=int, default=1000)
parser.add_argument("--zero-shot", type=int, default=1000)
parser.add_argument("--device-type", default="", help="cuda|cpu|mps (empty = autodetect)")
args = parser.parse_args()

from transformers import (  # after argparse so --help works without it
    AutoModel,
    AutoProcessor,
)

device = torch.device(autodetect_device_type() if args.device_type == "" else args.device_type)
processor = AutoProcessor.from_pretrained(args.encoder)
model = AutoModel.from_pretrained(args.encoder).to(device).eval()


def pooled(out):
    return out if torch.is_tensor(out) else out.pooler_output  # transformers 5 returns the whole output, not the embedding


@torch.no_grad()
def images(pixels):
    batch = processor(images=[Image.fromarray(p) for p in pixels.numpy()], return_tensors="pt")["pixel_values"].to(device)
    return pooled(model.get_image_features(pixel_values=batch))


@torch.no_grad()
def texts(captions):
    batch = processor(text=list(captions), padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)
    return pooled(model.get_text_features(input_ids=batch["input_ids"]))


opener = functools.partial(open_hub_file, args.dataset)
val = take_pairs(hub_shards(args.dataset, "validation")[0], opener, args.val_pairs)
recall = retrieval_recall(in_batches(images, torch.from_numpy(np.stack([p for _, p, _ in val])), 64), in_batches(texts, [c for _, _, c in val], 64))
zs_pixels, zs_labels, zs_names = imagenette(args.zero_shot)
zero_shot = zero_shot_accuracy(in_batches(images, torch.from_numpy(zs_pixels), 64), texts([f"a photo of a {name}." for name in zs_names]), zs_labels)
print(f"{args.encoder} | retrieval on {len(val)}: image->text R@1 {recall['i2t@1']:.3f} R@5 {recall['i2t@5']:.3f}, "
      f"text->image R@1 {recall['t2i@1']:.3f} R@5 {recall['t2i@5']:.3f} | zero-shot Imagenette {zero_shot:.3f} on {len(zs_labels)}")
