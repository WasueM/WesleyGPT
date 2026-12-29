# Wesley wrote this
"""Our own SigLIP-style image encoder, trained from scratch (roadmap step 2 in wesley/TODO.md).

Two towers learn to put an image and its caption at the same place: a ViT-S/16 reads the image
(224px, a 14x14 grid of 16px patches, the same grid SigLIP 2 base/16 gives, so the vision Projector's
2x2 merge still makes 49 tokens), and a small copy of Wesley's GPT reads the caption. The sigmoid loss
(SigLIP, arXiv 2303.15343) grades every image-caption pair in a batch on its own as "match" or "not",
so unlike CLIP's softmax it needs no huge batch to work.

Once trained, only the image tower is kept: research/vision/scripts/vision_features.py with
--encoder <checkpoint folder> writes its patch vectors in SigLIP 2's format, and arm 1 runs unchanged.

Image-caption pairs stream from Hugging Face webdataset tars (CC3M) and are never stored on disk.
"""
import io
import json
import math
import os
import random
import re
import tarfile
import time

import numpy as np
import torch
import torch.nn.functional as F
from nanochat.vision import example_id
from PIL import Image
from torch import nn

from nanochat.common import COMPUTE_DTYPE
from nanochat.gpt import GPT, GPTConfig, Linear, norm

SIZE, PATCH = 224, 16


def sigmoid_loss(image_emb, text_emb, log_temperature, bias):
    """SigLIP's loss: every (image, caption) pair in the batch is a yes/no question, yes only on the diagonal."""
    image_emb, text_emb = F.normalize(image_emb.float(), dim=-1), F.normalize(text_emb.float(), dim=-1)
    logits = image_emb @ text_emb.T * log_temperature.exp() + bias
    labels = 2 * torch.eye(len(logits), device=logits.device) - 1
    return -F.logsigmoid(labels * logits).sum() / len(logits)


class ViTBlock(nn.Module):
    """Wesley's GPT block without the causal mask: every patch sees every other patch."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = Linear(width, 3 * width, bias=False)
        self.proj = Linear(width, width, bias=False)
        self.fc = Linear(width, 4 * width, bias=False)
        self.out = Linear(4 * width, width, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(norm(x)).view(B, T, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(norm(q), norm(k), v).transpose(1, 2).reshape(B, T, C))
        return x + self.out(F.relu(self.fc(norm(x))).square())


class ImageTower(nn.Module):
    """ViT-S/16: 12 blocks, 384 wide, 6 heads, about 21M parameters, no CLS token."""

    def __init__(self, depth=12, width=384, heads=6, embed_dim=384):
        super().__init__()
        self.grid = SIZE // PATCH
        self.patch_embed = Linear(3 * PATCH * PATCH, width, bias=False)
        self.pos = nn.Parameter(torch.randn(1, self.grid ** 2, width) * 0.02)
        self.blocks = nn.ModuleList([ViTBlock(width, heads) for _ in range(depth)])
        self.head = Linear(width, embed_dim, bias=False)
        s = 3 ** 0.5 * width ** -0.5  # as gpt.py's init_weights: uniform inputs, zero outputs, so each block starts as identity
        for block in self.blocks:
            nn.init.uniform_(block.qkv.weight, -s, s)
            nn.init.uniform_(block.fc.weight, -s * 0.4, s * 0.4)
            nn.init.zeros_(block.proj.weight)
            nn.init.zeros_(block.out.weight)

    def patch_features(self, pixels):
        """(n, 224, 224, 3) uint8 -> (n, 196, width), patches in reading order, as SigLIP 2's last_hidden_state."""
        n, g = len(pixels), self.grid
        x = pixels.to(COMPUTE_DTYPE).permute(0, 3, 1, 2) / 127.5 - 1  # SigLIP's own scaling: mean 0.5, std 0.5
        x = x.reshape(n, 3, g, PATCH, g, PATCH).permute(0, 2, 4, 1, 3, 5).reshape(n, g * g, 3 * PATCH * PATCH)
        x = self.patch_embed(x) + self.pos.to(x.dtype)
        for block in self.blocks:
            x = block(x)
        return norm(x)

    def forward(self, pixels):
        return self.head(self.patch_features(pixels).mean(dim=1))


def text_tower(vocab_size, depth, width, max_tokens):
    """A small copy of Wesley's GPT whose output is its last hidden state instead of next-token logits."""
    assert vocab_size >= width, f"gpt.py keeps only the first vocab_size ({vocab_size}) outputs, fewer than the width {width}"
    model = GPT(GPTConfig(sequence_len=max_tokens, vocab_size=vocab_size, n_layer=depth, n_head=width // 64, n_kv_head=width // 64, n_embd=width))
    model.init_weights()
    model.lm_head = nn.Identity()  # forward then ends on its normed hidden state (softcapped at 15, far above its ~1 scale)
    return model


class SigLIP(nn.Module):
    def __init__(self, vocab_size, depth=12, width=384, heads=6, text_depth=6, text_width=384, embed_dim=384, max_tokens=64):
        super().__init__()
        self.config = {"vocab_size": vocab_size, "depth": depth, "width": width, "heads": heads, "text_depth": text_depth, "text_width": text_width,
                       "embed_dim": embed_dim, "max_tokens": max_tokens}
        self.image = ImageTower(depth, width, heads, embed_dim)
        self.text = text_tower(vocab_size, text_depth, text_width, max_tokens)
        self.text_head = Linear(text_width, embed_dim, bias=False)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(10.0)))  # the paper's start: t = 10, b = -10
        self.bias = nn.Parameter(torch.tensor(-10.0))

    def embed_texts(self, ids, lengths):
        """The hidden state at each caption's last real token, which (causal) has read the whole caption."""
        hidden = self.text(ids)
        return self.text_head(hidden[torch.arange(len(ids), device=ids.device), lengths - 1])

    def forward(self, pixels, ids, lengths):
        return sigmoid_loss(self.image(pixels), self.embed_texts(ids, lengths), self.log_temperature, self.bias)


def text_batch(token_lists, max_tokens, pad_id, device):
    """Captions (BOS first) cut to max_tokens and padded on the right -> (ids, lengths). Padding after the
    last real token cannot change it, since the text tower is causal."""
    rows = [ids[:max_tokens] for ids in token_lists]
    width = max(2, max(len(ids) for ids in rows))  # gpt.py's training forward needs at least two positions
    ids = torch.tensor([ids + [pad_id] * (width - len(ids)) for ids in rows], device=device)
    return ids, torch.tensor([len(r) for r in rows], device=device)


def load_image_tower(folder, device):
    """The frozen image tower of a siglip_train checkpoint, for vision_features."""
    checkpoint = torch.load(os.path.join(folder, "encoder.pt"), map_location=device)
    model = SigLIP(**checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    return model.image.to(device).eval().requires_grad_(False)


# --- data: image-caption pairs streamed from webdataset tars, never written to disk ---


def to_pixels(image):
    """A PIL image -> (224, 224, 3) uint8, squashed to the square the way SigLIP 2's processor does."""
    image.draft("RGB", (SIZE, SIZE))  # JPEGs decode at the smallest scale still >= 224, several times faster
    return np.array(image.convert("RGB").resize((SIZE, SIZE), Image.BICUBIC))


def read_tar(fileobj):
    """(key, {extension: bytes}) for each sample of a webdataset tar, reading it front to back once."""
    key, sample = None, {}
    with tarfile.open(fileobj=fileobj, mode="r|") as tar:
        for member in tar:
            if not member.isfile():
                continue
            stem, _, ext = member.name.partition(".")
            if stem != key and sample:
                yield key, sample
                sample = {}
            key = stem
            sample[ext] = tar.extractfile(member).read()
    if sample:
        yield key, sample


def stream_pairs(shards, open_shard, seen, tries=5, wait=30):
    """(id, jpg bytes, caption) for every pair of shards not in seen. A dropped connection reopens the
    shard and carries on after the last pair it gave, so nothing is given twice."""
    for shard in shards:
        given = set()
        for attempt in range(1, tries + 1):
            try:
                with open_shard(shard) as f:
                    for key, sample in read_tar(f):
                        pair_id = example_id("cc3m", f"{shard}/{key}")
                        if pair_id in seen or pair_id in given or "jpg" not in sample or "txt" not in sample:
                            continue
                        given.add(pair_id)
                        yield pair_id, sample["jpg"], sample["txt"].decode("utf-8", "replace").strip()
                break
            except Exception as error:  # a dropped connection surfaces as OSError, tarfile, fsspec or httpx errors; a real bug still stops after tries
                if attempt == tries:
                    raise RuntimeError(f"{shard}: reading failed {tries} times, last with {error!r}") from error
                print(f"{shard}: {error!r}, reopening ({attempt}/{tries})", flush=True)
                time.sleep(wait)


def retrying(fn, what, tries=5, wait=30):
    """fn() again after a network error, up to tries times: the home connection drops hub requests now and then."""
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as error:  # as in stream_pairs: network errors come in several types; the last one is raised
            if attempt == tries:
                raise RuntimeError(f"{what}: failed {tries} times, last with {error!r}") from error
            print(f"{what}: {error!r}, trying again ({attempt}/{tries})", flush=True)
            time.sleep(wait)


def open_hub_file(repo, name):
    """One plain HTTP stream per shard. On the home PC (2026-12-28) this read 8.1 MB/s where HfFileSystem's ranged
    block reads managed 0.6 MB/s, every block a new request that the flaky connection could reset."""
    import urllib.request
    return urllib.request.urlopen(f"https://huggingface.co/datasets/{repo}/resolve/main/{name}", timeout=60)


class PairStream(torch.utils.data.IterableDataset):
    """Pairs decoded to pixels in DataLoader worker processes. Each worker reads its own shards, so no
    pair reaches two workers; a small buffer mixes neighbouring pairs, since a batch comes from one worker."""

    def __init__(self, shards, open_shard, seen, buffer=2000, seed=0):
        super().__init__()
        self.shards, self.open_shard, self.seen, self.buffer, self.seed = shards, open_shard, seen, buffer, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        rng = random.Random(self.seed * 1000 + worker)
        held = []
        for pair in stream_pairs(self.shards[worker::workers], self.open_shard, self.seen):
            held.append(pair)
            if len(held) >= self.buffer:
                yield from self._decoded(held.pop(rng.randrange(len(held))))
        rng.shuffle(held)
        for pair in held:
            yield from self._decoded(pair)

    @staticmethod
    def _decoded(pair):
        pair_id, jpg, caption = pair
        try:
            yield pair_id, to_pixels(Image.open(io.BytesIO(jpg))), caption
        except (OSError, Image.DecompressionBombError):
            return  # a few web images are broken; skipped ones are never shown, so never recorded


def take_pairs(shards, open_shard, n):
    """The first n decodable pairs of shards, in order: the fixed held-out slice."""
    out = []
    for pair in stream_pairs(shards, open_shard, set()):
        out.extend(PairStream._decoded(pair))
        if len(out) == n:
            break
    return out


def hub_shards(repo, split):
    """(file names, pairs in each) of a pixparse-style webdataset repo, from its _info.json."""
    from huggingface_hub import hf_hub_download
    with open(retrying(lambda: hf_hub_download(repo, "_info.json", repo_type="dataset"), f"{repo} _info.json")) as f:
        info = json.load(f)["splits"][split]
    return info["filenames"], info["shard_lengths"]


IMAGENETTE = ("frgfm/imagenette", "320px/validation-00000-of-00001.parquet")


def imagenette(n):
    """n held-out Imagenette photos spread evenly over its 3,925 (the file is sorted by class) -> (pixels, labels, class names)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    parquet = retrying(lambda: pq.ParquetFile(HfFileSystem().open(f"datasets/{IMAGENETTE[0]}/{IMAGENETTE[1]}")), "Imagenette")
    names = json.loads(parquet.schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
    table = retrying(lambda: parquet.read(columns=["image", "label"]), "Imagenette")
    rows = np.linspace(0, table.num_rows - 1, n).round().astype(int)
    images, labels = table.column("image").to_pylist(), table.column("label").to_pylist()
    pixels = np.stack([to_pixels(Image.open(io.BytesIO(images[r]["bytes"]))) for r in rows])
    return pixels, [labels[r] for r in rows], names


# --- the once-only rule ---


def record(shown, ids):
    """Add a batch's ids to what this run has shown, refusing any example seen before."""
    repeats = shown.intersection(ids)
    assert not repeats and len(set(ids)) == len(ids), f"{len(repeats) or len(ids) - len(set(ids))} example(s) would be shown twice"
    shown.update(ids)


def fit_steps(have, seen, batch_size, asked):
    """Steps one pass over the fresh pairs allows (asked = -1), or asked after checking it fits."""
    fits = (have - seen) // batch_size
    assert asked <= fits, f"{asked:,} steps of {batch_size} need {asked * batch_size:,} fresh pairs but only {have - seen:,} are left: training shows each pair once"
    return fits if asked < 0 else asked


def save_atomic(path, write):
    """Write a file whole or not at all: under a temporary name, then renamed over the old one."""
    part = path + ".part"
    try:
        with open(part, "wb") as f:
            write(f)
        os.replace(part, path)
    except BaseException:
        if os.path.exists(part):
            os.remove(part)
        raise


# --- measuring ---


def retrieval_recall(image_emb, text_emb):
    """Recall@1 and @5 both ways over a held-out slice where text i is the caption of image i."""
    sims = F.normalize(image_emb.float(), dim=-1) @ F.normalize(text_emb.float(), dim=-1).T
    out = {}
    for name, s in (("i2t", sims), ("t2i", sims.T)):
        rank = (s >= s.diagonal().unsqueeze(1)).sum(dim=1) - 1  # wrong answers that beat or tie the right one: a tie earns no credit
        out[f"{name}@1"], out[f"{name}@5"] = (rank < 1).float().mean().item(), (rank < 5).float().mean().item()
    return out


def zero_shot_accuracy(image_emb, class_emb, labels):
    """Share of images whose closest class prompt ("a photo of a {name}.") is the right one."""
    guess = (F.normalize(image_emb.float(), dim=-1) @ F.normalize(class_emb.float(), dim=-1).T).argmax(dim=1)
    return (guess.cpu() == torch.tensor(labels)).float().mean().item()


def in_batches(fn, items, size):
    return torch.cat([fn(items[i:i + size]) for i in range(0, len(items), size)])


_TRAIN_LINE = re.compile(r"step (\d+) \| loss ([\d.]+) \|")
_EVAL_LINE = re.compile(r"step (\d+) \| retrieval on \d+: image->text R@1 ([\d.]+) R@5 ([\d.]+), "
                        r"text->image R@1 ([\d.]+) R@5 ([\d.]+) \| zero-shot Imagenette ([\d.]+)")


def read_siglip_log(text):
    """siglip_train's printout as curves: training loss per logged step, and each held-out evaluation."""
    run = {"train": [], "eval": []}
    for line in text.splitlines():
        if found := _TRAIN_LINE.match(line):
            run["train"].append((int(found.group(1)), float(found.group(2))))
        elif found := _EVAL_LINE.match(line):
            scores = [float(g) for g in found.groups()[1:]]
            run["eval"].append({"step": int(found.group(1)), **dict(zip(("i2t_r1", "i2t_r5", "t2i_r1", "t2i_r5", "zero_shot"), scores))})
    return run
