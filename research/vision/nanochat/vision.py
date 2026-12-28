# Wesley wrote this
"""Give the typed GPT eyes without editing gpt.py.

An image becomes a run of placeholder positions in the token sequence. Two forward hooks swap
what the model sees at those positions: the word embedding becomes a projected image vector,
and the value embeddings (looked up by token id) become zero, so the id under an image is inert.
Text-only calls never touch the hooks, so a text-only forward is bit-identical to before.

Arm A of wesley/TODO.md: the image vectors come from a frozen SigLIP 2 (computed once by
scripts/vision_features.py), and the Projector below is the only new part that trains.
"""
import collections
import glob
import hashlib
import itertools
import json
import os
import shutil
from contextlib import contextmanager, nullcontext

import numpy as np
import torch
from torch import nn


class Projector(nn.Module):
    """Turn an encoder's grid of patch vectors into a quarter as many vectors the GPT can read.

    Each 2x2 block of neighbouring patches is concatenated, which is exactly a stride-2 2x2
    convolution once the first Linear is applied, then an MLP maps it to the GPT's width.
    SigLIP 2 at 224px gives a 14x14 grid, so each image costs 49 tokens instead of 196.
    """

    def __init__(self, vision_dim, n_embd, grid):
        super().__init__()
        assert grid % 2 == 0, f"the patch grid must be even to merge 2x2 blocks, got {grid}"
        self.grid = grid
        self.tokens_per_image = (grid // 2) ** 2
        self.net = nn.Sequential(
            nn.LayerNorm(4 * vision_dim),
            nn.Linear(4 * vision_dim, n_embd),
            nn.GELU(),
            nn.Linear(n_embd, n_embd),
        )

    def forward(self, features):
        n, patches, dim = features.shape
        g = self.grid
        assert patches == g * g, f"expected {g}x{g}={g * g} patches per image, got {patches}"
        blocks = features.view(n, g // 2, 2, g // 2, 2, dim).permute(0, 1, 3, 2, 4, 5)
        return self.net(blocks.reshape(n, self.tokens_per_image, 4 * dim).float())


class Eyes(nn.Module):
    """The trainable part (the Projector) plus the hooks that place its output into the GPT."""

    def __init__(self, model, vision_dim, grid):
        super().__init__()
        self.projector = Projector(vision_dim, model.config.n_embd, grid)
        self.tokens_per_image = self.projector.tokens_per_image
        self._seeing = None
        model.transformer.wte.register_forward_hook(self._place_images)
        for value_embed in model.value_embeds.values():
            value_embed.register_forward_hook(self._blank_value_embeds)

    @contextmanager
    def seeing(self, image_mask, features):
        """Within this block, model calls see `features` at the True positions of `image_mask`.

        image_mask is (B, T) like the ids; features is (images, patches, vision_dim), in the
        order the images appear reading the batch row by row.
        """
        vectors = self.projector(features)
        expected = vectors.shape[0] * vectors.shape[1]
        assert image_mask.sum().item() == expected, f"mask has {image_mask.sum().item()} image positions, the images fill {expected}"
        self._seeing = (image_mask, vectors.reshape(-1, vectors.shape[-1]))
        try:
            yield
        finally:
            self._seeing = None

    def _check(self, ids):
        mask, vectors = self._seeing
        assert mask.shape == ids.shape, f"image mask {tuple(mask.shape)} does not match the ids {tuple(ids.shape)}"
        return mask.unsqueeze(-1), vectors

    def _place_images(self, module, args, out):
        if self._seeing is None:
            return out
        mask, vectors = self._check(args[0])
        return out.masked_scatter(mask, vectors.to(out.dtype))

    def _blank_value_embeds(self, module, args, out):
        if self._seeing is None:
            return out
        mask, _ = self._check(args[0])
        return out.masked_fill(mask, 0)


# --- documents: what one image (or none) plus its text looks like before packing ---
# A doc is a dict: ids, train (which ids are graded as the next-token target), image_index
# (None for plain text) and image_at (where the image slots go in ids).


def caption_doc(image_index, caption_ids, bos_id):
    return {"ids": [bos_id] + caption_ids, "train": [False] + [True] * len(caption_ids), "image_index": image_index, "image_at": 1}


def chat_doc(image_index, ids, train, user_start_id):
    """A conversation rendered by tokenizer.render_conversation; the image opens the first user turn."""
    return {"ids": ids, "train": [bool(t) for t in train], "image_index": image_index, "image_at": ids.index(user_start_id) + 1}


def text_doc(ids, train=None):
    """Plain text (BOS first) or a text-only conversation, so the model keeps practising English."""
    return {"ids": ids, "train": [False] + [True] * (len(ids) - 1) if train is None else [bool(t) for t in train], "image_index": None, "image_at": 0}


def pack_rows(docs, row_len, tokens_per_image, bos_id):
    """Pack docs into rows of exactly row_len ids, inserting tokens_per_image image slots per image.

    Documents are never split; one that does not fit starts the next row, and one too long for a
    whole row is cut. The image slots and the padding hold bos_id, which the hooks make inert.
    """
    row = _empty_row()
    for doc in docs:
        ids, train, at = doc["ids"], doc["train"], doc["image_at"]
        image = [False] * len(ids)
        if doc["image_index"] is not None:
            assert at + tokens_per_image < row_len, f"row_len {row_len} has no room after {tokens_per_image} image slots at {at}"
            ids = ids[:at] + [bos_id] * tokens_per_image + ids[at:]
            train = train[:at] + [False] * tokens_per_image + train[at:]
            image = image[:at] + [True] * tokens_per_image + image[at:]
        ids, train, image = ids[:row_len], train[:row_len], image[:row_len]
        if len(row["ids"]) + len(ids) > row_len:
            yield _pad(row, row_len, bos_id)
            row = _empty_row()
        row["ids"] += ids
        row["train"] += train
        row["image"] += image
        if doc["image_index"] is not None:
            row["images"].append(doc["image_index"])
    if row["ids"]:
        yield _pad(row, row_len, bos_id)


def _empty_row():
    return {"ids": [], "image": [], "train": [], "images": []}


def _pad(row, row_len, bos_id):
    missing = row_len - len(row["ids"])
    row["ids"] += [bos_id] * missing
    row["image"] += [False] * missing
    row["train"] += [False] * missing
    return row


def to_batch(rows, device):
    """Rows from pack_rows -> (idx, targets, image_mask, image_indices); untrained targets are -1."""
    ids = torch.tensor([row["ids"] for row in rows], device=device)
    train = torch.tensor([row["train"] for row in rows], device=device)
    image = torch.tensor([row["image"] for row in rows], device=device)
    targets = torch.where(train[:, 1:], ids[:, 1:], -1)
    images = torch.tensor([i for row in rows for i in row["images"]], device=device, dtype=torch.long)
    return ids[:, :-1], targets, image[:, :-1], images


class FeatureStore:
    """Every image written by scripts/vision_features.py in one or more folders, memory-mapped.

    The last file of each folder is held out, so every source is in the evaluation.
    texts[i] is image i's list of {"user", "assistant"} turns.
    """

    def __init__(self, folders):
        self.feats, self.where, self.texts, self.ids, self.train, self.val = [], [], [], [], [], []
        infos = []
        for folder in folders:
            with open(os.path.join(folder, "info.json")) as f:
                infos.append(json.load(f))
            shards = sorted(glob.glob(os.path.join(folder, "feats_*.npy")))
            assert len(shards) >= 2, f"need at least 2 feature files in {folder} (the last is held out), found {len(shards)}"
            for n, path in enumerate(shards):
                feats = np.load(path, mmap_mode="r")
                with open(path.replace("feats_", "texts_").replace(".npy", ".json")) as f:
                    texts = json.load(f)
                assert len(texts) == len(feats), f"{path}: {len(feats)} images but {len(texts)} texts"
                first = len(self.where)
                self.where += [(len(self.feats), r) for r in range(len(feats))]
                (self.val if n == len(shards) - 1 else self.train).extend(range(first, len(self.where)))
                self.feats.append(feats)
                self.texts += texts
                # a photo with its own questions is one example, whichever folder or extraction it came from
                self.ids += [example_id(infos[-1]["dataset"], json.dumps(turns, sort_keys=True)) for turns in texts]
        shapes = {(info["grid"], info["vision_dim"]) for info in infos}
        assert len(shapes) == 1, f"feature folders disagree on (grid, vision_dim): {shapes}"
        (self.grid, self.vision_dim), = shapes
        self.blank = torch.from_numpy(np.load(os.path.join(folders[0], "blank.npy")))

    def gather(self, images, device):
        return torch.from_numpy(np.stack([self.feats[self.where[i][0]][self.where[i][1]] for i in images.tolist()])).to(device)


# --- training and measuring ---


def caption_loss(model, eyes, idx, targets, image_mask, features):
    """Loss on the graded tokens; works for rows with or without images."""
    if not image_mask.any():
        return model(idx, targets)
    with eyes.seeing(image_mask, features):
        return model(idx, targets)


@torch.no_grad()
def visual_losses(model, eyes, idx, targets, image_mask, features, blank):
    """Loss on the graded tokens with the real images, with their patches shuffled, and with a blank image.

    blank - real is how much the image tells the model (Visual Information Gain, arXiv 2611.26917).
    shuffled - real is how much of that comes from where things are. Our shuffle happens after the
    frozen encoder, whose vectors already mix in their neighbours, so it understates layout.
    """
    shuffle = torch.randperm(features.shape[1], generator=torch.Generator().manual_seed(0)).to(features.device)
    return {
        "real": caption_loss(model, eyes, idx, targets, image_mask, features).item(),
        "shuffled": caption_loss(model, eyes, idx, targets, image_mask, features[:, shuffle]).item(),
        "blank": caption_loss(model, eyes, idx, targets, image_mask, blank.to(features.device).expand_as(features)).item(),
    }


@torch.no_grad()
def describe(model, eyes, features, prompt, image_at, bos_id, stop_ids, max_tokens=40):
    """Greedy answer for one image (features is (1, patches, dim)) after the prompt ids, with the
    image slots inserted at image_at. Recomputes the whole sequence each step.
    shortcut: no KV cache, switch to Engine-style prefill once we generate more than a few answers."""
    device = features.device
    ids = prompt[:image_at] + [bos_id] * eyes.tokens_per_image + prompt[image_at:]
    mask = [False] * image_at + [True] * eyes.tokens_per_image + [False] * (len(prompt) - image_at)
    out = []
    for _ in range(max_tokens):
        with eyes.seeing(torch.tensor([mask], device=device), features):
            token = model(torch.tensor([ids], device=device))[0, -1].argmax().item()
        if token in stop_ids:
            break
        out.append(token)
        ids.append(token)
        mask.append(False)
    return out


# --- chatting: one conversation at a time, with a KV cache ---


def with_image_slots(ids, image_ats, tokens_per_image, bos_id):
    """ids with tokens_per_image slots inserted before each position in image_ats (positions in the
    original ids, ascending, repeats allowed), and the (ids, mask) the hooks read."""
    out, mask, start = [], [], 0
    for at in sorted(image_ats):
        out += ids[start:at] + [bos_id] * tokens_per_image
        mask += [False] * (at - start) + [True] * tokens_per_image
        start = at
    return out + ids[start:], mask + [False] * (len(ids) - start)


def stream_reply(model, eyes, ids, mask, features, max_tokens, stop_ids, temperature=0.0, top_k=50, seed=0):
    """Yield the reply's token ids one at a time, the images placed by mask with features in order."""
    seeing = eyes.seeing(torch.tensor([mask], device=next(model.parameters()).device), features) if any(mask) else nullcontext()
    return stream_tokens(model, ids, seeing, max_tokens, stop_ids, temperature, top_k, seed)


@torch.no_grad()
def stream_tokens(model, ids, context, max_tokens, stop_ids, temperature=0.0, top_k=50, seed=0):
    """Yield the reply's token ids one at a time. The prompt is read once into a KV cache inside
    `context` (where the senses place their vectors); each new token then costs one position."""
    from nanochat.common import COMPUTE_DTYPE
    from nanochat.engine import KVCache, sample_next_token
    device = next(model.parameters()).device
    c = model.config
    cache = KVCache(batch_size=1, num_heads=c.n_kv_head, seq_len=len(ids) + max_tokens, head_dim=c.n_embd // c.n_head,
                    num_layers=c.n_layer, device=device, dtype=COMPUTE_DTYPE)
    rng = torch.Generator(device=device).manual_seed(seed)
    with context:
        logits = model(torch.tensor([ids], device=device), kv_cache=cache)[:, -1]
    for _ in range(max_tokens):
        token = sample_next_token(logits, rng, temperature, top_k)
        if token.item() in stop_ids:
            return
        yield token.item()
        logits = model(token, kv_cache=cache)[:, -1]


def check_one_pass(streams, need):
    """The once-only rule: a training run shows every example (text, conversation, image or clip) at most once,
    because repeats are where memorizing starts. streams maps a kind to a function giving a fresh one-pass row
    generator; need maps a kind to the rows the run will take. Fails before any training when one kind falls short."""
    short = []
    for kind, n in need.items():
        have = sum(1 for _ in itertools.islice(streams[kind](), n))
        if have < n:
            short.append(f"the run needs {n:,} {kind} rows but one pass over its {kind} data packs into only {have:,}")
    assert not short, "; ".join(short) + ": add data or cut --num-iterations (training never repeats an example)"


# --- the once-only rule across a model's history ---
LEDGER = "data_used.json"


def example_id(source, key):
    return hashlib.sha1(f"{source}\n{key}".encode()).hexdigest()[:16]


def read_ledger(dirs):
    """Everything a model's history trained on: the union of the ledgers of its parts (GPT, eyes, ears)."""
    ledger = {"ids": set(), "pretraining_files": 0}
    for d in dirs:
        path = os.path.join(d, LEDGER)
        assert os.path.exists(path), f"{d} has no {LEDGER}, so what it trained on is unknown: write one with scripts.seed_ledger first"
        with open(path) as f:
            part = json.load(f)
        ledger["ids"].update(part["ids"])
        ledger["pretraining_files"] = max(ledger["pretraining_files"], part["pretraining_files"])
    return ledger


def write_ledger(out_dir, ledger):
    with open(os.path.join(out_dir, LEDGER), "w") as f:
        json.dump({"ids": sorted(ledger["ids"]), "pretraining_files": ledger["pretraining_files"]}, f)


def fresh(indices, ids, seen):
    """The indices whose example the history has not seen, keeping one of any example that appears twice."""
    keep, taken = [], set(seen)
    for i in indices:
        if ids[i] not in taken:
            keep.append(i)
            taken.add(ids[i])
    return keep


# --- the disk cushion: training data never fills the drive ---
# On 2026-12-26 feature extraction filled the PC's C: drive; WSL froze and Windows came back unable to sign in.
DISK_CUSHION_GB = 30
SAVE_RESERVE_GB = 4  # extractors stop with this much above the cushion still free, so the trainer's save always fits
CUSHION_EXIT = 3  # an extractor's exit code for "stopped at the cushion, every shard written is whole"


def room_left_gb(paths, cushion_gb=None, usage=shutil.disk_usage, host="/mnt/c"):
    """GB that can still be written before the tightest of paths reaches the cushion (env DISK_CUSHION_GB, default
    30). Under WSL the Linux disk reports its 1 TB ceiling, not the Windows drive its file lives on, so host
    (/mnt/c) is always counted when it exists."""
    cushion = float(os.environ.get("DISK_CUSHION_GB", DISK_CUSHION_GB)) if cushion_gb is None else cushion_gb
    paths = [p for p in [*paths, host] if os.path.exists(p)]
    assert paths, "room_left_gb needs at least one existing path"
    return min(usage(p).free for p in paths) / 1e9 - cushion


def fit_iterations(plan, rows_per_iteration, have):
    """The most whole iterations of plan (one kind per row) that never take more rows of a kind than have holds."""
    used = collections.Counter()
    for i, kind in enumerate(plan):
        used[kind] += 1
        if used[kind] > have.get(kind, 0):
            return i // rows_per_iteration
    return len(plan) // rows_per_iteration


def save_shard(feats_path, feats, json_path, items):
    """Write one shard whole or not at all: each file goes under a temporary name and is renamed into place, feats
    first, so the JSON a resume counts exists only beside complete features. A full disk on 2026-12-26 left a half
    feats file next to a whole JSON, and training crashed on it a day later."""
    written = []
    try:
        for path, write in ((feats_path, lambda f: np.save(f, feats)), (json_path, lambda f: f.write(json.dumps(items).encode()))):
            with open(path + ".part", "wb") as f:
                write(f)
            written.append(path + ".part")
        for part in written:
            os.replace(part, part[:-len(".part")])
    except BaseException:
        for part in [*written, feats_path + ".part", json_path + ".part"]:
            if os.path.exists(part):
                os.remove(part)
        raise
