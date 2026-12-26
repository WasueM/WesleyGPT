# Wesley wrote this
"""Give the d12 ears, the same way vision.py gave it eyes, without editing gpt.py.

A clip becomes a run of placeholder positions, and two forward hooks swap what the model sees there:
the word embedding becomes a projected audio vector and the value embeddings become zero. Eyes and
Ears hook the same layers and each only touches its own positions, so one row can hold both.

Arm A of the audio roadmap (wesley/TODO.md): a frozen Whisper-small encoder, run once by
scripts/audio_features.py. Whisper gives 50 vectors a second; we average them in pairs (Qwen2-Audio's
pooling, which halves the disk), and the AudioProjector below stacks 2 of those into one token, so a
second of sound costs 12.5 tokens and a 30 s clip 375 of the 2,048. Clips differ in length, so
everything here carries a token count per clip instead of vision's fixed 49.
"""
import glob
import json
import os
import re
import subprocess
from contextlib import contextmanager

import numpy as np
import torch
from nanochat.vision import example_id
from torch import nn

SAMPLE_RATE = 16_000  # what Whisper was trained on
FRAMES_PER_SECOND = 25  # Whisper's 50 a second, averaged in pairs
MAX_SECONDS = 30  # Whisper reads exactly 30 s; longer clips are skipped, shorter ones padded


class AudioProjector(nn.Module):
    """Stack each `stack` consecutive frames into one vector and map it to the GPT's width."""

    def __init__(self, audio_dim, n_embd, stack):
        super().__init__()
        self.stack = stack
        self.net = nn.Sequential(
            nn.LayerNorm(stack * audio_dim),
            nn.Linear(stack * audio_dim, n_embd),
            nn.GELU(),
            nn.Linear(n_embd, n_embd),
        )

    def forward(self, frames):
        n, dim = frames.shape
        assert n % self.stack == 0, f"{n} frames do not split into tokens of {self.stack}; every clip's frame count must be a multiple of it"
        return self.net(frames.reshape(n // self.stack, self.stack * dim).float())


class Ears(nn.Module):
    """The trainable part (the AudioProjector) plus the hooks that place its output into the GPT."""

    def __init__(self, model, audio_dim, stack):
        super().__init__()
        self.projector = AudioProjector(audio_dim, model.config.n_embd, stack)
        self.stack = stack
        self._hearing = None
        model.transformer.wte.register_forward_hook(self._place_clips)
        for value_embed in model.value_embeds.values():
            value_embed.register_forward_hook(self._blank_value_embeds)

    @contextmanager
    def hearing(self, audio_mask, frames):
        """Within this block, model calls hear `frames` at the True positions of `audio_mask`.

        frames is every clip's frames joined, (frames, audio_dim), in the order the clips appear
        reading the batch row by row. Each clip's count is a multiple of stack, so joining them
        never puts two clips in one token.
        """
        vectors = self.projector(frames)
        assert audio_mask.sum().item() == len(vectors), f"mask has {audio_mask.sum().item()} audio positions, the clips fill {len(vectors)}"
        self._hearing = (audio_mask, vectors)
        try:
            yield
        finally:
            self._hearing = None

    def _check(self, ids):
        mask, vectors = self._hearing
        assert mask.shape == ids.shape, f"audio mask {tuple(mask.shape)} does not match the ids {tuple(ids.shape)}"
        return mask.unsqueeze(-1), vectors

    def _place_clips(self, module, args, out):
        if self._hearing is None:
            return out
        mask, vectors = self._check(args[0])
        return out.masked_scatter(mask, vectors.to(out.dtype))

    def _blank_value_embeds(self, module, args, out):
        if self._hearing is None:
            return out
        mask, _ = self._check(args[0])
        return out.masked_fill(mask, 0)


# --- documents with any mix of images and clips ---
# A doc is a dict: ids, train (which ids are graded as the next-token target), and media, a list of
# (kind, index, tokens, at): `tokens` slots for item `index` of that kind go before ids[at].


def media_chat_doc(ids, train, user_start_id, media):
    """A conversation rendered by tokenizer.render_conversation; its media, given as (kind, index,
    tokens), open the first user turn in that order, as with_media_slots does for chat."""
    at = ids.index(user_start_id) + 1 if media else 0
    return {"ids": ids, "train": [bool(t) for t in train], "media": [(kind, index, tokens, at) for kind, index, tokens in media]}


def with_media_slots(ids, inserts, bos_id):
    """ids with slots inserted, and {kind: mask}. inserts are (at, kind, tokens), at being a position
    in the original ids; inserts at the same position keep their order."""
    out, masks, start = [], {}, 0
    for at, kind, tokens in sorted(inserts, key=lambda insert: insert[0]):
        masks.setdefault(kind, [False] * len(out))
        for mask in masks.values():
            mask += [False] * (at - start)
        out += ids[start:at]
        for k, mask in masks.items():
            mask += [k == kind] * tokens
        out += [bos_id] * tokens
        start = at
    for mask in masks.values():
        mask += [False] * (len(ids) - start)
    return out + ids[start:], masks


def pack_media_rows(docs, row_len, bos_id, kinds=("image", "audio")):
    """Pack docs into rows of exactly row_len ids, with each media item's slots inserted.

    Documents are never split; one that does not fit starts the next row, and one too long for a
    whole row is cut after its media. Slots and padding hold bos_id, which the hooks make inert.
    """
    row = _empty_row(kinds)
    for doc in docs:
        inserts = [(at, kind, tokens) for kind, _, tokens, at in doc["media"]]
        ids, masks = with_media_slots(doc["ids"], inserts, bos_id)
        train, _ = with_media_slots(doc["train"], inserts, False)
        if doc["media"]:
            last = max(i for mask in masks.values() for i, m in enumerate(mask) if m)
            assert last < row_len - 1, f"row_len {row_len} has no room after the media slots, which end at {last}"
        ids, train = ids[:row_len], train[:row_len]
        if len(row["ids"]) + len(ids) > row_len:
            yield _pad(row, row_len, bos_id)
            row = _empty_row(kinds)
        for kind in kinds:
            row["masks"][kind] += masks.get(kind, [False] * len(ids))[:row_len]
        row["ids"] += ids
        row["train"] += [bool(t) for t in train]
        for kind, index, _, _ in doc["media"]:
            row["media"][kind].append(index)
    if row["ids"]:
        yield _pad(row, row_len, bos_id)


def _empty_row(kinds):
    return {"ids": [], "train": [], "masks": {kind: [] for kind in kinds}, "media": {kind: [] for kind in kinds}}


def _pad(row, row_len, bos_id):
    missing = row_len - len(row["ids"])
    row["ids"] += [bos_id] * missing
    row["train"] += [False] * missing
    for mask in row["masks"].values():
        mask += [False] * missing
    return row


def to_media_batch(rows, device):
    """Rows from pack_media_rows -> (idx, targets, {kind: mask}, {kind: [indices]}); untrained targets are -1."""
    ids = torch.tensor([row["ids"] for row in rows], device=device)
    train = torch.tensor([row["train"] for row in rows], device=device)
    targets = torch.where(train[:, 1:], ids[:, 1:], -1)
    kinds = rows[0]["masks"]
    masks = {kind: torch.tensor([row["masks"][kind] for row in rows], device=device)[:, :-1] for kind in kinds}
    media = {kind: [i for row in rows for i in row["media"][kind]] for kind in kinds}
    return ids[:, :-1], targets, masks, media


class AudioStore:
    """Every clip written by scripts/audio_features.py in one or more folders, memory-mapped.

    The last file of each folder is held out, so every source is in the evaluation.
    texts[i] is clip i's list of {"user", "assistant"} turns.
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
                with open(path.replace("feats_", "clips_").replace(".npy", ".json")) as f:
                    clips = json.load(f)
                assert clips[-1]["start"] + clips[-1]["frames"] == len(feats), f"{path}: {len(feats)} frames, but its clips end at {clips[-1]['start'] + clips[-1]['frames']}"
                first = len(self.where)
                self.where += [(len(self.feats), clip["start"], clip["frames"]) for clip in clips]
                (self.val if n == len(shards) - 1 else self.train).extend(range(first, len(self.where)))
                self.feats.append(feats)
                self.texts += [clip["turns"] for clip in clips]
                # by the dataset's answer only: the prompt was picked at random when the clip was extracted
                self.ids += [example_id(infos[-1]["dataset"], "\n".join(t["assistant"] for t in clip["turns"])) for clip in clips]
        shapes = {(info["audio_dim"], info["stack"]) for info in infos}
        assert len(shapes) == 1, f"audio feature folders disagree on (audio_dim, stack): {shapes}"
        (self.audio_dim, self.stack), = shapes
        self._silence = torch.from_numpy(np.load(os.path.join(folders[0], "silence.npy")))

    def tokens(self, i):
        return self.where[i][2] // self.stack

    def gather(self, clips, device):
        """(every clip's frames joined, [frames per clip]) for the clip indices, in that order."""
        parts = [self.feats[shard][start:start + frames] for shard, start, frames in (self.where[i] for i in clips)]
        if not parts:
            return torch.zeros(0, self.audio_dim, device=device), []
        return torch.from_numpy(np.concatenate(parts)).to(device), [len(p) for p in parts]

    def silence(self, lengths, device):
        """What the encoder makes of silence, cut to each clip's length: the "no information" input."""
        return torch.cat([self._silence[:n] for n in lengths]).to(device)


def shuffle_within_clips(frames, lengths, stack, seed=0):
    """Reorder each clip's tokens in time, keeping every token inside its own clip. Loss with this
    minus loss with the real order is how much the model uses the order of sounds."""
    generator = torch.Generator().manual_seed(seed)
    tokens = frames.view(-1, stack, frames.shape[-1])
    order, start = [], 0
    for n in lengths:
        order.append(start + torch.randperm(n // stack, generator=generator))
        start += n // stack
    return tokens[torch.cat(order).to(frames.device)].reshape(frames.shape)


# --- text and sound helpers ---


def sentence(capitals):
    """LibriSpeech's ALL-CAPS, unpunctuated transcripts as a plain sentence an assistant would write."""
    text = re.sub(r"\bi\b", "I", capitals.lower().strip())
    return text[:1].upper() + text[1:] + "."


def words(text):
    return re.sub(r"[^a-z0-9' ]", " ", text.lower()).split()


def word_error_rate(reference, hypothesis):
    """(substitutions + deletions + insertions) / words in the reference, ignoring case and punctuation."""
    ref, hyp = words(reference), words(hypothesis)
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        previous, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (r != h))
    return row[-1] / max(1, len(ref))


def decode_audio(source):
    """An audio file (wav, flac, mp3, m4a, webm...) as 16 kHz mono float32, through ffmpeg.

    source is a path or the file's bytes. Pass a path when there is one: an .m4a keeps its index at
    the end, so ffmpeg cannot read it through a pipe.
    """
    piped = isinstance(source, (bytes, bytearray))
    result = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0" if piped else os.fspath(source),
                             "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1"],
                            input=source if piped else None, capture_output=True, check=False)  # the returncode is checked below, with ffmpeg's message
    if result.returncode != 0 or not result.stdout:
        what = f"{len(source)} bytes" if piped else os.fspath(source)
        raise ValueError(f"ffmpeg could not read the audio ({what}): {result.stderr.decode(errors='replace').strip()[-300:]}")
    return np.frombuffer(result.stdout, np.float32)


class WhisperFrames:
    """The frozen encoder: 16 kHz samples in, (frames, audio_dim) float16 at 25 frames a second out,
    cut to the clip's real length and rounded up to a whole token."""

    def __init__(self, name, device, stack):
        from transformers import (  # the base environment lacks transformers
            WhisperFeatureExtractor,
            WhisperModel,
        )
        self.device, self.stack = device, stack
        self.extractor = WhisperFeatureExtractor.from_pretrained(name)
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.encoder = WhisperModel.from_pretrained(name, torch_dtype=dtype).get_encoder().to(device).eval()
        self.audio_dim = self.encoder.config.d_model

    def frames_for(self, samples):
        seconds = len(samples) / SAMPLE_RATE
        frames = min(MAX_SECONDS * FRAMES_PER_SECOND, max(1, int(np.ceil(seconds * FRAMES_PER_SECOND))))
        return -(-frames // self.stack) * self.stack

    @torch.no_grad()
    def __call__(self, clips):
        """A list of sample arrays (each at most 30 s) -> a list of frame arrays."""
        for samples in clips:
            assert len(samples) <= MAX_SECONDS * SAMPLE_RATE, f"a {len(samples) / SAMPLE_RATE:.1f} s clip is longer than Whisper's {MAX_SECONDS} s window"
        inputs = self.extractor(clips, sampling_rate=SAMPLE_RATE, return_tensors="pt")["input_features"]
        hidden = self.encoder(inputs.to(self.device, self.encoder.dtype)).last_hidden_state  # (clips, 1500, dim)
        pooled = hidden.view(len(clips), -1, 2, hidden.shape[-1]).mean(2).half().cpu().numpy()
        return [pooled[i, :self.frames_for(samples)] for i, samples in enumerate(clips)]


_TRAIN_LINE = re.compile(r"^step (\d+) \| loss ([\d.]+) \|")
_EVAL_LINE = re.compile(r"^step (\d+) \| held-out text loss ([\d.]+)")


def _number_after(label, line):
    found = re.search(label + r" ([\d.]+)", line)
    return float(found.group(1)) if found else None


def read_run_log(text):
    """audio_train's printout (and audio_eval's WER line) as curves: what plot_runs draws."""
    run = {"train": [], "eval": [], "wer": None}
    for line in text.splitlines():  # sample answers are indented, so a "step" inside one never starts a line
        if found := _TRAIN_LINE.match(line):
            run["train"].append((int(found.group(1)), float(found.group(2))))
        elif found := _EVAL_LINE.match(line):
            run["eval"].append({
                "step": int(found.group(1)), "text": float(found.group(2)),
                "image": _number_after("held-out image loss", line),
                "audio": _number_after("audio loss real", line), "silence": _number_after("silence", line),
            })
        elif line.startswith("WER ") and (found := re.match(r"WER ([\d.]+)%", line)):
            run["wer"] = float(found.group(1))
    return run
