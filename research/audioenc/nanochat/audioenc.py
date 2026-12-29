# Wesley wrote this
"""Our own audio encoder, trained from scratch (arm C of "Audio in" in wesley/TODO.md).

Whisper hears the words and drops the tone, so this encoder is not taught words at all at first:
  stage 1, an audio-spectrogram ViT learns by filling in hidden patches of the spectrogram (AudioMAE,
           arXiv 2207.06405): to fill in a dog's bark, a laugh or a chord it has to model the sound
           itself, so tone, music and noise survive;
  stage 2, the same encoder learns to put a clip and its caption at the same place, with SigLIP's
           sigmoid loss and a small copy of Wesley's GPT as the text tower (CLAP, arXiv 2211.06687),
           exactly as research/siglip does for images.

A clip is 10.24 s of 16 kHz sound -> a 128 x 1024 log-mel spectrogram (128 pitch bands, 100 frames a
second) -> 8 x 64 patches of 16 x 16. Averaging each time column's 8 patches gives 64 vectors per 10.24 s,
6.25 a second: EncoderFrames writes those in Whisper's frame format, so research/audio's ears attach to
this encoder unchanged.

Clips stream from Hugging Face (parquet row groups or webdataset tars) and are never stored on disk.
"""
import functools
import hashlib
import io
import json
import math
import os
import random
import re
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from nanochat.audio import SAMPLE_RATE, decode_audio
from nanochat.siglip import ViTBlock, open_hub_file, read_tar, sigmoid_loss, text_tower
from nanochat.vision import example_id
from torch import nn
from torch.utils.checkpoint import checkpoint

from nanochat.common import COMPUTE_DTYPE
from nanochat.gpt import Linear, norm

N_FFT, HOP, N_MELS = 400, 160, 128  # Whisper's 25 ms window and 10 ms hop, with AudioMAE's 128 bands
FRAMES, PATCH = 1024, 16  # AudioMAE's 10.24 s input: an 8 x 64 grid of 16 x 16 patches
CLIP_SAMPLES = FRAMES * HOP
GRID_F, GRID_T = N_MELS // PATCH, FRAMES // PATCH
FRAMES_PER_SECOND = GRID_T * SAMPLE_RATE / CLIP_SAMPLES  # 6.25 time columns a second


# --- sound -> spectrogram ---


def mel_filters(device):
    """(128, 201) triangular filters on the mel scale (HTK formula), mapping an STFT's power to 128 pitch bands."""
    mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    edges = hz(np.linspace(mel(0), mel(SAMPLE_RATE / 2), N_MELS + 2))
    bins = np.linspace(0, SAMPLE_RATE / 2, N_FFT // 2 + 1)
    rising = (bins[None] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    falling = (edges[2:, None] - bins[None]) / (edges[2:] - edges[1:-1])[:, None]
    return torch.tensor(np.maximum(0, np.minimum(rising, falling)), dtype=torch.float32, device=device)


def log_mel(samples):
    """(n, CLIP_SAMPLES) float -> (n, 128, 1024), normalised the way Whisper does: log10, floor at 8 below the
    clip's loudest point, then (x + 4) / 4, so values sit near [-1, 1] whatever the recording level."""
    spec = torch.stft(samples.float(), N_FFT, HOP, window=torch.hann_window(N_FFT, device=samples.device), return_complex=True)
    power = spec[..., :FRAMES].abs() ** 2  # center=True gives one frame more than 1024; Whisper drops it too
    x = torch.log10((mel_filters(samples.device) @ power).clamp(min=1e-10))
    x = torch.maximum(x, x.amax(dim=(1, 2), keepdim=True) - 8)
    return (x + 4) / 4


def clip_window(samples):
    """A clip as exactly CLIP_SAMPLES: shorter ones padded with silence."""
    # shortcut: a longer clip keeps only its first 10.24 s (a 30 s LibriSpeech line loses its end); random or
    # several windows would show more sound per download, but then one clip is several examples to track
    out = np.zeros(CLIP_SAMPLES, np.float32)
    out[:min(len(samples), CLIP_SAMPLES)] = samples[:CLIP_SAMPLES]
    return out


def patchify(mel):
    """(n, 128, 1024) -> (n, 512, 256): the 8 x 64 grid row by row (pitch band rows, time columns)."""
    n = len(mel)
    return mel.reshape(n, GRID_F, PATCH, GRID_T, PATCH).permute(0, 1, 3, 2, 4).reshape(n, GRID_F * GRID_T, PATCH * PATCH)


def init_blocks(blocks, width):
    s = 3 ** 0.5 * width ** -0.5  # as siglip's ImageTower (and gpt.py): uniform inputs, zero outputs, so each block starts as identity
    for block in blocks:
        nn.init.uniform_(block.qkv.weight, -s, s)
        nn.init.uniform_(block.fc.weight, -s * 0.4, s * 0.4)
        nn.init.zeros_(block.proj.weight)
        nn.init.zeros_(block.out.weight)


class AudioEncoder(nn.Module):
    """The spectrogram ViT: siglip's ViT-S/16 blocks over 512 spectrogram patches, learned positions, no CLS token."""

    def __init__(self, depth=12, width=384, heads=6):
        super().__init__()
        self.width = width
        self.patch_embed = Linear(PATCH * PATCH, width, bias=False)
        self.pos = nn.Parameter(torch.randn(1, GRID_F * GRID_T, width) * 0.02)
        self.blocks = nn.ModuleList([ViTBlock(width, heads) for _ in range(depth)])
        self.checkpointing = False  # recompute each block in backward: a full 512-patch batch of 256 otherwise outgrows 12 GB
        init_blocks(self.blocks, width)

    def patch_features(self, mel, keep=None):
        """(n, 128, 1024) -> (n, 512, width), or only the patches at the (n, k) indices `keep` (MAE's visible ones)."""
        x = self.patch_embed(patchify(mel).to(COMPUTE_DTYPE)) + self.pos.to(COMPUTE_DTYPE)
        if keep is not None:
            x = x.gather(1, keep.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        for block in self.blocks:
            x = checkpoint(block, x, use_reentrant=False) if self.checkpointing and self.training else block(x)
        return norm(x)

    def time_features(self, mel):
        """(n, 64, width): each time column's 8 pitch patches averaged, the vectors the d12's ears read."""
        return self.patch_features(mel).view(len(mel), GRID_F, GRID_T, self.width).mean(1)


def random_keep(n, patches, mask_ratio, generator=None):
    """(n, k) indices of the patches each clip shows the encoder, a fresh random pick per clip."""
    k = round(patches * (1 - mask_ratio))
    return torch.rand(n, patches, generator=generator).argsort(dim=1)[:, :k]


class MAE(nn.Module):
    """Stage 1: hide 80% of the patches, encode the rest, and a small decoder guesses the hidden ones."""

    def __init__(self, depth=12, width=384, heads=6, decoder_depth=4, decoder_width=256, mask_ratio=0.8):
        super().__init__()
        self.config = {"depth": depth, "width": width, "heads": heads, "decoder_depth": decoder_depth, "decoder_width": decoder_width, "mask_ratio": mask_ratio}
        self.mask_ratio = mask_ratio
        self.encoder = AudioEncoder(depth, width, heads)
        self.decoder_embed = Linear(width, decoder_width, bias=False)
        self.mask_token = nn.Parameter(torch.randn(1, 1, decoder_width) * 0.02)
        self.decoder_pos = nn.Parameter(torch.randn(1, GRID_F * GRID_T, decoder_width) * 0.02)
        self.decoder = nn.ModuleList([ViTBlock(decoder_width, max(1, decoder_width // 64)) for _ in range(decoder_depth)])
        self.predict = Linear(decoder_width, PATCH * PATCH, bias=False)
        init_blocks(self.decoder, decoder_width)

    def forward(self, mel, generator=None):
        """Mean squared error on the hidden patches only, each target patch normalised to mean 0, variance 1
        (MAE's norm_pix_loss: otherwise loud patches dominate and quiet detail is never learned)."""
        n, dtype = len(mel), COMPUTE_DTYPE
        target = patchify(mel).float()
        target = (target - target.mean(-1, keepdim=True)) / (target.var(-1, keepdim=True) + 1e-6).sqrt()
        keep = random_keep(n, target.shape[1], self.mask_ratio, generator).to(mel.device)
        visible = self.decoder_embed(self.encoder.patch_features(mel, keep))
        x = torch.scatter(self.mask_token.to(dtype).expand(n, target.shape[1], -1), 1, keep.unsqueeze(-1).expand(-1, -1, visible.shape[-1]), visible)
        x = x + self.decoder_pos.to(dtype)
        for block in self.decoder:
            x = checkpoint(block, x, use_reentrant=False) if self.encoder.checkpointing and self.training else block(x)
        hidden = torch.ones(n, target.shape[1], dtype=torch.bool, device=mel.device).scatter(1, keep, False)
        return ((self.predict(norm(x)).float() - target) ** 2).mean(-1)[hidden].mean()


class CLAP(nn.Module):
    """Stage 2: the audio twin of nanochat/siglip.py's SigLIP, with the spectrogram ViT as the audio tower."""

    def __init__(self, vocab_size, depth=12, width=384, heads=6, text_depth=6, text_width=384, embed_dim=384, max_tokens=64):
        super().__init__()
        self.config = {"vocab_size": vocab_size, "depth": depth, "width": width, "heads": heads, "text_depth": text_depth, "text_width": text_width,
                       "embed_dim": embed_dim, "max_tokens": max_tokens}
        self.audio = AudioEncoder(depth, width, heads)
        self.audio_head = Linear(width, embed_dim, bias=False)
        self.text = text_tower(vocab_size, text_depth, text_width, max_tokens)
        self.text_head = Linear(text_width, embed_dim, bias=False)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(10.0)))  # SigLIP's start: t = 10, b = -10
        self.bias = nn.Parameter(torch.tensor(-10.0))

    def embed_audio(self, mel):
        return self.audio_head(self.audio.patch_features(mel).mean(dim=1))

    def embed_texts(self, ids, lengths):
        """The hidden state at each caption's last real token, which (causal) has read the whole caption."""
        hidden = self.text(ids)
        return self.text_head(hidden[torch.arange(len(ids), device=ids.device), lengths - 1])

    def forward(self, mel, ids, lengths):
        return sigmoid_loss(self.embed_audio(mel), self.embed_texts(ids, lengths), self.log_temperature, self.bias)


def load_audio_encoder(folder, device):
    """The frozen spectrogram ViT of an audioenc_train checkpoint, from either stage."""
    saved = torch.load(os.path.join(folder, "encoder.pt"), map_location=device)
    model = (MAE if saved["kind"] == "mae" else CLAP)(**saved["config"])
    model.load_state_dict(saved["model"])
    encoder = model.encoder if saved["kind"] == "mae" else model.audio
    return encoder.to(device).eval().requires_grad_(False)


class EncoderFrames:
    """research/audio's WhisperFrames, with our encoder: 16 kHz samples in, (frames, width) float16 at 6.25
    frames a second out, cut to the clip's real length and rounded up to a whole token. A clip longer than
    10.24 s is read in back-to-back windows (each window sees only itself)."""

    def __init__(self, folder, device, stack):
        self.device, self.stack = device, stack
        self.encoder = load_audio_encoder(folder, device)
        self.audio_dim = self.encoder.width

    def frames_for(self, samples):
        frames = max(1, math.ceil(len(samples) / SAMPLE_RATE * FRAMES_PER_SECOND))
        return -(-frames // self.stack) * self.stack

    @torch.no_grad()
    def __call__(self, clips):
        """A list of sample arrays -> a list of frame arrays."""
        counts = [self.frames_for(s) for s in clips]
        windows = [math.ceil(n / GRID_T) for n in counts]
        cut = [clip_window(s[w * CLIP_SAMPLES:]) for s, n in zip(clips, windows) for w in range(n)]
        mel = log_mel(torch.from_numpy(np.stack(cut)).to(self.device))
        feats = torch.cat([self.encoder.time_features(mel[i:i + 32]) for i in range(0, len(mel), 32)]).float().cpu().numpy()
        out, at = [], 0
        for n, w in zip(counts, windows):
            out.append(feats[at:at + w].reshape(w * GRID_T, -1)[:n].astype(np.float16))
            at += w
        return out


# --- data: clips streamed from the hub, never written to disk ---

AUDIO_EXTENSIONS = ("flac", "wav", "mp3", "ogg")


def first_caption(text):
    """Clotho's rows (CLAPv2 mirror) hold all five captions joined by '. '; keep the first, so a clip trains with one."""
    head, dot, _ = text.partition(". ")
    return head + dot.strip()


CAPTION_FIX = {"CLAPv2/Clotho": first_caption}


def _parquet_clips(f, seen_or_given):
    """(key, audio bytes, text) per row, a row group at a time; a group whose rows are all spoken for is never downloaded."""
    parquet = pq.ParquetFile(f)
    names = parquet.schema_arrow.names
    text_column = next((c for c in ("text", "caption") if c in names), None)
    n = 0
    for group in range(parquet.num_row_groups):
        size = parquet.metadata.row_group(group).num_rows
        keys = [str(i) for i in range(n, n + size)]
        n += size
        if all(seen_or_given(key) for key in keys):
            continue
        rows = parquet.read_row_group(group, columns=["audio", *([text_column] if text_column else [])]).to_pylist()
        for key, row in zip(keys, rows):
            yield key, row["audio"]["bytes"], row.get(text_column) or ""


def _tar_clips(f):
    for key, sample in read_tar(f):
        audio = next((sample[e] for e in AUDIO_EXTENSIONS if e in sample), None)
        text = json.loads(sample["json"]).get("text", "") if "json" in sample else ""
        if audio is not None:
            yield key, audio, text


def _spoken_for(repo, name, seen, given, key):
    clip_id = example_id(repo, f"{name}/{key}")
    return clip_id in seen or clip_id in given


def stream_clips(shards, open_shard, seen, tries=5, wait=30):
    """(id, audio bytes, text) for every clip of shards ((repo, file name) each) not in seen. A dropped connection
    reopens the shard and carries on after the last clip it gave, so nothing is given twice."""
    for repo, name in shards:
        given = set()
        spoken_for = functools.partial(_spoken_for, repo, name, seen, given)
        for attempt in range(1, tries + 1):
            try:
                with open_shard(repo, name) as f:
                    clips = _tar_clips(f) if name.endswith(".tar") else _parquet_clips(f, spoken_for)
                    for key, audio, text in clips:
                        i = example_id(repo, f"{name}/{key}")
                        if i in seen or i in given:
                            continue
                        given.add(i)
                        text = " ".join(text) if isinstance(text, list) else text
                        yield i, audio, CAPTION_FIX.get(repo, str.strip)(text.strip())
                break
            except Exception as error:  # as siglip's stream_pairs: network drops come as OSError, fsspec, pyarrow or tarfile errors
                if attempt == tries:
                    raise RuntimeError(f"{repo}/{name}: reading failed {tries} times, last with {error!r}") from error
                print(f"{repo}/{name}: {error!r}, reopening ({attempt}/{tries})", flush=True)
                time.sleep(wait)


class RangedFile(io.RawIOBase):
    """A hub file read through plain HTTP range requests, seekable, so pyarrow can read one row group at a time.
    Each read is one request: measured on the home PC (2026-12-28) urllib's range requests ran 3.0 MB/s where
    HfFileSystem managed 0.8 MB/s on the same line at the same moment. The first request fetches the last
    64 KB, which holds the footer pyarrow reads first, and tells the file's size."""

    TAIL = 1 << 16

    def __init__(self, url, urlopen=None):
        import urllib.request
        self.url, self.urlopen, self.pos = url, urlopen or urllib.request.urlopen, 0
        self.tail, content_range = self._get(f"bytes=-{self.TAIL}")
        self.size = int(content_range.rpartition("/")[2])
        self.tail_start = self.size - len(self.tail)

    def _get(self, byte_range):
        import urllib.request
        with self.urlopen(urllib.request.Request(self.url, headers={"Range": byte_range}), timeout=60) as response:
            return response.read(), response.headers["Content-Range"]

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + offset
        return self.pos

    def readinto(self, buffer):
        end = min(self.size, self.pos + len(buffer))
        if end <= self.pos:
            return 0
        if self.pos >= self.tail_start:
            data = self.tail[self.pos - self.tail_start:end - self.tail_start]
        else:
            data, _ = self._get(f"bytes={self.pos}-{end - 1}")
            assert len(data) == end - self.pos, f"{self.url}: asked for {end - self.pos} bytes at {self.pos}, got {len(data)}"
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def open_hub(repo, name):
    """A tar as one plain HTTP stream (siglip's open_hub_file); a parquet file as a RangedFile."""
    if name.endswith(".tar"):
        return open_hub_file(repo, name)
    return RangedFile(f"https://huggingface.co/datasets/{repo}/resolve/main/{name}")


def decoded(clip):
    """(id, 10.24 s of float16 samples, text), or nothing for a file ffmpeg cannot read (never shown, so never recorded)."""
    clip_id, audio, text = clip
    try:
        return clip_id, clip_window(decode_audio(audio)).astype(np.float16), text
    except ValueError:
        return None


class ClipStream(torch.utils.data.IterableDataset):
    """Clips decoded in DataLoader worker processes. Each worker reads its own shards, so no clip reaches two
    workers; a buffer mixes neighbouring clips, since a batch comes from one worker. text_only drops clips with
    no caption (stage 2)."""

    def __init__(self, shards, open_shard, seen, buffer=500, seed=0, text_only=False):
        super().__init__()
        self.shards, self.open_shard, self.seen, self.buffer, self.seed, self.text_only = shards, open_shard, seen, buffer, seed, text_only

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        rng = random.Random(self.seed * 1000 + worker)
        held = []
        for clip in stream_clips(self.shards[worker::workers], self.open_shard, self.seen):
            if self.text_only and not clip[2]:
                continue
            if (item := decoded(clip)) is not None:
                held.append(item)
            if len(held) >= self.buffer:
                yield held.pop(rng.randrange(len(held)))
        rng.shuffle(held)
        yield from held


def take_clips(shards, open_shard, n, text_only=False):
    """The first n decodable clips of shards, in order, one per distinct recording: a fixed held-out slice
    (AudioCaps-style mirrors repeat a clip once per caption)."""
    out, sounds = [], set()
    for clip in stream_clips(shards, open_shard, set()):
        digest = hashlib.sha1(clip[1]).digest()
        if digest in sounds or (text_only and not clip[2]) or (item := decoded(clip)) is None:
            continue
        sounds.add(digest)
        out.append(item)
        if len(out) == n:
            break
    return out


def hub_files(repo, prefix, suffix):
    """Every file under prefix in a hub dataset, sorted."""
    from huggingface_hub import HfApi
    return sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith(prefix) and f.endswith(suffix))


ESC50 = "ashraq/esc50"  # 2,000 five-second clips in 50 classes and 5 folds; CC BY-NC 3.0, evaluation only


def esc50(open_shard):
    """(samples (2000, CLIP_SAMPLES) float16, labels, folds, class names) of ESC-50, every clip."""
    samples, labels, folds, names = [], [], [], {}
    for name in hub_files(ESC50, "data/", ".parquet"):
        with open_shard(ESC50, name) as f:
            for row in pq.read_table(f, columns=["audio", "target", "category", "fold"]).to_pylist():
                samples.append(clip_window(decode_audio(row["audio"]["bytes"])).astype(np.float16))
                labels.append(row["target"])
                folds.append(row["fold"])
                names[row["target"]] = row["category"].replace("_", " ")
    return np.stack(samples), labels, folds, [names[i] for i in range(len(names))]


# --- measuring ---


def knn_accuracy(embeddings, labels, folds, k=10):
    """Leave-one-fold-out k-nearest-neighbour accuracy (cosine): no training, so it reads what the frozen
    vectors already separate. Ties go to the smaller label."""
    e = F.normalize(embeddings.float(), dim=-1)
    folds, labels = torch.tensor(folds, device=e.device), torch.tensor(labels, device=e.device)
    sims = (e @ e.T).masked_fill(folds[:, None] == folds[None], float("-inf"))
    guess = labels[sims.topk(k, dim=1).indices].mode(dim=1).values
    return (guess == labels).float().mean().item()


_TRAIN_LINE = re.compile(r"step (\d+) \| loss ([\d.]+) \|")
_MAE_LINE = re.compile(r"step (\d+) \| held-out MAE loss ([\d.]+) \| ESC-50 kNN ([\d.]+)")
_CLAP_LINE = re.compile(r"step (\d+) \| retrieval on \d+: audio->text R@1 ([\d.]+) R@5 ([\d.]+), "
                        r"text->audio R@1 ([\d.]+) R@5 ([\d.]+) \| zero-shot ESC-50 ([\d.]+) \| ESC-50 kNN ([\d.]+)")


def read_audioenc_log(text):
    """audioenc_train's printout as curves: training loss per logged step, and each held-out evaluation of either stage."""
    run = {"train": [], "mae": [], "clap": []}
    for line in text.splitlines():
        if found := _TRAIN_LINE.match(line):
            run["train"].append((int(found.group(1)), float(found.group(2))))
        elif found := _MAE_LINE.match(line):
            run["mae"].append({"step": int(found.group(1)), "mae": float(found.group(2)), "knn": float(found.group(3))})
        elif found := _CLAP_LINE.match(line):
            scores = [float(g) for g in found.groups()[1:]]
            run["clap"].append({"step": int(found.group(1)), **dict(zip(("a2t_r1", "a2t_r5", "t2a_r1", "t2a_r5", "zero_shot", "knn"), scores))})
    return run
