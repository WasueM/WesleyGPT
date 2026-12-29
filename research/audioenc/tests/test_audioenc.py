# Wesley wrote this
# Run through the overlay, stacked on vision, audio and siglip, whose helpers audioenc.py reuses:
#     python -m research.run vision+audio+siglip+audioenc pytest -q <absolute path to this folder>
import io
import json
import tarfile
import wave

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from nanochat.audio import AudioProjector
from nanochat.audioenc import (
    CLAP,
    CLIP_SAMPLES,
    MAE,
    AudioEncoder,
    EncoderFrames,
    RangedFile,
    clip_window,
    first_caption,
    knn_accuracy,
    load_audio_encoder,
    log_mel,
    random_keep,
    read_audioenc_log,
    stream_clips,
)
from nanochat.siglip import text_batch
from nanochat.vision import example_id

from nanochat import flash_attention

SR = 16_000


@pytest.fixture(autouse=True)
def cpu_attention(monkeypatch):
    # these tensors live on the CPU, but on a CUDA machine nanochat picks Flash Attention 3, which has no CPU kernel
    monkeypatch.setattr(flash_attention, "USE_FA3", False)


def tone(hz, seconds=CLIP_SAMPLES / SR):
    return np.sin(2 * np.pi * hz * np.arange(int(seconds * SR)) / SR).astype(np.float32)


def test_a_clip_becomes_a_128_by_1024_log_mel_and_silence_stays_finite():
    mel = log_mel(torch.from_numpy(np.stack([tone(440), np.zeros(CLIP_SAMPLES, np.float32)])))
    assert mel.shape == (2, 128, 1024) and torch.isfinite(mel).all()
    low, high = log_mel(torch.from_numpy(np.stack([tone(200), tone(4000)])))
    assert low[:, 100:900].mean(1).argmax() < high[:, 100:900].mean(1).argmax()  # the loudest mel band sits higher for the higher tone


def test_short_clips_are_padded_and_long_ones_cut_to_one_window():
    assert len(clip_window(np.ones(100, np.float32))) == CLIP_SAMPLES
    assert clip_window(np.ones(100, np.float32))[100:].max() == 0
    assert len(clip_window(np.ones(3 * CLIP_SAMPLES, np.float32))) == CLIP_SAMPLES


def test_the_patch_grid_is_8_by_64_and_time_features_average_over_frequency():
    encoder = AudioEncoder(depth=1, width=32, heads=2)
    mel = log_mel(torch.from_numpy(np.stack([tone(440), tone(880)])))
    patches = encoder.patch_features(mel)
    assert patches.shape == (2, 512, 32)
    assert torch.allclose(encoder.time_features(mel), patches.view(2, 8, 64, 32).mean(1), atol=1e-6)


def test_random_keep_keeps_a_fifth_and_differs_between_clips():
    keep = random_keep(3, 512, 0.8, torch.Generator().manual_seed(0))
    assert keep.shape == (3, 102) and all(len(set(row.tolist())) == 102 for row in keep)
    assert not torch.equal(keep[0].sort().values, keep[1].sort().values)


def test_training_a_toy_mae_lowers_its_loss():
    torch.manual_seed(0)
    model = MAE(depth=1, width=32, heads=2, decoder_depth=1, decoder_width=32)
    mel = log_mel(torch.from_numpy(np.stack([tone(hz) for hz in (300, 600, 1200, 2400)])))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = model(mel, torch.Generator().manual_seed(0)).item()
    for step in range(40):
        loss = model(mel, torch.Generator().manual_seed(step))
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    assert loss.item() < 0.7 * first


def test_training_a_toy_clap_lowers_its_loss():
    torch.manual_seed(0)
    model = CLAP(vocab_size=128, depth=1, width=32, heads=2, text_depth=1, text_width=64, embed_dim=32, max_tokens=8)
    mel = log_mel(torch.from_numpy(np.stack([tone(hz) for hz in (300, 600, 1200, 2400)])))
    ids, lengths = text_batch([[1, 5, 6], [1, 7], [1, 8, 9, 10], [1, 11]], 8, pad_id=0, device="cpu")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = model(mel, ids, lengths).item()
    for _ in range(30):
        loss = model(mel, ids, lengths)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    assert loss.item() < 0.5 * first


def test_stage_2_starts_from_stage_1s_encoder_and_both_load_frozen(tmp_path):
    torch.manual_seed(0)
    mae = MAE(depth=1, width=32, heads=2, decoder_depth=1, decoder_width=32)
    (tmp_path / "mae").mkdir()
    torch.save({"model": mae.state_dict(), "config": mae.config, "kind": "mae", "step": 0}, tmp_path / "mae" / "encoder.pt")
    clap = CLAP(vocab_size=128, depth=1, width=32, heads=2, text_depth=1, text_width=64, embed_dim=32, max_tokens=8)
    clap.audio.load_state_dict(load_audio_encoder(str(tmp_path / "mae"), "cpu").state_dict())
    (tmp_path / "clap").mkdir()
    torch.save({"model": clap.state_dict(), "config": clap.config, "kind": "clap", "step": 0}, tmp_path / "clap" / "encoder.pt")
    mel = log_mel(torch.from_numpy(tone(440)[None]))
    for folder in ("mae", "clap"):
        encoder = load_audio_encoder(str(tmp_path / folder), "cpu")
        assert not any(p.requires_grad for p in encoder.parameters())
        assert torch.equal(encoder.patch_features(mel), mae.encoder.patch_features(mel))


def flac(samples):
    """A wav, which ffmpeg reads like the hub's flac files."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((samples * 3000).astype(np.int16).tobytes())
    return buffer.getvalue()


def write_parquet(path, texts, seconds=1):
    noise = np.random.default_rng(0).uniform(-0.5, 0.5, (len(texts), seconds * SR)).astype(np.float32)  # noise does not compress, so the file is big
    table = pa.table({"audio": [{"bytes": flac(noise[i]), "path": f"{i}.wav"} for i in range(len(texts))], "text": texts})
    pq.write_table(table, path, row_group_size=2)


def write_tar(path, keys):
    with tarfile.open(path, "w") as tar:
        for key in keys:
            for ext, data in (("flac", flac(tone(500, 1))), ("json", json.dumps({"text": [f"caption {key}", "more"]}).encode())):
                info = tarfile.TarInfo(f"mnt/split/{key}.{ext}")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))


def test_the_stream_reads_parquet_and_tar_shards_and_skips_what_the_ledger_saw(tmp_path):
    write_parquet(tmp_path / "a.parquet", ["zero", "one", "two"])
    write_tar(tmp_path / "b.tar", ["000", "001"])
    seen = {example_id("repo", "a.parquet/1"), example_id("repo", "b.tar/mnt/split/001")}
    clips = list(stream_clips([("repo", "a.parquet"), ("repo", "b.tar")], lambda repo, name: (tmp_path / name).open("rb"), seen))
    assert [text for _, _, text in clips] == ["zero", "two", "caption 000 more"]
    assert all(audio[:4] == b"RIFF" for _, audio, _ in clips)
    assert len({clip_id for clip_id, _, _ in clips}) == 3


def test_a_dropped_connection_carries_on_without_repeating(tmp_path):
    write_tar(tmp_path / "b.tar", ["000", "001", "002"])
    opened = []

    class DropsAfter(io.BytesIO):
        def read(self, n=-1):
            if self.tell() > 40_000:
                raise ConnectionResetError("the network dropped")
            return super().read(n)

    def flaky_open(repo, name):
        opened.append(name)
        data = (tmp_path / name).read_bytes()
        return DropsAfter(data) if len(opened) == 1 else io.BytesIO(data)

    clips = list(stream_clips([("repo", "b.tar")], flaky_open, set(), wait=0))
    assert [text for _, _, text in clips] == ["caption 000 more", "caption 001 more", "caption 002 more"] and len(opened) == 2


def test_clothos_five_joined_captions_give_the_first():
    assert first_caption("Water runs loudly. A stream bubbles softly. Rain falls") == "Water runs loudly."
    assert first_caption("One caption only") == "One caption only"


def test_knn_accuracy_is_perfect_on_separated_clusters():
    torch.manual_seed(0)
    centres = torch.randn(4, 16) * 10
    labels = [i % 4 for i in range(40)]
    points = centres[labels] + torch.randn(40, 16)
    folds = [i % 5 for i in range(40)]
    assert knn_accuracy(points, labels, folds, k=5) == 1.0
    assert knn_accuracy(torch.randn(40, 16), labels, folds, k=5) < 0.6


def test_encoder_frames_come_6_25_a_second_whole_tokens_and_feed_the_audio_projector(tmp_path):
    torch.manual_seed(0)
    mae = MAE(depth=1, width=32, heads=2, decoder_depth=1, decoder_width=32)
    torch.save({"model": mae.state_dict(), "config": mae.config, "kind": "mae", "step": 0}, tmp_path / "encoder.pt")
    frames = EncoderFrames(str(tmp_path), torch.device("cpu"), stack=2)
    assert frames.audio_dim == 32
    short, long = frames([tone(440, 3.0), tone(440, 25.0)])
    assert short.shape == (20, 32) and long.shape == (158, 32)  # ceil(3 x 6.25) = 19 -> 20; ceil(25 x 6.25) = 157 -> 158
    assert short.dtype == np.float16
    assert AudioProjector(32, 16, 2)(torch.from_numpy(long)).shape == (79, 16)


def test_read_audioenc_log_keeps_both_stages_and_skips_noise():
    log = "\n".join([
        "step 000010 | loss 0.9100 | 300.0 clips/s | waiting for data 80% | 1.0 min",
        "  warnings.warn(str(msg))",
        "step 000200 | held-out MAE loss 0.8123 | ESC-50 kNN 0.312",
        "step 000400 | retrieval on 1000: audio->text R@1 0.019 R@5 0.080, text->audio R@1 0.022 R@5 0.090 | zero-shot ESC-50 0.182 | ESC-50 kNN 0.401 | t 11.0 b -10.00",
    ])
    run = read_audioenc_log(log)
    assert run["train"] == [(10, 0.91)]
    assert run["mae"] == [{"step": 200, "mae": 0.8123, "knn": 0.312}]
    assert run["clap"] == [{"step": 400, "a2t_r1": 0.019, "a2t_r5": 0.080, "t2a_r1": 0.022, "t2a_r5": 0.090, "zero_shot": 0.182, "knn": 0.401}]


def test_a_ranged_file_reads_parquet_with_one_request_per_column_chunk(tmp_path):
    write_parquet(tmp_path / "a.parquet", ["zero", "one", "two"], seconds=3)
    data = (tmp_path / "a.parquet").read_bytes()
    assert len(data) > 4 * RangedFile.TAIL
    asked = []

    class Response(io.BytesIO):
        def __init__(self, request):
            first, last = request.get_header("Range")[len("bytes="):].split("-")
            start = max(0, len(data) - int(last)) if not first else int(first)  # "bytes=-N" is the last N bytes
            end = len(data) if not first else min(len(data), int(last) + 1)
            asked.append(end - start)
            super().__init__(data[start:end])
            self.headers = {"Content-Range": f"bytes {start}-{end - 1}/{len(data)}"}

        def __exit__(self, *_):
            self.close()

    f = RangedFile("https://example/a.parquet", urlopen=lambda request, timeout: Response(request))
    clips = list(stream_clips([("repo", "a.parquet")], lambda repo, name: f, set()))
    assert [text for _, _, text in clips] == ["zero", "one", "two"]
    assert len(asked) <= 1 + 2 * 2  # the footer once, then the audio and text chunk of each of the 2 row groups
