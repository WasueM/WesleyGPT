# Wesley wrote this
# Run through the overlay, stacked on vision, so nanochat is his typed copy plus vision.py and siglip.py:
#     python -m research.run vision+siglip pytest -q <absolute path to this folder>
import io
import os
import tarfile

import numpy as np
import pytest
import torch
from nanochat.siglip import (
    ImageTower,
    SigLIP,
    fit_steps,
    load_image_tower,
    read_siglip_log,
    record,
    retrieval_recall,
    save_atomic,
    sigmoid_loss,
    stream_pairs,
    text_batch,
)
from nanochat.vision import Projector, example_id
from PIL import Image

from nanochat import flash_attention


@pytest.fixture(autouse=True)
def cpu_attention(monkeypatch):
    # these tensors live on the CPU, but on a CUDA machine nanochat picks Flash Attention 3, which has no CPU kernel
    monkeypatch.setattr(flash_attention, "USE_FA3", False)


def test_matched_pairs_score_lower_loss_than_mismatched_ones():
    torch.manual_seed(0)
    images = torch.randn(8, 16)
    texts = images + 0.1 * torch.randn(8, 16)
    t, b = torch.tensor(np.log(10.0)), torch.tensor(-10.0)
    assert sigmoid_loss(images, texts, t, b) < sigmoid_loss(images, texts[torch.randperm(8)], t, b)


def test_training_a_toy_siglip_lowers_its_loss():
    torch.manual_seed(0)
    model = SigLIP(vocab_size=128, depth=1, width=32, heads=2, text_depth=1, text_width=64, embed_dim=32, max_tokens=8)
    pixels = torch.randint(0, 256, (4, 224, 224, 3), dtype=torch.uint8)
    ids, lengths = text_batch([[1, 5, 6], [1, 7], [1, 8, 9, 10], [1, 11]], 8, pad_id=0, device="cpu")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = model(pixels, ids, lengths).item()
    for _ in range(30):
        loss = model(pixels, ids, lengths)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    assert loss.item() < 0.5 * first


def test_the_patch_grid_merges_to_49_tokens_like_siglip_2():
    tower = ImageTower(depth=1, width=32, heads=2)
    features = tower.patch_features(torch.randint(0, 256, (2, 224, 224, 3), dtype=torch.uint8))
    assert features.shape == (2, 196, 32) and tower.grid == 14
    assert Projector(32, 16, tower.grid)(features).shape == (2, 49, 16)


def test_a_repeated_example_is_refused():
    shown = set()
    record(shown, ["a", "b"])
    with pytest.raises(AssertionError, match="twice"):
        record(shown, ["b"])


def test_a_run_longer_than_the_fresh_data_refuses_to_start():
    assert fit_steps(have=1000, seen=200, batch_size=100, asked=-1) == 8
    assert fit_steps(have=1000, seen=200, batch_size=100, asked=8) == 8
    with pytest.raises(AssertionError, match="once"):
        fit_steps(have=1000, seen=200, batch_size=100, asked=9)


def jpeg(colour):
    buffer = io.BytesIO()
    Image.new("RGB", (40, 30), colour).save(buffer, format="JPEG")
    return buffer.getvalue()


def write_shard(path, keys):
    with tarfile.open(path, "w") as tar:
        for key in keys:
            for ext, data in (("jpg", jpeg((len(key) * 20, 0, 0))), ("txt", f"caption {key}".encode()), ("json", b"{}")):
                info = tarfile.TarInfo(f"{key}.{ext}")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))


def test_the_stream_skips_examples_an_inherited_ledger_already_saw(tmp_path):
    write_shard(tmp_path / "a.tar", ["000", "001", "002"])
    seen = {example_id("cc3m", "a.tar/001")}
    pairs = list(stream_pairs(["a.tar"], lambda name: (tmp_path / name).open("rb"), seen))
    assert [caption for _, _, caption in pairs] == ["caption 000", "caption 002"]
    assert all(jpg[:2] == b"\xff\xd8" for _, jpg, _ in pairs)


def test_a_dropped_connection_carries_on_without_repeating(tmp_path):
    write_shard(tmp_path / "a.tar", ["000", "001", "002"])
    opened = []

    class DropsAfter(io.BytesIO):
        def read(self, n=-1):
            if self.tell() > 3000:
                raise ConnectionResetError("the network dropped")
            return super().read(n)

    def flaky_open(name):
        opened.append(name)
        data = (tmp_path / name).read_bytes()
        return DropsAfter(data) if len(opened) == 1 else io.BytesIO(data)  # the first read dies mid-shard

    pairs = list(stream_pairs(["a.tar"], flaky_open, set(), wait=0))
    assert [caption for _, _, caption in pairs] == ["caption 000", "caption 001", "caption 002"] and len(opened) == 2


def test_a_failed_save_leaves_the_last_checkpoint_whole(tmp_path):
    path = str(tmp_path / "encoder.pt")
    save_atomic(path, lambda f: f.write(b"old"))

    def dies(f):
        f.write(b"half")
        raise OSError("disk full")

    with pytest.raises(OSError):
        save_atomic(path, dies)
    assert (tmp_path / "encoder.pt").read_bytes() == b"old" and os.listdir(tmp_path) == ["encoder.pt"]


def test_retrieval_recall_is_perfect_when_each_text_matches_its_own_image():
    embeddings = torch.nn.functional.normalize(torch.randn(20, 8), dim=-1)
    shuffled = embeddings[torch.roll(torch.arange(20), 1)]
    assert retrieval_recall(embeddings, embeddings) == {"i2t@1": 1.0, "i2t@5": 1.0, "t2i@1": 1.0, "t2i@5": 1.0}
    assert retrieval_recall(embeddings, shuffled)["i2t@1"] < 0.2


def test_retrieval_recall_gives_no_credit_for_ties():
    same = torch.ones(16, 8)  # an untrained text tower can map every caption to one vector
    recall = retrieval_recall(torch.randn(16, 8), same)
    assert (recall["i2t@1"], recall["i2t@5"]) == (0.0, 0.0)  # every caption ties for every image



def test_a_saved_encoder_loads_frozen_with_the_same_patch_features(tmp_path):
    torch.manual_seed(0)
    model = SigLIP(vocab_size=128, depth=1, width=32, heads=2, text_depth=1, text_width=64, embed_dim=32, max_tokens=8)
    torch.save({"model": model.state_dict(), "config": model.config, "step": 0}, tmp_path / "encoder.pt")
    pixels = torch.randint(0, 256, (1, 224, 224, 3), dtype=torch.uint8)
    tower = load_image_tower(str(tmp_path), "cpu")
    assert not any(p.requires_grad for p in tower.parameters())
    assert torch.equal(tower.patch_features(pixels), model.image.patch_features(pixels))


def test_read_siglip_log_keeps_loss_and_scores_and_skips_noise():
    log = "\n".join([
        "step 000010 | loss 9.1000 | 70.0 pairs/s | waiting for data 80% | 1.0 min",
        "  warnings.warn(str(msg))",
        "step 000500 | retrieval on 1000: image->text R@1 0.019 R@5 0.080, text->image R@1 0.022 R@5 0.090 | zero-shot Imagenette 0.182 | t 11.0 b -10.00",
        "step 000510 | loss 6.5000 | 71.0 pairs/s | waiting for data 84% | 9.0 min",
    ])
    run = read_siglip_log(log)
    assert run["train"] == [(10, 9.1), (510, 6.5)]
    assert run["eval"] == [{"step": 500, "i2t_r1": 0.019, "i2t_r5": 0.080, "t2i_r1": 0.022, "t2i_r5": 0.090, "zero_shot": 0.182}]
