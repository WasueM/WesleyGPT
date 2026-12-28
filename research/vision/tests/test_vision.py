# Wesley wrote this
# Run through the overlay so nanochat is his typed copy plus vision.py:
#     python -m research.run vision pytest -q <absolute path to this folder>
import json
import os

import numpy as np
import pytest
import torch
from nanochat.vision import (
    Eyes,
    FeatureStore,
    Projector,
    caption_doc,
    chat_doc,
    describe,
    pack_rows,
    stream_reply,
    text_doc,
    to_batch,
    with_image_slots,
)

from nanochat import flash_attention
from nanochat.gpt import GPT, GPTConfig

GRID, VISION_DIM, N_EMBD, BOS = 4, 8, 32, 0
TOKENS_PER_IMAGE = (GRID // 2) ** 2


@pytest.fixture(autouse=True)
def cpu_attention(monkeypatch):
    # these tensors live on the CPU, but on a CUDA machine nanochat picks Flash Attention 3, which has no CPU kernel
    monkeypatch.setattr(flash_attention, "USE_FA3", False)


def tiny_model():
    torch.manual_seed(0)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=2, n_head=2, n_kv_head=2, n_embd=N_EMBD))
    model.init_weights()
    with torch.no_grad():  # a fresh model zeroes its output projections, so no token sees another yet
        for weight in model.transformer.h.parameters():
            weight.normal_(0, 0.1)
    return model


def test_attaching_eyes_leaves_text_only_logits_bit_identical():
    model = tiny_model()
    text = torch.randint(1, 64, (2, 20))
    before = model(text)
    Eyes(model, VISION_DIM, GRID)
    assert torch.equal(before, model(text))


def test_the_token_id_under_an_image_has_no_effect():
    # Proves both the word embedding and the value embeddings are replaced at image positions.
    model = tiny_model()
    eyes = Eyes(model, VISION_DIM, GRID)
    ids = torch.randint(1, 64, (1, 12))
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[0, 2:2 + TOKENS_PER_IMAGE] = True
    features = torch.randn(1, GRID * GRID, VISION_DIM)
    other = ids.clone()
    other[mask] = 7
    with eyes.seeing(mask, features):
        a = model(ids)
    with eyes.seeing(mask, features):
        b = model(other)
    assert torch.allclose(a, b)


def test_the_image_changes_the_text_after_it():
    model = tiny_model()
    eyes = Eyes(model, VISION_DIM, GRID)
    ids = torch.randint(1, 64, (1, 12))
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[0, 1:1 + TOKENS_PER_IMAGE] = True
    with eyes.seeing(mask, torch.randn(1, GRID * GRID, VISION_DIM)):
        a = model(ids)
    with eyes.seeing(mask, torch.randn(1, GRID * GRID, VISION_DIM)):
        b = model(ids)
    assert not torch.allclose(a[0, -1], b[0, -1])


def test_projector_merges_each_2x2_block_of_patches_into_one_token():
    torch.manual_seed(0)
    projector = Projector(VISION_DIM, N_EMBD, GRID)
    features = torch.randn(1, GRID * GRID, VISION_DIM)
    poked = features.clone()
    poked[0, 1 * GRID + 3] += 1.0  # row 1, column 3: inside the top-right 2x2 block
    a, b = projector(features), projector(poked)
    assert a.shape == (1, TOKENS_PER_IMAGE, N_EMBD)
    changed = [i for i in range(TOKENS_PER_IMAGE) if not torch.allclose(a[0, i], b[0, i])]
    assert changed == [1]


def caption(i, words):
    return caption_doc(i, words, bos_id=BOS)


def test_packing_keeps_each_document_whole_and_predicts_only_trained_tokens():
    docs = [caption(0, [10, 11, 12]), caption(1, [20, 21]), caption(2, [30, 31, 32, 33])]
    rows = list(pack_rows(docs, row_len=20, tokens_per_image=TOKENS_PER_IMAGE, bos_id=BOS))
    # each document is 1 BOS + 4 image slots + its caption: 8, 7, 9 tokens, so the third starts a new row
    assert [row["images"] for row in rows] == [[0, 1], [2]]
    idx, targets, mask, images = to_batch(rows, device="cpu")
    assert idx.shape == targets.shape == mask.shape == (2, 19)
    assert mask[0].sum() == 2 * TOKENS_PER_IMAGE
    assert targets[0].tolist() == [-1, -1, -1, -1, 10, 11, 12, -1, -1, -1, -1, -1, 20, 21] + [-1] * 5
    assert images.tolist() == [0, 1, 2]


def test_a_document_longer_than_the_row_is_cut_to_fit():
    rows = list(pack_rows([caption(0, list(range(1, 40)))], row_len=20, tokens_per_image=TOKENS_PER_IMAGE, bos_id=BOS))
    assert len(rows) == 1 and len(rows[0]["ids"]) == 20


def test_plain_text_rows_have_no_image_slots_and_train_on_every_token():
    rows = list(pack_rows([text_doc([BOS, 5, 6, 7])], row_len=6, tokens_per_image=TOKENS_PER_IMAGE, bos_id=BOS))
    _, targets, mask, images = to_batch(rows, device="cpu")
    assert not mask.any() and images.numel() == 0
    assert targets[0].tolist() == [5, 6, 7, -1, -1]


def test_a_chat_puts_the_image_at_the_start_of_the_first_user_turn_and_trains_only_answers():
    USER_START = 50
    ids = [BOS, USER_START, 41, 42, 51, 52, 43, 53]  # bos, user_start, question, user_end, assistant_start, answer, assistant_end
    train = [0, 0, 0, 0, 0, 0, 1, 1]
    rows = list(pack_rows([chat_doc(3, ids, train, USER_START)], row_len=16, tokens_per_image=TOKENS_PER_IMAGE, bos_id=BOS))
    row = rows[0]
    assert row["ids"][:2] == [BOS, USER_START] and row["image"][2:2 + TOKENS_PER_IMAGE] == [True] * TOKENS_PER_IMAGE
    assert row["ids"][2 + TOKENS_PER_IMAGE:12] == [41, 42, 51, 52, 43, 53]
    _, targets, _, images = to_batch(rows, device="cpu")
    assert [t for t in targets[0].tolist() if t != -1] == [43, 53]
    assert images.tolist() == [3]


def test_feature_store_holds_out_the_last_file_of_every_folder(tmp_path):
    for name, sizes in (("narratives", (3, 2)), ("vqa", (2, 1))):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "info.json").write_text(json.dumps({"dataset": "d", "grid": GRID, "vision_dim": VISION_DIM}))
        np.save(folder / "blank.npy", np.zeros((1, GRID * GRID, VISION_DIM), np.float16))
        for shard, n in enumerate(sizes):
            np.save(folder / f"feats_{shard:05d}.npy", np.full((n, GRID * GRID, VISION_DIM), shard, np.float16))
            (folder / f"texts_{shard:05d}.json").write_text(json.dumps([[{"user": "q", "assistant": f"{name}{shard}"}]] * n))
    store = FeatureStore([tmp_path / "narratives", tmp_path / "vqa"])
    assert len(store.train) == 5 and len(store.val) == 3
    assert {store.texts[i][0]["assistant"] for i in store.val} == {"narratives1", "vqa1"}
    assert store.gather(torch.tensor(store.val[:1]), "cpu").shape == (1, GRID * GRID, VISION_DIM)


def test_image_slots_go_before_each_marked_position():
    ids, mask = with_image_slots([1, 2, 3, 4], [1, 3], tokens_per_image=2, bos_id=BOS)
    assert ids == [1, BOS, BOS, 2, 3, BOS, BOS, 4]
    assert mask == [False, True, True, False, False, True, True, False]


def test_streaming_with_a_kv_cache_matches_recomputing_the_whole_sequence():
    # describe() rereads everything each step; stream_reply reads the prompt once. Greedy, they must agree.
    model = tiny_model()
    eyes = Eyes(model, VISION_DIM, GRID)
    torch.manual_seed(2)
    features = torch.randn(1, GRID * GRID, VISION_DIM) * 5
    prompt = [BOS, 5, 9, 11]
    expected = describe(model, eyes, features, prompt, 1, BOS, stop_ids={99}, max_tokens=8)
    ids, mask = with_image_slots(prompt, [1], TOKENS_PER_IMAGE, BOS)
    unseen = list(stream_reply(model, eyes, ids, [False] * len(ids), None, max_tokens=8, stop_ids={99}))
    assert expected != unseen, "pick an image that changes the reply, or this test proves nothing"
    assert list(stream_reply(model, eyes, ids, mask, features, max_tokens=8, stop_ids={99})) == expected


def test_a_run_that_fits_in_one_pass_is_allowed():
    from nanochat.vision import check_one_pass
    check_one_pass({"text": lambda: iter(range(5)), "image": lambda: iter(range(3))}, {"text": 5, "image": 3})


def test_a_run_that_would_repeat_an_example_refuses_to_start():
    import pytest
    from nanochat.vision import check_one_pass
    with pytest.raises(AssertionError, match=r"needs 6 text rows .* only 5; the run needs 4 image rows .* only 3"):
        check_one_pass({"text": lambda: iter(range(5)), "image": lambda: iter(range(3))}, {"text": 6, "image": 4})


def test_a_model_inherits_every_example_its_parts_were_trained_on(tmp_path):
    from nanochat.vision import read_ledger, write_ledger
    gpt, ears = tmp_path / "gpt", tmp_path / "ears"
    gpt.mkdir(), ears.mkdir()
    write_ledger(gpt, {"ids": {"a", "b"}, "pretraining_files": 40})
    write_ledger(ears, {"ids": {"c"}, "pretraining_files": 0})
    assert read_ledger([gpt, ears]) == {"ids": {"a", "b", "c"}, "pretraining_files": 40}


def test_a_checkpoint_with_no_ledger_refuses_to_be_trained_from(tmp_path):
    import pytest
    from nanochat.vision import read_ledger
    with pytest.raises(AssertionError, match="what it trained on is unknown"):
        read_ledger([tmp_path])


def test_fresh_drops_what_the_history_saw_and_second_copies():
    from nanochat.vision import fresh
    ids = ["a", "b", "c", "b", "d"]
    assert fresh(range(5), ids, {"a"}) == [1, 2, 4]


def test_the_same_example_in_two_folders_gets_one_id(tmp_path):
    import json

    import numpy as np
    from nanochat.vision import FeatureStore
    turns = [[{"user": "What is it?", "assistant": "A dog."}], [{"user": "Color?", "assistant": "Red."}]]
    for name in ("one", "two"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "info.json").write_text(json.dumps({"dataset": "d", "config": "c", "grid": 1, "vision_dim": 2}))
        np.save(folder / "blank.npy", np.zeros((1, 1, 2), np.float16))
        for shard in range(2):
            np.save(folder / f"feats_{shard:05d}.npy", np.zeros((2, 1, 2), np.float16))
            (folder / f"texts_{shard:05d}.json").write_text(json.dumps(turns))
    store = FeatureStore([tmp_path / "one", tmp_path / "two"])
    assert store.ids[0] == store.ids[4] and store.ids[0] != store.ids[1]


def test_room_left_counts_the_windows_drive_and_the_cushion(tmp_path):
    from collections import namedtuple

    from nanochat.vision import room_left_gb
    Usage = namedtuple("Usage", "total used free")
    free = {str(tmp_path): 600e9, "/mnt/c": 40e9}  # WSL's own disk claims 600 GB; the drive under it has 40
    usage = lambda p: Usage(0, 0, free.get(p, 600e9))
    room = room_left_gb([str(tmp_path)], cushion_gb=30, usage=usage, host="/mnt/c" if os.path.exists("/mnt/c") else str(tmp_path))
    assert round(room) == (10 if os.path.exists("/mnt/c") else 570)


def test_room_left_takes_the_tightest_path(tmp_path):
    from collections import namedtuple

    from nanochat.vision import room_left_gb
    Usage = namedtuple("Usage", "total used free")
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    free = {str(a): 100e9, str(b): 35e9}
    room = room_left_gb([str(a), str(b)], cushion_gb=30, usage=lambda p: Usage(0, 0, free[p]), host=str(a))
    assert round(room) == 5


def test_fit_iterations_stops_before_any_kind_runs_out():
    from nanochat.vision import fit_iterations
    plan = ["audio", "text", "audio", "audio", "text", "audio", "audio", "audio"]  # 2 rows per iteration
    assert fit_iterations(plan, 2, {"audio": 3, "text": 9}) == 2  # the 4th audio row is row 6, in iteration 3
    assert fit_iterations(plan, 2, {"audio": 99, "text": 99}) == 4
    assert fit_iterations(plan, 2, {"audio": 0, "text": 9}) == 0


def test_save_shard_is_whole_or_absent(tmp_path, monkeypatch):
    from nanochat.vision import save_shard
    save_shard(str(tmp_path / "feats_00000.npy"), np.ones((3, 2), np.float16), str(tmp_path / "texts_00000.json"), [1, 2, 3])
    assert np.load(tmp_path / "feats_00000.npy").shape == (3, 2)
    assert json.loads((tmp_path / "texts_00000.json").read_text()) == [1, 2, 3]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["feats_00000.npy", "texts_00000.json"]

    def full_disk(file, arr):
        file.write(b"half")
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(np, "save", full_disk)
    with pytest.raises(OSError):
        save_shard(str(tmp_path / "feats_00001.npy"), np.ones(4), str(tmp_path / "texts_00001.json"), [4])
    assert not any(p.name.startswith(("feats_00001", "texts_00001")) for p in tmp_path.iterdir())  # a failed write leaves nothing a resume would count
