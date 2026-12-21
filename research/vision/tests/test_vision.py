# Wesley wrote this
# Run through the overlay so nanochat is his typed copy plus vision.py:
#     python -m research.run vision pytest -q <absolute path to this folder>
import torch
from nanochat.vision import Eyes, Projector, pack_rows, to_batch

from nanochat.gpt import GPT, GPTConfig

GRID, VISION_DIM, N_EMBD, BOS = 4, 8, 32, 0
TOKENS_PER_IMAGE = (GRID // 2) ** 2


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


def test_packing_keeps_each_caption_whole_and_predicts_only_caption_tokens():
    docs = [(0, [10, 11, 12]), (1, [20, 21]), (2, [30, 31, 32, 33])]
    rows = list(pack_rows(docs, row_len=20, tokens_per_image=TOKENS_PER_IMAGE, bos_id=BOS))
    # each document is 1 BOS + 4 image slots + its caption: 8, 7, 9 tokens, so the third starts a new row
    assert [row["images"] for row in rows] == [[0, 1], [2]]
    idx, targets, mask, images = to_batch(rows, device="cpu")
    assert idx.shape == targets.shape == mask.shape == (2, 19)
    assert mask[0].sum() == 2 * TOKENS_PER_IMAGE
    assert targets[0].tolist() == [-1, -1, -1, -1, 10, 11, 12, -1, -1, -1, -1, -1, 20, 21] + [-1] * 5
    assert images.tolist() == [0, 1, 2]


def test_a_caption_longer_than_the_row_is_cut_to_fit():
    rows = list(pack_rows([(0, list(range(1, 40)))], row_len=20, tokens_per_image=TOKENS_PER_IMAGE, bos_id=BOS))
    assert len(rows) == 1 and len(rows[0]["ids"]) == 20
