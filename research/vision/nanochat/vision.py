# Wesley wrote this
"""Give the typed GPT eyes without editing gpt.py.

An image becomes a run of placeholder positions in the token sequence. Two forward hooks swap
what the model sees at those positions: the word embedding becomes a projected image vector,
and the value embeddings (looked up by token id) become zero, so the id under an image is inert.
Text-only calls never touch the hooks, so a text-only forward is bit-identical to before.

Arm A of wesley/TODO.md: the image vectors come from a frozen SigLIP 2 (computed once by
scripts/vision_features.py), and the Projector below is the only new part that trains.
"""
from contextlib import contextmanager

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


def pack_rows(docs, row_len, tokens_per_image, bos_id):
    """Pack (image_index, caption_ids) documents into rows of exactly row_len ids.

    A document is BOS, then tokens_per_image image slots, then its caption. Documents are never
    split; one that does not fit starts the next row, and a caption too long for a whole row is cut.
    The image slots and the padding hold bos_id, which the hooks make inert under an image.
    """
    max_caption = row_len - 1 - tokens_per_image
    assert max_caption > 0, f"row_len {row_len} leaves no room for a caption after {tokens_per_image} image tokens"
    row = _empty_row()
    for image_index, caption in docs:
        caption = caption[:max_caption]
        size = 1 + tokens_per_image + len(caption)
        if len(row["ids"]) + size > row_len:
            yield _pad(row, row_len, bos_id)
            row = _empty_row()
        row["ids"] += [bos_id] * (1 + tokens_per_image) + caption
        row["image"] += [False] + [True] * tokens_per_image + [False] * len(caption)
        row["text"] += [False] * (1 + tokens_per_image) + [True] * len(caption)
        row["images"].append(image_index)
    if row["images"]:
        yield _pad(row, row_len, bos_id)


def _empty_row():
    return {"ids": [], "image": [], "text": [], "images": []}


def _pad(row, row_len, bos_id):
    missing = row_len - len(row["ids"])
    row["ids"] += [bos_id] * missing
    row["image"] += [False] * missing
    row["text"] += [False] * missing
    return row


def to_batch(rows, device):
    """Rows from pack_rows -> (idx, targets, image_mask, image_indices); only caption tokens are targets."""
    ids = torch.tensor([row["ids"] for row in rows], device=device)
    text = torch.tensor([row["text"] for row in rows], device=device)
    image = torch.tensor([row["image"] for row in rows], device=device)
    targets = torch.where(text[:, 1:], ids[:, 1:], -1)
    images = torch.tensor([i for row in rows for i in row["images"]], device=device)
    return ids[:, :-1], targets, image[:, :-1], images


def caption_loss(model, eyes, idx, targets, image_mask, features):
    with eyes.seeing(image_mask, features):
        return model(idx, targets)


@torch.no_grad()
def visual_losses(model, eyes, idx, targets, image_mask, features, blank):
    """Caption loss with the real images, with their patches shuffled, and with a blank image.

    blank - real is how much the image tells the model (Visual Information Gain, arXiv 2611.26917).
    shuffled - real is how much of that comes from where things are. Our shuffle happens after the
    frozen encoder, whose vectors already mix in their neighbours, so it understates layout.
    """
    shuffle = torch.randperm(features.shape[1], generator=torch.Generator().manual_seed(0)).to(features.device)
    return {
        "real": caption_loss(model, eyes, idx, targets, image_mask, features).item(),
        "shuffled": caption_loss(model, eyes, idx, targets, image_mask, features[:, shuffle]).item(),
        "blank": caption_loss(model, eyes, idx, targets, image_mask, blank.expand_as(features)).item(),
    }


@torch.no_grad()
def describe(model, eyes, features, bos_id, max_tokens=40):
    """Greedy caption for one image (features is (1, patches, dim)). Recomputes the whole
    sequence each step, which is slow but needs no KV-cache plumbing.
    shortcut: no KV cache, switch to Engine-style prefill once we generate more than a few captions."""
    device = features.device
    ids = [bos_id] * (1 + eyes.tokens_per_image)
    mask = [False] + [True] * eyes.tokens_per_image
    out = []
    for _ in range(max_tokens):
        idx = torch.tensor([ids], device=device)
        with eyes.seeing(torch.tensor([mask], device=device), features):
            token = model(idx)[0, -1].argmax().item()
        if token == bos_id:
            break
        out.append(token)
        ids.append(token)
        mask.append(False)
    return out
