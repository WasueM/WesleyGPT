<!-- Wesley wrote this -->
# Experiments to try

Ideas Wesley wants to run on WesleyGPT, each with enough context to start
cold. Move an entry to a model card or `wesley/README.md` once it has run,
with its result, whichever way it came out.

## `<think>` and `</think>` as real special tokens

**Today:** the tags are plain text, 3 and 4 ordinary tokens each (`<` · `think` ·
`>\n`), so the model reuses embeddings it already learned in pretraining
(`wesleygpt/think.py`). This is the cheap choice, not the one the big labs make:
Qwen3 and DeepSeek-R1 give each tag its own token id.

**Experiment:** add `<|think_start|>` / `<|think_end|>` to the vocabulary and
learn their rows from scratch during SFT.

- Grow `wte` and `lm_head` by two rows (vocab 32,768 → 32,770; check whether
  nanochat pads the vocab to a multiple, which may leave spare rows to use
  instead), and add the names to `SPECIAL_TOKENS` in `nanochat/tokenizer.py`.
- Initialise the new rows from the mean of the existing embeddings rather than
  noise, and consider a higher learning rate for just those rows.
- Re-render the think SFT mix with the new tokens, retrain from base d12@2520
  with the same settings as d12-think@1038, and update `wesleygpt/reasoning.py`
  to split on token ids instead of text.
- Release format: the new tokenizer must ship with the model, and
  `tokenizer_config.json` must list the new specials.

**Compare against d12-think:** GSM8K (14.6%), ChatCORE (0.125), identity (45%),
how often it opens a think block on word problems, and the 3–4 tokens per tag
saved from the 2,048 window.

**Why it might not win:** two untrained rows have to be learned from ~270K
examples, while the text version starts from embeddings pretraining already
tuned. That trade-off is the point of the experiment.

## Images in, on the `research` branch

**Question:** how should the hand-typed d12 (85M parameters in its blocks) get eyes?

**Shared by every arm:** an `<|image|>` placeholder id repeated once per patch, and a forward hook
on `transformer.wte` that swaps those positions for patch vectors, so `gpt.py` needs no edit. A
throwaway spike (2026-12-20) confirmed text-only logits stay bit-identical, the KV cache agrees
with the full pass, and a toy model learns which patch is lit.

**Measure with** Visual Information Gain (arXiv 2611.26917): loss on the same text with the real
image, the patches shuffled, and a blank image. A falling loss alone can be language only.

**Arms, in order** (2026-12-21: Wesley picked arm 1 first):

1. Frozen SigLIP 2 plus a small projector. At 158M to 323M it beat raw patches by a wide margin (2611.26917).
2. In-fusion (2611.17334): raw patches, plus vision-only weights inside the first few blocks,
   trained from scratch. Matched a full encoder at 0.6B and up; untested at our size.
3. Arm 2 with its early layers also trained to imitate arm 1's frozen encoder.

**Control:** raw patches through one linear layer, the Gemma 4 12B idea (2607.02770).

**Why arm 2 might not win:** at 158M, a randomly initialised encoder added nothing in its first
8B tokens, and our whole d12 run is about 1.6B.

**After arm 1 (Wesley's pick):** pretrain our own vision encoder (a ViT, the network type
SigLIP 2 is), then freeze it and attach it the same way, so the only change from arm 1 is whose
encoder it is.

**Arm 1 built (2026-12-21)**, in `research/vision/`: `nanochat/vision.py` (the Projector, a 2x2
merge plus MLP, and the hooks), `scripts/vision_features.py` (SigLIP 2 base/16 at 224px, run once,
49 tokens per image), `scripts/vision_train.py` (stage 1 trains only the Projector; stage 2,
`--train-llm 1`, trains the GPT too). Smoke-tested end to end on CPU with real SigLIP 2 and 40
FineVision images. Not yet run at size. On the 3060, once his d12 base checkpoint exists:

    uv pip install "transformers>=4.56"
    python -m research.run vision scripts.vision_features --limit 50000         # ~15 GB
    python -m research.run vision scripts.vision_train --checkpoint-dir <base>/base_checkpoints/d12 --features <base>-research/vision/vision_features/localized_narratives
    # then stage 2: add --train-llm 1 --projector <base>-research/vision/vision_checkpoints/d12-stage1/projector.pt
