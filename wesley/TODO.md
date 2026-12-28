<!-- Wesley wrote this -->
# Experiments to try

Ideas Wesley wants to run on WesleyGPT, each with enough context to start
cold. Move an entry to a model card or `wesley/README.md` once it has run,
with its result, whichever way it came out.

## Rule: every training example is shown at most once (Wesley, 2026-12-26)

No run repeats a text, conversation, image or clip; at our size there is enough data to never need a
second epoch. Enforced in code on the `research` branch: `check_one_pass` (`research/vision/nanochat/vision.py`)
counts what one pass of each stream packs into and `audio_train` / `vision_train` refuse to start a run
that needs more. Why: overnight, held-out image loss jumped at the start of passes 2-5 in every long run,
at steps predicted in advance from the row picks. Under the rule e2's recipe (1,600 steps) needs about
3x the image features (15,300 rows; 49,152 images pack into 5,276) and 2.3x the audio (15,379 rows; 71,680
clips pack into 6,654).

It holds across a model's whole history too (Wesley, same day): no stage retrains on anything an earlier
stage saw. Every checkpoint carries `data_used.json`, the ids of every example its GPT, projector and ears
ever trained on plus how many pretraining files were read; trainers drop those and refuse a checkpoint with
no ledger (`scripts.seed_ledger` writes one for older checkpoints, counting everything their folders held).
An example is the item with its own text: the same COCO photo with different questions counts as new, since
about a quarter of vqav2's photos are also in LLaVA and sharegpt4v. Breaches already baked into existing
checkpoints: vision stage 2 re-read d12's pretraining text from file 0, and upstream `scripts/chat_sft.py`
repeats MMLU x3, GSM8K x4 and the identity set (left as is, it is upstream). Small sets (identity) grow by
generating new variants, never by repeating.

## Roadmap, in order (Wesley, 2026-12-22)

1. **Images, arm 1 on the real d12** (frozen SigLIP 2 + projector). Section below. Started 2026-12-22, done 2026-12-25.
   Results: stage 2 text loss +0.88%, VIG +0.61 (shuffled-image gap +0.25), CORE 0.1752 -> 0.1676.
   After chat SFT on VQAv2/LLaVA, a wrong image scores almost as well as the right one (gap +0.006):
   the chat model leans on question priors. Next: a test set where priors fail, and the chat_cli image path.
2. **Our own SigLIP-style encoder, from scratch on the 3060:** ViT-S/16, sigmoid (SigLIP) loss,
   Wesley's GPT blocks as the text tower, CC3M captions. Freeze it and attach it exactly like arm 1,
   so the only change is whose encoder it is. Built and CPU-smoke-tested 2026-12-28, not yet run at
   size; section "Our own image encoder" below.
3. **A d12 that sees images from the start of pretraining**, against the bolt-on d12 from step 1.
4. **The other image arms:** in-fusion (arm 2), arm 2 distilled from arm 1 (arm 3), and the raw-patch
   linear control. Section below.
5. **Audio in.** Section below.
6. **`<think>` as real special tokens.** Section below.

Loose ends: a `chat_cli` path for images; identity/think/stitched sets in the vision chat mix.

## Our own image encoder (roadmap step 2, built 2026-12-28)

**What:** `research/siglip/` (run stacked as `vision+siglip`). Image tower: ViT-S/16 at 224px, 12 blocks,
384 wide, 6 heads, 21.8M parameters, no CLS token, mean-pooled for the matching vector. Its 14x14 grid of
patch vectors is what the Projector reads, so the 2x2 merge still makes 49 tokens. Text tower: a 6-layer,
384-wide copy of Wesley's GPT with the d12's tokenizer (65,536 ids), read at each caption's last token;
111M parameters, but 100M of that is lookup tables, so it costs little compute. Loss: SigLIP's sigmoid
loss, temperature 10 and bias -10 to start, both learned. Muon for block matrices, AdamW for the rest
(as `mine/`), 500 warmup steps then cosine, bf16 compute on the 3060.

**Data:** `pixparse/cc3m-wds`, 576 tars holding 2,905,954 image-caption pairs with the JPEGs inside
(280 GB, about 91 KB a pair). Licence: Conceptual Captions' own ("may be freely used for any purpose",
credit Google); the images stay their owners' copyright, so never re-host them. Streamed one HTTP
connection per tar, decoded in 8 worker processes, never written to disk. Held out: the first 1,000
pairs of its validation split (13,443 pairs, never trained on) for retrieval recall@1/5, and 1,000
Imagenette validation photos (`frgfm/imagenette`, Apache 2.0) for zero-shot "a photo of a {class}.".
Once-only: every pair's id goes into `data_used.json`, a repeat stops the run, and the step count is
fitted to the fresh pairs left (98% of the count, since a few web images fail to decode).

**SigLIP 2 base/16 on the same held-out data** (`scripts.siglip_reference`, CPU, 2026-12-28):
image->text R@1 0.679 R@5 0.866, text->image R@1 0.675 R@5 0.848, zero-shot Imagenette 0.994.
Expect ours far below: SigLIP 2 saw about 10B pairs, we see 2.9M once.

**Time for one pass of CC3M at batch 256 (11,124 steps)**, estimated, not measured on the GPU:
- GPU: about 30 GFLOP per pair (27.6 image, 2.6 text), 8.8e16 for the pass. The d12 trains at 24.7
  TFLOP/s on the 3060 (27.1k tok/s x its 9.1e8 FLOP per token); a 384-wide ViT will use the card less
  well, so 1-2.5 h if the data keeps up.
- Decoding: 442 pairs/s per worker on the PC (measured), so 8 workers give ~3,500/s, far above need.
- **Download is the limit:** the GPU wants 330-800 pairs/s, 30-75 MB/s. Measured 2026-12-28 on the PC,
  while an HF upload was also running: 8.1 MB/s for one stream, about 7 MB/s total for four. At 8 MB/s
  the pass takes **~9-10 h** (280 GB / 8 MB/s). Re-measure with the upload finished; at 30 MB/s or more
  it is GPU-bound again.
- GPU memory at batch 256 is a guess (~8 GB of activations): if it runs out, `--batch-size 128`.

**Launch** (on the PC, after `gpu-borrow -Minutes 720 -Who siglip`, with nothing else on the GPU):

    cd ~/research && export NANOCHAT_BASE_DIR=$HOME/.cache/nanochat-mine PYTHONUNBUFFERED=1
    R=".venv/bin/python -u -m research.run vision+siglip"
    $R scripts.siglip_train --tag siglip-s16 2>&1 | tee -a ~/siglip-s16.log            # one pass, saves every 1,000 steps
    $R scripts.siglip_train --tag siglip-s16 --resume 1 2>&1 | tee -a ~/siglip-s16.log # after a crash: skips every pair already shown

A resume re-downloads the tars it already read (it skips their pairs without decoding them). Then attach
it like arm 1, with `<s>` = `$HOME/.cache/nanochat-mine-research/vision+siglip`:

    for c in localized_narratives "sharegpt4v(coco)" vqav2 LLaVA_Instruct_150K; do
      $R scripts.vision_features --encoder <s>/siglip_checkpoints/siglip-s16 --config "$c" --limit 25000 --out <s>/vision_features/$c; done   # ~15 GB: 384 wide, half SigLIP 2's
    # then the three scripts.vision_train steps of "Arm 1 built" below, with $R as above and --features from <s>/vision_features

For a fair comparison start from the same base d12 arm 1 did. It has no `data_used.json` yet, so
`vision_train` refuses it until `scripts.seed_ledger --out <base d12> --pretraining-files <n>` writes one.
A checkpoint that already went through arm 1 (d12-vision) holds the first localized_narratives and
sharegpt4v images in its ledger and refuses them; the smoke test hit exactly that refusal.

Smoke-tested on the PC's CPU (2026-12-28): 4 steps at batch 16 and 3 at batch 32 with 4 workers, save,
resume (ledger 96 ids, 96 unique), features from our checkpoint (32 x 196 x 384, grid 14), 2 steps of
`vision_train` stage 1 on those features with no code change, and SigLIP 2's reference numbers above.
Not run on the GPU.

## Audio in (researched 2026-12-22)

**Question:** how should the d12 get ears? Same seam as images: placeholder ids plus a hook on
`wte`; clips vary in length, so packing and the feature store need per-clip token counts.

**Arms, in order:**

1. **A, frozen Whisper-small encoder** (MIT), stack 4 frames into 1 (12.5 tokens per second, so 30 s
   costs 375 of 2,048), then an MLP. Falcon3-Audio (arXiv 2509.07526) got a competitive 1B model this
   way on under 30K hours of public audio, one stage, plain projector.
   Done: e5 (once-only joint run, 2026-12-28) is live; WER 5.3%. It only transcribes and captions:
   every audio example was one clip + one of 8 fixed prompts, never with an image or a follow-up,
   so "what does the speaker want?" gets a transcript. Whisper keeps the words and drops the tone.
2. **C, our own audio encoder from scratch** — Wesley chose the deep-audio version (2026-12-28), so
   tone and sound effects are the point, not just words. A CTC-only encoder would be as tone-deaf as
   Whisper, so the training objective changes, in this order:
   1. **Self-supervised pretraining:** mask spectrogram patches and predict them (BEATs / AudioMAE
      style) on AudioSet (~2M clips, every kind of sound) plus speech. This keeps tone, music, noise.
   2. **Contrastive clip-text matching** (CLAP style, the audio twin of SigLIP) on AudioCaps, Clotho.
   3. **Reasoning data for the d12, not just labels:** sound-question sets (Clotho-AQA style),
      emotion (CREMA-D, RAVDESS: check licences), and **synthetic questions** the home Qwen4 writes
      about transcripts we already have ("what does the speaker want?", "summarize").
      This step also works with today's Whisper ears: a cheap first experiment.
   4. **Mixed-sense examples:** a photo plus a clip in one example ("does this sound match?").
   Measure: WER, held-out audio QA, an emotion probe, VIG-style real/silence/shuffled gaps.
   Qwen3-Omni's AuT (2509.17765) trains its encoder at 20M hours; ours is the 3060 version.
3. **Control, encoder-free:** raw 40 ms chunks (640 samples) through one linear layer, Gemma 4 12B's
   design (2607.02770). Probes show its first ~quarter of layers become an implicit encoder
   (2610.24239, 2611.20954); a 12-layer model probably can't spare that. Mel-LLM (2606.10231) is the
   spectrogram version.

Optional later arm: Gemma 4 E2B's 305M USM-based Conformer encoder (Apache 2.0).

**Data** (check each licence before use): LibriSpeech (CC BY 4.0; clean-100 for stage 1), People's
Speech, Common Voice (CC0), AudioCaps and Clotho for sounds that aren't words.

**Trap:** open audio models hear the words and ignore the tone (2611.11573). Train on more than
transcripts: sound captions, questions about speaker and emotion.

**Measure:** loss with the real clip vs silence vs time-shuffled frames (the audio version of VIG),
held-out text loss for forgetting, and WER on LibriSpeech test-clean.

**Cost guesses:** Whisper-small features about 20 KB per second, so clean-100 is ~7 GB and all 960 h
~66 GB (encode on the fly for the big set); arm A stage 1 under an hour; arm C about a day to ~10% WER.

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
merge plus MLP, the hooks, and packing of image, text and chat documents), `scripts/vision_features.py`
(SigLIP 2 base/16 at 224px, run once, 49 tokens per image) and `scripts/vision_train.py`.

**Order (Wesley, 2026-12-21): vision before SFT, so the model becomes an assistant once, with eyes.**
Forgetting guards: stage 1 cannot change English (GPT frozen); stage 2 and SFT mix text rows into
every batch (60% / 70%) at low learning rates, and print held-out text loss against its starting
value at every evaluation. Afterwards, compare `scripts.base_eval` CORE of stage 2 against d12; if
text got more than about 1-2% worse, raise `--text-fraction`.

Smoke-tested on CPU (2026-12-21) with real SigLIP 2 on 40 images each of localized_narratives,
sharegpt4v(coco) and vqav2: all three steps ran, stage 1 left text loss at +0.00%, base_eval read
the stage 2 checkpoint. Not yet run at size. On the 3060, once the d12 base checkpoint exists
(`<base>` is its NANOCHAT_BASE_DIR, `<v>` is `<base>-research/vision`):

    uv pip install "transformers>=4.56"
    R="python -m research.run vision"
    for c in localized_narratives "sharegpt4v(coco)" vqav2 LLaVA_Instruct_150K; do $R scripts.vision_features --config "$c" --limit 25000; done   # ~30 GB
    $R scripts.vision_train --checkpoint-dir <base>/base_checkpoints/d12 --features <v>/vision_features/localized_narratives "<v>/vision_features/sharegpt4v(coco)" --tag d12-stage1
    $R scripts.vision_train --checkpoint-dir <base>/base_checkpoints/d12 --features (same two) --train-llm 1 --projector <v>/vision_checkpoints/d12-stage1/projector.pt --tag d12-vision
    $R scripts.base_eval --model-tag d12-vision                                                       # CORE, against d12's own
    $R scripts.vision_train --mode chat --checkpoint-dir <v>/base_checkpoints/d12-vision --features <v>/vision_features/vqav2 <v>/vision_features/LLaVA_Instruct_150K --tag d12-vision

Not in the chat mixture yet: chat_sft's identity, think and stitched sets (add them as --text-tasks
when a WesleyGPT-branded vision chat is wanted). No chat_cli path for images yet.
