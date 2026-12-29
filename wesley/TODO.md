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

## Roadmap (kept current; Wesley asked 2026-12-28 that everything we plan and run is written down here)

**Where results go:** every run on the PC goes through the queue (`research/pc/jobs.txt`, run in order by
`research/pc/queue.sh`; Wesley approved the whole chain 2026-12-28). Each job's start, end, outcome and scores
land in `~/queue/RESULTS.md` on the PC (logs in `~/queue/logs/`, charts in `~/queue/figures/`), for Wesley to
review when he is back. When a track finishes, its result moves into its section below and the line here.
Status words: DONE, RUNNING, QUEUED (in jobs.txt), NEXT (agreed, not built), LATER (an idea, not agreed).

**Images**
1. DONE 2026-12-25: arm 1, frozen SigLIP 2 + projector on the real d12 (section "Images in").
   Stage 2 text loss +0.88%, VIG +0.61 (shuffled-image gap +0.25), CORE 0.1752 -> 0.1676. After chat SFT a
   wrong image scores almost as well as the right one (gap +0.006): the chat model leans on question priors.
2. RUNNING 2026-12-28: our own SigLIP-style encoder from scratch, `siglip-s16` (section "Our own image
   encoder"). At step 9,500 of 11,124: R@1 0.135 / 0.165, zero-shot Imagenette 0.454 (SigLIP 2: 0.679 / 0.675 / 0.994).
3. QUEUED: attach it to d12 exactly like arm 1 (`attach-ownvit`): stage 1, stage 2, CORE, chat SFT, and the
   VQA test rerun on both models with the same script. Answers "how much does a homemade encoder cost us?"
4. LATER: a d12 that sees images from the start of pretraining; arms 2-3 (in-fusion, distilled) and the
   raw-patch control (section "Images in"); a test set where question priors fail; a `chat_cli` image path.

**Architecture: is it Qwen's design or its size?** (the Qwen3.5-0.8B comparison page, 2026-12-28)
5. QUEUED: four d12-sized A/B runs, same data, steps and learning rates as d12, scored against d12's val bpb
   0.8275 and CORE 0.1752 (`qwen-gate`, `qwen-deltanet`, `qwen-mtp`, `qwen-swiglu-set`; code `research/qwen/`).
   About 30 h each with full CORE, ~5 days in all. Note: the SwiGLU set is 277M against d12's 488M, because GQA
   also shrinks the value embeddings.
6. NEXT, after 5 (Wesley 2026-12-28): the size half of the question: the plain d12 recipe made bigger (more
   layers, wider), no Qwen pieces. Small gains in 5 and a big one here means size is the main gap.
7. Wesley's call, after 5-6: the tokenizer (keep 65K, or Qwen's 248K so a Qwen teacher can distill), then the
   long Qwen-shaped run (24 x 1024, the winning pieces), days to weeks of GPU.
   **Context window (Wesley, 2026-12-28): the long run matches Qwen's context, or as close as our size allows**
   (Qwen3.5-0.8B: 262,144 tokens; every WesleyGPT so far, LongContext included, is 2,048). To discuss before it
   starts: the usual recipe is pretraining at a short length, then a context-extension stage on long documents
   with a larger RoPE base (Qwen goes 4K -> 32K -> 256K, with YaRN to read past what it trained on). DeltaNet layers
   matter here: their memory stays flat, so only the 1-in-4 attention layers grow a cache (about 3 GB at 256K for
   Qwen's shape). On the 3060 the limit is training memory per sequence, not inference. Needs long-context
   evals (needle-in-a-haystack, RULER-style) and long documents that are fresh under the once-only rule.
   **Compute (estimate, 2026-12-29):** about 360M block parameters (d12 has 85M) on about 16B fresh tokens
   (20 per parameter, about 400 ClimbMix files against d12's 40) is roughly 40x d12's 23 h: about 5-6 weeks on
   the 3060, before the long-context stage. Ways down: fewer tokens (8B, about 3 weeks), or rented GPUs (one
   8xH100 node for most of a day, a few hundred dollars). Wesley's call.
   **Ready for it when:** 5 and 6 have answered which pieces and what size; the tokenizer is chosen with the
   reserved special tokens; the long-context plan and evals exist; our image and audio encoders have beaten or
   matched SigLIP 2 / Whisper (items 3 and 10), or we keep the borrowed ones for the first long run.

**Audio**
8. DONE 2026-12-28: e5, frozen Whisper ears, once-only joint run, live on MangumHub; WER 5.3%. Hears words, not tone.
9. QUEUED: our own audio encoder, stage 1 (AudioMAE-style, AudioSet + LibriSpeech) and stage 2 (CLAP-style
   clip-caption matching) (section "Our own audio encoder"). Jobs `audioenc-mae` (~15 h) then `audioenc-clap`
   (~16 h), after the Qwen3.5 arms; both download-bound.
10. NEXT: attach it to d12 like the Whisper ears and compare (WER, audio VIG gaps); then the deep-audio stages 3-4
    (reasoning data and synthetic questions written by the home Qwen4, which is off while the GPU is lent out;
    mixed photo + clip examples). Section "Audio in".
11. LATER: the encoder-free control (raw 40 ms chunks, one linear layer).

**Video**
12. LATER, not designed yet: video in. The natural first step is frames through the image encoder (a few per
    second, the same seam as images) plus the audio track through the audio encoder; Qwen3.5's vision tower
    already uses a temporal patch of 2 frames.

**Reasoning and chat**
13. LATER: identity/think/stitched sets in the vision chat mix.

**Special tokens (Wesley, 2026-12-28): every future tokenizer reserves real slots, never plain-text tags.**
A slot is one row in the embedding table and one in the output layer (768 numbers each at d12 size), so they
cost nothing worth saving. Found the same day: d12's own tokenizer (`mine/`, 65,536) already has
`<|think_start|>` / `<|think_end|>` as ids 65534-65535; they have never been trained on (pretraining never shows
them), so a think SFT on d12 only has to use them. The plain-text `<think>` tags belong to the older upstream
WesleyGPT (32,768). The "`<think>` as real special tokens" section below is about that older model.
Today's 11 specials: bos, user, assistant, python (the calculator tool), output, think (start/end each).
Reserve in the next tokenizer (the list follows what Qwen's tokenizer reserves; from memory, check its
tokenizer_config.json when building):
- `<|system_start|>`/`<|system_end|>` (nanochat folds the system prompt into the first user turn today)
- `<|tool_call_start|>`/`<|tool_call_end|>`, `<|tool_result_start|>`/`<|tool_result_end|>`: general tools, beside python/output
- `<|image_start|>`/`<|image_end|>`/`<|image|>`, `<|audio_start|>`/`<|audio_end|>`/`<|audio|>`,
  `<|video_start|>`/`<|video_end|>`/`<|video|>`: one placeholder id per media kind, so the hooks never borrow a text id
- `<|fim_prefix|>`/`<|fim_middle|>`/`<|fim_suffix|>`: fill-in-the-middle for code
- `<|pad|>`, and spare `<|reserved_0|>`... up to a round number (Llama 3 keeps 250 spare), so a later idea needs
  no retokenization

**Standing rules:** every example is shown once, across a model's whole history (section above). Expensive or
production-affecting runs need Wesley's go-ahead; while the queue holds the GPU, his apps use paid cloud models.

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
   Stages 1 and 2 built 2026-12-28 and queued on the PC: section "Our own audio encoder" below.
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

## Our own audio encoder (arm C, stages 1-2, built 2026-12-28)

**What:** `research/audioenc/` (run stacked as `vision+audio+siglip+audioenc`: it reuses siglip's ViT block,
sigmoid loss and text tower, and audio's ffmpeg decoder). A clip is its first 10.24 s at 16 kHz, a 128-band
log-mel spectrogram (Whisper's 25 ms window and 10 ms hop, Whisper's log scaling), cut into an 8 x 64 grid of
16 x 16 patches (AudioMAE's layout). Encoder: siglip's ViT-S blocks, 12 deep, 384 wide, 6 heads, learned
positions, **21.5M parameters**.
- **Stage 1, AudioMAE** (`--stage 1`, 25.0M with its decoder): 80% of each clip's 512 patches are hidden; a
  4-block, 256-wide decoder guesses them from the encoder's view of the other 102 (loss on hidden patches only,
  each normalised, MAE's norm_pix_loss). Filling in a bark, a laugh or a chord needs the sound itself, which is
  why it keeps what Whisper drops.
- **Stage 2, CLAP** (`--stage 2 --init <stage 1>`, 133M with the text tower, which is mostly lookup tables):
  siglip's recipe with the audio tower in place of the image tower, encoder learning rates x0.3 so captions do
  not wash out stage 1.
Muon for block matrices, AdamW for the rest, warmup 150 then cosine, batch 256, bf16, blocks recomputed in
backward (`--checkpoint-blocks`) so batch 256 fits in 12 GB; download is the limit, not compute.

**Data**, streamed (parquet read by plain HTTP range requests, one per row group: 3.0 MB/s against
HfFileSystem's 0.8 on the PC, same moment; tars as one stream), never stored:
- Stage 1: **AudioSet** unbal_train, first 125 of 870 files (`agkphysics/AudioSet`; ~250k clips, 694 h,
  344 GB: 44.1 kHz stereo FLAC, 1.4 MB a clip). Labels CC BY 4.0; the audio is YouTube's, research use only,
  never re-host. Plus **LibriSpeech train.other.500** (`openslr/librispeech_asr`, CC BY 4.0; 148,688 clips,
  31 GB). Together ~399k clips, 375 GB, 1,526 steps.
- Stage 2: **Freesound** clips with their titles and descriptions as captions (`Meranti/CLAP_freesound`,
  LAION-Audio-630K's `freesound_no_overlap`, which removed ESC-50, FSD50K, UrbanSound8K and Clotho; train_1:
  460 tars, ~236k clips, 334 GB). Per-clip licences: 232k CC0, 158k CC BY, 51k CC BY-NC, 9k sampling+,
  10k unknown, so research only. Plus the `CLAPv2/*` mirrors (the mirrors state no licence; these are the
  originals') of **AudioCaps** train (49k; CC BY-NC 4.0 per `OpenSound/AudioCaps`, audio from YouTube),
  **Clotho** train + valid (4.9k, first of its five captions; Freesound audio, captions from Tampere University:
  licence not checked), **MACS** train (3.6k; licence not checked) and **MusicCaps** (5.5k, captions CC BY-SA
  4.0, AudioSet audio). Research use only. ~300k pairs, 403 GB, 1,146 steps.
  Skipped: BBC Sound Effects (170 GB for 16k clips, almost all of it past our 10.24 s), FSD50K (Freesound,
  like the held-out sets), WavCaps (split zips, not streamable).
- Held out, never trained on: stage 1, 256 AudioSet eval clips (MAE loss with a fixed mask); stage 2, the
  first 1,000 Clotho test clips (recall@1/5 both ways); both stages, all 2,000 ESC-50 clips (`ashraq/esc50`,
  CC BY-NC 3.0): leave-one-fold-out 10-nearest-neighbour accuracy on the frozen mean-pooled vectors (no
  training, so it reads what the encoder already separates and compares across stages), and in stage 2
  zero-shot "This is a sound of {class}.". Known leak risk: Clotho and ESC-50 are Freesound, as is stage 2's
  Freesound set (its no-overlap copy guards against that) and Clotho train (disjoint from Clotho test by design).
- Once-only: every clip id goes into `data_used.json`; stage 2 starts from stage 1's ledger, so the file holds
  the encoder's whole history. AudioCaps and MusicCaps clips are AudioSet clips: stage 1 may have heard some
  without text, and under the rule (an example is the item with its own text) the captioned pair is new.

**Time, estimated** (download-bound; measured line ~7 MB/s while siglip also streams, 8.1 MB/s alone):
stage 1 ~375 GB = **~15 h** at 7 MB/s (13 h at 8); GPU ~31 GFLOP a clip (encoder on 102 patches, decoder on
512, recompute), under an hour of compute. Stage 2 ~403 GB = **~16 h**; ~95 GFLOP a clip, 1-2 h of compute.
ffmpeg decodes in 8 worker processes. Resuming re-downloads only the row groups and tars not yet shown.

**Queued** (`research/pc/jobs.txt`, after everything already there): `audioenc-mae` (`research/audioenc/pc/stage1.sh`)
then `audioenc-clap` (`stage2.sh`). Each skips finished work, resumes after a crash, and writes RESULT lines
(first and final held-out scores, last throughput line, clips shown, hours) to `~/queue/RESULTS.md`, curves
to `~/queue/figures/audioenc-{mae,clap}.png`, logs to `~/queue/audioenc/`. Checkpoints:
`~/.cache/nanochat-mine-research/vision+audio+siglip+audioenc/audioenc_checkpoints/audioenc-{mae,clap}/`.

**No reference numbers yet.** Published ones, for scale only (other data, far more of it): LAION-CLAP
(HTSAT, 630k pairs) zero-shot ESC-50 ~0.89-0.91; AudioMAE ViT-B ESC-50 fine-tuned 0.94. Expect ours far below.

**Stage 3, what remains: attach it to the d12 and compare with the Whisper ears (arm A, e5).**
Built: `scripts.audio_features --encoder <audioenc_checkpoints/audioenc-clap>` (run as the four-way stack)
writes our frames in Whisper's format, 384 wide at 6.25 a second (`EncoderFrames`, tested; longer clips are
read in back-to-back 10.24 s windows), so `audio_train` / `audio_eval` / `AudioStore` / `Ears` run unchanged.
Not built, to do in one job script modelled on `research/siglip/pc/attach.sh`:
1. Extract with our encoder exactly the folders e5 trained on (night3.sh's `clips` list, same `--skip`/`--limit`)
   plus `librispeech:test.clean` (500 clips for WER), with `--stack 1` (6.25 tokens a second; Whisper's arm
   uses 12.5, so ours costs half the sequence; try `--stack 1` first, it is the closer match).
2. The once-only rule across histories: the attached model's history is the d12's ledger plus the encoder's
   `data_used.json`. Stage 2 saw AudioCaps train captions, which e2-e5 also trained on as conversations; the
   d12 side refuses its own repeats already, but `audio_train` does not yet read the encoder's ledger: add the
   encoder folder to the ledger dirs it reads (one line where it calls `read_ledger`), so a clip+caption the
   encoder trained on is dropped, or record why it counts as new.
3. Run e5's recipe (`audio_train` stage 1 for the projector, then the joint stage) from the same start
   checkpoint, then `audio_eval` WER on the same 500 test clips, and the real/silence/shuffled audio losses
   it already prints. Compare with e5: WER 5.3%. Expect WER worse (no CTC/words objective), the
   silence/shuffled gaps on AudioCaps-style sound larger. An emotion probe (CREMA-D is ODbL, RAVDESS CC BY-NC-SA)
   is the measurement that would show the tone actually survives; not built.
4. Small fix first: `audio_train` prints hours as frames / 25 (`FRAMES_PER_SECOND`); with our 6.25 it
   under-reports 4x. Write `frames_per_second` into `info.json` and read it there.

Smoke-tested on the PC's CPU (2026-12-28, tiny 2-deep model, siglip-s16 streaming at the same time): 14 tests pass there; stage 1 ran 4 steps (held-out MAE 1.292 -> 1.279), saved every 2 and finished; its startup (16 AudioSet eval clips + all of ESC-50, ~1 GB) took 20 min on a ~1 MB/s contended line, so expect ~5 min of fixed startup per (re)start once the line is free. Stage 2 ran 4 steps from stage 1's checkpoint (8.6M at smoke size), saved and finished; its ledger carried stage 1's 48 clips on to 80, none repeated. The smoke caught a scoring bug: an untrained text tower maps every caption to one vector, and siglip's recall counted ties as hits (audio->text R@1 1.000 at step 0); ties now earn no credit. `audio_features --encoder <stage 2 folder>` wrote 8 LibriSpeech test clips in Whisper's format (frames 22-146 at stack 2, float16, silence row included). The PC venv lacked matplotlib (declared in pyproject); installed 3.10.9, so every queued plot step, siglip-curves included, can run. Not run on the GPU.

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
