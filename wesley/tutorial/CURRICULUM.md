<!-- Wesley wrote this -->
# Rebuilding nanochat by hand

Wesley types upstream nanochat (commit `92d63d4`) into `mine/`, one lesson at a
time, with his own comments and his own design changes. `check.py` compares each
file with upstream, ignoring comments:

    .venv/bin/python -m wesley.tutorial.check mine/nanochat/<file>.py

Run his code from inside `mine/` (`cd mine && ../.venv/bin/python ...`) so his
`nanochat` package is the one imported.

## Stages

| Part | Files | Status |
|---|---|---|
| 0 | `common.py` (grows as later parts need it) | done (finished in 5a; the 3060 rows are his addition) |
| 1 | `tokenizer.py`, `tok_train.py`, `tok_eval.py` | done (tok_eval skipped) |
| 2 | `dataset.py`, `dataloader.py` | done |
| 3 | `flash_attention.py`, `gpt.py` | done (`setup_optimizer` and the optim import wait for Part 4) |
| 4 | `optim.py` (Muon + AdamW): 4a the two update kernels, 4b the `MuonAdamW` class plus `setup_optimizer` in `gpt.py` | done |
| 5 | 5a the rest of `common.py` plus `loss_eval.py`; 5b `checkpoint_manager.py`; 5c `base_train.py`: first training run, a tiny model on the Mac | done (the d6 Mac run is his to launch) |
| 6 | `engine.py` (KV cache), `chat_cli.py`, plus the Engine import in `base_train.py` | done (`chat_cli` untested until a checkpoint exists) |
| 7 | 7a `core_eval.py` (the CORE benchmark scorer); 7b `base_eval.py` plus the `evaluate_core` import in `base_train.py` | done (full CORE is slow on the Mac's GPU: a PC job) |
| 8 | 8a `render_conversation` and friends in `tokenizer.py`; then `tasks/*`, `execution.py`, `chat_sft.py`, `chat_eval.py` | in progress |
| 9 | `chat_rl.py` | |
| 10 | `fp8.py`, `infer_bench`, tests, `runs/*.sh`, the real d12 on the PC (only with Wesley's go-ahead) | |
| Finale | WesleyGPT's own additions: think tokens, identity, stitched long chats | |
| 11 | Long context (below) | after everything above trains and runs |

## Design changes Wesley has made

- `<|think_start|>` / `<|think_end|>` added to `SPECIAL_TOKENS`. Part 8 types
  upstream's `render_conversation` unchanged; wiring them in is a finale
  decision. Note that WesleyGPT itself writes `<think>` as plain text
  (`wesleygpt/think.py`), not as special tokens.
- Digits split one at a time (`\p{N}` instead of `\p{N}{1,2}`), as Qwen and
  Gemma do.
- Vocabulary of 65,536 (2^16) instead of 32,768. On the Mac's depth-6 model this
  makes the embedding tables about 50M parameters against about 11M in the
  transformer blocks.

Because of the first two changes, upstream's d12 checkpoints cannot load with his
tokenizer; he trains his own.

## Sizing for the PC (RTX 3060, 12 GB)

**Decided 2026-10-15:** train the standard d12 first (`GPTConfig` back to
upstream's shape, keeping the 65,536 vocab) to prove the code works, then
make the scale-up decision with real numbers. d16 (about 5.5 days) is the
biggest sensible size; the 32-layer draft was rejected (does not fit, about
17 days).

Estimated 2026-10-14 on the Mac (meta-device model, saved-tensor count, eager
mode, no `torch.compile`), so a real probe on the PC must confirm it. Budget
used: 10.5 GB usable; speed assumed 10 TFLOP/s sustained (bf16 on a 3060 tops
out near 25). Training length is upstream's default, 12 tokens per scaling
parameter. All rows use the 65,536 vocab and 2,048 context.

| Model | Total params | Blocks | Value emb. | Fixed memory | Rows of 2,048 per step | Tokens | Time |
|---|---|---|---|---|---|---|---|
| Wesley's draft: 32 layers, 1024 wide, 8 heads, kv 2 | 755M | 352M | 268M | 7.4 GB | 0 (does not fit) | 5.0B | ~17 days |
| **d12, standard (the first run)** | 488M | 85M | 302M | 4.3 GB | 2 | 1.6B | ~1.7 days |
| d12, kv 2 | 277M | 75M | 101M | 2.7 GB | 2 | 1.5B | ~1.5 days |
| d16, kv 2 | 445M | 176M | 134M | 4.5 GB | 1 | 2.9B | ~5.5 days |
| d16, kv 2, no value emb. | 310M | 176M | 0 | 3.5 GB | 2 | 2.9B | ~5.5 days |

Time grows with the square of size (more parameters, and more tokens to train
them), so time, not memory, is the real limit. On 2026-10-14 the 3060 was full
(about 11.7 GB) with a running WesleyGPT `chat_sft` job
(`d12-think-longcontext-v3`); the GPU has to be free before any pretraining.

## Part 11: long context

Agreed 2026-10-14. It is an experiment on top of a working model, not a change
to the main run: train at 2K first (512 on the Mac), then extend.

**Why nanochat stops at 2K.** Three costs grow with context length:

- **Compute.** Attention adds about 0.23 GFLOPs per token at 2K on top of
  about 0.5 for the rest of d12, but about 14.5 at 128K, so each token costs
  roughly 30x more.
- **Data.** Most web pages are short, so a long training row is mostly
  unrelated pages glued together, which teaches nothing about long-range
  reading.
- **Positions.** Rotary position encoding (the rotation that tells attention how
  far apart two tokens are) only works for distances seen in training.
  `rotary_seq_len` is 10x `sequence_len`, and generating past it is an assert.

**What Qwen3.5 and Gemma 4 do instead** (from their configs on the PC): train
short, then run a short context-extension stage with a much larger rotary base
(10,000,000 and 1,000,000, against nanochat's 100,000), and make long context
cheap. Only 1 layer in 4 (Qwen) or 1 in 5 (Gemma) uses full attention, and both
share key/value heads (GQA: 8 query heads to 2, and 8 to 1).

**The stage, as four changes, each measured on its own:**

1. **Rotary base.** Raise `base` in `_precompute_rotary_embeddings` (100K
   toward 1M–10M) so far-apart positions stay distinguishable.
2. **Continue training at 8K–32K on long documents.** Use books, whole code
   files and long articles, not web pages. Resume from the 2K base checkpoint
   with `--max-seq-len` raised; a smaller learning rate is the usual choice.
3. **GQA.** `base_train.py` hard-codes `n_kv_head=num_heads`; add a
   `--n-kv-head` flag. d12 has 6 heads, so 6, 3, 2 or 1 are allowed. With
   6 to 1, a 128K KV cache drops from about 4.8 GB to about 0.8 GB per chat.
4. **More sliding-window layers.** For example, `SSSSL`. `S` layers see a
   quarter of the context (rounded up to a multiple of 128), so their cost
   stops growing. Note that upstream's `--window-pattern` help text says
   "half"; the code says a quarter.

**How to tell it worked:**

- Validation bits per byte on long documents, measured at positions far into
  the text, should fall as the model gets more context.
- A needle-in-a-haystack test: hide a fact early in a long text and ask for it
  at the end.
- Short-context scores (CORE, ChatCORE) should not get worse.

**It connects to** the finale's stitched long chats: that data is a natural
source of long, coherent conversations.

## Possible future knobs

Bigger design changes worth trying once the model trains end to end. Each
replaces part of the architecture, so each is its own experiment with a
before/after comparison, not a tweak to the main run.

### Linear attention (Gated DeltaNet)

Replace some attention layers with layers that keep a fixed-size memory matrix
instead of a KV cache that grows with every token. Each token writes into the
memory and reads from it; the "gated" part lets old memories fade, and the
"delta rule" part overwrites what was stored under a key instead of piling on.
This is what 3 of every 4 layers in Qwen3.5 are (`linear_attention` in its
config).

- **For:** memory and per-token cost stay constant however long the text, which
  is what makes long context (Part 11) cheap.
- **Against:** worse at exact recall (copying a phone number from 10K tokens
  back), which is why everyone keeps some full-attention layers. At 2K the speed
  gain is small, since attention is not most of the cost there. Fast kernels
  (`flash-linear-attention`) are CUDA/Triton only, so on the Mac it would be a
  slow pure-PyTorch version. `engine.py` needs a fixed state cache alongside the
  KV cache.
- **Shape of the experiment:** keep the `L` layers, swap `S` layers for Gated
  DeltaNet, train on the PC, and compare at 2K and at long context.

### Mamba (selective state space model)

Same goal by a different route: a running hidden state updated at every token,
`h = A·h + B·x`, read out as `y = C·h`. The idea comes from signal processing,
and "selective" means A, B and C depend on the current token, so the model
chooses what to keep and what to forget. Mamba-2 showed this is mathematically
a form of linear attention with a decay, so the two families have largely
merged. Production hybrids include Jamba (AI21) and Nemotron-H (NVIDIA).

- **For and against:** the same as linear attention, plus a short convolution
  (each token mixes with its last few neighbours) inside each block. Kernels
  (`mamba-ssm`) are CUDA only.
- **Shape of the experiment:** the same hybrid swap as above, so the two can be
  compared directly.

### Small levers from Lesson 3b (`gpt.py` part 1)

Each is a few lines and a before/after training comparison.

- **MLP shape.** Width multiplier (`4 *`; Qwen uses 3x) and activation
  (ReLU² with 2 matrices; Qwen's SwiGLU and Gemma's gated GELU add a third
  "gate" matrix, about 50% more MLP parameters, usually slightly better).
- **Learnable attention sharpness.** Replace the hand-tuned `q * 1.2`, `k * 1.2`
  (upstream's own comment: "TODO think through better") with one learnable
  number per head. It is a scalar, so it goes to AdamW in `setup_optimizer`.
- **Learnable norm weights.** nanochat's `norm` has no parameters; Qwen and
  Gemma learn a per-dimension scale in every RMSNorm, including on q and k.
- **Partial rotary.** Rotate only the first 25% of each head and leave the
  rest position-free, as Qwen3.5 and Gemma 4 do. About a third of each d12
  head is already nearly still (the slow pairs turn under 1 radian across
  2,048 tokens), so the gain should show mostly at long context (Part 11).
- **Value-embedding layout and cost.** Which layers get one (every other, first
  half, last half, last only, none) and a smaller VE vocabulary. Each table is
  vocab x kv_dim, so with a 65,536 vocab they can outweigh the transformer
  blocks; GQA shrinks them because kv_dim shrinks.
- **ve gate input.** The gate reads 12 of the token's numbers; try more, or all.
- **GQA (`n_kv_head`).** Also part of Part 11's plan; fewer KV heads shrink the
  KV cache and the value embeddings.

### Chat format (from Lesson 8a)

Wesley wants these; each changes `render_conversation` (and the Engine for the
last two), so each is its own before/after experiment.

- **A real system message.** Today a system message is glued onto the first
  user message with a blank line. Instead add `<|system_start|>` /
  `<|system_end|>` (mask 0) the way Qwen and Gemma keep a separate system role,
  so persona instructions stay apart from the user's words.
- **Real `<think>` tokens.** Wire `<|think_start|>` / `<|think_end|>` (already in
  his `SPECIAL_TOKENS`) in as a new assistant part type, mask 1, so the model
  learns to reason before answering. WesleyGPT itself writes `<think>` as plain
  text (`wesleygpt/think.py` says why: a new token starts untrained); compare the
  two.
- **Tool calls.** Go beyond the calculator: a general tool-call part (name plus
  arguments, as Qwen's `<tool_call>{json}</tool_call>`), the result forced back
  in with mask 0 exactly like `python_output`, and an Engine that runs the
  named tool instead of only `use_calculator`.

### Context length is set in one place, except one

`base_train --max-seq-len` sets `sequence_len`; it is saved in the checkpoint and
every later stage reads it from there (`chat_sft` inherits it, `base_eval` reads
it, the Engine uses `config.sequence_len`). The one exception is
`render_conversation(..., max_tokens=2048)`: `chat_sft` calls it with the default,
so a model trained at 4,096 would still have every SFT conversation silently cut
at 2,048. Planned fix when we type `chat_sft.py`: pass
`max_tokens=args.max_seq_len + 1`. Longer context itself is Part 11.
