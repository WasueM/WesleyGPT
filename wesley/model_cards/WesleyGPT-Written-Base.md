---
license: cc-by-nc-4.0
language:
- en
pipeline_tag: text-generation
datasets:
- karpathy/climbmix-400b-shuffle
tags:
- nanochat
- trained-from-scratch
- small-language-model
- consumer-gpu
---
<!-- Wesley wrote this -->

# WesleyGPT-Written-Base

A 488-million-parameter language model trained **from scratch on one RTX 3060**
in Wesley Mangum's home, on code he **typed by hand**. He retyped
[nanochat](https://github.com/karpathy/nanochat) line by line, with his own
comments, as a way to learn how it works
([the typed copy](https://github.com/WasueM/WesleyGPT/tree/wesley/nanochat-type-along/mine)),
then trained his own tokenizer and this model with it.

This is a text *continuer*, not a chat model: give it the start of a document
and it writes more.

## Load it

```bash
git clone https://github.com/WasueM/WesleyGPT && cd WesleyGPT
uv sync --extra cpu --extra release
```

```python
from wesleygpt.release import fetch_release, load_release
model, tokenizer = load_release(fetch_release("Wasue/WesleyGPT-Written-Base", "wesleygpt-written-base"))
```

It is not a `transformers` model, so `AutoModel` will not load it.

## Model and training

| | This model | [WesleyGPT-Base](https://huggingface.co/Wasue/WesleyGPT-Base) (upstream code) |
|---|---|---|
| Parameters | 487,588,322 (12 layers, width 768, 6 heads) | 286,261,730 (same shape) |
| Context | 2,048 tokens, sliding-window attention | same |
| Tokenizer | 65,536-token byte-level BPE, trained by the typed code | 32,768-token |
| Data | 1.62 billion tokens of [ClimbMix](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle) (3,096 steps × 524,288 tokens) | 1.32 billion (2,520 steps) |
| Compute | 20.7 h on 1× RTX 3060 12 GB | ~14 h |
| Validation loss | **0.8275 bits per byte** | 0.844 |

The two have the same transformer core (84.9M weights). The extra parameters
are all in the vocabulary-sized tables: the token embeddings, the value
embeddings and the output layer double with the vocabulary.

## License

**CC-BY-NC-4.0**, matching NVIDIA's
[Nemotron-ClimbMix](https://huggingface.co/datasets/nvidia/Nemotron-ClimbMix),
from which the pretraining data is derived. Free to use, share, and adapt with
credit, not commercially. The code is MIT.
