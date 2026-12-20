<!-- Wesley wrote this -->
# WesleyGPT: notes for coding agents

- `wesley/README.md` explains what this fork adds on top of nanochat; read it first.
- `wesley/TODO.md` is Wesley's list of experiments he wants to try. Add new
  ideas there, and move an entry out, with its result, once it has run.

## The `research` branch

- `mine/` is code Wesley types by hand to learn. Never edit it; agents work in `research/<experiment>/`.
- An experiment holds only the files it adds or replaces, at the same paths as `mine/`
  (`research/vision/nanochat/gpt.py` replaces `mine/nanochat/gpt.py`). Prefer a new file over
  replacing one of his: new files stack with other experiments, replacements can clash.
- `python -m research.run <experiment> [module args]` runs the mix; `research/run.py` has the usage.
- When Wesley has typed a piece himself, `--typed <path>` runs his version inside the experiment.
  Once it passes the experiment's tests, delete the research copy so his takes over.
- `type-through` gets only his typing; merge it into `research`, never the other way.
