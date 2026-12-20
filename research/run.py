# Wesley wrote this
"""Run any nanochat script on a chosen mix of research, typed and upstream code.

    python -m research.run mine scripts.base_train --depth 4        # typed code only
    python -m research.run vision scripts.base_train --depth 4      # with the vision experiment
    python -m research.run vision+gqa scripts.base_train            # two experiments together
    python -m research.run vision --typed nanochat/gpt.py scripts.base_train   # his gpt.py, the rest of vision
    python -m research.run vision                                   # only show whose file is used

Run it from the WesleyGPT root. Checkpoints and tokenizers go to <NANOCHAT_BASE_DIR>-research/<stack>/.
"""
import argparse
import os
import sys
from pathlib import Path

from research.assemble import assemble, prepare_base_dir, stack_name

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stack", help="'mine', or experiment names joined by '+'")
    parser.add_argument("--typed", action="append", default=[], metavar="PATH", help="use mine/PATH instead of the experiment's version")
    parser.add_argument("module", nargs="?", help="for example scripts.base_train")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="passed to the module")
    options = parser.parse_args()

    experiments = [] if options.stack == "mine" else options.stack.split("+")
    try:
        folder, sources = assemble(ROOT, experiments, options.typed)
    except ValueError as error:
        raise SystemExit(f"error: {error}")
    for layer in [*experiments, "mine", "upstream"]:
        print(f"{layer:>10}: {' '.join(path for path, source in sources.items() if source == layer)}")
    if options.module is None:
        return

    shared = Path(os.environ.get("NANOCHAT_BASE_DIR") or Path.home() / ".cache" / "nanochat")
    base = prepare_base_dir(shared, stack_name(experiments, options.typed))
    print(f"{'saves to':>10}: {base}", flush=True)
    os.chdir(folder)
    os.execve(sys.executable, [sys.executable, "-m", options.module, *options.args], {**os.environ, "NANOCHAT_BASE_DIR": str(base)})


if __name__ == "__main__":
    main()
