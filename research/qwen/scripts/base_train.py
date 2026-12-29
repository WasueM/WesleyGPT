# Wesley wrote this
"""His base_train.py (mine/scripts/base_train.py, run unchanged) with the Qwen3.5 switches added:

    python -m research.run qwen scripts.base_train --depth 12 --num-iterations 3096 --attn-gate
    python -m research.run qwen scripts.base_train --depth 12 --num-iterations 3096 --layer-pattern DDDA
    python -m research.run qwen scripts.base_train --depth 12 --num-iterations 3096 --mtp-weight 0.3
    python -m research.run qwen scripts.base_train --depth 12 --num-iterations 3096 --swiglu --zero-centred-norm --rope-fraction 0.25 --n-kv-head 2

Each switch goes into every GPTConfig his script builds, so the checkpoint's meta records it and base_eval rebuilds
the same model. That includes the d12 he sizes the run against, so batch size, learning rates and weight decay come
out exactly as they did for d12; --num-iterations 3096 then gives d12's token count, since his default would size the
run from this model's own parameter count.
"""
import argparse
import runpy
import sys
from pathlib import Path

import nanochat.gpt as gpt

HIS_SCRIPT = Path(__file__).resolve().parents[3] / "mine" / "scripts" / "base_train.py"


def parse_switches(argv):
    """({config field: value} for the switches given, the arguments left for his script)."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--attn-gate", action="store_true", default=None)
    parser.add_argument("--layer-pattern", type=str)
    parser.add_argument("--mtp-weight", type=float)
    parser.add_argument("--swiglu", action="store_true", default=None)
    parser.add_argument("--zero-centred-norm", action="store_true", default=None)
    parser.add_argument("--rope-fraction", type=float)
    parser.add_argument("--n-kv-head", type=int)
    switches, rest = parser.parse_known_args(argv)
    return {name: value for name, value in vars(switches).items() if value is not None}, rest


def with_switches(config_class, switches):
    def build(**fields):
        return config_class(**{**fields, **switches})  # the switches win: his script passes n_kv_head = n_head itself
    return build


if __name__ == "__main__":
    switches, rest = parse_switches(sys.argv[1:])
    print(f"Qwen3.5 switches: {switches or 'none (this is his d12)'}", flush=True)
    gpt.GPTConfig = with_switches(gpt.GPTConfig, switches)
    sys.argv = [str(HIS_SCRIPT), *rest]
    runpy.run_path(str(HIS_SCRIPT), run_name="__main__")
