# Wesley wrote this
"""Write data_used.json for a checkpoint trained before ledgers existed, so the once-only rule can hold
for everything trained from it.

It marks every training example of the folders given as shown: older runs looped their data, so every
item was shown. It does not mark the held-out files, which no run trains on.

    python -m research.run vision+audio scripts.seed_ledger --out <checkpoint dir> \\
        --image-features <folders> --audio-features <folders> --pretraining-files 40 --inherit <parent dirs>
"""
import argparse
import os

from nanochat.audio import AudioStore
from nanochat.vision import FeatureStore, read_ledger, write_ledger

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--out", required=True, help="the checkpoint folder the ledger describes")
parser.add_argument("--image-features", nargs="*", default=[])
parser.add_argument("--audio-features", nargs="*", default=[])
parser.add_argument("--pretraining-files", type=int, default=0, help="pretraining parquet files read, counted from the first")
parser.add_argument("--inherit", nargs="*", default=[], help="checkpoint folders with ledgers this one was trained from")
args = parser.parse_args()

path = os.path.join(args.out, "data_used.json")
assert not os.path.exists(path), f"{path} exists; a ledger is history and is never overwritten"
ledger = read_ledger(args.inherit) if args.inherit else {"ids": set(), "pretraining_files": 0}
ledger["pretraining_files"] = max(ledger["pretraining_files"], args.pretraining_files)
stores = []
if args.image_features:
    stores.append(FeatureStore(args.image_features))
if args.audio_features:
    stores.append(AudioStore(args.audio_features))
for store in stores:
    ledger["ids"].update(store.ids[i] for i in store.train)
write_ledger(args.out, ledger)
print(f"{path}: {len(ledger['ids']):,} examples, {ledger['pretraining_files']} pretraining files")
