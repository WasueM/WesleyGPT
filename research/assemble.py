# Wesley wrote this
"""Build one runnable folder by choosing, file by file, whose code to use.

    experiments (research/<name>/)  >  Wesley's typed code (mine/)  >  upstream nanochat (repo root)

The folder holds only symlinks, so edits show up immediately and `ls -l` shows where each file
comes from. Real files on disk (not an import hook) also keep torchrun and worker processes working.
"""
import os
import shutil
from pathlib import Path

PACKAGES = ("nanochat", "scripts", "tasks")
BUILT_DIR = "research/.built"
SHARED_DATA = ("base_data_climbmix", "eval_bundle", "task_data")  # big downloads, safe to share


def stack_name(experiments, typed=()):
    name = "+".join(experiments) or "mine"
    return "~".join([name, *(Path(t).stem for t in sorted(typed))])


def _python_files(layer):
    return {p.relative_to(layer).as_posix(): p for package in PACKAGES for p in sorted((layer / package).rglob("*.py"))}


def choose(root, experiments, typed=()):
    """{relative path: (layer name, real file)} for the whole stack."""
    chosen = {path: ("upstream", file) for path, file in _python_files(root).items()}
    mine = _python_files(root / "mine")
    chosen.update({path: ("mine", file) for path, file in mine.items()})
    owner = {}
    for experiment in experiments:
        layer = root / "research" / experiment
        if not layer.is_dir():
            raise ValueError(f"no experiment named '{experiment}': expected the folder {layer}")
        for path, file in _python_files(layer).items():
            if path in owner:
                raise ValueError(f"{path} is replaced by both '{owner[path]}' and '{experiment}'; they cannot be stacked")
            owner[path] = experiment
            chosen[path] = (experiment, file)
    for path in typed:
        if path not in mine:
            raise ValueError(f"--typed {path}: there is no mine/{path}")
        chosen[path] = ("mine", mine[path])
    return chosen


def assemble(root, experiments, typed=()):
    """Link the chosen files into research/.built/<stack>/. Returns (folder, {path: layer name})."""
    chosen = choose(root, experiments, typed)
    folder = root / BUILT_DIR / stack_name(experiments, typed)
    for path, (_, file) in chosen.items():
        link = folder / path
        if link.is_symlink() and link.readlink() == file:
            continue  # leave good links alone: another run may be using this folder
        link.parent.mkdir(parents=True, exist_ok=True)
        link.unlink(missing_ok=True)
        link.symlink_to(file)
    for link in folder.rglob("*.py"):
        if link.relative_to(folder).as_posix() not in chosen:
            link.unlink()
    return folder, {path: layer for path, (layer, _) in chosen.items()}


def prepare_base_dir(shared, name):
    """A separate NANOCHAT_BASE_DIR per stack: datasets are linked, the tokenizer is copied once."""
    base = shared.with_name(f"{shared.name}-research") / name
    base.mkdir(parents=True, exist_ok=True)
    for entry in SHARED_DATA:
        if (shared / entry).exists() and not (base / entry).exists():
            os.symlink(shared / entry, base / entry)
    if (shared / "tokenizer").exists() and not (base / "tokenizer").exists():
        shutil.copytree(shared / "tokenizer", base / "tokenizer")
    return base
