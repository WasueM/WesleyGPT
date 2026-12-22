# Wesley wrote this
"""The Cloud Run image installs a hand-written package list, not pyproject.

A package the serving code imports but the Dockerfile never installs works on
every dev machine (where something else pulled it in) and fails only in
production. That shipped once: safetensors, which loads release models, 500'd
the first chat with wesleygpt-written-d12-base. This walks every import
reachable from the image's entry point, including imports inside functions,
and checks each third-party one is installed.
"""

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = {"wesleygpt", "nanochat"}

# Reachable in the source but never run inside the image.
NOT_NEEDED = {
    "kernels": "Flash Attention 3 kernels load only on a CUDA GPU; the image is CPU-only",
    "huggingface_hub": "only downloads releases; the image has its weights baked in",
    "starlette": "installed by fastapi",
}


def entry_module():
    cmd = re.search(r'CMD \["python", "-m", "([\w.]+)"\]', (ROOT / "Dockerfile").read_text())
    assert cmd, "Dockerfile CMD is no longer `python -m <module>`; update this test"
    return cmd.group(1)


def third_party_imports(start):
    found, seen, todo = {}, set(), [start]
    while todo:
        mod = todo.pop()
        path = ROOT / (mod.replace(".", "/") + ".py")
        if mod in seen or not path.exists():
            continue
        seen.add(mod)
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                # `from wesleygpt import release` names a submodule, not just a package.
                names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            for name in names:
                top = name.split(".")[0]
                if top in LOCAL:
                    todo.append(name)
                elif top not in sys.stdlib_module_names:
                    found.setdefault(top, mod)
    return found


def installed_in_image():
    quoted = re.findall(r'"([A-Za-z0-9_.\-]+)[<>=+\[]', (ROOT / "Dockerfile").read_text())
    return {name.lower().replace("-", "_") for name in quoted}


def test_every_package_the_server_imports_is_installed_in_the_image():
    missing = {
        pkg: where
        for pkg, where in third_party_imports(entry_module()).items()
        if pkg not in NOT_NEEDED and pkg.lower() not in installed_in_image()
    }
    assert not missing, f"imported by the server but not installed in the Dockerfile: {missing}"


def test_the_walk_reaches_function_level_imports():
    # The bug this file exists for hid in an import inside a function.
    assert "safetensors" in third_party_imports(entry_module())
