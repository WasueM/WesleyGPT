# Wesley wrote this
"""Compare a file you typed in mine/ with upstream nanochat, piece by piece, ignoring comments.

    .venv/bin/python -m wesley.tutorial.check mine/nanochat/common.py

Each function, method, class-level statement and top-level name is compared as code (its syntax
tree), so your own comments, docstrings and spacing never count as differences. Every piece is
one of: match, differs (with both versions shown), todo (not typed yet) or extra (yours only).
"Differs" is either a typo or a change you meant to make; the checker cannot tell which.
"""
import ast
import difflib
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

UPSTREAM_COMMIT = "92d63d4"  # the nanochat commit WesleyGPT forked (wesley/README.md)
MINE_DIR = "mine"
ICONS = {"match": "✅", "differs": "✏️ ", "todo": "⬜", "extra": "➕"}


@dataclass
class Result:
    name: str
    status: str
    diff: str = ""


def _is_bare_string(node):
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


def _without_docstring(body):
    """Drop every bare string statement: the docstring, and section notes written as strings between definitions."""
    return [node for node in body if not _is_bare_string(node)]


def _statement_name(node, taken):
    """A stable name for a statement: its def/class name, assigned name, or its first line of code."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        name = node.name
    elif isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        name = ", ".join(ast.unparse(t) for t in targets)
    else:
        name = ast.unparse(node).splitlines()[0]
    while name in taken:  # the same line twice (e.g. two identical imports) stays two pieces
        name += "'"
    return name


def _pieces(source):
    """{name: code} for every top-level statement, with each class split into its own statements."""
    pieces = {}
    for node in _without_docstring(ast.parse(source).body):
        name = _statement_name(node, pieces)
        if isinstance(node, ast.ClassDef):
            shell = ast.ClassDef(name=node.name, bases=node.bases, keywords=node.keywords, body=[ast.Pass()],
                                 decorator_list=node.decorator_list, type_params=getattr(node, "type_params", []))
            pieces[name] = ast.unparse(shell)
            members = {}
            for member in _without_docstring(node.body):
                member_name = _statement_name(member, members)
                members[member_name] = _code(member)
            pieces.update({f"{name}.{m}": code for m, code in members.items()})
        else:
            pieces[name] = _code(node)
    return pieces


def _code(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        node.body = _without_docstring(node.body) or [ast.Pass()]
    return ast.unparse(node)


def compare(upstream_source, mine_source):
    """One Result per piece, in upstream order, then anything only you wrote."""
    upstream, mine = _pieces(upstream_source), _pieces(mine_source)
    results = []
    for name, code in upstream.items():
        if name not in mine:
            results.append(Result(name, "todo"))
        elif mine[name] == code:
            results.append(Result(name, "match"))
        else:
            diff = difflib.unified_diff(code.splitlines(), mine[name].splitlines(),
                                        "upstream", "yours", lineterm="")
            results.append(Result(name, "differs", "\n".join(diff)))
    results += [Result(name, "extra") for name in mine if name not in upstream]
    return results


def upstream_source(mine_path):
    """The upstream file that mine/<path> rebuilds, read from git at UPSTREAM_COMMIT."""
    relative = Path(mine_path).resolve().relative_to(Path(MINE_DIR).resolve())
    shown = subprocess.run(["git", "show", f"{UPSTREAM_COMMIT}:{relative.as_posix()}"],
                           capture_output=True, text=True)
    if shown.returncode != 0:
        raise SystemExit(f"no upstream file for {mine_path} at {UPSTREAM_COMMIT}: {shown.stderr.strip()}")
    return shown.stdout


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m wesley.tutorial.check mine/<path>.py  (run from the WesleyGPT root)")
    path = sys.argv[1]
    results = compare(upstream_source(path), Path(path).read_text())
    for result in results:
        print(f"{ICONS[result.status]} {result.name}")
        if result.diff:
            print("\n".join("      " + line for line in result.diff.splitlines()))
    counts = {status: sum(r.status == status for r in results) for status in ICONS}
    print(" · ".join(f"{n} {status}" for status, n in counts.items() if n))


if __name__ == "__main__":
    main()
