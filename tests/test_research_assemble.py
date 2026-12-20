# Wesley wrote this
import subprocess
import sys

import pytest

from research.assemble import assemble, prepare_base_dir


def write(root, relative, text):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    for name in ("gpt", "engine", "fp8"):
        write(root, f"nanochat/{name}.py", f"who = 'upstream {name}'\n")
    write(root, "nanochat/__init__.py", "")
    write(root, "mine/nanochat/__init__.py", "")
    write(root, "mine/nanochat/gpt.py", "who = 'typed gpt'\n")
    write(root, "mine/nanochat/engine.py", "who = 'typed engine'\n")
    write(root, "research/vision/nanochat/gpt.py", "who = 'vision gpt'\n")
    write(root, "research/vision/nanochat/patches.py", "who = 'vision patches'\n")
    write(root, "research/gqa/nanochat/gpt.py", "who = 'gqa gpt'\n")
    write(root, "research/smear/nanochat/smear.py", "who = 'smear'\n")
    return root


def test_each_file_comes_from_the_first_layer_that_has_it(repo):
    _, sources = assemble(repo, ["vision"])
    assert sources["nanochat/gpt.py"] == "vision"
    assert sources["nanochat/patches.py"] == "vision"
    assert sources["nanochat/engine.py"] == "mine"
    assert sources["nanochat/fp8.py"] == "upstream"


def test_no_experiments_gives_the_typed_code_over_upstream(repo):
    _, sources = assemble(repo, [])
    assert sources["nanochat/gpt.py"] == "mine"


def test_typed_swaps_one_research_file_for_the_hand_typed_one(repo):
    _, sources = assemble(repo, ["vision"], typed=["nanochat/gpt.py"])
    assert sources["nanochat/gpt.py"] == "mine"
    assert sources["nanochat/patches.py"] == "vision"


def test_typed_file_that_does_not_exist_is_an_error(repo):
    with pytest.raises(ValueError, match="mine/nanochat/patches.py"):
        assemble(repo, ["vision"], typed=["nanochat/patches.py"])


def test_two_experiments_stack_when_their_files_differ(repo):
    _, sources = assemble(repo, ["vision", "smear"])
    assert (sources["nanochat/gpt.py"], sources["nanochat/smear.py"]) == ("vision", "smear")


def test_two_experiments_that_replace_the_same_file_are_refused(repo):
    with pytest.raises(ValueError, match=r"nanochat/gpt\.py.*vision.*gqa"):
        assemble(repo, ["vision", "gqa"])


def test_unknown_experiment_is_refused(repo):
    with pytest.raises(ValueError, match="visoin"):
        assemble(repo, ["visoin"])


def test_python_run_from_the_assembled_folder_imports_the_chosen_files(repo):
    folder, _ = assemble(repo, ["vision"])
    code = "from nanochat import gpt, engine, fp8; print(gpt.who, engine.who, fp8.who, sep='|')"
    out = subprocess.run([sys.executable, "-c", code], cwd=folder, capture_output=True, text=True, check=True).stdout
    assert out.strip() == "vision gpt|typed engine|upstream fp8"


def test_reassembling_drops_files_the_experiment_no_longer_has(repo):
    folder, _ = assemble(repo, ["vision"])
    (repo / "research/vision/nanochat/patches.py").unlink()
    assemble(repo, ["vision"])
    assert not (folder / "nanochat/patches.py").is_symlink()


def test_research_runs_never_write_over_the_typed_tokenizer(tmp_path):
    shared = tmp_path / "nanochat"
    write(shared, "tokenizer/tokenizer.pkl", "typed")
    write(shared, "base_data_climbmix/shard_0.parquet", "data")
    base = prepare_base_dir(shared, "vision")
    (base / "tokenizer/tokenizer.pkl").write_text("research")
    assert (shared / "tokenizer/tokenizer.pkl").read_text() == "typed"
    assert (base / "base_data_climbmix/shard_0.parquet").read_text() == "data"
    prepare_base_dir(shared, "vision")
    assert (base / "tokenizer/tokenizer.pkl").read_text() == "research"
