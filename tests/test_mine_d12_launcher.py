# Wesley wrote this
"""train.sh must resume from the newest COMPLETE checkpoint: a crash mid-save leaves a partial one."""
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "wesley/pc/mine-d12/train.sh"


def resume_step(home, complete=(), partial=()):
    python = home / "mine-d12/code/.venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/bash\necho "$@"\n')
    python.chmod(0o755)
    ckpt = home / ".cache/nanochat-mine/base_checkpoints/d12"
    ckpt.mkdir(parents=True)
    for step in [*complete, *partial]:
        (ckpt / f"meta_{step:06d}.json").write_text("{}")
        (ckpt / f"model_{step:06d}.pt").write_text("x")
    for step in complete:
        (ckpt / f"optim_{step:06d}_rank0.pt").write_text("x")
    out = subprocess.run(["bash", str(SCRIPT), "real"], env={"HOME": str(home), "PATH": "/usr/bin:/bin"},
                         capture_output=True, text=True, check=True).stdout.split()
    return int(out[out.index("--resume-from-step") + 1])


@pytest.mark.parametrize("complete, partial, expected", [
    ((), (), -1),
    ((500, 1000), (), 1000),
    ((500, 1000), (1500,), 1000),
    ((), (500,), -1),
])
def test_resumes_from_newest_complete_checkpoint(tmp_path, complete, partial, expected):
    assert resume_step(tmp_path, complete, partial) == expected
