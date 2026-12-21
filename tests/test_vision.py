# Wesley wrote this
# The vision tests need nanochat to be his typed copy plus research/vision, which only the
# overlay gives, and this pytest process has already imported the upstream nanochat.
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_vision_suite_passes_on_the_typed_code(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "research.run", "vision", "pytest", "-q", "-p", "no:cacheprovider", str(ROOT / "research/vision/tests")],
        check=False, cwd=ROOT, env={"PATH": "/usr/bin:/bin", "NANOCHAT_BASE_DIR": str(tmp_path / "nanochat")}, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
