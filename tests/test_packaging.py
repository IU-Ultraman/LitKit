import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv to build the wheel")
def test_installed_wheel_loads_model_registry(tmp_path):
    """The registry must ship inside the wheel, not only exist in the repo checkout."""
    subprocess.run(["uv", "build", "--wheel", "-o", tmp_path, ROOT], check=True, capture_output=True)
    [wheel] = tmp_path.glob("*.whl")
    assert {"litkit/config/registry.yaml", "litkit/config/providers.yaml"} <= set(
        zipfile.ZipFile(wheel).namelist()
    )

    venv = tmp_path / "venv"
    subprocess.run(["uv", "venv", "-q", venv], check=True, capture_output=True)
    python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    subprocess.run(["uv", "pip", "install", "-q", "--python", python, wheel], check=True, capture_output=True)
    out = subprocess.run(
        [python, "-c", "from litkit import llm; print(len(llm.load_models()))"],
        cwd=tmp_path,  # outside the repo, so only the installed package is importable
        check=True,
        capture_output=True,
        text=True,
    )
    assert int(out.stdout) > 0
