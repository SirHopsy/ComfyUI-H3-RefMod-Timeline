"""pytest entry point for the two test scripts.

    pytest tests                                   # the pure-logic tests
    COMFYUI_PATH=<ComfyUI folder> pytest tests     # also the mock run

The mock run needs torch and ComfyUI, so it uses COMFYUI_PYTHON (ComfyUI's own python.exe) when set, else the Python
running pytest.
"""
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def _run(script, *args, python=sys.executable):
    r = subprocess.run([python, "-I", os.path.join(HERE, script), *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]


def test_logic():
    _run("test_logic.py")


@pytest.mark.skipif(not os.environ.get("COMFYUI_PATH"), reason="set COMFYUI_PATH to a ComfyUI folder for the mock run")
def test_run_mock():
    _run("test_run_mock.py", os.environ["COMFYUI_PATH"], python=os.environ.get("COMFYUI_PYTHON") or sys.executable)
