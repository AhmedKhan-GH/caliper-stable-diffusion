"""Managed capture entry point."""

from pathlib import Path
import runpy
import sys
from types import ModuleType


def test_managed_capture_uses_package_entry_point(monkeypatch):
    calls = []
    capture = ModuleType("caliper_diffusion.capture")
    capture.main = lambda: calls.append(sys.argv[1:])
    monkeypatch.setitem(sys.modules, "caliper_diffusion.capture", capture)
    monkeypatch.setattr(sys, "argv", ["capture.py", "--with-daam", "--no-export"])
    script = Path(__file__).resolve().parents[1] / "scripts" / "capture.py"
    runpy.run_path(str(script), run_name="__main__")
    assert calls == [["--with-daam", "--no-export"]]
