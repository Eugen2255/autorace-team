"""Starts the wheel test of 24 December, which has replaced the one of 22 December.

The old one said ALL STEPS DONE before the motors were off, and Ctrl+C could leave them on.
"""

from pathlib import Path
import runpy


runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "2026-12-24-bench" / "wheels.py"), run_name="__main__")
