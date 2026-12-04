"""Run this package's offline check from an extracted directory."""
import os
from pathlib import Path
import runpy
import sys

if not __debug__:
    raise SystemExit("Run with assertions enabled (omit -O).")

root = Path(__file__).resolve().parent
os.chdir(root)
sys.path.insert(0, str(root))
runpy.run_path(str(root / 'verify_decisions.py'), run_name="__main__")
