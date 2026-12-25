"""Regenerate the five data figures of the paper from the stored reports; a failed legibility check stops the run.

Usage (matplotlib >= 3.8): python figures/make_all.py
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for script in ("fig2_funnel.py", "fig_levers.py", "fig_regimes.py", "fig_ladder_cost.py", "fig_mechanism.py"):
    subprocess.run([sys.executable, str(HERE / script)], cwd=HERE, check=True)
