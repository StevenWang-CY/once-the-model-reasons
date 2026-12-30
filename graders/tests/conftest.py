import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))          # repository root -> `import graders`
PYDEPS = HERE.parents[1] / "outputs/graders/pydeps"  # local Math-Verify install (see README)
if PYDEPS.exists():
    sys.path.insert(0, str(PYDEPS))
