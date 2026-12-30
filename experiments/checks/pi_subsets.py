"""Within-question randomness Pi on all questions (Section 4.2) and on the high-effort subset (the screen table of the
supplement). Read-only, no API calls. Same isolation as ladder_clustered.py (cache redirected to a temporary copy, no
bytecode), so nothing in the repository is written.

    python3 experiments/checks/pi_subsets.py

Pi = E_q[p_q(1-p_q)] with the unbiased k/(k-1) correction from the single-agent samples of each distinct question;
rho = 1 - Pi / (pbar(1-pbar)); d ln Pi (minimal -> high) = polarization ln((1-rho_h)/(1-rho_m)) + ceiling
ln(pbar_h(1-pbar_h) / pbar_m(1-pbar_m)).
"""
import sys
sys.dont_write_bytecode = True

import contextlib
import io
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AN = ROOT / "analysis"
for p in (str(AN), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
import common as K          # noqa: E402
_TMP = Path(tempfile.mkdtemp(prefix="pi_subsets_"))
shutil.copytree(AN / "cache", _TMP / "cache")
K.CACHE = _TMP / "cache"
import ladder as L          # noqa: E402
L.MV_CACHE = K.CACHE / "mv_classes.json"


def stats(sa, ctxs=None):
    qs = [x["scores"] for (c, q), x in sa.items() if ctxs is None or c in ctxs]
    ps = np.array([v.mean() for v in qs]); ks = np.array([len(v) for v in qs], float)
    pi = float(np.mean(ps * (1 - ps) * ks / (ks - 1))); pb = float(ps.mean())
    return dict(n=len(qs), acc=pb, Pi=pi, rho=1 - pi / (pb * (1 - pb)))


scr = json.loads((ROOT / "results" / "screen.json").read_text())
for fold in ("M", "C", "Q"):
    sub = {x["ctx"] for cell in scr["cells"] if cell["model"] == "nano" and cell["fold"] == fold
           and cell["effort"] == "high" for x in cell["contexts"]}
    res = {}
    for eff in ("minimal", "low", "medium", "high"):
        with contextlib.redirect_stdout(io.StringIO()):
            sa, _ = L.sa_units(fold, eff)
        res[eff] = (stats(sa), stats(sa, sub))
        f, s = res[eff]
        print(f"{fold} {eff:8s} all: n={f['n']} acc={f['acc']:.3f} Pi={f['Pi']:.4f} rho={f['rho']:.3f} | "
              f"high-effort subset: n={s['n']} acc={s['acc']:.3f} Pi={s['Pi']:.4f} rho={s['rho']:.3f}")
    for name, i in (("all", 0), ("subset", 1)):
        lo, hi = res["minimal"][i], res["high"][i]
        dpi = math.log(hi["Pi"] / lo["Pi"]); dpol = math.log((1 - hi["rho"]) / (1 - lo["rho"]))
        dce = math.log(hi["acc"] * (1 - hi["acc"]) / (lo["acc"] * (1 - lo["acc"])))
        print(f"  {fold} {name}: d ln Pi = {dpi:+.2f} = polarization {dpol:+.2f} + ceiling {dce:+.2f}")
shutil.rmtree(_TMP, ignore_errors=True)
