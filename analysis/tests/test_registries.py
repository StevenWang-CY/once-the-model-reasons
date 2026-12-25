"""The two job-set registries: analysis/jobsets.json, which every analysis reads, and analysis/jobsets_pilot.json,
the settings of the pilot validation of Section 5.  Run:  python -m pytest analysis/tests -q"""
import json
import subprocess
import sys
from pathlib import Path

AN = Path(__file__).resolve().parents[1]


def key(e):
    return (e["lever"], e["effort"], e.get("model", "nano"), e["fold"], bool(e.get("appendix")), e.get("label"))


# The settings of the pilot whose job sets a later registration changed, all on gpt-oss-20b. At medium effort a second job
# set completes the role sets. At high effort the single calls and the graphs on code were executed again, and the role
# lever, which the pilot's registry marks as not run, was added.
CHANGED = {
    ("role", "medium", "gpt-oss-20b", "M"): ["srcR_oss_med_M", "srcR_oss_med_r14_M"],
    ("role", "medium", "gpt-oss-20b", "C"): ["srcR_oss_med_C", "srcR_oss_med_r14_C"],
    ("sa", "high", "gpt-oss-20b", "M"): ["srcSA_oss_high_M_a100"],
    ("sa", "high", "gpt-oss-20b", "C"): ["srcSA_oss_high_C_a100"],
    ("topology", "high", "gpt-oss-20b", "C"): ["srcT_oss_high_C_a100"],
}
ADDED = {("role", "high", "gpt-oss-20b", "M"), ("role", "high", "gpt-oss-20b", "C")}


def test_pilot_registry_against_the_full_registry():
    full = {key(e): e for e in json.loads((AN / "jobsets.json").read_text())["entries"]}
    pilot = json.loads((AN / "jobsets_pilot.json").read_text())["entries"]
    assert len({key(e) for e in pilot}) == len(pilot)
    seen = set()
    for e in pilot:
        k = key(e)
        if k[:4] in ADDED:
            assert e.get("appendix"), k
            k = key({**e, "appendix": False})
        assert k in full, k
        names = [s["jobset"] for s in full[k]["sources"]]
        assert names == CHANGED.get(k[:4], [s["jobset"] for s in e["sources"]]), k
        seen.add(k[:4])
    assert set(CHANGED) | ADDED <= seen
    # the settings of the validation: gpt-5-nano on three tasks, the other models on mathematics and code
    folds = {}
    for e in pilot:
        if not e.get("appendix"):
            folds.setdefault(e.get("model", "nano"), set()).add(e["fold"])
    assert folds.pop("nano") == {"M", "C", "Q"}
    assert all(f == {"M", "C"} for f in folds.values()), folds


def test_pilot_analyses_read_the_pilot_registry():
    for script in ("active", "predict"):
        code = f"import sys; sys.path.insert(0, {str(AN)!r}); import {script}, common; print(common.REGISTRY.name)"
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(AN.parent))
        assert r.returncode == 0, r.stderr[-400:]
        assert r.stdout.strip().splitlines()[-1] == "jobsets_pilot.json"
    code = f"import sys; sys.path.insert(0, {str(AN)!r}); import screen, common; print(common.REGISTRY.name)"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(AN.parent))
    assert r.returncode == 0 and r.stdout.strip().splitlines()[-1] == "jobsets.json", r.stderr[-400:]
