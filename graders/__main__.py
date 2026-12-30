"""CLI.  Run from the repository root (so that `graders` is importable):

  python -m graders selfcheck [--backend docker|apptainer] [--image IMG]
  python -m graders grade-file IN.jsonl OUT.jsonl [--parallel 8] [--backend ...] [--prescreen]
        IN rows: {"benchmark", "item", "response_text", optional "response_meta", "key", "extra"}
"""

import argparse
import json
import sys


def selfcheck(backend_name=None, image=None):
    from .sandbox import Limits, default_images, get_backend
    be = get_backend(backend_name)
    imgs = default_images(be.name)
    targets = [image] if image else sorted(set(imgs.values()))
    ok = True
    for img in targets:
        out = be.run(dict(mode="selfcheck"), img, Limits(host_timeout_s=120))
        r = out.result or {}
        print(json.dumps(dict(backend=be.name, image=img, rc=out.rc, result=r, stderr=out.stderr_tail[-300:]), indent=1))
        bad = []
        if not r:
            bad.append("no result")
        else:
            if r.get("uid") == 0:
                bad.append("runs as root")
            if r.get("network") == "REACHABLE" or r.get("dns") == "RESOLVES":
                bad.append("network reachable")
            if any(v == "WRITABLE" for k, v in r.items() if k.startswith("root_fs_")):
                bad.append("root filesystem writable")
            if r.get("tmp") != "writable":
                bad.append("/tmp not writable")
            if not r.get("tz_utc_ok"):
                bad.append("TZ=UTC does not resolve to UTC (host /etc/localtime leaks into the container)")
        print("SELFCHECK", img, "PASS" if not bad else "FAIL: " + "; ".join(bad))
        ok = ok and not bad
    return ok


def _ref_keys(ref):
    ref = str(ref)
    keys = {ref}
    if ref.startswith("cf/"):
        keys.add(ref[3:])
    return keys


def attach_items(recs, items_path):
    """Resolve item_ref against an items file (ids with or without the cf/ prefix). Rows whose item is
    missing are kept with item=None and graded as infra_failure (test data missing), never as a model failure."""
    import gzip
    want = set()
    for r in recs:
        if "item" not in r and r.get("item_ref") is not None:
            want |= _ref_keys(r["item_ref"])
    op = gzip.open if str(items_path).endswith(".gz") else open
    items = {}
    with op(items_path, "rt") as f:
        for line in f:
            it = json.loads(line)
            iid = str(it.get("id"))
            if iid in want:
                items[iid] = it
    for r in recs:
        if "item" not in r:
            hit = next((items[k] for k in _ref_keys(r.get("item_ref")) if k in items), None)
            r["item"] = hit if hit is not None else {"id": r.get("item_ref"), "_missing": True}
    return recs


def main(argv=None):
    ap = argparse.ArgumentParser(prog="graders")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selfcheck")
    s.add_argument("--backend")
    s.add_argument("--image")
    g = sub.add_parser("grade-file")
    g.add_argument("inp")
    g.add_argument("out")
    g.add_argument("--parallel", type=int, default=8)
    g.add_argument("--backend")
    g.add_argument("--prescreen", action="store_true", help="pre-screen-compatible options")
    g.add_argument("--items", help="gzip/plain JSONL of items; rows may then carry item_ref (id) instead of item")
    a = ap.parse_args(argv)
    if a.cmd == "selfcheck":
        sys.exit(0 if selfcheck(a.backend, a.image) else 1)
    if a.cmd == "grade-file":
        from .batch import grade_batch
        from .options import GraderOptions
        from .sandbox import get_backend
        recs = [json.loads(line) for line in open(a.inp) if line.strip()]
        if a.items:
            recs = attach_items(recs, a.items)
        opts = GraderOptions.prescreen() if a.prescreen else GraderOptions()
        be = get_backend(a.backend, a.parallel) if any(r["benchmark"].lower() in ("codeforces", "cf") for r in recs) else None
        res = grade_batch(recs, opts, parallel=a.parallel, out_path=a.out, backend=be)
        from collections import Counter
        print(dict(Counter(r["status"] for r in res)))
        return


if __name__ == "__main__":
    main()
