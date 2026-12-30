"""Fetch the run records from the release of this repository, check them and extract them.

    python -m mas.fetch_records                  # every job set, the prompt registry and the analysis caches
    python -m mas.fetch_records srcQ_T_low ...   # the named job sets and the prompt registry
    python -m mas.fetch_records --list           # what the release holds
    python -m mas.fetch_records --from DIR       # use files of the release that are already in DIR

Each file is downloaded to outputs/release/, compared with its SHA-256 in SHA256SUMS and extracted at the
repository root: job sets under outputs/mas_runs/, caches under analysis/cache/. A job set or a cache file that
is already there is kept as it is, and prompts are added to an existing prompt registry, never removed from it.
Run from the repository root. Standard library only.
"""
import argparse
import hashlib
import json
import shutil
import ssl
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

from .config import ROOT

RELEASE = "https://github.com/StevenWang-CY/once-the-model-reasons/releases/download/records-v1"
MANIFEST, SUMS = "MANIFEST.tsv", "SHA256SUMS"
RUNS = "outputs/mas_runs"
PROMPTS = f"{RUNS}/prompt_registry.jsonl"
ALLOWED = (RUNS + "/", "analysis/cache/")              # an archive writes below these folders only


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_sums(text):
    return {ln.split("  ", 1)[1].strip(): ln.split("  ", 1)[0] for ln in text.splitlines() if "  " in ln}


def read_manifest(text):
    lines = [ln for ln in text.splitlines() if ln.strip()]
    head = lines[0].split("\t")
    return [dict(zip(head, ln.split("\t"))) for ln in lines[1:]]


def _open(url):
    try:
        import certifi
        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = None                                  # the certificates that this Python finds itself
    return urllib.request.urlopen(url, timeout=120, context=context)


def download(name, store):
    dest, part, url = store / name, store / (name + ".part"), f"{RELEASE}/{name}"
    try:
        with _open(url) as r, open(part, "wb") as out:
            shutil.copyfileobj(r, out, 1 << 20)
    except urllib.error.HTTPError as e:
        part.unlink(missing_ok=True)
        sys.exit(f"{name}: HTTP {e.code} from {RELEASE}. If you downloaded the files yourself, use --from DIR.")
    except urllib.error.URLError as e:                  # often a Python without root certificates: curl has the system's
        if not shutil.which("curl") or subprocess.run(["curl", "-fsSL", "-o", str(part), url]).returncode:
            part.unlink(missing_ok=True)
            sys.exit(f"{name}: no download ({e.reason}). Download the files of the release in a browser and use "
                     f"--from DIR.")
    part.replace(dest)
    return dest


def checked(name, store, sums, fetch):
    """The path of `name` in `store` with the checksum of SHA256SUMS, downloaded when `fetch` and needed."""
    f = store / name
    if not (f.is_file() and sha256(f) == sums[name]):
        if not fetch:
            sys.exit(f"{name}: {'checksum differs' if f.is_file() else 'not'} in {store}")
        f = download(name, store)
        if sha256(f) != sums[name]:
            sys.exit(f"{name}: checksum differs after download")
    return f


def members(archive):
    """The members of an archive, after the check that each is a plain file below an allowed folder."""
    with tarfile.open(archive, "r:gz") as tar:
        out = tar.getmembers()
    for m in out:
        if not m.isfile() or m.name.startswith("/") or ".." in Path(m.name).parts or not m.name.startswith(ALLOWED):
            sys.exit(f"{Path(archive).name}: unexpected member {m.name!r}; nothing was extracted from it")
    return out


def extract(archive, root, force=False):
    """Extract what is not there yet. Returns (written, kept) as lists of paths."""
    root, written, kept = Path(root), [], []
    ms = members(archive)
    held = {Path(m.name).parent for m in ms if m.name.endswith("/runs.jsonl.gz") and (root / m.name).exists()}
    with tarfile.open(archive, "r:gz") as tar:
        for m in ms:
            dest = root / m.name
            data = tar.extractfile(m)
            if m.name == PROMPTS and dest.exists():
                have = {json.loads(ln)["sha"] for ln in dest.read_text(encoding="utf-8").splitlines() if ln.strip()}
                new = [ln for ln in data.read().decode("utf-8").splitlines() if ln.strip() and json.loads(ln)["sha"] not in have]
                with open(dest, "a", encoding="utf-8") as out:
                    out.write("".join(ln + "\n" for ln in new))
                (written if new else kept).append(m.name)
            elif not force and (dest.exists() or Path(m.name).parent in held):      # a job set is kept whole
                kept.append(m.name)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with open(dest, "wb") as out:
                    shutil.copyfileobj(data, out, 1 << 20)
                written.append(m.name)
    return written, kept


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("names", nargs="*", help="job sets to fetch; all of them when none is named")
    ap.add_argument("--list", action="store_true", help="print the manifest and fetch nothing else")
    ap.add_argument("--from", dest="source", metavar="DIR", help="folder with files of the release; nothing is downloaded")
    ap.add_argument("--force", action="store_true", help="overwrite job sets and cache files that are already there")
    ap.add_argument("--root", default=str(ROOT), help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    root = Path(a.root)
    store = Path(a.source) if a.source else root / "outputs/release"
    store.mkdir(parents=True, exist_ok=True)
    fetch = not a.source
    if fetch:
        download(SUMS, store)
    elif not (store / SUMS).is_file():
        sys.exit(f"no {SUMS} in {store}")
    sums = read_sums((store / SUMS).read_text())
    rows = read_manifest(checked(MANIFEST, store, sums, fetch).read_text())
    if a.list:
        print(f"{'job set':28s} {'model':24s} {'jobs':>8s} {'runs':>8s} {'MB':>8s}")
        for r in rows:
            print(f"{r['jobset'] or r['asset']:28s} {r['model']:24s} {r['jobs']:>8s} {r['runs']:>8s} {int(r['bytes']) / 1e6:8.1f}")
        return
    by_jobset = {r["jobset"]: r for r in rows if r["kind"] == "jobset"}
    unknown = [n for n in a.names if n not in by_jobset]
    if unknown:
        sys.exit(f"not in the release: {' '.join(unknown)}. --list prints what it holds.")
    want = [r for r in rows if r["kind"] != "jobset" and (not a.names or r["kind"] == "prompts")]
    want += [by_jobset[n] for n in a.names] if a.names else list(by_jobset.values())
    files = [(r, checked(r["asset"], store, sums, fetch)) for r in want]          # every checksum before any extraction
    n_new = n_kept = 0
    for r, f in files:
        written, kept = extract(f, root, a.force)
        if r["kind"] == "jobset":
            n_new += bool(written)
            n_kept += not written
    print(f"{n_new} job set(s) extracted under {RUNS}/, {n_kept} already there and kept"
          f"{'' if a.names else '; prompt registry and analysis caches in place'}")


if __name__ == "__main__":
    main()
