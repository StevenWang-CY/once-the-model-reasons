"""Fetch the problem statements / QA contexts the executor needs and that the pool freeze did not keep locally.

  * Codeforces: statement columns (title, limits, description, input/output format, examples, note) for every item
    assigned to a pool in manifests/codeforces.csv. Tests are NOT fetched (code grading runs on the cluster).
  * HotpotQA / MuSiQue: full contexts (+ gold supporting facts / aliases) for every item assigned to a pool.

HTTP range reads of the HF parquet shards (nothing large is written to disk). Output (git-ignored):
    outputs/mas_runs/data/cf_statements.jsonl.gz, outputs/mas_runs/data/qa_items.jsonl.gz
Usage:  python -m mas.fetch_data [cf] [qa]      (run from the repository root)
"""
import csv
import gzip
import json
import sys

from .config import DATA, POOL_MANIFESTS

CF_SHARDS = ([f"https://huggingface.co/api/datasets/open-r1/codeforces/parquet/verifiable/train/{i}.parquet"
              for i in range(6)]
             + ["https://huggingface.co/api/datasets/open-r1/codeforces/parquet/verifiable/test/0.parquet"])
QA_FILES = {
    ("hotpotqa", "train"): ["https://huggingface.co/api/datasets/hotpotqa/hotpot_qa/parquet/distractor/train/0.parquet",
                            "https://huggingface.co/api/datasets/hotpotqa/hotpot_qa/parquet/distractor/train/1.parquet"],
    ("hotpotqa", "dev"): ["https://huggingface.co/api/datasets/hotpotqa/hotpot_qa/parquet/distractor/validation/0.parquet"],
    ("musique", "train"): ["https://huggingface.co/api/datasets/dgslibisey/MuSiQue/parquet/default/train/0.parquet"],
    ("musique", "dev"): ["https://huggingface.co/api/datasets/dgslibisey/MuSiQue/parquet/default/validation/0.parquet"],
}
SKIP_POOLS = {"boundary_reserve", "expansion_reserve", ""}


def wanted(bench):
    out = set()
    with open(POOL_MANIFESTS / f"{bench}.csv") as fh:
        for r in csv.DictReader(fh):
            if r["status"] == "assigned" and r["pool"] not in SKIP_POOLS:
                out.add(r["item_id"])
    return out


def _read_filtered(url, cols, want_raw, key="id"):
    import fsspec
    import pyarrow.parquet as pq
    fs = fsspec.filesystem("https")
    rows = []
    with fs.open(url, "rb", block_size=8 * 2 ** 20) as fh:
        pf = pq.ParquetFile(fh)
        for rg in range(pf.num_row_groups):
            ids = pf.read_row_group(rg, columns=[key]).column(key).to_pylist()
            if not set(ids) & want_raw:
                continue
            for r in pf.read_row_group(rg, columns=cols).to_pylist():
                if r[key] in want_raw:
                    rows.append(r)
    return rows


def fetch_cf():
    dest = DATA / "cf_statements.jsonl.gz"
    have = set()
    if dest.exists():
        have = {json.loads(line)["id"] for line in gzip.open(dest, "rt")}
    want = {i[3:] for i in wanted("codeforces")} - have
    print(f"CF: {len(want)} statements to fetch ({len(have)} cached)", flush=True)
    cols = ["id", "title", "time_limit", "memory_limit", "description", "input_format", "output_format", "note",
            "examples", "rating", "tags", "official_tests_complete", "contest_start_year"]
    with gzip.open(dest, "at") as f:
        for url in CF_SHARDS:
            if not want:
                break
            rows = _read_filtered(url, cols, want)
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                want.discard(r["id"])
            print(f"  {url.split('verifiable/')[1]}: +{len(rows)}; {len(want)} left", flush=True)
    print(f"CF done; missing {len(want)}: {sorted(want)[:10]}")


def fetch_qa():
    dest = DATA / "qa_items.jsonl.gz"
    have = set()
    if dest.exists():
        have = {json.loads(line)["id"] for line in gzip.open(dest, "rt")}
    for bench, prefix in (("hotpotqa", "hotpot"), ("musique", "musique")):
        w = wanted(bench) - have
        for split in ("dev", "train"):
            raw = {i.split("/")[-1] for i in w if i.startswith(f"{prefix}/{split}/")}
            if not raw:
                continue
            print(f"{bench}/{split}: {len(raw)} rows to fetch", flush=True)
            if bench == "hotpotqa":
                cols = ["id", "question", "answer", "type", "level", "supporting_facts", "context"]
            else:
                cols = ["id", "question", "answer", "answer_aliases", "answerable", "paragraphs"]
            got = 0
            with gzip.open(dest, "at") as f:
                for url in QA_FILES[(bench, split)]:
                    for r in _read_filtered(url, cols, raw):
                        r["raw_id"] = r["id"]
                        r["id"] = f"{prefix}/{split}/{r['raw_id']}"
                        f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
                        raw.discard(r["raw_id"])
                        got += 1
            print(f"  got {got}; missing {len(raw)}", flush=True)


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1:] or ["cf", "qa"]
    if "cf" in what:
        fetch_cf()
    if "qa" in what:
        fetch_qa()
