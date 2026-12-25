"""Extract Codeforces grader items (official tests, checker, limits) for given problem ids from open-r1/codeforces
(`verifiable` config) by HTTP range reads of the parquet shards (only the needed row groups are fetched).

  python -m graders.tools.fetch_cf_tests --jobs outputs/mas_runs/srcC_pilot/jobs.jsonl --out outputs/graders/cf_items/srcC_pilot.jsonl.gz
  python -m graders.tools.fetch_cf_tests --ids cf/1012/A cf/1047/B --out ...

Output rows (gzip JSONL) follow the codeforces item schema of graders/code_grader.py:
  {"id", "official_tests", "generated_checker", "time_limit", "memory_limit", "official_tests_complete", "input_mode"}
Ids may carry the manifest prefix "cf/". Needs pyarrow + fsspec (the sandbox host only needs the output).
"""

import argparse
import gzip
import json
import sys

SHARDS = "https://huggingface.co/api/datasets/open-r1/codeforces/parquet/verifiable/train/{i}.parquet"
SHARDS_TEST = "https://huggingface.co/api/datasets/open-r1/codeforces/parquet/verifiable/test/{i}.parquet"
COLS = ["id", "official_tests", "generated_checker", "time_limit", "memory_limit", "official_tests_complete", "input_mode"]


def fetch(ids, out):
    import fsspec
    import pyarrow.parquet as pq
    want = {i[3:] if i.startswith("cf/") else i for i in ids}
    have = set()
    fs = fsspec.filesystem("https")
    with gzip.open(out, "wt") as fo:
        for tmpl, n in ((SHARDS, 12), (SHARDS_TEST, 2)):
            for shard in range(n):
                if not want - have:
                    break
                url = tmpl.format(i=shard)
                try:
                    fh = fs.open(url, "rb", block_size=8 * 2 ** 20)
                except Exception:  # noqa: BLE001 - shard index past the end
                    break
                with fh:
                    pf = pq.ParquetFile(fh)
                    for rg in range(pf.num_row_groups):
                        rid = pf.read_row_group(rg, columns=["id"]).column("id").to_pylist()
                        if not (set(rid) & (want - have)):
                            continue
                        for r in pf.read_row_group(rg, columns=COLS).to_pylist():
                            if r["id"] in want and r["id"] not in have:
                                r["official_tests"] = [dict(input=t["input"], output=t["output"]) for t in (r["official_tests"] or [])]
                                fo.write(json.dumps(r) + "\n")
                                have.add(r["id"])
                print("shard", url.rsplit("/", 2)[-2:], "have", len(have), "/", len(want), flush=True)
    missing = sorted(want - have)
    print("done:", len(have), "items; missing", len(missing), missing[:10])
    return missing


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ids = list(a.ids or [])
    if a.jobs:
        ids += sorted({json.loads(l)["item_id"] for l in open(a.jobs) if '"codeforces"' in l})
    sys.exit(1 if fetch(ids, a.out) else 0)


if __name__ == "__main__":
    main()
