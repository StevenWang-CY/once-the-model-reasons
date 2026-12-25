"""Unit tests of the fetcher of the run records. No network: a release is written under a temporary directory and
read with --from.
Run from the repository root:  python -m unittest mas.tests.test_fetch_records
"""
import contextlib
import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from mas import fetch_records as F


def tar_gz(path, files):
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tar.addfile(ti, io.BytesIO(data))


def prompt(sha):
    return (json.dumps(dict(sha=sha, text="prompt " + sha)) + "\n").encode()


class TestFetchRecords(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.rel, self.root = Path(self.tmp.name) / "release", Path(self.tmp.name) / "repo"
        self.rel.mkdir()
        self.root.mkdir()
        self.content = {
            "srcA.tar.gz": {"outputs/mas_runs/srcA/jobs.jsonl": b"{}\n", "outputs/mas_runs/srcA/runs.jsonl.gz": b"runs A"},
            "srcB.tar.gz": {"outputs/mas_runs/srcB/jobs.jsonl": b"{}\n", "outputs/mas_runs/srcB/runs.jsonl.gz": b"runs B"},
            "prompt_registry.tar.gz": {F.PROMPTS: prompt("aa") + prompt("bb")},
            "analysis_cache.tar.gz": {"analysis/cache/mv_classes.json": b"{}"},
        }
        for name, files in self.content.items():
            tar_gz(self.rel / name, files)
        self.write_lists()

    def tearDown(self):
        self.tmp.cleanup()

    def write_lists(self):
        kinds = {"prompt_registry.tar.gz": "prompts", "analysis_cache.tar.gz": "cache"}
        rows = ["asset\tkind\tjobset\tmodel\tjobs\truns\tbytes\tsha256\tcontent_sha256"]
        sums = []
        for name in self.content:
            f = self.rel / name
            kind = kinds.get(name, "jobset")
            js = name[:-7] if kind == "jobset" else ""
            rows.append("\t".join([name, kind, js, "gpt-6-luna" if js else "", "1" if js else "", "1" if js else "",
                                   str(f.stat().st_size), F.sha256(f), "0"]))
            sums.append(f"{F.sha256(f)}  {name}")
        manifest = ("\n".join(rows) + "\n").encode()
        (self.rel / F.MANIFEST).write_bytes(manifest)
        sums.append(f"{hashlib.sha256(manifest).hexdigest()}  {F.MANIFEST}")
        (self.rel / F.SUMS).write_text("\n".join(sums) + "\n")

    def fetch(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            F.main(["--from", str(self.rel), "--root", str(self.root), *args])
        return out.getvalue()

    def test_everything_is_extracted_at_the_root(self):
        out = self.fetch()
        for files in self.content.values():
            for name, data in files.items():
                self.assertEqual((self.root / name).read_bytes(), data)
        self.assertIn("2 job set(s) extracted", out)

    def test_download_checks_and_extracts(self):
        release, F.RELEASE = F.RELEASE, self.rel.as_uri()             # a file: address stands in for the release
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                F.main(["--root", str(self.root), "srcA"])
        finally:
            F.RELEASE = release
        store = self.root / "outputs/release"
        self.assertEqual(sorted(f.name for f in store.iterdir()),
                         [F.MANIFEST, F.SUMS, "prompt_registry.tar.gz", "srcA.tar.gz"])
        self.assertEqual((self.root / "outputs/mas_runs/srcA/runs.jsonl.gz").read_bytes(), b"runs A")

    def test_named_job_sets_come_with_the_prompt_registry_only(self):
        self.fetch("srcB")
        self.assertTrue((self.root / "outputs/mas_runs/srcB/runs.jsonl.gz").is_file())
        self.assertTrue((self.root / F.PROMPTS).is_file())
        self.assertFalse((self.root / "outputs/mas_runs/srcA").exists())
        self.assertFalse((self.root / "analysis/cache").exists())
        with self.assertRaises(SystemExit):
            self.fetch("srcZ")

    def test_a_changed_archive_stops_before_anything_is_extracted(self):
        with open(self.rel / "srcB.tar.gz", "ab") as fh:
            fh.write(b"x")
        with self.assertRaises(SystemExit) as cm:
            self.fetch()
        self.assertIn("checksum differs", str(cm.exception))
        self.assertFalse((self.root / "outputs").exists())

    def test_a_member_outside_the_record_folders_is_refused(self):
        self.content["srcB.tar.gz"] = {"outputs/mas_runs/srcB/jobs.jsonl": b"{}\n", "mas/config.py": b"x = 1\n"}
        tar_gz(self.rel / "srcB.tar.gz", self.content["srcB.tar.gz"])
        self.write_lists()
        with self.assertRaises(SystemExit) as cm:
            self.fetch("srcB")
        self.assertIn("unexpected member", str(cm.exception))
        self.assertFalse((self.root / "mas").exists())
        self.assertFalse((self.root / "outputs/mas_runs/srcB").exists())

    def test_what_is_there_is_kept_and_prompts_are_added(self):
        mine = self.root / "outputs/mas_runs/srcA/runs.jsonl.gz"
        mine.parent.mkdir(parents=True)
        mine.write_bytes(b"my own runs")
        (self.root / F.PROMPTS).write_bytes(prompt("bb") + prompt("cc"))
        out = self.fetch()
        self.assertEqual(mine.read_bytes(), b"my own runs")
        shas = [json.loads(ln)["sha"] for ln in (self.root / F.PROMPTS).read_text().splitlines()]
        self.assertEqual(shas, ["bb", "cc", "aa"])
        self.assertIn("1 job set(s) extracted", out)
        self.assertIn("1 already there and kept", out)
        self.fetch("--force")
        self.assertEqual(mine.read_bytes(), b"runs A")


if __name__ == "__main__":
    unittest.main()
