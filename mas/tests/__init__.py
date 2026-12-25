"""Tests of the mas package. Run from the repository root:  python -m pytest mas/tests -q

Tests that need the stored source job sets and the benchmark files under outputs/ (docs/records.md, docs/data.md)
are skipped when those files are absent."""
import unittest

from mas import config as C

HAVE_RECORDS = (all((C.OUT / js / "meta.json").exists() for js in ("srcM_pilot_v2_low", "srcC_pilot_v2_low"))
                and all((C.PDATA / f).exists() for f in ("math_geometry.parquet", "mathtest_geometry.parquet"))
                and (C.DATA / "qa_items.jsonl.gz").exists())
needs_records = unittest.skipUnless(HAVE_RECORDS, "needs the stored job sets and benchmark files under outputs/")
