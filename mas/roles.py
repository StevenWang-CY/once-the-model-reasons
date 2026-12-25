"""Role library loader, the composition rules of a role set and the sampling of role sets.

Loads library/family_A_final.json, the frozen library of 14 role prompts. `load_library(path=None, which="auto")`;
a path may name another library file in the same schema (the generation experiment adds roles in its own file).

Prompt assembly (A-v2 `assembly`):
    system = scorer_text + "\\n\\n" + input_rule + "\\n\\n" + category_specific[category][code_target | qa_set]
    user   = "TASK\\n{task}\\n\\nOUTPUTS FROM OTHER MODULES\\n{upstream}",  upstream item "[{k}] from {role}:\\n{text}"
"""
import hashlib
import json
import random
import re
from itertools import combinations
from pathlib import Path

from .config import ROLE_LIB_FINAL

TYPE_NAMES = {"S": "support", "P": "producer", "C": "critic", "A": "aggregator", "F": "finalizer"}


def sha(text, n=16):
    return hashlib.sha256(text.encode()).hexdigest()[:n]


# ---------------------------------------------------------------------- node aliases (homogeneous MAS)
ALIAS_SEP = "#"
_ALIAS_RE = re.compile(r"^(?P<base>[^#]+)#(?P<k>[1-9][0-9]*)$")


def base_role(rid):
    """'A05#2' -> 'A05'; plain ids are returned unchanged."""
    m = _ALIAS_RE.match(rid) if isinstance(rid, str) else None
    return m.group("base") if m else rid


def alias_index(rid):
    m = _ALIAS_RE.match(rid) if isinstance(rid, str) else None
    return int(m.group("k")) if m else 0


def make_aliases(rid, k):
    """k distinct node ids that all run role `rid`: ['A05#1', ..., 'A05#k']."""
    return [f"{rid}{ALIAS_SEP}{i}" for i in range(1, k + 1)]


class _AliasMap(dict):
    """Role-id keyed dict that also answers for node aliases 'X#k' (k >= 1) of a library role X, with X's value
    (by_id, type). The frozen library file is not touched: aliases exist only at lookup time."""

    def __missing__(self, key):
        b = base_role(key)
        if b != key and dict.__contains__(self, b):
            return dict.__getitem__(self, b)
        raise KeyError(key)

    def __contains__(self, key):
        return dict.__contains__(self, key) or (base_role(key) != key and dict.__contains__(self, base_role(key)))

    def get(self, key, default=None):
        return self[key] if key in self else default


class _AliasOrder(_AliasMap):
    """Library order for aliases: 'X#k' sorts right after X's position, by k (stable, deterministic)."""

    def __missing__(self, key):
        b = base_role(key)
        if b != key and dict.__contains__(self, b):
            return dict.__getitem__(self, b) + alias_index(key) / 1000.0
        raise KeyError(key)


class Library:
    def __init__(self, data, source_path, kind):
        self.data = data
        self.source_path = str(source_path)
        self.kind = kind
        self.version = data.get("version", "")
        self.file_sha = hashlib.sha256(Path(source_path).read_bytes()).hexdigest()[:16]
        roles = data["roles"]
        self.roles = roles                             # library order == G0 chain order
        self.ids = [r["id"] for r in roles]
        self.by_id = _AliasMap({r["id"]: r for r in roles})                 # aliases 'A05#k' resolve to A05 (E4)
        self.order = _AliasOrder({rid: k for k, rid in enumerate(self.ids)})
        self.type = _AliasMap({r["id"]: r["type"] for r in roles})
        fin = [r["id"] for r in roles if r["type"] == "F"]
        assert len(fin) == 1, "library must have exactly one Finalizer"
        self.finalizer = fin[0]
        self.non_final = [i for i in self.ids if i != self.finalizer]
        asm = data.get("assembly", {})
        self.user_tpl = asm.get("user", "TASK\n{task}\n\nOUTPUTS FROM OTHER MODULES\n{upstream}")
        self.up_item = asm.get("upstream_item", "[{k}] from {role}:\n{text}")
        self.up_none = asm.get("upstream_none", "(none)")

    # ------------------------------------------------------------------ aliases
    def base(self, rid):
        """Library role of a node id ('A05#2' -> 'A05'); raises KeyError for unknown roles."""
        b = base_role(rid)
        if not dict.__contains__(self.by_id, b):
            raise KeyError(rid)
        return b

    def is_alias(self, rid):
        return base_role(rid) != rid

    # ------------------------------------------------------------------ prompts
    def name(self, rid):
        return self.by_id[rid]["name"]

    def scorer_text(self, rid):
        """Category-neutral text (preamble + job); the only role text the scorer reads."""
        return self.by_id[rid]["scorer_text"]

    def system_prompt(self, rid, category, code_target="stdin", qa_set="hotpotqa"):
        r = self.by_id[rid]
        spec = r["category_specific"][category]
        if isinstance(spec, dict):
            spec = spec[code_target] if category == "code" else spec[qa_set]
        return r["scorer_text"] + "\n\n" + r["input_rule"] + "\n\n" + spec

    def render_user(self, task_text, upstream):
        """upstream: list of (role_name, text) in canonical order."""
        up = "\n\n".join(self.up_item.format(k=k + 1, role=n, text=t) for k, (n, t) in enumerate(upstream))
        return self.user_tpl.format(task=task_text, upstream=up or self.up_none)

    # ------------------------------------------------------------------ composition rules of a role set
    def n48_ok(self, subset, n=None):
        """subset: non-Finalizer role ids drawn (n-1 of them). The rules: at least one producer (two when n >= 6), at
        most floor((n-1)/2) critics, at most one aggregator (two when n >= 6)."""
        n = n if n is not None else len(subset) + 1
        cnt = {}
        for rid in subset:
            cnt[self.type[rid]] = cnt.get(self.type[rid], 0) + 1
        p, c, a = cnt.get("P", 0), cnt.get("C", 0), cnt.get("A", 0)
        if p < (2 if n >= 6 else 1):
            return False
        if c > (n - 1) // 2:
            return False
        if a > (2 if n >= 6 else 1):
            return False
        return True

    def count_valid(self, n):
        return sum(self.n48_ok(s, n) for s in combinations(self.non_final, n - 1))

    def sample_V(self, n, rng):
        """Uniform over the valid subsets (rejection sampling). Returns role ids in library order, Finalizer last."""
        if n == 1:
            return [self.finalizer]
        for _ in range(100000):
            sub = rng.sample(self.non_final, n - 1)
            if self.n48_ok(sub, n):
                return self.sort(sub) + [self.finalizer]
        raise RuntimeError(f"no valid V for n={n}")

    def max_out(self, rid):
        """3,000 for producer / aggregator / Finalizer, 2,000 for support and critic roles."""
        from .config import MAX_OUT_BY_TYPE
        return MAX_OUT_BY_TYPE[self.type[rid]]

    def emits_message(self, rid):
        r = self.by_id[rid]
        return r.get("emits", "message" if r["type"] in ("S", "C") else "deliverable") == "message"

    def sort(self, ids):
        return sorted(ids, key=lambda r: self.order[r])

    def describe(self):
        return dict(kind=self.kind, version=self.version, path=self.source_path, file_sha=self.file_sha,
                    roles=[(r["id"], r["name"], r["type"]) for r in self.roles])


def load_library(path=None, which="auto"):
    """The frozen library (library/family_A_final.json), or the library file at `path`. `which` is kept for the
    command line: auto and final both load the frozen library."""
    if path is not None:
        p = Path(path)
        return Library(json.loads(p.read_text()), p, "final")
    if which not in ("auto", "final"):
        raise ValueError(f"unknown library {which!r}: this repository holds the frozen library only")
    return Library(json.loads(ROLE_LIB_FINAL.read_text()), ROLE_LIB_FINAL, "final")


# ---------------------------------------------------------------------- QA paragraph rendering
_SENT_RE = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(\[])")


def split_sentences(text):
    """Same as role_library_v2.split_sentences (MuSiQue paragraphs are not pre-split)."""
    return [s for s in (x.strip() for x in _SENT_RE.split(text.strip())) if s]


def render_qa_paragraphs(paragraphs):
    """paragraphs: list of (title, [sentences]) -> 'P{p} Title: ..' + 'P{p}.S{s} ..' lines, both 1-based."""
    blocks = []
    for p, (title, sents) in enumerate(paragraphs, 1):
        lines = [f"P{p} Title: {title}"] + [f"P{p}.S{s} {x.strip()}" for s, x in enumerate(sents, 1) if x.strip()]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def rng_for(*parts):
    """Deterministic RNG from a tuple of labels (seeded sampling everywhere)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return random.Random(int(h[:16], 16))
