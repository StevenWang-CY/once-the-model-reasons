"""Deterministic job builders. A job set is a directory outputs/mas_runs/<name>/ with
    jobs.jsonl   one run per line (fixed order; resumable by run_id)
    meta.json    builder parameters, library version/hash, counts, and the groups (role set, graphs, questions)
Job fields: run_id, purpose (source|roles|effort|sa), method, mode, fold (M|C|Q), family, n, seed, repeat, benchmark,
item_id, t_context, graph {nodes, edges, hash, family, ...} (absent for a single call), group_id, block, V (the role
set), effort, model.

All randomness comes from roles.rng_for(<labels>, seed): the role set and the graphs of a group, the question
batch of a context, the role sets of the role lever, the order of the jobs and the r=2 noise subset.
"""
import hashlib
import json

from . import config as C
from .graphs import Graph, g0, rulegen_group, validate
from .roles import make_aliases, rng_for
from .tasks import pool_items

FAMILY = "A"


def run_id(job):
    if job.get("single"):
        gh = f"single-{job['prompt_version']}-out{job['max_out']}"
    else:
        gh = job["graph"]["hash"]
    if job.get("config"):
        gh += f"/{job['config']}"
    parts = [job["purpose"], job["method"], job["mode"], f"{job['family']}", f"n{job['n']}",
             f"s{job['seed']}", gh, job["benchmark"], job["item_id"], f"r{job['repeat']}"]
    if job.get("effort") and job["effort"] != C.REASONING_EFFORT:
        parts.append(f"e{job['effort']}")
    if job.get("model") and job["model"] != C.MODEL:                 # non-default worker model
        parts.append("m" + C.MODEL_SHORT.get(job["model"], job["model"]))
    return "/".join(parts)


def _job(**kw):
    kw.setdefault("family", FAMILY)
    kw.setdefault("repeat", 1)
    kw["run_id"] = run_id(kw)
    return kw


def _r2(job, frac, seed):
    """Deterministic ~frac subset of (graph, question) pairs that get a second repeat (execution noise)."""
    h = hashlib.sha256(f"r2|{job['graph']['hash']}|{job['item_id']}|{seed}".encode()).hexdigest()
    return int(h[:8], 16) / 2 ** 32 < frac


# ---------------------------------------------------------------------- groups of the design
def build_source_v2(lib, fold, contexts, n_values=(4, 7), J=8, q=32, r2_frac=0.25, pool="source_label",
                    exclude_jobsets=(), seed=C.MAS_SEED, effort=None):
    """One group per (context, n): a role set V of n roles and J graphs over it, drawn with seeded labels. All J
    graphs see the same q questions, shared by every n of the context; the questions are pool items that
    `exclude_jobsets` did not use, in a seeded order. r=2 on a hash subset of the (graph, question) pairs. Job order
    is a deterministic shuffle, so early runs are representative."""
    used = set()
    for js in exclude_jobsets:
        with open(C.OUT / js / "jobs.jsonl") as fh:
            used |= {json.loads(line)["item_id"] for line in fh}
    jobs, groups_meta, shortfall = [], [], {}
    for spec in contexts:
        b, ctx = spec.split(":", 1)
        parts = ctx.split("+")             # "3hop+4hop": a merged context, q/len(parts) questions from each part
        batch = []
        for k, part in enumerate(parts):
            qs = [i for i in pool_items(b, pool, t_context=part) if i not in used]
            rng_q = rng_for("q-order-v2", fold, b, part if len(parts) > 1 else ctx, seed)
            rng_q.shuffle(qs)
            batch += qs[:q // len(parts) + (1 if k < q % len(parts) else 0)]
        if len(batch) < q:
            shortfall[spec] = len(batch)
        for n in n_values:
            rng = rng_for("group", fold, b, ctx, n, 0, seed)
            V = lib.sample_V(n, rng)
            graphs = rulegen_group(V, lib, J, rng)
            gid = f"{fold}|{b}|{ctx}|n{n}|g0"
            groups_meta.append(dict(group_id=gid, benchmark=b, t_context=ctx, n=n, V=V, questions=batch,
                                    graphs=[g.to_dict() for g in graphs]))
            for g in graphs:
                for it in batch:
                    base = dict(purpose="source", method="rulegen", mode="src", fold=fold, n=n, seed=seed,
                                benchmark=b, item_id=it, t_context=ctx, graph=g.to_dict(), group_id=gid,
                                block=0, V=V)
                    if effort:
                        base["effort"] = effort
                    jobs.append(_job(**base))
                    if _r2(base, r2_frac, seed):
                        jobs.append(_job(**dict(base, repeat=2)))
    rng_for("job-order", fold, seed).shuffle(jobs)
    return jobs, dict(groups=groups_meta, question_shortfall=shortfall)


# ---------------------------------------------------------------------- E pilot: effort allocation
EFFORT_CONFIGS = {            # role type -> effort; types not named run minimal
    "E1": {},
    "E2": {"P": "low", "A": "low", "S": "low", "C": "low", "F": "low"},
    "E3": {"F": "low"},
    "E4": {"P": "low"},
    "E5": {"A": "low", "S": "low", "C": "low"},
    "E6": {"F": "medium"},
    "E7": {"P": "medium"},
}
CAPS_BY_EFFORT = {"minimal": {"P": 6000, "A": 6000, "F": 6000, "S": 4000, "C": 4000},
                  "low": {"P": 6000, "A": 6000, "F": 6000, "S": 4000, "C": 4000},
                  "medium": {"P": 12000, "A": 12000, "F": 12000, "S": 8000, "C": 8000}}
E_CONTEXTS = {"M": ["omni_math:Algebra|high", "omni_math:Applied Mathematics|high", "omni_math:Discrete Mathematics|low",
                    "math:geometry|L5"],
              "C": ["codeforces:dp|high", "codeforces:data_structures|high", "codeforces:greedy_constructive|high",
                    "codeforces:math|low"]}
E_SOURCE = {"M": "srcM_pilot_v2_low", "C": "srcC_pilot_v2_low"}


def build_effort(lib, n=4, structures=("G0", "parallel"), configs=tuple(EFFORT_CONFIGS), r2_frac=0.25,
                 sa=(("low", 8), ("medium", 4)), sa_max_out=16000, seed=C.MAS_SEED):
    """for each context, the v2 n=4 group's V, its G0 and 'parallel' graphs and its 32 questions; 7 effort
    configs per graph (per-node effort by role type, per-node caps by effort), r=2 on ~25% of (graph, config, q);
    plus single-agent controls with the pre-screen prompts (math v3, code v4): low x8, medium x4 per question."""
    jobs, meta = [], dict(contexts={}, configs=EFFORT_CONFIGS, caps_by_effort=CAPS_BY_EFFORT)
    for fold, ctxs in E_CONTEXTS.items():
        src = json.loads((C.OUT / E_SOURCE[fold] / "meta.json").read_text())
        for spec in ctxs:
            b, ctx = spec.split(":", 1)
            grp = [g for g in src["groups"] if g["benchmark"] == b and g["t_context"] == ctx and g["n"] == n][0]
            graphs = {g["family"]: g for g in grp["graphs"]}
            V, qs = grp["V"], grp["questions"]
            meta["contexts"][spec] = dict(fold=fold, V=V, types={v: lib.type[v] for v in V}, questions=qs,
                                          source_group=grp["group_id"],
                                          graphs={st: graphs[st] for st in structures})
            for st in structures:
                g = graphs[st]
                for cfg in configs:
                    eff = {v: EFFORT_CONFIGS[cfg].get(lib.type[v], "minimal") for v in V}
                    cap = {v: CAPS_BY_EFFORT[eff[v]][lib.type[v]] for v in V}
                    for q in qs:
                        base = dict(purpose="effort", method=f"{st}", mode="src", fold=fold, n=n, seed=seed,
                                    benchmark=b, item_id=q, t_context=ctx, graph=g, group_id=grp["group_id"],
                                    block=0, V=V, config=cfg, structure=st, node_effort=eff, node_max_out=cap)
                        jobs.append(_job(**base))
                        h = hashlib.sha256(f"r2|{g['hash']}|{cfg}|{q}|{seed}".encode()).hexdigest()
                        if int(h[:8], 16) / 2 ** 32 < r2_frac:
                            jobs.append(_job(**dict(base, repeat=2)))
            for eff, k in sa:
                for q in qs:
                    for s_ in range(1, k + 1):
                        jobs.append(_job(purpose="effort", method=f"SA-{eff}", mode="src", fold=fold, n=1, seed=seed,
                                         benchmark=b, item_id=q, t_context=ctx, group_id=grp["group_id"], block=0,
                                         single=True, prompt_version="prescreen", effort=eff, max_out=sa_max_out,
                                         repeat=s_, structure="single", config=f"SA-{eff}"))
    rng_for("job-order-E", seed).shuffle(jobs)
    return jobs, meta


# ---------------------------------------------------------------------- replays, role lever, single-agent samples
ROLE_SEED = 20261007            # seed of the role-set sampling
HOMOGENEOUS_ROLE = "A05"        # Direct Solver


def _src_groups(lib, from_jobsets, contexts=None, n_values=None):
    """Groups (V, graphs, questions) of v2 job sets, filtered by 'bench:t_context' specs and n. Refuses a source
    built with a different role-library file."""
    out = []
    for js in ([from_jobsets] if isinstance(from_jobsets, str) else from_jobsets):
        src = json.loads((C.OUT / js / "meta.json").read_text())
        if src["library"]["file_sha"] != lib.file_sha:
            raise SystemExit(f"{js} was built with library {src['library']['file_sha']}, loaded {lib.file_sha}")
        for g in src["groups"]:
            spec = f"{g['benchmark']}:{g['t_context']}"
            if contexts and spec not in contexts and g["t_context"] not in contexts:
                continue
            if n_values and g["n"] not in n_values:
                continue
            out.append(dict(g, source_jobset=js, fold=g["group_id"].split("|", 1)[0],
                            source_seed=src["params"].get("seed", C.MAS_SEED)))
    if not out:
        raise SystemExit("no source groups match the filters")
    return out


def _exec(effort, caps, model):
    if model:
        C.check_effort(model, effort)
    elif effort:
        C.check_effort(C.MODEL, effort)
    return {k: v for k, v in dict(effort=effort, max_out_by_type=caps, model=model or C.MODEL).items() if v}


def build_source_v2_replay(lib, from_jobset, effort, caps=None, r2_frac=0.25, model=None, contexts=None,
                           n_values=None):
    """Replay a v2 topology job set at another effort / model. Same groups, V, 8 graphs and
    questions (copied from the source meta.json, not re-sampled); r=2 on the `_r2` hash subset at `r2_frac` (the
    same hash as v2, so the v2 r=2 pairs at 0.25 are a subset of those at 0.5)."""
    jobs, groups_meta = [], []
    for grp in _src_groups(lib, from_jobset, contexts, n_values):
        seed = grp["source_seed"]
        for gd in grp["graphs"]:
            g = Graph.from_dict(gd)
            assert not validate(g, lib.finalizer, lib), (grp["group_id"], gd["hash"])
            assert g.hash == gd["hash"]
            for it in grp["questions"]:
                base = dict(purpose="source", method="rulegen", mode="src", fold=grp["fold"], n=grp["n"], seed=seed,
                            benchmark=grp["benchmark"], item_id=it, t_context=grp["t_context"], graph=gd,
                            group_id=grp["group_id"], block=0, V=grp["V"], effort=effort, replay_of=from_jobset)
                if model and model != C.MODEL:
                    base["model"] = model
                jobs.append(_job(**base))
                if _r2(base, r2_frac, seed):
                    jobs.append(_job(**dict(base, repeat=2)))
        groups_meta.append({k: grp[k] for k in ("group_id", "benchmark", "t_context", "n", "V", "questions", "graphs")})
    rng_for("job-order-replay", from_jobset, effort, model or C.MODEL, C.MAS_SEED).shuffle(jobs)
    return jobs, dict(groups=groups_meta, replay_of=from_jobset, exec=_exec(effort, caps, model),
                      question_shortfall={})


def role_sets_for_group(lib, grp, n_random=4, role_seed=ROLE_SEED, homogeneous=HOMOGENEOUS_ROLE):
    """The role sets of one v2 group: 'V2' (the group's V), 'H-A05' (every non-Finalizer node an
    alias of A05) and R1..R{n_random}: valid sets by rejection sampling (lib.sample_V) with the role
    seed, distinct from V2 and from each other. Returns ({label: V}, draws)."""
    n, V2 = grp["n"], list(grp["V"])
    sets = {"V2": V2, f"H-{homogeneous}": make_aliases(homogeneous, n - 1) + [lib.finalizer]}
    rng = rng_for("roleset", grp["fold"], grp["benchmark"], grp["t_context"], n, role_seed)
    seen, draws, k = {tuple(sorted(V2))}, 0, 1
    while k <= n_random:
        V = lib.sample_V(n, rng)
        draws += 1
        if draws > 10000:
            raise RuntimeError(f"cannot draw {n_random} distinct role sets for {grp['group_id']}")
        if tuple(sorted(V)) in seen:
            continue
        assert lib.n48_ok(V[:-1], n)
        seen.add(tuple(sorted(V)))
        sets[f"R{k}"] = V
        k += 1
    return sets, draws


def shape_graph(lib, V, shape):
    """'chain' = the default chain G0 (library order, aliases by index, Finalizer last); 'star' = every non-Finalizer node
    -> Finalizer."""
    if shape == "chain":
        g = g0(V, lib)
        g.family = "G0"
    elif shape == "star":
        g = Graph(V, [(w, lib.finalizer) for w in V if w != lib.finalizer], "star", {"aggregator": lib.finalizer})
    else:
        raise ValueError(shape)
    assert not validate(g, lib.finalizer, lib), validate(g, lib.finalizer, lib)
    return g


def build_roles(lib, from_jobset, effort, caps=None, r2_frac=0.25, n_random=4, role_seed=ROLE_SEED, model=None,
                contexts=None, n_values=None, topology_jobset=None, shapes=("chain", "star")):
    """Role lever. Per v2 group: role sets V2 + H-A05 + R1..R4 x two shapes (chain, star) x the
    group's questions, r=2 on a hash subset at r2_frac. The V2 runs that are identical to a topology-replay graph at
    the same effort (V2 chain = G0 always; V2 star = the v2 'parallel' graph when that has no intermediate
    aggregator) are NOT re-run: meta['reuse'] points to `topology_jobset`; otherwise V2 star is run here."""
    jobs, groups_meta = [], []
    for grp in _src_groups(lib, from_jobset, contexts, n_values):
        seed = grp["source_seed"]
        sets, draws = role_sets_for_group(lib, grp, n_random, role_seed)
        by_fam = {gd["family"]: gd for gd in grp["graphs"]}
        reuse, gmeta = {}, dict(group_id=grp["group_id"], benchmark=grp["benchmark"], t_context=grp["t_context"],
                                n=grp["n"], questions=grp["questions"], role_sets=sets, draws=draws, graphs={})
        for label, V in sets.items():
            for shape in shapes:
                g = shape_graph(lib, V, shape)
                gd = g.to_dict()
                gmeta["graphs"][f"{label}/{shape}"] = gd
                if label == "V2":
                    twin = by_fam["G0"] if shape == "chain" else by_fam["parallel"]
                    if twin["hash"] == g.hash:
                        reuse[f"V2/{shape}"] = dict(jobset=topology_jobset, graph_hash=g.hash, family=twin["family"])
                        continue
                    reuse[f"V2/{shape}"] = dict(run_here=True, graph_hash=g.hash,
                                                note=f"v2 '{twin['family']}' graph {twin['hash']} differs "
                                                     f"(aggregator {(twin.get('meta') or {}).get('aggregator')})")
                for it in grp["questions"]:
                    base = dict(purpose="roles", method=shape, mode="src", fold=grp["fold"], n=grp["n"], seed=seed,
                                benchmark=grp["benchmark"], item_id=it, t_context=grp["t_context"], graph=gd,
                                group_id=grp["group_id"], block=0, V=V, role_set=label, shape=shape,
                                effort=effort, roles_of=from_jobset)
                    if model and model != C.MODEL:
                        base["model"] = model
                    jobs.append(_job(**base))
                    if _r2(base, r2_frac, seed):
                        jobs.append(_job(**dict(base, repeat=2)))
        gmeta["reuse"] = reuse
        groups_meta.append(gmeta)
    rng_for("job-order-roles", from_jobset, effort, model or C.MODEL, role_seed).shuffle(jobs)
    return jobs, dict(groups=groups_meta, roles_of=from_jobset, role_seed=role_seed, n_random=n_random,
                      homogeneous_role=HOMOGENEOUS_ROLE, shapes=list(shapes), topology_jobset=topology_jobset,
                      exec=_exec(effort, caps, model))


def build_sa(lib, from_jobsets, efforts=("minimal", "low", "medium"), k=8, max_out=16000, model=None,
             contexts=None, items=None, prompt_version="prescreen"):
    """L0 and L1: single agent with the single-agent prompts (executor.run_single) on the
    questions of the v2 groups (one question set per context, shared by its n=4 / n=7 groups): every effort x
    k samples (repeat = sample index 1..k)."""
    jobs, ctx_meta = [], {}
    for grp in _src_groups(lib, from_jobsets, contexts):
        spec = f"{grp['benchmark']}:{grp['t_context']}"
        if spec in ctx_meta:
            assert ctx_meta[spec]["questions"] == grp["questions"], spec
            ctx_meta[spec]["v2_groups"].append(grp["group_id"])
            continue
        ctx_meta[spec] = dict(fold=grp["fold"], questions=grp["questions"], v2_groups=[grp["group_id"]],
                              source_jobset=grp["source_jobset"])
        qs = [q for q in grp["questions"] if not items or q in items]
        for eff in efforts:
            if model:
                C.check_effort(model, eff)
            for q in qs:
                for s_ in range(1, k + 1):
                    j = dict(purpose="sa", method=f"SA-{eff}", mode="src", fold=grp["fold"], n=1,
                             seed=grp["source_seed"], benchmark=grp["benchmark"], item_id=q,
                             t_context=grp["t_context"], group_id=f"{grp['fold']}|{spec}", block=0, single=True,
                             prompt_version=prompt_version, effort=eff, max_out=max_out, repeat=s_,
                             structure="single", config=f"SA-{eff}")
                    if model and model != C.MODEL:
                        j["model"] = model
                    jobs.append(_job(**j))
    rng_for("job-order-sa", ",".join(sorted(ctx_meta)), model or C.MODEL, C.MAS_SEED).shuffle(jobs)
    return jobs, dict(contexts=ctx_meta, efforts=list(efforts), k=k, sa_max_out=max_out,
                      exec=_exec(None, None, model))


def _sa_key(job):
    return (job["benchmark"], job["item_id"], job["effort"], int(job["repeat"]), int(job["max_out"]),
            job.get("prompt_version"), job.get("model") or C.MODEL)


def import_sa_reuse(name, from_jobset):
    """Copy completed single-agent runs of `from_jobset` (e.g. the E pilot's SA-low x8 / SA-medium x4) that match a
    job of `name` exactly (benchmark, question, effort, sample index, max_out, prompt, model) into name/runs.jsonl.gz
    under the new run_id, with rec['reused_from'] = {jobset, run_id}. Idempotent; no API calls, no spend."""
    from .harness import append_runs, latest_runs
    d = C.OUT / name
    want = {}
    for line in (d / "jobs.jsonl").read_text().splitlines():
        j = json.loads(line)
        want[_sa_key(j)] = j
    have = latest_runs(d / "runs.jsonl.gz")
    out = []
    for r in latest_runs(C.OUT / from_jobset / "runs.jsonl.gz").values():
        jb = r["job"]
        if not jb.get("single") or r["status"] != "completed":
            continue
        j = want.get(_sa_key(jb))
        if j is None or j["run_id"] in have:
            continue
        rec = dict(r, run_id=j["run_id"], job={k: v for k, v in j.items() if k != "run_id"},
                   reused_from=dict(jobset=from_jobset, run_id=r["run_id"]))
        out.append(rec)
    append_runs(d / "runs.jsonl.gz", out)
    meta = json.loads((d / "meta.json").read_text())
    from collections import Counter
    meta.setdefault("reused", {})[from_jobset] = dict(
        runs=len(out) + sum(1 for x in have.values() if (x.get("reused_from") or {}).get("jobset") == from_jobset),
        by_effort=dict(Counter(x["job"]["effort"] for x in out)), note="copied records; not re-executed, not re-billed")
    (d / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    return len(out)


# ---------------------------------------------------------------------- write
def write_jobset(name, jobs, meta, lib, params, force=False):
    d = C.OUT / name
    d.mkdir(parents=True, exist_ok=True)
    seen, uniq = set(), []
    for j in jobs:
        if j["run_id"] not in seen:
            seen.add(j["run_id"])
            uniq.append(j)
    body = "".join(json.dumps(j, ensure_ascii=False, sort_keys=True) + "\n" for j in uniq)
    p = d / "jobs.jsonl"
    if p.exists() and p.read_text() != body and not force:
        raise SystemExit(f"{p} exists with different content; use --force to replace (runs already logged stay)")
    p.write_text(body)
    from collections import Counter
    m = dict(name=name, params=params, library=lib.describe(), n_jobs=len(uniq), n_duplicates_dropped=len(jobs) - len(uniq),
             by_benchmark=dict(Counter(j["benchmark"] for j in uniq)), by_method=dict(Counter(j["method"] for j in uniq)),
             by_n=dict(Counter(str(j["n"]) for j in uniq)),
             est_calls=sum(1 if j.get("single") else len(j["graph"]["nodes"]) for j in uniq),
             jobs_sha256=hashlib.sha256(body.encode()).hexdigest())
    m.update(meta)
    with open(d / "meta.json", "w") as fh:
        json.dump(m, fh, indent=1, ensure_ascii=False)
    return d, m
