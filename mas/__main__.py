"""Command line of the executor (run from the repository root):

  python -m mas build-source-v2 --fold M|C|Q --name NAME --contexts bench:ctx ... [--n 4 7] [--J 8] [--q 32]
                        [--r2-frac 0.25] [--pool source_label] [--exclude-jobsets ...] [--effort E] [--caps JSON]
  python -m mas build-source-v2-replay --from-jobset srcM_pilot_v2_low --name NAME --effort E [--caps JSON]
                        [--r2-frac 0.5] [--model M] [--contexts bench:ctx ...] [--n 4]
  python -m mas build-roles --from-jobset srcM_pilot_v2_low --name NAME --effort E [--caps JSON] [--r2-frac 0.25]
                        [--topology-jobset NAME] [--n-random 4] [--role-seed 20261007] [--model M] [--contexts ..] [--n ..]
  python -m mas build-sa --from-jobsets srcM_pilot_v2_low srcC_pilot_v2_low --name NAME [--efforts minimal low medium]
                        [--k 8] [--max-out 16000] [--model M] [--contexts ..] [--reuse-from srcE_pilot_effort]
  python -m mas build-effort [--name srcE_pilot_effort] [--r2-frac 0.25]
  python -m mas run     --jobset NAME [--max-usd X] [--concurrency 64] [--limit N] [--mock] [--log-full]
                        [--model M (must match meta exec.model)] [--tpm per-model default] [--rpm 5000]
                        [--ramp-start 1000000] [--max-out 2000] [--no-grade]
  python -m mas status  --jobset NAME
  python -m mas grade   --jobset NAME      (mathematics and question answering; code: graders/tools/mas_code.py)
"""
import argparse
import asyncio
import json
import sys

from . import config as C

EFFORTS = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]


def _lib(args):
    from .roles import load_library
    return load_library(path=getattr(args, "library", None), which=getattr(args, "which_lib", "auto"))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mas")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--library", default=None, help="role library json (default: library/family_A_final.json)")
        p.add_argument("--which-lib", default="auto", choices=["auto", "final"])
        p.add_argument("--seed", type=int, default=C.MAS_SEED)

    p = sub.add_parser("build-source-v2"); common(p)
    p.add_argument("--fold", default="M", choices=["M", "C", "Q"])
    p.add_argument("--name", required=True)
    p.add_argument("--contexts", nargs="+", required=True, help="bench:t_context, e.g. math:geometry|L5")
    p.add_argument("--n", type=int, nargs="+", default=[4, 7])
    p.add_argument("--J", type=int, default=8)
    p.add_argument("--q", type=int, default=32)
    p.add_argument("--r2-frac", type=float, default=0.25)
    p.add_argument("--exclude-jobsets", nargs="*", default=[])
    p.add_argument("--effort", default=None, choices=[None] + EFFORTS)
    p.add_argument("--caps", default=None, help='json {"P":6000,"A":6000,"F":6000,"S":4000,"C":4000}')
    p.add_argument("--model", default=None)
    p.add_argument("--pool", default="source_label", help="manifest pool (QA fold Q: qa_reserve_label)")
    p.add_argument("--force", action="store_true")

    def replay_common(p, many=False):
        if many:
            p.add_argument("--from-jobsets", nargs="+", required=True)
        else:
            p.add_argument("--from-jobset", required=True)
        p.add_argument("--name", required=True)
        p.add_argument("--model", default=None, help=f"worker model (default {C.MODEL})")
        p.add_argument("--contexts", nargs="*", default=None, help="subset: bench:t_context specs")
        p.add_argument("--n", type=int, nargs="*", default=None)
        p.add_argument("--force", action="store_true")

    p = sub.add_parser("build-source-v2-replay"); common(p); replay_common(p)
    p.add_argument("--effort", required=True, choices=EFFORTS)
    p.add_argument("--caps", default=None)
    p.add_argument("--r2-frac", type=float, default=0.25)

    p = sub.add_parser("build-roles"); common(p); replay_common(p)
    p.add_argument("--effort", required=True, choices=EFFORTS)
    p.add_argument("--caps", default=None)
    p.add_argument("--r2-frac", type=float, default=0.25)
    p.add_argument("--n-random", type=int, default=4)
    p.add_argument("--role-seed", type=int, default=20261007)
    p.add_argument("--topology-jobset", default=None, help="replay job set at the same effort whose runs the V2 "
                                                             "chain / star reuse")

    p = sub.add_parser("build-sa"); common(p); replay_common(p, many=True)
    p.add_argument("--efforts", nargs="+", default=["minimal", "low", "medium"], choices=EFFORTS)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--max-out", type=int, default=16000)
    p.add_argument("--items", nargs="*", default=None, help="restrict to these question ids (probes)")
    p.add_argument("--reuse-from", nargs="*", default=[], help="job sets whose matching SA runs are copied in")
    p.add_argument("--prompt-version", default="prescreen", choices=["prescreen", "prescreen_numbered"],
                   help="QA only: prescreen_numbered = the single-agent instruction with the numbered paragraphs that MAS nodes see")

    p = sub.add_parser("build-effort"); common(p)
    p.add_argument("--name", default="srcE_pilot_effort")
    p.add_argument("--r2-frac", type=float, default=0.25)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("run"); common(p)
    p.add_argument("--jobset", required=True)
    p.add_argument("--max-usd", type=float, default=None)
    p.add_argument("--concurrency", type=int, default=64, help="concurrent MAS runs")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--only", nargs="*", default=None, help="job filters key=value (e.g. benchmark=math n=4)")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--mock-fail", type=float, default=0.0)
    p.add_argument("--mock-trunc", type=float, default=0.0)
    p.add_argument("--log-full", action="store_true")
    p.add_argument("--model", default=None, help="worker model; must equal the job set's meta exec.model")
    p.add_argument("--tpm", type=int, default=None, help="default: config.MODEL_LIMITS[model]")
    p.add_argument("--rpm", type=int, default=None)
    p.add_argument("--keys", nargs="*", default=None, help="API key aliases (config.API_KEYS); default: all set")
    p.add_argument("--ramp-period", type=float, default=None, help="seconds per x1.5 ramp step (default 900)")
    p.add_argument("--ramp-start", type=int, default=C.RAMP_START_TPM)
    p.add_argument("--max-out", type=int, default=None, help="override all per-call caps (default: per role type)")
    p.add_argument("--allow-library-mismatch", action="store_true")
    p.add_argument("--grading-mode", default=C.GRADING_MODE, choices=["lenient", "strict"])
    p.add_argument("--charge-mode", default="sum", choices=["sum", "max", "lean"],
                   help="limiter pre-charge per call: est. input + max_out (sum, default) or max of the two")
    p.add_argument("--no-grade", action="store_true")
    p.add_argument("--grade-workers", type=int, default=3)

    p = sub.add_parser("status"); common(p)
    p.add_argument("--jobset", required=True)
    p.add_argument("--by", default="benchmark", help="job field to group by (benchmark, method, n, t_context, ...)")

    p = sub.add_parser("grade"); common(p)
    p.add_argument("--jobset", required=True)
    p.add_argument("--mode", default=C.GRADING_MODE, choices=["lenient", "strict"])
    p.add_argument("--force", action="store_true", help="re-grade every completed run (e.g. after a mode change)")

    args = ap.parse_args(argv)
    from . import jobs as Jb

    if args.cmd.startswith("build-"):
        lib = _lib(args)
        params = {k: v for k, v in vars(args).items() if k not in ("cmd",)}
        if args.cmd == "build-source-v2":
            jobs, meta = Jb.build_source_v2(lib, args.fold, args.contexts, tuple(args.n), args.J, args.q, args.r2_frac,
                                            pool=args.pool, exclude_jobsets=args.exclude_jobsets, seed=args.seed,
                                            effort=args.effort)
            meta["exec"] = {k: v for k, v in dict(effort=args.effort, model=args.model or C.MODEL,
                                                  max_out_by_type=json.loads(args.caps) if args.caps else None).items() if v}
            C.check_effort(args.model, args.effort)
            if meta["question_shortfall"]:
                print("QUESTION SHORTFALL (used what was available):", meta["question_shortfall"])
        elif args.cmd == "build-source-v2-replay":
            jobs, meta = Jb.build_source_v2_replay(lib, args.from_jobset, args.effort,
                                                   json.loads(args.caps) if args.caps else None, args.r2_frac,
                                                   args.model, args.contexts, args.n)
        elif args.cmd == "build-roles":
            jobs, meta = Jb.build_roles(lib, args.from_jobset, args.effort, json.loads(args.caps) if args.caps else None,
                                        args.r2_frac, args.n_random, args.role_seed, args.model, args.contexts, args.n,
                                        args.topology_jobset)
        elif args.cmd == "build-sa":
            jobs, meta = Jb.build_sa(lib, args.from_jobsets, tuple(args.efforts), args.k, args.max_out, args.model,
                                     args.contexts, set(args.items) if args.items else None, args.prompt_version)
        else:
            jobs, meta = Jb.build_effort(lib, r2_frac=args.r2_frac, seed=args.seed)
        d, m = Jb.write_jobset(args.name, jobs, meta, lib, params, force=args.force)
        print(json.dumps({k: m[k] for k in ("name", "n_jobs", "n_duplicates_dropped", "by_benchmark", "by_method",
                                             "by_n", "est_calls")}, indent=1))
        if args.cmd == "build-sa":
            for src in args.reuse_from:
                print("reused from", src, ":", Jb.import_sa_reuse(args.name, src), "runs copied")
        print("wrote", d)
        return

    if args.cmd == "run":
        from .harness import Runner
        from .llm import MockLLM, OpenAILLM, limiter_for_model
        meta = json.loads((C.OUT / args.jobset / "meta.json").read_text())
        model = (meta.get("exec") or {}).get("model") or C.MODEL
        if args.model and args.model != model:
            sys.exit(f"--model {args.model} does not match the job set's model {model}")
        lim = limiter_for_model(model, tpm=args.tpm, rpm=args.rpm, ramp_start=args.ramp_start)
        if args.ramp_period:
            lim.ramp_period = args.ramp_period
        llm = (MockLLM(lim, fail_rate=args.mock_fail, trunc_rate=args.mock_trunc, model=model,
                       keys=args.keys or ["k1"]) if args.mock
               else OpenAILLM(lim, model=model, charge_mode=args.charge_mode, keys=args.keys))
        print("API key aliases in use:", llm.keys, flush=True)
        if args.mock and not args.jobset.startswith("mock"):
            sys.exit("--mock runs must use a job set whose name starts with 'mock' (keeps mock records apart)")
        only = dict(x.split("=", 1) for x in args.only) if args.only else None
        r = Runner(args.jobset, llm, _lib(args), max_usd=args.max_usd, concurrency=args.concurrency,
                   max_out=args.max_out, log_full=args.log_full, grade=not args.no_grade,
                   grade_workers=args.grade_workers, limit=args.limit, only=only,
                   allow_library_mismatch=args.allow_library_mismatch, grading_mode=args.grading_mode)
        print(json.dumps(asyncio.run(r.run()), indent=1))
        return

    if args.cmd == "status":
        from .harness import summarize
        print(json.dumps(summarize(C.OUT / args.jobset / "runs.jsonl.gz", args.by), indent=1))
        return

    if args.cmd == "grade":
        from .harness import regrade
        print("graded", regrade(args.jobset, mode=args.mode, force=args.force))


if __name__ == "__main__":
    main()
