"""Run one MAS graph (or a single-agent baseline) on one question.

Node input (system) = role prompt (neutral part + input rule + category-specific part).
Node input (user)   = TASK block (task statement; QA paragraphs numbered P{p}.S{s}) + the outputs of the node's
                      direct predecessors in canonical (library) order, labelled with the sender's role name.
Nodes at the same topological depth run concurrently. The Finalizer's output is the graded answer.
If any call ends as an infrastructure failure after retries, the run stops and is recorded as status
'infra_failure' (re-run on resume; never scored as 0).

Log economy: every call stores its output text, usage, timing, status and the hashes of its system and user
messages; the system prompt texts go once into prompt_registry.jsonl, the user message is rebuilt exactly by
`rebuild_user()` from the task text + the logged upstream outputs (pass log_full=True to store it inline).
"""
import asyncio
import time

from .config import MESSAGE_WORD_LIMIT
from .graphs import Graph, depth_layers
from .roles import base_role, sha

EMPTY = "(empty output)"


def _node_ctx(item):
    return item["category"], item.get("code_target") or "stdin", item.get("qa_set") or "hotpotqa"


def _mo(lib, rid, max_out):
    """Per-call output cap: the default of the role type, unless overridden by an int (all roles) or a {type: cap} dict."""
    if isinstance(max_out, dict):
        return int(max_out[lib.type[rid]])
    return max_out if max_out else lib.max_out(rid)


def _len_flags(lib, rid, text):
    w = len((text or "").split())
    return dict(words=w, over_word_limit=(lib.emits_message(rid) and w > MESSAGE_WORD_LIMIT))


async def run_graph(job, item, lib, llm, max_out=None, registry=None, log_full=False):
    g = Graph.from_dict(job["graph"])
    cat, ct, qs = _node_ctx(item)
    layers, depth = depth_layers(g, key=lambda v: lib.order[v])
    outputs, calls = {}, []
    t_run = time.time()
    status = "completed"
    crit = {}

    async def node(v):
        preds = lib.sort(g.preds(v))
        upstream = [(lib.name(p), outputs[p] or EMPTY) for p in preds]
        system = lib.system_prompt(v, cat, ct, qs)
        user = lib.render_user(item["task_text"], upstream)
        if registry is not None:
            registry.add(system)
        node_mo = job.get("node_max_out") or {}
        mo = int(node_mo[v]) if v in node_mo else _mo(lib, v, max_out)
        eff = (job.get("node_effort") or {}).get(v)          # per-node effort (E pilot); None = runner default
        r = await llm.call(system, user, mo, effort=eff, model=job.get("model"))
        c = dict(role=v, name=lib.name(v), type=lib.type[v], depth=depth[v], preds=preds, max_output_tokens=mo,
                 effort=r.get("effort"), model=r.get("model"), key=r.get("key"), role_base=base_role(v),
                 **_len_flags(lib, v, r.get("output_text")),
                 system_sha=sha(system), user_sha=sha(user), user_chars=len(user),
                 status=r["status"], truncated=r.get("truncated", False), incomplete=r.get("incomplete"),
                 output_text=r.get("output_text"), usage=r.get("usage"), cost_usd=r.get("cost_usd", 0.0),
                 latency_s=r.get("latency_s"), t_start=r.get("t_start"), attempts=r.get("attempts"),
                 errors=r.get("errors") or None, response_id=r.get("response_id"), infra=r.get("infra", False))
        if r.get("cap_clamped"):
            c["cap_clamped"] = r["cap_clamped"]                 # llm_local clamp_context (truncation re-runs)
        if log_full:
            c["user"] = user
        return v, c

    for layer in layers:
        res = await asyncio.gather(*(node(v) for v in layer))
        for v, c in res:
            calls.append(c)
            outputs[v] = c["output_text"]
            crit[v] = (c["latency_s"] or 0) + max([crit[p] for p in c["preds"]] or [0])
        if any(c["infra"] for _, c in res):
            status = "infra_failure"
            break
    fin = next((c for c in calls if c["role"] == lib.finalizer), None)
    rec = _totals(calls)
    rec.update(status=status, wall_s=round(time.time() - t_run, 3),
               critical_path_s=round(max(crit.values()) if crit else 0, 3),
               final=dict(text=fin["output_text"] if fin else None, truncated=fin["truncated"] if fin else None),
               calls=calls)
    return rec


# ---------------------------------------------------------------------- single agent with pre-screen prompts
MATH_V3 = ("Solve the following problem. Work through it step by step and show your reasoning before "
           "answering. Do not ask for clarification; if something is ambiguous, state your assumption and "
           "continue. After your reasoning, end your response with one final line of exactly this form:\n"
           "Final answer: \\boxed{<answer>}\n\n"
           "Problem: {problem}")


def _v4d_rule(target):
    """The rule block of the single-agent code prompt."""
    return ("Start your response immediately with a ```python code block and put everything inside that one block. "
            "At the top of the block, write your step-by-step reasoning as Python comments (# ...); below the comments, "
            f"write {target}. Then close the block; write nothing outside it. Do not ask for clarification; if something "
            "is ambiguous, state your assumption in a comment and continue. The code is mandatory: never abstain and "
            "never stop after the comments. If you are unsure that your approach is correct or fast enough, still write "
            "your best complete attempt (for example a simpler or brute-force solution).")


# Scaffolded single call of the generation experiment (experiments/generation): one call that writes out the three
# steps of the partition-and-merge structure (split into sub-questions, answer them in order, combine). QA uses the
# numbered paragraphs.
SCAFFOLD_MATH = ("Solve the following problem. Work in three written steps. Step 1: split the problem into 2-5 ordered "
                 "sub-questions (intermediate quantities, cases or lemmas), each answerable once the earlier ones are "
                 "answered. Step 2: answer the sub-questions in order, showing your reasoning. Step 3: combine the "
                 "sub-answers into the answer to the problem. Do not ask for clarification; if something is ambiguous, "
                 "state your assumption and continue. After your reasoning, end your response with one final line of "
                 "exactly this form:\n"
                 "Final answer: \\boxed{<answer>}\n\n"
                 "Problem: {problem}")
SCAFFOLD_QA = ("Answer the question using the paragraphs below. Work in three written steps. Step 1: split the "
               "question into 2-5 ordered sub-questions, one per hop, each answerable once the earlier ones are "
               "answered. Step 2: answer the sub-questions in order, citing the sentence ids you rely on (e.g. P3.S1); "
               "the answer of one sub-question is the subject of the next. Step 3: combine the sub-answers into the "
               "answer to the question. Do not ask for clarification. Then give a short answer (an entity, date, "
               "number, or yes/no) on one final line of exactly this form:\n"
               "Answer: <answer>\n\n")


def prescreen_prompt(item, variant="prescreen"):
    """The single-agent prompt of each domain (mathematics, code, question answering).
    variant 'scaffold' (math, QA): the three-step scaffolded single call of the generation experiment."""
    if variant == "scaffold":
        if item["category"] == "math":
            return SCAFFOLD_MATH.replace("{problem}", item["problem_text"])
        if item["category"] == "qa":
            return SCAFFOLD_QA + f"{item['qa_numbered']}\n\nQuestion: {item['qa_question']}"
        raise ValueError(f"no scaffold prompt for {item['benchmark']}")
    if item["category"] == "math":
        return MATH_V3.replace("{problem}", item["problem_text"])
    if item["category"] == "qa":                       # pre-screen QA prompt v3 (prescreen.py prompt_for)
        paras = "\n\n".join(item["qa_paragraphs"])
        if variant == "prescreen_numbered":            # same instruction, MAS-node context rendering
            paras = item["qa_numbered"]
        return ("Answer the question using the paragraphs below. First reason step by step: identify the "
                "relevant paragraphs and connect the facts needed to answer. Do not ask for clarification. Then "
                "give a short answer (an entity, date, number, or yes/no) on one final line of exactly this form:\n"
                "Answer: <answer>\n\n"
                f"{paras}\n\nQuestion: {item['qa_question']}")
    if item["benchmark"] == "codeforces":
        target = "the complete Python 3 program, which reads from standard input and writes to standard output"
        return ("Solve the following competitive programming problem in Python 3. " + _v4d_rule(target) +
                f"\n\nProblem: {item['problem_text']}")
    raise ValueError(f"no pre-screen single-agent prompt for {item['benchmark']}")


async def run_single(job, item, llm, log_full=False):
    """One single-agent call (prompt as the user input, no instructions) at job['effort'] / job['max_out']."""
    prompt = prescreen_prompt(item, job.get("prompt_version", "prescreen"))
    t_run = time.time()
    r = await llm.call(None, prompt, int(job["max_out"]), effort=job["effort"], model=job.get("model"))
    c = dict(role="SA", name="single agent (pre-screen prompt)", type="SA", depth=0, preds=[],
             max_output_tokens=int(job["max_out"]), effort=r.get("effort"), model=r.get("model"), key=r.get("key"), words=len((r.get("output_text") or "").split()),
             over_word_limit=False, system_sha=None, user_sha=sha(prompt), user_chars=len(prompt), status=r["status"],
             truncated=r.get("truncated", False), incomplete=r.get("incomplete"), output_text=r.get("output_text"),
             usage=r.get("usage"), cost_usd=r.get("cost_usd", 0.0), latency_s=r.get("latency_s"),
             t_start=r.get("t_start"), attempts=r.get("attempts"), errors=r.get("errors") or None,
             response_id=r.get("response_id"), infra=r.get("infra", False))
    if r.get("cap_clamped"):
        c["cap_clamped"] = r["cap_clamped"]
    if log_full:
        c["user"] = prompt
    rec = _totals([c])
    rec.update(status="infra_failure" if c["infra"] else "completed", wall_s=round(time.time() - t_run, 3),
               critical_path_s=round(c["latency_s"] or 0, 3),
               final=dict(text=c["output_text"], truncated=c["truncated"]), calls=[c])
    return rec


def _totals(calls):
    u = [c.get("usage") or {} for c in calls]
    by_key = {}
    for c in calls:
        if c.get("key"):
            by_key[c["key"]] = round(by_key.get(c["key"], 0.0) + (c["cost_usd"] or 0), 7)
    return dict(n_calls=len(calls), cost_usd=round(sum(c["cost_usd"] or 0 for c in calls), 7), cost_by_key=by_key,
                in_tok=sum(x.get("input_tokens", 0) for x in u),
                out_tok=sum(x.get("output_tokens", 0) for x in u),
                reasoning_tok=sum((x.get("output_tokens_details") or {}).get("reasoning_tokens", 0) or 0 for x in u),
                cached_tok=sum((x.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0 for x in u),
                n_truncated=sum(1 for c in calls if c["truncated"]),
                n_over_word_limit=sum(1 for c in calls if c.get("over_word_limit")),
                n_retries=sum(max(0, (c["attempts"] or 1) - 1) for c in calls))


def rebuild_user(rec, item, lib, call_index):
    """Exact user message of one logged call (verify with call['user_sha'])."""
    c = rec["calls"][call_index]
    outs = {x["role"]: x["output_text"] for x in rec["calls"]}
    upstream = [(lib.name(p), outs[p] or EMPTY) for p in c["preds"]]
    return lib.render_user(item["task_text"], upstream)
