"""QA graders.

HotpotQA (distractor): official hotpot_evaluate_v1 semantics, per example:
  answer EM / F1 / precision / recall (SQuAD normalisation; yes/no/noanswer must match exactly),
  supporting-facts EM / F1 / precision / recall over the SET of (title, sentence id) pairs,
  joint_prec = ans_prec * sp_prec, joint_recall = ans_recall * sp_recall,
  joint F1 = 2 jp jr / (jp + jr)  (this is NOT ans_F1 * sp_F1 in general), joint EM = EM * sp_EM.
  Primary score = joint F1. If the answer or the supporting facts are missing, the official script cannot
  evaluate the joint metric and counts 0 for it (still dividing by N); we do the same.
  Item schema: {"id", "answer": str, "supporting_facts": [[title, sid], ...], "context": [[title, [sents]], ...]}
  (context is optional; used only to map predicted titles onto the given titles).

MuSiQue (answerable): answer F1 = max over [answer] + answer_aliases (official MuSiQue metric, SQuAD
  normalisation); EM likewise. Item schema: {"id", "answer": str, "answer_aliases": [str, ...]}
  (the pre-screen manifest form {"answers": [...]} is accepted too).
"""

import re
import string
from collections import Counter

from .extract import extract_answer_line, parse_hotpot_finalizer


def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def hotpot_answer_scores(pred, gold):
    """(em, f1, prec, recall) exactly as hotpot_evaluate_v1."""
    np_, ng = normalize_answer(pred), normalize_answer(gold)
    em = float(np_ == ng)
    if np_ in ("yes", "no", "noanswer") and np_ != ng:
        return em, 0.0, 0.0, 0.0
    if ng in ("yes", "no", "noanswer") and np_ != ng:
        return em, 0.0, 0.0, 0.0
    pt, gt = np_.split(), ng.split()
    common = Counter(pt) & Counter(gt)
    same = sum(common.values())
    if same == 0:
        return em, 0.0, 0.0, 0.0
    p, r = same / len(pt), same / len(gt)
    return em, 2 * p * r / (p + r), p, r


def hotpot_sp_scores(pred_pairs, gold_pairs):
    """(em, f1, prec, recall) exactly as hotpot_evaluate_v1.update_sp."""
    cur = set(map(tuple, pred_pairs))
    gold = set(map(tuple, gold_pairs))
    tp = len(cur & gold)
    fp = len(cur - gold)
    fn = len(gold - cur)
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return (1.0 if fp + fn == 0 else 0.0), f1, prec, rec


def hotpot_joint(ans, sp):
    em, _, p, r = ans
    sem, _, sp_p, sp_r = sp
    jp, jr = p * sp_p, r * sp_r
    jf1 = 2 * jp * jr / (jp + jr) if jp + jr > 0 else 0.0
    return dict(joint_em=em * sem, joint_f1=jf1, joint_prec=jp, joint_recall=jr)


def squad_f1(pred, gold):
    """Token F1 without the HotpotQA yes/no rule (MuSiQue official / pre-screen `_f1`)."""
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    pr, rc = same / len(p), same / len(g)
    return 2 * pr * rc / (pr + rc)


def grade_hotpotqa(item, text, opts):
    titles = [c[0] for c in item["context"]] if item.get("context") else None
    if opts.qa_answer_rule == "prescreen":
        pred = extract_answer_line(text, prescreen=True)
        parsed = dict(answer=pred or None, supporting_facts=[], sp_found=False, parse=None)
    else:
        parsed = parse_hotpot_finalizer(text, titles)
    ans_txt = parsed["answer"]
    gold = item["answer"] if isinstance(item.get("answer"), str) else item["answers"][0]
    det = dict(extracted=ans_txt, supporting_facts=[list(p) for p in parsed["supporting_facts"]],
               sp_found=parsed["sp_found"], parse=parsed["parse"])
    if opts.hotpot_metric == "answer_f1":  # pre-screen: answer F1 (max over answers, no yes/no rule)
        golds = [item["answer"]] if isinstance(item.get("answer"), str) else item["answers"]
        pred = ans_txt or ""
        det["answer_f1"] = max(squad_f1(pred, a) for a in golds)
        det["answer_em"] = float(max(normalize_answer(pred) == normalize_answer(a) for a in golds))
        return det["answer_f1"], ("ok" if ans_txt else "model_failure"), (None if ans_txt else "no_answer"), det
    ans = hotpot_answer_scores(ans_txt or "", gold) if ans_txt is not None else (0.0, 0.0, 0.0, 0.0)
    sp = hotpot_sp_scores(parsed["supporting_facts"], item["supporting_facts"])
    det.update(answer_em=ans[0], answer_f1=ans[1], answer_prec=ans[2], answer_recall=ans[3],
               sp_em=sp[0], sp_f1=sp[1], sp_prec=sp[2], sp_recall=sp[3])
    if ans_txt is None or not parsed["sp_found"]:
        det.update(joint_em=0.0, joint_f1=0.0, joint_prec=0.0, joint_recall=0.0)
        ft = "no_answer" if ans_txt is None else "no_supporting_facts"
        if ans_txt is None and not parsed["sp_found"]:
            ft = "no_answer_no_supporting_facts"
        return 0.0, "model_failure", ft, det
    if titles is not None:
        unknown = [list(p) for p in parsed["supporting_facts"] if p[0] not in titles]
        if unknown:
            det["unknown_titles"] = unknown[:10]
    det.update(hotpot_joint(ans, sp))
    s = det["joint_f1"]
    return s, "ok", (None if s >= 1.0 else "partial" if s > 0 else "wrong_answer"), det


def grade_musique(item, text, opts):
    golds = item.get("answers") or ([item["answer"]] + list(item.get("answer_aliases") or []))
    pred = extract_answer_line(text, prescreen=(opts.qa_answer_rule == "prescreen"))
    f1 = max(squad_f1(pred, a) for a in golds)
    em = float(max(normalize_answer(pred) == normalize_answer(a) for a in golds))
    det = dict(extracted=pred, answer_f1=f1, answer_em=em)
    if not pred:
        return f1, "model_failure", "no_answer", det
    return f1, "ok", (None if f1 >= 1.0 else "partial" if f1 > 0 else "wrong_answer"), det
