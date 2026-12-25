"""Answer extraction from a final response text (math boxes, code blocks, QA answers, HotpotQA Finalizer output).

Rules (documented in graders/README.md, "Extraction rules"):
  math   the content of the LAST CLOSED \\boxed{...} (also \\fbox{...}, and the brace-less `\\boxed 5` form of
         Hendrycks' last_boxed_only_string). A trailing unclosed \\boxed{ (truncated output) is skipped and the
         previous closed box is used. `last_boxed_prescreen` reproduces the pre-screen rule (only the very last
         \\boxed occurrence is considered; if it is unclosed there is no answer).
  code the last closed ```python / ```py / ```python3 / bare ``` block (if there are none, the last
         closed block of any language). With accept_unclosed=True (formal default) a final ``` block that is
         opened but never closed (python-tagged or bare) is also accepted. accept_unclosed=False reproduces
         the pre-screen semantics exactly.
  qa     the text after the last `Answer:` (case-insensitive, markdown emphasis stripped).
  hotpot the Finalizer format defined in HOTPOT_FINALIZER_FORMAT (answer line + supporting facts list), parsed
         robustly (JSON object, JSON / Python list literal, or one fact per line).
"""

import ast
import json
import re

# ------------------------------------------------------------------ math


def _box_spans(text):
    """Yield (start, content or None) for each \\boxed / \\fbox occurrence in order; None if unclosed."""
    for m in re.finditer(r"\\(?:boxed|fbox)", text):
        i = m.end()
        # brace-less form: "\boxed 5" (Hendrycks); content runs to the next '$' or whitespace
        if i < len(text) and text[i] == " ":
            rest = text[i + 1:]
            mm = re.match(r"([^\s$]+)", rest)
            yield m.start(), (mm.group(1) if mm else None)
            continue
        j = i
        while j < len(text) and text[j] in " \t":
            j += 1
        if j >= len(text) or text[j] != "{":
            yield m.start(), None
            continue
        depth = 0
        content = None
        for k in range(j, len(text)):
            c = text[k]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    content = text[j + 1:k]
                    break
        yield m.start(), content


def last_boxed(text):
    """Content of the last CLOSED \\boxed{...} / \\fbox{...}; None if there is none."""
    if not text:
        return None
    last = None
    for _, c in _box_spans(text):
        if c is not None:
            last = c
    return last


def last_boxed_prescreen(text):
    """Exact pre-screen rule (prescreen.py `_last_boxed`): only the last `\\boxed` (else last `\\fbox`)."""
    if not text:
        return None
    i = text.rfind("\\boxed")
    if i < 0:
        i = text.rfind("\\fbox")
        if i < 0:
            return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
    return None


# ------------------------------------------------------------------ code

_PY_TAGS = ("python", "py", "python3", "")
_BLOCK_RE = re.compile(r"```[ \t]*([A-Za-z0-9_+\-]*)[ \t]*\n(.*?)```", re.S)
_OPEN_RE = re.compile(r"```[ \t]*([A-Za-z0-9_+\-]*)[ \t]*\n(.*)\Z", re.S)


def _is_real_code(tree):
    """At least one statement that is more than a bare name / constant (so prose like `Yes` or `42` is rejected)."""
    import ast as _ast
    for node in tree.body:
        if isinstance(node, _ast.Expr) and isinstance(node.value, (_ast.Constant, _ast.Name)):
            continue
        return True
    return False


def unfenced_code(text, max_trim=8):
    """Lenient rule for a response with NO code fence at all: the whole response is the program if it parses
    with ast.parse (parsing only, nothing is executed). Otherwise up to `max_trim` leading prose lines and up to
    `max_trim` trailing non-code lines are dropped (smallest total trim first) until it parses. Returns the code,
    (trimmed_head, trimmed_tail), or (None, None)."""
    import ast as _ast
    if not text or "```" in text:
        return None, None
    lines = text.strip("\n").split("\n")
    if not lines:
        return None, None
    for total in range(0, 2 * max_trim + 1):
        for head in range(0, min(total, max_trim) + 1):
            tail = total - head
            if tail > max_trim or head + tail >= len(lines):
                continue
            cand = "\n".join(lines[head:len(lines) - tail])
            try:
                tree = _ast.parse(cand)
            except (SyntaxError, ValueError):
                continue
            if _is_real_code(tree):
                return cand + "\n", (head, tail)
    return None, None


def extract_code(text, accept_unclosed=True, accept_unfenced=False):
    """Return (code or None, info dict). info['source'] in {closed_python, closed_other, unclosed, unfenced, none}."""
    text = text or ""
    blocks = list(_BLOCK_RE.finditer(text))
    if accept_unclosed:
        tail_start = blocks[-1].end() if blocks else 0
        m = _OPEN_RE.search(text, tail_start)
        if m and m.group(1).lower() in _PY_TAGS and m.group(2).strip():
            return m.group(2), dict(source="unclosed", n_blocks=len(blocks))
    if not blocks:
        if accept_unfenced:
            code, trim = unfenced_code(text)
            if code is not None:
                return code, dict(source="unfenced", n_blocks=0, trimmed_lines=list(trim))
        return None, dict(source="none", n_blocks=0)
    py = [b.group(2) for b in blocks if b.group(1).lower() in _PY_TAGS]
    if py:
        return py[-1], dict(source="closed_python", n_blocks=len(blocks))
    return blocks[-1].group(2), dict(source="closed_other", n_blocks=len(blocks))


def extract_code_prescreen(text):
    """The extraction rule of the pre-screen (`GraderOptions.prescreen()`)."""
    code, _ = extract_code(text, accept_unclosed=False)
    return code


_ANY_OPEN_RE = re.compile(r"```[ \t]*[A-Za-z0-9_+\-]*[ \t]*\n")


def parses_as_program(code):
    """True if `code` parses as Python (parsing only, nothing is executed)."""
    import ast as _ast
    try:
        _ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        return False


def last_parsing_block(text):
    """The last fenced block of `text` that parses as Python, or None. A block starts at an opening fence anywhere
    in the text, also one that follows prose on the same line, and ends at the next fence or at the end of the text."""
    text = text or ""
    best = None
    for m in _ANY_OPEN_RE.finditer(text):
        end = text.find("```", m.end())
        body = text[m.end(): end if end != -1 else len(text)]
        if body.strip() and parses_as_program(body):
            best = body
    return best


# ------------------------------------------------------------------ QA


def _strip_md(s):
    s = s.strip()
    s = re.sub(r"^[*_`\s]+|[*_`\s]+$", "", s)
    return s.strip()


def extract_answer_line(text, prescreen=False):
    """Text after the last `Answer:` marker. prescreen=True: exact pre-screen regex (case-sensitive, raw)."""
    text = text or ""
    if prescreen:
        m = re.findall(r"Answer:\s*(.+)", text)
        return m[-1].strip() if m else ""
    # last `Answer:` anywhere (also mid-line, as in the pre-screen), case-insensitive, `**Answer:**` allowed
    ms = list(re.finditer(r"(?i)\banswer[*_]*[ \t]*[:：][*_]*[ \t]*([^\n]*)", text))
    if not ms:
        return ""
    last = ms[-1]
    ans = _strip_md(last.group(1))
    if not ans:  # "**Answer:**" on its own line: the answer is on the next non-empty line
        for line in text[last.end():].splitlines():
            if line.strip():
                ans = _strip_md(line)
                break
    return ans


# ------------------------------------------------------------------ HotpotQA Finalizer format

HOTPOT_FINALIZER_FORMAT = """\
End your response with exactly these two lines:
Answer: <short answer: an entity, date, number, or yes/no>
Supporting facts: [["<paragraph title>", <sentence id>], ...]
List every sentence needed to support the answer, as [title, sentence id] pairs using the paragraph titles and
the sentence ids exactly as given in the context (sentence ids start at 0 within each paragraph)."""


def render_hotpot_context(context):
    """Render HotpotQA context [[title, [sent0, sent1, ...]], ...] with titles and per-paragraph sentence ids."""
    parts = []
    for title, sents in context:
        lines = ["Title: %s" % title] + ["[%d] %s" % (i, s.strip()) for i, s in enumerate(sents)]
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _norm_title(t):
    t = str(t).strip().strip("\"'“”‘’`*").strip()
    return re.sub(r"\s+", " ", t).lower()


def _resolve_title(t, titles):
    """Map a predicted title onto a context title (exact, then normalized, then 'P<k>' / paragraph index)."""
    if titles is None:
        return str(t).strip()
    if t in titles:
        return t
    nt = _norm_title(t)
    for ct in titles:
        if _norm_title(ct) == nt:
            return ct
    m = re.fullmatch(r"(?:p|paragraph)\s*#?\s*(\d+)", nt)
    if m:
        k = int(m.group(1))
        if 1 <= k <= len(titles):  # 1-based paragraph labels
            return titles[k - 1]
    return str(t).strip()


def _pairs_from_obj(obj):
    out = []
    if isinstance(obj, dict):
        obj = obj.get("supporting_facts", obj.get("sp", obj.get("supporting facts", [])))
    if not isinstance(obj, (list, tuple)):
        return None
    for e in obj:
        if isinstance(e, dict):
            t = e.get("title", e.get("paragraph"))
            s = e.get("sentence_id", e.get("sent_id", e.get("sentence", e.get("id"))))
            e = [t, s]
        if isinstance(e, (list, tuple)) and len(e) == 2:
            t, s = e
            try:
                s = int(s)
            except (TypeError, ValueError):
                continue
            out.append((str(t), s))
    return out


def _parse_literal(s):
    s = s.strip()
    for loader in (json.loads, ast.literal_eval):
        try:
            return loader(s)
        except Exception:  # noqa: BLE001
            pass
    return None


_LINE_FACT = re.compile(r"""^\s*(?:[-*•]|\d+[.)])?\s*[\[(]?\s*["'“]?(?P<t>.+?)["'”]?\s*[,|:;]\s*(?:sentence\s*|sent\s*|s)?#?\s*(?P<s>\d+)\s*[\])]?\s*[,;]?\s*$""", re.I)


def parse_hotpot_finalizer(text, titles=None):
    """Parse the Finalizer output. Returns dict(answer, supporting_facts=[(title, sid)], sp_found, parse)."""
    text = text or ""
    answer, sp, how = None, None, None
    # 1) a JSON object {"answer": ..., "supporting_facts": [...]} (last one in the text)
    for m in reversed(list(re.finditer(r"\{[^{}]*\"(?:answer|supporting_facts)\"[^{}]*?(?:\[[\s\S]*?\]\s*)?[^{}]*\}", text))):
        obj = _parse_literal(m.group(0))
        if isinstance(obj, dict) and ("answer" in obj or "supporting_facts" in obj):
            if obj.get("answer") is not None:
                answer = str(obj["answer"]).strip()
            sp = _pairs_from_obj(obj)
            how = "json_object"
            break
    # 2) "Supporting facts:" marker followed by a list literal, or one fact per line
    if sp is None:
        ms = list(re.finditer(r"(?i)supporting[ _-]*facts?\s*[*_]*\s*[:：]", text))
        if ms:
            tail = text[ms[-1].end():]
            lb = tail.find("[")
            if lb >= 0 and tail[:lb].strip(" \t\r\n*_`") in ("", "```json", "```python", "```"):
                depth, end = 0, None
                for k in range(lb, len(tail)):
                    if tail[k] == "[":
                        depth += 1
                    elif tail[k] == "]":
                        depth -= 1
                        if depth == 0:
                            end = k
                            break
                if end is not None:
                    sp = _pairs_from_obj(_parse_literal(tail[lb:end + 1]))
                    how = "list_literal" if sp is not None else None
            if sp is None:
                facts = []
                for line in tail.splitlines():
                    if re.match(r"(?i)\s*answer\s*[:：]", line):
                        break
                    mm = _LINE_FACT.match(line)
                    if mm:
                        facts.append((mm.group("t"), int(mm.group("s"))))
                if facts:
                    sp, how = facts, "lines"
    if answer is None:
        a = extract_answer_line(text)
        answer = a if a else None
        # an answer line that swallowed the facts on the same line
        if answer and re.search(r"(?i)supporting[ _-]*facts?\s*[:：]", answer):
            answer = re.split(r"(?i)supporting[ _-]*facts?\s*[:：]", answer)[0].strip(" ;,|")
    if sp is not None and titles is not None:
        sp = [(_resolve_title(t, titles), s) for t, s in sp]
    if sp is not None:
        seen, uniq = set(), []
        for p in sp:
            if p not in seen:
                seen.add(p)
                uniq.append(p)
        sp = uniq
    return dict(answer=answer, supporting_facts=sp or [], sp_found=sp is not None, parse=how)
