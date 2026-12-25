from graders.extract import (extract_code, extract_answer_line, last_boxed, last_boxed_prescreen,
                             parse_hotpot_finalizer, render_hotpot_context)


def test_last_closed_box():
    assert last_boxed(r"a \boxed{1} b \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    # trailing unclosed box (truncated): formal rule falls back to the last CLOSED box; pre-screen has none
    t = r"so \boxed{3}. Final answer: \boxed{4"
    assert last_boxed(t) == "3"
    assert last_boxed_prescreen(t) is None
    assert last_boxed(r"\fbox{7}") == "7"
    assert last_boxed(r"$\boxed 5$") == "5"
    assert last_boxed("no box") is None
    assert last_boxed(r"\boxed{\{1,2\}}") == r"\{1,2\}"
    assert last_boxed(r"\boxed{a^{2}}") == "a^{2}"


def test_code_extraction_closed_and_unclosed():
    t = "```python\n# reasoning\nprint(1)\n```\n"
    assert extract_code(t)[0] == "# reasoning\nprint(1)\n"
    two = "```python\nprint(1)\n```\ntext\n```python\nprint(2)\n```"
    assert extract_code(two)[0] == "print(2)\n"
    unclosed = "```python\n# step 1\nprint(3)\n"
    assert extract_code(unclosed, accept_unclosed=True) == ("# step 1\nprint(3)\n", {"source": "unclosed", "n_blocks": 0})
    assert extract_code(unclosed, accept_unclosed=False)[0] is None
    # closed block followed by an unclosed final python block: the final one wins (formal)
    t2 = "```python\nprint(1)\n```\nretry:\n```python\nprint(2)\n"
    assert extract_code(t2)[0] == "print(2)\n"
    assert extract_code(t2, accept_unclosed=False)[0] == "print(1)\n"
    # non-python fallback, and an empty unclosed block is ignored
    assert extract_code("```cpp\nint main(){}\n```")[0] == "int main(){}\n"
    assert extract_code("```python\nprint(1)\n```\n```python\n")[0] == "print(1)\n"
    assert extract_code("no code")[0] is None


def test_answer_line():
    assert extract_answer_line("blah\nAnswer: Paris") == "Paris"
    assert extract_answer_line("**Answer:** Paris") == "Paris"
    assert extract_answer_line("Final answer: 1969\n") == "1969"
    assert extract_answer_line("answer: x\nAnswer: y") == "y"
    assert extract_answer_line("nothing") == ""
    assert extract_answer_line("Answer: A\n\nExplanation: ... Answer: B") == "B"   # last occurrence, mid-line
    assert extract_answer_line("**Answer:**\nParis\n") == "Paris"


CTX = [["Rock or Bust (song)", ["s0", "s1"]], ["AC/DC", ["a0", "a1", "a2"]]]
TITLES = [c[0] for c in CTX]


def test_hotpot_parse_canonical():
    t = 'reasoning...\nAnswer: AC/DC\nSupporting facts: [["Rock or Bust (song)", 0], ["AC/DC", 2]]'
    p = parse_hotpot_finalizer(t, TITLES)
    assert p["answer"] == "AC/DC"
    assert p["supporting_facts"] == [("Rock or Bust (song)", 0), ("AC/DC", 2)]
    assert p["parse"] == "list_literal"


def test_hotpot_parse_variants():
    t = "Answer: yes\nSupporting facts: [('rock or bust (song)', '1'), ('AC/DC', 0), ('AC/DC', 0)]"
    p = parse_hotpot_finalizer(t, TITLES)
    assert p["answer"] == "yes"
    assert p["supporting_facts"] == [("Rock or Bust (song)", 1), ("AC/DC", 0)]  # normalized title, deduplicated
    j = '{"answer": "1969", "supporting_facts": [["AC/DC", 1]]}'
    p = parse_hotpot_finalizer("some text\n" + j, TITLES)
    assert p["answer"] == "1969" and p["supporting_facts"] == [("AC/DC", 1)] and p["parse"] == "json_object"
    lines = "Answer: Bon Scott\nSupporting facts:\n- AC/DC | 0\n- Rock or Bust (song), 1\n"
    p = parse_hotpot_finalizer(lines, TITLES)
    assert p["supporting_facts"] == [("AC/DC", 0), ("Rock or Bust (song)", 1)] and p["parse"] == "lines"
    p = parse_hotpot_finalizer("Answer: x\nSupporting facts: [[\"P2\", 0]]", TITLES)
    assert p["supporting_facts"] == [("AC/DC", 0)]
    p = parse_hotpot_finalizer("Answer: x", TITLES)
    assert p["answer"] == "x" and not p["sp_found"]
    p = parse_hotpot_finalizer("Answer: x Supporting facts: [[\"AC/DC\", 0]]", TITLES)
    assert p["answer"] == "x" and p["supporting_facts"] == [("AC/DC", 0)]


def test_render_context():
    r = render_hotpot_context(CTX)
    assert "Title: AC/DC\n[0] a0\n[1] a1\n[2] a2" in r


def test_unfenced_code_lenient_only():
    prog = "# Step-by-step reasoning:\n# - read a, b\nimport sys\na, b = map(int, sys.stdin.read().split())\nprint(a + b)"
    code, info = extract_code(prog, accept_unfenced=True)
    assert info["source"] == "unfenced" and "print(a + b)" in code
    assert extract_code(prog)[0] is None                                   # default/strict: unchanged
    assert extract_code(prog, accept_unclosed=False, accept_unfenced=False)[0] is None
    # leading prose line and trailing non-code line are trimmed
    t = "Here is my solution:\n" + prog + "\nThis runs in O(1)."
    code, info = extract_code(t, accept_unfenced=True)
    assert info["source"] == "unfenced" and info["trimmed_lines"] == [1, 1] and code.startswith("# Step")
    # prose, bare answers and comment-only text are not code
    for bad in ("The answer is 5.", "Yes", "42", "# only a comment\n# another", "I cannot solve this problem.\nSorry."):
        assert extract_code(bad, accept_unfenced=True)[0] is None, bad
    # fenced text never goes through the unfenced path
    assert extract_code("```python\nprint(1)\n```", accept_unfenced=True)[1]["source"] == "closed_python"


def test_last_parsing_block():
    from graders.extract import last_parsing_block, parses_as_program
    p1, p2 = "print(1)\n", "import sys\nprint(len(sys.stdin.read()))\n"
    assert last_parsing_block(f"```python\n{p1}```\nNo, revise.```python\n{p2}```") == p2     # fence after prose
    assert last_parsing_block(f"```python\n{p1}```\n```\nnot a program at all\n```") == p1      # last one that parses
    assert last_parsing_block(f"```python\n{p2}") == p2                                         # unclosed final block
    assert last_parsing_block("```python\ndef f(:\n```") is None and last_parsing_block("no fence") is None
    assert last_parsing_block(None) is None and last_parsing_block("```python\nno program\n```") is None
    assert parses_as_program(p1) and not parses_as_program("no program") and not parses_as_program("def f(:")
    assert parses_as_program("# comments only\n")                 # it parses, so the rule leaves the response as it is
