"""Compares AI-generated test cases against manually written expected test cases.

Two methods are available:
  * "keyword" - offline text similarity (bag-of-words cosine). Free and repeatable,
                but it only sees shared words, so treat it as a rough first pass.
  * "llm"     - asks the LLM to judge whether each expected case is covered.
                Closer to human judgement, but it is itself an AI and can be wrong.

Neither replaces the manual review the project plan calls for; they point the
reviewer at what to look at (missed cases and unexplained extra cases).
"""
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional

from pydantic import BaseModel

from .generator import structured_completion
from .models import TestCase, TestSuite
from .samples import ExpectedCase

COVERED, PARTIAL, MISSED = "Covered", "Partially covered", "Not covered"

STOPWORDS = set("""
a an the and or of to in on at for with by from is are be been was were it its this that
these those as into than then user users should must can will shall when if not no is are
system page field enter entered click clicks tap valid value values shown show displays
displayed message test verify check case attempt attempts using use
""".split())


def _tokens(text: str) -> List[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if w.endswith("s") and len(w) > 3 else w for w in words if w not in STOPWORDS]


def _cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(a[k] * b[k] for k in a.keys() & b.keys())
    return dot / (math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values())))


NEGATIONS = {"no", "not", "without", "never", "cannot", "don't", "doesn't"}


def _conflict(expected_text: str, case_text: str) -> str:
    """Word overlap can't see that '65 characters' differs from '7 characters', or that
    'without remember me' is the opposite of 'remember me'. Flag those so a match is
    only counted as partial."""
    exp_nums = set(re.findall(r"\d+", expected_text))
    case_nums = set(re.findall(r"\d+", case_text))
    if exp_nums and not exp_nums & case_nums:
        return f"different values (expected {', '.join(sorted(exp_nums))})"
    exp_words, case_words = set(expected_text.lower().split()), set(case_text.lower().split())
    if exp_words & NEGATIONS and not case_words & NEGATIONS:
        return "expected case is negated, match is not"
    return ""


def _case_text(case: TestCase) -> str:
    return " ".join([case.title, case.title, case.expected_result, " ".join(case.steps), case.test_data])


@dataclass
class MatchRow:
    expected_title: str
    expected_type: str
    verdict: str
    matched_id: str = ""
    matched_title: str = ""
    matched_type: str = ""
    score: Optional[float] = None
    rationale: str = ""


@dataclass
class EvaluationResult:
    method: str
    rows: List[MatchRow]
    extra_cases: List[TestCase] = field(default_factory=list)

    @property
    def covered(self) -> int:
        return sum(r.verdict == COVERED for r in self.rows)

    @property
    def partial(self) -> int:
        return sum(r.verdict == PARTIAL for r in self.rows)

    @property
    def missed(self) -> int:
        return sum(r.verdict == MISSED for r in self.rows)

    @property
    def coverage(self) -> float:
        """Share of expected cases covered (partial counts half)."""
        if not self.rows:
            return 0.0
        return (self.covered + 0.5 * self.partial) / len(self.rows)

    @property
    def type_agreement(self) -> float:
        matched = [r for r in self.rows if r.matched_id]
        if not matched:
            return 0.0
        return sum(r.expected_type.lower() == r.matched_type.lower() for r in matched) / len(matched)

    def as_records(self) -> List[dict]:
        return [
            {
                "Expected case": r.expected_title,
                "Expected type": r.expected_type,
                "Verdict": r.verdict,
                "Matched ID": r.matched_id,
                "Matched title": r.matched_title,
                "Matched type": r.matched_type,
                "Score": None if r.score is None else round(r.score, 2),
                "Rationale": r.rationale,
            }
            for r in self.rows
        ]


def evaluate_keyword(
    expected: List[ExpectedCase],
    suite: TestSuite,
    covered_threshold: float = 0.35,
    partial_threshold: float = 0.25,
) -> EvaluationResult:
    generated = [(c, Counter(_tokens(_case_text(c)))) for c in suite.test_cases]
    rows, used = [], set()
    for exp in expected:
        exp_vec = Counter(_tokens(f"{exp.title} {exp.title} {exp.expected_result}"))
        best, best_score = None, 0.0
        for case, vec in generated:
            score = _cosine(exp_vec, vec)
            if case.type.value.lower() == exp.type.lower():
                score *= 1.1  # small nudge towards a case of the same type
            if score > best_score:
                best, best_score = case, score
        best_score = min(best_score, 1.0)
        if best is not None and best_score >= partial_threshold:
            verdict = COVERED if best_score >= covered_threshold else PARTIAL
            note = _conflict(exp.title, _case_text(best))
            if note and verdict == COVERED:
                verdict = PARTIAL
            used.add(best.id)
            rows.append(MatchRow(exp.title, exp.type, verdict, best.id, best.title,
                                 best.type.value, best_score, note))
        else:
            rows.append(MatchRow(exp.title, exp.type, MISSED, score=best_score))
    extra = [c for c in suite.test_cases if c.id not in used]
    return EvaluationResult("keyword", rows, extra)


class _Judgement(BaseModel):
    expected_index: int
    verdict: str  # Covered / Partially covered / Not covered
    matched_case_id: str  # empty string when not covered
    rationale: str


class _JudgeOutput(BaseModel):
    judgements: List[_Judgement]


JUDGE_PROMPT = """You are reviewing AI-generated software test cases against a list of test cases a
human QA engineer expected. For EACH expected case, decide whether the generated suite contains a
case that tests the same behaviour with the same kind of input.

verdict must be exactly one of: "Covered", "Partially covered", "Not covered".
- Covered: a generated case tests the same behaviour and its expected result agrees.
- Partially covered: a generated case is related but misses the key value/condition, or its
  expected result is vaguer or different.
- Not covered: nothing in the generated suite tests it.
matched_case_id is the ID of the best generated case (empty string if Not covered).
Keep the rationale to one sentence."""


def evaluate_llm(expected: List[ExpectedCase], suite: TestSuite, client, model: str) -> EvaluationResult:
    exp_text = "\n".join(
        f"[{i}] ({e.type}) {e.title} -> {e.expected_result}" for i, e in enumerate(expected)
    )
    gen_text = "\n".join(
        f"{c.id} ({c.type.value}) {c.title}. Steps: {' / '.join(c.steps)}. Data: {c.test_data}. "
        f"Expected: {c.expected_result}"
        for c in suite.test_cases
    )
    parsed = structured_completion(
        client, model,
        [
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": f"EXPECTED CASES:\n{exp_text}\n\nGENERATED CASES:\n{gen_text}"},
        ],
        _JudgeOutput,
    )
    by_index = {j.expected_index: j for j in (parsed.judgements if parsed else [])}
    cases = {c.id: c for c in suite.test_cases}

    rows, used = [], set()
    for i, exp in enumerate(expected):
        j = by_index.get(i)
        verdict = j.verdict if j and j.verdict in (COVERED, PARTIAL, MISSED) else MISSED
        match = cases.get(j.matched_case_id) if j else None
        if verdict != MISSED and match is not None:
            used.add(match.id)
            rows.append(MatchRow(exp.title, exp.type, verdict, match.id, match.title,
                                 match.type.value, rationale=j.rationale))
        else:
            rows.append(MatchRow(exp.title, exp.type, MISSED,
                                 rationale=j.rationale if j else "No judgement returned."))
    extra = [c for c in suite.test_cases if c.id not in used]
    return EvaluationResult("llm", rows, extra)


def report_markdown(result: EvaluationResult, sample_name: str = "", generated_count: int = 0) -> str:
    lines = [f"## Evaluation{': ' + sample_name if sample_name else ''}", ""]
    lines += [
        f"- Method: {result.method}",
        f"- Expected cases: {len(result.rows)}; generated cases: {generated_count}",
        f"- Covered: {result.covered}, partially covered: {result.partial}, missed: {result.missed}",
        f"- Coverage score: {result.coverage:.0%}",
        f"- Type agreement on matched cases: {result.type_agreement:.0%}",
        "",
        "| Expected case | Type | Verdict | Matched | Notes |",
        "|---|---|---|---|---|",
    ]
    for r in result.rows:
        matched = f"{r.matched_id} {r.matched_title}" if r.matched_id else "-"
        note = r.rationale or ("" if r.score is None else f"similarity {r.score:.2f}")
        lines.append(f"| {r.expected_title} | {r.expected_type} | {r.verdict} | {matched} | {note} |")
    lines += ["", "### Generated cases with no expected counterpart (review for value or hallucination)", ""]
    lines += [f"- {c.id} ({c.type.value}) {c.title}" for c in result.extra_cases] or ["- None"]
    return "\n".join(lines) + "\n"
