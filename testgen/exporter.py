"""Exports a TestSuite to table, CSV, Excel, JSON and Markdown formats."""
import io
import json
from typing import Optional

import pandas as pd

from .models import TestSuite

COLUMNS = [
    "ID", "Title", "Type", "Priority", "Preconditions", "Steps",
    "Test Data", "Expected Result", "Requirement Ref",
]


def _numbered(items):
    return "\n".join(f"{i}. {s}" for i, s in enumerate(items, start=1))


def to_dataframe(suite: TestSuite) -> pd.DataFrame:
    rows = [
        {
            "ID": c.id,
            "Title": c.title,
            "Type": c.type.value,
            "Priority": c.priority.value,
            # bullets, not "- ": spreadsheets read a cell starting with "-" as a formula (#NAME?)
            "Preconditions": "\n".join(f"• {p}" for p in c.preconditions),
            "Steps": _numbered(c.steps),
            "Test Data": c.test_data,
            "Expected Result": c.expected_result,
            "Requirement Ref": c.requirement_ref,
        }
        for c in suite.test_cases
    ]
    return pd.DataFrame(rows, columns=COLUMNS)


def _with_review(suite: TestSuite, review: Optional[pd.DataFrame]) -> pd.DataFrame:
    df = to_dataframe(suite)
    if review is not None and not review.empty:
        extra = [c for c in review.columns if c not in df.columns and c != "ID"]
        df = df.merge(review[["ID"] + extra], on="ID", how="left")
    return df


_FORMULA_START = ("=", "+", "-", "@")


def _as_text(value):
    """Stop spreadsheets from treating AI-written text such as "-5" or "=SUM(...)" as a formula."""
    if isinstance(value, str) and value.startswith(_FORMULA_START):
        return " " + value
    return value


def to_csv(suite: TestSuite, review: Optional[pd.DataFrame] = None) -> bytes:
    df = _with_review(suite, review)
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].map(_as_text)
    # utf-8-sig so Excel opens accented characters and bullets correctly
    return df.to_csv(index=False).encode("utf-8-sig")


def to_json(suite: TestSuite) -> bytes:
    return json.dumps(suite.model_dump(mode="json"), indent=2, ensure_ascii=False).encode("utf-8")


def to_excel(suite: TestSuite, requirement: str = "", review: Optional[pd.DataFrame] = None) -> bytes:
    from openpyxl.styles import Alignment, Font, PatternFill

    df = _with_review(suite, review)
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].map(_as_text)
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Test Cases", index=False)
        ws = writer.sheets["Test Cases"]
        widths = {"ID": 9, "Title": 34, "Type": 11, "Priority": 9, "Preconditions": 30,
                  "Steps": 50, "Test Data": 26, "Expected Result": 40, "Requirement Ref": 30}
        header_fill = PatternFill("solid", fgColor="1F4E78")
        for idx, name in enumerate(df.columns, start=1):
            letter = ws.cell(row=1, column=idx).column_letter
            ws.column_dimensions[letter].width = widths.get(name, 18)
            cell = ws.cell(row=1, column=idx)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = header_fill
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "B2"

        info = [("Requirement", requirement), ("Summary", suite.requirement_summary)]
        info += [("Assumption", a) for a in suite.assumptions]
        info += [("Clarifying question", q) for q in suite.clarifying_questions]
        pd.DataFrame(info, columns=["Item", "Detail"]).to_excel(writer, sheet_name="Overview", index=False)
        ov = writer.sheets["Overview"]
        ov.column_dimensions["A"].width = 22
        ov.column_dimensions["B"].width = 110
        for row in ov.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
    return buffer.getvalue()


def to_markdown(suite: TestSuite, requirement: str = "") -> str:
    lines = ["# Generated Test Cases", ""]
    if requirement:
        lines += ["## Requirement", "", "> " + requirement.strip().replace("\n", "\n> "), ""]
    lines += ["## Summary", "", suite.requirement_summary, ""]
    counts = suite.count_by_type()
    lines += ["**Coverage by type:** " + ", ".join(f"{k}: {v}" for k, v in counts.items()), ""]
    if suite.assumptions:
        lines += ["## Assumptions", ""] + [f"- {a}" for a in suite.assumptions] + [""]
    if suite.clarifying_questions:
        lines += ["## Clarifying Questions", ""] + [f"- {q}" for q in suite.clarifying_questions] + [""]
    lines += ["## Test Cases", ""]
    for c in suite.test_cases:
        lines += [
            f"### {c.id}: {c.title}",
            "",
            f"**Type:** {c.type.value} | **Priority:** {c.priority.value}",
            "",
        ]
        if c.preconditions:
            lines += ["**Preconditions:**", ""] + [f"- {p}" for p in c.preconditions] + [""]
        lines += ["**Steps:**", "", _numbered(c.steps), ""]
        lines += [f"**Test data:** {c.test_data}", ""]
        lines += [f"**Expected result:** {c.expected_result}", ""]
        lines += [f"*Traces to:* {c.requirement_ref}", ""]
    return "\n".join(lines)
