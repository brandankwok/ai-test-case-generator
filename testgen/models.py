"""Data models for generated test cases.

These Pydantic models double as the JSON schema sent to the OpenAI API
(Structured Outputs), so the model is forced to return data in exactly
this shape instead of free text.
"""
from enum import Enum
from typing import List

from pydantic import BaseModel, Field


class CaseType(str, Enum):
    POSITIVE = "Positive"
    NEGATIVE = "Negative"
    BOUNDARY = "Boundary"
    EDGE = "Edge"


class Priority(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


ALL_TYPES = [t.value for t in CaseType]


class TestCase(BaseModel):
    __test__ = False  # stop pytest from trying to collect this class

    id: str = Field(description="Identifier such as TC-001.")
    title: str = Field(description="Short summary of what is being tested.")
    type: CaseType = Field(description="Positive, Negative, Boundary or Edge.")
    priority: Priority
    preconditions: List[str] = Field(description="State that must hold before the steps run.")
    steps: List[str] = Field(description="Ordered tester actions, without numbering.")
    test_data: str = Field(description="Concrete input values used, or 'N/A'.")
    expected_result: str = Field(description="Observable, verifiable outcome.")
    requirement_ref: str = Field(description="The part of the requirement this case verifies.")


class TestSuite(BaseModel):
    __test__ = False

    requirement_summary: str = Field(description="One or two sentence restatement of the requirement.")
    assumptions: List[str] = Field(description="Anything assumed that the requirement does not state.")
    clarifying_questions: List[str] = Field(description="Ambiguities a tester should ask the product owner about.")
    test_cases: List[TestCase]

    def count_by_type(self) -> dict:
        counts = {t: 0 for t in ALL_TYPES}
        for case in self.test_cases:
            counts[case.type.value] += 1
        return counts
