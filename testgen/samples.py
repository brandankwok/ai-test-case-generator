"""Loads the bundled sample requirements and their manually written expected test cases."""
import json
from pathlib import Path
from typing import Dict, List

from pydantic import BaseModel

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


class ExpectedCase(BaseModel):
    title: str
    type: str
    expected_result: str = ""


class Sample(BaseModel):
    id: str
    name: str
    requirement: str
    expected_cases: List[ExpectedCase]


class SampleFileError(ValueError):
    pass


def parse_sample_json(raw: bytes, fallback_id: str = "uploaded") -> Sample:
    """Read an uploaded expected-cases file (same format as the files in samples/)."""
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise SampleFileError(f"This file is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise SampleFileError("The file must contain one JSON object with \"requirement\" and \"expected_cases\".")
    if "test_cases" in data and "expected_cases" not in data:
        raise SampleFileError(
            "This looks like generated test cases exported from the app, not hand-written expected cases. "
            "Upload it under **Generated cases to evaluate** instead."
        )
    missing = [k for k in ("requirement", "expected_cases") if k not in data]
    if missing:
        raise SampleFileError("The file is missing: " + ", ".join(f'"{k}"' for k in missing) + ".")
    data.setdefault("id", fallback_id)
    data.setdefault("name", fallback_id)
    try:
        return Sample.model_validate(data)
    except ValueError as exc:
        raise SampleFileError(f"Some expected cases are incomplete (each needs \"title\" and \"type\"): {exc}") from exc


def load_samples(directory: Path = SAMPLES_DIR) -> Dict[str, Sample]:
    samples = {}
    for path in sorted(directory.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("id", path.stem)
        sample = Sample.model_validate(data)
        samples[sample.id] = sample
    return samples
