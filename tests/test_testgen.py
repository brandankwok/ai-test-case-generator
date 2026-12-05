import io
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from testgen import exporter
from testgen.evaluator import COVERED, MISSED, evaluate_keyword, evaluate_llm, _JudgeOutput, _Judgement
from testgen.generator import (
    GenerationError, build_user_prompt, clean_suite, env_api_key, generate_test_cases, load_demo_suite,
    list_models, make_client, pick_model,
)
from testgen.models import TestSuite
from testgen.samples import ExpectedCase, SampleFileError, load_samples, parse_sample_json


@pytest.fixture
def suite():
    return load_demo_suite("login_lockout")


class FakeClient:
    """Stands in for openai.OpenAI so tests never hit the network."""

    def __init__(self, parsed=None, refusal=None):
        self.calls = []
        message = SimpleNamespace(parsed=parsed, refusal=refusal)
        response = SimpleNamespace(choices=[SimpleNamespace(message=message)])

        def parse(**kwargs):
            self.calls.append(kwargs)
            return response

        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=parse))


def test_samples_load_and_have_expected_cases():
    samples = load_samples()
    assert {"login_lockout", "promo_code", "registration"} <= set(samples)
    for s in samples.values():
        assert s.requirement and len(s.expected_cases) >= 10


def test_parse_uploaded_expected_cases():
    raw = json.dumps({"name": "Pay", "requirement": "Pay by card.",
                      "expected_cases": [{"title": "Valid card", "type": "Positive", "expected_result": "ok"}]})
    sample = parse_sample_json(raw.encode(), "payment")
    assert sample.id == "payment" and sample.name == "Pay" and len(sample.expected_cases) == 1


def test_parse_uploaded_expected_cases_errors(suite):
    with pytest.raises(SampleFileError, match="Generated cases to evaluate"):
        parse_sample_json(exporter.to_json(suite))  # a generated export in the wrong slot
    with pytest.raises(SampleFileError, match="requirement"):
        parse_sample_json(b'{"expected_cases": []}')
    with pytest.raises(SampleFileError, match="not valid JSON"):
        parse_sample_json(b"{oops")


def test_demo_suite_is_valid(suite):
    assert len(suite.test_cases) == 12
    assert [c.id for c in suite.test_cases][:2] == ["TC-001", "TC-002"]
    assert sum(suite.count_by_type().values()) == 12


def test_clean_suite_renumbers_and_strips_step_numbers(suite):
    suite.test_cases[0].id = "X"
    suite.test_cases[0].steps = ["1. Open page", "Step 2: Type", "3) Click", "  "]
    cleaned = clean_suite(suite)
    assert cleaned.test_cases[0].id == "TC-001"
    assert cleaned.test_cases[0].steps == ["Open page", "Type", "Click"]


def test_prompt_contains_requirement_and_options():
    prompt = build_user_prompt("Users can reset a password.", 7, ["Negative", "Boundary"], "Mobile app")
    assert "Users can reset a password." in prompt
    assert "about 7" in prompt and "Negative, Boundary" in prompt and "Mobile app" in prompt


def test_generate_uses_schema_and_filters_types(suite):
    client = FakeClient(parsed=suite)
    result = generate_test_cases("req", case_types=["Negative"], client=client, model="m")
    call = client.calls[0]
    assert call["model"] == "m" and call["response_format"] is TestSuite
    assert result.test_cases and all(c.type.value == "Negative" for c in result.test_cases)
    assert result.test_cases[0].id == "TC-001"


def test_generate_errors():
    with pytest.raises(GenerationError):
        generate_test_cases("   ", client=FakeClient())
    with pytest.raises(GenerationError, match="refused"):
        generate_test_cases("req", client=FakeClient(refusal="no"))
    with pytest.raises(GenerationError, match="no parsable"):
        generate_test_cases("req", client=FakeClient(parsed=None))


def test_falls_back_to_json_mode_when_schema_rejected(suite):
    """Some providers reject strict JSON schemas; the generator should retry in JSON mode."""
    from openai import BadRequestError
    import httpx

    request = httpx.Request("POST", "https://example.test")
    rejected = BadRequestError("schema not supported", response=httpx.Response(400, request=request), body=None)
    client = FakeClient()
    client.chat.completions.parse = lambda **kw: (_ for _ in ()).throw(rejected)
    reply = "```json\n" + exporter.to_json(suite).decode() + "\n```"
    created = []

    def create(**kwargs):
        created.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

    client.chat.completions.create = create
    result = generate_test_cases("req", client=client, model="gemini-2.5-flash")
    assert len(result.test_cases) == 12
    assert created[0]["response_format"] == {"type": "json_object"}
    assert "JSON schema" in created[0]["messages"][0]["content"]


def test_friendly_error_on_rate_limit():
    class RateLimited(Exception):
        status_code = 429

    client = FakeClient()
    client.chat.completions.parse = lambda **kw: (_ for _ in ()).throw(RateLimited("too many"))
    with pytest.raises(GenerationError, match="Rate limit"):
        generate_test_cases("req", client=client)


def test_gemini_client_uses_openai_compatible_endpoint(monkeypatch):
    client = make_client(api_key="test-key", provider="gemini")
    assert "generativelanguage.googleapis.com" in str(client.base_url)

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert env_api_key("gemini") == ""
    with pytest.raises(GenerationError, match="aistudio"):
        make_client(provider="gemini")


def test_list_and_pick_models():
    ids = ["models/gemini-3.5-flash-lite", "models/gemini-3.5-pro", "models/gemini-embedding-001",
           "models/gemini-3.5-flash-preview-tts", "models/gemini-3.6-flash-preview"]
    client = FakeClient()
    client.models = SimpleNamespace(list=lambda: [SimpleNamespace(id=i) for i in ids])
    available = list_models(client, "gemini")
    assert "gemini-embedding-001" not in available and "gemini-3.5-flash-preview-tts" not in available
    assert "gemini-3.5-flash-lite" in available
    assert pick_model(available, "gemini-2.5-flash") == "gemini-3.5-flash-lite"  # retired default replaced
    assert pick_model(available, "gemini-3.5-pro") == "gemini-3.5-pro"
    assert pick_model([], "x") == "x"


def test_exports(suite):
    df = exporter.to_dataframe(suite)
    assert list(df.columns) == exporter.COLUMNS and len(df) == 12
    assert df.loc[0, "Steps"].startswith("1. ")

    review = pd.DataFrame({"ID": ["TC-001"], "Relevant": [True], "Reviewer notes": ["ok"]})
    csv = pd.read_csv(io.BytesIO(exporter.to_csv(suite, review)), encoding="utf-8-sig")
    assert "Relevant" in csv.columns and csv.loc[0, "Reviewer notes"] == "ok"
    # no cell may start with a formula character, or Excel shows #NAME?
    raw = exporter.to_csv(suite).decode("utf-8-sig")
    assert csv.loc[0, "Preconditions"].startswith("•")
    for cell in pd.read_csv(io.StringIO(raw), dtype=str, keep_default_na=False).values.ravel():
        assert not cell.startswith(("=", "+", "-", "@")), cell

    assert TestSuite.model_validate(json.loads(exporter.to_json(suite))) == suite

    xls = pd.read_excel(io.BytesIO(exporter.to_excel(suite, "req", review)), sheet_name=None)
    assert set(xls) == {"Test Cases", "Overview"} and len(xls["Test Cases"]) == 12

    md = exporter.to_markdown(suite, "req")
    assert "### TC-012" in md and "## Assumptions" in md


def test_keyword_evaluation_finds_matches_and_misses(suite):
    sample = load_samples()["login_lockout"]
    result = evaluate_keyword(sample.expected_cases, suite)
    verdicts = {r.expected_title: r.verdict for r in result.rows}
    assert verdicts["Log in with valid email and password"] == COVERED
    assert verdicts["Account locks after 5 consecutive failed attempts"] == COVERED
    # the demo output deliberately has no case for the lockout expiring
    assert verdicts["Login allowed again after 15 minute lockout expires"] != COVERED
    assert 0 < result.coverage < 1


def test_keyword_evaluation_unrelated_is_missed(suite):
    result = evaluate_keyword([ExpectedCase(title="Upload a profile photo larger than 5MB", type="Boundary")], suite)
    assert result.rows[0].verdict == MISSED
    assert len(result.extra_cases) == 12


def test_llm_evaluation_maps_judgements(suite):
    expected = [ExpectedCase(title="Valid login", type="Positive"), ExpectedCase(title="Photo", type="Edge")]
    judged = _JudgeOutput(judgements=[
        _Judgement(expected_index=0, verdict="Covered", matched_case_id="TC-001", rationale="same"),
        _Judgement(expected_index=1, verdict="Not covered", matched_case_id="", rationale="none"),
    ])
    result = evaluate_llm(expected, suite, FakeClient(parsed=judged), "m")
    assert [r.verdict for r in result.rows] == [COVERED, MISSED]
    assert result.rows[0].matched_id == "TC-001" and result.coverage == 0.5
    assert all(c.id != "TC-001" for c in result.extra_cases)
