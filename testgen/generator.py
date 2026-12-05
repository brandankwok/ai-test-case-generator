"""Turns a software requirement into a structured TestSuite using an LLM.

Google Gemini is the default provider (it has a free tier). Gemini offers an
OpenAI-compatible endpoint, so the same `openai` Python library talks to both
Gemini and OpenAI; only the base URL, key and model name change.
"""
import json
import os
import re
from pathlib import Path
from typing import List, Optional, Type

from pydantic import BaseModel, ValidationError

from .models import ALL_TYPES, TestSuite

PROVIDERS = {
    "gemini": {
        "label": "Google Gemini (free tier)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "env_keys": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        # Google retires older models for new accounts; the app also lists the models
        # your key can actually use (see list_models), so this is only the first choice.
        "default_model": "gemini-3.5-flash-lite",
        "key_url": "https://aistudio.google.com/apikey",
    },
    "openai": {
        "label": "OpenAI (paid)",
        "base_url": None,
        "env_keys": ["OPENAI_API_KEY"],
        "default_model": "gpt-4o-mini",
        "key_url": "https://platform.openai.com/api-keys",
    },
}

DEFAULT_PROVIDER = os.environ.get("LLM_PROVIDER", "gemini").lower()
if DEFAULT_PROVIDER not in PROVIDERS:
    DEFAULT_PROVIDER = "gemini"


def default_model(provider: str = DEFAULT_PROVIDER) -> str:
    return os.environ.get("LLM_MODEL") or PROVIDERS[provider]["default_model"]


DEFAULT_MODEL = default_model()


def env_api_key(provider: str = DEFAULT_PROVIDER) -> str:
    for name in PROVIDERS[provider]["env_keys"]:
        if os.environ.get(name):
            return os.environ[name]
    return ""


SYSTEM_PROMPT = """You are a senior software QA engineer who writes precise, reviewable manual test cases.

Rules:
1. Base every test case ONLY on behaviour that the requirement states or clearly implies.
   Do not invent features, screens, fields, limits or error messages that are not there.
2. If you must assume something to make a test concrete (for example the exact wording of an
   error message), list it under `assumptions` and keep the expected result generic.
3. If the requirement is ambiguous or incomplete, add a question to `clarifying_questions`.
4. Use these case types:
   - Positive: valid input and the normal "happy path".
   - Negative: invalid input, missing data, unauthorised actions, error handling.
   - Boundary: values exactly at, just below and just above every stated limit.
   - Edge: unusual but legitimate situations (empty states, special characters, whitespace,
     repeated actions, concurrency, timing, very large inputs).
5. Each test case checks one thing. Steps are short imperative actions a tester can follow
   without guessing. Do not number the steps.
6. Expected results must be observable and verifiable by the tester.
7. `test_data` lists the concrete values used (or "N/A").
8. `requirement_ref` quotes or paraphrases the part of the requirement the case verifies.
9. Priority: High for core functionality and security, Medium for important validation,
   Low for cosmetic or rare situations."""


def build_user_prompt(
    requirement: str,
    num_cases: int = 12,
    case_types: Optional[List[str]] = None,
    context: str = "",
) -> str:
    types = case_types or ALL_TYPES
    parts = [
        "Generate test cases for the following software requirement.",
        "",
        "<requirement>",
        requirement.strip(),
        "</requirement>",
        "",
        f"Target number of test cases: about {num_cases}.",
        f"Only include these case types: {', '.join(types)}.",
        "Spread the cases across the requested types, giving more weight to the riskiest behaviour.",
    ]
    if context.strip():
        parts += ["", "Additional context about the system under test:", context.strip()]
    return "\n".join(parts)


_STEP_NUMBER = re.compile(r"^\s*(?:step\s*)?\d+\s*[.):-]\s*", re.IGNORECASE)


def clean_suite(suite: TestSuite) -> TestSuite:
    """Give cases sequential IDs and strip any numbering the model added to steps."""
    for i, case in enumerate(suite.test_cases, start=1):
        case.id = f"TC-{i:03d}"
        case.steps = [_STEP_NUMBER.sub("", s).strip() for s in case.steps if s.strip()]
        case.preconditions = [p.strip() for p in case.preconditions if p.strip()]
    return suite


class GenerationError(RuntimeError):
    pass


def make_client(api_key: Optional[str] = None, provider: str = DEFAULT_PROVIDER):
    from openai import OpenAI

    if provider not in PROVIDERS:
        raise GenerationError(f"Unknown provider '{provider}'.")
    cfg = PROVIDERS[provider]
    key = api_key or env_api_key(provider)
    if not key:
        raise GenerationError(
            f"No {cfg['label']} API key found. Get one at {cfg['key_url']}, then put it in the "
            f"{cfg['env_keys'][0]} line of your .env file or paste it into the sidebar."
        )
    return OpenAI(api_key=key, base_url=cfg["base_url"])


_SKIP_MODEL_WORDS = ("embed", "tts", "image", "audio", "live", "veo", "imagen", "robotics",
                     "computer-use", "aqa", "transcribe", "realtime", "search", "moderation",
                     "dall-e", "whisper", "sora", "codex")


def list_models(client, provider: str = DEFAULT_PROVIDER) -> List[str]:
    """Text-generation models this key can use, newest-looking first."""
    try:
        ids = [m.id for m in client.models.list()]
    except Exception as exc:
        raise _friendly_error(exc) from exc
    prefix = "gemini" if provider == "gemini" else ("gpt", "o")
    names = []
    for model_id in ids:
        name = model_id.split("/", 1)[-1]  # Gemini returns "models/gemini-..."
        if name.startswith(prefix) and not any(w in name for w in _SKIP_MODEL_WORDS):
            names.append(name)
    return sorted(set(names), reverse=True)


def pick_model(available: List[str], preferred: str) -> str:
    """Choose the preferred model if available, else a sensible free-tier-friendly one."""
    if not available or preferred in available:
        return preferred
    stable = [m for m in available if "preview" not in m and "exp" not in m] or available
    for hint in ("flash-lite", "flash", "mini"):
        for m in stable:
            if hint in m:
                return m
    return stable[0]


# ---------------------------------------------------------------------------
# Structured output
# ---------------------------------------------------------------------------
def _is_key_error(exc: Exception) -> bool:
    # Gemini reports a bad key as HTTP 400 "Please pass a valid API key" / API_KEY_INVALID
    text = str(exc).lower()
    return "api key" in text or "api_key" in text


def _friendly_error(exc: Exception) -> GenerationError:
    status = getattr(exc, "status_code", None)
    if status in (401, 403) or _is_key_error(exc):
        return GenerationError("The API key was rejected. Check that it was copied correctly.")
    if status == 429:
        return GenerationError(
            "Rate limit or quota reached. Free tiers allow only a few requests per minute: "
            "wait a minute and try again."
        )
    if status == 404:
        return GenerationError(f"Model not found. Check the model name in the sidebar. ({exc})")
    return GenerationError(f"LLM request failed: {exc}")


def _parse_json(text: str, schema: Type[BaseModel]):
    """Pull the JSON object out of a reply (tolerates ```json fences) and validate it."""
    text = (text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise GenerationError("The model's reply did not contain any JSON.")
    try:
        return schema.model_validate(json.loads(text[start:end + 1]))
    except (ValueError, ValidationError) as exc:
        raise GenerationError(f"The model's reply did not match the expected format: {exc}") from exc


def structured_completion(client, model: str, messages: list, schema: Type[BaseModel]):
    """Ask for a reply that matches `schema` and return it as a validated object.

    First tries the strict JSON-schema mode (Structured Outputs). If the provider
    rejects that schema, falls back to plain JSON mode with the schema written into
    the prompt, then validates the reply with Pydantic.
    """
    try:
        from openai import BadRequestError
    except ImportError:  # pragma: no cover
        BadRequestError = ()

    try:
        completion = client.chat.completions.parse(model=model, messages=messages, response_format=schema)
        message = completion.choices[0].message
        if getattr(message, "refusal", None):
            raise GenerationError(f"The model refused the request: {message.refusal}")
        if message.parsed is not None:
            return message.parsed
        if getattr(message, "content", None):
            return _parse_json(message.content, schema)
        raise GenerationError("The model returned no parsable test cases.")
    except GenerationError:
        raise
    except (BadRequestError, ValidationError, ValueError) as exc:
        if _is_key_error(exc):
            raise _friendly_error(exc) from exc
        # otherwise: schema mode not supported or output malformed, fall back below
    except Exception as exc:  # auth, rate limit, network, unknown model...
        raise _friendly_error(exc) from exc

    schema_text = json.dumps(schema.model_json_schema())
    fallback = [dict(m) for m in messages]
    fallback[0]["content"] += (
        "\n\nReply with ONE JSON object only, no prose, that matches this JSON schema:\n" + schema_text
    )
    try:
        completion = client.chat.completions.create(
            model=model, messages=fallback, response_format={"type": "json_object"},
        )
    except Exception as exc:
        raise _friendly_error(exc) from exc
    return _parse_json(completion.choices[0].message.content, schema)


def generate_test_cases(
    requirement: str,
    num_cases: int = 12,
    case_types: Optional[List[str]] = None,
    context: str = "",
    model: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
    client=None,
    provider: str = DEFAULT_PROVIDER,
) -> TestSuite:
    """Ask the LLM for test cases and return them as a validated TestSuite."""
    if not requirement or not requirement.strip():
        raise GenerationError("The requirement is empty.")
    if client is None:
        client = make_client(api_key, provider)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(requirement, num_cases, case_types, context)},
    ]
    suite = clean_suite(structured_completion(client, model, messages, TestSuite))
    if case_types:
        allowed = set(case_types)
        suite.test_cases = [c for c in suite.test_cases if c.type.value in allowed]
        suite = clean_suite(suite)
    return suite


# ---------------------------------------------------------------------------
# Offline demo mode: pre-generated output for the bundled samples, so the app
# can be shown without an API key. Clearly labelled as demo data in the UI.
# ---------------------------------------------------------------------------
DEMO_DIR = Path(__file__).resolve().parent.parent / "samples" / "demo_outputs"


def demo_available(sample_id: Optional[str]) -> bool:
    return bool(sample_id) and (DEMO_DIR / f"{sample_id}.json").exists()


def load_demo_suite(sample_id: str) -> TestSuite:
    path = DEMO_DIR / f"{sample_id}.json"
    if not path.exists():
        raise GenerationError(f"No demo output for sample '{sample_id}'.")
    return clean_suite(TestSuite.model_validate(json.loads(path.read_text(encoding="utf-8"))))
