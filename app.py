"""AI-Powered Software Test Case Generator - Streamlit interface.

Run with:  streamlit run app.py
"""
import difflib
import json
import os

import pandas as pd
import streamlit as st
from PIL import Image

try:  # read GEMINI_API_KEY / OPENAI_API_KEY from a .env file
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from save_as import save_as_buttons
from testgen import exporter
from testgen.evaluator import COVERED, MISSED, PARTIAL, evaluate_keyword, evaluate_llm
from testgen.generator import (
    DEFAULT_PROVIDER, PROVIDERS, GenerationError, default_model, demo_available, env_api_key,
    generate_test_cases, list_models, load_demo_suite, make_client, pick_model,
)
from testgen.models import ALL_TYPES, TestSuite
from testgen.samples import SampleFileError, load_samples, parse_sample_json

# A fully transparent 1x1 image: Streamlit shows its own logo when no icon is given,
# so this is how to leave the browser tab without an icon.
st.set_page_config(page_title="AI Test Case Generator", page_icon=Image.new("RGBA", (1, 1), (0, 0, 0, 0)),
                   layout="wide")

SAMPLES = load_samples()
CUSTOM = "Write my own requirement"
# Badge colours in the card view
TYPE_COLOURS = {"Positive": "green", "Negative": "red", "Boundary": "orange", "Edge": "violet"}
PRIORITY_COLOURS = {"High": "red", "Medium": "yellow", "Low": "blue"}
# Hex values for the same colour names, for custom HTML (readable on light and dark themes)
COLOUR_HEX = {"green": "#21c354", "red": "#ff4b4b", "orange": "#ff8c1a", "violet": "#9a6dd7",
              "yellow": "#e0b400", "blue": "#1c83e1", "gray": "#808495"}
REVIEW_COLUMNS = ["Relevant", "Accurate", "Detailed enough", "Hallucinated", "Reviewer notes"]

# Green "Generate test cases" button (Streamlit tags each keyed widget with a .st-key-<key> class)
st.markdown(f"""<style>
.st-key-generate_btn button, .st-key-run_eval_btn button {{ background-color: {COLOUR_HEX['green']}; border-color: {COLOUR_HEX['green']}; color: white; }}
.st-key-generate_btn button:hover, .st-key-run_eval_btn button:hover {{ background-color: #1a9e44; border-color: #1a9e44; color: white; }}
.st-key-generate_btn button:disabled, .st-key-run_eval_btn button:disabled {{ background-color: transparent; border-color: rgba(250,250,250,0.2); color: rgba(250,250,250,0.4); }}

/* Review percentages under the Manual Review counters: show the number only, no arrow */
[data-testid="stMetricDelta"] svg {{ display: none; }}

/* Section tabs: larger, button-like */
.stTabs [data-baseweb="tab-list"] {{ gap: 0.5rem; }}
.stTabs [data-baseweb="tab"] {{
    height: auto; padding: 0.7rem 1.4rem; border-radius: 0.6rem 0.6rem 0 0;
    background-color: rgba(128, 132, 149, 0.12);
}}
.stTabs [data-baseweb="tab"] p {{ font-size: 1.2rem; font-weight: 600; }}
.stTabs [data-baseweb="tab"]:hover {{ background-color: rgba(128, 132, 149, 0.25); }}
.stTabs [data-baseweb="tab"][aria-selected="true"] {{ background-color: rgba(255, 75, 75, 0.15); }}
</style>""", unsafe_allow_html=True)


@st.cache_data(ttl=3600, show_spinner="Checking which models your key can use…")
def fetch_models(provider: str, api_key: str):
    return list_models(make_client(api_key, provider), provider)


state = st.session_state
state.setdefault("suite", None)
state.setdefault("requirement", "")
state.setdefault("sample_id", None)
state.setdefault("is_demo", False)
state.setdefault("review_base", None)
state.setdefault("run_id", 0)
state.setdefault("evaluation", None)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    provider_ids = list(PROVIDERS)
    provider = st.selectbox(
        "AI provider", provider_ids, index=provider_ids.index(DEFAULT_PROVIDER),
        format_func=lambda p: PROVIDERS[p]["label"],
    )
    cfg = PROVIDERS[provider]
    env_key = env_api_key(provider)
    api_key = st.text_input(
        f"{cfg['label'].split(' (')[0]} API key", value="", type="password", key=f"key_{provider}",
        placeholder=f"Using {cfg['env_keys'][0]} from .env" if env_key else "Paste your key here",
        help=f"Stays in this browser session only. Leave blank to use {cfg['env_keys'][0]} from your .env file.",
    ) or env_key
    if not api_key:
        st.error("No API key set. You can still try **demo mode** with the login sample.")
    st.caption(f"Get a key: [{cfg['key_url'].split('//')[1]}]({cfg['key_url']})")
    available, models_error = [], ""
    if api_key:
        try:
            available = fetch_models(provider, api_key)
        except GenerationError as exc:
            models_error = str(exc)
    if available:
        preferred = pick_model(available, default_model(provider))
        model = st.selectbox(
            "Model", available, index=available.index(preferred), key=f"model_{provider}",
            accept_new_options=True,
            help="Models your key can use, fetched from the provider. 'flash-lite' models have the "
                 "highest free-tier limits. You can also type a model name.",
        )
    else:
        model = st.text_input("Model", value=default_model(provider), key=f"model_text_{provider}")
        if models_error:
            st.error(models_error)
    num_cases = st.slider("Target number of test cases", 4, 30, 12)
    case_types = st.multiselect("Case types", ALL_TYPES, default=ALL_TYPES)
    context = st.text_area(
        "System context (optional)",
        placeholder="e.g. Web app, React front end, REST API. Error messages appear under each field.",
        height=100,
    )

st.title("AI-Powered Software Test Case Generator")
st.caption("Paste a requirement or user story and get positive, negative, boundary and edge-case tests "
           "with steps and expected results. Review them, compare them with your own cases, and export.")

tab_gen, tab_eval, tab_about = st.tabs(["Generate & Review", "Evaluate vs Manual Cases", "About"])


def type_badge_counts(suite: TestSuite):
    cols = st.columns(len(ALL_TYPES) + 1)
    cols[0].metric("Total", len(suite.test_cases))
    for col, (name, count) in zip(cols[1:], suite.count_by_type().items()):
        colour = COLOUR_HEX[TYPE_COLOURS.get(name, "gray")]
        # st.metric can't colour its value, so draw the same label + big number in HTML
        col.markdown(
            f'<div style="color:{colour}">'
            f'<div style="font-size:0.875rem;font-weight:600">{name}</div>'
            f'<div style="font-size:2.25rem;line-height:1.2">{count}</div></div>',
            unsafe_allow_html=True,
        )


def section_title(text: str):
    """Large section heading with extra space above it, to separate the result sections."""
    st.markdown('<div style="height: 2.5rem"></div>', unsafe_allow_html=True)
    st.header(text, anchor=False)


def new_review_table(suite: TestSuite) -> pd.DataFrame:
    df = exporter.to_dataframe(suite)[["ID", "Title", "Type", "Priority"]]
    for col in REVIEW_COLUMNS[:-1]:
        df[col] = False
    df["Reviewer notes"] = ""
    return df


# ---------------------------------------------------------------- generate tab
with tab_gen:
    left, right = st.columns([3, 2])
    with left:
        options = [CUSTOM] + list(SAMPLES)
        choice = st.selectbox(
            "Requirement source", options,
            format_func=lambda k: k if k == CUSTOM else f"Sample: {SAMPLES[k].name}",
        )
        default_text = "" if choice == CUSTOM else SAMPLES[choice].requirement
        uploaded = st.file_uploader(
            "…or upload a .txt / .md file, or a .json expected-cases file", type=["txt", "md", "json"],
            help="For a .json file, the text in its \"requirement\" field is used.",
        )
        if uploaded is not None:
            raw = uploaded.getvalue()
            if uploaded.name.lower().endswith(".json"):
                try:
                    default_text = parse_sample_json(raw, uploaded.name.rsplit(".", 1)[0]).requirement
                except SampleFileError as exc:
                    st.error(str(exc))
            else:
                default_text = raw.decode("utf-8", errors="replace")
        requirement = st.text_area(
            "Requirement / User story", value=default_text, height=260, key=f"req_{choice}_{uploaded.file_id if uploaded is not None else 'typed'}",  # new file -> fresh text
            placeholder="As a <user>, I want <goal> so that <benefit>.\n\nAcceptance criteria:\n- ...",
        )
    with right:
        st.markdown("**How it works**")
        st.markdown(
            "1. The requirement and your settings are sent to the AI model (Gemini by default) with a QA-engineer prompt.\n"
            "    - **An API key is required.** Paste your key into the **API key** field in the sidebar "
            "(get a free Gemini key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey)). "
            "Without one, only **Demo mode** is available.\n"
            "2. The model must answer in a fixed JSON schema (Structured Outputs), so every case has "
            "type, priority, preconditions, steps, data, expected result and a trace to the requirement.\n"
            "3. The model also lists the **assumptions** it made and **questions** for the product owner, "
            "which help you spot invented behaviour.\n"
            "4. Review each case below, then export."
        )
        sample_id = None if choice == CUSTOM else choice
        can_demo = demo_available(sample_id) and requirement.strip() == SAMPLES[sample_id].requirement.strip()
        b1, b2 = st.columns(2)
        generate = b1.button("Generate test cases", type="primary", width="stretch",
                             disabled=not requirement.strip(), key="generate_btn")
        demo = b2.button("Demo mode (no API)", width="stretch", disabled=not can_demo,
                         help="Loads saved example output for the login sample.")

    if generate or demo:
        try:
            if demo:
                suite = load_demo_suite(sample_id)
            else:
                if not case_types:
                    raise GenerationError("Select at least one case type in the sidebar.")
                with st.spinner(f"Asking {model} for test cases…"):
                    suite = generate_test_cases(
                        requirement, num_cases=num_cases, case_types=case_types,
                        context=context, model=model, api_key=api_key or None, provider=provider,
                    )
            state.suite, state.requirement, state.sample_id = suite, requirement, sample_id
            state.is_demo = bool(demo)
            state.review_base = new_review_table(suite)
            state.run_id += 1
            state.evaluation = None
        except GenerationError as exc:
            st.error(str(exc))

    suite = state.suite
    if suite is not None:
        st.divider()
        if state.is_demo:
            st.warning("Demo mode: this is saved example output, not a live AI response.")
        st.header("Results Summary", anchor=False)
        type_badge_counts(suite)

        c1, c2 = st.columns(2)
        with c1.expander("Assumptions the model made", expanded=True):
            for a in suite.assumptions or ["None listed."]:
                st.markdown(f"- {a}")
        with c2.expander("Clarifying questions", expanded=True):
            for q in suite.clarifying_questions or ["None listed."]:
                st.markdown(f"- {q}")

        section_title("Test Cases")
        type_filter = st.multiselect("Show types", ALL_TYPES, default=ALL_TYPES, key="type_filter")
        df = exporter.to_dataframe(suite)
        st.dataframe(
            df[df["Type"].isin(type_filter)], width="stretch", hide_index=True,
            column_config={
                "Steps": st.column_config.TextColumn(width="large"),
                "Expected Result": st.column_config.TextColumn(width="medium"),
            },
        )

        with st.expander(":red[**Card view** - click to see each test case in full]", icon=":material/style:"):
            for c in suite.test_cases:
                if c.type.value not in type_filter:
                    continue
                type_colour = TYPE_COLOURS.get(c.type.value, "gray")
                priority_colour = PRIORITY_COLOURS.get(c.priority.value, "gray")
                st.markdown(f"**{c.id} · {c.title}**  \n"
                            f":{type_colour}-badge[{c.type.value}] "
                            f":{priority_colour}-badge[{c.priority.value} priority]")
                if c.preconditions:
                    st.markdown("*Preconditions:* " + "; ".join(c.preconditions))
                st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(c.steps, 1)))
                st.markdown(f"*Test data:* {c.test_data}  \n*Expected:* {c.expected_result}  \n"
                            f"*Traces to:* {c.requirement_ref}")
                st.markdown("---")

        section_title("Manual Review")
        st.caption("Tick each quality criterion from the project plan. Download it under **Test cases with manual review** below.")
        rv = st.data_editor(
            state.review_base, width="stretch", hide_index=True, key=f"review_editor_{state.run_id}",
            disabled=["ID", "Title", "Type", "Priority"],
            column_config={"Reviewer notes": st.column_config.TextColumn(width="large")},
        )
        n = max(len(rv), 1)
        m = st.columns(4)
        m[0].metric("Relevant", f"{rv['Relevant'].sum()}/{len(rv)}", f"{rv['Relevant'].sum() / n:.0%}", delta_color="off")
        m[1].metric("Accurate", f"{rv['Accurate'].sum()}/{len(rv)}", f"{rv['Accurate'].sum() / n:.0%}", delta_color="off")
        m[2].metric("Detailed enough", f"{rv['Detailed enough'].sum()}/{len(rv)}",
                    f"{rv['Detailed enough'].sum() / n:.0%}", delta_color="off")
        m[3].metric("Hallucinated", f"{rv['Hallucinated'].sum()}/{len(rv)}",
                    f"{rv['Hallucinated'].sum() / n:.0%}", delta_color="off")

        section_title("Export")
        xlsx_mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

        st.markdown("**Generated test cases**")
        st.caption("Every test case with all its details (ID, title, type, priority, preconditions, steps, "
                   "test data, expected result, requirement reference). Excel, Markdown and JSON also "
                   "include the summary, assumptions and clarifying questions. No review marks.")
        save_as_buttons([
            ("CSV", exporter.to_csv(suite), "test_cases.csv", "text/csv"),
            ("Excel", exporter.to_excel(suite, state.requirement), "test_cases.xlsx", xlsx_mime),
            ("Markdown", exporter.to_markdown(suite, state.requirement).encode("utf-8"), "test_cases.md",
             "text/markdown"),
            ("JSON", exporter.to_json(suite), "test_cases.json", "application/json"),
        ])

        st.markdown("**Test cases with manual review**")
        st.caption("The same test cases with your Relevant / Accurate / Detailed enough / Hallucinated "
                   "ticks and reviewer notes added as extra columns.")
        review_export = rv.drop(columns=["Title", "Type", "Priority"])
        save_as_buttons([
            ("CSV", exporter.to_csv(suite, review_export), "test_cases_reviewed.csv", "text/csv"),
            ("Excel", exporter.to_excel(suite, state.requirement, review_export), "test_cases_reviewed.xlsx",
             xlsx_mime),
        ])

# ---------------------------------------------------------------- evaluate tab
def step_header(slot, number: int, title: str, done: bool):
    """Numbered step title; the circle turns into a green tick once the step is complete."""
    badge = COLOUR_HEX["green"] if done else "rgba(128, 132, 149, 0.45)"
    mark = "✓" if done else str(number)
    slot.markdown(
        f'<div style="display:flex;align-items:center;gap:0.75rem">'
        f'<div style="flex:none;width:2.1rem;height:2.1rem;border-radius:50%;background:{badge};color:white;'
        f'display:flex;align-items:center;justify-content:center;font-weight:700;font-size:1.05rem">{mark}</div>'
        f'<div style="font-size:1.4rem;font-weight:700">Step {number}: {title}</div></div>',
        unsafe_allow_html=True,
    )


def same_requirement(a: str, b: str) -> bool:
    """True when two requirements match, ignoring spacing/line breaks and allowing small edits
    (e.g. a fixed typo) so a tiny difference doesn't trigger the warning."""
    a, b = " ".join(a.split()).lower(), " ".join(b.split()).lower()
    return a == b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.95


def preview(text: str, length: int = 90) -> str:
    text = " ".join(text.split())
    return text if len(text) <= length else text[:length].rstrip() + "…"


with tab_eval:
    st.markdown(
        "Check how good the AI's test cases are by comparing them with test cases **you wrote yourself** "
        "for the same requirement. The app finds which of your cases the AI covered, which it missed, and "
        "which extra cases it added."
    )

    # ---- Step 1: the hand-written expected cases
    sample = None
    with st.container(border=True):
        head1 = st.empty()
        st.caption("The test cases you expect a good tester to write for the requirement.")
        manual_source = st.segmented_control(
            "Where are your test cases?", ["Built-in example", "Upload my own file"],
            default="Built-in example", key="manual_source",
        ) or "Built-in example"
        if manual_source == "Built-in example":
            eval_id = st.selectbox(
                "Example requirement", list(SAMPLES),
                index=list(SAMPLES).index(state.sample_id) if state.sample_id in SAMPLES else 0,
                format_func=lambda k: SAMPLES[k].name,
            )
            sample = SAMPLES[eval_id]
        else:
            manual_up = st.file_uploader(
                "Upload your expected test cases (.json)", type=["json"], key="manual_upload",
                help='Format: {"name": ..., "requirement": ..., "expected_cases": '
                     '[{"title": ..., "type": ..., "expected_result": ...}]}. '
                     "See the files in the samples folder for examples.",
            )
            if manual_up is not None:
                try:
                    sample = parse_sample_json(manual_up.getvalue(), manual_up.name.rsplit(".", 1)[0])
                except SampleFileError as exc:
                    st.error(str(exc))
        if sample is not None:
            st.success(f"Loaded **{len(sample.expected_cases)} expected test cases** for *{sample.name}*.")
            with st.expander("Preview the requirement and your test cases"):
                st.text(sample.requirement)
                st.dataframe(pd.DataFrame([e.model_dump() for e in sample.expected_cases]),
                             width="stretch", hide_index=True)
        step_header(head1, 1, "Choose your test cases", sample is not None)

    # ---- Step 2: the AI-generated cases
    eval_suite = None
    with st.container(border=True):
        head2 = st.empty()
        st.caption("The test cases the AI generated for the same requirement.")
        source = st.segmented_control(
            "Where are the AI's test cases?", ["From Generate & Review", "Upload an exported file"],
            default="From Generate & Review", key="generated_source",
        ) or "From Generate & Review"
        if source == "From Generate & Review":
            eval_suite = state.suite
            if eval_suite is None:
                st.info("Nothing generated yet. Go to the **Generate & Review** section, generate test cases, "
                        "then come back here.")
            else:
                st.success(f"Using the **{len(eval_suite.test_cases)} test cases** from Generate & Review"
                           + (" (demo data)." if state.is_demo else "."))
                if sample is not None and not same_requirement(state.requirement, sample.requirement):
                    st.warning(
                        "These were generated from a **different requirement** than your test cases in Step 1, "
                        "so the comparison won't mean much.\n\n"
                        f"- **Generated from:** {preview(state.requirement)}\n"
                        f"- **Your test cases are for:** {preview(sample.requirement)}\n\n"
                        "To fix it, generate again in **Generate & Review** using the same requirement "
                        "(you can upload the same .json file there)."
                    )
        else:
            up = st.file_uploader("Upload a JSON file exported from this app (Export → Generated test cases → JSON)",
                                  type=["json"], key="eval_upload")
            if up is not None:
                raw = up.getvalue()
                try:
                    eval_suite = TestSuite.model_validate_json(raw)
                    st.success(f"Loaded **{len(eval_suite.test_cases)} generated test cases**.")
                except Exception as exc:
                    try:
                        looks_manual = "expected_cases" in json.loads(raw)
                    except Exception:
                        looks_manual = False
                    if looks_manual:
                        st.error("This file has **your own** expected test cases, not AI-generated ones. "
                                 "Upload it in **Step 1** instead.")
                    else:
                        st.error(f"Not a valid export from this app: {exc}")
        step_header(head2, 2, "Choose the AI's test cases", eval_suite is not None)

    # ---- Step 3: compare
    with st.container(border=True):
        head3 = st.empty()
        st.caption("Decide how cases are matched, then run the comparison.")
        method = st.segmented_control(
            "How should cases be matched?", ["Word matching", "AI judge"],
            default="Word matching", key="match_method",
        ) or "Word matching"
        if method == "Word matching":
            st.markdown("Matches cases that use similar words. Free, instant and works offline, but can miss "
                        "cases that are worded differently.")
        else:
            st.markdown("Asks the AI model to judge whether each of your cases is covered. Understands meaning "
                        "better, but uses your API key and can itself make mistakes, so spot-check its verdicts.")

        missing = []
        if sample is None:
            missing.append("choose your test cases (Step 1)")
        if eval_suite is None:
            missing.append("choose the AI's test cases (Step 2)")
        if method == "AI judge" and not api_key:
            missing.append("add an API key in the sidebar (needed for the AI judge)")
        if missing:
            st.info("To run the comparison, " + " and ".join(missing) + ".")

        run = st.button("Run comparison", type="primary", disabled=bool(missing), key="run_eval_btn")
        if run:
            try:
                if method == "Word matching":
                    state.evaluation = evaluate_keyword(sample.expected_cases, eval_suite)
                else:
                    with st.spinner("Asking the AI judge…"):
                        state.evaluation = evaluate_llm(sample.expected_cases, eval_suite,
                                                        make_client(api_key or None, provider), model)
            except Exception as exc:
                st.error(f"Comparison failed: {exc}")
        step_header(head3, 3, "Compare", state.evaluation is not None)

    result = state.evaluation
    if result is not None:
        section_title("Comparison Results")
        k = st.columns(5)
        k[0].metric("Coverage score", f"{result.coverage:.0%}",
                    help="Share of your test cases the AI covered (partially covered counts as half).")
        k[1].metric(COVERED, result.covered, help="Your test cases the AI clearly covered.")
        k[2].metric(PARTIAL, result.partial, help="Related AI case found, but it misses a key detail.")
        k[3].metric(MISSED, result.missed, help="Your test cases the AI did not cover at all.")
        k[4].metric("Type agreement", f"{result.type_agreement:.0%}",
                    help="For matched cases, how often the AI gave the same type (Positive, Negative...) as you.")

        # coloured bold text on a see-through tint, so it's readable in light and dark mode
        verdict_styles = {
            COVERED: ("green", "rgba(33, 195, 84, 0.15)"),
            PARTIAL: ("orange", "rgba(255, 140, 26, 0.15)"),
            MISSED: ("red", "rgba(255, 75, 75, 0.15)"),
        }

        def colour(v):
            if v not in verdict_styles:
                return ""
            text, background = verdict_styles[v]
            return f"color: {COLOUR_HEX[text]}; background-color: {background}; font-weight: 600"

        st.markdown("**Your test cases and the AI case that matches each one**")
        table = pd.DataFrame(result.as_records())
        st.dataframe(table.style.map(colour, subset=["Verdict"]), width="stretch", hide_index=True)

        st.markdown(f"**Extra AI test cases that aren't in your list ({len(result.extra_cases)})**")
        st.caption("Check each one: is it a useful test you didn't think of, or did the AI invent behaviour "
                   "that isn't in the requirement?")
        for c in result.extra_cases:
            st.markdown(f"- `{c.id}` ({c.type.value}) {c.title}")
        if not result.extra_cases:
            st.markdown("None - every AI test case matched one of yours.")

# ---------------------------------------------------------------- about tab
with tab_about:
    st.markdown("""
### About this project
IAT 111 Final Project - **AI-Powered Software Test Case Generator**.

**Problem.** Writing thorough test cases (positive, negative, boundary and edge) by hand is one of the
most time-consuming parts of software QA. This tool uses an LLM to draft them from a requirement.

**Pipeline.**
`requirement` → QA-engineer system prompt → Gemini (or OpenAI) model with a Pydantic JSON schema → validated
`TestSuite` → review table → CSV / Excel / Markdown / JSON export.

**Quality assurance.** Each bundled sample has a set of manually written expected cases. The **Evaluate vs Manual Cases** section measures
how many of them the AI covered and lists extra AI cases to check for hallucinated features. The manual
review table records whether each case is relevant, accurate, detailed enough, or hallucinated.

**Known limitations.**
- The model only knows what is in the requirement; vague requirements give vague or invented tests.
- Exact error messages, UI labels and limits not stated in the requirement are guesses - check the
  *Assumptions* list.
- Output varies between runs; the same requirement can give different cases.
- Keyword evaluation misses matches that use different wording; the LLM judge can be over-generous.
- Generated cases are a first draft for a human tester, not a replacement for one.
""")
