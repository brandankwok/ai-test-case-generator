# AI-Powered Software Test Case Generator

IAT 111 Final Project. A Python application that takes a software requirement or user story and
uses an AI language model (Google Gemini by default, OpenAI optional) to generate structured test cases (positive, negative, boundary
and edge) with preconditions, steps, test data and expected results. The cases can be reviewed,
compared against manually written test cases, and exported.

## Quick start

1. Get a free Google Gemini API key at https://aistudio.google.com/apikey (sign in with a
   Google account, then click **Create API key**).
2. Install and configure:

```powershell
pip install -r requirements.txt
copy .env.example .env      # then paste your key after GEMINI_API_KEY= in .env
streamlit run app.py
```

The app uses **Google Gemini** by default (the app lists the Gemini models your key can use) because it has a free tier.
OpenAI is still available from the **AI provider** menu in the sidebar if you have an OpenAI key.
Free-tier keys allow only a limited number of requests per minute and per day. If you see a
rate-limit message, wait a minute or pick a `flash-lite` model in the sidebar.

No API key yet? Pick **Sample: User login with account lockout** and click **Demo mode** to
see saved example output.

## Features

| Tab | What it does |
|---|---|
| **Generate & Review** | Enter or upload a requirement, choose the number and types of cases, and generate. The model also lists the *assumptions* it made and *clarifying questions*, which help you spot invented behaviour. A review table records whether each case is Relevant, Accurate, Detailed enough or Hallucinated. Export the test cases to CSV, Excel, Markdown or JSON, or export them with your review as CSV or Excel. Each export button opens a **Save As** window so you can choose the file name and folder (Chrome, Edge, Brave and Opera on Windows, macOS and Linux). Firefox and Safari can't open that window, so they ask for the file name in a pop-up instead. |
| **Evaluate vs Manual Cases** | Compares the generated cases with your hand-written expected cases for a sample. It reports coverage (covered, partial and missed), type agreement, and the generated cases with no expected counterpart. Matching uses offline keyword similarity or an LLM judge. |
| **About** | Pipeline overview and known limitations. |

## How it works

1. `testgen/generator.py` sends a QA-engineer **system prompt** and the requirement to the model.
   Gemini has an OpenAI-compatible endpoint, so the `openai` Python library talks to Gemini
   (or OpenAI) by changing only the base URL, key and model name.
2. The response is constrained to the Pydantic schema in `testgen/models.py` using
   **structured output** (`client.chat.completions.parse`). If a provider rejects the strict
   schema, the app retries in plain JSON mode with the schema in the prompt, and Pydantic
   still validates the result.
3. Case IDs are renumbered and step numbering is cleaned up.
4. `testgen/exporter.py` produces the export files. `testgen/evaluator.py` does the comparison.

## Quality assurance (Week 3)

Each file in `samples/` holds a requirement and the **expected test cases written by hand**.
These are starter sets: review them, adjust them to your own judgement, and add more samples.

Run the batch evaluation across every sample:

```powershell
python evaluate.py                 # generate with Gemini, then keyword matching
python evaluate.py --provider openai   # use OpenAI instead
python evaluate.py --method llm    # use the LLM judge instead
python evaluate.py --runs 3        # repeat to see how much output varies between runs
python evaluate.py --demo          # offline, uses saved demo output
```

The results go to `reports/evaluation_report.md` along with the generated JSON for each run.
Automatic matching is only a first pass. Confirm verdicts by hand and check every unmatched
generated case for hallucinated functionality.

## Tests

```powershell
python -m pytest -q
```

The tests use a fake OpenAI client, so they need no API key or network connection.

## Project structure

```
app.py                  Streamlit user interface
evaluate.py             Batch evaluation script
testgen/
  models.py             TestCase / TestSuite schema
  generator.py          Prompt, OpenAI call, demo mode
  exporter.py           CSV / Excel / Markdown / JSON
  evaluator.py          Keyword and LLM-judge comparison
  samples.py            Loads sample requirements
samples/                Requirements + manual expected cases
samples/demo_outputs/   Saved output for demo mode
tests/                  pytest suite
```

## Known limitations

- The model only knows what the requirement says. Vague requirements produce vague or invented tests.
- Exact error messages, UI labels and limits that are not in the requirement are guesses. Check the Assumptions list.
- Output varies from run to run.
- Keyword matching misses paraphrases. Numbers and negation are checked only roughly. The LLM judge can be too generous.
- Generated cases are a first draft for a human tester, not a replacement for one.
