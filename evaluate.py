"""Batch evaluation for Week 3: generate test cases for every sample requirement and
compare them with the manually written expected cases.

Usage:
    python evaluate.py                      # generate with Gemini, keyword matching
    python evaluate.py --method llm         # use the LLM judge instead
    python evaluate.py --runs 3             # repeat to measure run-to-run variation
    python evaluate.py --demo               # offline: only samples that have demo output

Writes reports/evaluation_report.md plus the generated JSON for each run, so the
results can be inspected and quoted in the final write-up.
"""
import argparse
import datetime as dt

try:  # read GEMINI_API_KEY / OPENAI_API_KEY from a .env file
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from pathlib import Path

from testgen import exporter
from testgen.evaluator import evaluate_keyword, evaluate_llm, report_markdown
from testgen.generator import (
    DEFAULT_PROVIDER, PROVIDERS, default_model, demo_available, generate_test_cases, list_models, load_demo_suite,
    make_client, pick_model,
)
from testgen.samples import load_samples


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", choices=list(PROVIDERS), default=DEFAULT_PROVIDER)
    parser.add_argument("--model", default=None, help="Defaults to the provider's default model.")
    parser.add_argument("--method", choices=["keyword", "llm"], default="keyword")
    parser.add_argument("--num-cases", type=int, default=15)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--demo", action="store_true", help="Use saved demo output instead of calling the API.")
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    client = None if args.demo and args.method == "keyword" else make_client(provider=args.provider)
    if not args.model:
        args.model = default_model(args.provider)
        if client is not None:
            args.model = pick_model(list_models(client, args.provider), args.model)
    print(f"Using model {args.model}")

    summary, sections = [], []
    for sample_id, sample in load_samples().items():
        if args.demo and not demo_available(sample_id):
            print(f"skip {sample_id}: no demo output")
            continue
        for run in range(1, args.runs + 1):
            print(f"{sample_id} run {run}: generating…", flush=True)
            if args.demo:
                suite = load_demo_suite(sample_id)
            else:
                suite = generate_test_cases(sample.requirement, num_cases=args.num_cases,
                                            model=args.model, client=client)
            (out / f"{sample_id}_run{run}.json").write_bytes(exporter.to_json(suite))

            if args.method == "llm":
                result = evaluate_llm(sample.expected_cases, suite, client, args.model)
            else:
                result = evaluate_keyword(sample.expected_cases, suite)
            summary.append((sample.name, run, len(suite.test_cases), result))
            sections.append(report_markdown(result, f"{sample.name} (run {run})", len(suite.test_cases)))
            print(f"  coverage {result.coverage:.0%}  covered {result.covered}  "
                  f"partial {result.partial}  missed {result.missed}")

    lines = [
        "# Evaluation Report",
        "",
        f"Generated {dt.datetime.now():%Y-%m-%d %H:%M} · model `{'demo' if args.demo else args.model}` · "
        f"matching `{args.method}`",
        "",
        "| Sample | Run | Generated | Covered | Partial | Missed | Coverage | Type agreement |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, run, n, r in summary:
        lines.append(f"| {name} | {run} | {n} | {r.covered} | {r.partial} | {r.missed} | "
                     f"{r.coverage:.0%} | {r.type_agreement:.0%} |")
    if summary:
        avg = sum(r.coverage for *_, r in summary) / len(summary)
        lines += ["", f"**Average coverage: {avg:.0%}**", ""]
    lines += [
        "",
        "> Automatic matching is a starting point. Confirm each verdict by hand and check the",
        "> unmatched generated cases for invented behaviour before quoting these numbers.",
        "",
    ]
    report = "\n".join(lines) + "\n" + "\n".join(sections)
    path = out / "evaluation_report.md"
    path.write_text(report, encoding="utf-8")
    print(f"\nReport written to {path}")


if __name__ == "__main__":
    main()
