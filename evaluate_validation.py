import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import evidence_validation as validation


EVALUATION_DIR = Path(__file__).resolve().parent / "evaluation"
DATASET = EVALUATION_DIR / "strictness_v2.json"


def load_cases(dataset):
    """
    Builds the fixed set of claims for both validation modes. Each question
    has its own reference numbers, starting at 1.

    Implementation:
    Use the same evidence builder as the complete pipeline. Keep the
    expected statuses and reasons outside the records sent to Groq.

    Python concepts/components:
    - Lists, dictionaries and enumerate() for the reference positions
    """
    cases = []
    records = []
    for group in dataset["questions"]:
        chunks = [
            ("evaluation", index, text, 0)
            for index, text in enumerate(group["references"])
        ]
        claims = group["claims"]
        records.extend(validation.build_cited_evidence_records(chunks, claims))
        for claim in claims:
            cases.append({
                "question": group["question"],
                "case": claim["case"],
                "expected": claim["expected"],
                "reason": claim["reason"]
            })
    if not records:
        raise ValueError("The evaluation dataset has no claims.")
    return cases, records


def compare_verdicts(cases, records, individual, batch):
    """
    Compares each pair of verdicts with the original claim and its label.
    Saved runs can also be compared when we only have the two verdicts.

    Implementation:
    Check the claim and citations before comparing statuses. Count local
    results separately so they can't inflate the model's accuracy.

    Python concepts/components:
    - zip(strict=True) to catch missing or extra verdicts
    - Standard library: Counter for the status totals
    """
    rows = []
    for index, (case, record, first, second) in enumerate(
        zip(cases, records, individual, batch, strict=True)
    ):
        for verdict in (first, second):
            if verdict["claim"] != record["claim"] or verdict["citations"] != record["citations"]:
                raise ValueError(f"Verdict does not match claim at index {index}.")
        rows.append({
            "index": index,
            **case,
            "claim": record["claim"],
            "citations": record["citations"],
            "individual": first["status"],
            "batch": second["status"],
            "agree": first["status"] == second["status"]
        })

    local_statuses = {"UNCITED", "INVALID_CITATION"}
    model_rows = [row for row in rows if row["individual"] not in local_statuses]
    labeled = [row for row in model_rows if row["expected"] is not None]
    summary = {
        "total_claims": len(rows),
        "local_claims": len(rows) - len(model_rows),
        "llm_claims": len(model_rows),
        "agreement_count": sum(row["agree"] for row in rows),
        "llm_agreement_count": sum(row["agree"] for row in model_rows),
        "disagreement_indexes": [row["index"] for row in rows if not row["agree"]],
        "labeled_llm_claims": len(labeled)
    }
    for mode in ("individual", "batch"):
        stats = {"status_counts": dict(Counter(row[mode] for row in rows))}
        if labeled:
            correct = sum(row[mode] == row["expected"] for row in labeled)
            stats["llm_correct"] = correct
            stats["llm_accuracy"] = correct / len(labeled)
            stats["false_support_cases"] = [
                row["case"] for row in labeled
                if row[mode] == "SUPPORTED" and row["expected"] != "SUPPORTED"
            ]
            stats["incorrect_cases"] = [
                row["case"] for row in rows
                if row["expected"] is not None and row[mode] != row["expected"]
            ]
        summary[mode] = stats
    return {"summary": summary, "claims": rows}


def save_json(path, data):
    path.write_text(json.dumps(data, indent=4, ensure_ascii=False), encoding="utf-8")


def evaluate(folder, cases, records):
    """
    Runs both validators on the same evidence and saves the comparison.
    Each mode gets its own prompts and verdicts for reviewing differences.

    Implementation:
    Save the inputs first. Time each validator and count its saved prompts
    to see how many requests it took, including the last partial batch.

    Python concepts/components:
    - Standard library: pathlib for the run folders and perf_counter()
      for elapsed time
    """
    if not records:
        raise ValueError("No evidence records to evaluate.")
    folder.mkdir(parents=True)
    save_json(folder / "cited_evidence.json", records)
    save_json(folder / "cases.json", cases)
    results = {}
    timings = {}
    for mode in ("individual", "batch"):
        prompts = folder / mode / "Prompts"
        prompts.mkdir(parents=True)
        start = perf_counter()
        if mode == "individual":
            verdicts = validation.validate_individual_evidence_records(records, prompts)
        else:
            verdicts = validation.validate_batch_evidence_records_with_llm(
                records, batch_size=validation.BATCH_SIZE, prompts_dir=prompts
            )
        timings[mode] = round(perf_counter() - start, 3)
        results[mode] = verdicts
        save_json(folder / mode / "validator_output.json", verdicts)

    report = compare_verdicts(cases, records, results["individual"], results["batch"])
    for mode in results:
        stats = report["summary"][mode]
        stats["elapsed_seconds"] = timings[mode]
        stats["requests"] = len(list((folder / mode / "Prompts").glob("*.txt")))
    save_json(folder / "comparison.json", report)
    print(folder)
    print(json.dumps(report["summary"], indent=4))


def main():
    parser = argparse.ArgumentParser(description="Compare individual and batch evidence validation.")
    parser.add_argument("--run-dir", type=Path, help="Also compare an existing pipeline run.")
    args = parser.parse_args()
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    cases, records = load_cases(dataset)
    if args.run_dir:
        saved = validation.load_cited_evidence(args.run_dir)
        metadata = json.loads((args.run_dir / "run_metadata.json").read_text(encoding="utf-8"))
        saved_cases = [
            {"question": metadata["query"], "case": f"claim_{index:03d}", "expected": None}
            for index in range(1, len(saved) + 1)
        ]

    started = datetime.now(timezone.utc)
    folder = EVALUATION_DIR / validation.EXPERIMENT_VERSION / "comparisons" / started.strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )
    folder.mkdir(parents=True)
    save_json(folder / "run_metadata.json", {
        "started_utc": started.isoformat(),
        "dataset_version": dataset["version"],
        "validation_prompt_version": validation.VALIDATION_PROMPT_VERSION,
        "model": validation.VALIDATION_MODEL_NAME,
        "batch_size": validation.BATCH_SIZE,
        "source_run": args.run_dir.name if args.run_dir else None
    })
    save_json(folder / "dataset.json", dataset)
    evaluate(folder / "strictness", cases, records)
    if args.run_dir:
        evaluate(folder / "saved_run", saved_cases, saved)


if __name__ == "__main__":
    main()
