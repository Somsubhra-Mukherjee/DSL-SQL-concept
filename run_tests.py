import json
from pathlib import Path
from sql_nl_test import run_sql_nl_test
from sql_dsl_test import run_sql_dsl_test
from gemma3_test import run_gemma3_test

ROOT = Path(__file__).resolve().parent
TEST_CASES_PATH = ROOT / "test_cases.json"
OUTPUT_PATH = ROOT / "test_outputs.json"


def load_test_cases(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_results(test_cases):
    results = {
        "sql_nl_test": [],
        "sql_dsl_test": [],
        "gemma3_test": []
    }

    for case in test_cases:
        case_id = case.get("id")
        question = case.get("question", "")
        dsl = case.get("dsl")
        ground_truth = case.get("ground_truth")

        sql_nl_output = run_sql_nl_test(question)
        results["sql_nl_test"].append({
            "id": case_id,
            "question": question,
            "generated_sql": sql_nl_output,
            "ground_truth": ground_truth
        })

        dsl_output = run_sql_dsl_test(dsl)
        results["sql_dsl_test"].append({
            "id": case_id,
            "dsl": dsl,
            "generated_sql": dsl_output,
            "ground_truth": ground_truth
        })

        gemma3_output = run_gemma3_test(question)
        results["gemma3_test"].append({
            "id": case_id,
            "question": question,
            "generated_sql": gemma3_output,
            "ground_truth": ground_truth
        })

    return results


def save_results(results, path: Path):
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            existing_results = json.load(f)
        # Append new results to existing ones
        for key in results:
            existing_results[key].extend(results[key])
        results = existing_results
    
    with path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    test_cases = load_test_cases(TEST_CASES_PATH)
    print(f"Loaded {len(test_cases)} test cases from {TEST_CASES_PATH}")
    results = build_results(test_cases)
    save_results(results, OUTPUT_PATH)
    print(f"Saved outputs to {OUTPUT_PATH}")
