
import json
import os
from pathlib import Path
from collections import defaultdict
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "intent_dataset.json"

API_URL = os.getenv(
    "RAG_API_URL",
    "http://127.0.0.1:8000/query"
)


def normalize_intent(intent):
    """Normalize planner intent for comparison."""

    if not intent:
        return "MISSING"

    intent = intent.strip().upper()

    if intent.startswith("TECHNICAL"):
        return "TECHNICAL"

    if intent.startswith("SECURITY_BLOCK"):
        return "SECURITY_BLOCK"

    return intent


def call_api(query):
    """Send query to the FastAPI endpoint."""

    payload = {
        "q": query,
        "thread_id": "intent_evaluation"
    }

    request = Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))

    except (HTTPError, URLError, TimeoutError) as error:
        print(f"\nAPI error for query: {query}")
        print(error)
        return None


def calculate_metrics(results):
    """Calculate accuracy, per-intent precision and recall."""

    total = len(results)
    correct = sum(
        item["expected"] == item["actual"]
        for item in results
    )

    accuracy = correct / total if total else 0

    labels = sorted({
        item["expected"] for item in results
    } | {
        item["actual"] for item in results
    })

    confusion = defaultdict(lambda: defaultdict(int))

    for item in results:
        confusion[item["expected"]][item["actual"]] += 1

    print("\n========== INTENT EVALUATION ==========")
    print(f"Total Samples : {total}")
    print(f"Correct       : {correct}")
    print(f"Incorrect     : {total - correct}")
    print(f"Accuracy      : {accuracy:.2%}")

    print("\n========== PER-INTENT METRICS ==========")

    for label in labels:
        tp = confusion[label][label]

        fp = sum(
            confusion[actual][label]
            for actual in labels if actual != label
        )

        fn = sum(
            confusion[label][actual]
            for actual in labels if actual != label
        )

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0

        print(
            f"{label:22} "
            f"Precision: {precision:.2%} | "
            f"Recall: {recall:.2%}"
        )

    print("\n========== CONFUSION MATRIX ==========")

    print("Expected \\ Actual".ljust(23), end="")
    for label in labels:
        print(f"{label[:12]:>14}", end="")
    print()

    for expected in labels:
        print(f"{expected:22}", end="")
        for actual in labels:
            print(f"{confusion[expected][actual]:>14}", end="")
        print()


def run_evaluation():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    results = []

    print(f"Running intent evaluation: {len(dataset)} samples")

    for index, sample in enumerate(dataset, start=1):
        query = sample["input"]
        expected = normalize_intent(sample["expected_intent"])

        print(f"\n[{index}/{len(dataset)}] {query}")

        response = call_api(query)

        if response is None:
            actual = "API_ERROR"
        else:
            actual = normalize_intent(response.get("intent"))

        is_correct = expected == actual

        print(f"Expected: {expected}")
        print(f"Actual  : {actual}")
        print(f"Result  : {'PASS' if is_correct else 'FAIL'}")

        results.append({
            "id": sample["id"],
            "query": query,
            "expected": expected,
            "actual": actual,
            "passed": is_correct
        })

    calculate_metrics(results)

    output_path = BASE_DIR / "intent_eval_results.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print(f"\nDetailed results saved to: {output_path}")


if __name__ == "__main__":
    run_evaluation()
