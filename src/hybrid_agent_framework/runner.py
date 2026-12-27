import argparse
import json
import math
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hybrid_agent_framework.calculator import CalculationError, calculate
from hybrid_agent_framework.checkpoint import append_checkpoint
from hybrid_agent_framework.planner import (
    FakePlanner,
    OllamaPlanner,
    Planner,
    PlannerError,
)
from hybrid_agent_framework.validator import check_plan, validate_step, validate_task

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TASKS_PATH = REPO_ROOT / "evaluation" / "dataset" / "tasks.jsonl"
DEFAULT_GOLD_PATH = REPO_ROOT / "evaluation" / "dataset" / "gold.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts" / "runs"
GOLD_TOLERANCE = 0.01


def load_tasks(path: Path | str = DEFAULT_TASKS_PATH) -> list[dict[str, str]]:
    tasks: list[dict[str, str]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            tasks.append(json.loads(line))
    return tasks


def execute_task(
    task: dict[str, str],
    planner: Planner,
    checkpoint_path: Path,
) -> dict[str, Any]:
    """Run plan -> check_plan -> calculate -> validate_step -> checkpoint -> validate_task.

    Never reads gold answers.
    """
    task_id = task["id"]
    request = task["request"]
    workflow_id = f"{task_id}-{uuid.uuid4().hex[:8]}"

    start = time.perf_counter()
    try:
        expression = planner.plan(request)
    except PlannerError as exc:
        latency_seconds = round(time.perf_counter() - start, 6)
        return {
            "id": task_id,
            "request": request,
            "workflow_id": workflow_id,
            "status": "planner_error",
            "accepted": False,
            "expression": None,
            "result": None,
            "latency_seconds": latency_seconds,
            "reason": str(exc),
            "checkpointed": False,
        }
    latency_seconds = round(time.perf_counter() - start, 6)

    plan_check = check_plan(expression)
    if not plan_check.passed:
        return {
            "id": task_id,
            "request": request,
            "workflow_id": workflow_id,
            "status": "rejected",
            "accepted": False,
            "expression": expression,
            "result": None,
            "latency_seconds": latency_seconds,
            "reason": f"Plan check failed: {plan_check.reason}",
            "checkpointed": False,
        }

    try:
        result = calculate(expression)
    except CalculationError as exc:
        return {
            "id": task_id,
            "request": request,
            "workflow_id": workflow_id,
            "status": "execution_error",
            "accepted": False,
            "expression": expression,
            "result": None,
            "latency_seconds": latency_seconds,
            "reason": str(exc),
            "checkpointed": False,
        }

    step_validation = validate_step(request, expression, result)
    if not step_validation.passed:
        return {
            "id": task_id,
            "request": request,
            "workflow_id": workflow_id,
            "status": "rejected",
            "accepted": False,
            "expression": expression,
            "result": result,
            "latency_seconds": latency_seconds,
            "reason": f"Step validation failed: {step_validation.reason}",
            "checkpointed": False,
        }

    append_checkpoint(
        checkpoint_path,
        workflow_id=workflow_id,
        step_id="step-1",
        request=request,
        expression=expression,
        result=result,
        validation=step_validation,
        planner_version=planner.name,
    )
    task_validation = validate_task(step_validation, checkpoint_written=True)
    status = "COMPLETED" if task_validation.passed else "rejected"

    return {
        "id": task_id,
        "request": request,
        "workflow_id": workflow_id,
        "status": status,
        "accepted": task_validation.passed,
        "expression": expression,
        "result": result,
        "latency_seconds": latency_seconds,
        "reason": task_validation.reason,
        "checkpointed": True,
    }


def grade_outcomes(
    outcomes: list[dict[str, Any]],
    gold_path: Path | str = DEFAULT_GOLD_PATH,
    *,
    tolerance: float = GOLD_TOLERANCE,
) -> dict[str, Any]:
    """Grade completed system decisions against gold.json (the only reader of gold.json)."""
    gold: dict[str, float] = json.loads(Path(gold_path).read_text(encoding="utf-8"))
    counts = {
        "true_accept": 0,
        "false_accept": 0,
        "false_reject": 0,
        "true_reject": 0,
        "planner_errors": 0,
        "execution_errors": 0,
    }

    graded: list[dict[str, Any]] = []
    for item in outcomes:
        entry = dict(item)
        status = entry["status"]
        expected = gold[entry["id"]]
        entry["gold"] = expected

        if status == "planner_error":
            counts["planner_errors"] += 1
            entry["correct"] = False
            entry["grade"] = "planner_error"
            graded.append(entry)
            continue

        if status == "execution_error":
            counts["execution_errors"] += 1
            entry["correct"] = False
            entry["grade"] = "execution_error"
            graded.append(entry)
            continue

        result = entry["result"]
        correct = isinstance(result, (int, float)) and math.isclose(
            result, expected, rel_tol=0.0, abs_tol=tolerance
        )
        entry["correct"] = correct

        if entry["accepted"] and correct:
            bucket = "true_accept"
        elif entry["accepted"] and not correct:
            bucket = "false_accept"
        elif not entry["accepted"] and correct:
            bucket = "false_reject"
        else:
            bucket = "true_reject"

        counts[bucket] += 1
        entry["grade"] = bucket
        graded.append(entry)

    return {"counts": counts, "results": graded}


def run_evaluation(
    planner: Planner,
    *,
    tasks_path: Path | str = DEFAULT_TASKS_PATH,
    gold_path: Path | str = DEFAULT_GOLD_PATH,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
) -> Path:
    tasks = load_tasks(tasks_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
    planner_slug = planner.name.replace(":", "_").replace("/", "_")
    checkpoint_path = out_dir / f"checkpoints_{planner_slug}_{run_stamp}.jsonl"
    results_path = out_dir / f"results_{planner_slug}_{run_stamp}.json"

    outcomes = [execute_task(task, planner, checkpoint_path) for task in tasks]
    graded = grade_outcomes(outcomes, gold_path)

    report = {
        "planner": planner.name,
        "timestamp": datetime.now(UTC).isoformat(),
        "total_tasks": len(tasks),
        "tolerance": GOLD_TOLERANCE,
        "checkpoint_file": str(checkpoint_path),
        "counts": graded["counts"],
        "results": graded["results"],
    }
    results_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return results_path


def _build_planner(choice: str) -> Planner:
    if choice == "fake":
        return FakePlanner()
    if choice == "ollama":
        return OllamaPlanner()
    raise ValueError(f"Unsupported planner: {choice}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hybrid-agent-framework evaluation.")
    parser.add_argument(
        "--planner",
        choices=("fake", "ollama"),
        required=True,
        help="Planner backend to evaluate.",
    )
    args = parser.parse_args()

    planner = _build_planner(args.planner)
    results_path = run_evaluation(planner)
    report = json.loads(results_path.read_text(encoding="utf-8"))
    print(f"Results written to: {results_path}")
    print(json.dumps(report["counts"], indent=2))


if __name__ == "__main__":
    main()
