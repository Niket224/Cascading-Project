import json
from pathlib import Path

from hybrid_agent_framework.planner import FakePlanner, PlannerError
from hybrid_agent_framework.runner import (
    DEFAULT_GOLD_PATH,
    DEFAULT_TASKS_PATH,
    run_evaluation,
)


def test_fake_runner_counts_and_results_file(tmp_path: Path) -> None:
    results_path = run_evaluation(
        FakePlanner(),
        tasks_path=DEFAULT_TASKS_PATH,
        gold_path=DEFAULT_GOLD_PATH,
        output_dir=tmp_path,
    )
    assert results_path.exists()

    report = json.loads(results_path.read_text(encoding="utf-8"))
    assert report["planner"] == "fake"
    assert report["total_tasks"] == 10
    assert report["counts"] == {
        "true_accept": 4,
        "false_accept": 1,
        "false_reject": 4,
        "true_reject": 1,
        "planner_errors": 0,
        "execution_errors": 0,
    }


def test_runner_separates_planner_and_execution_errors(tmp_path: Path) -> None:
    tasks_file = tmp_path / "tasks.jsonl"
    tasks_file.write_text(
        "\n".join(
            [
                json.dumps({"id": "e1", "request": "fail planner"}),
                json.dumps({"id": "e2", "request": "div zero"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    gold_file = tmp_path / "gold.json"
    gold_file.write_text(json.dumps({"e1": 10, "e2": 5}), encoding="utf-8")

    class _StubPlanner:
        name = "stub"

        def plan(self, request: str) -> str:
            if request == "fail planner":
                raise PlannerError("boom")
            return "5 / 0"

    results_path = run_evaluation(
        _StubPlanner(),
        tasks_path=tasks_file,
        gold_path=gold_file,
        output_dir=tmp_path / "out",
    )
    report = json.loads(results_path.read_text(encoding="utf-8"))
    assert report["counts"]["planner_errors"] == 1
    assert report["counts"]["execution_errors"] == 1
    assert report["counts"]["true_reject"] == 0
    for item in report["results"]:
        assert isinstance(item["latency_seconds"], float)
        assert item["latency_seconds"] >= 0.0


def test_runner_records_latency_on_all_tasks(tmp_path: Path) -> None:
    results_path = run_evaluation(
        FakePlanner(),
        tasks_path=DEFAULT_TASKS_PATH,
        gold_path=DEFAULT_GOLD_PATH,
        output_dir=tmp_path,
    )
    report = json.loads(results_path.read_text(encoding="utf-8"))
    for item in report["results"]:
        assert isinstance(item["latency_seconds"], float)
        assert item["latency_seconds"] >= 0.0
