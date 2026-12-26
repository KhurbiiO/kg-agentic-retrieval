"""Run the ARIA-only tri-agent against BrowserGym WebArena tasks.

Configure the constants below, set up a WebArena server and its ``WA_*``
environment variables, then run::

    python -m benchmark.browsergym.run_benchmark
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from agents import create_browsergym_tri_agent


# Use an explicit short list for initial runs. Set to None for all registered
# WebArena tasks, or supply multiple integer task IDs.
TASK_IDS: list[int] | None = [310]
RESUME = True
HEADLESS = True
ARIA_MAX_CHARS = 50_000

MODEL = "ollama:qwen3.5:27b"
INSTRUCTOR_MODEL: str | None = None
CONTROLLER_MODEL: str | None = None
BUILDER_MODEL: str | None = None
GRAPH_EMBEDDING_MODEL = "ollama:nomic-embed-text"

MAX_CONTROLLER_ACTIONS = 10
MAX_RETRIEVAL_ROUNDS = 5
MAX_GRAPH_QUERY_STEPS = 4
GRAPH_QUERY_RESULT_LIMIT = 8
GRAPH_NEIGHBOR_LIMIT = 5
GRAPH_MIN_SCORE = 0.35
BUILDER_MAX_TRIPLES_PER_PAGE = 48
OLLAMA_KEEP_ALIVE = "30m"
OLLAMA_REASONING = False
INSTRUCTOR_NUM_PREDICT = 1024
CONTROLLER_NUM_PREDICT = 512
BUILDER_NUM_PREDICT = 4096
PRELOAD_MODELS = False

TRACE_PROCESS = True
OUTPUT_DIRECTORY = Path("output") / "browsergym" / "webarena"
RESULTS_PATH = OUTPUT_DIRECTORY / "results.jsonl"
SUMMARY_PATH = OUTPUT_DIRECTORY / "summary.json"

REQUIRED_WEBARENA_VARIABLES = (
    "WA_SHOPPING",
    "WA_SHOPPING_ADMIN",
    "WA_REDDIT",
    "WA_GITLAB",
    "WA_WIKIPEDIA",
    "WA_MAP",
    "WA_HOMEPAGE",
)


def _load_browsergym():
    try:
        import gymnasium as gym
        import browsergym.webarena  # noqa: F401 - registers environments
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "WebArena dependencies are missing. Install browsergym-webarena "
            "and run `playwright install chromium`."
        ) from exc
    return gym


def _validate_environment() -> None:
    missing = [name for name in REQUIRED_WEBARENA_VARIABLES if not os.getenv(name)]
    if missing:
        raise RuntimeError(
            "WebArena server URLs are not configured. Missing environment "
            "variables: " + ", ".join(missing)
        )
    if not os.getenv("OPENAI_API_KEY"):
        print(
            "Warning: OPENAI_API_KEY is unset. WebArena tasks using its "
            "LLM-based fuzzy evaluator may fail during validation.",
            flush=True,
        )


def _environment_ids(gym) -> list[str]:
    if TASK_IDS is not None:
        return [f"browsergym/webarena.{task_id}" for task_id in TASK_IDS]
    return sorted(
        (
            spec.id for spec in gym.envs.registry.values()
            if spec.id.startswith("browsergym/webarena.")
        ),
        key=lambda value: int(value.rsplit(".", 1)[-1]),
    )


def _completed_ids() -> set[str]:
    if not RESUME or not RESULTS_PATH.exists():
        return set()
    completed: set[str] = set()
    for line in RESULTS_PATH.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("status") == "completed":
            completed.add(str(record.get("environment_id", "")))
    return completed


def _create_agent(trace_path: Path):
    return create_browsergym_tri_agent(
        model=MODEL,
        instructor_model=INSTRUCTOR_MODEL,
        controller_model=CONTROLLER_MODEL,
        builder_model=BUILDER_MODEL,
        graph_embedding_model=GRAPH_EMBEDDING_MODEL,
        max_controller_actions=MAX_CONTROLLER_ACTIONS,
        max_retrieval_rounds=MAX_RETRIEVAL_ROUNDS,
        max_graph_query_steps=MAX_GRAPH_QUERY_STEPS,
        graph_query_result_limit=GRAPH_QUERY_RESULT_LIMIT,
        graph_neighbor_limit=GRAPH_NEIGHBOR_LIMIT,
        graph_min_score=GRAPH_MIN_SCORE,
        controller_snapshot_max_chars=ARIA_MAX_CHARS,
        preload_models=PRELOAD_MODELS,
        ollama_keep_alive=OLLAMA_KEEP_ALIVE,
        ollama_reasoning=OLLAMA_REASONING,
        instructor_num_predict=INSTRUCTOR_NUM_PREDICT,
        controller_num_predict=CONTROLLER_NUM_PREDICT,
        builder_num_predict=BUILDER_NUM_PREDICT,
        builder_max_triples_per_page=BUILDER_MAX_TRIPLES_PER_PAGE,
        trace=TRACE_PROCESS,
        trace_path=trace_path if TRACE_PROCESS else None,
    )


def _run_task(gym, environment_id: str) -> dict[str, Any]:
    from benchmark.browsergym import AriaObservationWrapper

    started = perf_counter()
    safe_id = environment_id.replace("/", "_").replace(".", "_")
    trace_path = OUTPUT_DIRECTORY / "traces" / f"{safe_id}.jsonl"
    env = None
    agent = None
    try:
        env = AriaObservationWrapper(
            gym.make(environment_id, headless=HEADLESS),
            max_chars=ARIA_MAX_CHARS,
        )
        agent = _create_agent(trace_path)
        result = agent.invoke("", env, submit_answer=True)
        return {
            "timestamp": datetime.now(UTC).isoformat(),
            "environment_id": environment_id,
            "status": "completed",
            **result.model_dump(mode="json"),
        }
    except Exception as exc:
        return {
            "timestamp": datetime.now(UTC).isoformat(),
            "environment_id": environment_id,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "total_duration_ms": round((perf_counter() - started) * 1000, 3),
        }
    finally:
        if agent is not None:
            agent.close()
        if env is not None:
            env.close()


def _write_summary() -> None:
    latest: dict[str, dict[str, Any]] = {}
    if RESULTS_PATH.exists():
        for line in RESULTS_PATH.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                latest[record["environment_id"]] = record
            except (json.JSONDecodeError, KeyError):
                continue
    records = list(latest.values())
    successful = [record for record in records if record.get("browsergym_success")]
    completed = [record for record in records if record.get("status") == "completed"]
    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "model": MODEL,
        "tasks_recorded": len(records),
        "tasks_completed": len(completed),
        "errors": len(records) - len(completed),
        "browsergym_successes": len(successful),
        "browsergym_success_rate": (
            round(len(successful) / len(completed), 4) if completed else 0.0
        ),
        "mean_reward": (
            round(
                sum(float(item.get("reward", 0)) for item in completed) / len(completed),
                4,
            )
            if completed else 0.0
        ),
        "total_tokens": sum(
            sum(metric.get("total_tokens", 0) for metric in item.get("metrics", []))
            for item in completed
        ),
        "total_duration_ms": round(
            sum(float(item.get("total_duration_ms", 0)) for item in records), 3
        ),
    }
    SUMMARY_PATH.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> None:
    gym = _load_browsergym()
    _validate_environment()
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    if TRACE_PROCESS:
        (OUTPUT_DIRECTORY / "traces").mkdir(parents=True, exist_ok=True)

    environment_ids = _environment_ids(gym)
    completed = _completed_ids()
    pending = [item for item in environment_ids if item not in completed]
    print(f"WebArena: {len(pending)} pending of {len(environment_ids)} selected tasks")

    with RESULTS_PATH.open("a", encoding="utf-8") as stream:
        for index, environment_id in enumerate(pending, start=1):
            print(f"[{index}/{len(pending)}] {environment_id}", flush=True)
            record = _run_task(gym, environment_id)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            print(
                f"  status={record['status']} "
                f"success={record.get('browsergym_success')} "
                f"reward={record.get('reward')} "
                f"steps={len(record.get('steps', []))} "
                f"error={record.get('error')}",
                flush=True,
            )
            _write_summary()
    _write_summary()


if __name__ == "__main__":
    main()
