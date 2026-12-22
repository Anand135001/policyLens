"""Command-line interface for connecting and evaluating external RAG systems."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from evals.adapters.http import HttpRAGAdapter, RAGConnectionError
from evals.engine.runner import run_benchmark
from evals.schemas.rag import RAGRequest

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates" / "minimal_benchmark"
SCORER_PATH = Path(__file__).resolve().parent / "score_benchmark.py"
DEFAULT_CONFIG = "policylens.toml"


class CLIError(RuntimeError):
    """An actionable configuration, benchmark, or CLI error."""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise CLIError(f"Required benchmark file not found: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CLIError(
                    f"Invalid JSON in {path}, line {line_number}: {exc.msg}"
                ) from exc
            if not isinstance(value, dict):
                raise CLIError(
                    f"Expected a JSON object in {path}, line {line_number}."
                )
            records.append(value)
    if not records:
        raise CLIError(f"Benchmark file is empty: {path}")
    return records


def validate_benchmark(benchmark_dir: Path) -> tuple[list[dict], list[dict]]:
    """Validate the cases and annotated evidence used by the generic runner."""
    cases = _read_jsonl(benchmark_dir / "cases.jsonl")
    evidence = _read_jsonl(benchmark_dir / "evidence.jsonl")

    evidence_by_id: dict[str, dict] = {}
    for item in evidence:
        evidence_id = item.get("evidence_id")
        if not isinstance(evidence_id, str) or not evidence_id:
            raise CLIError("Each evidence record needs a non-empty evidence_id.")
        if evidence_id in evidence_by_id:
            raise CLIError(f"Duplicate evidence_id: {evidence_id}")
        for field in ("version_key", "quote", "section", "page_number"):
            if field not in item or item[field] in (None, ""):
                raise CLIError(f"Evidence {evidence_id!r} is missing {field!r}.")
        if not isinstance(item["version_key"], str):
            raise CLIError(f"Evidence {evidence_id!r}: version_key must be a string.")
        if not isinstance(item["quote"], str) or not item["quote"].strip():
            raise CLIError(f"Evidence {evidence_id!r}: quote must be non-empty text.")
        if not isinstance(item["section"], str):
            raise CLIError(f"Evidence {evidence_id!r}: section must be a string.")
        page = item["page_number"]
        if not isinstance(page, int) or isinstance(page, bool) or page < 1:
            raise CLIError(
                f"Evidence {evidence_id!r}: page_number must be a positive integer."
            )
        evidence_by_id[evidence_id] = item

    document_path = benchmark_dir / "documents.jsonl"
    document_keys: set[str] | None = None
    if document_path.exists():
        document_keys = set()
        for item in _read_jsonl(document_path):
            key = item.get("document_key")
            if not isinstance(key, str) or not key:
                raise CLIError("Each document record needs a non-empty document_key.")
            if key in document_keys:
                raise CLIError(f"Duplicate document_key: {key}")
            document_keys.add(key)

    version_path = benchmark_dir / "versions.jsonl"
    version_keys: set[str] | None = None
    if version_path.exists():
        version_keys = set()
        for item in _read_jsonl(version_path):
            key = item.get("version_key")
            if not isinstance(key, str) or not key:
                raise CLIError("Each version record needs a non-empty version_key.")
            if key in version_keys:
                raise CLIError(f"Duplicate version_key: {key}")
            version_keys.add(key)
            try:
                date.fromisoformat(item.get("revision_date"))
            except (TypeError, ValueError) as exc:
                raise CLIError(
                    f"Version {key!r} needs an ISO revision_date."
                ) from exc
            if document_keys is not None and item.get("document_key") not in document_keys:
                raise CLIError(f"Version {key!r} refers to an unknown document_key.")

    if version_keys is not None:
        for item in evidence:
            if item["version_key"] not in version_keys:
                raise CLIError(
                    f"Evidence {item['evidence_id']!r} refers to unknown "
                    f"version_key {item['version_key']!r}."
                )

    case_ids: set[str] = set()
    for case in cases:
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            raise CLIError("Each case needs a non-empty case_id.")
        if case_id in case_ids:
            raise CLIError(f"Duplicate case_id: {case_id}")
        case_ids.add(case_id)
        question = case.get("question")
        if not isinstance(question, str) or not question.strip():
            raise CLIError(f"Case {case_id!r} needs a non-empty question.")
        try:
            date.fromisoformat(case.get("as_of_date"))
        except (TypeError, ValueError) as exc:
            raise CLIError(f"Case {case_id!r} needs an ISO as_of_date.") from exc
        if "answerable" in case and type(case["answerable"]) is not bool:
            raise CLIError(f"Case {case_id!r}: answerable must be a boolean.")

        for field in ("gold_evidence_ids", "stale_evidence_ids"):
            ids = case.get(field, [])
            if not isinstance(ids, list):
                raise CLIError(f"Case {case_id!r}: {field} must be a list.")
            unknown = [value for value in ids if value not in evidence_by_id]
            if unknown:
                raise CLIError(
                    f"Case {case_id!r} references unknown evidence IDs in "
                    f"{field}: {', '.join(map(str, unknown))}."
                )
        if version_keys is not None:
            expected = case.get("expected_version_keys", [])
            if not isinstance(expected, list):
                raise CLIError(
                    f"Case {case_id!r}: expected_version_keys must be a list."
                )
            unknown_versions = [key for key in expected if key not in version_keys]
            if unknown_versions:
                raise CLIError(
                    f"Case {case_id!r} references unknown version keys: "
                    f"{', '.join(map(str, unknown_versions))}."
                )
    return cases, evidence


def load_config(config_path: Path) -> tuple[dict[str, Any], Path]:
    config_path = config_path.expanduser().resolve()
    if not config_path.is_file():
        raise CLIError(
            f"Configuration not found: {config_path}. Run "
            "uv run python -m evals init to create one."
        )
    try:
        config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, OSError) as exc:
        raise CLIError(f"Unable to read configuration {config_path}: {exc}") from exc

    project = config.get("project")
    connection = config.get("connection")
    evaluation = config.get("evaluation")
    if not isinstance(project, dict) or not project.get("name"):
        raise CLIError("Configuration must contain [project].name.")
    if not isinstance(connection, dict):
        raise CLIError("Configuration must contain a [connection] table.")
    if connection.get("type", "http") != "http":
        raise CLIError("This CLI version supports connection.type = 'http' only.")
    if not isinstance(connection.get("endpoint"), str):
        raise CLIError("Configuration must contain [connection].endpoint.")
    if not isinstance(evaluation, dict):
        raise CLIError("Configuration must contain an [evaluation] table.")
    return config, config_path


def _resolve_path(value: str, config_path: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = config_path.parent / path
    return path.resolve()


def _build_headers(connection: dict[str, Any]) -> dict[str, str]:
    headers: dict[str, str] = {}
    configured = connection.get("headers", {})
    if not isinstance(configured, dict):
        raise CLIError("[connection.headers] must be a TOML table.")
    for name, raw in configured.items():
        if not isinstance(name, str) or not isinstance(raw, str):
            raise CLIError("Connection header names and values must be strings.")
        match = re.fullmatch(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", raw)
        if match:
            env_name = match.group(1)
            value = os.getenv(env_name)
            if not value:
                raise CLIError(
                    f"Environment variable {env_name} is required for header {name}."
                )
        else:
            value = raw
        headers[name] = value

    token_env = connection.get("bearer_token_env")
    if token_env:
        if not isinstance(token_env, str):
            raise CLIError("connection.bearer_token_env must be a string.")
        token = os.getenv(token_env)
        if not token:
            raise CLIError(
                f"Environment variable {token_env} must contain the RAG API token."
            )
        if any(name.casefold() == "authorization" for name in headers):
            raise CLIError(
                "Set either bearer_token_env or an Authorization header, not both."
            )
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _make_adapter(
    config: dict[str, Any], *, top_k: int, retrieval_only: bool
) -> HttpRAGAdapter:
    connection = config["connection"]
    try:
        timeout = float(connection.get("timeout_seconds", 30))
    except (TypeError, ValueError) as exc:
        raise CLIError("connection.timeout_seconds must be a number.") from exc
    return HttpRAGAdapter(
        endpoint=connection["endpoint"],
        timeout_seconds=timeout,
        headers=_build_headers(connection),
        top_k=top_k,
        retrieval_only=retrieval_only,
    )


def _top_k(config: dict[str, Any], override: int | None) -> int:
    value = override if override is not None else config["evaluation"].get("top_k", 5)
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise CLIError("evaluation.top_k must be an integer.") from exc
    if result < 1:
        raise CLIError("top_k must be at least 1.")
    return result


def _score_run(input_path: Path, top_k: int) -> Path:
    if not SCORER_PATH.is_file():
        raise CLIError(f"PolicyLens scorer not found: {SCORER_PATH}")
    completed = subprocess.run(
        [sys.executable, str(SCORER_PATH), "--input", str(input_path), "--top-k", str(top_k)],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
    )
    if completed.returncode:
        raise CLIError("Benchmark completed, but scoring failed.")
    score_path = input_path.with_name(f"{input_path.stem}_scores.json")
    if not score_path.is_file():
        raise CLIError(f"Scorer did not create the expected report: {score_path}")
    return score_path


def _latest_run(output_dir: Path) -> Path:
    candidates = list(output_dir.glob("*.jsonl")) if output_dir.is_dir() else []
    if not candidates:
        raise CLIError(f"No JSONL runs found in {output_dir}. Run eval run first.")
    return max(candidates, key=lambda item: item.stat().st_mtime)


def command_init(args: argparse.Namespace) -> int:
    destination = Path(args.directory).expanduser().resolve()
    config_path = destination / DEFAULT_CONFIG
    benchmark_dir = destination / "benchmarks" / "default"
    if config_path.exists():
        raise CLIError(f"Refusing to overwrite existing configuration: {config_path}")
    if benchmark_dir.exists() and any(benchmark_dir.iterdir()):
        raise CLIError(f"Refusing to overwrite existing benchmark: {benchmark_dir}")
    if not TEMPLATE_DIR.is_dir():
        raise CLIError(f"Benchmark template not found: {TEMPLATE_DIR}")

    name = args.name or destination.name or "my-rag"
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-").lower()
    if not safe_name:
        raise CLIError("Project name must contain at least one letter or number.")

    benchmark_dir.mkdir(parents=True, exist_ok=True)
    destination.mkdir(parents=True, exist_ok=True)
    for source in TEMPLATE_DIR.iterdir():
        if source.is_file():
            shutil.copy2(source, benchmark_dir / source.name)

    config_path.write_text(
        f'''[project]\nname = "{safe_name}"\n\n'''
        '[connection]\n'
        'type = "http"\n'
        'endpoint = "http://127.0.0.1:8000/query"\n'
        'timeout_seconds = 30\n'
        'test_question = "What is your most important policy?"\n'
        '# Optional: bearer_token_env = "RAG_API_TOKEN"\n\n'
        '[evaluation]\n'
        'benchmark = "./benchmarks/default"\n'
        'top_k = 5\n'
        'mode = "full" # or "retrieval-only"\n\n'
        '[output]\n'
        'directory = "./evals/runs"\n',
        encoding="utf-8",
    )
    print("PolicyLens project initialized.")
    print(f"  Config:    {config_path}")
    print(f"  Benchmark: {benchmark_dir}")
    print("Edit the endpoint and benchmark annotations, then run:")
    print("  uv run python -m evals connect test")
    print("  uv run python -m evals eval run")
    return 0


def command_validate(args: argparse.Namespace) -> int:
    config, config_path = load_config(Path(args.config))
    benchmark_dir = _resolve_path(config["evaluation"].get("benchmark", ""), config_path)
    cases, evidence = validate_benchmark(benchmark_dir)
    print("Benchmark validation passed.")
    print(f"  Directory: {benchmark_dir}")
    print(f"  Cases:     {len(cases)}")
    print(f"  Evidence:  {len(evidence)}")
    return 0


def command_connect_test(args: argparse.Namespace) -> int:
    config, _ = load_config(Path(args.config))
    top_k = _top_k(config, args.top_k)
    connection = config["connection"]
    question = args.question or connection.get(
        "test_question",
        "PolicyLens connection test: summarize the most relevant policy.",
    )
    try:
        with _make_adapter(config, top_k=top_k, retrieval_only=True) as adapter:
            response = adapter.query(
                RAGRequest(
                    case_id="__policylens_connection_test__",
                    question=question,
                    as_of_date=date.today(),
                    metadata={"policylens": {"probe": True}},
                )
            )
    except (ValueError, RAGConnectionError, CLIError) as exc:
        raise CLIError(str(exc)) from exc

    host = urlsplit(connection["endpoint"]).netloc
    print("PolicyLens connection check")
    print(f"  Project:             {config['project']['name']}")
    print(f"  Endpoint:            {host}")
    print("  HTTP request:        successful")
    print("  Response contract:   valid")
    print(f"  Retrieved contexts:  {len(response.retrieved_contexts)}")
    print("  Probe mode:          retrieval-only requested")
    if not response.retrieved_contexts:
        print("  Note: the endpoint is reachable, but this probe returned no passages.")
        print("        Set connection.test_question to a question your RAG can answer.")
    print("Connection successful.")
    return 0


def command_eval_run(args: argparse.Namespace) -> int:
    config, config_path = load_config(Path(args.config))
    evaluation = config["evaluation"]
    mode = args.mode or evaluation.get("mode", "full")
    if mode not in {"full", "retrieval-only"}:
        raise CLIError("evaluation.mode must be 'full' or 'retrieval-only'.")
    retrieval_only = mode == "retrieval-only"
    top_k = _top_k(config, args.top_k)
    benchmark_dir = _resolve_path(evaluation.get("benchmark", ""), config_path)
    cases, evidence = validate_benchmark(benchmark_dir)

    output_config = config.get("output", {})
    output_dir = _resolve_path(output_config.get("directory", "./evals/runs"), config_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    project_name = re.sub(
        r"[^A-Za-z0-9_-]+", "-", config["project"]["name"]
    ).strip("-").lower() or "external-rag"
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6]
    output_path = output_dir / f"{project_name}_{run_id}.jsonl"

    parsed = urlsplit(config["connection"]["endpoint"])
    safe_endpoint = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    print("PolicyLens external RAG evaluation")
    print(f"  Project:   {config['project']['name']}")
    print(f"  Cases:     {len(cases)}")
    print(f"  Top K:     {top_k}")
    print(f"  Mode:      {mode}")
    print("Starting benchmark...\n")

    try:
        with _make_adapter(
            config, top_k=top_k, retrieval_only=retrieval_only
        ) as adapter:
            run_benchmark(
                adapter=adapter,
                cases=cases,
                evidence=evidence,
                output_path=output_path,
                run_id=run_id,
                system_metadata={
                    "system_name": config["project"]["name"],
                    "retrieval_method": "external_http",
                    "connection_type": "http",
                    "connection_endpoint": safe_endpoint,
                    "retrieval_only": retrieval_only,
                    "top_k": top_k,
                    "benchmark": str(benchmark_dir),
                },
            )
    except (ValueError, RAGConnectionError) as exc:
        raise CLIError(str(exc)) from exc

    score_path = _score_run(output_path, top_k)
    print("\nEvaluation artifacts:")
    print(f"  Raw results: {output_path}")
    print(f"  Score report: {score_path}")
    return 0


def command_eval_report(args: argparse.Namespace) -> int:
    config, config_path = load_config(Path(args.config))
    output_dir = _resolve_path(
        config.get("output", {}).get("directory", "./evals/runs"), config_path
    )
    input_path = _resolve_path(args.input, config_path) if args.input else _latest_run(output_dir)
    if not input_path.is_file():
        raise CLIError(f"Benchmark result not found: {input_path}")
    score_path = _score_run(input_path, _top_k(config, args.top_k))
    print(f"Report written to: {score_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="policylens",
        description="Connect external RAG applications and evaluate them with PolicyLens.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser("init", help="Initialize a PolicyLens project.")
    init_parser.add_argument("--name", help="Project name.")
    init_parser.add_argument("--directory", default=".", help="Project directory.")
    init_parser.set_defaults(handler=command_init)

    validate_parser = subparsers.add_parser("validate", help="Validate benchmark files.")
    validate_parser.add_argument("--config", default=DEFAULT_CONFIG)
    validate_parser.set_defaults(handler=command_validate)

    connect_parser = subparsers.add_parser("connect", help="Check an external RAG API.")
    connect_subparsers = connect_parser.add_subparsers(dest="connect_command", required=True)
    test_parser = connect_subparsers.add_parser("test", help="Validate endpoint and response contract.")
    test_parser.add_argument("--config", default=DEFAULT_CONFIG)
    test_parser.add_argument("--question", help="Override the configured probe question.")
    test_parser.add_argument("--top-k", type=int)
    test_parser.set_defaults(handler=command_connect_test)

    eval_parser = subparsers.add_parser("eval", help="Run and inspect benchmark evaluations.")
    eval_subparsers = eval_parser.add_subparsers(dest="eval_command", required=True)
    run_parser = eval_subparsers.add_parser("run", help="Execute and score the configured benchmark.")
    run_parser.add_argument("--config", default=DEFAULT_CONFIG)
    run_parser.add_argument("--mode", choices=("full", "retrieval-only"))
    run_parser.add_argument("--top-k", type=int)
    run_parser.set_defaults(handler=command_eval_run)

    report_parser = eval_subparsers.add_parser("report", help="Score a previous JSONL run.")
    report_parser.add_argument("--config", default=DEFAULT_CONFIG)
    report_parser.add_argument("--input", help="Specific JSONL result file.")
    report_parser.add_argument("--top-k", type=int)
    report_parser.set_defaults(handler=command_eval_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (CLIError, OSError, subprocess.SubprocessError) as exc:
        print(f"PolicyLens error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
