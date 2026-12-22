import json

import pytest

from evals.cli import CLIError, command_init, load_config, validate_benchmark


def test_init_creates_config_and_reusable_benchmark_template(tmp_path):
    from argparse import Namespace

    assert command_init(Namespace(directory=str(tmp_path), name="Help Desk RAG")) == 0
    config_path = tmp_path / "policylens.toml"
    benchmark_dir = tmp_path / "benchmarks" / "default"
    assert config_path.is_file()
    assert (benchmark_dir / "cases.jsonl").is_file()
    assert (benchmark_dir / "evidence.jsonl").is_file()
    config, resolved = load_config(config_path)
    assert resolved == config_path.resolve()
    assert config["project"]["name"] == "help-desk-rag"


def test_init_refuses_to_overwrite_existing_config(tmp_path):
    from argparse import Namespace

    config_path = tmp_path / "policylens.toml"
    config_path.write_text("keep me", encoding="utf-8")
    with pytest.raises(CLIError, match="Refusing to overwrite"):
        command_init(Namespace(directory=str(tmp_path), name="demo"))
    assert config_path.read_text(encoding="utf-8") == "keep me"


def test_validate_benchmark_checks_gold_and_stale_evidence_references(tmp_path):
    (tmp_path / "cases.jsonl").write_text(
        json.dumps(
            {
                "case_id": "case-1",
                "question": "What is the policy?",
                "as_of_date": "2025-01-01",
                "gold_evidence_ids": ["missing"],
                "stale_evidence_ids": [],
            }
        ) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "evidence.jsonl").write_text(
        json.dumps(
            {
                "evidence_id": "ev-1",
                "version_key": "v1",
                "quote": "A policy quote.",
                "section": "Policy",
                "page_number": 1,
            }
        ) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(CLIError, match="unknown evidence IDs"):
        validate_benchmark(tmp_path)


def test_validate_benchmark_accepts_template():
    from evals.cli import TEMPLATE_DIR

    cases, evidence = validate_benchmark(TEMPLATE_DIR)
    assert len(cases) == 3
    assert len(evidence) == 2


def test_command_validate_prints_benchmark_counts(tmp_path, capsys):
    from argparse import Namespace
    from evals.cli import command_validate

    command_init(Namespace(directory=str(tmp_path), name="validate-test"))
    assert command_validate(Namespace(config=str(tmp_path / "policylens.toml"))) == 0
    output = capsys.readouterr().out
    assert "Benchmark validation passed" in output
    assert "Cases:     3" in output


def test_eval_run_uses_existing_generic_runner_and_scores_output(tmp_path, monkeypatch):
    from argparse import Namespace
    from datetime import date

    import evals.cli as cli
    from evals.schemas.rag import Citation, RAGResponse, RetrievedContext

    cli.command_init(Namespace(directory=str(tmp_path), name="external-rag"))
    config_path = tmp_path / "policylens.toml"

    class FakeAdapter:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def query(self, request):
            revision = "2024" if request.as_of_date < date(2025, 1, 1) else "2025"
            if "mobile phone" in request.question.casefold():
                return RAGResponse(
                    answer="I couldn't find sufficient evidence.",
                    metadata={"generation_status": "abstained_no_retrieved_chunks"},
                )
            version_key = f"employee_handbook_{revision}_01_01"
            text = (
                "Full-time employees receive 20 days of paid annual leave each calendar year."
                if revision == "2024"
                else "Full-time employees receive 22 days of paid annual leave each calendar year."
            )
            context_id = f"leave-{revision}"
            return RAGResponse(
                answer=text + " [S1]",
                retrieved_contexts=[
                    RetrievedContext(
                        context_id=context_id,
                        text=text,
                        document_key="employee_handbook",
                        version_key=version_key,
                        revision_date=date(int(revision), 1, 1),
                        page_numbers=[4],
                        section="Annual Leave",
                        rank=1,
                        score=0.95,
                    )
                ],
                citations=[Citation(citation_id="S1", context_id=context_id)],
                metadata={
                    "generation_status": "generated",
                    "timing_ms": {"retrieval": 5.0, "generation": 10.0},
                },
            )

    monkeypatch.setattr(cli, "_make_adapter", lambda *args, **kwargs: FakeAdapter())

    def fake_score(path, top_k):
        score_path = path.with_name(f"{path.stem}_scores.json")
        score_path.write_text('{"case_count": 3}', encoding="utf-8")
        return score_path

    monkeypatch.setattr(cli, "_score_run", fake_score)
    assert cli.command_eval_run(
        Namespace(config=str(config_path), mode=None, top_k=None)
    ) == 0

    output_dir = tmp_path / "evals" / "runs"
    assert len(list(output_dir.glob("*.jsonl"))) == 1
    assert len(list(output_dir.glob("*_scores.json"))) == 1
    result_file = next(output_dir.glob("*.jsonl"))
    assert len(result_file.read_text(encoding="utf-8").splitlines()) == 3
