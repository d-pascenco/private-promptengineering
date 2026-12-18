import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.run_pipeline import run_pipeline


def write_cases(path, n=20):
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            f.write(
                json.dumps(
                    {
                        "id": f"case_{i:02d}",
                        "category": "normal",
                        "prompt": f"промпт {i}",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def write_records(path, n=20, successes=16):
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            f.write(
                json.dumps(
                    {
                        "id": f"case_{i:02d}",
                        "category": "normal",
                        "success": i < successes,
                        "failures": [],
                        "output": "ok",
                        "prompt_tokens": 10,
                        "output_tokens": 5,
                        "elapsed": 0.1,
                        "stop_type": "eos",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def test_pipeline_publishes_when_gate_passes(tmp_path):
    cases = tmp_path / "cases.jsonl"
    baseline = tmp_path / "baseline.jsonl"
    cipher = tmp_path / "cipher.jsonl"
    out_dir = tmp_path / "artifacts"
    write_cases(cases)
    write_records(baseline, successes=16)
    write_records(cipher, successes=18)

    result = run_pipeline(
        cases,
        out_dir,
        records_baseline=baseline,
        records_cipher=cipher,
        min_success=0.8,
        version="v1",
        model_version="model-v1",
    )

    assert result["validate"]["passed"] is True
    assert result["publish"]["published"] is True
    published = json.loads((out_dir / "published.json").read_text())
    assert published["version"] == "v1"
    assert published["model_version"] == "model-v1"
    assert published["candidate_success_rate"] == 0.9
    assert published["baseline_success_rate"] == 0.8
    assert published["run_id"]


def test_pipeline_blocks_and_does_not_publish(tmp_path):
    cases = tmp_path / "cases.jsonl"
    baseline = tmp_path / "baseline.jsonl"
    cipher = tmp_path / "cipher.jsonl"
    out_dir = tmp_path / "artifacts"
    write_cases(cases)
    write_records(baseline, successes=16)
    write_records(cipher, successes=10)

    result = run_pipeline(
        cases,
        out_dir,
        records_baseline=baseline,
        records_cipher=cipher,
        min_success=0.8,
    )

    assert result["validate"]["passed"] is False
    assert result["publish"]["published"] is False
    assert not (out_dir / "published.json").exists()
    assert result["validate"]["reasons"]


def test_pipeline_is_idempotent(tmp_path):
    cases = tmp_path / "cases.jsonl"
    baseline = tmp_path / "baseline.jsonl"
    cipher = tmp_path / "cipher.jsonl"
    out_dir = tmp_path / "artifacts"
    write_cases(cases)
    write_records(baseline, successes=16)
    write_records(cipher, successes=18)

    first = run_pipeline(
        cases,
        out_dir,
        records_baseline=baseline,
        records_cipher=cipher,
        min_success=0.8,
        version="v1",
        model_version="model-v1",
    )
    published_first = (out_dir / "published.json").read_text()
    second = run_pipeline(
        cases,
        out_dir,
        records_baseline=baseline,
        records_cipher=cipher,
        min_success=0.8,
        version="v1",
        model_version="model-v1",
    )
    published_second = (out_dir / "published.json").read_text()

    assert first["publish"]["run_id"] == second["publish"]["run_id"]
    assert published_first == published_second
