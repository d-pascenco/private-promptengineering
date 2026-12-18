import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "pipeline" / "run_pipeline.py"
FIXTURES = ROOT / "tests" / "fixtures"
CASES = ROOT / "eval" / "cases.jsonl"


def run_cli(out_dir, cipher_fixture):
    cmd = [
        sys.executable,
        str(SCRIPT),
        "--cases",
        str(CASES),
        "--out-dir",
        str(out_dir),
        "--records-baseline",
        str(FIXTURES / "eval_baseline.jsonl"),
        "--records-cipher",
        str(cipher_fixture),
        "--min-success",
        "0.8",
        "--tolerance",
        "0.0",
    ]
    return subprocess.run(
        cmd,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )


def test_cli_publishes_when_fixtures_pass(tmp_path):
    out_dir = tmp_path / "out"
    result = run_cli(out_dir, FIXTURES / "eval_cipher.jsonl")

    assert result.returncode == 0, result.stderr
    published_path = out_dir / "published.json"
    assert published_path.exists()
    published = json.loads(published_path.read_text(encoding="utf-8"))
    assert published["published"] is True
    assert published["candidate_success_rate"] == 0.9
    assert published["baseline_success_rate"] == 0.8
    assert published["run_id"]


def test_cli_exits_nonzero_and_does_not_publish_when_blocked(tmp_path):
    out_dir = tmp_path / "blocked"
    result = run_cli(out_dir, FIXTURES / "eval_cipher_blocked.jsonl")

    assert result.returncode == 1, result.stderr
    assert not (out_dir / "published.json").exists()
    payload = json.loads(result.stdout)
    assert payload["publish"]["published"] is False
    assert payload["validate"]["passed"] is False
