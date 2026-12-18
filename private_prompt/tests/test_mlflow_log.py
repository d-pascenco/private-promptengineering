import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.mlflow_log import log_to_mlflow


class FakeRun:
    def __init__(self, run_id):
        self.info = SimpleNamespace(run_id=run_id)


class FakeStartRun:
    def __init__(self, run):
        self.run = run

    def __enter__(self):
        return self.run

    def __exit__(self, *args):
        return False


class FakeMLflow:
    def __init__(self):
        self.experiment = None
        self.runs = []
        self.params = []
        self.metrics = []
        self.tags = []
        self.artifacts = []
        self.registered = []

    def set_experiment(self, name):
        self.experiment = name

    def start_run(self, run_name=None):
        run = FakeRun(f"run-{len(self.runs) + 1}")
        self.runs.append(run_name)
        return FakeStartRun(run)

    def log_params(self, values):
        self.params.append(values)

    def log_metrics(self, values):
        self.metrics.append(values)

    def set_tags(self, values):
        self.tags.append(values)

    def log_artifact(self, path, artifact_path=None):
        self.artifacts.append((path, artifact_path))

    def register_model(self, uri, name):
        self.registered.append((uri, name))
        return SimpleNamespace(version="1")


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_log_to_mlflow_creates_two_runs_and_registry(tmp_path, monkeypatch):
    out = tmp_path / "artifacts"
    out.mkdir()
    write_json(out / "prepare.json", {"dataset_sha256": "abc"})
    for mode, rate in (("baseline", 0.8), ("cipher", 0.9)):
        write_json(
            out / f"eval_{mode}_summary.json",
            {
                "success_rate": rate,
                "avg_prompt_tokens": 10.0,
                "avg_output_tokens": 5.0,
                "avg_elapsed": 0.1,
                "runs": 3,
                "cases": 20,
            },
        )
        (out / f"eval_{mode}.jsonl").write_text("{}\n", encoding="utf-8")

    fake = FakeMLflow()
    monkeypatch.setitem(sys.modules, "mlflow", fake)

    result = log_to_mlflow(
        out, "exp", "private_prompt", "v1", "model-v1"
    )

    assert fake.experiment == "exp"
    assert len(fake.runs) == 3
    assert fake.runs[:2] == ["v1-baseline", "v1-cipher"]
    assert fake.metrics[0]["success_rate"] == 0.8
    assert fake.metrics[1]["success_rate"] == 0.9
    assert fake.registered == [("runs:/run-3/model", "private_prompt")]
    assert result["baseline_run_id"] == "run-1"
    assert result["cipher_run_id"] == "run-2"
    assert result["model_version"] == "1"
    assert (out / "model" / "model.json").exists()
