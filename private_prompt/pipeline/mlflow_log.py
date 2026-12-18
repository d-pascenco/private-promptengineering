"""Логирование двух runs (baseline/cipher) и Registry в MLflow.

Запускать после pipeline/run_pipeline.py:
  python pipeline/mlflow_log.py --out-dir artifacts --model-name private_prompt
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.common import read_json


def _log_run(mlflow, out_dir, mode, run_name, model_version, dataset_sha256):
    summary_path = out_dir / f"eval_{mode}_summary.json"
    records_path = out_dir / f"eval_{mode}.jsonl"
    summary = read_json(summary_path)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(
            {
                "mode": mode,
                "model_version": model_version,
                "dataset_sha256": dataset_sha256 or "",
                "runs": summary.get("runs", 0),
                "cases": summary.get("cases", 0),
            }
        )
        mlflow.log_metrics(
            {
                "success_rate": float(summary.get("success_rate", 0.0)),
                "avg_prompt_tokens": float(
                    summary.get("avg_prompt_tokens", 0.0)
                ),
                "avg_output_tokens": float(
                    summary.get("avg_output_tokens", 0.0)
                ),
                "avg_elapsed": float(summary.get("avg_elapsed", 0.0)),
            }
        )
        mlflow.set_tags(
            {
                "mode": mode,
                "model_version": model_version,
                "dataset_sha256": dataset_sha256 or "",
            }
        )
        mlflow.log_artifact(str(summary_path), artifact_path="eval")
        if records_path.exists():
            mlflow.log_artifact(str(records_path), artifact_path="eval")
        return run.info.run_id


def log_to_mlflow(out_dir, experiment, model_name, version, model_version):
    try:
        import mlflow
    except ImportError as exc:
        raise SystemExit(
            "нет mlflow: pip install -r requirements-mlflow.txt"
        ) from exc

    out_dir = Path(out_dir)
    prepare = read_json(out_dir / "prepare.json")
    dataset_sha256 = prepare.get("dataset_sha256")
    mlflow.set_experiment(experiment)

    baseline_run = _log_run(
        mlflow,
        out_dir,
        "baseline",
        f"{version}-baseline",
        model_version,
        dataset_sha256,
    )
    cipher_run = _log_run(
        mlflow,
        out_dir,
        "cipher",
        f"{version}-cipher",
        model_version,
        dataset_sha256,
    )

    model_dir = out_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.json").write_text(
        json.dumps(
            {
                "version": version,
                "model_version": model_version,
                "mode": "cipher",
                "dataset_sha256": dataset_sha256,
                "cipher_run_id": cipher_run,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    with mlflow.start_run(run_name=f"{version}-registry") as run:
        mlflow.log_artifact(str(model_dir), artifact_path="model")
        run_id = run.info.run_id

    model_uri = f"runs:/{run_id}/model"
    try:
        registered = mlflow.register_model(model_uri, model_name)
        model_version = registered.version
    except Exception:
        # В MLflow 3 register_model ждёт logged model, а не обычный артефакт, поэтому регистрирую напрямую через клиент
        from mlflow.tracking import MlflowClient

        registered = MlflowClient().create_model_version(
            name=model_name, source=model_uri, run_id=run_id
        )
        model_version = registered.version
    return {
        "experiment": experiment,
        "baseline_run_id": baseline_run,
        "cipher_run_id": cipher_run,
        "registry_run_id": run_id,
        "model_name": model_name,
        "model_version": model_version,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="MLflow runs и Registry")
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts"))
    parser.add_argument("--experiment", default="private_prompt")
    parser.add_argument("--model-name", default="private_prompt")
    parser.add_argument("--version", default="0.1.0")
    parser.add_argument("--model-version", default="unknown")
    args = parser.parse_args(argv)
    result = log_to_mlflow(
        args.out_dir,
        args.experiment,
        args.model_name,
        args.version,
        args.model_version,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
