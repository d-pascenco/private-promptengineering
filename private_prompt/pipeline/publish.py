import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.common import read_json, write_json_atomic


def run_publish(out_dir, version="0.1.0", model_version="unknown"):
    out_dir = Path(out_dir)
    validate_path = out_dir / "validate.json"
    if not validate_path.exists():
        raise FileNotFoundError(f"нет {validate_path}")
    gate = read_json(validate_path)
    if not gate.get("passed"):
        return {
            "published": False,
            "reasons": gate.get("reasons", []),
        }

    prepare_path = out_dir / "prepare.json"
    prepare = read_json(prepare_path) if prepare_path.exists() else {}
    baseline_path = out_dir / "eval_baseline_summary.json"
    baseline = read_json(baseline_path) if baseline_path.exists() else {}
    candidate = read_json(out_dir / "eval_cipher_summary.json")

    identity = {
        "version": version,
        "model_version": model_version,
        "dataset_sha256": prepare.get("dataset_sha256"),
        "baseline": baseline.get("success_rate"),
        "candidate": candidate.get("success_rate"),
        "min_success": gate.get("min_success"),
    }
    run_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]

    artifact = {
        "published": True,
        "run_id": run_id,
        "version": version,
        "model_version": model_version,
        "dataset_sha256": prepare.get("dataset_sha256"),
        "baseline_success_rate": baseline.get("success_rate"),
        "candidate_success_rate": candidate.get("success_rate"),
        "min_success": gate.get("min_success"),
    }
    write_json_atomic(out_dir / "published.json", artifact)
    return artifact


def main(argv=None):
    parser = argparse.ArgumentParser(description="publish: выпуск версии")
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts"))
    parser.add_argument("--version", default="0.1.0")
    parser.add_argument("--model-version", default="unknown")
    args = parser.parse_args(argv)
    result = run_publish(
        args.out_dir, version=args.version, model_version=args.model_version
    )
    print(result)
    return 0 if result.get("published") else 1


if __name__ == "__main__":
    sys.exit(main())
