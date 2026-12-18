import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.common import read_json, write_json_atomic


def run_validate(out_dir, min_success=0.8, tolerance=0.0):
    out_dir = Path(out_dir)
    baseline_path = out_dir / "eval_baseline_summary.json"
    cipher_path = out_dir / "eval_cipher_summary.json"
    if not cipher_path.exists():
        raise FileNotFoundError(f"нет {cipher_path}")
    candidate = read_json(cipher_path)
    baseline = read_json(baseline_path) if baseline_path.exists() else None

    reasons = []
    candidate_rate = float(candidate.get("success_rate", 0.0))
    if candidate_rate < min_success:
        reasons.append(
            f"candidate success_rate {candidate_rate} < {min_success}"
        )

    baseline_rate = None
    if baseline is not None:
        baseline_rate = float(baseline.get("success_rate", 0.0))
        if candidate_rate < baseline_rate - tolerance:
            reasons.append(
                f"candidate {candidate_rate} < baseline {baseline_rate} - {tolerance}"
            )

    result = {
        "passed": not reasons,
        "min_success": min_success,
        "tolerance": tolerance,
        "candidate_success_rate": candidate_rate,
        "baseline_success_rate": baseline_rate,
        "reasons": reasons,
    }
    write_json_atomic(out_dir / "validate.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="validate: quality gate")
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts"))
    parser.add_argument("--min-success", type=float, default=0.8)
    parser.add_argument("--tolerance", type=float, default=0.0)
    args = parser.parse_args(argv)
    result = run_validate(
        args.out_dir, min_success=args.min_success, tolerance=args.tolerance
    )
    print(result)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
