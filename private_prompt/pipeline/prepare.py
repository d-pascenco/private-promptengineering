import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.common import sha256_file, write_json_atomic
import run_eval


def run_prepare(cases_path, out_dir):
    cases_path = Path(cases_path)
    cases = run_eval.load_cases(cases_path)
    nonempty = [c for c in cases if c.get("prompt", "").strip()]
    result = {
        "cases_path": str(cases_path),
        "cases": len(cases),
        "nonempty_cases": len(nonempty),
        "dataset_sha256": sha256_file(cases_path),
    }
    out_path = Path(out_dir) / "prepare.json"
    write_json_atomic(out_path, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="prepare: версия eval-набора")
    parser.add_argument(
        "--cases", default=str(ROOT / "eval" / "cases.jsonl")
    )
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts"))
    args = parser.parse_args(argv)
    result = run_prepare(args.cases, args.out_dir)
    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
