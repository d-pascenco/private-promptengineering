"""Запуск всего пайплайна: prepare -> evaluate -> validate -> publish."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.prepare import run_prepare
from pipeline.evaluate import run_evaluate
from pipeline.validate import run_validate
from pipeline.publish import run_publish


def run_pipeline(
    cases_path,
    out_dir,
    records_baseline=None,
    records_cipher=None,
    live=False,
    min_success=0.8,
    tolerance=0.0,
    base_url=None,
    base_url_baseline=None,
    base_url_cipher=None,
    api_key_file=None,
    key_dir=None,
    tokenizer=None,
    runs=3,
    n_predict=512,
    temperature=-1.0,
    version="0.1.0",
    model_version="unknown",
):
    prepared = run_prepare(cases_path, out_dir)

    baseline = run_evaluate(
        "baseline",
        out_dir,
        records_path=records_baseline,
        cases_path=cases_path,
        live=live,
        base_url=base_url_baseline or base_url,
        api_key_file=api_key_file,
        key_dir=key_dir,
        tokenizer=tokenizer,
        runs=runs,
        n_predict=n_predict,
        temperature=temperature,
    )
    candidate = run_evaluate(
        "cipher",
        out_dir,
        records_path=records_cipher,
        cases_path=cases_path,
        live=live,
        base_url=base_url_cipher or base_url,
        api_key_file=api_key_file,
        key_dir=key_dir,
        tokenizer=tokenizer,
        runs=runs,
        n_predict=n_predict,
        temperature=temperature,
    )
    gate = run_validate(
        out_dir, min_success=min_success, tolerance=tolerance
    )
    if not gate["passed"]:
        return {
            "prepare": prepared,
            "baseline": baseline,
            "candidate": candidate,
            "validate": gate,
            "publish": {"published": False, "reasons": gate["reasons"]},
        }

    published = run_publish(
        out_dir, version=version, model_version=model_version
    )
    return {
        "prepare": prepared,
        "baseline": baseline,
        "candidate": candidate,
        "validate": gate,
        "publish": published,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="pipeline private_prompt")
    parser.add_argument(
        "--cases", default=str(ROOT / "eval" / "cases.jsonl")
    )
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts"))
    parser.add_argument("--records-baseline", default=None)
    parser.add_argument("--records-cipher", default=None)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--min-success", type=float, default=0.8)
    parser.add_argument("--tolerance", type=float, default=0.0)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--base-url-baseline", default=None)
    parser.add_argument("--base-url-cipher", default=None)
    parser.add_argument("--api-key-file", default=None)
    parser.add_argument("--key-dir", default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--n-predict", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=-1.0)
    parser.add_argument(
        "--version", default=os.environ.get("SERVICE_VERSION", "0.1.0")
    )
    parser.add_argument(
        "--model-version",
        default=os.environ.get("MODEL_VERSION", "unknown"),
    )
    args = parser.parse_args(argv)

    result = run_pipeline(
        args.cases,
        args.out_dir,
        records_baseline=args.records_baseline,
        records_cipher=args.records_cipher,
        live=args.live,
        min_success=args.min_success,
        tolerance=args.tolerance,
        base_url=args.base_url,
        base_url_baseline=args.base_url_baseline,
        base_url_cipher=args.base_url_cipher,
        api_key_file=args.api_key_file,
        key_dir=args.key_dir,
        tokenizer=args.tokenizer,
        runs=args.runs,
        n_predict=args.n_predict,
        temperature=args.temperature,
        version=args.version,
        model_version=args.model_version,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["publish"].get("published") else 1


if __name__ == "__main__":
    sys.exit(main())
