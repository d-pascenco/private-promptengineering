import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.common import (
    load_records,
    read_json,
    summarize_records,
    write_json_atomic,
)


def run_evaluate(
    mode,
    out_dir,
    records_path=None,
    cases_path=None,
    live=False,
    base_url=None,
    api_key_file=None,
    key_dir=None,
    tokenizer=None,
    runs=3,
    n_predict=512,
    temperature=-1.0,
):
    if mode not in ("baseline", "cipher"):
        raise ValueError(f"неизвестный mode: {mode}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_out = out_dir / f"eval_{mode}.jsonl"
    summary_path = out_dir / f"eval_{mode}_summary.json"

    if live:
        cmd = [
            sys.executable,
            str(ROOT / "eval" / "run_eval.py"),
            "--mode",
            mode,
            "--cases",
            str(cases_path or (ROOT / "eval" / "cases.jsonl")),
            "--out",
            str(records_out),
            "--summary",
            str(summary_path),
            "--runs",
            str(runs),
            "--n-predict",
            str(n_predict),
            "--temperature",
            str(temperature),
        ]
        if base_url:
            cmd += ["--base-url", base_url]
        if api_key_file:
            cmd += ["--api-key-file", api_key_file]
        if key_dir:
            cmd += ["--key-dir", key_dir]
        if tokenizer:
            cmd += ["--tokenizer", tokenizer]
        subprocess.run(cmd, check=True)
        return read_json(summary_path)

    if not records_path:
        raise ValueError("нужен --records или --live")
    records_path = Path(records_path)
    records = load_records(records_path)
    summary = summarize_records(records)
    summary["mode"] = mode
    summary["source"] = str(records_path)
    write_json_atomic(summary_path, summary)
    if records_path.resolve() != records_out.resolve():
        shutil.copyfile(records_path, records_out)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="evaluate: сводка eval")
    parser.add_argument("--mode", choices=["baseline", "cipher"], required=True)
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts"))
    parser.add_argument("--records", default=None)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--cases", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-file", default=None)
    parser.add_argument("--key-dir", default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--n-predict", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=-1.0)
    args = parser.parse_args(argv)
    summary = run_evaluate(
        args.mode,
        args.out_dir,
        records_path=args.records,
        cases_path=args.cases,
        live=args.live,
        base_url=args.base_url,
        api_key_file=args.api_key_file,
        key_dir=args.key_dir,
        tokenizer=args.tokenizer,
        runs=args.runs,
        n_predict=args.n_predict,
        temperature=args.temperature,
    )
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
