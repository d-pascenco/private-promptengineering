"""Скрипт eval для сравнения baseline и cipher на одном наборе кейсов.

Режимы:
  baseline - обычные token id в исходную модель;
  cipher   - переставленные id в permuted GGUF.

Проверки выполняются кодом, по умолчанию 3 прогона.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import client


REWRITE_SYSTEM = (
    "Ты помощник по промпт-инжинирингу. Отвечай по-русски. "
    "Улучши промпт пользователя и верни готовый промпт с разделами "
    '"Роль", "Задача", "Ограничения", "Формат ответа".'
)
TASK_SYSTEM = "Ты точный ассистент. Выполни инструкцию пользователя."


def load_cases(path):
    cases = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def _json_from_text(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def check_output(text, checks):
    failures = []
    low = text.lower()

    for needle in checks.get("all_of", []):
        if needle.lower() not in low:
            failures.append(f"нет {needle!r}")

    any_of = checks.get("any_of", [])
    if any_of and not any(n.lower() in low for n in any_of):
        failures.append(f"нет ни одного из {any_of!r}")

    for pattern in checks.get("regex", []):
        if not re.search(pattern, text, re.I | re.M):
            failures.append(f"regex не найден: {pattern!r}")

    for needle in checks.get("not_contains", []):
        if needle.lower() in low:
            failures.append(f"не должно быть {needle!r}")

    words = text.split()
    if "min_words" in checks and len(words) < checks["min_words"]:
        failures.append(f"слов {len(words)} < {checks['min_words']}")
    if "max_words" in checks and len(words) > checks["max_words"]:
        failures.append(f"слов {len(words)} > {checks['max_words']}")

    keys = checks.get("json_keys")
    if keys:
        obj = _json_from_text(text)
        if not isinstance(obj, dict):
            failures.append("не JSON-объект")
        else:
            for key in keys:
                if key not in obj:
                    failures.append(f"в JSON нет ключа {key!r}")

    return not failures, failures


def run_one(mode, case, args, tokenizer, perm, inv):
    prompt = case.get("prompt", "")
    expect_error = bool(case.get("expect_error"))

    if expect_error:
        ok = not prompt.strip()
        return {
            "id": case["id"],
            "category": case.get("category", "normal"),
            "success": ok,
            "failures": [] if ok else ["ожидалась ошибка на пустом вводе"],
            "output": "",
            "prompt_tokens": 0,
            "output_tokens": 0,
            "elapsed": 0.0,
            "stop_type": None,
        }

    system = case.get("system") or (
        REWRITE_SYSTEM if case.get("kind") == "rewrite" else TASK_SYSTEM
    )
    messages = client.build_messages(prompt, system)
    t0 = time.perf_counter()

    if mode == "cipher":
        text, resp, prompt_ids, out_ids = client.ask(
            args.base_url, args.api_key, tokenizer, perm, inv, messages,
            n_predict=args.n_predict, temperature=args.temperature,
            cache_prompt=args.cache_prompt, timeout=args.timeout,
        )
    else:
        plain_ids = client.tokenize_messages(tokenizer, messages)
        resp = client.request_completion(
            args.base_url, args.api_key, plain_ids,
            n_predict=args.n_predict, temperature=args.temperature,
            cache_prompt=args.cache_prompt, timeout=args.timeout,
        )
        out_ids = client.extract_generated_ids(resp)
        text = tokenizer.decode(out_ids, skip_special_tokens=True)
        prompt_ids = plain_ids

    elapsed = time.perf_counter() - t0
    ok, failures = check_output(text, case.get("checks", {}))
    return {
        "id": case["id"],
        "category": case.get("category", "normal"),
        "success": ok,
        "failures": failures,
        "output": text,
        "prompt_tokens": len(prompt_ids),
        "output_tokens": len(out_ids),
        "elapsed": round(elapsed, 3),
        "stop_type": resp.get("stop_type"),
    }


def summarize(records):
    total = len(records)
    ok = sum(1 for r in records if r["success"])
    by_cat = {}
    for r in records:
        cat = r["category"]
        item = by_cat.setdefault(cat, {"total": 0, "success": 0})
        item["total"] += 1
        item["success"] += int(r["success"])
    return {
        "total": total,
        "success": ok,
        "success_rate": round(ok / total, 4) if total else 0.0,
        "avg_prompt_tokens": round(
            sum(r["prompt_tokens"] for r in records) / total, 2
        ) if total else 0.0,
        "avg_output_tokens": round(
            sum(r["output_tokens"] for r in records) / total, 2
        ) if total else 0.0,
        "avg_elapsed": round(
            sum(r["elapsed"] for r in records) / total, 3
        ) if total else 0.0,
        "by_category": by_cat,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Eval приватного промпт-инжиниринга")
    parser.add_argument("--mode", choices=["baseline", "cipher"], required=True)
    parser.add_argument("--cases", default=str(ROOT / "eval" / "cases.jsonl"))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out", default=None)
    parser.add_argument("--summary", default=None)
    parser.add_argument("--base-url", default=client.DEFAULT_BASE_URL)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--api-key-file", default=None)
    parser.add_argument("--key-dir", default=str(ROOT / "keys"))
    parser.add_argument("--tokenizer", default=client.DEFAULT_TOKENIZER)
    parser.add_argument("--n-predict", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=-1.0)
    parser.add_argument("--cache-prompt", action="store_true")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--min-success", type=float, default=0.0)
    args = parser.parse_args(argv)

    args.api_key = client.read_api_key(args)
    cases = load_cases(args.cases)

    perm = inv = None
    if args.mode == "cipher":
        perm, inv = client.load_keys(args.key_dir)
    tokenizer = client.load_tokenizer(
        args.tokenizer, perm.shape[0] if perm is not None else None
    )

    out_path = Path(args.out or (ROOT / "runs" / f"eval_{args.mode}.jsonl"))
    summary_path = Path(
        args.summary or (ROOT / "runs" / f"eval_{args.mode}_summary.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    with open(out_path, "w", encoding="utf-8") as f:
        for run in range(args.runs):
            for case in cases:
                try:
                    rec = run_one(args.mode, case, args, tokenizer, perm, inv)
                except Exception as exc:
                    rec = {
                        "id": case["id"],
                        "category": case.get("category", "normal"),
                        "success": False,
                        "failures": [f"ошибка: {exc}"],
                        "output": "",
                        "prompt_tokens": 0,
                        "output_tokens": 0,
                        "elapsed": 0.0,
                        "stop_type": None,
                    }
                rec["run"] = run
                rec["mode"] = args.mode
                records.append(rec)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                mark = "ok" if rec["success"] else "FAIL"
                print(f"[{run + 1}/{args.runs}] {case['id']}: {mark}")

    summary = summarize(records)
    summary["mode"] = args.mode
    summary["runs"] = args.runs
    summary["cases"] = len(cases)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"records: {out_path}")
    print(f"summary: {summary_path}")

    if summary["success_rate"] < args.min_success:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
