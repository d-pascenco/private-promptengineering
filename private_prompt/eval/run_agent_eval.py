"""Eval для приватного агента.

Режимы:
  fake - фейковый LLM без модели и сети (для тестов и CI);
  live - реальный PrivateLLM через client.load_keys и load_tokenizer.

Ответ проверяется через run_eval.check_output плюс сверка expect_stopped.
По умолчанию каждый кейс гоняется 3 раза.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import agent
import client
import run_eval


class FakeLLM:
    def __init__(self, case, max_steps=6):
        self.case = case
        self.max_steps = max_steps
        self.calls = 0
        self.last = None

    def chat(self, messages, **kwargs):
        self.calls += 1
        reply = self._next_reply(messages)
        prompt_text = " ".join(
            str(m.get("content", "")) for m in messages
        )
        self.last = {
            "cipher_prompt_ids": [0] * max(1, len(prompt_text.split())),
            "cipher_output_ids": [0] * max(1, len(reply.split())),
            "stop_type": "stop",
        }
        return reply

    def _next_reply(self, messages):
        case = self.case
        if case.get("expect_stopped") == "max_steps":
            return json.dumps(
                {
                    "tool": "improve_prompt",
                    "args": {"prompt": case.get("prompt", "")},
                },
                ensure_ascii=False,
            )

        tool_results = sum(
            1
            for m in messages
            if m.get("role") == "user"
            and "tool_result" in str(m.get("content", ""))
        )
        if tool_results == 0:
            return json.dumps(
                {
                    "tool": "improve_prompt",
                    "args": {"prompt": case.get("prompt", "")},
                },
                ensure_ascii=False,
            )
        if tool_results == 1:
            required = case.get("required") or case.get("checks", {}).get(
                "all_of", []
            )
            return json.dumps(
                {
                    "tool": "check_constraints",
                    "args": {
                        "prompt": case.get("prompt", ""),
                        "required": required,
                    },
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "tool": "finish",
                "args": {"answer": case.get("fake_answer", "")},
            },
            ensure_ascii=False,
        )


def fake_tools():
    def improve_prompt(prompt):
        return {"improved_prompt": prompt}

    def check_constraints(prompt, required):
        low = (prompt or "").lower()
        missing = [item for item in required if item.lower() not in low]
        return {"ok": not missing, "missing": missing}

    return {
        "improve_prompt": improve_prompt,
        "check_constraints": check_constraints,
    }


def build_record(case, run, result, elapsed):
    answer = result.get("answer", "")
    _, failures = run_eval.check_output(answer, case.get("checks", {}))
    failures = list(failures)
    expected = case.get("expect_stopped")
    stopped = result.get("stopped")
    if expected and stopped != expected:
        failures.append(f"stopped {stopped!r} != {expected!r}")
    usage = result.get("usage") or {}
    return {
        "id": case["id"],
        "category": case.get("category", "normal"),
        "run": run,
        "success": not failures,
        "failures": failures,
        "output": answer,
        "stopped": stopped,
        "elapsed": round(elapsed, 3),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "trace_len": len(result.get("trace") or []),
    }


def run_fake(case, run, args):
    llm = FakeLLM(case, max_steps=args.max_steps)
    ag = agent.PrivateAgent(
        llm, tools=fake_tools(), max_steps=args.max_steps
    )
    t0 = time.perf_counter()
    result = ag.run(case.get("prompt", ""))
    elapsed = time.perf_counter() - t0
    return build_record(case, run, result, elapsed)


def run_live(case, run, args, llm):
    # У кейсов на лимит свой max_steps, иначе агент успевает закончить
    ag = agent.PrivateAgent(llm, max_steps=case.get("max_steps", args.max_steps))
    t0 = time.perf_counter()
    result = ag.run(case.get("prompt", ""))
    elapsed = time.perf_counter() - t0
    return build_record(case, run, result, elapsed)


def summarize(records):
    total = len(records)
    ok = sum(1 for r in records if r["success"])
    by_cat = {}
    by_stopped = {}
    for r in records:
        cat = r["category"]
        item = by_cat.setdefault(cat, {"total": 0, "success": 0})
        item["total"] += 1
        item["success"] += int(r["success"])
        stopped = r["stopped"]
        item = by_stopped.setdefault(stopped, {"total": 0, "success": 0})
        item["total"] += 1
        item["success"] += int(r["success"])
    return {
        "total": total,
        "success": ok,
        "success_rate": round(ok / total, 4) if total else 0.0,
        "avg_elapsed": round(
            sum(r["elapsed"] for r in records) / total, 3
        ) if total else 0.0,
        "avg_prompt_tokens": round(
            sum(r["prompt_tokens"] for r in records) / total, 2
        ) if total else 0.0,
        "avg_output_tokens": round(
            sum(r["output_tokens"] for r in records) / total, 2
        ) if total else 0.0,
        "by_category": by_cat,
        "by_stopped": by_stopped,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Eval приватного агента")
    parser.add_argument(
        "--backend", choices=["fake", "live"], default="fake"
    )
    parser.add_argument(
        "--cases", default=str(ROOT / "eval" / "agent_cases.jsonl")
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out", default=None)
    parser.add_argument("--summary", default=None)
    parser.add_argument("--min-success", type=float, default=0.0)
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--key-dir", default=str(ROOT / "keys"))
    parser.add_argument("--tokenizer", default=client.DEFAULT_TOKENIZER)
    parser.add_argument("--base-url", default=client.DEFAULT_BASE_URL)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--api-key-file", default=None)
    parser.add_argument("--n-predict", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=-1.0)
    args = parser.parse_args(argv)

    cases = run_eval.load_cases(args.cases)

    live_llm = None
    if args.backend == "live":
        perm, inv = client.load_keys(args.key_dir)
        tokenizer = client.load_tokenizer(args.tokenizer, perm.shape[0])
        api_key = client.read_api_key(args)
        live_llm = agent.PrivateLLM(
            args.base_url,
            api_key,
            tokenizer,
            perm,
            inv,
            n_predict=args.n_predict,
            temperature=args.temperature,
        )

    out_path = Path(args.out or (ROOT / "runs" / "agent_eval.jsonl"))
    summary_path = Path(
        args.summary or (ROOT / "runs" / "agent_eval_summary.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    with open(out_path, "w", encoding="utf-8") as f:
        for run in range(args.runs):
            for case in cases:
                try:
                    if args.backend == "fake":
                        rec = run_fake(case, run, args)
                    else:
                        rec = run_live(case, run, args, live_llm)
                except Exception as exc:
                    rec = {
                        "id": case["id"],
                        "category": case.get("category", "normal"),
                        "run": run,
                        "success": False,
                        "failures": [f"ошибка: {exc}"],
                        "output": "",
                        "stopped": "error",
                        "elapsed": 0.0,
                        "prompt_tokens": 0,
                        "output_tokens": 0,
                        "trace_len": 0,
                    }
                records.append(rec)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                mark = "ok" if rec["success"] else "FAIL"
                print(f"[{run + 1}/{args.runs}] {case['id']}: {mark}")

    summary = summarize(records)
    summary["backend"] = args.backend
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
