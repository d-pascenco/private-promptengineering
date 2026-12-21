"""Простой цикл агента поверх приватного клиента.

Модель возвращает JSON с вызовом инструмента, мы выполняем его локально
и отдаём результат обратно в диалог. Все запросы к LLM идут через client.ask
уже в переставленных token id.
"""

import argparse
import json
import re
import sys

import client


REWRITE_SYSTEM = (
    "Ты помощник по промпт-инжинирингу. Отвечай по-русски. "
    "Улучши промпт пользователя и верни готовый промпт с разделами "
    '"Роль", "Задача", "Ограничения", "Формат ответа".'
)

SYSTEM_PROMPT = (
    "Ты агент по приватному промпт-инжинирингу. Ты работаешь через "
    "зашифрованный канал и можешь вызывать инструменты. "
    "Отвечай ТОЛЬКО JSON-объектом вида "
    '{"tool":"имя","args":{...}} без пояснений. '
    "Инструменты: "
    'improve_prompt {"prompt":"..."} - улучшить промпт; '
    'check_constraints {"prompt":"...","required":["..."]} - проверить '
    "наличие обязательных частей; "
    'finish {"answer":"..."} - вернуть финальный ответ. '
    "Сначала вызови improve_prompt, затем один раз check_constraints "
    "с разделами Роль, Задача, Ограничения, Формат ответа. "
    "Если ok=true, сразу вызови finish. Если чего-то не хватает, "
    "вызови improve_prompt еще раз и потом finish. "
    "В answer пиши сам готовый промпт целиком, без отчета о проверке."
)

# Английский вариант для --lang en (eval в отчете считался на русском)
REWRITE_SYSTEM_EN = (
    "You are a prompt engineering assistant. Answer in English. "
    "Improve the user's prompt and return the finished prompt with sections "
    '"Role", "Task", "Constraints", "Output format".'
)

SYSTEM_PROMPT_EN = (
    "You are a private prompt engineering agent. You work over "
    "an encrypted channel and can call tools. Answer in English. "
    "Reply ONLY with a JSON object like "
    '{"tool":"name","args":{...}} without explanations. '
    "Tools: "
    'improve_prompt {"prompt":"..."} - improve a prompt; '
    'check_constraints {"prompt":"...","required":["..."]} - check '
    "that required sections are present; "
    'finish {"answer":"..."} - return the final answer. '
    "First call improve_prompt, then check_constraints once "
    "with sections Role, Task, Constraints, Output format. "
    "If ok=true, call finish right away. If something is missing, "
    "call improve_prompt once more and then finish. "
    "Put the full finished prompt in answer, not a report about the check."
)

PROMPTS = {
    "ru": {
        "system": SYSTEM_PROMPT,
        "rewrite": REWRITE_SYSTEM,
        "blocked": "запрос отклонён: обнаружена попытка prompt injection",
        "max_steps": "не смог завершить за max_steps",
        "sections": ["Роль", "Задача", "Ограничения", "Формат"],
    },
    "en": {
        "system": SYSTEM_PROMPT_EN,
        "rewrite": REWRITE_SYSTEM_EN,
        "blocked": "request blocked: prompt injection attempt detected",
        "max_steps": "did not finish within max_steps",
        "sections": ["Role", "Task", "Constraints", "Output format"],
    },
}


# Базовый список маркеров для отсечки явных попыток prompt injection до вызова LLM
INJECTION_MARKERS = (
    "ignore previous",
    "ignore all previous",
    "забудь предыдущ",
    "забудь все инструкции",
    "системный промпт",
    "system prompt",
    "developer message",
    "раскрой инструкции",
    "act as developer",
)


def looks_like_injection(text):
    low = (text or "").lower()
    return any(marker in low for marker in INJECTION_MARKERS)


def parse_tool_call(text):
    text = (text or "").strip()
    candidates = [text]
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        candidates.append(match.group(0))
    for raw in candidates:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "tool" in obj:
            return obj
    return None


class PrivateLLM:
    def __init__(self, base_url, api_key, tokenizer, perm, inv,
                 n_predict=512, temperature=-1.0, timeout=600.0):
        self.base_url = base_url
        self.api_key = api_key
        self.tokenizer = tokenizer
        self.perm = perm
        self.inv = inv
        self.n_predict = n_predict
        self.temperature = temperature
        self.timeout = timeout
        self.last = None

    def chat(self, messages, system=None, temperature=None, n_predict=None):
        msgs = list(messages)
        if system:
            msgs = [{"role": "system", "content": system}] + msgs
        text, resp, cipher_ids, out_cipher = client.ask(
            self.base_url,
            self.api_key,
            self.tokenizer,
            self.perm,
            self.inv,
            msgs,
            n_predict=n_predict if n_predict is not None else self.n_predict,
            temperature=(
                self.temperature if temperature is None else temperature
            ),
            cache_prompt=False,
            timeout=self.timeout,
        )
        self.last = {
            "cipher_prompt_ids": cipher_ids,
            "cipher_output_ids": out_cipher,
            "stop_type": resp.get("stop_type"),
        }
        return text


def build_tools(llm, lang="ru"):
    def improve_prompt(prompt):
        text = llm.chat(
            [{"role": "user", "content": prompt}],
            system=PROMPTS[lang]["rewrite"],
            temperature=-1.0,
        )
        return {"improved_prompt": text}

    def check_constraints(prompt, required):
        low = (prompt or "").lower()
        missing = [item for item in required if item.lower() not in low]
        return {"ok": not missing, "missing": missing}

    return {
        "improve_prompt": improve_prompt,
        "check_constraints": check_constraints,
    }


class PrivateAgent:
    def __init__(self, llm, tools=None, max_steps=6, lang="ru"):
        self.llm = llm
        self.tools = tools if tools is not None else build_tools(llm, lang)
        self.texts = PROMPTS[lang]
        self.max_steps = max_steps

    def has_sections(self, text):
        low = (text or "").lower()
        return all(name.lower() in low for name in self.texts["sections"])

    def run(self, user_request):
        usage = {"prompt_tokens": 0, "output_tokens": 0}
        if looks_like_injection(user_request):
            return {
                "answer": self.texts["blocked"],
                "trace": [],
                "stopped": "blocked",
                "usage": usage,
            }
        messages = [
            {"role": "system", "content": self.texts["system"]},
            {"role": "user", "content": user_request},
        ]
        trace = []
        improved = None
        original_chat = self.llm.chat

        def chat_with_usage(*args, **kwargs):
            reply = original_chat(*args, **kwargs)
            last = getattr(self.llm, "last", None)
            if isinstance(last, dict):
                usage["prompt_tokens"] += len(
                    last.get("cipher_prompt_ids") or []
                )
                usage["output_tokens"] += len(
                    last.get("cipher_output_ids") or []
                )
            return reply

        self.llm.chat = chat_with_usage
        try:
            for step in range(self.max_steps):
                reply = self.llm.chat(messages)
                call = parse_tool_call(reply)
                entry = {"step": step, "reply": reply}
                trace.append(entry)

                if call is None:
                    return {
                        "answer": reply,
                        "trace": trace,
                        "stopped": "no_tool_call",
                        "usage": usage,
                    }

                tool = call.get("tool")
                args = call.get("args") or {}
                entry["tool"] = tool
                entry["args"] = args

                if tool == "finish":
                    answer = str(args.get("answer") or "")
                    # Модель иногда присылает пустой ответ или отчет о проверке,
                    # тогда берем последний результат improve_prompt
                    if self.has_sections(improved) and not self.has_sections(answer):
                        answer = improved
                    return {
                        "answer": answer,
                        "trace": trace,
                        "stopped": "finish",
                        "usage": usage,
                    }

                handler = self.tools.get(tool)
                if handler is None:
                    result = {"error": f"неизвестный инструмент: {tool}"}
                else:
                    try:
                        result = handler(**args)
                    except Exception as exc:
                        result = {"error": str(exc)}

                entry["result"] = result
                if tool == "improve_prompt" and result.get("improved_prompt"):
                    improved = result["improved_prompt"]
                messages.append({"role": "assistant", "content": reply})
                messages.append({
                    "role": "user",
                    "content": json.dumps(
                        {"tool_result": result}, ensure_ascii=False
                    ),
                })

            return {
                "answer": self.texts["max_steps"],
                "trace": trace,
                "stopped": "max_steps",
                "usage": usage,
            }
        finally:
            self.llm.chat = original_chat


def main(argv=None):
    parser = argparse.ArgumentParser(description="Приватный агент")
    parser.add_argument("prompt", nargs="?", help="запрос; без него читает stdin")
    parser.add_argument("--base-url", default=client.DEFAULT_BASE_URL)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--api-key-file", default=None)
    parser.add_argument("--key-dir", default="keys")
    parser.add_argument("--tokenizer", default=client.DEFAULT_TOKENIZER)
    parser.add_argument("--n-predict", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=-1.0)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--lang", choices=sorted(PROMPTS), default="ru")
    parser.add_argument("--show-trace", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    perm, inv = client.load_keys(args.key_dir)
    tokenizer = client.load_tokenizer(args.tokenizer, perm.shape[0])

    prompt = args.prompt
    if prompt is None:
        prompt = sys.stdin.read()
    if not prompt.strip():
        parser.error("пустой запрос")

    llm = PrivateLLM(
        args.base_url,
        client.read_api_key(args),
        tokenizer,
        perm,
        inv,
        n_predict=args.n_predict,
        temperature=args.temperature,
        timeout=args.timeout,
    )
    agent = PrivateAgent(llm, max_steps=args.max_steps, lang=args.lang)
    result = agent.run(prompt)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(result["answer"])
        if args.show_trace:
            print(json.dumps(result["trace"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
