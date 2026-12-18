"""Клиент для llama-server с локальной перестановкой токенов.

Токенизирует текст на локальном хосте, переставляет id, отправляет массив чисел в /completion,
а потом расшифровывает вернувшиеся id и декодирует ответ обратно.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

import numpy as np


DEFAULT_BASE_URL = "http://127.0.0.1:30080"
DEFAULT_TOKENIZER = "Qwen/Qwen3.6-35B-A3B"


def load_keys(key_dir):
    perm = np.load(os.path.join(key_dir, "perm.npy"))
    inv = np.load(os.path.join(key_dir, "inv_perm.npy"))
    if perm.shape != inv.shape:
        raise ValueError("perm.npy и inv_perm.npy разного размера")
    return perm, inv


def encrypt_ids(ids, perm):
    return [int(perm[int(i)]) for i in ids]


def decrypt_ids(ids, inv):
    return [int(inv[int(i)]) for i in ids]


def load_tokenizer(name, vocab_size=None):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit("нет transformers: pip install -r requirements.txt") from exc
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    if vocab_size is not None:
        if len(tok) > vocab_size:
            raise ValueError(
                f"tokenizer: {len(tok)} токенов, а в ключе {vocab_size}"
            )
        if len(tok) < vocab_size:
            # В GGUF есть PAD-токены (token_type != 1), которых нет в HF-токенизаторе.
            # Они не переставляются, но нужны для совпадения размера словаря и decode.
            missing = [f"[PAD{i}]" for i in range(len(tok), vocab_size)]
            tok.add_tokens(missing, special_tokens=False)
            if len(tok) != vocab_size:
                raise ValueError(
                    f"не удалось добить токенизатор до {vocab_size}: {len(tok)}"
                )
    return tok


def build_messages(prompt, system=None):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return messages


def tokenize_messages(tokenizer, messages):
    kwargs = {"tokenize": True, "add_generation_prompt": True}
    try:
        # Qwen3.6 по умолчанию включает reasoning; для eval нужен прямой ответ.
        ids = tokenizer.apply_chat_template(
            messages, enable_thinking=False, **kwargs
        )
    except (TypeError, ValueError):
        ids = tokenizer.apply_chat_template(messages, **kwargs)
    # В transformers 5.x возвращается BatchEncoding/dict с input_ids,
    # а в 4.x обычный список id.
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]
    if not isinstance(ids, list):
        ids = list(ids)
    return [int(i) for i in ids]


def _post_json(url, api_key, body, timeout):
    data = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1000]
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"не достучался до {url}: {exc}") from exc


def extract_generated_ids(resp):
    tokens = resp.get("tokens")
    if tokens:
        return [int(i) for i in tokens]

    probs = resp.get("completion_probabilities")
    if probs:
        out = []
        for item in probs:
            if isinstance(item, dict) and "id" in item:
                out.append(int(item["id"]))
        if out:
            return out

    raise RuntimeError(
        "в ответе нет token id: нужен return_tokens=true или n_probs>0; "
        f"поля ответа: {sorted(resp)}"
    )


def request_completion(base_url, api_key, prompt_ids, n_predict, temperature,
                       cache_prompt, timeout, extra_body=None):
    url = base_url.rstrip("/") + "/completion"
    body = {
        "prompt": prompt_ids,
        "return_tokens": True,
        "n_predict": n_predict,
        "temperature": temperature,
        "cache_prompt": cache_prompt,
        "response_fields": ["tokens", "stop_type", "timings"],
    }
    if extra_body:
        body.update(extra_body)

    try:
        resp = _post_json(url, api_key, body, timeout)
    except RuntimeError as exc:
        # Старые сборки llama-server могут не понимать response_fields
        if "HTTP 400" not in str(exc) and "HTTP 422" not in str(exc):
            raise
        body.pop("response_fields", None)
        resp = _post_json(url, api_key, body, timeout)

    if not resp.get("tokens") and not resp.get("completion_probabilities"):
        # если tokens не вернулись, забираем id из completion_probabilities
        body.pop("response_fields", None)
        body["n_probs"] = 1
        resp = _post_json(url, api_key, body, timeout)

    return resp


def ask(base_url, api_key, tokenizer, perm, inv, messages, n_predict=512,
        temperature=-1.0, cache_prompt=False, timeout=600, extra_body=None):
    plain_ids = tokenize_messages(tokenizer, messages)
    cipher_ids = encrypt_ids(plain_ids, perm)
    resp = request_completion(
        base_url,
        api_key,
        cipher_ids,
        n_predict=n_predict,
        temperature=temperature,
        cache_prompt=cache_prompt,
        timeout=timeout,
        extra_body=extra_body,
    )
    out_cipher = extract_generated_ids(resp)
    out_plain = decrypt_ids(out_cipher, inv)
    text = tokenizer.decode(out_plain, skip_special_tokens=True)
    return text, resp, cipher_ids, out_cipher


def read_api_key(args):
    if args.api_key:
        return args.api_key
    if args.api_key_file:
        with open(args.api_key_file, "r", encoding="utf-8") as f:
            return f.read().strip()
    return os.environ.get("LLM_API_KEY", "")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Приватный клиент для llama-server")
    parser.add_argument("prompt", nargs="?", help="один вопрос; без него читает stdin")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--api-key-file", default=None)
    parser.add_argument("--key-dir", default="keys")
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--system", default=None)
    parser.add_argument("--n-predict", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=-1.0)
    parser.add_argument("--cache-prompt", action="store_true")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--chat", action="store_true", help="интерактивный чат")
    parser.add_argument("--show-cipher", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    perm, inv = load_keys(args.key_dir)
    tokenizer = load_tokenizer(args.tokenizer, perm.shape[0])
    api_key = read_api_key(args)

    if args.chat:
        messages = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
        print("чат: пустая строка - выход", file=sys.stderr)
        while True:
            try:
                line = input("> ")
            except EOFError:
                break
            if not line.strip():
                break
            messages.append({"role": "user", "content": line})
            text, resp, cipher_ids, out_cipher = ask(
                args.base_url, api_key, tokenizer, perm, inv, messages,
                n_predict=args.n_predict, temperature=args.temperature,
                cache_prompt=args.cache_prompt, timeout=args.timeout,
            )
            messages.append({"role": "assistant", "content": text})
            print(text)
            if args.show_cipher:
                print(
                    f"[cipher: prompt={len(cipher_ids)} ids, "
                    f"out={len(out_cipher)} ids, stop={resp.get('stop_type')}]",
                    file=sys.stderr,
                )
        return 0

    prompt = args.prompt
    if prompt is None:
        prompt = sys.stdin.read()
    if not prompt.strip():
        parser.error("пустой промпт")

    messages = build_messages(prompt, args.system)
    text, resp, cipher_ids, out_cipher = ask(
        args.base_url, api_key, tokenizer, perm, inv, messages,
        n_predict=args.n_predict, temperature=args.temperature,
        cache_prompt=args.cache_prompt, timeout=args.timeout,
    )

    if args.json:
        print(json.dumps({
            "text": text,
            "stop_type": resp.get("stop_type"),
            "prompt_cipher_ids": cipher_ids,
            "output_cipher_ids": out_cipher,
            "timings": resp.get("timings"),
        }, ensure_ascii=False))
    else:
        print(text)
        if args.show_cipher:
            print(
                f"[cipher: prompt={len(cipher_ids)} ids, "
                f"out={len(out_cipher)} ids, stop={resp.get('stop_type')}]",
                file=sys.stderr,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
