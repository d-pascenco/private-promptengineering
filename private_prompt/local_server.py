"""Локальный HTTP-сервер с таким же /completion, как у llama-server.

Нужен, чтобы проверять перестановку на маленькой GGUF локально без AWS:
принимает массив token id, отдаёт только token id и ничего не декодирует.
"""

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    from llama_cpp import Llama
except ImportError as exc:
    raise SystemExit(
        "нет llama-cpp-python: pip install -r requirements-local.txt"
    ) from exc


def generate_tokens(llm, prompt_ids, n_predict, temperature):
    if temperature is None or temperature <= 0:
        params = {"temp": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0}
    else:
        params = {
            "temp": float(temperature),
            "top_k": 40,
            "top_p": 0.95,
            "min_p": 0.05,
        }

    out = []
    stop_type = "limit"
    for token in llm.generate(
        prompt_ids, repeat_penalty=1.0, reset=True, **params
    ):
        token = int(token)
        if token == llm.token_eos():
            stop_type = "eos"
            break
        out.append(token)
        if len(out) >= n_predict:
            break
    return out, stop_type


def make_handler(llm, api_key=None):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, payload):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self):
            if not api_key:
                return True
            return self.headers.get("Authorization") == f"Bearer {api_key}"

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok"})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/completion":
                self._send(404, {"error": "not found"})
                return
            if not self._authorized():
                self._send(401, {"error": "unauthorized"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                prompt = body.get("prompt")
                if isinstance(prompt, str):
                    prompt_ids = llm.tokenize(prompt.encode("utf-8"), add_bos=True)
                elif isinstance(prompt, list):
                    prompt_ids = [int(x) for x in prompt]
                else:
                    raise ValueError("prompt должен быть строкой или списком id")
                if not prompt_ids:
                    raise ValueError("пустой prompt")
                n_predict = int(body.get("n_predict", 512))
                temperature = float(body.get("temperature", -1.0))
                tokens, stop_type = generate_tokens(
                    llm, prompt_ids, n_predict, temperature
                )
                self._send(200, {"tokens": tokens, "stop_type": stop_type})
            except Exception as exc:
                self._send(400, {"error": str(exc)})

        def log_message(self, fmt, *args):
            return

    return Handler


def make_server(model_path, host="127.0.0.1", port=18080,
                n_ctx=2048, n_gpu_layers=0, api_key=None):
    llm = Llama(
        model_path=model_path,
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        verbose=False,
    )
    server = ThreadingHTTPServer((host, port), make_handler(llm, api_key))
    return server, llm


def main(argv=None):
    parser = argparse.ArgumentParser(description="Локальный /completion на llama.cpp")
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--n-gpu-layers", type=int, default=0)
    parser.add_argument("--api-key", default=None)
    args = parser.parse_args(argv)

    server, llm = make_server(
        args.model,
        host=args.host,
        port=args.port,
        n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers,
        api_key=args.api_key,
    )
    print(f"http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        llm.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
