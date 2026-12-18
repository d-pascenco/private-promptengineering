#!/usr/bin/env bash
# Собирает Pulse-модуль llama -> pulse/llama-module.json (загружается в панель: Модули -> импорт JSON).
# Go на хосте не нужен: сборка идёт в контейнере golang. Перед упаковкой прогоняем go test на фейковом llama-server.
set -euo pipefail
cd "$(dirname "$0")"
VERSION=${1:-1.0.0}
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -e CGO_ENABLED=0 -v "$PWD/llama-module:/src" -w /src golang:1.25 \
  sh -c 'go vet ./... && go test ./... && go build -trimpath -ldflags="-s -w" -o llama-module .'
python3 - "$VERSION" <<'PY'
import base64, hashlib, json, sys
b = open("llama-module/llama-module", "rb").read()
col = lambda k, l, u=None: {"key": k, "label": l, **({"unit": u} if u else {})}
pkg = {
  "schemaVersion": 1, "protocol": 1, "id": "llama", "version": sys.argv[1], "name": "llama-server",
  "author": "spot-llm", "description": "Слоты, очередь и скорость llama-server (/health, /metrics, /slots)",
  "permissions": ["HTTP GET к llama-server (endpoint)", "Чтение файла ключа API (key_file)", "Запись состояния в /tmp"],
  "fields": [
    {"key": "endpoint", "label": "llama-server URL", "type": "text", "default": "http://llm.default.svc:8080"},
    {"key": "key_file", "label": "Файл с ключом API", "type": "text", "default": "/etc/llm-key/key"}],
  "views": [
    {"kind": "cards", "title": "Модель", "key": "llm", "columns": [col("status", "Статус"), col("busy", "Слоты заняты"),
      col("slots", "Слотов"), col("queue", "Очередь"), col("gen_tps", "Генерация", "tok/s"),
      col("prompt_tps", "Префилл", "tok/s"), col("mtp_accept", "MTP принято")]},
    {"kind": "chart", "title": "Скорость", "key": "speed", "columns": [col("generation", "Генерация", "tok/s"), col("prompt", "Префилл", "tok/s")]},
    {"kind": "chart", "title": "Нагрузка", "key": "load", "columns": [col("busy", "Слоты заняты"), col("queue", "Очередь")]},
    {"kind": "table", "title": "Слоты", "key": "slots", "columns": [col("slot", "Слот"), col("state", "Состояние"),
      col("prompt", "Промпт", "tok"), col("decoded", "Сгенерировано", "tok"), col("ctx", "Контекст", "tok")]}],
  "binaries": {"linux-amd64": {"sha256": hashlib.sha256(b).hexdigest(), "content": base64.b64encode(b).decode()}},
}
json.dump(pkg, open("llama-module.json", "w"), ensure_ascii=False, indent=1)
print("llama-module.json", sys.argv[1], pkg["binaries"]["linux-amd64"]["sha256"][:12], len(b) // 1024, "KiB")
PY
rm -f llama-module/llama-module
