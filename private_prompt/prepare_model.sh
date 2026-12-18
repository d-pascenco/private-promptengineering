#!/usr/bin/env bash
# Скачать исходный GGUF и сделать permuted.gguf.
# Запускать из private_prompt/.
set -euo pipefail

REPO="${REPO:-huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated-MTP-GGUF}"
FILE="${FILE:-Huihui-Qwen3.6-35B-A3B-abliterated-ggml-model-Q6_K.gguf}"
MODELS_DIR="${MODELS_DIR:-models}"
OUT="${OUT:-permuted.gguf}"

mkdir -p "$MODELS_DIR" keys

if [ ! -f "$MODELS_DIR/$FILE" ]; then
  if command -v hf >/dev/null 2>&1; then
    hf download "$REPO" "$FILE" --local-dir "$MODELS_DIR"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$REPO" "$FILE" --local-dir "$MODELS_DIR"
  else
    URL="https://huggingface.co/$REPO/resolve/main/$FILE"
    if [ -n "${HF_TOKEN:-}" ]; then
      curl -fL --retry 3 -H "Authorization: Bearer $HF_TOKEN" \
        -o "$MODELS_DIR/$FILE" "$URL"
    else
      curl -fL --retry 3 -o "$MODELS_DIR/$FILE" "$URL"
    fi
  fi
fi

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
fi
"$PY" permute_gguf.py "$MODELS_DIR/$FILE" "$OUT" --key-dir keys
