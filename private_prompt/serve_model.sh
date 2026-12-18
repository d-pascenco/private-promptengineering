#!/usr/bin/env bash
# Раздать permuted.gguf с локального хоста по Tailscale для initContainer на ноде.
#   ./serve_model.sh [permuted.gguf]
# Порт и файл можно переопределить: PORT=8000 FILE=permuted.gguf ./serve_model.sh
set -euo pipefail

FILE="${1:-${FILE:-permuted.gguf}}"
PORT="${PORT:-8000}"
[ -f "$FILE" ] || { echo "нет $FILE" >&2; exit 1; }

IP="${TAILSCALE_IP:-$(tailscale ip -4 2>/dev/null | head -1 || true)}"
[ -n "$IP" ] || { echo "нет tailscale ip -4; задай TAILSCALE_IP=..." >&2; exit 1; }

DIR="$(cd "$(dirname "$FILE")" && pwd)"
NAME="$(basename "$FILE")"
SERVE_DIR="$(mktemp -d)"
trap 'rm -rf "$SERVE_DIR"' EXIT
ln -s "$DIR/$NAME" "$SERVE_DIR/$NAME"
echo "URL: http://$IP:$PORT/$NAME"
echo "на ноде: MODEL_URL=http://$IP:$PORT/$NAME"
python3 -m http.server "$PORT" --bind "$IP" --directory "$SERVE_DIR"
