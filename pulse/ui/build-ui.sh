#!/usr/bin/env bash
# Веб-интерфейс Pulse с моим патчем (модули на "Обзоре") -> pulse/ui/out. Сервер Pulse - официальный бинарник,
# он подхватывает этот каталог через -static (k8s/pulse.yaml монтирует его с хоста). Node локально не нужен, всё в docker.
# При смене версии Pulse нужно поменять TAG тут и в k8s/pulse.yaml и проверить, что патч накладывается.
set -euo pipefail
cd "$(dirname "$0")"
TAG=v0.7.2
src=$(mktemp -d)
trap 'rm -rf "$src"' EXIT
git clone -q --depth 1 --branch "$TAG" https://github.com/HubbaBubbaPrepod/pulse-monitor "$src"
git -C "$src" apply "$PWD/overview-modules.patch"
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -e NEXT_TELEMETRY_DISABLED=1 -v "$src:/src" -w /src node:22 \
  sh -c 'npm ci --no-audit --no-fund --loglevel=error && npm run build'
rm -rf out && cp -r "$src/out" out
echo "готово: pulse/ui/out ($TAG + overview-modules.patch); применить: gpu apply"
