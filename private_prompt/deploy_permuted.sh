#!/usr/bin/env bash
# Применить k8s/llm-permuted.yaml: initContainer скачает permuted.gguf по MODEL_URL.
#   MODEL_URL=http://<tailscale-ip>:8000/permuted.gguf ./deploy_permuted.sh
# После этого: cd .. && ./gpu up
# Ограничение: ./gpu apply перезапишет deploy/llm манифестом k8s/llm.yaml (HF-модель).
set -euo pipefail

KUBECONFIG="${KUBECONFIG:-$HOME/.kube/spot-llm.yaml}"
export KUBECONFIG

: "${MODEL_URL:?задай MODEL_URL=http://<tailscale-ip>:8000/permuted.gguf}"
command -v kubectl >/dev/null || { echo "нет kubectl" >&2; exit 1; }

HERE="$(cd "$(dirname "$0")" && pwd)"
MANIFEST="${MANIFEST:-k8s/llm-permuted.yaml}"

kubectl create secret generic model-url \
  --from-literal=url="$MODEL_URL" \
  --dry-run=client -o yaml | kubectl apply -f -

kubectl apply -f "$HERE/$MANIFEST"

echo "применено. Дальше: cd .. && ./gpu up"
echo "напоминание: ./gpu apply перезапишет deploy/llm манифестом k8s/llm.yaml"
