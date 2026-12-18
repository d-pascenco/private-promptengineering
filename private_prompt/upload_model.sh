#!/usr/bin/env bash
# Загрузить permuted.gguf в приватное хранилище.
#   HF_REPO=user/private-repo ./upload_model.sh
#   S3_BUCKET=my-bucket ./upload_model.sh
set -euo pipefail

FILE="${1:-permuted.gguf}"
[ -f "$FILE" ] || { echo "нет $FILE" >&2; exit 1; }

if [ -n "${HF_REPO:-}" ]; then
  if command -v hf >/dev/null 2>&1; then
    hf repo create "$HF_REPO" --private --exist-ok
    hf upload "$HF_REPO" "$FILE" "$FILE"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli repo create "$HF_REPO" --private --exist-ok
    huggingface-cli upload "$HF_REPO" "$FILE" "$FILE"
  else
    echo "нет hf/huggingface-cli: pip install huggingface_hub" >&2
    exit 1
  fi
  echo "загружено в приватный HF: $HF_REPO/$FILE"
  exit 0
fi

if [ -n "${S3_BUCKET:-}" ]; then
  command -v aws >/dev/null 2>&1 || { echo "нет aws cli" >&2; exit 1; }
  aws s3 cp "$FILE" "s3://$S3_BUCKET/$FILE"
  echo "загружено в s3://$S3_BUCKET/$FILE"
  exit 0
fi

echo "задай HF_REPO=user/private-repo или S3_BUCKET=my-bucket" >&2
exit 1
