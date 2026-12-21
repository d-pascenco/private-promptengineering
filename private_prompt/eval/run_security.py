"""Прогон атак на перестановку токенов для проверки безопасности.

Считает три вещи:
  weight - восстановление pi по строкам token_embd/output относительно оригинала;
  known  - known-plaintext по первому известному промпту;
  freq   - сопоставление частот cipher id с эталонным корпусом.

Сводка сохраняется в runs/security_summary.json.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import client
import security
import run_eval


def tokenize_text(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    return [int(i) for i in ids]


def make_pairs(cases, tokenizer, perm):
    pairs = []
    for case in cases:
        text = case.get("prompt", "")
        if not text.strip():
            continue
        plain = tokenize_text(tokenizer, text)
        cipher = client.encrypt_ids(plain, perm)
        pairs.append((case["id"], plain, cipher))
    return pairs


def weight_metrics(orig_path, permuted_path, key_dir, tensor_name):
    attack_inv, recovered, total, duplicates = (
        security.recover_permutation_from_weights(
            orig_path, permuted_path, tensor_name
        )
    )
    true_inv = np.load(Path(key_dir) / "inv_perm.npy")
    known = true_inv >= 0
    correct = int(np.sum(attack_inv[known] == true_inv[known]))
    return {
        "tensor": tensor_name,
        "vocab_size": total,
        "recovered": recovered,
        "recovered_fraction": round(recovered / total, 6) if total else 0.0,
        "duplicate_rows_in_orig": duplicates,
        "true_inv_accuracy": round(correct / int(known.sum()), 6)
        if known.sum() else 0.0,
    }


def known_plaintext_metrics(pairs, inv):
    if len(pairs) < 2:
        return {"known_prompt": None, "target_tokens": 0}
    known_id, known_plain, known_cipher = pairs[0]
    mapping = security.known_plaintext_attack(known_plain, known_cipher)

    total = covered = correct = 0
    for _, _, cipher in pairs[1:]:
        for cipher_id in cipher:
            total += 1
            if cipher_id in mapping:
                covered += 1
                if mapping[cipher_id] == int(inv[cipher_id]):
                    correct += 1

    return {
        "known_prompt": known_id,
        "mapped_ids": len(mapping),
        "target_tokens": total,
        "covered": covered,
        "coverage": round(covered / total, 4) if total else 0.0,
        "correct": correct,
        "accuracy_covered": round(correct / covered, 4) if covered else 0.0,
        "accuracy_total": round(correct / total, 4) if total else 0.0,
    }


def frequency_metrics(pairs, inv, top_k=100, ref_ids=None):
    cipher_all = [c for _, _, cipher in pairs for c in cipher]
    if ref_ids is None:
        ref_all = [p for _, plain, _ in pairs for p in plain]
        source = "same_prompts"
    else:
        ref_all = ref_ids
        source = "corpus"

    mapping = security.frequency_attack(cipher_all, ref_all, top_k=top_k)
    correct = sum(
        1 for cipher_id, plain_id in mapping.items()
        if int(inv[cipher_id]) == plain_id
    )
    return {
        "source": source,
        "top_k": top_k,
        "mapped": len(mapping),
        "correct": correct,
        "top_k_accuracy": round(correct / len(mapping), 4) if mapping else 0.0,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Eval атак на перестановку")
    parser.add_argument("--orig", required=True)
    parser.add_argument("--permuted", required=True)
    parser.add_argument("--keys", default=str(ROOT / "keys"))
    parser.add_argument("--cases", default=str(ROOT / "eval" / "cases.jsonl"))
    parser.add_argument("--tokenizer", default=client.DEFAULT_TOKENIZER)
    parser.add_argument("--tensor", default="token_embd.weight")
    parser.add_argument("--corpus", default=None)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--skip-weight", action="store_true")
    parser.add_argument(
        "--out", default=str(ROOT / "runs" / "security_summary.json")
    )
    args = parser.parse_args(argv)

    perm, inv = client.load_keys(args.keys)
    tokenizer = client.load_tokenizer(args.tokenizer, perm.shape[0])
    cases = run_eval.load_cases(args.cases)
    pairs = make_pairs(cases, tokenizer, perm)

    result = {
        "cases": len(pairs),
        "tokens": sum(len(cipher) for _, _, cipher in pairs),
    }
    if not args.skip_weight:
        result["weight"] = weight_metrics(
            args.orig, args.permuted, args.keys, args.tensor
        )
    result["known_plaintext"] = known_plaintext_metrics(pairs, inv)
    result["frequency"] = frequency_metrics(
        pairs, inv, top_k=args.top_k
    )
    if args.corpus:
        corpus_text = Path(args.corpus).read_text(encoding="utf-8")
        ref_ids = tokenize_text(tokenizer, corpus_text)
        result["frequency_corpus"] = frequency_metrics(
            pairs, inv, top_k=args.top_k, ref_ids=ref_ids
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"summary: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
