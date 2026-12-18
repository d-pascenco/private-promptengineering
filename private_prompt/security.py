"""Три базовые атаки на перестановку токенов (для проверки границ приватности).

weight - восстановление pi сравнением строк token_embd/output с исходным GGUF;
known  - восстановление части словаря по известной паре plaintext/ciphertext;
freq   - простая частотная атака по распределению id.
"""

import argparse
import hashlib
import json
import os
import sys
from collections import Counter

import numpy as np

try:
    import gguf
except ImportError as exc:
    raise SystemExit("нет пакета gguf: pip install -r requirements.txt") from exc


def _tensor_info(path, tensor_name, vocab_size=None):
    reader = gguf.GGUFReader(path)
    if vocab_size is None:
        vocab_size = len(reader.fields["tokenizer.ggml.tokens"].contents())
    for tensor in reader.tensors:
        if tensor.name == tensor_name:
            if tensor.n_bytes % vocab_size:
                raise ValueError(f"{tensor_name}: n_bytes не делится на vocab")
            return {
                "vocab_size": vocab_size,
                "offset": int(tensor.data_offset),
                "n_bytes": int(tensor.n_bytes),
                "row_bytes": int(tensor.n_bytes // vocab_size),
            }
    raise ValueError(f"нет тензора {tensor_name}")


def _row_digests(path, tensor_name, vocab_size=None):
    info = _tensor_info(path, tensor_name, vocab_size)
    with open(path, "rb") as f:
        f.seek(info["offset"])
        data = f.read(info["n_bytes"])
    view = memoryview(data)
    row = info["row_bytes"]
    digests = []
    for i in range(info["vocab_size"]):
        chunk = view[i * row:(i + 1) * row]
        digests.append(hashlib.blake2b(chunk, digest_size=16).digest())
    return digests, info["vocab_size"]


def recover_permutation_from_weights(orig_path, perm_path,
                                     tensor_name="token_embd.weight",
                                     vocab_size=None):
    orig_digests, vocab_size = _row_digests(orig_path, tensor_name, vocab_size)
    perm_digests, _ = _row_digests(perm_path, tensor_name, vocab_size)

    index = {}
    duplicates = 0
    for j, digest in enumerate(orig_digests):
        if digest in index:
            duplicates += 1
        else:
            index[digest] = j

    attack_inv = np.full(vocab_size, -1, dtype=np.int64)
    recovered = 0
    for i, digest in enumerate(perm_digests):
        j = index.get(digest)
        if j is None:
            continue
        attack_inv[i] = j
        recovered += 1
    return attack_inv, recovered, vocab_size, duplicates


def known_plaintext_attack(plain_ids, cipher_ids):
    mapping = {}
    for plain, cipher in zip(plain_ids, cipher_ids):
        mapping[int(cipher)] = int(plain)
    return mapping


def frequency_attack(cipher_ids, ref_ids, top_k=100):
    cipher_counts = Counter(int(x) for x in cipher_ids)
    ref_counts = Counter(int(x) for x in ref_ids)
    cipher_top = [x for x, _ in cipher_counts.most_common(top_k)]
    ref_top = [x for x, _ in ref_counts.most_common(top_k)]
    mapping = {}
    for cipher, ref in zip(cipher_top, ref_top):
        mapping[cipher] = ref
    return mapping


def _load_keys(key_dir):
    inv = np.load(os.path.join(key_dir, "inv_perm.npy"))
    return inv


def cmd_weight(args):
    attack_inv, recovered, total, duplicates = recover_permutation_from_weights(
        args.orig, args.permuted, args.tensor
    )
    result = {
        "tensor": args.tensor,
        "vocab_size": total,
        "recovered": recovered,
        "recovered_fraction": round(recovered / total, 6) if total else 0.0,
        "duplicate_rows_in_orig": duplicates,
    }
    if args.keys:
        true_inv = _load_keys(args.keys)
        known = true_inv >= 0
        correct = int(np.sum(attack_inv[known] == true_inv[known]))
        result["true_inv_accuracy"] = round(correct / int(known.sum()), 6)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_known(args):
    plain = [int(x) for x in args.plain.split(",") if x.strip()]
    cipher = [int(x) for x in args.cipher.split(",") if x.strip()]
    mapping = known_plaintext_attack(plain, cipher)
    print(json.dumps({
        "mapped": len(mapping),
        "mapping": {str(k): v for k, v in mapping.items()},
    }, ensure_ascii=False, indent=2))
    return 0


def cmd_freq(args):
    with open(args.cipher_file, "r", encoding="utf-8") as f:
        cipher = [int(x) for x in f.read().split()]
    with open(args.corpus, "r", encoding="utf-8") as f:
        text = f.read()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    ref = tok.encode(text, add_special_tokens=False)
    mapping = frequency_attack(cipher, ref, top_k=args.top_k)
    result = {"mapped": len(mapping), "top_k": args.top_k}
    if args.keys:
        true_inv = _load_keys(args.keys)
        correct = sum(
            1 for cipher_id, plain_id in mapping.items()
            if 0 <= cipher_id < len(true_inv) and true_inv[cipher_id] == plain_id
        )
        result["top_k_accuracy"] = round(correct / len(mapping), 4) if mapping else 0.0
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Атаки на token permutation")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("weight")
    p.add_argument("--orig", required=True)
    p.add_argument("--permuted", required=True)
    p.add_argument("--tensor", default="token_embd.weight")
    p.add_argument("--keys", default=None)
    p.set_defaults(func=cmd_weight)

    p = sub.add_parser("known")
    p.add_argument("--plain", required=True, help="id через запятую")
    p.add_argument("--cipher", required=True, help="id через запятую")
    p.set_defaults(func=cmd_known)

    p = sub.add_parser("freq")
    p.add_argument("--cipher-file", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--tokenizer", default="Qwen/Qwen3.6-35B-A3B")
    p.add_argument("--top-k", type=int, default=100)
    p.add_argument("--keys", default=None)
    p.set_defaults(func=cmd_freq)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
