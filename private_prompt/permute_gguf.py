"""Перестановка id обычных токенов прямо в файле GGUF.

На локальном хосте клиент переставляет id перед отправкой на ноду, а здесь мы
переставляем соответствующие строки в token_embd и output. Спецтокены
оставляем на месте, иначе сломается chat template и EOS.
"""

import argparse
import json
import os
import secrets
import shutil
import sys

import numpy as np

try:
    import gguf
except ImportError as exc:
    raise SystemExit("нет пакета gguf: pip install -r requirements.txt") from exc


TARGET_NAMES = {
    "token_embd.weight",
    "output.weight",
}
TARGET_SUFFIXES = (
    "nextn.embed_tokens.weight",
    "nextn.shared_head_head.weight",
)


def make_permutation(vocab_size, token_types, seed=None):
    types = np.asarray(token_types)
    if types.shape[0] != vocab_size:
        raise ValueError(f"token_type: {types.shape[0]} != vocab {vocab_size}")

    normal = np.flatnonzero(types == 1)
    if normal.size == 0:
        raise ValueError("в token_type нет обычных токенов (type=1)")

    seed = secrets.randbits(64) if seed is None else int(seed)
    rng = np.random.default_rng(seed)
    perm = np.arange(vocab_size, dtype=np.uint32)
    perm[normal] = rng.permutation(normal).astype(np.uint32)

    inv = np.empty_like(perm)
    inv[perm] = np.arange(vocab_size, dtype=np.uint32)
    return perm, inv, seed


def find_target_tensors(reader, vocab_size):
    targets = []
    for tensor in reader.tensors:
        shape = [int(x) for x in tensor.shape]
        if not shape or shape[-1] != vocab_size:
            continue
        if tensor.name in TARGET_NAMES or tensor.name.endswith(TARGET_SUFFIXES):
            targets.append(tensor)
    return targets


def patch_gguf(src, dst, key_dir, seed=None, force=False):
    src = os.fspath(src)
    dst = os.fspath(dst)
    if os.path.abspath(src) == os.path.abspath(dst):
        raise ValueError("src и dst должны быть разными файлами")
    if os.path.exists(dst) and not force:
        raise FileExistsError(f"{dst} уже есть; используй --force")

    reader = gguf.GGUFReader(src)
    if "tokenizer.ggml.tokens" not in reader.fields:
        raise ValueError("в GGUF нет tokenizer.ggml.tokens")
    if "tokenizer.ggml.token_type" not in reader.fields:
        raise ValueError("в GGUF нет tokenizer.ggml.token_type")

    tokens = reader.fields["tokenizer.ggml.tokens"].contents()
    types = reader.fields["tokenizer.ggml.token_type"].contents()
    vocab_size = len(tokens)

    perm, inv, used_seed = make_permutation(vocab_size, types, seed=seed)
    targets = find_target_tensors(reader, vocab_size)
    if not targets:
        raise ValueError("не нашёл token_embd/output с размером словаря")

    os.makedirs(key_dir, exist_ok=True)
    np.save(os.path.join(key_dir, "perm.npy"), perm)
    np.save(os.path.join(key_dir, "inv_perm.npy"), inv)

    meta = {
        "vocab_size": vocab_size,
        "normal_tokens": int(np.count_nonzero(np.asarray(types) == 1)),
        "special_tokens": int(np.count_nonzero(np.asarray(types) != 1)),
        "seed": used_seed,
        "targets": [
            {"name": t.name, "row_bytes": int(t.n_bytes // vocab_size)}
            for t in targets
        ],
        "source": src,
        "output": dst,
    }
    with open(os.path.join(key_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    shutil.copyfile(src, dst)

    with open(dst, "r+b") as f:
        for tensor in targets:
            if tensor.n_bytes % vocab_size:
                raise ValueError(f"{tensor.name}: n_bytes не делится на vocab")
            row_bytes = tensor.n_bytes // vocab_size
            f.seek(tensor.data_offset)
            old = np.frombuffer(f.read(tensor.n_bytes), dtype=np.uint8)
            old = old.reshape(vocab_size, row_bytes)

            # Новая строка на позиции perm[j] должна совпасть со старой строкой j (т.е. new = old[inv])
            new = np.ascontiguousarray(old[inv])
            f.seek(tensor.data_offset)
            f.write(new.tobytes())

            # Быстрая выборочная сверка после перезаписи
            check = {0, 1, vocab_size // 2, vocab_size - 1}
            for j in check:
                if not np.array_equal(new[perm[j]], old[j]):
                    raise AssertionError(f"{tensor.name}: строка {j} не сошлась")

    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description="Переставить строки словаря в GGUF")
    parser.add_argument("src", help="исходный GGUF")
    parser.add_argument("dst", help="куда записать переставленный GGUF")
    parser.add_argument("--key-dir", default="keys", help="куда сохранить perm/inv/meta")
    parser.add_argument("--seed", type=int, default=None, help="seed для тестов; иначе secrets")
    parser.add_argument("--force", action="store_true", help="перезаписать dst")
    args = parser.parse_args(argv)

    meta = patch_gguf(
        args.src,
        args.dst,
        args.key_dir,
        seed=args.seed,
        force=args.force,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"ключи: {args.key_dir}/perm.npy, {args.key_dir}/inv_perm.npy")
    return 0


if __name__ == "__main__":
    sys.exit(main())
