import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gguf
import permute_gguf


def make_tiny_gguf(path):
    writer = gguf.GGUFWriter(path, arch="qwen35moe")
    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(["a", "b", "c", "d", "<eos>", "<pad>"])
    writer.add_token_types([1, 1, 1, 1, 3, 3])
    emb = np.arange(6 * 4, dtype=np.float32).reshape(6, 4)
    out = np.arange(100, 100 + 6 * 4, dtype=np.float32).reshape(6, 4)
    writer.add_tensor("token_embd.weight", emb)
    writer.add_tensor("output.weight", out)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def read_tensor(path, name):
    reader = gguf.GGUFReader(path)
    for tensor in reader.tensors:
        if tensor.name == name:
            return np.array(tensor.data)
    raise AssertionError(f"нет тензора {name}")


def test_make_permutation_keeps_specials_and_is_bijection():
    perm, inv, _ = permute_gguf.make_permutation(6, [1, 1, 1, 1, 3, 3], seed=42)
    assert perm[4] == 4 and perm[5] == 5
    assert sorted(perm[:4].tolist()) == [0, 1, 2, 3]
    assert np.array_equal(inv[perm], np.arange(6, dtype=np.uint32))


def test_patch_gguf_permutes_rows(tmp_path):
    src = tmp_path / "src.gguf"
    dst = tmp_path / "dst.gguf"
    keys = tmp_path / "keys"
    make_tiny_gguf(src)

    meta = permute_gguf.patch_gguf(src, dst, keys, seed=7)
    assert {t["name"] for t in meta["targets"]} == {
        "token_embd.weight",
        "output.weight",
    }

    perm = np.load(keys / "perm.npy")
    for name in ("token_embd.weight", "output.weight"):
        old = read_tensor(src, name)
        new = read_tensor(dst, name)
        for j in range(6):
            assert np.array_equal(new[perm[j]], old[j])


def test_patch_gguf_refuses_overwrite(tmp_path):
    src = tmp_path / "src.gguf"
    dst = tmp_path / "dst.gguf"
    make_tiny_gguf(src)
    permute_gguf.patch_gguf(src, dst, tmp_path / "keys", seed=1)
    with pytest.raises(FileExistsError):
        permute_gguf.patch_gguf(src, dst, tmp_path / "keys", seed=1)
