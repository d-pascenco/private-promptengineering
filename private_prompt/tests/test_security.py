import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import security
from tests.test_permute import make_tiny_gguf
import permute_gguf


def test_weight_attack_recovers_inv(tmp_path):
    src = tmp_path / "src.gguf"
    dst = tmp_path / "dst.gguf"
    keys = tmp_path / "keys"
    make_tiny_gguf(src)
    permute_gguf.patch_gguf(src, dst, keys, seed=7)

    attack_inv, recovered, total, duplicates = (
        security.recover_permutation_from_weights(src, dst, "token_embd.weight")
    )
    true_inv = np.load(keys / "inv_perm.npy")
    assert recovered == total
    assert duplicates == 0
    assert np.array_equal(attack_inv, true_inv)


def test_known_plaintext_and_frequency_attacks():
    mapping = security.known_plaintext_attack([1, 2, 3], [10, 20, 30])
    assert mapping == {10: 1, 20: 2, 30: 3}

    freq = security.frequency_attack([5, 5, 5, 6, 6, 7], [1, 1, 1, 2, 2, 3], top_k=3)
    assert freq == {5: 1, 6: 2, 7: 3}
