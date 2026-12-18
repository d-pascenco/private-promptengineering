import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import client


def test_encrypt_decrypt_roundtrip():
    perm = np.array([2, 0, 3, 1], dtype=np.uint32)
    inv = np.empty_like(perm)
    inv[perm] = np.arange(4, dtype=np.uint32)
    ids = [0, 1, 2, 3, 1, 0]
    cipher = client.encrypt_ids(ids, perm)
    assert cipher == [2, 0, 3, 1, 0, 2]
    assert client.decrypt_ids(cipher, inv) == ids


def test_extract_generated_ids_tokens_and_probs():
    assert client.extract_generated_ids({"tokens": [4, 5]}) == [4, 5]
    probs = {"completion_probabilities": [{"id": 7}, {"id": 8}]}
    assert client.extract_generated_ids(probs) == [7, 8]


def test_request_completion_falls_back_to_probs(monkeypatch):
    calls = []

    def fake_post(url, api_key, body, timeout):
        calls.append(dict(body))
        if len(calls) == 1:
            return {"tokens": []}
        return {"completion_probabilities": [{"id": 11}]}

    monkeypatch.setattr(client, "_post_json", fake_post)
    resp = client.request_completion(
        "http://x", "", [1, 2], n_predict=8, temperature=-1,
        cache_prompt=False, timeout=5,
    )
    assert client.extract_generated_ids(resp) == [11]
    assert calls[1]["n_probs"] == 1
    assert "response_fields" not in calls[1]
