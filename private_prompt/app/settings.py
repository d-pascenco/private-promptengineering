"""Настройки сервиса из переменных окружения."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    base_url: str = "http://127.0.0.1:30080"
    api_key: str = ""
    tokenizer: str = "Qwen/Qwen3.6-35B-A3B"
    key_dir: str = "keys"
    mode: str = "cipher"
    timeout: float = 600.0
    n_predict: int = 512
    temperature: float = -1.0
    service_version: str = "0.1.0"
    model_version: str = "Qwen3.6-35B-A3B-Q6_K-permuted"

    @classmethod
    def from_env(cls):
        return cls(
            base_url=os.environ.get("LLM_BASE_URL", cls.base_url),
            api_key=os.environ.get("LLM_API_KEY", cls.api_key),
            tokenizer=os.environ.get("LLM_TOKENIZER", cls.tokenizer),
            key_dir=os.environ.get("LLM_KEY_DIR", cls.key_dir),
            mode=os.environ.get("LLM_MODE", cls.mode),
            timeout=float(os.environ.get("LLM_TIMEOUT", cls.timeout)),
            n_predict=int(os.environ.get("LLM_N_PREDICT", cls.n_predict)),
            temperature=float(
                os.environ.get("LLM_TEMPERATURE", cls.temperature)
            ),
            service_version=os.environ.get(
                "SERVICE_VERSION", cls.service_version
            ),
            model_version=os.environ.get(
                "MODEL_VERSION", cls.model_version
            ),
        )
