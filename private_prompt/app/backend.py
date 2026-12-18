"""Адаптер модели для FastAPI: cipher или baseline через client.py."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import client


class BackendError(RuntimeError):
    pass


class PrivatePromptBackend:
    def __init__(self, settings):
        if settings.mode not in ("cipher", "baseline"):
            raise ValueError(f"неизвестный LLM_MODE: {settings.mode}")
        self.settings = settings
        self._tokenizer = None
        self._perm = None
        self._inv = None

    def _ensure_loaded(self):
        # грузим при первом запросе, чтобы /health отвечал без ключей
        if self._tokenizer is not None:
            return
        if self.settings.mode == "cipher":
            self._perm, self._inv = client.load_keys(self.settings.key_dir)
            self._tokenizer = client.load_tokenizer(
                self.settings.tokenizer, self._perm.shape[0]
            )
        else:
            self._tokenizer = client.load_tokenizer(self.settings.tokenizer)

    def ask(self, prompt, system=None, n_predict=None, temperature=None):
        self._ensure_loaded()
        n_predict = (
            self.settings.n_predict if n_predict is None else n_predict
        )
        temperature = (
            self.settings.temperature if temperature is None else temperature
        )
        messages = client.build_messages(prompt, system)
        try:
            if self.settings.mode == "cipher":
                text, resp, prompt_ids, out_ids = client.ask(
                    self.settings.base_url,
                    self.settings.api_key,
                    self._tokenizer,
                    self._perm,
                    self._inv,
                    messages,
                    n_predict=n_predict,
                    temperature=temperature,
                    timeout=self.settings.timeout,
                )
            else:
                prompt_ids = client.tokenize_messages(
                    self._tokenizer, messages
                )
                resp = client.request_completion(
                    self.settings.base_url,
                    self.settings.api_key,
                    prompt_ids,
                    n_predict=n_predict,
                    temperature=temperature,
                    cache_prompt=False,
                    timeout=self.settings.timeout,
                )
                out_ids = client.extract_generated_ids(resp)
                text = self._tokenizer.decode(
                    out_ids, skip_special_tokens=True
                )
        except Exception as exc:
            raise BackendError(str(exc)) from exc

        return {
            "answer": text,
            "prompt_tokens": len(prompt_ids),
            "output_tokens": len(out_ids),
        }
