import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

import run_eval


def test_check_output_all_of_and_any_of():
    text = "Роль: аналитик. Задача: разобрать данные. Ограничения: кратко. Формат ответа: JSON."
    ok, failures = run_eval.check_output(text, {
        "all_of": ["Роль", "Задача", "Ограничения", "Формат"],
        "any_of": ["JSON", "таблица"],
    })
    assert ok, failures


def test_check_output_json_keys_and_max_words():
    text = '{"city": "Париж", "country": "Франция"}'
    ok, failures = run_eval.check_output(text, {
        "json_keys": ["city", "country"],
        "max_words": 10,
    })
    assert ok, failures


def test_check_output_reports_missing():
    ok, failures = run_eval.check_output("короткий ответ", {
        "all_of": ["Роль"],
        "regex": ["\\d+"],
        "min_words": 10,
    })
    assert not ok
    assert len(failures) == 3
