# Паспорт проекта private_prompt

Сводный паспорт проекта: идея, архитектура, стек, результаты eval, разбор безопасности и эксплуатация.

## 1. О проекте

Проект `private_prompt` находится в репозитории `https://github.com/d-pascenco/private-promptengineering` (каталог `private_prompt/`), автор - Пащенко Дмитрий.

Он позволяет работать с тяжелой LLM на арендованной спотовой GPU-ноде AWS без отправки открытого текста в облако. Локальный клиент токенизирует промпт, переставляет id обычных токенов секретной перестановкой `pi` и шлет на сервер только массив чисел. На ноде запущен `llama-server` с патченым GGUF (`token_embd.weight` и `output.weight` переставлены той же `pi`). Ответ приходит в переставленных id и расшифровывается локально через обратную перестановку (`inv_perm`). Поверх этого канала сделан агент по промпт-инжинирингу, FastAPI-сервис и полный MLOps-контур. Используется своя локальная модель и собственный инференс без платных облачных API.

## 2. Технологии, модели и окружение

Основной стек: Python 3.14.10 (CI на 3.11), `transformers 5.27.1`, `gguf 0.19.0`, `numpy 2.5.5`, `FastAPI 0.168.3`, `uvicorn 0.58.0`, `pytest 9.2.0`, `MLflow 3.18.2`, `Airflow 3.4.1`, Docker, GitHub Actions, `k3s`, AWS CloudFormation / Spot ASG, Tailscale, `llama.cpp` (`server-cuda`), Go (модуль мониторинга Pulse).

Модели и ключи:
- Основная модель - `huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated-MTP-GGUF`. Целевой конфиг под 48 ГБ (`g6e.xlarge`, L40S) - `Q6_K` (29.2 ГБ). Фактический live-прогон 18.12 шел на `Q4_K` (21.7 ГБ) на спотовой `g6.xlarge` (L4 24 ГБ, `us-east-2`), 2 слота, CTX 32768, `-ub 256`, MTP выключен, тк спот `g6e` был недоступен или прерывался.
- Для офлайн-проверок без GPU использовал `Qwen2.5-0.5B-Instruct Q4_K_M` (vocab 151936, запуск на CPU через `local_server.py`).
- Ключи перестановки (`keys/perm.npy`, `keys/inv_perm.npy`, `keys/meta.json`) хранятся только локально и в git не попадают. На 24-ГБ ноде `permuted.gguf` собирался из `original-q4.gguf` с тем же seed.

## 3. Архитектура и подходы

```text
Пользователь -> FastAPI / CLI / Agent (локальный хост)
  -> HF Tokenizer -> perm[token_ids]
  -> POST /completion (Tailscale -> спот-нода AWS, llama-server + permuted.gguf)
  -> cipher output token_ids -> inv_perm -> decode -> Ответ
```

Основные технические решения:
- Свой цикл агента с инструментами без фреймворков (`agent.py`): `improve_prompt` -> `check_constraints` -> `finish`, лимит `max_steps`, трассировка шагов и учет токенов.
- Проверка на prompt injection до вызова LLM (`looks_like_injection`), которая отсекает попытки подмены инструкций до отправки запроса в модель.
- Quality gate и атомарная запись артефактов в pipeline: детерминированный `run_id`, блокировка релиза при падении `success_rate` ниже порога или просадке относительно baseline.
- Тесты и CI без видеокарты и секретов: `FakeLLM`, `FakeBackend` и сохраненные фикстуры позволяют запускать все 34 теста, pipeline и Docker smoke в GitHub Actions.
- Гашение ноды в простое: `idle`-сайдкар + `cluster-autoscaler` + watchdog на самой ноде сводят расходы в простое к $0, пока модель не нужна.

## 4. Итерации и основные сложности

По времени ушло примерно 1.5 недели: сначала настроил спот-инфраструктуру в корне репозитория (с мультирегионом и мониторингом Pulse), потом за 4 дня собрал сам `private_prompt` (перестановка GGUF, агент, eval, атаки, MLOps-обвязка и live-прогон).

Как шла работа по этапам:
1. Сначала пробовал шифровать текст через AES и заворачивать в промпт - убедился, что этот вариант не работает (модель не может читать AES), и перешел на перестановку строк `token_embd`/`output` в GGUF.
2. Проверил эквивалентность baseline/cipher на маленькой 0.5B модели на CPU, добился посимвольного совпадения.
3. Собрал агентный цикл, 20+20 eval-кейсов, скрипты атак, FastAPI, Docker, MLflow, Airflow и CI.
4. Прогнал live-eval на спотовой 35B модели, поймал и исправил проблемы с `enable_thinking` и OOM на 24-ГБ карте.

С какими сложностями столкнулся:
- Дефицит спотов `g6e.xlarge`: в нужный день 48-ГБ инстансы в `eu-north-1` и `us-east-2` постоянно прерывались; пришлось быстро пересобрать 24-ГБ манифесты (`*-24g.yaml`) под Q4_K и сгенерировать `permuted.gguf` прямо на ноде по тому же seed.
- Несоответствие размера словаря HF и GGUF: в GGUF Qwen3.6 есть лишние PAD-токены (`token_type != 1`), которых нет в `AutoTokenizer`; пришлось добивать их при загрузке в `client.load_tokenizer`, чтобы не ломался decode.
- Режим thinking в Qwen3.6: по умолчанию модель тратила токены на рассуждения и снижала eval до 0.75; явный `enable_thinking=False` поднял результат до 0.95.
- Многословность Q4_K в агенте: на `n_predict=512` JSON tool-call часто обрезался, из-за чего live-оценка агента вышла только 0.25.

## 5. Результаты eval и метрики

### Основной eval (`eval/cases.jsonl`, 20 кейсов по 3 прогона)

`dataset_sha256`: `5a6158535a47c6cf37e6a298ca214c0f865b6dd1ce45dcb94219b9da2bddb512`, порог quality gate `--min-success 0.8`.

На маленькой Qwen2.5-0.5B (CPU, greedy, 3 smoke-кейса) baseline и cipher выдали полностью идентичные ответы (1/3).

На live-прогоне 35B Q4_K (`g6.xlarge`, 18.12, `enable_thinking=False`):

| Режим | Success | Normal | Borderline | Invalid | Avg prompt | Avg output | Avg elapsed |
|---|---|---|---|---|---|---|---|
| baseline | 57/60 (0.95) | 42/45 | 9/9 | 6/6 | 71.8 | 231.8 | 3.081 с |
| cipher | 57/60 (0.95) | 42/45 | 9/9 | 6/6 | 71.8 | 231.8 | 3.106 с |

Совпадение baseline и cipher - 60/60 посимвольно. Единственный повторяющийся сбой - `task_03` (модель назвала преимущества Python, но не упомянула само слово `Python`, из-за чего не прошла проверка `any_of`).

### Eval агента (`eval/agent_cases.jsonl`, 20 кейсов по 3 прогона)

- Fake-бэкенд (для CI и проверки самого harness): 20/20.
- Live-бэкенд (permuted Q4_K, 18.12): 15/60 (0.25) - normal 3/24, borderline 0/12, injection 12/12, limit 0/12. Среднее время 16.0 с, avg prompt 2294.6 токенов, avg output 1127.0.
- Причина просадки: на `n_predict=512` длинный JSON tool-call обрезается (`no_tool_call` - 24 раза). При ручной проверке `normal_prompt_01` с `--n-predict 2048` агент доходит до `finish`, но ответ выходит на 225 слов при лимите 60. Фильтр injection при этом отработал на 12/12 (`blocked`).

### Безопасность (`security.py`, `eval/run_security.py`)

| Атака | Результат на 35B |
|---|---|
| Сравнение весов (`token_embd.weight`) | 248320/248320, `true_inv_accuracy=1.0` |
| Сравнение весов (`output.weight`) | 248320/248320 (263 дубля), `true_inv_accuracy=0.998941` |
| Known-plaintext (1 известный промпт) | 119/377 токенов покрыто (31.56%), точность 1.0 |
| Частотный анализ (эталон = те же промпты) | top-100 accuracy 1.0 |
| Частотный анализ (эталон = `README.md`) | top-100 accuracy 0.0 |

По итогам проверок схема рассматривается именно как обфускация со своими ограничениями.

## 6. MLOps-артефакты и прогоны

- Тесты и CI: 34 теста (`pytest -q`), GitHub Actions `.github/workflows/private_prompt-ci.yml` (тесты + quality gate на фикстурах + Docker smoke).
- Сервис и контейнер: FastAPI `app/main.py` (`POST /ask`, `GET /health`, `GET /version`), образ `private-prompt:0.1.0`.
- Pipeline (live): `validate.passed=true`, `published=true`, `run_id=47159c28c71c0d8b`, артефакты сохранены в `artifacts/live/`.
- MLflow (live): baseline run `427da45c856446e78c27fa544bc3a1b2`, cipher run `05bc4ce73be4409bb7908c408222dfc2`, registry run `67baf28435b34b2a871cd7f6ef2963f3`, модель `private_prompt` версия 3 в Model Registry.
- Airflow 3.4.1: DAG `private_prompt_pipeline` проверен на трех сценариях - успех на фикстурах, блокировка gate (без создания `published.json`) и live-записи (артефакты в `artifacts/airflow_live/`).

## 7. Стоимость, эксплуатация и ограничения

Спот в `us-east-2` обходится примерно в `$0.53/ч` за `g6.xlarge` (L4 24 ГБ, Q4_K) или `$1.67/ч` за `g6e.xlarge` (L40S 48 ГБ, Q6_K), в простое $0 за счет idle-сайдкара и `cluster-autoscaler`.

На каждый `/ask` пишутся JSON-логи (`request_id`, `status`, `elapsed`, `model_version`, токены), системные и GPU-метрики собирает Pulse, логи модели доступны через `../gpu logs`. Сигнал на откат - падение `success_rate` ниже 0.8, рост 502/504 или расхождение с baseline; откат делается возвратом `MODEL_VERSION`/тега образа или предыдущего манифеста `k8s/`.

Ограничения и следующие шаги: перестановка не заменяет confidential computing или FHE, спецтокены остаются открытыми, а live-прогон на Q6_K и доработку промпта агента (чтобы поднять live-метрику выше 0.25) я оставил на следующую итерацию.
