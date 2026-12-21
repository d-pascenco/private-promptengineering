# Сервис, pipeline, MLflow, Airflow и CI

Здесь описал запуск сервиса, Docker, pipeline, MLflow, Airflow и CI. Все можно прогнать на локальном хосте и в CI без GPU, ключей API и скачивания 35B модели - там работают `FakeBackend` и фикстуры.

В примерах ниже по умолчанию стоит `Q6_K`, а для live-записей 18.12 и 21.12 я использовал `MODEL_VERSION=Qwen3.6-35B-A3B-Q4_K-permuted` (тк гонял на 24-ГБ `g6.xlarge`).

## 1. FastAPI-сервис

Устанавливаем зависимости и копируем шаблон переменных:

```bash
cd private_prompt
pip install -r requirements-service.txt
cp .env.example .env
```

Основные переменные из `.env.example`:

```dotenv
LLM_BASE_URL=http://127.0.0.1:30080
LLM_API_KEY=
LLM_TOKENIZER=Qwen/Qwen3.6-35B-A3B
LLM_KEY_DIR=keys
LLM_MODE=cipher
LLM_TIMEOUT=600
LLM_N_PREDICT=512
LLM_TEMPERATURE=-1.0
SERVICE_VERSION=0.1.0
MODEL_VERSION=Qwen3.6-35B-A3B-Q6_K-permuted
```

Запуск и проверка маршрутов:

```bash
set -a; . ./.env; set +a
uvicorn app.main:app --host 0.0.0.0 --port 8000

curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/version
curl -s -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -H 'X-Request-ID: demo-1' \
  -d '{"prompt":"Привет, кто ты?","n_predict":64}'
```

Формат ответа `/ask`:

```json
{
  "request_id": "demo-1",
  "answer": "...",
  "model_version": "Qwen3.6-35B-A3B-Q6_K-permuted",
  "prompt_tokens": 20,
  "output_tokens": 12,
  "elapsed": 1.23
}
```

Как обрабатываются ошибки и лимиты:
- пустой или пробельный `prompt` сразу отбивается с 422, модель не вызывается.
- ошибка бэкенда превращается в 502 (`{"detail":{"request_id":...,"error":"ошибка модели"}}`), таймаут - в 504.
- лимиты входа: `prompt` до 8000 символов, `system` до 2000, `n_predict` от 1 до 2048, `temperature` от -1 до 2.
- `LLM_MODE=baseline` выключает перестановку (удобно для сравнения), `LLM_MODE=cipher` требует `keys/perm.npy` и `keys/inv_perm.npy`.

## 2. Docker

```bash
docker build -t private-prompt:0.1.0 .
docker run --rm -p 8000:8000 \
  --env-file .env \
  -v "$PWD/keys:/app/keys:ro" \
  private-prompt:0.1.0
```

В `.dockerignore` я выкинул `keys/`, `*.gguf`, `*.npy`, `runs/`, `artifacts/` и `.env`, поэтому секреты и веса в образ не попадают - ключи монтируются только в рантайме с флагом `:ro`. Быстрый smoke-тест без модели и ключей делается через `make docker-smoke` (проверяет `/health` и `/version`).

## 3. Pipeline (`prepare -> evaluate -> validate -> publish`)

Код шагов лежит в `pipeline/`, общий запуск - `pipeline/run_pipeline.py`. JSON-файлы пишутся через временный файл, а `run_id` считается от версии, модели, хеша датасета и метрик, так что повторный запуск ничего не портит.

### Прогон на фикстурах (как в CI)

```bash
python pipeline/run_pipeline.py \
  --cases eval/cases.jsonl \
  --records-baseline tests/fixtures/eval_baseline.jsonl \
  --records-cipher tests/fixtures/eval_cipher.jsonl \
  --out-dir artifacts/ci \
  --min-success 0.8 \
  --version ci \
  --model-version fixture
```

На выходе в `artifacts/ci/` появляются: `prepare.json` (число кейсов и `dataset_sha256`), `eval_baseline.jsonl` + сводка, `eval_cipher.jsonl` + сводка, `validate.json` и `published.json` (последний создается только если пройден quality gate).

### Проверка блокировки gate

```bash
python pipeline/run_pipeline.py \
  --cases eval/cases.jsonl \
  --records-baseline tests/fixtures/eval_baseline.jsonl \
  --records-cipher tests/fixtures/eval_cipher_blocked.jsonl \
  --out-dir artifacts/blocked \
  --min-success 0.8
```

Скрипт вернет код возврата 1, `published.json` не появится, а в `validate.json` запишется причина отказа.

### Live-прогон по модели

Baseline и cipher можно развести на разные порты (`30081` под исходную модель и `30080` под permuted):

```bash
python pipeline/run_pipeline.py \
  --live \
  --base-url-baseline http://127.0.0.1:30081 \
  --base-url-cipher http://127.0.0.1:30080 \
  --api-key-file api_key.txt \
  --key-dir keys \
  --tokenizer Qwen/Qwen3.6-35B-A3B \
  --runs 3 \
  --min-success 0.8 \
  --version 0.1.0 \
  --model-version Qwen3.6-35B-A3B-Q4_K-permuted
```

Если обе модели висят на одном адресе, хватает одного `--base-url`.

## 4. MLflow

```bash
pip install -r requirements-mlflow.txt
python pipeline/mlflow_log.py \
  --out-dir artifacts/live \
  --experiment private_prompt \
  --model-name private_prompt \
  --version 0.1.0 \
  --model-version Qwen3.6-35B-A3B-Q4_K-permuted
mlflow ui --backend-store-uri ./mlruns
```

Скрипт создает три запуска: `baseline`, `cipher` и `registry`. В каждый пишутся параметры, метрики (`success_rate`, средние токены и время), теги с версией и `dataset_sha256`, плюс прикладываются файлы eval и регистрируется версия в Model Registry. Папка `mlruns/` в `.gitignore`.

## 5. Airflow

Я ставил Airflow в отдельное окружение, чтобы не сломать зависимости основного проекта:

```bash
python3 -m venv .venv-airflow
. .venv-airflow/bin/activate
pip install -r requirements-airflow.txt
export AIRFLOW_HOME="$PWD/airflow"
airflow db migrate
mkdir -p "$AIRFLOW_HOME/dags"
ln -sf "$PWD/dags/private_prompt_dag.py" "$AIRFLOW_HOME/dags/"
```

DAG называется `private_prompt_pipeline`, расписание ручное (`schedule=None`), граф такой: `prepare >> [evaluate_baseline, evaluate_cipher] >> validate >> publish`. Если quality gate не пройден, `validate` кидает `AirflowException` и до `publish` дело не доходит.

Проверка трех сценариев через `airflow dags test`:

```bash
export PIPELINE_CASES="$PWD/eval/cases.jsonl"
export PIPELINE_OUT_DIR="$PWD/artifacts/airflow"
export PIPELINE_RECORDS_BASELINE="$PWD/tests/fixtures/eval_baseline.jsonl"
export PIPELINE_RECORDS_CIPHER="$PWD/tests/fixtures/eval_cipher.jsonl"
export PIPELINE_MIN_SUCCESS=0.8

# 1. Успешный прогон на фикстурах
airflow dags test private_prompt_pipeline 2026-01-01

# 2. Блокировка gate (validate должен упасть)
export PIPELINE_RECORDS_CIPHER="$PWD/tests/fixtures/eval_cipher_blocked.jsonl"
airflow dags test private_prompt_pipeline 2026-01-02

# 3. Прогон на сохраненных live-записях
export PIPELINE_RECORDS_BASELINE="$PWD/runs/eval_baseline.jsonl"
export PIPELINE_RECORDS_CIPHER="$PWD/runs/eval_cipher.jsonl"
airflow dags test private_prompt_pipeline 2026-01-03
```

Через живой Airflow (`airflow standalone`) то же самое удобнее делать `trigger`-ом. Пути можно подменить прямо при запуске через `--conf` (относительные считаются от корня `private_prompt`), так я проверял заблокированный запуск:

```bash
airflow dags trigger private_prompt_pipeline --run-id blocked \
  --conf '{"out_dir": "artifacts/airflow_blocked", "records_cipher": "tests/fixtures/eval_cipher_blocked.jsonl"}'
```

Для настоящего live-запуска из DAG нужно выставить `PIPELINE_LIVE=1` и переменные `LLM_BASE_URL_BASELINE`, `LLM_BASE_URL_CIPHER`, `LLM_API_KEY`, `LLM_KEY_DIR`, `LLM_TOKENIZER`. При копировании файла DAG (без симлинка) стоит задать `PRIVATE_PROMPT_ROOT=$PWD`.

## 6. CI и тесты

В корне репозитория лежит `.github/workflows/private_prompt-ci.yml`. На push и PR в `private_prompt/` он ставит `requirements-service.txt`, гоняет `pytest -q` (37 тестов), запускает smoke pipeline на фикстурах с порогом 0.8 и собирает Docker-образ с проверкой `/health` и `/version`. Ни ключи, ни GPU для CI не требуются.

## 7. Мониторинг и откат

- на каждый запрос `/ask` сервис пишет JSON-лог: `request_id`, `status`, `elapsed`, `model_version`, `prompt_tokens`, `output_tokens` (при ошибке - `request_id`, статус и обрезанный до 300 символов текст).
- логи самого `llama-server` смотрю через `../gpu logs`, а idle-сайдкар гасит под после `IDLE_MINUTES` без активности.
- повод для отката: просадка `success_rate` ниже 0.8, рост ошибок 502/504 или расхождение ответов cipher с baseline на greedy.
- сам откат: вернуть прежние `MODEL_VERSION`/`SERVICE_VERSION` в `.env`, откатить тег Docker-образа или манифест в `k8s/`, после чего заново прогнать smoke и eval.
