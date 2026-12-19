# private_prompt

Проект по приватному инференсу локальной LLM через перестановку token id: клиент, агент с инструментами, eval, анализ атак и полный MLOps-пайплайн.

Работает на своей локальной модели без платных облачных API. Для быстрой локальной проверки без видеокарты используется маленькая Qwen2.5-0.5B, а полноценные live-прогоны я делал на спотовой GPU-ноде в AWS из корня репозитория.

## В чем идея

Пользователь подает обычный текст локально. Клиент токенизирует его, прогоняет id обычных токенов через секретную перестановку `pi` и шлет на сервер только массив чисел. На ноде работает `llama-server` с патченым GGUF, где строки `token_embd.weight` и `output.weight` переставлены точно так же. Модель генерирует ответ в переставленных id, а локальный хост применяет обратную перестановку (`inv_perm`) и декодирует текст.

Ключи (`keys/perm.npy`, `keys/inv_perm.npy`, `keys/meta.json`) лежат только на локальном хосте. Нужно учитывать, что такая перестановка работает только как обфускация. Если у кого-то есть исходная публичная модель и `permuted.gguf`, перестановку можно восстановить сравнением весов, плюс работают частотный анализ и known-plaintext. Я вынес эти атаки в код и eval - подробный разбор лежит в [SECURITY.md](SECURITY.md).

```text
локальный хост                               спот-нода AWS
--------------                               -------------
текст
  -> tokenizer (HF Qwen)
  -> perm[id]
  -> POST /completion {prompt: [cipher ids]}  -> llama-server
                                                 permuted.gguf
                                                 (token_embd/output по perm)
  <- tokens: [cipher ids]                     <- /completion
  -> inv_perm[id]
  -> tokenizer.decode
  -> текст
```

Спецтокены и chat template я не переставляю, иначе шаблон сразу развалится. На стороне сервера детокенизация не нужна (клиент забирает сырые `tokens`), а MTP в permuted-манифестах отключен.

## Что где лежит

- `permute_gguf.py` - переставляет строки `token_embd.weight` и `output.weight` в GGUF и сохраняет `keys/`.
- `prepare_model.sh`, `upload_model.sh`, `serve_model.sh`, `deploy_permuted.sh` - скрипты для скачивания, перестановки и выкладки модели.
- `k8s/` - манифесты для 48-ГБ (`llm-permuted.yaml`, `llm-baseline.yaml`) и 24-ГБ нод (`*-24g.yaml`).
- `client.py` - приватный клиент: токенизация, перестановка `perm`, запрос в `/completion`, обратная перестановка `inv_perm`, decode.
- `local_server.py` - простенький локальный `/completion` поверх `llama-cpp-python` для прогона на маленькой модели без облака.
- `agent.py` - агент по промпт-инжинирингу со своим циклом, инструментами и базовой защитой от prompt injection.
- `eval/` - 20 общих кейсов (`cases.jsonl`), 20 агентных кейсов (`agent_cases.jsonl`), 3 smoke-кейса и скрипты прогона (`run_eval.py`, `run_agent_eval.py`, `run_security.py`).
- `security.py` - реализация атак (сравнение весов, known-plaintext, частоты).
- `app/` - FastAPI-сервис (`POST /ask`, `GET /health`, `GET /version`).
- `pipeline/` - шаги `prepare -> evaluate -> validate -> publish` и логирование в MLflow.
- `dags/private_prompt_dag.py` - Airflow DAG над теми же шагами.
- `tests/` - 34 автотеста (перестановка, клиент, eval, агент, атаки, API, pipeline, DAG, MLflow).
- `artifacts/live/`, `artifacts/airflow_live/` - сохраненные результаты live-прогона и Airflow.

Остальная документация разнесена по темам, чтобы не перегружать README:
- [REPORT.md](REPORT.md) - отчет по результатам, метрикам и разбор ошибок агента.
- [PIPELINE.md](PIPELINE.md) - подробная инструкция по сервису, Docker, pipeline, MLflow, Airflow и CI.
- [DEPLOY.md](DEPLOY.md) - способы деплоя `permuted.gguf` на спот-ноду, частые сбои и откат.
- [SECURITY.md](SECURITY.md) - модель угроз, атаки и цифры по ним.
- [project_passport.md](project_passport.md) - сводный паспорт проекта.

## Установка

Проверял на Python 3.14.10 (подойдет любой Python 3.10+). Для тестов, сервиса, CI и маленькой модели видеокарта не нужна.

```bash
cd private_prompt
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements-service.txt
```

Если нужен локальный сервер на маленькой модели, доставляем `llama-cpp-python`:

```bash
pip install -r requirements-local.txt
```

На моем хосте сборка `llama-cpp-python` сначала падала на инструкциях AVX-VNNI (`vpdpbusd`), помогло вот это:

```bash
CMAKE_ARGS='-DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_AVX512=OFF -DGGML_AVX_VNNI=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF' pip install llama-cpp-python
```

Зависимости для MLflow и Airflow вынес отдельно (`requirements-mlflow.txt` и `requirements-airflow.txt`), Airflow лучше ставить в свое окружение `.venv-airflow`.

## Быстрая проверка на маленькой модели (без GPU)

Чтобы не арендовать GPU ради проверки самой математики перестановки, я проверял пайплайн на `Qwen2.5-0.5B-Instruct Q4_K_M`:

```bash
mkdir -p /tmp/tiny_model
curl -sL -o /tmp/tiny_model/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf
python permute_gguf.py \
  /tmp/tiny_model/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  /tmp/tiny_model/permuted.gguf \
  --key-dir /tmp/tiny_model/keys
python local_server.py --model /tmp/tiny_model/permuted.gguf --port 18082 --n-ctx 512
python client.py --base-url http://127.0.0.1:18082 \
  --key-dir /tmp/tiny_model/keys \
  --tokenizer Qwen/Qwen2.5-0.5B-Instruct \
  --n-predict 16 --system 'You are a helpful assistant.' \
  'Say hello in one short sentence.'
```

На greedy-декодировании baseline и cipher выдали одинаковые ответы на всех трех smoke-кейсах (`巴黎`, `2`, `синий, красный, зеленый`). Сама 0.5B-модель слабенькая, но для проверки эквивалентности весов этого достаточно.

## Перестановка 35B модели

Скрипт `prepare_model.sh` качает Q6_K и запускает `permute_gguf.py`. Вручную то же самое делается так:

```bash
python permute_gguf.py \
  /path/to/Huihui-Qwen3.6-35B-A3B-abliterated-ggml-model-Q6_K.gguf \
  permuted.gguf \
  --key-dir keys
```

Переставляются только обычные токены (`token_type == 1`), файлы `keys/` и `*.gguf` в `.gitignore`. Для 24-ГБ варианта (Q4_K) я передавал тот же `--seed`, чтобы собрать `permuted.gguf` прямо на ноде без перегонки 20+ ГБ по Tailscale.

## Клиент и агент

Ключ API для поднятой ноды можно забрать из k8s-секрета (или через `../gpu key`) и сохранить в `api_key.txt` (он в `.gitignore`):

```bash
KUBECONFIG=$HOME/.kube/spot-llm.yaml kubectl get secret llm-api-key \
  -o jsonpath='{.data.key}' | base64 -d > api_key.txt
```

Одиночный запрос, интерактивный чат и просмотр размеров cipher-массивов:

```bash
python client.py --key-dir keys --api-key-file api_key.txt "Привет, кто ты?"
python client.py --key-dir keys --api-key-file api_key.txt --chat
python client.py --key-dir keys --api-key-file api_key.txt --show-cipher "Объясни, что такое MoE"
```

По умолчанию стоит `temperature=-1` (greedy), чтобы результаты baseline и cipher совпадали один в один.

В `agent.py` сделан свой простой цикл с инструментами `improve_prompt`, `check_constraints` и `finish`. Модель отвечает JSON-вызовом, инструмент выполняется локально, а все запросы к LLM так же идут через `client.ask`:

```bash
python agent.py --key-dir keys --api-key-file api_key.txt --show-trace \
  "Улучши промпт для классификации отзывов"
```

Перед вызовом модели срабатывает базовая проверка `looks_like_injection` - при срабатывании агент сразу возвращает `stopped="blocked"`.

## Eval и основные результаты

Запуск общего eval (20 кейсов по 3 прогона) и eval агента:

```bash
python eval/run_eval.py --mode baseline --base-url http://127.0.0.1:30081 --api-key-file api_key.txt
python eval/run_eval.py --mode cipher --key-dir keys --api-key-file api_key.txt

python eval/run_agent_eval.py --backend fake --runs 3
python eval/run_agent_eval.py --backend live --key-dir keys --api-key-file api_key.txt --runs 3
```

Коротко по итогам live-прогона 18.12 на Q4_K (`g6.xlarge`, L4 24 ГБ, `enable_thinking=False`):
- Основной eval: baseline и cipher показали одинаковые 57/60 (0.95) и совпали посимвольно во всех 60/60 записях.
- Агент live: 15/60 (0.25) - защита от injection сработала 12/12, но на обычных кейсах модель часто упирается в лимит `n_predict=512` и обрезает JSON. Fake-бэкенд для CI дает 20/20.
- Атаки: сравнение весов восстанавливает `token_embd.weight` на 100% (248320/248320).

Подробные таблицы и разбор конкретных провалов вынесены в [REPORT.md](REPORT.md) и [SECURITY.md](SECURITY.md).

## Сервис, Docker, pipeline и тесты

Быстрые команды (все детали и переменные окружения описаны в [PIPELINE.md](PIPELINE.md)):

```bash
# Тесты (34 штуки, без GPU и ключей)
pytest -q

# FastAPI локально
cp .env.example .env
set -a; . ./.env; set +a
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Docker smoke
make docker-smoke

# Pipeline на fixtures (как в CI)
make pipeline
```

Workflow CI лежит в `../.github/workflows/private_prompt-ci.yml`: прогоняет `pytest`, quality gate pipeline на фикстурах с порогом 0.8 и Docker smoke (`/health`, `/version`) без GPU и секретов.

## Ограничения

- Перестановка дает только базовую обфускацию (подробный разбор атак в [SECURITY.md](SECURITY.md)).
- Спецтокены и chat template остаются открытыми.
- Live-прогон сделан на Q4_K (`g6.xlarge`), тк спот `g6e.xlarge` под Q6_K был недоступен или прерывался.
- У live-агента на Q4_K низкий процент прохождения (0.25) из-за многословности модели и обрезки JSON на 512 токенах.
- В репозитории нет реальных ключей, моделей и персональных данных (`keys/`, `*.gguf`, `*.npy`, `.env`, `api_key.txt` в `.gitignore`).
