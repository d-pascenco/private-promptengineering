# private_prompt

Проект по приватному инференсу локальной LLM через перестановку token id: клиент, агент с инструментами, eval, анализ атак и полный MLOps-пайплайн.

Работает на своей локальной модели без платных облачных API. Для быстрой проверки без видеокарты используется маленькая Qwen2.5-0.5B, а живые прогоны я делал на спотовой GPU-ноде в AWS из корня репозитория.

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
- `tests/` - 37 автотестов (перестановка, клиент, eval, агент, атаки, API, pipeline, DAG, MLflow).
- `artifacts/live/`, `artifacts/airflow_live/` - сохраненные результаты live-прогона и Airflow.

Остальные подробности вынес в отдельные файлы:
- [REPORT.md](REPORT.md) - отчет по результатам, метрикам и разбор ошибок агента.
- [PIPELINE.md](PIPELINE.md) - запуск сервиса, Docker, pipeline, MLflow, Airflow и CI.
- [DEPLOY.md](DEPLOY.md) - способы деплоя `permuted.gguf` на спот-ноду, частые сбои и откат.
- [SECURITY.md](SECURITY.md) - модель угроз, атаки и цифры по ним.
- [project_passport.md](project_passport.md) - паспорт проекта.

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

Переставляются только обычные токены (`token_type == 1`), файлы `keys/` и `*.gguf` в `.gitignore`. Для 24-ГБ варианта (Q4_K) `permuted.gguf` можно собрать прямо на ноде тем же seed, чтобы не гнать 20+ ГБ по Tailscale. Так я делал на live-прогонах, но seed тогда оказывается на ноде - подробнее в [DEPLOY.md](DEPLOY.md) (раздел 4) и [SECURITY.md](SECURITY.md).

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

С флагом `--lang en` агент отвечает на английском (в этом режиме записаны гифки ниже), eval в отчете считался на русском.

## Eval и основные результаты

Запуск общего eval (20 кейсов по 3 прогона) и eval агента:

```bash
python eval/run_eval.py --mode baseline --base-url http://127.0.0.1:30081 --api-key-file api_key.txt
python eval/run_eval.py --mode cipher --key-dir keys --api-key-file api_key.txt

python eval/run_agent_eval.py --backend fake --runs 3
python eval/run_agent_eval.py --backend live --key-dir keys --api-key-file api_key.txt --runs 3 --n-predict 1500
```

Коротко по итогам live-прогона 18.12 на Q4_K (`g6.xlarge`, L4 24 ГБ, `enable_thinking=False`):
- основной eval: baseline и cipher показали одинаковые 57/60 (0.95) и совпали посимвольно во всех 60/60 записях.
- агент live: 18.12 вышло 15/60 (0.25) - на `n_predict=512` модель часто обрезала JSON. 21.12 с `--n-predict 1500` стало 26/60 (0.43), а после правок системного промпта и `finish` - 33/60 (0.55). Защита от injection в обоих случаях 12/12. Fake-бэкенд для CI дает 20/20.
- повторный cipher-eval 21.12 на новой ноде снова дал 57/60 (0.95), падает тот же `task_03`.
- атаки: сравнение весов восстанавливает `token_embd.weight` на 100% (248320/248320).

Подробные таблицы и разбор конкретных провалов вынесены в [REPORT.md](REPORT.md) и [SECURITY.md](SECURITY.md).

## Сервис, Docker, pipeline и тесты

Быстрые команды (все детали и переменные окружения описаны в [PIPELINE.md](PIPELINE.md)):

```bash
# Тесты (37 штук, без GPU и ключей)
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

## Демо

Записал полный прогон на настоящей спот-ноде 21.12 ([смотреть полностью на YouTube](https://youtu.be/xC3aZKZ78Pg)) и порезал на короткие гифки (они ускорены). На этом прогоне `permuted.gguf` собирался прямо на ноде (`k8s/llm-permuted-onnode-24g.yaml`), минусы этого способа расписал в [SECURITY.md](SECURITY.md).

Аренда спот-ноды: в eu-north-1 мест не было, нода поднялась в us-east-2, дальше качается модель.
![](docs/demo/1_spot_node.gif)

Приватный запрос через клиент: на ноду уходят только переставленные id.
![](docs/demo/2_private_request.gif)

Агент с инструментами, лимит шагов и заблокированный prompt injection.
![](docs/demo/3_agent.gif)

Если отправить запрос на ноду в обход клиента - модель отвечает мусором. Потом атаки на перестановку.
![](docs/demo/4_raw_and_security.gif)

MLflow: сравнение baseline и cipher, артефакты и реестр моделей.
![](docs/demo/5_mlflow.gif)

Airflow: успешный, повторный и заблокированный quality gate запуск.
![](docs/demo/6_airflow.gif)

FastAPI: версия, ответ с request_id и ошибка на пустой промпт.
![](docs/demo/7_fastapi.gif)

Docker smoke, откат на прошлую версию модели и выключение ноды.
![](docs/demo/8_docker_down.gif)

## Ограничения

- перестановка дает только базовую обфускацию (подробный разбор атак в [SECURITY.md](SECURITY.md)).
- спецтокены и chat template остаются открытыми.
- live-прогон сделан на Q4_K (`g6.xlarge`), тк спот `g6e.xlarge` под Q6_K был недоступен или прерывался.
- у live-агента на Q4_K результат пока средний (0.55 после правок) - модель пишет слишком длинные промпты и заваливает лимиты по словам.
- в репозитории нет реальных ключей, моделей и персональных данных (`keys/`, `*.gguf`, `*.npy`, `.env`, `api_key.txt` в `.gitignore`).
