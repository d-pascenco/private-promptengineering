# Деплой permuted-модели на спотовую ноду

Здесь описаны три способа доставить готовый `permuted.gguf` на GPU-ноду в AWS, при них ключи `keys/` на ноду не попадают. Есть еще четвертый (сборка прямо на ноде) - он быстрее, но на ноду тогда уходит seed, про это раздел 4.

По умолчанию манифесты рассчитаны на Q6_K и `g6e.xlarge` (48 ГБ). Для 24-ГБ нод (`g5`/`g6.xlarge`) есть отдельные манифесты `k8s/llm-permuted-24g.yaml` и `k8s/llm-baseline-24g.yaml` под Q4_K (на них я делал live-прогоны 18.12 и 21.12, когда `g6e` не выдавались).

## 1. Через приватный Hugging Face (самый удобный способ)

Заливаем файл в приватный репозиторий:

```bash
cd private_prompt
HF_REPO=user/private-repo ./upload_model.sh
```

Дальше в корневом `config.env` прописываем:

```dotenv
MODEL_REPO=user/private-repo
MODEL_FILE=permuted.gguf
```

Остается убедиться, что у секрета `hf-token` в кластере есть права на чтение этого репо, и поднять ноду штатным способом:

```bash
cd ..
./gpu apply
./gpu up
```

Здесь работает стандартный `k8s/llm.yaml` с `--hf-repo`/`--hf-file`, никаких ручных манифестов не нужно.

## 2. Через приватный S3

```bash
S3_BUCKET=my-bucket ./upload_model.sh
```

Ноде понадобится право `s3:GetObject` (или presigned URL). В манифесте указан `--model /models/permuted.gguf`, а сам файл перед стартом забирает initContainer `fetch-model`. Готовый пример уже лежит в `k8s/llm-permuted.yaml` (ссылка берется из k8s-секрета `model-url`).

## 3. Раздача с локального хоста по Tailscale (без облачного хранилища)

Так как спот-нода сама подключается в мой tailnet, модель можно раздать прямо с локального хоста без промежуточной загрузки в облако:

```bash
# Терминал 1
cd private_prompt
./serve_model.sh permuted.gguf
# Скрипт выведет адрес вида http://<tailscale-ip>:8000/permuted.gguf
```

```bash
# Терминал 2
cd private_prompt
MODEL_URL=http://<tailscale-ip>:8000/permuted.gguf ./deploy_permuted.sh
cd ..
./gpu up
```

`deploy_permuted.sh` создает секрет `model-url` и применяет `k8s/llm-permuted.yaml` (для 24-ГБ ноды можно передать `MANIFEST=k8s/llm-permuted-24g.yaml`). При старте initContainer скачает файл в `/opt/dlami/nvme/models/permuted.gguf`, если его там еще нет.

Пара важных моментов:
- команда `./gpu apply` перезатирает `deploy/llm` штатным `k8s/llm.yaml` (HF-модель). После `deploy_permuted.sh` можно спокойно пользоваться `./gpu up`, `./gpu down`, `./gpu status` и `./gpu logs`, но не `./gpu apply`.
- если спот-ноду пересоздали, ее локальный NVMe пустой - initContainer скачает модель заново.
- на live-прогонах я в итоге не стал перегонять 20+ ГБ по локальному каналу через Tailscale и собирал `permuted.gguf` прямо на ноде - это отдельный способ, он ниже в разделе 4.
- в `k8s/llm-permuted.yaml` флаг MTP выключен; после проверки его можно вернуть (`--spec-type draft-mtp --spec-draft-n-max 6`).

## 4. Сборка прямо на ноде (быстро, но seed уходит на ноду)

Нода сама качает обычный Q4_K с Hugging Face (21.7 ГБ), initContainer `permute` ставит `numpy` и `gguf` и прогоняет `permute_gguf.py` с seed из секрета. Потом сверяет sha256 получившегося `perm.npy` с локальным `keys/perm.npy` - если не совпало, под не стартует (иначе клиент получал бы мусор). В логах это строка `permutation matches the local key`.

```bash
cd private_prompt
export KUBECONFIG=$HOME/.kube/spot-llm.yaml
kubectl create configmap permute-script --from-file=permute_gguf.py \
  --dry-run=client -o yaml | kubectl apply -f -
kubectl create secret generic permute-seed \
  --from-literal=seed="$(jq -r .seed keys/meta.json)" \
  --from-literal=hash="$(sha256sum keys/perm.npy | cut -d' ' -f1)" \
  --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -f k8s/llm-permuted-onnode-24g.yaml
cd ..
./gpu up
```

Минус тут серьезный: seed лежит в секрете кластера и виден на ноде, а по нему `pi` восстанавливается целиком. По модели угроз из [SECURITY.md](SECURITY.md) это то же самое, что отдать ключ провайдеру. Я так делал на live-прогонах 18.12 и 21.12, чтобы не гнать 22 ГБ с ноутбука при каждой аренде. Для реальной работы лучше способы 1-3, а после такого прогона ключ стоит считать засвеченным и сгенерировать новый (`permute_gguf.py` без `--seed`).

## Проверка после старта

```bash
cd ..
./gpu status
./gpu logs
./gpu key
```

Сохраняем ключ в `api_key.txt` (он в `.gitignore`) и проверяем клиент + eval:

```bash
cd private_prompt
python client.py --key-dir keys --api-key-file api_key.txt "Привет, кто ты?"
python eval/run_eval.py --mode baseline --api-key-file api_key.txt
python eval/run_eval.py --mode cipher --key-dir keys --api-key-file api_key.txt
```

## Частые сбои

- если `initContainer fetch-model` не качает, проверь, что `serve_model.sh` слушает именно Tailscale IP и ссылка открывается с локального хоста.
- ошибка `curl: (22) 404` обычно означает опечатку в имени файла внутри `MODEL_URL` (точный адрес печатает `serve_model.sh`).
- под долго висит в `ContainerCreating` - смотри `./gpu status` и `kubectl describe pod -l app=llm`, чаще всего еще идет скачивание весов или спот еще не выделили.
- OOM на 24-ГБ карте: для `g5`/`g6.xlarge` нужно брать Q4_K и манифест `k8s/llm-permuted-24g.yaml` (2 слота, CTX 32768, `-ub 256`).
- логи сервера: `llama-server` получает только массив id, но подробное логирование запросов лучше все равно не включать.

## Откат

Если новая сборка модели или манифест сломали smoke или eval:
1. Вернуть предыдущие `MODEL_FILE`/`INSTANCE_TYPES` в `config.env` или прежний манифест из `k8s/`.
2. Применить его (`./deploy_permuted.sh` или `kubectl apply -f ...`) и снова поднять `./gpu up`.
3. Повторить проверку через `client.py` и `eval/run_eval.py`.
