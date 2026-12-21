"""Airflow DAG для пайплайна prepare -> evaluate -> validate -> publish.

Запуск ручной (schedule=None), пути и режим задаются через env:
  PIPELINE_CASES, PIPELINE_OUT_DIR, PIPELINE_MIN_SUCCESS,
  PIPELINE_RECORDS_BASELINE / PIPELINE_RECORDS_CIPHER (прогон по файлам без LLM)
  или PIPELINE_LIVE=1 с параметрами LLM_BASE_URL / LLM_API_KEY / LLM_KEY_DIR.
"""

import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(
    os.environ.get("PRIVATE_PROMPT_ROOT", Path(__file__).resolve().parents[1])
)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from airflow import DAG
from airflow.exceptions import AirflowException
from airflow.operators.python import PythonOperator

from pipeline.prepare import run_prepare
from pipeline.evaluate import run_evaluate
from pipeline.validate import run_validate
from pipeline.publish import run_publish


CASES = os.environ.get("PIPELINE_CASES", str(ROOT / "eval" / "cases.jsonl"))
OUT_DIR = os.environ.get("PIPELINE_OUT_DIR", str(ROOT / "artifacts" / "airflow"))
MIN_SUCCESS = float(os.environ.get("PIPELINE_MIN_SUCCESS", "0.8"))
TOLERANCE = float(os.environ.get("PIPELINE_TOLERANCE", "0.0"))
RECORDS_BASELINE = os.environ.get("PIPELINE_RECORDS_BASELINE")
RECORDS_CIPHER = os.environ.get("PIPELINE_RECORDS_CIPHER")
LIVE = os.environ.get("PIPELINE_LIVE", "0") == "1"
BASE_URL = os.environ.get("LLM_BASE_URL")
BASE_URL_BASELINE = os.environ.get("LLM_BASE_URL_BASELINE")
BASE_URL_CIPHER = os.environ.get("LLM_BASE_URL_CIPHER")
API_KEY_FILE = os.environ.get("LLM_API_KEY_FILE")
KEY_DIR = os.environ.get("LLM_KEY_DIR")
TOKENIZER = os.environ.get("LLM_TOKENIZER")
RUNS = int(os.environ.get("PIPELINE_RUNS", "3"))
N_PREDICT = int(os.environ.get("LLM_N_PREDICT", "512"))
TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "-1.0"))
VERSION = os.environ.get("SERVICE_VERSION", "0.1.0")
MODEL_VERSION = os.environ.get("MODEL_VERSION", "unknown")


def _conf(dag_run, name, default):
    # при ручном запуске можно подменить: --conf '{"out_dir": ..., "records_cipher": ...}'
    conf = getattr(dag_run, "conf", None) or {}
    value = conf.get(name)
    if not value:
        return default
    # относительные пути считаем от корня проекта
    return value if os.path.isabs(value) else str(ROOT / value)


def _prepare(dag_run=None):
    return run_prepare(CASES, _conf(dag_run, "out_dir", OUT_DIR))


def _evaluate(mode, dag_run=None):
    return run_evaluate(
        mode,
        _conf(dag_run, "out_dir", OUT_DIR),
        records_path=(
            RECORDS_BASELINE
            if mode == "baseline"
            else _conf(dag_run, "records_cipher", RECORDS_CIPHER)
        ),
        cases_path=CASES,
        live=LIVE,
        base_url=(
            BASE_URL_BASELINE if mode == "baseline" else BASE_URL_CIPHER
        ) or BASE_URL,
        api_key_file=API_KEY_FILE,
        key_dir=KEY_DIR,
        tokenizer=TOKENIZER,
        runs=RUNS,
        n_predict=N_PREDICT,
        temperature=TEMPERATURE,
    )


def _validate(dag_run=None):
    result = run_validate(
        _conf(dag_run, "out_dir", OUT_DIR), min_success=MIN_SUCCESS, tolerance=TOLERANCE
    )
    if not result["passed"]:
        raise AirflowException(
            "quality gate failed: " + "; ".join(result["reasons"])
        )
    return result


def _publish(dag_run=None):
    result = run_publish(
        _conf(dag_run, "out_dir", OUT_DIR), version=VERSION, model_version=MODEL_VERSION
    )
    if not result.get("published"):
        raise AirflowException(
            "publish заблокирован: " + "; ".join(result.get("reasons", []))
        )
    return result


with DAG(
    dag_id="private_prompt_pipeline",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["private_prompt"],
) as dag:
    prepare = PythonOperator(task_id="prepare", python_callable=_prepare)
    evaluate_baseline = PythonOperator(
        task_id="evaluate_baseline",
        python_callable=_evaluate,
        op_kwargs={"mode": "baseline"},
    )
    evaluate_cipher = PythonOperator(
        task_id="evaluate_cipher",
        python_callable=_evaluate,
        op_kwargs={"mode": "cipher"},
    )
    validate = PythonOperator(task_id="validate", python_callable=_validate)
    publish = PythonOperator(task_id="publish", python_callable=_publish)

    prepare >> [evaluate_baseline, evaluate_cipher] >> validate >> publish
