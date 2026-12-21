import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DAG_PATH = ROOT / "dags" / "private_prompt_dag.py"
FIXTURES = ROOT / "tests" / "fixtures"
CASES = ROOT / "eval" / "cases.jsonl"


class FakeDAG:
    active = None

    def __init__(
        self,
        dag_id,
        schedule=None,
        start_date=None,
        catchup=False,
        tags=None,
        **kwargs,
    ):
        self.dag_id = dag_id
        self.schedule = schedule
        self.start_date = start_date
        self.catchup = catchup
        self.tags = tags or []
        self.tasks = {}

    def __enter__(self):
        FakeDAG.active = self
        return self

    def __exit__(self, exc_type, exc, tb):
        FakeDAG.active = None
        return False


class FakeTaskList:
    def __init__(self, tasks):
        self.tasks = list(tasks)

    def __rshift__(self, other):
        if isinstance(other, (list, tuple)):
            targets = list(other)
            for task in self.tasks:
                for target in targets:
                    task._add_downstream(target)
            return FakeTaskList(targets)
        for task in self.tasks:
            task._add_downstream(other)
        return other


class FakePythonOperator:
    def __init__(
        self,
        task_id,
        python_callable=None,
        op_kwargs=None,
        dag=None,
        **kwargs,
    ):
        self.task_id = task_id
        self.python_callable = python_callable
        self.op_kwargs = op_kwargs or {}
        self.upstream = set()
        self.downstream = set()
        self.dag = dag or FakeDAG.active
        if self.dag is not None:
            self.dag.tasks[task_id] = self

    def _add_downstream(self, other):
        self.downstream.add(other)
        other.upstream.add(self)

    def __rshift__(self, other):
        if isinstance(other, (list, tuple)):
            targets = list(other)
            for target in targets:
                self._add_downstream(target)
            return FakeTaskList(targets)
        self._add_downstream(other)
        return other


def install_fake_airflow(monkeypatch):
    FakeDAG.active = None

    class AirflowException(Exception):
        pass

    airflow = types.ModuleType("airflow")
    airflow.__path__ = []
    airflow.DAG = FakeDAG

    exceptions = types.ModuleType("airflow.exceptions")
    exceptions.AirflowException = AirflowException

    operators = types.ModuleType("airflow.operators")
    operators.__path__ = []

    python = types.ModuleType("airflow.operators.python")
    python.PythonOperator = FakePythonOperator

    airflow.exceptions = exceptions
    airflow.operators = operators
    operators.python = python

    monkeypatch.setitem(sys.modules, "airflow", airflow)
    monkeypatch.setitem(sys.modules, "airflow.exceptions", exceptions)
    monkeypatch.setitem(sys.modules, "airflow.operators", operators)
    monkeypatch.setitem(sys.modules, "airflow.operators.python", python)
    return AirflowException


def set_pipeline_env(monkeypatch, tmp_path, cipher_fixture):
    out_dir = tmp_path / "out"
    monkeypatch.setenv("PIPELINE_OUT_DIR", str(out_dir))
    monkeypatch.setenv("PIPELINE_CASES", str(CASES))
    monkeypatch.setenv(
        "PIPELINE_RECORDS_BASELINE", str(FIXTURES / "eval_baseline.jsonl")
    )
    monkeypatch.setenv("PIPELINE_RECORDS_CIPHER", str(cipher_fixture))
    monkeypatch.setenv("PIPELINE_MIN_SUCCESS", "0.8")
    monkeypatch.setenv("PIPELINE_TOLERANCE", "0.0")
    monkeypatch.delenv("PIPELINE_LIVE", raising=False)
    return out_dir


def load_dag_module(name):
    spec = importlib.util.spec_from_file_location(name, DAG_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dag_wires_tasks_in_expected_order(monkeypatch, tmp_path):
    install_fake_airflow(monkeypatch)
    set_pipeline_env(monkeypatch, tmp_path, FIXTURES / "eval_cipher.jsonl")

    module = load_dag_module("private_prompt_dag_wiring")
    dag = module.dag

    assert isinstance(dag, FakeDAG)
    assert dag.dag_id == "private_prompt_pipeline"
    assert dag.schedule is None
    assert set(dag.tasks) == {
        "prepare",
        "evaluate_baseline",
        "evaluate_cipher",
        "validate",
        "publish",
    }

    prepare = dag.tasks["prepare"]
    evaluate_baseline = dag.tasks["evaluate_baseline"]
    evaluate_cipher = dag.tasks["evaluate_cipher"]
    validate = dag.tasks["validate"]
    publish = dag.tasks["publish"]

    assert prepare.downstream == {evaluate_baseline, evaluate_cipher}
    assert evaluate_baseline.downstream == {validate}
    assert evaluate_cipher.downstream == {validate}
    assert validate.downstream == {publish}
    assert publish.downstream == set()

    assert prepare.upstream == set()
    assert evaluate_baseline.upstream == {prepare}
    assert evaluate_cipher.upstream == {prepare}
    assert validate.upstream == {evaluate_baseline, evaluate_cipher}
    assert publish.upstream == {validate}


def test_validate_raises_airflow_exception_when_gate_blocked(
    monkeypatch, tmp_path
):
    airflow_exception = install_fake_airflow(monkeypatch)
    out_dir = set_pipeline_env(
        monkeypatch, tmp_path, FIXTURES / "eval_cipher_blocked.jsonl"
    )

    module = load_dag_module("private_prompt_dag_blocked")
    module._prepare()
    module._evaluate("baseline")
    module._evaluate("cipher")

    with pytest.raises(airflow_exception) as excinfo:
        module._validate()

    assert "quality gate" in str(excinfo.value)
    assert not (out_dir / "published.json").exists()


def test_dag_conf_overrides_out_dir(monkeypatch, tmp_path):
    install_fake_airflow(monkeypatch)
    spec = importlib.util.spec_from_file_location("dag_conf", DAG_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    run = types.SimpleNamespace(conf={"out_dir": str(tmp_path)})
    assert mod._conf(run, "out_dir", "x") == str(tmp_path)
    assert mod._conf(None, "out_dir", "x") == "x"
    rel = types.SimpleNamespace(conf={"out_dir": "artifacts/b"})
    assert mod._conf(rel, "out_dir", "x") == str(mod.ROOT / "artifacts/b")
