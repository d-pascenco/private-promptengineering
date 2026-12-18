PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)

.PHONY: test service pipeline agent-eval docker docker-smoke

test:
	$(PYTHON) -m pytest -q

service:
	$(PYTHON) -m uvicorn app.main:app --host 0.0.0.0 --port 8000

pipeline:
	$(PYTHON) pipeline/run_pipeline.py \
		--cases eval/cases.jsonl \
		--records-baseline tests/fixtures/eval_baseline.jsonl \
		--records-cipher tests/fixtures/eval_cipher.jsonl \
		--out-dir artifacts/ci --min-success 0.8

agent-eval:
	$(PYTHON) eval/run_agent_eval.py --backend fake \
		--cases eval/agent_cases.jsonl --runs 1 \
		--out artifacts/agent_eval.jsonl \
		--summary artifacts/agent_eval_summary.json

docker:
	docker build -t private-prompt:0.1.0 .

docker-smoke: docker
	@set -e; \
	docker rm -f private-prompt-smoke >/dev/null 2>&1 || true; \
	docker run -d --name private-prompt-smoke -p 18001:8000 private-prompt:0.1.0 >/dev/null; \
	trap 'docker rm -f private-prompt-smoke >/dev/null 2>&1 || true' EXIT; \
	sleep 2; \
	curl -fsS http://127.0.0.1:18001/health; echo; \
	curl -fsS http://127.0.0.1:18001/version; echo
