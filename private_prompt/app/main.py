"""FastAPI-сервис поверх приватного клиента.

POST /ask     - промпт -> ответ через cipher (или baseline)
GET  /health  - healthcheck
GET  /version - версия сервиса и модели
"""

import json
import logging
import time
import uuid
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .backend import BackendError, PrivatePromptBackend
from .settings import Settings


logger = logging.getLogger("private_prompt")
# uvicorn настраивает только свои логгеры, без этого INFO никуда не выводится
if not logger.handlers:
    logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.INFO)


class AskRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8000)
    system: Optional[str] = Field(default=None, max_length=2000)
    n_predict: Optional[int] = Field(default=None, ge=1, le=2048)
    temperature: Optional[float] = Field(default=None, ge=-1.0, le=2.0)


class AskResponse(BaseModel):
    request_id: str
    answer: str
    model_version: str
    prompt_tokens: int
    output_tokens: int
    elapsed: float


def create_app(backend=None, settings=None):
    settings = settings or Settings.from_env()
    app = FastAPI(title="private_prompt", version=settings.service_version)
    app.state.settings = settings
    app.state.backend = backend

    def get_backend():
        if app.state.backend is None:
            app.state.backend = PrivatePromptBackend(settings)
        return app.state.backend

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/version")
    def version():
        return {
            "version": settings.service_version,
            "model_version": settings.model_version,
            "mode": settings.mode,
        }

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest, request: Request):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        if not req.prompt.strip():
            raise HTTPException(status_code=422, detail="empty prompt")

        started = time.perf_counter()
        try:
            result = get_backend().ask(
                req.prompt,
                system=req.system,
                n_predict=req.n_predict,
                temperature=req.temperature,
            )
        except BackendError as exc:
            elapsed = round(time.perf_counter() - started, 3)
            message = str(exc)
            status = (
                504
                if "timed out" in message.lower()
                or "timeout" in message.lower()
                else 502
            )
            logger.warning(
                json.dumps(
                    {
                        "request_id": request_id,
                        "status": status,
                        "elapsed": elapsed,
                        "error": message[:300],
                    },
                    ensure_ascii=False,
                )
            )
            raise HTTPException(
                status_code=status,
                detail={
                    "request_id": request_id,
                    "error": "ошибка модели",
                },
            )

        elapsed = round(time.perf_counter() - started, 3)
        logger.info(
            json.dumps(
                {
                    "request_id": request_id,
                    "status": 200,
                    "elapsed": elapsed,
                    "model_version": settings.model_version,
                    "prompt_tokens": result["prompt_tokens"],
                    "output_tokens": result["output_tokens"],
                },
                ensure_ascii=False,
            )
        )
        return AskResponse(
            request_id=request_id,
            answer=result["answer"],
            model_version=settings.model_version,
            prompt_tokens=result["prompt_tokens"],
            output_tokens=result["output_tokens"],
            elapsed=elapsed,
        )

    return app


app = create_app()
