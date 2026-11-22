from __future__ import annotations

import asyncio
import hmac
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, Header, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field

from .service_runtime import NanoVllmRuntime, SCHEDULER_POLICIES


@dataclass(frozen=True, slots=True)
class ServiceSettings:
    model: str
    api_key: str | None
    max_model_len: int
    max_num_batched_tokens: int
    max_num_seqs: int

    @classmethod
    def from_env(cls) -> "ServiceSettings":
        model = os.getenv("NANOVLLM_MODEL")
        if not model:
            raise RuntimeError("NANOVLLM_MODEL is required")
        return cls(
            model=model,
            api_key=os.getenv("NANOVLLM_SERVICE_API_KEY"),
            max_model_len=int(os.getenv("NANOVLLM_MAX_MODEL_LEN", "4096")),
            max_num_batched_tokens=int(
                os.getenv("NANOVLLM_MAX_NUM_BATCHED_TOKENS", "2048")
            ),
            max_num_seqs=int(os.getenv("NANOVLLM_MAX_NUM_SEQS", "128")),
        )


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1, max_length=255)
    prompts: list[str] = Field(min_length=1, max_length=100)
    max_tokens: int = Field(ge=1, le=4096)
    temperature: float = Field(gt=1.0e-10, le=2.0)
    scheduler_policy: str = Field(pattern="^(upstream|latency|balanced)$")


def create_app(settings: ServiceSettings | None = None) -> FastAPI:
    configured = settings

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        resolved = configured or ServiceSettings.from_env()
        runtime = await asyncio.to_thread(
            NanoVllmRuntime.load,
            model=resolved.model,
            max_model_len=resolved.max_model_len,
            max_num_batched_tokens=resolved.max_num_batched_tokens,
            max_num_seqs=resolved.max_num_seqs,
        )
        app.state.settings = resolved
        app.state.runtime = runtime
        app.state.generation_lock = asyncio.Lock()
        try:
            yield
        finally:
            await asyncio.to_thread(runtime.close)

    app = FastAPI(
        title="Nano-vLLM mixed scheduler service",
        version="0.1.0",
        lifespan=lifespan,
    )

    def authorize(request: Request, authorization: str | None) -> None:
        expected = request.app.state.settings.api_key
        if expected is None:
            return
        if authorization is None or not hmac.compare_digest(
            authorization,
            f"Bearer {expected}",
        ):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid bearer token")

    @app.get("/health/ready")
    async def ready(request: Request) -> dict[str, object]:
        return {
            "status": "ready",
            "model": request.app.state.settings.model,
            "scheduler_policies": list(SCHEDULER_POLICIES),
        }

    @app.post("/v1/generate-batch")
    async def generate_batch(
        payload: BatchRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, object]:
        authorize(request, authorization)
        try:
            async with request.app.state.generation_lock:
                outputs = await asyncio.to_thread(
                    request.app.state.runtime.generate_batch,
                    model=payload.model,
                    prompts=payload.prompts,
                    max_tokens=payload.max_tokens,
                    temperature=payload.temperature,
                    scheduler_policy=payload.scheduler_policy,
                )
        except ValueError as exception:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exception)) from exception
        return {"outputs": [output.to_dict() for output in outputs]}

    return app


app = create_app()
