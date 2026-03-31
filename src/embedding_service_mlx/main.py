import base64
import logging
import struct
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel

from .config import settings
from .dashboard import get_dashboard_html
from .engine import engine
from .metrics import collector, ring_handler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
# ring_handler 挂到根 logger + uvicorn.access（access log 默认不 propagate）
logging.getLogger().addHandler(ring_handler)
logging.getLogger("uvicorn.access").addHandler(ring_handler)
logger = logging.getLogger(__name__)

_CREATED_TS = int(time.time())


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    await engine.start()
    yield
    await engine.stop()


app = FastAPI(
    title="MLX Embedding Server",
    description="Apple Silicon 原生通用向量推理服务，支持任意 MLX embedding 模型，提供 OpenAI 兼容接口。",
    version="0.1.0",
    lifespan=lifespan,
)


# --------------- auth ---------------

_AUTH_PATHS = ("/v1/",)


@app.middleware("http")
async def auth_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
    if settings.api_key and any(request.url.path.startswith(p) for p in _AUTH_PATHS):
        auth = request.headers.get("authorization", "")
        if not auth.startswith("Bearer ") or auth[7:] != settings.api_key:
            return JSONResponse(
                status_code=401,
                content={
                    "error": {
                        "message": "Incorrect API key provided",
                        "type": "invalid_request_error",
                        "code": "invalid_api_key",
                    }
                },
            )
    return await call_next(request)


# --------------- models ---------------


class EmbeddingRequest(BaseModel):
    """OpenAI 兼容的 Embedding 请求体。"""

    input: str | list[str]
    model: str = ""
    encoding_format: str = "float"

    model_config = {"json_schema_extra": {"examples": [{"input": "Hello world", "model": "jina-embeddings-v5"}]}}


class EmbeddingData(BaseModel):
    object: str = "embedding"
    index: int
    embedding: list[float] | str


class UsageInfo(BaseModel):
    prompt_tokens: int
    total_tokens: int


class EmbeddingResponse(BaseModel):
    object: str = "list"
    data: list[EmbeddingData]
    model: str
    usage: UsageInfo


class ErrorDetail(BaseModel):
    message: str
    type: str
    code: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


# --------------- routes ---------------


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def dashboard() -> HTMLResponse:
    """状态监控页。"""
    return HTMLResponse(get_dashboard_html())


@app.post(
    "/v1/embeddings",
    summary="Create embeddings",
    description="将文本转换为向量表示。兼容 OpenAI Embeddings API 格式。",
    tags=["OpenAI Compatible"],
)
async def create_embeddings(req: EmbeddingRequest) -> JSONResponse:
    texts = [req.input] if isinstance(req.input, str) else list(req.input)

    if not texts or all(t == "" for t in texts):
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(
                error=ErrorDetail(
                    message="input must not be empty",
                    type="invalid_request_error",
                    code="invalid_input",
                )
            ).model_dump(),
        )

    try:
        embeddings, total_tokens = await engine.embed(texts)
    except Exception as e:
        logger.exception("Embedding failed: %s", e)
        # error already recorded by inference thread
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error=ErrorDetail(
                    message="Internal server error",
                    type="server_error",
                    code="internal_error",
                )
            ).model_dump(),
        )

    collector.record_request(len(texts), total_tokens)

    data: list[dict] = []
    for i, emb in enumerate(embeddings):
        if req.encoding_format == "base64":
            raw = struct.pack(f"<{len(emb)}f", *emb)
            encoded: str | list[float] = base64.b64encode(raw).decode("ascii")
        else:
            encoded = emb
        data.append(
            {"object": "embedding", "index": i, "embedding": encoded}
        )

    resp = {
        "object": "list",
        "data": data,
        "model": settings.model_short_name,
        "usage": {
            "prompt_tokens": total_tokens,
            "total_tokens": total_tokens,
        },
    }
    return JSONResponse(content=resp)


@app.get(
    "/v1/models",
    summary="List models",
    description="返回可用模型列表。兼容 OpenAI Models API 格式。",
    tags=["OpenAI Compatible"],
)
async def list_models() -> JSONResponse:
    info = engine.model_info
    return JSONResponse(
        content={
            "object": "list",
            "data": [
                {
                    "id": info.get("model_name", settings.model_short_name),
                    "object": "model",
                    "created": _CREATED_TS,
                    "owned_by": info.get("model_owner", "local"),
                    "capabilities": {
                        "dimension": info.get("dimension"),
                        "max_length": info.get("effective_max_length", info.get("max_length")),
                        "pooling": info.get("pooling"),
                        "normalize": info.get("normalize"),
                        "model_type": info.get("model_type"),
                    },
                }
            ],
        }
    )


@app.get("/health", summary="Health check", tags=["Monitoring"])
async def health() -> JSONResponse:
    info = engine.model_info
    return JSONResponse(
        content={
            "status": "ok" if engine.is_ready else "loading",
            "model": info.get("model_name", ""),
            "dimension": info.get("dimension", 0),
            "max_length": info.get("effective_max_length", info.get("max_length", 0)),
            "pooling": info.get("pooling", ""),
        }
    )


@app.get(
    "/v1/model/info",
    summary="Model info",
    description="返回当前模型的完整参数信息，从 config.json 自动提取。",
    tags=["OpenAI Compatible"],
)
async def model_info() -> JSONResponse:
    return JSONResponse(content=engine.model_info)


@app.get("/metrics", summary="Metrics (JSON)", tags=["Monitoring"])
async def metrics_json() -> JSONResponse:
    d = collector.to_dict()
    info = engine.model_info
    d["model_name"] = info.get("model_name", "")
    d["dimension"] = info.get("dimension", 0)
    return JSONResponse(content=d)


@app.get("/logs", summary="Recent logs", tags=["Monitoring"])
async def logs(after: int = -1) -> JSONResponse:
    """返回最近日志，支持 ?after=seq 增量拉取。"""
    return JSONResponse(content=ring_handler.get_lines(after))


@app.get("/metrics/prometheus", summary="Metrics (Prometheus)", tags=["Monitoring"])
async def metrics_prometheus() -> PlainTextResponse:
    return PlainTextResponse(
        content=collector.to_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


if __name__ == "__main__":
    import signal
    import uvicorn

    server = uvicorn.Server(
        uvicorn.Config(
            "embedding_service_mlx.main:app",
            host=settings.host,
            port=settings.port,
            log_level="info",
        )
    )

    def _shutdown(sig: int, frame: object) -> None:
        logger.info("Received signal %s, shutting down...", signal.Signals(sig).name)
        server.should_exit = True

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    server.run()
