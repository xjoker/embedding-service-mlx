# MLX Embedding Server

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**[中文文档](README_zh.md)**

A high-performance, OpenAI-compatible embedding server running natively on Apple Silicon via [MLX](https://github.com/ml-explore/mlx). Load **any** MLX embedding model with a single environment variable — no code changes required.

## Features

- **Universal model support** — auto-discovers model class, pooling strategy, and dimensions from `config.json`
- **OpenAI-compatible API** — drop-in replacement for `/v1/embeddings` and `/v1/models`
- **Dynamic batching** — accumulates requests within a time window to maximize GPU throughput
- **Metal GPU native** — zero-copy inference on Apple Silicon (M1/M2/M3/M4)
- **Live dashboard** — real-time metrics at `GET /` with auto-refresh
- **Prometheus metrics** — `GET /metrics/prometheus` for monitoring integration
- **API key auth** — optional Bearer token authentication on `/v1/*` endpoints
- **Swagger UI** — interactive API docs at `GET /docs`

## Quick Start

```bash
# Install dependencies
uv sync

# Start server (default model: Jina v5 small)
uv run python -m embedding_service_mlx.main

# Or use the convenience script
./run.sh
```

The server starts at `http://localhost:9100`. Open it in a browser to see the live dashboard.

## Usage

### Embedding Request

```bash
curl http://localhost:9100/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello world", "model": "any"}'
```

### Batch Request

```bash
curl http://localhost:9100/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": ["First text", "Second text", "Third text"]}'
```

### Response (OpenAI format)

```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [0.012, -0.034, ...]}
  ],
  "model": "jina-embeddings-v5-text-small-retrieval-mlx",
  "usage": {"prompt_tokens": 4, "total_tokens": 4}
}
```

## Switching Models

Just change the `MODEL_ID` environment variable:

```bash
# HuggingFace model ID
MODEL_ID=jinaai/jina-embeddings-v5-text-small-retrieval-mlx uv run python -m embedding_service_mlx.main

# Any other MLX embedding model from HuggingFace
MODEL_ID=your-org/your-mlx-embedding-model uv run python -m embedding_service_mlx.main

# Local model path (absolute path)
MODEL_ID=/Users/you/models/my-embedding-model uv run python -m embedding_service_mlx.main
```

### Model Storage

- **HuggingFace ID**: Models are downloaded and cached at `~/.cache/huggingface/hub/` (format: `models--<org>--<name>`). First run downloads automatically; subsequent runs use the cache.
- **Local path**: Pass an absolute path directly as `MODEL_ID`. The directory must contain `model.py`, `config.json`, and `*.safetensors` files.

The engine automatically:
- Discovers the model class from `model.py`
- Reads dimensions and max length from `config.json`
- Detects pooling strategy (last-token / CLS / mean) based on architecture
- Probes model output shape to determine if pooling is built-in

## Configuration

All settings via environment variables (or `.env` file). Copy `.env.example` to get started:

```bash
cp .env.example .env
```

### Model

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_ID` | `jinaai/jina-embeddings-v5-text-small-retrieval-mlx` | HuggingFace model ID or local path |
| `MAX_LENGTH` | `8192` | Max token length (auto-capped to model limit) |
| `NORMALIZE` | `true` | L2 normalization |
| `MATRYOSHKA_DIM` | `0` | Truncate to dimension (0 = full) |
| `DTYPE` | `float16` | Inference precision |
| `POOLING` | `auto` | Pooling strategy: `auto` / `mean` / `last` / `cls` |

### Performance

| Variable | Default | Description |
|----------|---------|-------------|
| `MAX_BATCH_SIZE` | `32` | Max texts per inference batch |
| `BATCH_TIMEOUT_MS` | `10` | Batching window in milliseconds |

### Server

| Variable | Default | Description |
|----------|---------|-------------|
| `HOST` | `0.0.0.0` | Listen address |
| `PORT` | `9100` | Listen port |
| `API_KEY` | *(empty)* | Set to enable Bearer token auth on `/v1/*` |

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Live dashboard with real-time metrics |
| `/v1/embeddings` | POST | Create embeddings (OpenAI compatible) |
| `/v1/models` | GET | List available models (OpenAI compatible) |
| `/v1/model/info` | GET | Full model parameters (auto-detected) |
| `/health` | GET | Health check |
| `/metrics` | GET | JSON metrics |
| `/metrics/prometheus` | GET | Prometheus text format metrics |
| `/logs` | GET | Recent logs (supports `?after=seq` for polling) |
| `/docs` | GET | Swagger UI |

## Authentication

Disabled by default. To enable:

```bash
API_KEY=your-secret-key uv run python -m embedding_service_mlx.main
```

Client usage:

```bash
curl http://localhost:9100/v1/embeddings \
  -H "Authorization: Bearer your-secret-key" \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello"}'
```

Only `/v1/*` paths require auth. Dashboard, health, and metrics remain open.

## Architecture

```
HTTP requests (FastAPI async)
        |
        v
  queue.SimpleQueue  <-- concurrent requests queue here
        |
        v
  Inference Thread (single, daemon)
  |  Dynamic batching: collect up to MAX_BATCH_SIZE
  |  or wait BATCH_TIMEOUT_MS, whichever comes first
        |
        v
  MLX model.encode(batch) --> Metal GPU
        |
        v
  asyncio.Future.set_result --> each request gets its result
```

## Benchmarking

```bash
# Basic performance test
uv run python tests/bench.py

# Full test suite (functional + boundary + stress)
uv run python tests/test_full.py

# 5-minute mixed load stability test
uv run python tests/stress_5min.py --duration 300
```

## Requirements

- **Apple Silicon** Mac (M1/M2/M3/M4)
- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager

## Project Structure

```
embedding-service-mlx/
├── src/
│   └── embedding_service_mlx/
│       ├── __init__.py
│       ├── main.py         # FastAPI app + routes + Swagger
│       ├── engine.py       # Universal inference engine (model discovery, batching)
│       ├── config.py       # Environment-based configuration
│       ├── metrics.py      # Metrics collector + Prometheus export + log ring buffer
│       └── dashboard.py    # Embedded HTML dashboard
├── tests/
│   ├── bench.py            # Performance benchmark
│   ├── test_full.py        # Full test suite (93 tests)
│   └── stress_5min.py      # Stability stress test
├── pyproject.toml          # uv dependency management
├── .env.example            # Configuration template
└── run.sh                  # Quick start script
```

## License

MIT
