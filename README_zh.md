# MLX Embedding Server

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**[English](README.md)**

Apple Silicon 原生高性能通用向量推理服务，基于 [MLX](https://github.com/ml-explore/mlx)，兼容 OpenAI API。只需修改一个环境变量即可加载**任意** MLX embedding 模型，无需改代码。

## 特性

- **通用模型支持** — 自动从 `config.json` 发现模型类、pooling 策略、输出维度
- **OpenAI 兼容 API** — 直接替代 `/v1/embeddings` 和 `/v1/models`
- **动态 Batching** — 在时间窗口内自动聚合请求，最大化 GPU 利用率
- **Metal GPU 原生** — Apple Silicon 零拷贝推理（M1/M2/M3/M4）
- **实时仪表盘** — `GET /` 查看实时指标，自动刷新
- **Prometheus 指标** — `GET /metrics/prometheus` 对接监控
- **API 鉴权** — 可选 Bearer token 鉴权（仅 `/v1/*` 端点）
- **Swagger UI** — `GET /docs` 交互式 API 文档

## 快速开始

```bash
# 安装依赖
uv sync

# 启动服务（默认模型：Jina v5 small）
uv run python -m embedding_service_mlx.main

# 或使用启动脚本
./run.sh
```

服务启动在 `http://localhost:9100`，浏览器打开即可看到实时仪表盘。

## 使用示例

### 单条请求

```bash
curl http://localhost:9100/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": "你好世界", "model": "any"}'
```

### 批量请求

```bash
curl http://localhost:9100/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": ["第一条文本", "第二条文本", "第三条文本"]}'
```

### 响应格式（OpenAI 兼容）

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

## 切换模型

修改 `MODEL_ID` 环境变量即可：

```bash
# HuggingFace 模型 ID
MODEL_ID=jinaai/jina-embeddings-v5-text-small-retrieval-mlx uv run python -m embedding_service_mlx.main

# 任意 HuggingFace 上的 MLX embedding 模型
MODEL_ID=your-org/your-mlx-embedding-model uv run python -m embedding_service_mlx.main

# 本地模型路径（绝对路径）
MODEL_ID=/Users/you/models/my-embedding-model uv run python -m embedding_service_mlx.main
```

### 模型存储

- **HuggingFace ID**：模型下载后缓存在 `~/.cache/huggingface/hub/`（目录格式：`models--<org>--<name>`）。首次运行自动下载，后续使用缓存。
- **本地路径**：将绝对路径直接作为 `MODEL_ID` 传入。目录下需包含 `model.py`、`config.json` 和 `*.safetensors` 文件。

引擎自动完成：
- 从 `model.py` 发现模型类（优先含 "Embedding" 的类）
- 从 `config.json` 读取维度和最大长度
- 根据架构检测 pooling 策略（last-token / CLS / mean）
- 探测模型输出形状，判断是否自带 pooling

## 配置说明

所有配置通过环境变量或 `.env` 文件设置：

```bash
cp .env.example .env
```

### 模型参数

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `MODEL_ID` | `jinaai/jina-embeddings-v5-text-small-retrieval-mlx` | HuggingFace 模型 ID 或本地路径 |
| `MAX_LENGTH` | `8192` | 最大 token 数（自动适配模型上限） |
| `NORMALIZE` | `true` | L2 归一化 |
| `MATRYOSHKA_DIM` | `0` | Matryoshka 降维，0 = 不截断 |
| `DTYPE` | `float16` | 推理精度 |
| `POOLING` | `auto` | pooling 策略：`auto` / `mean` / `last` / `cls` |

### 性能参数

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `MAX_BATCH_SIZE` | `32` | 单次推理最大文本数 |
| `BATCH_TIMEOUT_MS` | `10` | 动态 batching 等待时间（毫秒） |

### 服务参数

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `HOST` | `0.0.0.0` | 监听地址 |
| `PORT` | `9100` | 监听端口 |
| `API_KEY` | *（空）* | 设置后开启 Bearer token 鉴权（仅 `/v1/*`） |

## API 端点

| 端点 | 方法 | 说明 |
|------|------|------|
| `/` | GET | 实时监控仪表盘 |
| `/v1/embeddings` | POST | 生成向量（OpenAI 兼容） |
| `/v1/models` | GET | 模型列表（OpenAI 兼容） |
| `/v1/model/info` | GET | 完整模型参数（自动检测） |
| `/health` | GET | 健康检查 |
| `/metrics` | GET | JSON 格式指标 |
| `/metrics/prometheus` | GET | Prometheus 格式指标 |
| `/logs` | GET | 最近日志（支持 `?after=seq` 增量拉取） |
| `/docs` | GET | Swagger UI |

## 鉴权

默认关闭。开启方式：

```bash
API_KEY=your-secret-key uv run python -m embedding_service_mlx.main
```

客户端调用：

```bash
curl http://localhost:9100/v1/embeddings \
  -H "Authorization: Bearer your-secret-key" \
  -H "Content-Type: application/json" \
  -d '{"input": "你好"}'
```

仅 `/v1/*` 路径需要鉴权，仪表盘、健康检查、指标端点不受限。

## 架构

```
HTTP 请求 (FastAPI async)
        |
        v
  queue.SimpleQueue  <-- 并发请求在此排队
        |
        v
  推理线程 (单线程, daemon)
  |  动态 batching: 积满 MAX_BATCH_SIZE 条
  |  或超过 BATCH_TIMEOUT_MS 毫秒，取先到者
        |
        v
  MLX model.encode(batch) --> Metal GPU
        |
        v
  asyncio.Future.set_result --> 各请求拿到结果
```

## 性能测试

```bash
# 基础性能测试
uv run python tests/bench.py

# 全功能测试（功能 + 边界 + 压力，93 项）
uv run python tests/test_full.py

# 5 分钟混合负载稳定性测试
uv run python tests/stress_5min.py --duration 300
```

## 环境要求

- **Apple Silicon** Mac（M1/M2/M3/M4）
- Python 3.12+
- [uv](https://docs.astral.sh/uv/) 包管理器

## 项目结构

```
embedding-service-mlx/
├── src/
│   └── embedding_service_mlx/
│       ├── __init__.py
│       ├── main.py         # FastAPI 入口 + 路由 + Swagger
│       ├── engine.py       # 通用推理引擎（模型发现、动态 batching）
│       ├── config.py       # 环境变量配置
│       ├── metrics.py      # 指标收集 + Prometheus 导出 + 日志环形缓冲
│       └── dashboard.py    # 内嵌 HTML 仪表盘
├── tests/
│   ├── bench.py            # 性能测试脚本
│   ├── test_full.py        # 全功能测试（93 项）
│   └── stress_5min.py      # 稳定性压力测试
├── pyproject.toml          # uv 依赖管理
├── .env.example            # 配置模板
└── run.sh                  # 一键启动脚本
```

## 许可证

MIT
