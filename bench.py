"""
基础性能测试脚本。

用法：
    uv run python bench.py                    # 默认参数
    uv run python bench.py --url http://localhost:9100 --total 200 --concurrency 10
"""

import argparse
import asyncio
import json
import logging
import statistics
import time

import httpx

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# 测试文本样本（不同长度）
SAMPLES_SHORT = [
    "Hello world",
    "The quick brown fox jumps over the lazy dog",
    "Machine learning is a subset of artificial intelligence",
]
SAMPLES_MEDIUM = [
    "Embedding models convert text into dense vector representations that capture semantic meaning. "
    "These vectors can be used for similarity search, clustering, and classification tasks. "
    "Modern embedding models like Jina v5 support Matryoshka representations for flexible dimensionality."
] * 2
SAMPLES_LONG = [
    "Natural language processing has evolved significantly over the past decade. "
    "From traditional bag-of-words models to transformer-based architectures, "
    "the field has seen remarkable improvements in understanding and generating human language. "
    "Pre-trained language models like BERT, GPT, and their successors have revolutionized "
    "how we approach tasks such as text classification, named entity recognition, "
    "question answering, and machine translation. The emergence of instruction-tuned models "
    "has further expanded the capabilities of these systems, enabling them to follow "
    "complex instructions and generate coherent, contextually appropriate responses. "
    "As the field continues to advance, we see increasing focus on efficiency, "
    "multilingual capabilities, and the ability to process longer contexts."
] * 3


async def bench_single(
    client: httpx.AsyncClient,
    url: str,
    texts: list[str],
    label: str,
) -> dict:
    """单次请求测试，返回延迟和结果信息。"""
    payload = {"input": texts, "model": "test"}
    t0 = time.perf_counter()
    resp = await client.post(f"{url}/v1/embeddings", json=payload)
    latency = time.perf_counter() - t0
    resp.raise_for_status()
    data = resp.json()
    n_embeddings = len(data["data"])
    dim = len(data["data"][0]["embedding"]) if n_embeddings > 0 else 0
    tokens = data["usage"]["total_tokens"]
    return {
        "label": label,
        "latency_ms": round(latency * 1000, 2),
        "n_texts": len(texts),
        "n_embeddings": n_embeddings,
        "dimension": dim,
        "tokens": tokens,
    }


async def bench_throughput(
    client: httpx.AsyncClient,
    url: str,
    total: int,
    concurrency: int,
    batch_size: int,
) -> dict:
    """吞吐量测试：并发发送 total 个请求。"""
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    errors = 0
    text = "This is a throughput benchmark text for measuring requests per second."
    payload = {"input": [text] * batch_size, "model": "test"}

    async def _one() -> None:
        nonlocal errors
        async with sem:
            t0 = time.perf_counter()
            try:
                resp = await client.post(
                    f"{url}/v1/embeddings", json=payload
                )
                resp.raise_for_status()
                latencies.append(time.perf_counter() - t0)
            except Exception:
                errors += 1

    t_start = time.perf_counter()
    await asyncio.gather(*[_one() for _ in range(total)])
    total_time = time.perf_counter() - t_start

    if not latencies:
        return {"error": "All requests failed", "errors": errors}

    latencies_ms = [l * 1000 for l in latencies]
    return {
        "total_requests": total,
        "successful": len(latencies),
        "errors": errors,
        "concurrency": concurrency,
        "batch_size": batch_size,
        "total_time_s": round(total_time, 2),
        "rps": round(len(latencies) / total_time, 2),
        "texts_per_second": round(len(latencies) * batch_size / total_time, 2),
        "latency_avg_ms": round(statistics.mean(latencies_ms), 2),
        "latency_p50_ms": round(statistics.median(latencies_ms), 2),
        "latency_p95_ms": round(
            sorted(latencies_ms)[int(len(latencies_ms) * 0.95)], 2
        ),
        "latency_p99_ms": round(
            sorted(latencies_ms)[min(int(len(latencies_ms) * 0.99), len(latencies_ms) - 1)], 2
        ),
    }


async def run(url: str, total: int, concurrency: int) -> None:
    logger.info("=" * 60)
    logger.info("MLX Embedding Server — Performance Benchmark")
    logger.info("=" * 60)
    logger.info("Target: %s", url)
    logger.info("")

    async with httpx.AsyncClient(timeout=30.0) as client:
        # 1. 健康检查
        try:
            resp = await client.get(f"{url}/health")
            resp.raise_for_status()
            health = resp.json()
            logger.info("[Health] %s", json.dumps(health))
        except Exception as e:
            logger.error("Service unreachable: %s", e)
            return

        # 2. 单请求延迟测试
        logger.info("")
        logger.info("--- Single Request Latency ---")
        for label, texts in [
            ("short x1", SAMPLES_SHORT[:1]),
            ("short x3", SAMPLES_SHORT),
            ("medium x2", SAMPLES_MEDIUM),
            ("long x3", SAMPLES_LONG),
        ]:
            result = await bench_single(client, url, texts, label)
            logger.info(
                "  %-12s  %6.1f ms  |  %d texts  %d tokens  dim=%d",
                result["label"],
                result["latency_ms"],
                result["n_texts"],
                result["tokens"],
                result["dimension"],
            )

        # 3. 吞吐量测试
        logger.info("")
        logger.info("--- Throughput (concurrency=%d, total=%d) ---", concurrency, total)
        for batch_size in [1, 4, 16]:
            result = await bench_throughput(
                client, url, total, concurrency, batch_size
            )
            if "error" in result:
                logger.info("  batch=%d  ERROR: %s", batch_size, result["error"])
                continue
            logger.info(
                "  batch=%-3d  %6.1f rps  %8.1f texts/s  |  avg=%5.1f ms  p95=%5.1f ms  p99=%5.1f ms",
                batch_size,
                result["rps"],
                result["texts_per_second"],
                result["latency_avg_ms"],
                result["latency_p95_ms"],
                result["latency_p99_ms"],
            )

        # 4. 查看服务指标
        logger.info("")
        logger.info("--- Service Metrics ---")
        resp = await client.get(f"{url}/metrics")
        m = resp.json()
        logger.info("  Total requests:  %d", m["total_requests"])
        logger.info("  Total texts:     %d", m["total_texts"])
        logger.info("  Total tokens:    %d", m["total_tokens"])
        logger.info("  Total batches:   %d", m["total_batches"])
        logger.info("  Avg batch size:  %.1f", m["avg_batch_size"])
        logger.info(
            "  Latency avg/p50/p95/p99: %.1f / %.1f / %.1f / %.1f ms",
            m["latency"]["avg_ms"],
            m["latency"]["p50_ms"],
            m["latency"]["p95_ms"],
            m["latency"]["p99_ms"],
        )

    logger.info("")
    logger.info("=" * 60)
    logger.info("Benchmark complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Embedding service benchmark")
    parser.add_argument("--url", default="http://localhost:9100", help="Service URL")
    parser.add_argument("--total", type=int, default=100, help="Total requests for throughput test")
    parser.add_argument("--concurrency", type=int, default=8, help="Concurrent requests")
    args = parser.parse_args()
    asyncio.run(run(args.url, args.total, args.concurrency))


if __name__ == "__main__":
    main()
