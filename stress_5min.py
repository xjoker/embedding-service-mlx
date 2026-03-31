"""
5 分钟混合压力测试：模拟真实混合负载，评估稳定性和性能。

混合策略：
- 60% 小请求（1-3 texts, 短文本）
- 25% 中请求（4-8 texts, 中等文本）
- 10% 大请求（16-32 texts, 混合长度）
- 5%  边界请求（单字符、超长文本、unicode）

同时持续轮询 /metrics 和 /health 检测服务稳定性。

用法：
    uv run python stress_5min.py [--url http://localhost:9101] [--duration 300]
"""

import argparse
import asyncio
import logging
import random
import statistics
import time

import httpx

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

SHORT = [
    "Hello world",
    "Quick test",
    "Embedding service benchmark",
    "The cat sat on the mat",
    "Machine learning is fascinating",
    "Apple Silicon GPU acceleration",
    "中文短文本",
    "日本語テスト",
]

MEDIUM = [
    "Embedding models convert text into dense vector representations that capture semantic meaning. "
    "These vectors enable similarity search, clustering, and classification at scale.",
    "Natural language processing has evolved significantly with transformer architectures. "
    "Models like BERT, GPT, and their successors have revolutionized text understanding.",
    "MLX is Apple's machine learning framework designed for Apple Silicon. "
    "It provides efficient GPU-accelerated computation through the Metal framework, "
    "enabling high-performance inference directly on Mac hardware.",
]

LONG = (
    "The field of artificial intelligence has undergone remarkable transformations over the past decade. "
    "From the initial breakthroughs in deep learning with convolutional neural networks for image recognition, "
    "to the revolutionary introduction of the transformer architecture that fundamentally changed "
    "natural language processing, the pace of innovation has been extraordinary. "
    "Large language models have demonstrated emergent capabilities that were not explicitly trained for, "
    "suggesting that scale and data quality play crucial roles in developing general-purpose AI systems. "
    "Meanwhile, the hardware landscape has evolved to support these increasingly demanding workloads, "
    "with specialized accelerators from companies like NVIDIA, Google, and Apple pushing the boundaries "
    "of what's computationally feasible. The democratization of AI tools and frameworks has enabled "
    "researchers and developers worldwide to contribute to this rapidly advancing field."
)


def random_request() -> dict:
    """生成随机混合请求。"""
    r = random.random()
    if r < 0.60:
        # 小请求
        n = random.randint(1, 3)
        texts = random.choices(SHORT, k=n)
    elif r < 0.85:
        # 中请求
        n = random.randint(4, 8)
        texts = random.choices(MEDIUM, k=random.randint(1, 3)) + random.choices(SHORT, k=n - 1)
        texts = texts[:n]
    elif r < 0.95:
        # 大请求
        n = random.randint(16, 32)
        texts = (
            random.choices(SHORT, k=n // 2)
            + random.choices(MEDIUM, k=n // 4)
            + [LONG] * (n - n // 2 - n // 4)
        )
    else:
        # 边界请求
        edge = random.choice([
            ["a"],
            ["word " * 5000],
            ["🚀" * 100, "中文" * 200, "mixed ミックス 혼합"],
            [" ", "\t", "\n"],
        ])
        texts = edge

    fmt = "base64" if random.random() < 0.1 else "float"
    return {"input": texts, "encoding_format": fmt}


async def run(url: str, duration: int) -> None:
    log.info("=" * 60)
    log.info("混合压力测试 — %d 秒", duration)
    log.info("=" * 60)
    log.info("Target: %s", url)
    log.info("")

    concurrency = 12
    sem = asyncio.Semaphore(concurrency)

    total_ok = 0
    total_err = 0
    latencies: list[float] = []
    text_count = 0
    status_checks_ok = 0
    status_checks_fail = 0
    running = True

    # 请求任务
    async def worker(client: httpx.AsyncClient) -> None:
        nonlocal total_ok, total_err, text_count
        while running:
            req = random_request()
            n_texts = len(req["input"])
            async with sem:
                t0 = time.perf_counter()
                try:
                    r = await client.post(
                        f"{url}/v1/embeddings", json=req, timeout=60.0
                    )
                    lat = time.perf_counter() - t0
                    if r.status_code == 200:
                        total_ok += 1
                        latencies.append(lat)
                        text_count += n_texts
                    else:
                        total_err += 1
                except Exception:
                    total_err += 1

    # 状态监控任务
    async def monitor(client: httpx.AsyncClient) -> None:
        nonlocal status_checks_ok, status_checks_fail
        while running:
            try:
                r = await client.get(f"{url}/health", timeout=5.0)
                if r.status_code == 200 and r.json().get("status") == "ok":
                    status_checks_ok += 1
                else:
                    status_checks_fail += 1
            except Exception:
                status_checks_fail += 1
            await asyncio.sleep(2.0)

    # 进度报告任务
    async def reporter() -> None:
        start = time.monotonic()
        while running:
            await asyncio.sleep(30.0)
            elapsed = time.monotonic() - start
            rps = total_ok / elapsed if elapsed > 0 else 0
            log.info(
                "[%3.0fs] ok=%d err=%d rps=%.1f texts=%d",
                elapsed, total_ok, total_err, rps, text_count,
            )

    async with httpx.AsyncClient() as client:
        # 预检
        r = await client.get(f"{url}/health", timeout=5.0)
        if r.status_code != 200:
            log.error("Service not healthy, aborting")
            return

        # 记录起始指标
        r_start = await client.get(f"{url}/metrics")
        start_metrics = r_start.json()

        t_start = time.monotonic()

        # 启动并发 workers + monitor + reporter
        tasks = []
        for _ in range(concurrency):
            tasks.append(asyncio.create_task(worker(client)))
        tasks.append(asyncio.create_task(monitor(client)))
        tasks.append(asyncio.create_task(reporter()))

        await asyncio.sleep(duration)
        running = False

        # 等所有 worker 完成当前请求
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

        total_time = time.monotonic() - t_start

        # 最终指标
        r_end = await client.get(f"{url}/metrics")
        end_metrics = r_end.json()

    # 报告
    log.info("")
    log.info("=" * 60)
    log.info("测试结果")
    log.info("=" * 60)
    log.info("")
    log.info("持续时间:        %.1f 秒", total_time)
    log.info("总请求:          %d (成功 %d, 失败 %d)", total_ok + total_err, total_ok, total_err)
    log.info("总文本:          %d", text_count)
    log.info("错误率:          %.2f%%", (total_err / max(total_ok + total_err, 1)) * 100)
    log.info("")

    if latencies:
        sorted_lat = sorted(latencies)
        lat_ms = [l * 1000 for l in sorted_lat]
        log.info("吞吐量:")
        log.info("  RPS:           %.1f req/s", total_ok / total_time)
        log.info("  Texts/s:       %.1f", text_count / total_time)
        log.info("")
        log.info("延迟:")
        log.info("  Avg:           %.1f ms", statistics.mean(lat_ms))
        log.info("  P50:           %.1f ms", statistics.median(lat_ms))
        log.info("  P95:           %.1f ms", lat_ms[int(len(lat_ms) * 0.95)])
        log.info("  P99:           %.1f ms", lat_ms[min(int(len(lat_ms) * 0.99), len(lat_ms) - 1)])
        log.info("  Max:           %.1f ms", lat_ms[-1])
    log.info("")
    log.info("健康检查:        %d 成功, %d 失败", status_checks_ok, status_checks_fail)
    log.info("")
    log.info("服务端指标 (delta):")
    log.info("  Requests:      %d", end_metrics["total_requests"] - start_metrics["total_requests"])
    log.info("  Texts:         %d", end_metrics["total_texts"] - start_metrics["total_texts"])
    log.info("  Tokens:        %d", end_metrics["total_tokens"] - start_metrics["total_tokens"])
    log.info("  Batches:       %d", end_metrics["total_batches"] - start_metrics["total_batches"])
    log.info("  Errors:        %d", end_metrics["total_errors"] - start_metrics["total_errors"])
    log.info("  Memory used:   %.1f MB", end_metrics["memory"]["used_mb"])
    log.info("  Memory peak:   %.1f MB", end_metrics["memory"]["peak_mb"])
    log.info("")

    if total_err == 0 and status_checks_fail == 0:
        log.info("🎉 压力测试通过 — 无错误，服务稳定！")
    else:
        log.info("⚠️  存在错误，请检查日志")

    log.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:9101")
    parser.add_argument("--duration", type=int, default=300, help="Duration in seconds")
    args = parser.parse_args()
    asyncio.run(run(args.url, args.duration))
