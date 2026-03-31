"""
全功能测试：功能测试 + 边界测试 + 压力测试

用法：
    uv run python test_full.py [--url http://localhost:9101]
"""

import argparse
import asyncio
import json
import logging
import math
import struct
import base64
import time

import httpx

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

PASS = 0
FAIL = 0


def ok(name: str, detail: str = "") -> None:
    global PASS
    PASS += 1
    log.info("  ✅ %s%s", name, f"  ({detail})" if detail else "")


def fail(name: str, detail: str = "") -> None:
    global FAIL
    FAIL += 1
    log.info("  ❌ %s%s", name, f"  ({detail})" if detail else "")


def check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        ok(name, detail)
    else:
        fail(name, detail)


# ============================================================
# 1. 功能测试
# ============================================================

async def test_functional(c: httpx.AsyncClient, url: str) -> None:
    log.info("")
    log.info("=" * 60)
    log.info("1. 功能测试")
    log.info("=" * 60)

    # --- GET /health ---
    log.info("\n--- /health ---")
    r = await c.get(f"{url}/health")
    check("/health status=200", r.status_code == 200)
    d = r.json()
    check("/health has status field", d.get("status") == "ok")
    check("/health has model field", isinstance(d.get("model"), str) and len(d["model"]) > 0)
    check("/health has dimension field", isinstance(d.get("dimension"), int) and d["dimension"] > 0)

    # --- GET /v1/models ---
    log.info("\n--- /v1/models ---")
    r = await c.get(f"{url}/v1/models")
    check("/v1/models status=200", r.status_code == 200)
    d = r.json()
    check("/v1/models object=list", d.get("object") == "list")
    check("/v1/models data is list", isinstance(d.get("data"), list) and len(d["data"]) > 0)
    m = d["data"][0]
    check("/v1/models has id", isinstance(m.get("id"), str))
    check("/v1/models has object=model", m.get("object") == "model")
    check("/v1/models has created", isinstance(m.get("created"), int))
    check("/v1/models has owned_by", isinstance(m.get("owned_by"), str))

    # --- POST /v1/embeddings (single string) ---
    log.info("\n--- /v1/embeddings (single string) ---")
    r = await c.post(f"{url}/v1/embeddings", json={"input": "Hello world", "model": "test"})
    check("single string status=200", r.status_code == 200)
    d = r.json()
    check("response object=list", d.get("object") == "list")
    check("data has 1 item", len(d.get("data", [])) == 1)
    emb = d["data"][0]
    check("embedding object=embedding", emb.get("object") == "embedding")
    check("embedding index=0", emb.get("index") == 0)
    vec = emb.get("embedding", [])
    check("embedding is list of floats", isinstance(vec, list) and len(vec) > 0 and isinstance(vec[0], float))
    dim = len(vec)
    check(f"embedding dimension={dim}", dim > 0)
    check("response has model", isinstance(d.get("model"), str))
    check("response has usage", "prompt_tokens" in d.get("usage", {}) and "total_tokens" in d.get("usage", {}))

    # --- POST /v1/embeddings (batch) ---
    log.info("\n--- /v1/embeddings (batch) ---")
    texts = ["first", "second", "third"]
    r = await c.post(f"{url}/v1/embeddings", json={"input": texts})
    check("batch status=200", r.status_code == 200)
    d = r.json()
    check("batch returns 3 embeddings", len(d.get("data", [])) == 3)
    for i, item in enumerate(d["data"]):
        check(f"batch item[{i}] index={i}", item.get("index") == i)
        check(f"batch item[{i}] dim={dim}", len(item.get("embedding", [])) == dim)

    # --- L2 normalization check ---
    log.info("\n--- L2 normalization ---")
    norm = math.sqrt(sum(x * x for x in vec))
    check(f"L2 norm ≈ 1.0 (got {norm:.6f})", abs(norm - 1.0) < 0.01)

    # --- encoding_format=base64 ---
    log.info("\n--- encoding_format=base64 ---")
    r = await c.post(f"{url}/v1/embeddings", json={"input": "test base64", "encoding_format": "base64"})
    check("base64 status=200", r.status_code == 200)
    d = r.json()
    b64_str = d["data"][0]["embedding"]
    check("base64 embedding is string", isinstance(b64_str, str))
    raw = base64.b64decode(b64_str)
    n_floats = len(raw) // 4
    check(f"base64 decodes to {n_floats} floats = dim", n_floats == dim)
    decoded = list(struct.unpack(f"<{n_floats}f", raw))
    check("base64 values are finite floats", all(math.isfinite(v) for v in decoded))

    # --- model field is ignored ---
    log.info("\n--- model field ignored ---")
    r = await c.post(f"{url}/v1/embeddings", json={"input": "test", "model": "nonexistent-model-xyz"})
    check("arbitrary model accepted", r.status_code == 200)

    # --- consistency: same input = same output ---
    log.info("\n--- consistency ---")
    r1 = await c.post(f"{url}/v1/embeddings", json={"input": "determinism test"})
    r2 = await c.post(f"{url}/v1/embeddings", json={"input": "determinism test"})
    v1 = r1.json()["data"][0]["embedding"]
    v2 = r2.json()["data"][0]["embedding"]
    diff = max(abs(a - b) for a, b in zip(v1, v2))
    check(f"same input → same output (max diff={diff:.8f})", diff < 1e-5)

    # --- GET /metrics ---
    log.info("\n--- /metrics ---")
    r = await c.get(f"{url}/metrics")
    check("/metrics status=200", r.status_code == 200)
    d = r.json()
    for key in ["uptime_seconds", "total_requests", "total_texts", "total_tokens",
                 "total_batches", "qps", "avg_batch_size", "latency", "memory",
                 "model_name", "dimension"]:
        check(f"/metrics has '{key}'", key in d)
    check("/metrics latency has p50/p95/p99", all(k in d.get("latency", {}) for k in ["p50_ms", "p95_ms", "p99_ms"]))
    check("/metrics memory has used/peak/cache", all(k in d.get("memory", {}) for k in ["used_mb", "peak_mb", "cache_mb"]))

    # --- GET /metrics/prometheus ---
    log.info("\n--- /metrics/prometheus ---")
    r = await c.get(f"{url}/metrics/prometheus")
    check("prometheus status=200", r.status_code == 200)
    check("prometheus content-type", "text/plain" in r.headers.get("content-type", ""))
    body = r.text
    for metric in ["embedding_requests_total", "embedding_memory_used_mb", "embedding_latency_p99_ms"]:
        check(f"prometheus has {metric}", metric in body)

    # --- GET /logs ---
    log.info("\n--- /logs ---")
    r = await c.get(f"{url}/logs")
    check("/logs status=200", r.status_code == 200)
    lines = r.json()
    check("/logs returns list", isinstance(lines, list) and len(lines) > 0)
    entry = lines[0]
    check("/logs entry has seq/level/msg", all(k in entry for k in ["seq", "level", "msg"]))

    # --- /logs incremental ---
    last_seq = lines[-1]["seq"]
    r = await c.get(f"{url}/logs?after={last_seq}")
    check(f"/logs?after={last_seq} returns 0 or new entries", r.status_code == 200)

    # --- GET /docs (Swagger) ---
    log.info("\n--- /docs ---")
    r = await c.get(f"{url}/docs")
    check("/docs status=200", r.status_code == 200)
    check("/docs is HTML", "text/html" in r.headers.get("content-type", ""))

    # --- GET /openapi.json ---
    r = await c.get(f"{url}/openapi.json")
    check("/openapi.json status=200", r.status_code == 200)
    schema = r.json()
    check("openapi has /v1/embeddings", "/v1/embeddings" in schema.get("paths", {}))

    # --- GET / (dashboard) ---
    log.info("\n--- / (dashboard) ---")
    r = await c.get(url)
    check("dashboard status=200", r.status_code == 200)
    check("dashboard is HTML", "text/html" in r.headers.get("content-type", ""))
    check("dashboard contains title", "MLX Embedding Server" in r.text)


# ============================================================
# 2. 边界测试
# ============================================================

async def test_boundary(c: httpx.AsyncClient, url: str) -> None:
    log.info("")
    log.info("=" * 60)
    log.info("2. 边界测试")
    log.info("=" * 60)

    # --- empty input list ---
    log.info("\n--- empty input ---")
    r = await c.post(f"{url}/v1/embeddings", json={"input": []})
    check("empty list → 400", r.status_code == 400)
    d = r.json()
    check("error response has error.message", "error" in d and "message" in d["error"])

    # --- empty string ---
    log.info("\n--- empty string ---")
    r = await c.post(f"{url}/v1/embeddings", json={"input": ""})
    # 空字符串可能 200 或 500（取决于 tokenizer 行为），只要不崩溃即可
    check("empty string → response received", r.status_code in (200, 400, 500))
    if r.status_code == 200:
        vec = r.json().get("data", [{}])[0].get("embedding", [])
        check("empty string returns valid embedding", len(vec) > 0)
    else:
        check("empty string returns error body", "error" in r.json())

    # --- single character ---
    log.info("\n--- single character ---")
    r = await c.post(f"{url}/v1/embeddings", json={"input": "a"})
    check("single char → 200", r.status_code == 200)

    # --- very long text (should truncate) ---
    log.info("\n--- very long text ---")
    long_text = "word " * 20000  # ~100K chars, far exceeds max_length tokens
    r = await c.post(f"{url}/v1/embeddings", json={"input": long_text}, timeout=30.0)
    check("long text → 200 (truncated)", r.status_code == 200)
    d = r.json()
    check("long text returns valid embedding", len(d["data"][0]["embedding"]) > 0)

    # --- unicode / multilingual ---
    log.info("\n--- unicode / multilingual ---")
    texts = [
        "中文测试文本",
        "日本語テスト",
        "한국어 테스트",
        "مرحبا بالعالم",
        "🚀🎉💡 emoji text",
        "Mixed 中英文 text with números",
    ]
    r = await c.post(f"{url}/v1/embeddings", json={"input": texts}, timeout=15.0)
    check("unicode batch → 200", r.status_code == 200)
    check(f"unicode returns {len(texts)} embeddings", len(r.json()["data"]) == len(texts))

    # --- special characters ---
    log.info("\n--- special characters ---")
    r = await c.post(f"{url}/v1/embeddings", json={"input": "\n\t\r\x00"})
    check("special chars → 200", r.status_code == 200)

    # --- large batch ---
    log.info("\n--- large batch (64 items) ---")
    big_batch = [f"text number {i}" for i in range(64)]
    r = await c.post(f"{url}/v1/embeddings", json={"input": big_batch}, timeout=30.0)
    check("64-item batch → 200", r.status_code == 200)
    check("64-item batch returns 64 embeddings", len(r.json()["data"]) == 64)

    # --- missing input field ---
    log.info("\n--- missing fields ---")
    r = await c.post(f"{url}/v1/embeddings", json={})
    check("missing input → 422", r.status_code == 422)

    # --- wrong content type ---
    r = await c.post(f"{url}/v1/embeddings", content="not json", headers={"content-type": "text/plain"})
    check("wrong content-type → 422", r.status_code == 422)

    # --- input as integer (invalid type) ---
    log.info("\n--- invalid input types ---")
    r = await c.post(f"{url}/v1/embeddings", json={"input": 12345})
    check("integer input → 422", r.status_code == 422)

    # --- invalid encoding_format ---
    log.info("\n--- invalid encoding_format ---")
    r = await c.post(f"{url}/v1/embeddings", json={"input": "test", "encoding_format": "invalid"})
    # Should still work, just return float (non-base64 fallback)
    check("unknown encoding_format → 200 (float fallback)", r.status_code == 200)
    check("fallback returns float list", isinstance(r.json()["data"][0]["embedding"], list))

    # --- 404 for unknown paths ---
    log.info("\n--- unknown paths ---")
    r = await c.get(f"{url}/v1/unknown")
    check("unknown path → 404", r.status_code == 404)

    r = await c.post(f"{url}/v1/chat/completions", json={})
    check("/v1/chat/completions → 404/405", r.status_code in (404, 405))


# ============================================================
# 3. 压力测试
# ============================================================

async def test_stress(c: httpx.AsyncClient, url: str) -> None:
    log.info("")
    log.info("=" * 60)
    log.info("3. 压力测试")
    log.info("=" * 60)

    # --- rapid sequential ---
    log.info("\n--- rapid sequential (50 requests) ---")
    t0 = time.perf_counter()
    errors = 0
    for i in range(50):
        r = await c.post(f"{url}/v1/embeddings", json={"input": f"sequential test {i}"})
        if r.status_code != 200:
            errors += 1
    elapsed = time.perf_counter() - t0
    check(f"50 sequential: {errors} errors, {elapsed:.1f}s", errors == 0)
    log.info(f"    → {50/elapsed:.1f} req/s")

    # --- high concurrency ---
    log.info("\n--- high concurrency (100 requests, concurrency=20) ---")
    sem = asyncio.Semaphore(20)
    results: list[int] = []

    async def _req(i: int) -> None:
        async with sem:
            try:
                r = await c.post(
                    f"{url}/v1/embeddings",
                    json={"input": [f"concurrent {i} text {j}" for j in range(3)]},
                    timeout=30.0,
                )
                results.append(r.status_code)
            except Exception:
                results.append(0)

    t0 = time.perf_counter()
    await asyncio.gather(*[_req(i) for i in range(100)])
    elapsed = time.perf_counter() - t0
    ok_count = sum(1 for s in results if s == 200)
    err_count = len(results) - ok_count
    check(f"100 concurrent: {ok_count} ok, {err_count} errors, {elapsed:.1f}s", err_count == 0)
    log.info(f"    → {ok_count/elapsed:.1f} req/s, {ok_count*3/elapsed:.1f} texts/s")

    # --- sustained load (30 seconds) ---
    log.info("\n--- sustained load (15 seconds, concurrency=8) ---")
    sem = asyncio.Semaphore(8)
    sustained_ok = 0
    sustained_err = 0
    sustained_start = time.perf_counter()
    sustained_latencies: list[float] = []

    async def _sustained() -> None:
        nonlocal sustained_ok, sustained_err
        while time.perf_counter() - sustained_start < 15.0:
            async with sem:
                t = time.perf_counter()
                try:
                    r = await c.post(
                        f"{url}/v1/embeddings",
                        json={"input": "sustained load test text"},
                        timeout=10.0,
                    )
                    if r.status_code == 200:
                        sustained_ok += 1
                        sustained_latencies.append(time.perf_counter() - t)
                    else:
                        sustained_err += 1
                except Exception:
                    sustained_err += 1

    await asyncio.gather(*[_sustained() for _ in range(8)])
    sustained_elapsed = time.perf_counter() - sustained_start
    check(
        f"sustained: {sustained_ok} ok, {sustained_err} errors in {sustained_elapsed:.1f}s",
        sustained_err == 0,
    )
    if sustained_latencies:
        sorted_lat = sorted(sustained_latencies)
        avg = sum(sorted_lat) / len(sorted_lat) * 1000
        p95 = sorted_lat[int(len(sorted_lat) * 0.95)] * 1000
        p99 = sorted_lat[min(int(len(sorted_lat) * 0.99), len(sorted_lat) - 1)] * 1000
        log.info(f"    → {sustained_ok/sustained_elapsed:.1f} req/s, avg={avg:.1f}ms, p95={p95:.1f}ms, p99={p99:.1f}ms")

    # --- large batch stress ---
    log.info("\n--- large batch stress (batch=128) ---")
    big = [f"batch stress item {i}" for i in range(128)]
    t0 = time.perf_counter()
    r = await c.post(f"{url}/v1/embeddings", json={"input": big}, timeout=60.0)
    elapsed = time.perf_counter() - t0
    check(f"128-item batch → 200 in {elapsed:.1f}s", r.status_code == 200)
    check("128-item batch returns 128 embeddings", len(r.json()["data"]) == 128)

    # --- verify service still healthy ---
    log.info("\n--- post-stress health check ---")
    r = await c.get(f"{url}/health")
    check("service still healthy", r.status_code == 200 and r.json().get("status") == "ok")

    # --- metrics sanity after stress ---
    r = await c.get(f"{url}/metrics")
    d = r.json()
    check(f"total_requests > 150 (got {d['total_requests']})", d["total_requests"] > 150)
    check(f"total_errors == 0 (got {d['total_errors']})", d["total_errors"] == 0)
    check(f"memory used > 0 (got {d['memory']['used_mb']})", d["memory"]["used_mb"] > 0)


# ============================================================

async def main(url: str) -> None:
    log.info("🔧 MLX Embedding Server — 全功能测试")
    log.info(f"   Target: {url}")

    async with httpx.AsyncClient(timeout=15.0) as c:
        # 预检
        try:
            r = await c.get(f"{url}/health")
            r.raise_for_status()
        except Exception as e:
            log.error(f"❌ 服务不可达: {e}")
            return

        await test_functional(c, url)
        await test_boundary(c, url)
        await test_stress(c, url)

    log.info("")
    log.info("=" * 60)
    total = PASS + FAIL
    log.info(f"结果: {PASS}/{total} 通过, {FAIL} 失败")
    if FAIL == 0:
        log.info("🎉 全部测试通过!")
    else:
        log.info(f"⚠️  {FAIL} 项测试失败")
    log.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:9101")
    args = parser.parse_args()
    asyncio.run(main(args.url))
