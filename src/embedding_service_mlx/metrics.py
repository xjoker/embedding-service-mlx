import logging
import threading
import time
from collections import deque

_MAX_LOG_LINES = 200

_FILTER_PATHS = ("/metrics", "/logs", "/favicon.ico")


class _RingLogHandler(logging.Handler):
    """环形缓冲日志 handler，保留最近 N 条。"""

    def __init__(self, maxlen: int = _MAX_LOG_LINES) -> None:
        super().__init__()
        self._buf: deque[dict] = deque(maxlen=maxlen)
        self._seq: int = 0
        self._lock_buf = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if record.name == "uvicorn.access":
            for p in _FILTER_PATHS:
                if p in msg:
                    return
        with self._lock_buf:
            entry = {
                "seq": self._seq,
                "ts": self.format(record),
                "level": record.levelname,
                "name": record.name,
                "msg": msg,
            }
            self._buf.append(entry)
            self._seq += 1

    def get_lines(self, after_seq: int = -1) -> list[dict]:
        with self._lock_buf:
            if after_seq < 0:
                return list(self._buf)
            return [e for e in self._buf if e["seq"] > after_seq]


ring_handler = _RingLogHandler()
ring_handler.setFormatter(logging.Formatter("%(asctime)s"))


class MetricsCollector:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._start_time = time.monotonic()

        # 计数器
        self.total_requests: int = 0
        self.total_texts: int = 0
        self.total_tokens: int = 0
        self.total_batches: int = 0
        self.total_errors: int = 0

        # 当前状态
        self.queue_size: int = 0
        self.active_batch_size: int = 0

        # 内存
        self.memory_used_mb: float = 0.0
        self.memory_peak_mb: float = 0.0
        self.memory_cache_mb: float = 0.0

        # 滑动窗口
        self._latencies: deque[float] = deque(maxlen=1000)
        self._request_timestamps: deque[float] = deque(maxlen=10000)
        self._token_timestamps: deque[tuple[float, int]] = deque(maxlen=10000)
        self._text_timestamps: deque[tuple[float, int]] = deque(maxlen=10000)

    def record_request(self, num_texts: int, num_tokens: int) -> None:
        with self._lock:
            self.total_requests += 1
            self.total_texts += num_texts
            self.total_tokens += num_tokens
            now = time.monotonic()
            self._request_timestamps.append(now)
            self._token_timestamps.append((now, num_tokens))
            self._text_timestamps.append((now, num_texts))

    def record_batch(self, batch_size: int, latency: float) -> None:
        with self._lock:
            self.total_batches += 1
            self._latencies.append(latency)

    def record_error(self) -> None:
        with self._lock:
            self.total_errors += 1

    def set_queue_size(self, size: int) -> None:
        with self._lock:
            self.queue_size = size

    def set_active_batch_size(self, size: int) -> None:
        with self._lock:
            self.active_batch_size = size

    def update_memory(
        self, used_mb: float, peak_mb: float, cache_mb: float
    ) -> None:
        with self._lock:
            self.memory_used_mb = used_mb
            self.memory_peak_mb = peak_mb
            self.memory_cache_mb = cache_mb

    def to_dict(self) -> dict:
        # 快照数据在锁内，计算在锁外
        with self._lock:
            latencies = list(self._latencies)
            req_ts = list(self._request_timestamps)
            tok_ts = list(self._token_timestamps)
            txt_ts = list(self._text_timestamps)
            snapshot = {
                "total_requests": self.total_requests,
                "total_texts": self.total_texts,
                "total_tokens": self.total_tokens,
                "total_batches": self.total_batches,
                "total_errors": self.total_errors,
                "queue_size": self.queue_size,
                "active_batch_size": self.active_batch_size,
                "memory_used_mb": self.memory_used_mb,
                "memory_peak_mb": self.memory_peak_mb,
                "memory_cache_mb": self.memory_cache_mb,
            }

        # 以下计算不持锁
        now = time.monotonic()
        uptime = now - self._start_time
        cutoff = now - 60.0
        elapsed = min(uptime, 60.0)

        req_count = sum(1 for t in req_ts if t > cutoff)
        qps = req_count / elapsed if elapsed > 0 else 0.0
        tokens_recent = sum(n for t, n in tok_ts if t > cutoff)
        tokens_per_sec = tokens_recent / elapsed if elapsed > 0 else 0.0
        texts_recent = sum(n for t, n in txt_ts if t > cutoff)
        texts_per_sec = texts_recent / elapsed if elapsed > 0 else 0.0

        avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
        avg_batch_size = (
            snapshot["total_texts"] / snapshot["total_batches"]
            if snapshot["total_batches"] > 0
            else 0.0
        )

        # 排序一次，复用
        sorted_lat = sorted(latencies) if latencies else []

        def _pct(p: float) -> float:
            if not sorted_lat:
                return 0.0
            idx = min(int(len(sorted_lat) * p / 100), len(sorted_lat) - 1)
            return sorted_lat[idx]

        return {
            "uptime_seconds": round(uptime, 1),
            **{k: v for k, v in snapshot.items() if k not in (
                "memory_used_mb", "memory_peak_mb", "memory_cache_mb",
            )},
            "qps": round(qps, 2),
            "tokens_per_sec": round(tokens_per_sec, 1),
            "texts_per_sec": round(texts_per_sec, 1),
            "avg_batch_size": round(avg_batch_size, 2),
            "latency": {
                "avg_ms": round(avg_latency * 1000, 2),
                "p50_ms": round(_pct(50) * 1000, 2),
                "p95_ms": round(_pct(95) * 1000, 2),
                "p99_ms": round(_pct(99) * 1000, 2),
            },
            "memory": {
                "used_mb": round(snapshot["memory_used_mb"], 1),
                "peak_mb": round(snapshot["memory_peak_mb"], 1),
                "cache_mb": round(snapshot["memory_cache_mb"], 1),
            },
        }

    def to_prometheus(self) -> str:
        d = self.to_dict()
        lines: list[str] = []

        def _m(name: str, type_: str, help_: str, value: float) -> None:
            lines.append(f"# HELP {name} {help_}")
            lines.append(f"# TYPE {name} {type_}")
            lines.append(f"{name} {value}")

        _m("embedding_uptime_seconds", "gauge", "Service uptime in seconds", d["uptime_seconds"])
        _m("embedding_requests_total", "counter", "Total embedding requests", d["total_requests"])
        _m("embedding_texts_total", "counter", "Total texts processed", d["total_texts"])
        _m("embedding_tokens_total", "counter", "Total tokens processed", d["total_tokens"])
        _m("embedding_batches_total", "counter", "Total inference batches", d["total_batches"])
        _m("embedding_errors_total", "counter", "Total errors", d["total_errors"])
        _m("embedding_queue_size", "gauge", "Current queue size", d["queue_size"])
        _m("embedding_active_batch_size", "gauge", "Current active batch size", d["active_batch_size"])
        _m("embedding_qps", "gauge", "Requests per second (60s window)", d["qps"])
        _m("embedding_tokens_per_sec", "gauge", "Tokens per second (60s window)", d["tokens_per_sec"])
        _m("embedding_texts_per_sec", "gauge", "Texts per second (60s window)", d["texts_per_sec"])
        _m("embedding_avg_batch_size", "gauge", "Average batch size", d["avg_batch_size"])
        _m("embedding_latency_avg_ms", "gauge", "Average inference latency in ms", d["latency"]["avg_ms"])
        _m("embedding_latency_p50_ms", "gauge", "P50 inference latency in ms", d["latency"]["p50_ms"])
        _m("embedding_latency_p95_ms", "gauge", "P95 inference latency in ms", d["latency"]["p95_ms"])
        _m("embedding_latency_p99_ms", "gauge", "P99 inference latency in ms", d["latency"]["p99_ms"])
        _m("embedding_memory_used_mb", "gauge", "Metal GPU memory used in MB", d["memory"]["used_mb"])
        _m("embedding_memory_peak_mb", "gauge", "Metal GPU peak memory in MB", d["memory"]["peak_mb"])
        _m("embedding_memory_cache_mb", "gauge", "Metal GPU cache memory in MB", d["memory"]["cache_mb"])
        lines.append("")
        return "\n".join(lines)


collector = MetricsCollector()
