import asyncio
import importlib.util
import inspect
import json
import logging
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import mlx.core as mx
import mlx.nn as nn
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from .config import settings
from .metrics import collector

logger = logging.getLogger(__name__)


@dataclass
class InferenceRequest:
    texts: list[str]
    future: asyncio.Future
    loop: asyncio.AbstractEventLoop


def _find_model_class(module: object) -> type | None:
    """从模型仓库的 model.py 中自动发现 nn.Module 子类。"""
    candidates: list[tuple[str, type]] = []
    for name, obj in inspect.getmembers(module, inspect.isclass):
        if issubclass(obj, nn.Module) and obj is not nn.Module:
            candidates.append((name, obj))

    if not candidates:
        return None

    for name, cls in candidates:
        if "embedding" in name.lower():
            return cls
    for name, cls in candidates:
        if name == "Model":
            return cls
    return candidates[0][1]


def _detect_pooling(model_config: dict) -> str:
    """根据模型 config 自动推断 pooling 策略。"""
    arch = model_config.get("architectures", [])
    model_type = model_config.get("model_type", "").lower()

    last_token_hints = ["qwen", "llama", "mistral", "gemma", "phi"]
    cls_hints = ["bert", "roberta", "xlm", "electra", "deberta"]

    arch_str = " ".join(arch).lower() + " " + model_type

    for hint in last_token_hints:
        if hint in arch_str:
            return "last"
    for hint in cls_hints:
        if hint in arch_str:
            return "cls"

    return "mean"


def _resolve_memory_fns() -> (
    tuple[Callable[[], int], Callable[[], int], Callable[[], int]] | None
):
    """一次性解析 MLX memory API（兼容新旧版本），失败返回 None。"""
    try:
        get_active = getattr(mx, "get_active_memory", None) or mx.metal.get_active_memory
        get_peak = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
        get_cache = getattr(mx, "get_cache_memory", None) or mx.metal.get_cache_memory
        get_active()
        return get_active, get_peak, get_cache
    except Exception:
        return None


class EmbeddingEngine:
    def __init__(self) -> None:
        self._model: nn.Module | None = None
        self._tokenizer: AutoTokenizer | None = None
        self._queue: queue.SimpleQueue[InferenceRequest] = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self._running = False
        self._dimension: int = 0
        self._pooling: str = "mean"
        self._model_does_pooling: bool = False
        self._model_config: dict = {}
        self._model_info_cache: dict = {}
        self._memory_fns: (
            tuple[Callable[[], int], Callable[[], int], Callable[[], int]] | None
        ) = None

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def is_ready(self) -> bool:
        return self._model is not None and self._running

    @property
    def model_info(self) -> dict:
        return self._model_info_cache

    async def start(self) -> None:
        self._load_model()
        self._warmup()
        self._running = True
        self._thread = threading.Thread(
            target=self._inference_loop, daemon=True, name="inference"
        )
        self._thread.start()
        logger.info("Embedding engine started")

    async def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)
        logger.info("Embedding engine stopped")

    def _build_model_info(self) -> dict:
        cfg = self._model_config
        info: dict = {
            "model_id": settings.model_id,
            "model_name": settings.model_short_name,
            "model_owner": settings.model_owner,
            "dimension": self._dimension,
            "max_length": settings.max_length,
            "pooling": self._pooling,
            "normalize": settings.normalize,
            "model_handles_pooling": self._model_does_pooling,
        }

        auto_fields = {
            "hidden_size": "hidden_size",
            "num_hidden_layers": "num_layers",
            "num_attention_heads": "num_attention_heads",
            "num_key_value_heads": "num_kv_heads",
            "intermediate_size": "intermediate_size",
            "vocab_size": "vocab_size",
            "max_position_embeddings": "max_position_embeddings",
            "model_type": "model_type",
            "architectures": "architectures",
        }
        for config_key, info_key in auto_fields.items():
            if config_key in cfg:
                info[info_key] = cfg[config_key]

        if settings.matryoshka_dim > 0:
            info["matryoshka_dim"] = settings.matryoshka_dim

        model_max = cfg.get("max_position_embeddings", 0)
        if model_max > 0:
            info["effective_max_length"] = min(settings.max_length, model_max)

        return info

    def _load_model(self) -> None:
        model_path = snapshot_download(settings.model_id)
        logger.info("Model path: %s", model_path)

        model_dir = Path(model_path)

        self._tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True
        )

        with open(model_dir / "config.json") as f:
            model_config = json.load(f)
        self._model_config = model_config

        self._dimension = model_config.get("hidden_size", 1024)
        if settings.matryoshka_dim > 0:
            self._dimension = settings.matryoshka_dim

        model_max_pos = model_config.get("max_position_embeddings", 0)
        if model_max_pos > 0 and settings.max_length > model_max_pos:
            logger.info(
                "MAX_LENGTH=%d exceeds model max_position_embeddings=%d, capping",
                settings.max_length, model_max_pos,
            )

        if settings.pooling == "auto":
            self._pooling = _detect_pooling(model_config)
        else:
            self._pooling = settings.pooling
        logger.info("Pooling strategy: %s", self._pooling)

        model_py = model_dir / "model.py"
        if model_py.exists():
            self._load_custom_model(model_dir, model_config)
        else:
            raise RuntimeError(
                f"No model.py found in {model_dir}. "
                "MLX embedding models must include a model.py with the model definition."
            )

        mx.eval(self._model.parameters())
        self._model.eval()

        # 缓存 model_info 和 memory fns（不变数据，只算一次）
        self._model_info_cache = self._build_model_info()
        self._memory_fns = _resolve_memory_fns()

        logger.info(
            "Model loaded: %s, dimension=%d, pooling=%s, model_handles_pooling=%s",
            settings.model_id,
            self._dimension,
            self._pooling,
            self._model_does_pooling,
        )

    def _load_custom_model(
        self, model_dir: Path, model_config: dict
    ) -> None:
        spec = importlib.util.spec_from_file_location(
            "hf_model", model_dir / "model.py"
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load model.py from {model_dir}")
        hf_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hf_module)

        model_class = _find_model_class(hf_module)
        if model_class is None:
            raise RuntimeError(
                f"No nn.Module subclass found in {model_dir / 'model.py'}"
            )
        logger.info("Using model class: %s", model_class.__name__)

        self._model = model_class(model_config)

        weight_files = sorted(model_dir.glob("model*.safetensors"))
        if not weight_files:
            raise RuntimeError(f"No safetensors files found in {model_dir}")

        weights: dict = {}
        for wf in weight_files:
            weights.update(mx.load(str(wf)))
        self._model.load_weights(list(weights.items()))

        self._model_does_pooling = self._probe_model_output()

    def _probe_model_output(self) -> bool:
        try:
            dummy_ids = mx.array([[1, 2, 3]])
            dummy_mask = mx.array([[1, 1, 1]])
            out = self._model(dummy_ids, attention_mask=dummy_mask)
            if isinstance(out, tuple):
                out = out[0]
            mx.eval(out)
            if out.ndim == 2:
                logger.info("Model output is 2D — model handles pooling internally")
                return True
            logger.info(
                "Model output is %dD (shape=%s) — engine will apply pooling",
                out.ndim, out.shape,
            )
            return False
        except Exception as e:
            logger.warning("Probe failed (%s), assuming model does NOT pool", e)
            return False

    def _pool(
        self,
        hidden_states: mx.array,
        attention_mask: mx.array,
    ) -> mx.array:
        if self._pooling == "cls":
            return hidden_states[:, 0, :]

        if self._pooling == "last":
            seq_lengths = mx.sum(attention_mask, axis=1).astype(mx.int32)
            pooled: list = []
            for i in range(hidden_states.shape[0]):
                idx = int(seq_lengths[i].item()) - 1
                pooled.append(hidden_states[i, idx, :])
            return mx.stack(pooled)

        # mean pooling (default)
        mask_expanded = attention_mask[:, :, None].astype(hidden_states.dtype)
        summed = mx.sum(hidden_states * mask_expanded, axis=1)
        counts = mx.sum(mask_expanded, axis=1)
        return summed / mx.maximum(counts, 1e-9)

    def _warmup(self) -> None:
        logger.info("Warming up...")
        self._encode_batch(["warmup"])
        logger.info("Warmup complete")

    def _encode_batch(
        self, texts: list[str]
    ) -> tuple[list[list[float]], int]:
        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=settings.max_length,
            return_tensors="np",
        )

        input_ids = mx.array(encoded["input_ids"])
        attention_mask = mx.array(encoded["attention_mask"])
        total_tokens = int(mx.sum(attention_mask).item())

        output = self._model(input_ids, attention_mask=attention_mask)
        if isinstance(output, tuple):
            output = output[0]

        if self._model_does_pooling:
            embeddings = output
        else:
            embeddings = self._pool(output, attention_mask)

        if settings.matryoshka_dim > 0:
            embeddings = embeddings[:, : settings.matryoshka_dim]

        if settings.normalize:
            norms = mx.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / mx.maximum(norms, 1e-12)

        mx.eval(embeddings)
        return embeddings.tolist(), total_tokens

    def _collect_memory(self) -> None:
        if self._memory_fns is None:
            return
        try:
            get_active, get_peak, get_cache = self._memory_fns
            collector.update_memory(
                get_active() / 1024 / 1024,
                get_peak() / 1024 / 1024,
                get_cache() / 1024 / 1024,
            )
        except Exception:
            logger.debug("Memory collection failed", exc_info=True)

    def _inference_loop(self) -> None:
        logger.info("Inference thread started")
        while self._running:
            batch: list[InferenceRequest] = []
            total_texts: list[str] = []

            try:
                req = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            batch.append(req)
            total_texts.extend(req.texts)

            deadline = time.monotonic() + settings.batch_timeout_ms / 1000.0
            while len(total_texts) < settings.max_batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    req = self._queue.get(timeout=remaining)
                    batch.append(req)
                    total_texts.extend(req.texts)
                except queue.Empty:
                    break

            collector.set_active_batch_size(len(total_texts))
            collector.set_queue_size(self._queue.qsize())

            try:
                t0 = time.perf_counter()
                all_embeddings, total_tokens = self._encode_batch(total_texts)
                latency = time.perf_counter() - t0

                collector.record_batch(len(total_texts), latency)
                collector.set_active_batch_size(0)
                logger.debug(
                    "Batch done: %d texts, %d tokens, %.1f ms",
                    len(total_texts), total_tokens, latency * 1000,
                )

                self._collect_memory()

                offset = 0
                for req in batch:
                    n = len(req.texts)
                    result_embeddings = all_embeddings[offset : offset + n]
                    req_tokens = int(total_tokens * n / len(total_texts))
                    req.loop.call_soon_threadsafe(
                        req.future.set_result,
                        (result_embeddings, req_tokens),
                    )
                    offset += n

            except Exception as e:
                logger.exception("Inference error: %s", e)
                collector.record_error()
                collector.set_active_batch_size(0)
                for req in batch:
                    if not req.future.done():
                        req.loop.call_soon_threadsafe(
                            req.future.set_exception, e
                        )

        logger.info("Inference thread stopped")

    async def embed(
        self, texts: list[str]
    ) -> tuple[list[list[float]], int]:
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        self._queue.put(
            InferenceRequest(texts=texts, future=future, loop=loop)
        )
        return await future


engine = EmbeddingEngine()
