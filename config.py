import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _env_bool(key: str, default: bool) -> bool:
    val = os.environ.get(key)
    if val is None:
        return default
    return val.lower() in ("true", "1", "yes")


def _env_int(key: str, default: int) -> int:
    val = os.environ.get(key)
    if val is None:
        return default
    return int(val)


@dataclass(frozen=True)
class Settings:
    # 模型参数
    model_id: str = field(
        default_factory=lambda: _env(
            "MODEL_ID", "jinaai/jina-embeddings-v5-text-small-retrieval-mlx"
        )
    )
    max_length: int = field(default_factory=lambda: _env_int("MAX_LENGTH", 8192))
    normalize: bool = field(default_factory=lambda: _env_bool("NORMALIZE", True))
    matryoshka_dim: int = field(
        default_factory=lambda: _env_int("MATRYOSHKA_DIM", 0)
    )
    dtype: str = field(default_factory=lambda: _env("DTYPE", "float16"))
    pooling: str = field(
        default_factory=lambda: _env("POOLING", "auto")
    )  # auto / mean / last / cls

    # 性能参数
    max_batch_size: int = field(
        default_factory=lambda: _env_int("MAX_BATCH_SIZE", 32)
    )
    batch_timeout_ms: int = field(
        default_factory=lambda: _env_int("BATCH_TIMEOUT_MS", 10)
    )

    # 服务参数
    host: str = field(default_factory=lambda: _env("HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: _env_int("PORT", 9100))
    api_key: str = field(
        default_factory=lambda: _env("API_KEY", "")
    )  # 为空则不鉴权

    @property
    def model_short_name(self) -> str:
        return self.model_id.split("/")[-1]

    @property
    def model_owner(self) -> str:
        return self.model_id.split("/")[0] if "/" in self.model_id else "local"


settings = Settings()
