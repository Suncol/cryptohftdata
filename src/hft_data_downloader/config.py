"""Configuration defaults and environment loading for HFT data downloads."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Sequence, Tuple

import cryptohftdata as chd

#: Default five datasets requested for a symbol-day pull.
DEFAULT_DATASETS: Tuple[str, ...] = (
    "trades",
    "orderbook",
    "mark_price",
    "open_interest",
    "liquidations",
)

#: All per-symbol high-frequency datasets supported by the downloader.
SUPPORTED_DATASETS: Tuple[str, ...] = (
    "trades",
    "orderbook",
    "mark_price",
    "open_interest",
    "liquidations",
    "ticker",
)

#: Mapping from dataset identifier to CryptoHFTDataClient method name.
DATASET_METHOD_MAP: dict[str, str] = {
    "trades": "get_trades",
    "orderbook": "get_orderbook",
    "mark_price": "get_mark_price",
    "open_interest": "get_open_interest",
    "liquidations": "get_liquidations",
    "ticker": "get_ticker",
}

ENV_API_KEY = "CRYPTOHFTDATA_API_KEY"

DownloadMode = Literal["bulk", "dataframe"]
BulkLayout = Literal["hive", "mirror"]
BulkTransport = Literal["auto", "s3", "api"]


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def load_env_file(
    env_path: Optional[Path | str] = None,
    *,
    override: bool = False,
) -> Optional[Path]:
    """Load simple ``KEY=VALUE`` entries from a ``.env`` file into ``os.environ``.

    Searches ``env_path`` if given, otherwise checks ``Path.cwd() / ".env"`` and
    parent directories up to the project root.
    """
    candidates: list[Path] = []
    if env_path is not None:
        candidates.append(Path(env_path).expanduser())
    else:
        cwd = Path.cwd()
        candidates.append(cwd / ".env")
        for parent in cwd.parents:
            candidates.append(parent / ".env")
            if (parent / "pyproject.toml").exists() or (parent / ".git").exists():
                break

    found: Optional[Path] = None
    for candidate in candidates:
        if candidate.is_file():
            found = candidate
            break

    if found is None:
        return None

    for raw_line in found.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = _strip_quotes(value.strip())
        if not key:
            continue
        if override or key not in os.environ or not os.environ[key]:
            os.environ[key] = value

    return found


def resolve_api_key(
    api_key: Optional[str] = None,
    *,
    env_path: Optional[Path | str] = None,
) -> Optional[str]:
    """Resolve the API key from explicit argument, environment, or ``.env`` file."""
    if api_key:
        return api_key.strip()
    existing = os.environ.get(ENV_API_KEY)
    if existing:
        return existing.strip()
    load_env_file(env_path)
    loaded = os.environ.get(ENV_API_KEY)
    return loaded.strip() if loaded else None


def normalize_datasets(datasets: Sequence[str]) -> Tuple[str, ...]:
    """Validate and deduplicate dataset names while preserving order."""
    if isinstance(datasets, str):
        datasets = [datasets]

    normalized: list[str] = []
    seen: set[str] = set()
    for item in datasets:
        name = item.strip().lower()
        if not name:
            continue
        if name not in SUPPORTED_DATASETS:
            raise ValueError(
                f"Unsupported dataset {item!r}. Supported: {', '.join(SUPPORTED_DATASETS)}"
            )
        if name not in seen:
            seen.add(name)
            normalized.append(name)

    if not normalized:
        raise ValueError("At least one dataset must be specified.")
    return tuple(normalized)


@dataclass(frozen=True)
class DownloadConfig:
    """Reusable configuration for single-day and batch downloads."""

    exchange: str = chd.exchanges.BINANCE_FUTURES
    output_dir: Path = Path("data")
    datasets: Tuple[str, ...] = DEFAULT_DATASETS
    mode: DownloadMode = "bulk"
    layout: BulkLayout = "hive"
    merge_daily: bool = False
    remove_hourly: bool = False
    overwrite: bool = False
    max_workers: int = 16
    transport: BulkTransport = "auto"
    timeout: int = 60
    max_retries: int = 3
    continue_on_error: bool = True
