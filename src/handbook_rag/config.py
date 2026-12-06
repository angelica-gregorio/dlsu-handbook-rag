"""Load the YAML config and environment settings."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


@lru_cache
def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    load_dotenv(ROOT / ".env")
    cfg_path = Path(path or os.getenv("RAG_CONFIG", DEFAULT_CONFIG))
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if url := os.getenv("HANDBOOK_URL"):
        cfg["handbook"]["url"] = url
    gen = cfg.setdefault("generation", {})
    gen["base_url"] = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
    gen["api_key"] = os.getenv("LLM_API_KEY", "ollama")
    gen["model"] = os.getenv("LLM_MODEL", "llama3.2")
    return cfg


def resolve(path: str) -> Path:
    """Resolve a config path relative to the repo root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
