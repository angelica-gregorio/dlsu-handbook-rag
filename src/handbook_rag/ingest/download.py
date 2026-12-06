"""Download the handbook PDF. The PDF is not committed to the repo."""

from __future__ import annotations

from pathlib import Path

import requests


def download(url: str, dest: Path, overwrite: bool = False) -> Path:
    if dest.exists() and not overwrite:
        print(f"Already present: {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, timeout=60, headers={"User-Agent": "handbook-rag/0.1"})
    resp.raise_for_status()
    if not resp.content.startswith(b"%PDF"):
        raise ValueError(f"{url} did not return a PDF")
    dest.write_bytes(resp.content)
    print(f"Saved {len(resp.content) / 1e6:.1f} MB -> {dest}")
    return dest
