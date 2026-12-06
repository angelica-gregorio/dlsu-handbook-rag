"""Download the DLSU student handbook PDF into data/raw/.

The PDF is not committed: it belongs to DLSU. If the URL changes or is
blocked, download it manually and place it at the configured pdf_path.
"""

import argparse

from handbook_rag.config import load_config, resolve
from handbook_rag.ingest.download import download

if __name__ == "__main__":
    cfg = load_config()["handbook"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=cfg["url"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    download(args.url, resolve(cfg["pdf_path"]), overwrite=args.force)
