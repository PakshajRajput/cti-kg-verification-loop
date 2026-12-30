"""Prepare persistent CTI indexes and launch the FastAPI worker."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    data_dir = Path(os.environ.get("DATA_DIR", "data"))
    data_dir.mkdir(parents=True, exist_ok=True)

    # The data/indexes are built on the attached persistent disk at first boot.
    # Subsequent restarts reuse the cached CTINexus, ATT&CK, Chroma, and BM25 assets.
    subprocess.run([sys.executable, "scripts/setup_data.py"], check=True)

    port = os.environ.get("PORT", "10000")
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "uvicorn",
            "src.api.main:app",
            "--host",
            "0.0.0.0",
            "--port",
            port,
        ],
    )


if __name__ == "__main__":
    main()
