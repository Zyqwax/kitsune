"""Kitsune OpenAI uyumlu API sunucusu ve Web UI baslatici.

Kullanim:
    python scripts/run_server.py --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

_ROOT_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_ROOT_DIR / "src")
for _p in (str(_ROOT_DIR), _SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from web.server import KitsuneAPIService, create_http_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Kitsune OpenAI API + Web UI sunucusu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--train-from-season", default="2020/21")
    args = parser.parse_args()

    service = KitsuneAPIService(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        train_from_season=args.train_from_season,
    )
    server = create_http_server(service, host=args.host, port=args.port)
    threading.Thread(target=service.initialize, daemon=True).start()
    print(f"Kitsune API & Web UI dinliyor: http://{args.host}:{args.port}")
    print(f"  - Web UI:           http://{args.host}:{args.port}/")
    print(f"  - OpenAI Base URL:  http://{args.host}:{args.port}/v1")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nSunucu kapatiliyor...")
        server.shutdown()


if __name__ == "__main__":
    main()
