"""Launch the minimalist Poster Card Studio web app (React + Tailwind/shadcn + FastAPI).

Usage:
    python scripts/launch_studio.py --host 127.0.0.1 --port 7868
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import uvicorn

from poster_engine.web.server import create_studio_app


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7868)
    args = parser.parse_args()

    app = create_studio_app()
    print(f"\n  Poster Card Studio -> http://{args.host}:{args.port}\n", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
