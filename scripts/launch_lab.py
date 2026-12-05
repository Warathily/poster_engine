"""CLI: Launch interactive Gradio Poster Lab."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr

from poster_engine.lab import create_poster_lab_app


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch Poster Lab (Gradio + WebGL).")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    args = parser.parse_args()

    demo = create_poster_lab_app(dataset_dir=args.dataset_dir)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        theme=gr.themes.Soft(),
        inbrowser=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
