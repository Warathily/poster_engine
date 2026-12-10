"""Standalone CLI tool to generate QA/inspection previews for any Card Asset Bundle or ZIP.

Examples:
    python scripts/inspect_card_bundle.py outputs/card_bundles/01_interstellar
    python scripts/inspect_card_bundle.py outputs/studio_bundles/41_chainsaw_man.zip --bokeh
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from poster_engine.diagnostics import generate_bundle_diagnostics, inspect_card_bundle_zip


def main() -> int:
    parser = argparse.ArgumentParser(
        description="On-demand QA preview & diagnostics generator for Poster Card Asset Bundles."
    )
    parser.add_argument(
        "target",
        type=Path,
        help="Path to a Card Asset Bundle directory (containing card_manifest.json) or .zip archive",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output directory for generated diagnostic images (defaults to <target>_diagnostics)",
    )
    parser.add_argument("--yaw", type=float, default=10.0, help="Stereo yaw angle in degrees (default: 10.0)")
    parser.add_argument("--pitch", type=float, default=0.0, help="Stereo pitch angle in degrees (default: 0.0)")
    parser.add_argument("--no-bokeh", action="store_true", help="Disable layered cinema DoF preview render")
    parser.add_argument("--bokeh-intensity", type=float, default=0.45, help="DoF aperture strength [0..1]")
    parser.add_argument("--preview-max-dim", type=int, default=900, help="Max side length for stereo grid")
    args = parser.parse_args()

    target: Path = args.target
    if target.is_file() and target.suffix.lower() == ".zip":
        report = inspect_card_bundle_zip(
            target,
            output_dir=args.out,
            yaw_deg=args.yaw,
            pitch_deg=args.pitch,
            enable_bokeh=not args.no_bokeh,
            bokeh_intensity=args.bokeh_intensity,
            preview_max_dim=args.preview_max_dim,
        )
    elif target.is_dir():
        report = generate_bundle_diagnostics(
            target,
            output_dir=args.out,
            yaw_deg=args.yaw,
            pitch_deg=args.pitch,
            enable_bokeh=not args.no_bokeh,
            bokeh_intensity=args.bokeh_intensity,
            preview_max_dim=args.preview_max_dim,
        )
    else:
        print(f"[ERROR] Target does not exist or is unsupported: {target}", file=sys.stderr)
        return 2

    print(f"Asset ID       : {report['asset_id']} (track={report['track']}, profile={report['bundle_profile']})")
    print(f"Bundle Valid   : {report['bundle_valid']} | Layers: {report['layer_count']}")
    print(f"Bundle Size    : {report['bundle_size_bytes'] / 1048576.0:.2f} MB")
    print(f"Diagnostics Dir: {report['output_dir']} ({report['diagnostics_size_bytes'] / 1048576.0:.2f} MB, {report['elapsed_ms']:.0f} ms)")
    for k, v in (report.get("files") or {}).items():
        if v:
            print(f"  - {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
