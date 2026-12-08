"""GPU regression on movie-name lettering visible in the existing poster set."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from poster_engine.config import default_outputs_root
from poster_engine.dataset import PosterDataset
from poster_engine.io_utils import read_image_rgb, write_json
from poster_engine.typography.title_engine import MovieTitleEngine


def main():
    dataset = PosterDataset()
    # Human-readable reference transcriptions, not input to either model.
    cases = [
        ("02_lotr_fellowship", "THE LORD OF THE RINGS", "THE FELLOWSHIP OF THE RING"),
        ("04_dark", "DARK", None),
        ("07_avengers_endgame", "AVENGERS", "ENDGAME"),
        ("08_star_wars_force_awakens", "STAR WARS", "THE FORCE AWAKENS"),
    ]
    normalize = lambda s: "".join(c for c in s.casefold() if c.isalnum())
    root = default_outputs_root() / "title_validation"
    results = []
    for asset_id, title, subtitle in cases:
        print(f"START {asset_id}", flush=True)
        rec = dataset.get_by_asset_id(asset_id)
        try:
            result = MovieTitleEngine().extract(read_image_rgb(rec.path))
            MovieTitleEngine.export(root / asset_id, rec.path, result)
            actual_title = normalize(" ".join(r.text for r in result.regions if r.role == "title"))
            actual_subtitle = normalize(" ".join(r.text for r in result.regions if r.role == "subtitle"))
            assert actual_title == normalize(title), (actual_title, title)
            assert actual_subtitle == normalize(subtitle or ""), (actual_subtitle, subtitle)
            main_alpha = result.layers["title"][:, :, 3]
            sub_alpha = result.layers["subtitle"][:, :, 3]
            assert not np.any((main_alpha > 0) & (sub_alpha > 0)), "图层重复覆盖"
            assert np.count_nonzero(main_alpha) > 100, "主标题为空"
            if subtitle:
                assert np.count_nonzero(sub_alpha) > 100, "副标题为空"
            if asset_id == "02_lotr_fellowship":
                # Poster-specific exclusion areas reviewed from the actual source:
                # upper tagline and billing below the subtitle must stay transparent.
                alpha = result.layers["combined"][:, :, 3]
                assert not np.any(alpha[:1300]), "混入上方宣传语"
                assert not np.any(alpha[1538:]), "混入演员表或其他下方小字"
                assert np.count_nonzero(alpha[1390:1530, 280:600]) > 1000, "片名左半部分缺失"
            row = {"asset_id": asset_id, "status": "passed", **result.report}
            print(f"PASS {asset_id} {result.report['total_time_ms']} ms", flush=True)
        except Exception as exc:
            row = {"asset_id": asset_id, "status": "failed", "error": str(exc)}
            print(f"FAIL {asset_id}: {exc}", flush=True)
        results.append(row)
        write_json(root / "report.json", results)
    print(json.dumps({"passed": sum(r["status"] == "passed" for r in results), "total": len(results)}))
    return int(any(r["status"] != "passed" for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
