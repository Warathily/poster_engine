"""Module 1: Dynamic Poster Dataset Manager.

Discovers posters dynamically from any dataset directory and optional manifest file
without hardcoding poster filenames or paths. Validates image decodability, inspects
real dimensions/format/SHA-256, and never modifies source files.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Optional

from PIL import Image

from poster_engine.config import default_dataset_root, default_manifest_path
from poster_engine.io_utils import compute_sha256, read_json

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class PosterRecord:
    asset_id: str
    path: Path
    relative_path: str
    category: str
    exists: bool
    valid: bool
    width: int = 0
    height: int = 0
    image_format: str = ""
    color_mode: str = ""
    file_bytes: int = 0
    sha256: str = ""
    error: Optional[str] = None
    manifest_meta: dict = field(default_factory=dict)

    @property
    def display_label(self) -> str:
        title_zh = self.manifest_meta.get("title_zh")
        title = self.manifest_meta.get("title")
        if title_zh and title:
            return f"[{self.category}] {self.asset_id} — {title_zh} ({title})"
        if title_zh or title:
            return f"[{self.category}] {self.asset_id} — {title_zh or title}"
        return f"[{self.category}] {self.asset_id}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["path"] = str(self.path)
        return d


class PosterDataset:
    """Read-only manager for poster collections (single-image & batch support)."""

    def __init__(
        self,
        dataset_dir: Optional[Path] = None,
        manifest_path: Optional[Path] = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir) if dataset_dir else default_dataset_root()
        self.manifest_path = Path(manifest_path) if manifest_path else self._auto_detect_manifest(self.dataset_dir)
        self._manifest_index: dict[str, dict] = {}
        self._records: list[PosterRecord] = []
        self.refresh()

    @staticmethod
    def _auto_detect_manifest(dataset_dir: Path) -> Optional[Path]:
        candidates = [
            dataset_dir / "download_report.json",
            dataset_dir / "manifest.json",
            dataset_dir.parent / "manifest.json",
            default_manifest_path(),
        ]
        for c in candidates:
            if c.is_file():
                return c
        return None

    def _load_manifest_index(self) -> dict[str, dict]:
        index: dict[str, dict] = {}
        if not self.manifest_path or not self.manifest_path.is_file():
            return index
        rows = read_json(self.manifest_path)
        if not isinstance(rows, list):
            return index
        for row in rows:
            if not isinstance(row, dict):
                continue
            # Match by relative_path, stem (id_slug), or id
            rel = row.get("relative_path")
            if rel:
                index[Path(rel).as_posix().lower()] = row
                index[Path(rel).stem.lower()] = row
            if row.get("id") and row.get("slug"):
                stem = f"{row['id']}_{row['slug']}".lower()
                index[stem] = row
        return index

    @staticmethod
    def inspect_image(
        image_path: Path,
        base_dir: Optional[Path] = None,
        manifest_meta: Optional[dict] = None,
    ) -> PosterRecord:
        image_path = Path(image_path).resolve()
        if base_dir is not None:
            try:
                rel_path = image_path.relative_to(Path(base_dir).resolve()).as_posix()
                parts = Path(rel_path).parts
                category = parts[0] if len(parts) > 1 else "uncategorized"
            except ValueError:
                rel_path = image_path.name
                category = image_path.parent.name or "uncategorized"
        else:
            rel_path = image_path.name
            category = image_path.parent.name or "uncategorized"

        asset_id = image_path.stem
        meta = dict(manifest_meta or {})
        if not image_path.is_file():
            return PosterRecord(
                asset_id=asset_id,
                path=image_path,
                relative_path=rel_path,
                category=category,
                exists=False,
                valid=False,
                error="File does not exist",
                manifest_meta=meta,
            )

        try:
            file_bytes = image_path.stat().st_size
            sha256 = compute_sha256(image_path)
            with Image.open(image_path) as img:
                fmt = img.format or ""
                mode = img.mode
                w, h = img.size
                img.verify()
            with Image.open(image_path) as img:
                img.load()
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid image size: {w}x{h}")
            return PosterRecord(
                asset_id=asset_id,
                path=image_path,
                relative_path=rel_path,
                category=meta.get("category", category),
                exists=True,
                valid=True,
                width=w,
                height=h,
                image_format=fmt,
                color_mode=mode,
                file_bytes=file_bytes,
                sha256=sha256,
                manifest_meta=meta,
            )
        except Exception as exc:
            return PosterRecord(
                asset_id=asset_id,
                path=image_path,
                relative_path=rel_path,
                category=meta.get("category", category),
                exists=True,
                valid=False,
                file_bytes=image_path.stat().st_size if image_path.is_file() else 0,
                error=f"{type(exc).__name__}: {exc}",
                manifest_meta=meta,
            )

    def refresh(self) -> None:
        self._manifest_index = self._load_manifest_index()
        records: list[PosterRecord] = []
        if not self.dataset_dir.exists():
            self._records = []
            return
        discovered = sorted(
            p
            for p in self.dataset_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )
        for p in discovered:
            rel = p.relative_to(self.dataset_dir).as_posix()
            meta = (
                self._manifest_index.get(rel.lower())
                or self._manifest_index.get(p.stem.lower())
                or {}
            )
            records.append(self.inspect_image(p, base_dir=self.dataset_dir, manifest_meta=meta))
        self._records = records

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[PosterRecord]:
        return iter(self._records)

    @property
    def records(self) -> list[PosterRecord]:
        return list(self._records)

    @property
    def valid_records(self) -> list[PosterRecord]:
        return [r for r in self._records if r.valid]

    @property
    def categories(self) -> list[str]:
        return sorted({r.category for r in self._records})

    def get_by_asset_id(self, asset_id: str) -> Optional[PosterRecord]:
        for r in self._records:
            if r.asset_id == asset_id:
                return r
        return None

    def get_by_category(self, category: str) -> list[PosterRecord]:
        return [r for r in self._records if r.category == category]

    def select_representatives(self, per_category: int = 1) -> list[PosterRecord]:
        """Select the first N valid posters per category dynamically (zero hardcoding)."""
        selected: list[PosterRecord] = []
        for cat in self.categories:
            cat_recs = [r for r in self.valid_records if r.category == cat]
            selected.extend(cat_recs[:per_category])
        return selected

    def select_batch(
        self,
        asset_ids: Optional[Iterable[str]] = None,
        categories: Optional[Iterable[str]] = None,
        limit: Optional[int] = None,
    ) -> list[PosterRecord]:
        recs = self.valid_records
        if asset_ids is not None:
            wanted = set(asset_ids)
            recs = [r for r in recs if r.asset_id in wanted]
        if categories is not None:
            cats = set(categories)
            recs = [r for r in recs if r.category in cats]
        if limit is not None:
            recs = recs[:limit]
        return recs

    def integrity_summary(self) -> dict:
        valid = [r for r in self._records if r.valid]
        invalid = [r for r in self._records if not r.valid]
        hashes = {}
        duplicates = []
        for r in valid:
            if r.sha256 in hashes:
                duplicates.append((hashes[r.sha256], r.asset_id))
            else:
                hashes[r.sha256] = r.asset_id
        by_category = {
            cat: len([r for r in valid if r.category == cat])
            for cat in self.categories
        }
        return {
            "dataset_dir": str(self.dataset_dir),
            "manifest_path": str(self.manifest_path) if self.manifest_path else None,
            "total_discovered": len(self._records),
            "valid_count": len(valid),
            "invalid_count": len(invalid),
            "duplicate_hashes": duplicates,
            "by_category": by_category,
            "invalid_records": [r.to_dict() for r in invalid],
        }
