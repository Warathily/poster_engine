"""Unicode-safe image & file I/O utilities for Windows paths (e.g., G:\\闪卡)."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_image_rgb(path: Path) -> np.ndarray:
    """Load an image as uint8 RGB numpy array (H, W, 3) with Unicode path safety."""
    with Image.open(path) as img:
        img.load()
        rgb = img.convert("RGB")
        return np.asarray(rgb, dtype=np.uint8)


def read_image_rgba(path: Path) -> np.ndarray:
    """Load an image as uint8 Straight-Alpha RGBA numpy array (H, W, 4) with Unicode path safety."""
    with Image.open(path) as img:
        img.load()
        rgba = img.convert("RGBA")
        return np.asarray(rgba, dtype=np.uint8)


def write_image_rgb(path: Path, rgb: np.ndarray, quality: int = 95, compress_level: int = 1) -> Path:
    """Write a uint8 RGB numpy array to disk safely on Unicode paths."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    if ext in (".jpg", ".jpeg"):
        img.save(path, format="JPEG", quality=quality)
    else:
        img.save(path, format="PNG", compress_level=compress_level)
    return path


def write_image_rgba(path: Path, rgba: np.ndarray, compress_level: int = 1) -> Path:
    """Write a uint8 Straight-Alpha RGBA numpy array (H, W, 4) as PNG safely on Unicode paths."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(rgba, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGBA").save(path, format="PNG", compress_level=compress_level)
    return path


def write_mask_uint8(path: Path, mask: np.ndarray, compress_level: int = 1) -> Path:
    """Write a single-channel uint8 grayscale mask [0, 255] as PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(mask, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(path, format="PNG", compress_level=compress_level)
    return path


def write_depth_16bit_png(path: Path, closeness_01: np.ndarray) -> Path:
    """Write normalized closeness float [0, 1] as 16-bit unsigned grayscale PNG [0, 65535]."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.rint(np.clip(closeness_01, 0.0, 1.0) * 65535.0).astype(np.uint16)
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise RuntimeError(f"Failed to encode 16-bit PNG: {path}")
    path.write_bytes(buf.tobytes())
    return path


def read_depth_16bit_png(path: Path) -> np.ndarray:
    """Read a 16-bit unsigned grayscale PNG back to float32 closeness in [0.0, 1.0]."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    arr = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError(f"Cannot decode 16-bit depth image: {path}")
    if arr.dtype != np.uint16:
        raise ValueError(f"Expected uint16 PNG, got {arr.dtype}: {path}")
    return arr.astype(np.float32) / 65535.0


def copy_file_verbatim(src: Path, dst: Path) -> Path:
    """Byte-for-byte non-destructive copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
