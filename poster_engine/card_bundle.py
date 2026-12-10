"""Standard Digital Trading Card Asset Bundle Exporter, Validator & Loader (Protocol v2.1.0).

Unifies the outputs of Track 1 (`LiveActionDepthEngine`), Track 2 (`AnimeDepthEngine`),
and Track 3 (`GraphicFlatDepthEngine`) into ONE self-contained, portable directory & ZIP
package ready for real-time WebGL / Three.js / Unity / mobile trading-card renderers.

Bundle layout (all paths inside `card_manifest.json` are POSIX-relative to bundle root):
    <bundle_dir>/
    ├── card_manifest.json              # Protocol v2.1.0 master descriptor
    ├── source/
    │   └── original.<ext>              # Verbatim read-only copy of input poster
    ├── scene/
    │   ├── clean_scene.png             # Full-resolution text-free scene
    │   ├── refined_depth_16bit.png     # Full-resolution uint16 closeness (65535=near, 0=far)
    │   ├── depth_vis.png               # Colorized depth visualization
    │   └── subject_alpha.png           # Optional 8-bit foreground subject mask
    ├── layers/
    │   ├── 00_bg_scene.png             # Back-to-front Straight-Alpha RGBA layers
    │   ├── 00_bg_scene_depth16.png     # Optional per-layer 16-bit depth (only when allow_depth_warp=True)
    │   └── ...
    ├── masks/                          # Optical shader masks for Phase 2 foil/holo/emboss
    │   ├── title_foil_mask.png         # 8-bit alpha mask of title + subtitle typography
    │   ├── subject_rim_mask.png        # 8-bit edge-band mask around foreground silhouette
    │   └── text_removal_mask.png       # Optional text removal mask from CleanScene stage
    └── preview/
        ├── card_composite.png          # Zero-parallax 2D composite check
        ├── parallax_grid.png           # Left / Center / Right stereo check strip
        └── dof_bokeh.png               # Final styled/bokeh preview
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any, Literal, Optional
import zipfile

BundleProfile = Literal["production", "full"]

import cv2
import numpy as np

from poster_engine.io_utils import (
    compute_sha256,
    copy_file_verbatim,
    read_image_rgba,
    write_depth_16bit_png,
    write_image_rgb,
    write_image_rgba,
    write_json,
    write_mask_uint8,
)
from poster_engine.layers.seethrough_backend import MultiLayerStack, ParallaxLayer

CARD_BUNDLE_PROTOCOL_VERSION = "2.1.0"
CARD_BUNDLE_SCHEMA = "poster_card_bundle"


def _safe_slug(name: str) -> str:
    cleaned = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(name).strip())
    return cleaned or "layer"


def infer_layer_role(layer: ParallaxLayer) -> str:
    """Infer semantic card layer role from metadata or canonical layer name."""
    meta_role = str((layer.metadata or {}).get("role", "")).strip().lower()
    if meta_role in ("background", "midground", "subject", "shadow", "title_shadow", "subtitle", "title"):
        return "shadow" if meta_role == "title_shadow" else meta_role

    low = layer.name.strip().lower()
    if layer.is_background or low.startswith("bg_") or low == "scene_plane":
        return "background"
    if "shadow" in low:
        return "shadow"
    if "subtitle" in low:
        return "subtitle"
    if "title" in low:
        return "title"
    if "mid" in low:
        return "midground"
    return "subject"


def build_title_foil_mask(stack: MultiLayerStack) -> Optional[np.ndarray]:
    """Combine main title & subtitle alpha into a uint8 [0..255] foil/emboss shader mask."""
    h, w = stack.canvas_height, stack.canvas_width
    acc = np.zeros((h, w), dtype=np.uint8)
    found = False
    for ly in stack.layers:
        role = infer_layer_role(ly)
        if role in ("title", "subtitle"):
            a = ly.rgba[:, :, 3]
            if a.shape != (h, w):
                a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
            if np.any(a > 8):
                acc = np.maximum(acc, a)
                found = True
    return acc if found else None


def build_subject_rim_mask(
    subject_alpha: Optional[np.ndarray],
    *,
    band_ratio: float = 0.010,
) -> Optional[np.ndarray]:
    """Generate a smooth uint8 silhouette edge-band mask for holographic rim-light shaders."""
    if subject_alpha is None:
        return None
    a = np.clip(np.asarray(subject_alpha, dtype=np.float32), 0.0, 1.0)
    if float(np.mean(a > 0.4)) < 0.005:
        return None
    h, w = a.shape[:2]
    band_px = max(3, min(24, int(round(max(h, w) * band_ratio))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band_px + 1, 2 * band_px + 1))
    bin_u8 = (a > 0.45).astype(np.uint8) * 255
    dil = cv2.dilate(bin_u8, k)
    ero = cv2.erode(bin_u8, k)
    rim = cv2.subtract(dil, ero).astype(np.float32) / 255.0
    # Restrict rim primarily to inside/contour of foreground so glow hugs the silhouette cleanly
    rim = rim * np.clip(a * 1.4, 0.0, 1.0)
    k_blur = max(3, (band_px | 1))
    rim = cv2.GaussianBlur(rim, (k_blur, k_blur), max(1.0, band_px * 0.35))
    mx = float(np.max(rim))
    if mx > 1e-4:
        rim = np.clip(rim / mx, 0.0, 1.0)
    return np.clip(np.rint(rim * 255.0), 0, 255).astype(np.uint8)


def recommend_card_render_defaults(
    track: str,
    *,
    scene_mode: str = "character",
    backdrop_style: str = "auto",
    focus_depth: float = 0.50,
    max_shift_ratio: Optional[float] = None,
) -> dict[str, Any]:
    """Provide track-aware real-time renderer defaults for downstream trading-card players."""
    if track == "graphic_flat":
        shift = float(max_shift_ratio) if max_shift_ratio is not None else 0.007
        return {
            "recommended_max_shift_ratio": round(shift, 5),
            "recommended_focus_depth": round(float(focus_depth), 4),
            "allow_tilt_deg": [10.0, 7.0],
            "recommended_foil_mode": "title_emboss_foil",
            "recommended_holo_strength": 0.45,
            "preserve_sharp_edges": True,
        }
    if track == "anime":
        shift = float(max_shift_ratio) if max_shift_ratio is not None else 0.009
        return {
            "recommended_max_shift_ratio": round(shift, 5),
            "recommended_focus_depth": round(float(focus_depth), 4),
            "allow_tilt_deg": [12.0, 8.0],
            "recommended_foil_mode": "holo_cel_rim" if backdrop_style != "graphic_flat" else "title_metallic_foil",
            "recommended_holo_strength": 0.55,
            "preserve_sharp_edges": True,
        }
    # live_action
    default_shift = 0.012 if scene_mode == "scenic" else 0.008
    shift = float(max_shift_ratio) if max_shift_ratio is not None else default_shift
    return {
        "recommended_max_shift_ratio": round(shift, 5),
        "recommended_focus_depth": round(float(focus_depth), 4),
        "allow_tilt_deg": [12.0, 8.0],
        "recommended_foil_mode": "title_gold_foil",
        "recommended_holo_strength": 0.40,
        "preserve_sharp_edges": False,
    }


class CardAssetBundleExporter:
    """Exports a self-contained Protocol v2.1.0 Digital Trading Card Asset Bundle.

    Supports two profiles:
      - `include_diagnostics=False` (`bundle_profile="production"`):
        Compact delivery package containing ONLY what real-time 3D parallax + DoF +
        foil/rim shaders need: `card_manifest.json`, `layers/*.png` (+ `*_depth16.png`
        only when `allow_depth_warp=True`), and `masks/title_foil_mask.png` &
        `masks/subject_rim_mask.png`. Cuts storage by 65%-80% and skips slow CPU preview renders.
      - `include_diagnostics=True` (`bundle_profile="full"`):
        Full archival/QA bundle additionally including `source/original.*`, `scene/*`,
        `masks/text_removal_mask.png`, and `preview/*`.
    """

    @staticmethod
    def export(
        bundle_dir: Path,
        *,
        asset_id: str,
        source_path: Path,
        clean_scene_rgb: Optional[np.ndarray] = None,
        refined_closeness: Optional[np.ndarray] = None,
        depth_vis_rgb: Optional[np.ndarray] = None,
        layer_stack: MultiLayerStack,
        parallax_grid_rgb: Optional[np.ndarray] = None,
        dof_bokeh_rgb: Optional[np.ndarray] = None,
        routing_dict: dict[str, Any],
        track: str,
        focus_depth: float,
        max_shift_ratio: Optional[float] = None,
        subject_alpha: Optional[np.ndarray] = None,
        text_removal_mask: Optional[np.ndarray] = None,
        metrics: Optional[dict[str, Any]] = None,
        provenance: Optional[dict[str, Any]] = None,
        include_diagnostics: bool = True,
        pack_zip: bool = False,
        zip_path: Optional[Path] = None,
    ) -> dict[str, Any]:
        bundle_dir = Path(bundle_dir)
        source_dir = bundle_dir / "source"
        scene_dir = bundle_dir / "scene"
        layers_dir = bundle_dir / "layers"
        masks_dir = bundle_dir / "masks"
        preview_dir = bundle_dir / "preview"

        if include_diagnostics:
            for d in (source_dir, scene_dir, layers_dir, masks_dir, preview_dir):
                d.mkdir(parents=True, exist_ok=True)
        else:
            # Ensure stale diagnostic directories/files from an earlier full export do not leak into compact ZIPs
            for stale_dir in (source_dir, scene_dir, preview_dir):
                if stale_dir.is_dir():
                    shutil.rmtree(stale_dir, ignore_errors=True)
            for d in (layers_dir, masks_dir):
                d.mkdir(parents=True, exist_ok=True)
            stale_rem = masks_dir / "text_removal_mask.png"
            if stale_rem.is_file():
                stale_rem.unlink(missing_ok=True)

        # Clean stale layer PNGs if re-exporting to an existing bundle_dir
        for old_f in layers_dir.glob("*.png"):
            old_f.unlink(missing_ok=True)

        # 1. Source metadata (verbatim source copy only in full/diagnostic profile)
        source_path = Path(source_path)
        src_rel: Optional[str] = None
        if include_diagnostics:
            ext = source_path.suffix.lower() or ".png"
            src_copy = copy_file_verbatim(source_path, source_dir / f"original{ext}")
            src_sha256 = compute_sha256(src_copy)
            src_rel = src_copy.relative_to(bundle_dir).as_posix()
        else:
            src_sha256 = compute_sha256(source_path) if source_path.is_file() else ""

        h, w = int(layer_stack.canvas_height), int(layer_stack.canvas_width)

        # 2. Optional scene archival assets (full profile only)
        clean_rel: Optional[str] = None
        depth16_rel: Optional[str] = None
        depth_vis_rel: Optional[str] = None
        subj_rel: Optional[str] = None
        if include_diagnostics:
            if clean_scene_rgb is not None:
                clean_rel = write_image_rgb(scene_dir / "clean_scene.png", clean_scene_rgb).relative_to(bundle_dir).as_posix()
            if refined_closeness is not None:
                depth16_rel = write_depth_16bit_png(
                    scene_dir / "refined_depth_16bit.png", refined_closeness
                ).relative_to(bundle_dir).as_posix()
            if depth_vis_rgb is not None:
                depth_vis_rel = write_image_rgb(
                    scene_dir / "depth_vis.png", depth_vis_rgb
                ).relative_to(bundle_dir).as_posix()
            if subject_alpha is not None:
                subj_u8 = np.clip(np.rint(np.clip(subject_alpha, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
                subj_rel = write_mask_uint8(scene_dir / "subject_alpha.png", subj_u8).relative_to(bundle_dir).as_posix()

        # 3. Ordered back-to-front RGBA layers (preserving strict allow_depth_warp contract!)
        sorted_layers = sorted(
            enumerate(layer_stack.layers),
            key=lambda item: (float(item[1].closeness), item[0]),
        )
        layer_entries: list[dict[str, Any]] = []
        for out_idx, (_, ly) in enumerate(sorted_layers):
            sname = _safe_slug(ly.name)
            rgba_rel = f"layers/{out_idx:02d}_{sname}.png"
            rgba_arr = ly.rgba
            if rgba_arr.shape[:2] != (h, w):
                rgba_arr = cv2.resize(rgba_arr, (w, h), interpolation=cv2.INTER_AREA)
            write_image_rgba(bundle_dir / rgba_rel, rgba_arr)

            depth_rel: Optional[str] = None
            if ly.allow_depth_warp and ly.depth_map_01 is not None:
                depth_rel = f"layers/{out_idx:02d}_{sname}_depth16.png"
                write_depth_16bit_png(bundle_dir / depth_rel, ly.depth_map_01)

            role = infer_layer_role(ly)
            layer_entries.append(
                {
                    "index": out_idx,
                    "id": f"layer_{out_idx:02d}_{sname}",
                    "name": ly.name,
                    "role": role,
                    "rgba_file": rgba_rel,
                    "depth_16bit_file": depth_rel,
                    "closeness": round(float(np.clip(ly.closeness, 0.0, 1.0)), 4),
                    "is_background": bool(ly.is_background),
                    "is_rigid": bool(ly.is_rigid),
                    "allow_depth_warp": bool(ly.allow_depth_warp),
                    "foil_eligible": role in ("title", "subtitle"),
                    "active_ratio": round(float(np.mean(rgba_arr[:, :, 3] > 12)), 5),
                }
            )

        # 4. Optical shader masks (foil & rim always exported; text_removal_mask only in full profile)
        foil_mask = build_title_foil_mask(layer_stack)
        foil_rel: Optional[str] = None
        if foil_mask is not None:
            foil_p = write_mask_uint8(masks_dir / "title_foil_mask.png", foil_mask)
            foil_rel = foil_p.relative_to(bundle_dir).as_posix()

        rim_mask = build_subject_rim_mask(subject_alpha)
        rim_rel: Optional[str] = None
        if rim_mask is not None:
            rim_p = write_mask_uint8(masks_dir / "subject_rim_mask.png", rim_mask)
            rim_rel = rim_p.relative_to(bundle_dir).as_posix()

        rem_rel: Optional[str] = None
        if include_diagnostics and text_removal_mask is not None:
            rem_p = write_mask_uint8(masks_dir / "text_removal_mask.png", text_removal_mask)
            rem_rel = rem_p.relative_to(bundle_dir).as_posix()

        # 5. Previews (full/diagnostic profile only — production mode offloads these to poster_engine.diagnostics)
        comp_rel: Optional[str] = None
        grid_rel: Optional[str] = None
        bokeh_rel: Optional[str] = None
        if include_diagnostics:
            comp_rgb = layer_stack.composite_rgb()
            comp_rel = write_image_rgb(preview_dir / "card_composite.png", comp_rgb).relative_to(bundle_dir).as_posix()
            if parallax_grid_rgb is not None:
                grid_rel = write_image_rgb(
                    preview_dir / "parallax_grid.png", parallax_grid_rgb
                ).relative_to(bundle_dir).as_posix()
            if dof_bokeh_rgb is not None:
                bokeh_rel = write_image_rgb(
                    preview_dir / "dof_bokeh.png", dof_bokeh_rgb
                ).relative_to(bundle_dir).as_posix()

        # 6. Manifest v2.1.0
        bundle_profile: BundleProfile = "full" if include_diagnostics else "production"
        now_iso = datetime.now(timezone.utc).astimezone().isoformat()
        render_defaults = recommend_card_render_defaults(
            track,
            scene_mode=str(routing_dict.get("live_scene_mode", "character")),
            backdrop_style=str(routing_dict.get("anime_backdrop_style", "auto")),
            focus_depth=focus_depth,
            max_shift_ratio=max_shift_ratio,
        )
        manifest: dict[str, Any] = {
            "protocol_version": CARD_BUNDLE_PROTOCOL_VERSION,
            "schema": CARD_BUNDLE_SCHEMA,
            "bundle_profile": bundle_profile,
            "asset_id": asset_id,
            "created_at": now_iso,
            "track": track,
            "source": {
                "original_filename": source_path.name,
                "relative_path": src_rel,
                "sha256": src_sha256,
                "width": w,
                "height": h,
                "aspect_ratio": round(float(w) / float(max(1, h)), 5),
            },
            "coordinate_system": {
                "origin": "top_left",
                "x_axis": "right",
                "y_axis": "down",
                "alpha_mode": "straight_rgba_compose_premultiplied",
                "depth_encoding": {
                    "type": "uint16_normalized_closeness",
                    "near": 65535,
                    "far": 0,
                },
            },
            "routing": routing_dict,
            "card_render_defaults": render_defaults,
            "scene": {
                "clean_scene": clean_rel,
                "refined_depth_16bit": depth16_rel,
                "depth_vis": depth_vis_rel,
                "subject_alpha": subj_rel,
            },
            "masks": {
                "title_foil_mask": foil_rel,
                "subject_rim_mask": rim_rel,
                "text_removal_mask": rem_rel,
            },
            "preview": {
                "card_composite": comp_rel,
                "parallax_grid": grid_rel,
                "dof_bokeh": bokeh_rel,
            },
            "layers": layer_entries,
            "metrics": metrics or {},
            "provenance": provenance or {},
        }
        manifest_path = write_json(bundle_dir / "card_manifest.json", manifest)

        out_zip: Optional[Path] = None
        if pack_zip:
            target_zip = Path(zip_path) if zip_path is not None else (bundle_dir.parent / f"{bundle_dir.name}.zip")
            out_zip = pack_card_bundle_zip(bundle_dir, target_zip)

        return {
            "bundle_dir": bundle_dir,
            "manifest_path": manifest_path,
            "zip_path": out_zip,
            "manifest": manifest,
        }


_PRECOMPRESSED_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".zip"}


def pack_card_bundle_zip(bundle_dir: Path, zip_path: Path) -> Path:
    """Pack a Card Asset Bundle directory into a portable ZIP archive with relative POSIX paths.

    Uses `ZIP_STORED` for already-compressed image assets (15x-30x faster CPU packing with
    nearly identical archive size) and `ZIP_DEFLATED` for JSON/text metadata.
    """
    bundle_dir = Path(bundle_dir)
    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(bundle_dir.rglob("*")):
            if file_path.is_file():
                arcname = file_path.relative_to(bundle_dir).as_posix()
                ctype = (
                    zipfile.ZIP_STORED
                    if file_path.suffix.lower() in _PRECOMPRESSED_SUFFIXES
                    else zipfile.ZIP_DEFLATED
                )
                zf.write(file_path, arcname=arcname, compress_type=ctype)
    return zip_path


def validate_card_bundle(bundle_dir: Path) -> tuple[bool, list[str]]:
    """Validate structural, dimensional, and contract integrity of a v2.1.0 Card Asset Bundle."""
    bundle_dir = Path(bundle_dir)
    errors: list[str] = []
    manifest_path = bundle_dir / "card_manifest.json"
    if not manifest_path.is_file():
        return False, ["missing card_manifest.json"]

    try:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, [f"invalid card_manifest.json: {exc}"]

    if m.get("schema") != CARD_BUNDLE_SCHEMA:
        errors.append(f"unexpected schema: {m.get('schema')!r}")
    if m.get("protocol_version") != CARD_BUNDLE_PROTOCOL_VERSION:
        errors.append(f"unexpected protocol_version: {m.get('protocol_version')!r}")
    if m.get("track") not in ("live_action", "anime", "graphic_flat"):
        errors.append(f"invalid track: {m.get('track')!r}")

    src = m.get("source") or {}
    w = int(src.get("width", 0) or 0)
    h = int(src.get("height", 0) or 0)
    if w <= 0 or h <= 0:
        errors.append(f"invalid canvas dimensions: {w}x{h}")

    def _check_rel(rel: Optional[str], label: str, required: bool = True) -> Optional[Path]:
        if not rel:
            if required:
                errors.append(f"missing required path field: {label}")
            return None
        p = bundle_dir / rel
        if not p.is_file():
            errors.append(f"referenced file missing ({label}): {rel}")
            return None
        return p

    bundle_profile = str(m.get("bundle_profile", "full")).strip().lower()
    if bundle_profile not in ("production", "full"):
        errors.append(f"invalid bundle_profile: {bundle_profile!r}")
    is_full = bundle_profile == "full"

    _check_rel(src.get("relative_path"), "source.relative_path", required=is_full)
    scene = m.get("scene") or {}
    _check_rel(scene.get("clean_scene"), "scene.clean_scene", required=is_full)
    _check_rel(scene.get("refined_depth_16bit"), "scene.refined_depth_16bit", required=is_full)
    _check_rel(scene.get("depth_vis"), "scene.depth_vis", required=is_full)
    _check_rel(scene.get("subject_alpha"), "scene.subject_alpha", required=False)

    masks = m.get("masks") or {}
    _check_rel(masks.get("title_foil_mask"), "masks.title_foil_mask", required=False)
    _check_rel(masks.get("subject_rim_mask"), "masks.subject_rim_mask", required=False)
    _check_rel(masks.get("text_removal_mask"), "masks.text_removal_mask", required=False)

    preview = m.get("preview") or {}
    _check_rel(preview.get("card_composite"), "preview.card_composite", required=is_full)
    _check_rel(preview.get("parallax_grid"), "preview.parallax_grid", required=is_full)
    _check_rel(preview.get("dof_bokeh"), "preview.dof_bokeh", required=is_full)

    layers = m.get("layers") or []
    if not isinstance(layers, list) or len(layers) == 0:
        errors.append("layers list is empty")
    else:
        prev_z = -1.0
        for idx, entry in enumerate(layers):
            if not isinstance(entry, dict):
                errors.append(f"layer[{idx}] is not a dict")
                continue
            lp = _check_rel(entry.get("rgba_file"), f"layers[{idx}].rgba_file", required=True)
            if lp is not None and w > 0 and h > 0:
                arr = read_image_rgba(lp)
                if arr.shape != (h, w, 4):
                    errors.append(f"layers[{idx}] shape {arr.shape} != expected ({h}, {w}, 4)")
            if entry.get("depth_16bit_file"):
                _check_rel(entry.get("depth_16bit_file"), f"layers[{idx}].depth_16bit_file", required=True)
            if not isinstance(entry.get("allow_depth_warp"), bool):
                errors.append(f"layers[{idx}].allow_depth_warp must be bool")
            z = float(entry.get("closeness", -1.0))
            if not (0.0 <= z <= 1.0):
                errors.append(f"layers[{idx}].closeness out of [0,1]: {z}")
            if z + 1e-6 < prev_z:
                errors.append(f"layers not ordered back-to-front at index {idx}: {z} < {prev_z}")
            prev_z = z

    return len(errors) == 0, errors


def load_card_bundle_as_stack(bundle_dir: Path) -> tuple[MultiLayerStack, dict[str, Any]]:
    """Load any v2.1.0 Card Asset Bundle directly into a `MultiLayerStack` for WebGL rendering."""
    bundle_dir = Path(bundle_dir)
    manifest = json.loads((bundle_dir / "card_manifest.json").read_text(encoding="utf-8"))
    src = manifest["source"]
    w, h = int(src["width"]), int(src["height"])

    layers: list[ParallaxLayer] = []
    for entry in manifest["layers"]:
        rgba = read_image_rgba(bundle_dir / entry["rgba_file"])
        depth_01: Optional[np.ndarray] = None
        if entry.get("depth_16bit_file"):
            from PIL import Image

            dp = bundle_dir / entry["depth_16bit_file"]
            if dp.is_file():
                with Image.open(dp) as dim:
                    raw16 = np.asarray(dim)
                if raw16.ndim == 3:
                    raw16 = raw16[:, :, 0]
                depth_01 = np.clip(raw16.astype(np.float32) / 65535.0, 0.0, 1.0)
        layers.append(
            ParallaxLayer(
                name=str(entry["name"]),
                rgba=rgba,
                closeness=float(entry["closeness"]),
                is_background=bool(entry["is_background"]),
                is_rigid=bool(entry["is_rigid"]),
                depth_map_01=depth_01,
                allow_depth_warp=bool(entry["allow_depth_warp"]),
                metadata={"role": entry.get("role"), "foil_eligible": bool(entry.get("foil_eligible", False))},
            )
        )

    src_rel = src.get("relative_path")
    stack = MultiLayerStack(
        canvas_width=w,
        canvas_height=h,
        layers=layers,
        source_type=f"card_bundle_{manifest['track']}",
        source_path=str(bundle_dir / src_rel) if src_rel else str(bundle_dir),
        background_depth_01=layers[0].depth_map_01 if layers else None,
        metadata={
            "protocol_version": manifest.get("protocol_version"),
            "bundle_profile": manifest.get("bundle_profile", "full"),
            "track": manifest.get("track"),
            "routing": manifest.get("routing"),
            "card_render_defaults": manifest.get("card_render_defaults"),
        },
    )
    return stack, manifest
