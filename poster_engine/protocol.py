"""Versioned Poster Asset Bundle Protocol (v1.0.0) serializer & validator."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from poster_engine import PROTOCOL_VERSION
from poster_engine.dataset import PosterRecord
from poster_engine.io_utils import (
    copy_file_verbatim,
    write_depth_16bit_png,
    write_image_rgb,
    write_json,
    write_mask_uint8,
)


class AssetBundleWriter:
    """Writes a compliant Poster Asset Bundle v1.0.0 without touching source files."""

    def __init__(self, bundle_dir: Path) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.source_dir = self.bundle_dir / "source"
        self.depth_dir = self.bundle_dir / "depth"
        self.ocr_dir = self.bundle_dir / "ocr"
        self.preview_dir = self.bundle_dir / "preview"
        for d in (self.source_dir, self.depth_dir, self.ocr_dir, self.preview_dir):
            d.mkdir(parents=True, exist_ok=True)

    def rel(self, p: Path) -> str:
        return p.relative_to(self.bundle_dir).as_posix()

    def write_bundle(
        self,
        poster: PosterRecord,
        raw_depth: np.ndarray,
        raw_depth_vis: np.ndarray,
        raw_depth_meta: dict[str, Any],
        refined_closeness: np.ndarray,
        refined_depth_vis: np.ndarray,
        refined_meta: dict[str, Any],
        ocr_raw_payload: dict[str, Any],
        ocr_vis: np.ndarray,
        text_mask_hard: np.ndarray,
        text_mask_soft: np.ndarray,
        ocr_summary: dict[str, Any],
        parallax_views: dict[str, np.ndarray],
        parallax_meta: dict[str, Any],
        processing_report: dict[str, Any],
        extensions: Optional[dict[str, Any]] = None,
        layer_stack: Optional[Any] = None,
        text_separation: Optional[Any] = None,
        recomposition_diagnostics: Optional[Any] = None,
    ) -> dict[str, Path]:
        # 1. Working copy of original source (verbatim bytes, never modifies original)
        ext = poster.path.suffix.lower() or ".png"
        src_copy = copy_file_verbatim(poster.path, self.source_dir / f"original{ext}")

        # 2. Depth files
        raw_npy = self.depth_dir / "raw_depth.npy"
        np.save(raw_npy, np.asarray(raw_depth, dtype=np.float32))
        raw_vis_path = write_image_rgb(self.depth_dir / "raw_depth_vis.png", raw_depth_vis)

        refined_npy = self.depth_dir / "refined_depth_float.npy"
        np.save(refined_npy, np.asarray(refined_closeness, dtype=np.float32))
        refined_16_path = write_depth_16bit_png(
            self.depth_dir / "refined_depth_16bit.png", refined_closeness
        )
        refined_vis_path = write_image_rgb(
            self.depth_dir / "refined_depth_vis.png", refined_depth_vis
        )

        # 3. OCR files
        ocr_json_path = write_json(self.ocr_dir / "ocr_raw.json", ocr_raw_payload)
        ocr_vis_path = write_image_rgb(self.ocr_dir / "ocr_vis.png", ocr_vis)
        hard_mask_path = write_mask_uint8(self.ocr_dir / "text_mask_hard.png", text_mask_hard)
        soft_mask_path = write_mask_uint8(self.ocr_dir / "text_mask_soft.png", text_mask_soft)

        # 4. Parallax preview views
        saved_views: dict[str, str] = {}
        view_paths: dict[str, Path] = {}
        for view_name, img in parallax_views.items():
            vp = write_image_rgb(self.preview_dir / f"parallax_{view_name}.png", img)
            saved_views[view_name] = self.rel(vp)
            view_paths[f"preview_{view_name}"] = vp

        # 4.5 Optional Multi-Layer RGBA Stack (Scheme 1 / Scheme 2 extension)
        ext_block = dict(
            extensions
            or {
                "sam2_subject_segmentation": None,
                "text_alpha_matting": None,
                "lama_inpainting": None,
                "multi_layer_reconstruction": None,
                "deepseek_semantic_analysis": None,
                "auto_render_strategy": None,
            }
        )
        layer_paths: dict[str, Path] = {}
        # 4.4 Optional V2 Text-First separated masks & text-free scene
        if text_separation is not None:
            ocr_reg_p = write_mask_uint8(
                self.ocr_dir / "ocr_region_mask.png", text_separation.ocr_region_mask
            )
            txt_alpha_u8 = np.clip(np.rint(text_separation.text_alpha_mask * 255.0), 0, 255).astype(
                np.uint8
            )
            txt_alpha_p = write_mask_uint8(self.ocr_dir / "text_alpha_mask.png", txt_alpha_u8)
            txt_rem_p = write_mask_uint8(
                self.ocr_dir / "text_removal_mask.png", text_separation.text_removal_mask
            )
            layers_dir = self.bundle_dir / "layers"
            layers_dir.mkdir(parents=True, exist_ok=True)
            tfs_p = write_image_rgb(
                layers_dir / "text_free_scene.png", text_separation.text_free_scene_rgb
            )
            layer_paths.update(
                {
                    "ocr_region_mask": ocr_reg_p,
                    "text_alpha_mask": txt_alpha_p,
                    "text_removal_mask": txt_rem_p,
                    "text_free_scene": tfs_p,
                }
            )
            ext_block["text_first_separation"] = {
                "ocr_region_mask_file": self.rel(ocr_reg_p),
                "text_alpha_mask_file": self.rel(txt_alpha_p),
                "text_removal_mask_file": self.rel(txt_rem_p),
                "text_free_scene_file": self.rel(tfs_p),
                "metadata": text_separation.metadata,
            }

        # 4.4b Optional V2 Zero-Parallax Recomposition Diagnostics
        if recomposition_diagnostics is not None:
            recomp_p = write_image_rgb(
                self.preview_dir / "zero_parallax_recomposed.png",
                recomposition_diagnostics.recomposed_rgb,
            )
            heat_p = write_image_rgb(
                self.preview_dir / "zero_parallax_error_heatmap.png",
                recomposition_diagnostics.error_heatmap_rgb,
            )
            layer_paths["zero_parallax_recomposed"] = recomp_p
            layer_paths["zero_parallax_error_heatmap"] = heat_p
            ext_block["zero_parallax_diagnostics"] = {
                "recomposed_file": self.rel(recomp_p),
                "error_heatmap_file": self.rel(heat_p),
                "metrics": recomposition_diagnostics.metrics,
            }

        if layer_stack is not None:
            from PIL import Image

            layers_dir = self.bundle_dir / "layers"
            layers_dir.mkdir(parents=True, exist_ok=True)
            layer_entries = []
            for idx, lyr in enumerate(layer_stack.layers):
                safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in lyr.name)
                lp = layers_dir / f"layer_{idx:02d}_{safe_name}.png"
                Image.fromarray(lyr.rgba, mode="RGBA").save(lp, format="PNG")
                layer_paths[f"layer_{idx:02d}_{safe_name}"] = lp
                entry: dict[str, Any] = {
                    "index": idx,
                    "name": lyr.name,
                    "file": self.rel(lp),
                    "closeness": round(float(lyr.closeness), 4),
                    "is_background": bool(lyr.is_background),
                    "is_rigid": bool(getattr(lyr, "is_rigid", True)),
                }
                if getattr(lyr, "depth_map_01", None) is not None:
                    dp = write_depth_16bit_png(
                        layers_dir / f"layer_{idx:02d}_{safe_name}_depth_16bit.png",
                        lyr.depth_map_01,
                    )
                    layer_paths[f"layer_{idx:02d}_{safe_name}_depth_16bit"] = dp
                    entry["depth_16bit_file"] = self.rel(dp)
                layer_entries.append(entry)
            lm_path = write_json(
                layers_dir / "layers_manifest.json",
                {
                    "source_type": layer_stack.source_type,
                    "canvas_width": layer_stack.canvas_width,
                    "canvas_height": layer_stack.canvas_height,
                    "layers": layer_entries,
                    "metadata": layer_stack.metadata,
                },
            )
            layer_paths["layers_manifest"] = lm_path
            ext_block["multi_layer_reconstruction"] = {
                "manifest_file": self.rel(lm_path),
                "source_type": layer_stack.source_type,
                "layer_count": len(layer_entries),
            }
            if layer_stack.metadata.get("subject_meta"):
                ext_block["sam2_subject_segmentation"] = layer_stack.metadata["subject_meta"]
            if layer_stack.metadata.get("text_meta"):
                ext_block["text_alpha_matting"] = layer_stack.metadata["text_meta"]
            if layer_stack.metadata.get("inpaint_meta"):
                ext_block["lama_inpainting"] = layer_stack.metadata["inpaint_meta"]

        # 5. Manifest & Report
        now_iso = datetime.now(timezone.utc).astimezone().isoformat()
        manifest = {
            "protocol_version": PROTOCOL_VERSION,
            "asset_id": poster.asset_id,
            "created_at": now_iso,
            "source": {
                "original_filename": poster.path.name,
                "original_source_path": str(poster.path),
                "relative_path": self.rel(src_copy),
                "sha256": poster.sha256,
                "width": poster.width,
                "height": poster.height,
                "format": poster.image_format,
                "color_mode": poster.color_mode,
                "bytes": poster.file_bytes,
                "category": poster.category,
                "dataset_meta": poster.manifest_meta,
            },
            "coordinate_system": {
                "origin": "top_left",
                "x_axis": "right",
                "y_axis": "down",
                "uv_range": [0.0, 1.0],
                "aligned_resolution": [poster.width, poster.height],
            },
            "depth": {
                "model_key": raw_depth_meta.get("model_key"),
                "model_id": raw_depth_meta.get("model_id"),
                "raw_file": self.rel(raw_npy),
                "raw_vis_file": self.rel(raw_vis_path),
                "raw_space": {
                    "depth_type": raw_depth_meta.get("depth_type"),
                    "near_is_larger": raw_depth_meta.get("near_is_larger"),
                    "is_metric": raw_depth_meta.get("is_metric", False),
                    "min": raw_depth_meta.get("raw_min"),
                    "max": raw_depth_meta.get("raw_max"),
                    "native_shape": raw_depth_meta.get("native_shape"),
                },
                "refined_float_file": self.rel(refined_npy),
                "refined_16bit_file": self.rel(refined_16_path),
                "refined_vis_file": self.rel(refined_vis_path),
                "refined_space": {
                    "encoding": "uint16_normalized_closeness",
                    "range": [0, 65535],
                    "near_value": 65535,
                    "far_value": 0,
                    "fallback_to_flat": refined_meta.get("fallback_to_flat", False),
                    "fallback_reason": refined_meta.get("fallback_reason"),
                },
            },
            "text_protection": {
                "engine": ocr_summary.get("engine", "paddleocr"),
                "mask_semantics": "region_polygon_soft_protection_not_pixel_alpha",
                "raw_file": self.rel(ocr_json_path),
                "vis_file": self.rel(ocr_vis_path),
                "hard_mask_file": self.rel(hard_mask_path),
                "soft_mask_file": self.rel(soft_mask_path),
                "detected_boxes": ocr_summary.get("detected_boxes", 0),
                "recognized_boxes": ocr_summary.get("recognized_boxes", 0),
                "recognition_failed_boxes": ocr_summary.get("recognition_failed_boxes", 0),
                "text_coverage_ratio": ocr_summary.get("text_coverage_ratio", 0.0),
            },
            "parallax_preview": {
                **parallax_meta,
                "views": saved_views,
            },
            "extensions": ext_block,
        }

        manifest_path = write_json(self.bundle_dir / "asset_manifest.json", manifest)
        report_payload = {
            "protocol_version": PROTOCOL_VERSION,
            "asset_id": poster.asset_id,
            "created_at": now_iso,
            **processing_report,
        }
        report_path = write_json(self.bundle_dir / "processing_report.json", report_payload)

        return {
            "bundle_dir": self.bundle_dir,
            "source_copy": src_copy,
            "raw_depth_npy": raw_npy,
            "raw_depth_vis": raw_vis_path,
            "refined_depth_npy": refined_npy,
            "refined_depth_16bit": refined_16_path,
            "refined_depth_vis": refined_vis_path,
            "ocr_raw_json": ocr_json_path,
            "ocr_vis": ocr_vis_path,
            "text_mask_hard": hard_mask_path,
            "text_mask_soft": soft_mask_path,
            "asset_manifest": manifest_path,
            "processing_report": report_path,
            **view_paths,
            **layer_paths,
        }
