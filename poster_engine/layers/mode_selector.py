"""Phase 4: Automatic Multi-Mode Render Strategy Selector.

Chooses the best rendering mode among:
  - `ldi_depth_layers` : LDI + SLIDE depth-aware variable multi-layer (2-5 RGBA layers,
                         per-layer independent depth maps, rigid text protection)
  - `text_first_3layer`: Text-First BiRefNet 3-layer rigid stack (for crisp isolated subjects
                         such as portrait/character studio posters with clean separation)
  - `single_pom`       : Single-layer DepthFlow 2-stage POM (fallback when scene depth is
                         flat/monochromatic or multi-layer decomposition is unnecessary)

Supports both automatic recommendation and explicit user manual override.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

import numpy as np

RenderMode = Literal["auto", "ldi_depth_layers", "text_first_3layer", "single_pom"]
ResolvedRenderMode = Literal["ldi_depth_layers", "text_first_3layer", "single_pom"]


@dataclass
class ModeDecision:
    requested_mode: RenderMode
    selected_mode: ResolvedRenderMode
    reason: str
    signals: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_mode": self.requested_mode,
            "selected_mode": self.selected_mode,
            "reason": self.reason,
            "signals": self.signals,
        }


def select_render_mode(
    requested_mode: RenderMode,
    *,
    depth_closeness: np.ndarray,
    fallback_to_flat: bool = False,
    ldi_diag: Optional[dict[str, Any]] = None,
    ldi_spatial_layers: int = 1,
    birefnet_valid: Optional[bool] = None,
    birefnet_coverage: Optional[float] = None,
    has_text: bool = True,
) -> ModeDecision:
    """Resolve `requested_mode` into a concrete rendering strategy with transparent rationale."""
    d_std = float(np.std(depth_closeness))
    d_span = float(np.percentile(depth_closeness, 95.0) - np.percentile(depth_closeness, 5.0))
    signals: dict[str, Any] = {
        "depth_std": round(d_std, 4),
        "depth_span_p05_p95": round(d_span, 4),
        "fallback_to_flat": bool(fallback_to_flat),
        "ldi_spatial_layers": int(ldi_spatial_layers),
        "birefnet_valid": birefnet_valid,
        "birefnet_coverage": round(birefnet_coverage, 4) if birefnet_coverage is not None else None,
        "has_text": bool(has_text),
    }
    if ldi_diag:
        signals["ldi_psnr_db"] = ldi_diag.get("psnr_db")
        signals["ldi_ssim"] = ldi_diag.get("ssim")

    if requested_mode != "auto":
        return ModeDecision(
            requested_mode=requested_mode,
            selected_mode=requested_mode,
            reason=f"manual_override:{requested_mode}",
            signals=signals,
        )

    # Auto selection policy prioritizing final 2.5D spatial parallax visual quality:
    # 1. If depth estimator flagged flat fallback & no text needs separation -> single_pom
    if fallback_to_flat and (not has_text):
        return ModeDecision(
            requested_mode="auto",
            selected_mode="single_pom",
            reason="depth_fallback_flat_no_text",
            signals=signals,
        )

    # 2. If LDI produced genuine multi-plane depth stratification (K >= 2) with high fidelity -> ldi_depth_layers
    #    (Preferred for scenic, architectural, ensemble, and multi-plane posters like LOTR, Dune, Avatar)
    ldi_ssim = float(ldi_diag.get("ssim", 0.99)) if ldi_diag else 0.99
    if ldi_spatial_layers >= 2 and ldi_ssim >= 0.94:
        # Exception: compact isolated character cutout (8%-30% coverage) on clean simple background
        # where BiRefNet is valid and LDI only found 2 planes -> Text-First 3-Layer gives ultra-crisp silhouette
        if (
            ldi_spatial_layers == 2
            and birefnet_valid is True
            and birefnet_coverage is not None
            and 0.08 <= birefnet_coverage <= 0.30
        ):
            return ModeDecision(
                requested_mode="auto",
                selected_mode="text_first_3layer",
                reason="compact_salient_subject_clean_cutout",
                signals=signals,
            )
        return ModeDecision(
            requested_mode="auto",
            selected_mode="ldi_depth_layers",
            reason="multi_plane_ldi_depth_stratification",
            signals=signals,
        )

    # 3. If LDI collapsed to 1 spatial plane but BiRefNet found a valid compact foreground -> text_first_3layer
    if birefnet_valid is True and birefnet_coverage is not None and 0.05 <= birefnet_coverage <= 0.55:
        return ModeDecision(
            requested_mode="auto",
            selected_mode="text_first_3layer",
            reason="salient_subject_on_flat_depth_scene",
            signals=signals,
        )

    # 4. Flat graphic poster WITH text -> LDI 2-layer [clean_scene + rigid text] preserves crisp typography
    if has_text:
        return ModeDecision(
            requested_mode="auto",
            selected_mode="ldi_depth_layers",
            reason="flat_graphic_poster_with_rigid_text_layer",
            signals=signals,
        )

    # 5. Otherwise -> single_pom
    return ModeDecision(
        requested_mode="auto",
        selected_mode="single_pom",
        reason="default_single_pom_fallback",
        signals=signals,
    )
