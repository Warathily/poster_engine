"""Real depth-driven 2.5D Parallax Renderer (Parallax Occlusion Mapping).

Uses the actual per-pixel float32 closeness depth map [0, 1] (1 = near, 0 = far) to render
genuinely depth-warped views from arbitrary (yaw, pitch) viewing angles. Never fakes parallax
with static affine transforms or canned animations.
"""

from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from poster_engine.config import ParallaxConfig


def render_parallax_view(
    image_rgb: np.ndarray,
    closeness_01: np.ndarray,
    cfg: ParallaxConfig,
    num_steps: int = 12,
    preview_max_dim: Optional[int] = None,
) -> np.ndarray:
    """Render a real depth-based parallax view via vectorized Parallax Occlusion Mapping (POM).

    Args:
        image_rgb: uint8 RGB poster (H, W, 3).
        closeness_01: float32 depth closeness in [0, 1] where 1.0 = near, 0.0 = far.
        cfg: ParallaxConfig with yaw_deg, pitch_deg, max_shift_ratio, focus_depth, depth_strength.
        num_steps: Ray-march layers for occlusion-aware sampling.
        preview_max_dim: Optional resize cap for fast interactive preview.
    """
    h, w = image_rgb.shape[:2]
    rgb = image_rgb
    depth = np.asarray(closeness_01, dtype=np.float32)
    if depth.shape[:2] != (h, w):
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    if preview_max_dim is not None and max(h, w) > preview_max_dim:
        scale = preview_max_dim / float(max(h, w))
        nh, nw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        depth = cv2.resize(depth, (nw, nh), interpolation=cv2.INTER_LINEAR)
        h, w = nh, nw

    # Normalized view direction from viewing angles (reference full deflection = 15 deg)
    ref_sin = math.sin(math.radians(15.0))
    vx = float(np.clip(math.sin(math.radians(cfg.yaw_deg)) / ref_sin, -1.5, 1.5))
    vy = float(np.clip(math.sin(math.radians(cfg.pitch_deg)) / ref_sin, -1.5, 1.5))

    if abs(vx) < 1e-5 and abs(vy) < 1e-5:
        return rgb.copy()

    # Clamp maximum pixel displacement strictly by max_shift_ratio * W
    max_px = float(cfg.max_shift_ratio) * float(w)
    strength = float(cfg.depth_strength)
    focus = float(cfg.focus_depth)

    # Effective height field in [0, 1] scaled around focus plane
    eff_depth = np.clip(focus + (depth - focus) * strength, 0.0, 1.0)

    # Total ray displacement vector across depth range [0, 1]
    dx_total = float(np.clip(vx * max_px, -max_px, max_px))
    dy_total = float(np.clip(vy * max_px, -max_px, max_px))

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Parallax Occlusion Mapping: march from near plane (layer_h = 1.0) down to far plane (0.0)
    # Ray entry point corresponds to height = 1.0 (near shifts opposite to viewer motion ->
    # sampling at x - (height - focus) * dx_total makes near pixels move WITH viewer look shift)
    border = cv2.BORDER_REPLICATE if cfg.border_mode == "replicate" else cv2.BORDER_REFLECT_101
    steps = max(4, int(num_steps))

    # Start at near plane (height = 1.0)
    best_x = xx.copy()
    best_y = yy.copy()
    found = np.zeros((h, w), dtype=bool)
    prev_diff = np.full((h, w), -1.0, dtype=np.float32)
    prev_sx = xx - (1.0 - focus) * dx_total
    prev_sy = yy - (1.0 - focus) * dy_total

    for i in range(steps + 1):
        layer_h = 1.0 - (i / float(steps))
        offset = layer_h - focus
        sx = xx - offset * dx_total
        sy = yy - offset * dy_total

        sampled_d = cv2.remap(
            eff_depth,
            sx,
            sy,
            interpolation=cv2.INTER_LINEAR,
            borderMode=border,
        )
        diff = sampled_d - layer_h  # >= 0 means ray has hit or passed below surface
        hit_now = (~found) & (diff >= 0.0)

        if np.any(hit_now):
            if i == 0:
                best_x[hit_now] = sx[hit_now]
                best_y[hit_now] = sy[hit_now]
            else:
                # Linear interpolation between previous step (above surface) and current step (below)
                denom = diff[hit_now] - prev_diff[hit_now]
                t = np.where(np.abs(denom) > 1e-6, -prev_diff[hit_now] / denom, 0.5)
                t = np.clip(t, 0.0, 1.0)
                best_x[hit_now] = prev_sx[hit_now] + t * (sx[hit_now] - prev_sx[hit_now])
                best_y[hit_now] = prev_sy[hit_now] + t * (sy[hit_now] - prev_sy[hit_now])
            found |= hit_now

        prev_diff = diff
        prev_sx = sx
        prev_sy = sy

    # Any pixels that never intersected (depth < 0) use the far-plane sample
    if not np.all(found):
        best_x[~found] = prev_sx[~found]
        best_y[~found] = prev_sy[~found]

    # Enforce hard displacement bound per pixel
    best_x = np.clip(best_x, xx - max_px, xx + max_px)
    best_y = np.clip(best_y, yy - max_px, yy + max_px)

    warped = cv2.remap(
        rgb,
        best_x.astype(np.float32),
        best_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=border,
    )
    return warped


def _annotate_view(img: np.ndarray, label: str) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    font_scale = max(0.45, min(w, h) / 900.0)
    thickness = max(1, int(round(font_scale * 2)))
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    pad = 8
    cv2.rectangle(out, (8, 8), (8 + tw + 2 * pad, 8 + th + 2 * pad), (15, 18, 24), -1)
    cv2.putText(
        out,
        label,
        (8 + pad, 8 + th + pad - 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (240, 244, 248),
        thickness,
        cv2.LINE_AA,
    )
    return out


def render_multi_angle_previews(
    image_rgb: np.ndarray,
    closeness_01: np.ndarray,
    base_cfg: ParallaxConfig,
    angle_deg: float = 10.0,
    preview_max_dim: int = 960,
) -> dict[str, np.ndarray]:
    """Generate left / center / right / up / down parallax views plus a labeled contact grid."""
    angles = {
        "left": (-angle_deg, 0.0),
        "center": (0.0, 0.0),
        "right": (angle_deg, 0.0),
        "up": (0.0, -angle_deg),
        "down": (0.0, angle_deg),
    }
    views: dict[str, np.ndarray] = {}
    for name, (yaw, pitch) in angles.items():
        vcfg = ParallaxConfig(
            yaw_deg=yaw,
            pitch_deg=pitch,
            max_shift_ratio=base_cfg.max_shift_ratio,
            focus_depth=base_cfg.focus_depth,
            depth_strength=base_cfg.depth_strength,
            border_mode=base_cfg.border_mode,
        )
        views[name] = render_parallax_view(
            image_rgb, closeness_01, vcfg, preview_max_dim=preview_max_dim
        )

    # Build a 3-panel horizontal strip (Left | Center | Right) for quick visual inspection
    panels = [
        _annotate_view(views["left"], f"Left (yaw=-{angle_deg:.0f} deg)"),
        _annotate_view(views["center"], "Center (0 deg)"),
        _annotate_view(views["right"], f"Right (yaw=+{angle_deg:.0f} deg)"),
    ]
    views["grid"] = np.concatenate(panels, axis=1)
    return views
