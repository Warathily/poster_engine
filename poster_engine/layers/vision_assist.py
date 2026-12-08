"""Optional DeepSeek Vision Subject Audit Assist (standalone cloud helper).

This module is strictly decoupled from local segmentation (`BiRefNetSubjectSegmenter`,
`PersonInstanceDetector`): when `mode="off"` (default), zero network calls are made and
the local live-action depth pipeline runs identically offline.

Design contract:
- At most ONE request per image (no automatic retry loops on timeout/error).
- Input: ONE annotated thumbnail (max side 512 px, `detail="low"`) showing current local
  `subject_alpha` contour and numbered local person boxes (`#1`, `#2`, ...).
- Output: compact JSON (`max_tokens=384`, `thinking={"type": "disabled"}`) specifying ONLY:
    - `include_box_ids`: local box IDs belonging to foreground subject (e.g. <12% overlap)
    - `exclude_box_ids`: local box IDs belonging to background persons
    - `missed_subject_boxes`: normalized `[x0, y0, x1, y1]` (0..1000) regions missed by
      local person detection that should be locally re-detected and finely segmented
- Truncated outputs (`finish_reason == "length"`), malformed JSON, missing API key, or
  timeouts are discarded immediately so the local pipeline continues uninterrupted.
- Cloud bounding boxes are NEVER used directly as alpha masks; they only guide local
  re-detection and zoomed BiRefNet matting.
- Results are cached by image `task_id` (or content hash) so changing depth/focus/bokeh/
  shift parameters never triggers redundant API calls.
"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, field
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Literal, Optional

import cv2
import numpy as np
from PIL import Image

from poster_engine.config import default_outputs_root
from poster_engine.layers.subject_seg import PersonInstance

VisionAssistMode = Literal["off", "cost_saver", "per_image"]
VisionAssistDomain = Literal["live_action", "anime"]

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_VISION_MODEL = "deepseek-flash"

_SYSTEM_PROMPT = (
    "You audit foreground subject segmentation on movie/TV posters. "
    "Look at the annotated thumbnail: cyan contour = current foreground subject mask; "
    "numbered boxes (#1, #2, ...) = locally detected persons. "
    "Decide ONLY: (1) which numbered boxes belong to the foreground main subject group "
    "(including visible head, torso, limbs) and need rescuing, "
    "(2) which numbered boxes are clearly background/backdrop persons that must stay in background, "
    "(3) any foreground subject person completely missed by numbered boxes (normalized 0..1000 [x0,y0,x1,y1]). "
    "Do NOT name characters/actors, analyze plot, or estimate internal depth. "
    "Reply ONLY with valid compact JSON matching: "
    '{"include_box_ids":[int],"exclude_box_ids":[int],"missed_subject_boxes":[[x0,y0,x1,y1]]}.'
)

_ANIME_SYSTEM_PROMPT = (
    "You audit foreground subject segmentation on anime movie and TV anime key visuals. "
    "Look at the annotated thumbnail: cyan contour = current foreground subject mask. "
    "Decide ONLY which foreground anime characters, held weapons/instruments, or hero focal objects "
    "are completely missed or cut off outside the cyan contour (normalized 0..1000 [x0,y0,x1,y1]). "
    "Keep distant scenery, sky, buildings, giant backdrop monsters, or flat graphic backgrounds OUT. "
    "Do NOT name characters/anime, analyze plot, or estimate internal depth. "
    "Reply ONLY with valid compact JSON matching: "
    '{"include_box_ids":[],"exclude_box_ids":[],"missed_subject_boxes":[[x0,y0,x1,y1]]}.'
)

_TITLE_AUDIT_SYSTEM_PROMPT = (
    "You audit movie/anime poster title and subtitle segmentation on a SINGLE full poster thumbnail. "
    "If local extraction ran, extracted main title strokes are highlighted in bright CYAN and subtitle strokes in bright YELLOW (with bounding boxes); "
    "if extraction failed, no strokes are highlighted. "
    "Judge ONLY whether the full main title (and visible subtitle, if any) on the poster was completely and cleanly highlighted without missing any characters/words or highlighting large non-title artwork/credits. "
    "If title_split_ok is false, return tight normalized 0..1000 [x0,y0,x1,y1] bounding boxes over the FULL main title in title_boxes and any visible subtitle in subtitle_boxes "
    "(exclude small billing credits, release dates, taglines, and studio logos). "
    "Reply ONLY with valid compact JSON matching: "
    '{"title_split_ok":bool,"issue":"short_tag","title_boxes":[[x0,y0,x1,y1]],"subtitle_boxes":[[x0,y0,x1,y1]]}.'
)

_TITLE_AUDIT_USER_PROMPT = (
    "Poster size {w}x{h}. Current local title extraction status: {local_status}. "
    "Check whether the full main title and visible subtitle are completely covered by cyan/yellow highlights. "
    "Return ONLY compact JSON with keys title_split_ok, issue, title_boxes, subtitle_boxes "
    "(at most 2 title_boxes and 2 subtitle_boxes, integers in 0..1000 across this image)."
)

_USER_PROMPT_TEMPLATE = (
    "Poster size {w}x{h}. Local person boxes:\n{box_summary}\n"
    "Cyan outline shows the current foreground mask. "
    "Return ONLY compact JSON with keys include_box_ids, exclude_box_ids, missed_subject_boxes "
    "(at most 4 missed boxes, coordinates in 0..1000 integers). Use empty lists if local result is already complete."
)


@dataclass
class VisionAssistConfig:
    """Configuration for optional DeepSeek Vision subject audit."""

    mode: VisionAssistMode = "off"  # "off" | "cost_saver" | "per_image"
    domain: VisionAssistDomain = "live_action"  # "live_action" | "anime"
    model: str = DEFAULT_DEEPSEEK_VISION_MODEL
    base_url: str = DEFAULT_DEEPSEEK_BASE_URL
    api_key_env: str = "DEEPSEEK_API_KEY"
    api_key: Optional[str] = None
    detail: Literal["low", "high", "auto"] = "low"  # "low" -> 512x512 cost-effective coarse audit
    thumbnail_max_side: int = 512
    jpeg_quality: int = 85
    max_tokens: int = 384  # initial cap; truncated output is discarded directly
    disable_thinking: bool = True  # extra_body={"thinking": {"type": "disabled"}}
    timeout_s: float = 20.0
    max_missed_boxes: int = 4
    cache_dir: Optional[str] = None  # None -> outputs/vision_assist_cache
    force_call: bool = False  # allows user-selected single image trigger in cost_saver mode
    max_batch_calls: int = 20  # batch safety cap; remaining images fall back to local

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Never leak raw API key into manifests or logs
        d["api_key"] = "***" if self.api_key else None
        return d


@dataclass
class VisionAssistBudget:
    """Shared budget tracker across title & subject audits (batch cap, per-image cap, token usage).

    By default `max_calls_per_image=1` enforces at most 1 cloud call per poster across BOTH
    title audit and subject audit (prioritizing title rescue first, since clean-scene title
    extraction runs before depth/subject layering). Pass `max_calls_per_image=2` to allow
    both stages to call once on the same poster.
    """

    max_calls: int = 20
    max_calls_per_image: int = 1
    calls_used: int = 0
    per_image_calls: dict[str, int] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def can_spend(self, image_key: Optional[str] = None) -> bool:
        if self.max_calls >= 0 and self.calls_used >= self.max_calls:
            return False
        if image_key and self.max_calls_per_image >= 0:
            if self.per_image_calls.get(image_key, 0) >= self.max_calls_per_image:
                return False
        return True

    def deny_reason(self, image_key: Optional[str] = None) -> str:
        if self.max_calls >= 0 and self.calls_used >= self.max_calls:
            return f"batch_call_limit_reached_{self.max_calls}"
        if image_key and self.max_calls_per_image >= 0:
            if self.per_image_calls.get(image_key, 0) >= self.max_calls_per_image:
                return f"per_image_call_limit_reached_{self.max_calls_per_image}"
        return "budget_available"

    def spend(self, image_key: Optional[str] = None) -> None:
        self.calls_used += 1
        if image_key:
            self.per_image_calls[image_key] = self.per_image_calls.get(image_key, 0) + 1

    def record_usage(self, usage: Optional[dict[str, Any]]) -> None:
        if not isinstance(usage, dict):
            return
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        tt = int(usage.get("total_tokens") or (pt + ct))
        self.prompt_tokens += pt
        self.completion_tokens += ct
        self.total_tokens += tt

    def remaining(self) -> Optional[int]:
        if self.max_calls < 0:
            return None
        return max(0, self.max_calls - self.calls_used)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_calls": self.max_calls,
            "max_calls_per_image": self.max_calls_per_image,
            "calls_used": self.calls_used,
            "remaining": self.remaining(),
            "per_image_calls": dict(self.per_image_calls),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class VisionAuditDecision:
    """Validated structured audit returned by the vision model (or cache)."""

    include_box_ids: list[int] = field(default_factory=list)  # 1-based local PersonInstance IDs
    exclude_box_ids: list[int] = field(default_factory=list)  # 1-based local PersonInstance IDs
    missed_subject_boxes_xyxy: list[tuple[int, int, int, int]] = field(default_factory=list)  # pixel coords
    missed_subject_boxes_norm1000: list[list[int]] = field(default_factory=list)
    source: str = "none"  # "api" | "cache" | "skipped" | "fallback"
    reason: Optional[str] = None
    task_id: Optional[str] = None
    finish_reason: Optional[str] = None
    latency_ms: float = 0.0
    usage: dict[str, Any] = field(default_factory=dict)

    def has_actionable_guidance(self) -> bool:
        return bool(self.include_box_ids or self.exclude_box_ids or self.missed_subject_boxes_xyxy)

    def to_dict(self) -> dict[str, Any]:
        return {
            "include_box_ids": list(self.include_box_ids),
            "exclude_box_ids": list(self.exclude_box_ids),
            "missed_subject_boxes_xyxy": [list(b) for b in self.missed_subject_boxes_xyxy],
            "missed_subject_boxes_norm1000": [list(b) for b in self.missed_subject_boxes_norm1000],
            "source": self.source,
            "reason": self.reason,
            "task_id": self.task_id,
            "finish_reason": self.finish_reason,
            "latency_ms": round(float(self.latency_ms), 2),
            "usage": dict(self.usage),
        }


def compute_image_task_id(image_rgb: np.ndarray, explicit_task_id: Optional[str] = None) -> str:
    """Stable cache key for an image task so depth/focus/bokeh edits reuse audit results."""
    if explicit_task_id:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", explicit_task_id.strip())
        if safe:
            return safe[:96]
    # Fast deterministic fingerprint from shape + downsampled RGB digest
    h, w = image_rgb.shape[:2]
    small = cv2.resize(image_rgb, (128, 128), interpolation=cv2.INTER_AREA)
    digest = hashlib.sha256(f"{w}x{h}:".encode("utf-8") + small.tobytes()).hexdigest()[:20]
    return f"img_{w}x{h}_{digest}"


def compute_person_overlaps(
    subject_alpha: Optional[np.ndarray],
    person_instances: list[PersonInstance],
) -> list[float]:
    """Compute fraction of each PersonInstance mask currently covered by `subject_alpha >= 0.45`."""
    if subject_alpha is None or not person_instances:
        return [0.0 for _ in person_instances]
    base_bin = np.asarray(subject_alpha, dtype=np.float32) >= 0.45
    out: list[float] = []
    for inst in person_instances:
        p_bin = inst.mask_prob >= 0.45
        p_area = int(np.count_nonzero(p_bin))
        ov = float(np.count_nonzero(p_bin & base_bin)) / float(p_area) if p_area > 0 else 0.0
        out.append(ov)
    return out


def should_trigger_vision_assist(
    cfg: VisionAssistConfig,
    *,
    subject_valid: bool,
    subject_alpha: Optional[np.ndarray],
    person_instances: list[PersonInstance],
) -> tuple[bool, str]:
    """Decide whether cloud vision assist should run under `off`, `cost_saver`, or `per_image`."""
    if cfg.mode == "off":
        return False, "mode_off"
    if cfg.mode == "per_image":
        return True, "per_image_mode"
    if cfg.force_call:
        return True, "user_forced"

    # cost_saver mode: trigger ONLY when local diagnostics look suspicious / incomplete
    if not subject_valid or subject_alpha is None:
        return True, "invalid_local_subject_mask"

    cov = float(np.mean(subject_alpha >= 0.45))
    if cov < 0.04 or cov > 0.86:
        return True, f"extreme_subject_coverage_{cov:.3f}"

    if not person_instances:
        if cfg.domain == "anime":
            # Anime track does not run COCO Mask R-CNN; in cost_saver mode trigger only if coverage is suspicious
            return False, "anime_local_mask_ok_cost_saver_skip"
        return True, "zero_local_persons_detected"

    overlaps = compute_person_overlaps(subject_alpha, person_instances)
    # 1. Any high-confidence detected person completely outside or barely touching subject (<12%)
    for inst, ov in zip(person_instances, overlaps):
        if inst.score >= 0.72 and ov < 0.12:
            return True, "high_conf_uncovered_person"
    # 2. Any partially cut person right on the 12%..88% boundary
    for ov in overlaps:
        if 0.02 <= ov < 0.88:
            return True, "partially_cut_person_detected"

    return False, "local_check_clean_cost_saver_skip"


def render_audit_thumbnail(
    image_rgb: np.ndarray,
    subject_alpha: Optional[np.ndarray],
    person_instances: list[PersonInstance],
    *,
    max_side: int = 512,
) -> tuple[np.ndarray, str]:
    """Render one compact annotated thumbnail (<=512px) with subject contour and numbered boxes.

    Returns `(annotated_rgb, compact_box_summary_text)`.
    """
    h, w = image_rgb.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w)))
    tw = max(64, int(round(w * scale)))
    th = max(64, int(round(h * scale)))
    canvas = cv2.resize(image_rgb, (tw, th), interpolation=cv2.INTER_AREA).copy()

    # 1. Draw subtle cyan contour of current local subject_alpha so LLM sees extracted vs missed
    if subject_alpha is not None:
        a_small = cv2.resize(
            np.clip(np.asarray(subject_alpha, dtype=np.float32), 0.0, 1.0),
            (tw, th),
            interpolation=cv2.INTER_AREA,
        )
        fg_bin = (a_small >= 0.45).astype(np.uint8)
        contours, _ = cv2.findContours(fg_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            # Cyan in RGB = (0, 255, 255)
            cv2.drawContours(canvas, contours, -1, (0, 245, 255), thickness=2)

    # 2. Draw numbered local person boxes (#1..#N) color-coded by current overlap
    overlaps = compute_person_overlaps(subject_alpha, person_instances)
    summary_lines: list[str] = []
    for idx, (inst, ov) in enumerate(zip(person_instances, overlaps), start=1):
        x0, y0, x1, y1 = inst.bbox_xyxy
        sx0 = max(0, min(tw - 1, int(round(x0 * scale))))
        sy0 = max(0, min(th - 1, int(round(y0 * scale))))
        sx1 = max(sx0 + 1, min(tw - 1, int(round(x1 * scale))))
        sy1 = max(sy0 + 1, min(th - 1, int(round(y1 * scale))))

        # Green >=88% covered, Orange 12-88% partial, Magenta <12% uncovered
        if ov >= 0.88:
            color = (70, 235, 110)
            status = "covered"
        elif ov >= 0.12:
            color = (255, 165, 30)
            status = "partial"
        else:
            color = (255, 65, 210)
            status = "uncovered"

        cv2.rectangle(canvas, (sx0, sy0), (sx1, sy1), color, thickness=2)
        tag = f"#{idx}"
        (tw_txt, th_txt), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        ty_top = max(0, sy0 - th_txt - 6)
        cv2.rectangle(canvas, (sx0, ty_top), (min(tw - 1, sx0 + tw_txt + 6), ty_top + th_txt + 6), color, -1)
        cv2.putText(
            canvas,
            tag,
            (sx0 + 3, ty_top + th_txt + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

        nx0 = int(round(x0 * 1000.0 / float(max(w, 1))))
        ny0 = int(round(y0 * 1000.0 / float(max(h, 1))))
        nx1 = int(round(x1 * 1000.0 / float(max(w, 1))))
        ny1 = int(round(y1 * 1000.0 / float(max(h, 1))))
        summary_lines.append(
            f"#{idx}: box=[{nx0},{ny0},{nx1},{ny1}] score={inst.score:.2f} mask_overlap={ov:.2f} ({status})"
        )

    box_summary = "\n".join(summary_lines) if summary_lines else "(none detected locally)"
    return canvas, box_summary


def _encode_rgb_to_jpeg_data_uri(image_rgb: np.ndarray, quality: int = 85) -> str:
    buf = io.BytesIO()
    Image.fromarray(image_rgb).save(buf, format="JPEG", quality=int(quality), optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _extract_json_object(raw_text: str) -> Optional[dict[str, Any]]:
    """Parse strict JSON or fenced ```json ... ``` object; return None on malformed/truncated text."""
    if not raw_text:
        return None
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def parse_vision_audit_json(
    raw_text: str,
    *,
    image_width: int,
    image_height: int,
    num_local_boxes: int,
    max_missed_boxes: int = 4,
) -> Optional[VisionAuditDecision]:
    """Validate and convert vision LLM JSON output into safe pixel-space audit guidance."""
    data = _extract_json_object(raw_text)
    if data is None:
        return None

    def _parse_id_list(key: str) -> Optional[list[int]]:
        val = data.get(key, [])
        if not isinstance(val, list):
            return None
        out: list[int] = []
        seen: set[int] = set()
        for item in val:
            if isinstance(item, bool):
                continue
            try:
                bid = int(item)
            except (TypeError, ValueError):
                continue
            if 1 <= bid <= num_local_boxes and bid not in seen:
                seen.add(bid)
                out.append(bid)
        return out

    inc = _parse_id_list("include_box_ids")
    exc = _parse_id_list("exclude_box_ids")
    if inc is None or exc is None:
        return None
    # Contradictory box IDs (listed in both include and exclude) fall back to local behavior
    conflict = set(inc) & set(exc)
    if conflict:
        inc = [b for b in inc if b not in conflict]
        exc = [b for b in exc if b not in conflict]

    raw_missed = data.get("missed_subject_boxes", [])
    if not isinstance(raw_missed, list):
        return None

    missed_xyxy: list[tuple[int, int, int, int]] = []
    missed_norm: list[list[int]] = []
    min_side_px = max(24, int(round(min(image_width, image_height) * 0.03)))
    for box in raw_missed:
        if len(missed_xyxy) >= max_missed_boxes:
            break
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            coords = [float(v) for v in box]
        except (TypeError, ValueError):
            continue
        # Support either 0..1000 normalized coords or 0..1 normalized coords cleanly
        if max(coords) <= 1.05 and min(coords) >= 0.0:
            coords = [v * 1000.0 for v in coords]
        nx0, ny0, nx1, ny1 = [int(round(max(0.0, min(1000.0, v)))) for v in coords]
        if nx1 <= nx0 or ny1 <= ny0:
            continue
        px0 = int(round(nx0 * image_width / 1000.0))
        py0 = int(round(ny0 * image_height / 1000.0))
        px1 = int(round(nx1 * image_width / 1000.0))
        py1 = int(round(ny1 * image_height / 1000.0))
        bw, bh = px1 - px0, py1 - py0
        # Reject degenerate tiny boxes or whole-canvas grabs (>92% area)
        if bw < min_side_px or bh < min_side_px:
            continue
        if (bw * bh) / float(max(1, image_width * image_height)) > 0.92:
            continue
        missed_xyxy.append((px0, py0, px1, py1))
        missed_norm.append([nx0, ny0, nx1, ny1])

    return VisionAuditDecision(
        include_box_ids=inc,
        exclude_box_ids=exc,
        missed_subject_boxes_xyxy=missed_xyxy,
        missed_subject_boxes_norm1000=missed_norm,
        source="api",
    )


def _resolve_cache_path(cfg: VisionAssistConfig, task_id: str) -> Path:
    root = Path(cfg.cache_dir) if cfg.cache_dir else (default_outputs_root() / "vision_assist_cache")
    return root / f"{task_id}.json"


def load_cached_vision_audit(
    cfg: VisionAssistConfig,
    task_id: str,
    *,
    num_local_boxes: int,
) -> Optional[VisionAuditDecision]:
    """Load persisted audit decision by task_id so re-tuning depth/focus/bokeh skips API calls."""
    path = _resolve_cache_path(cfg, task_id)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        # Invalidate cache only if local box count changed (different detector output)
        if int(payload.get("num_local_boxes", -1)) != int(num_local_boxes):
            return None
        if payload.get("model") != cfg.model:
            return None
        dec_d = payload.get("decision", {})
        return VisionAuditDecision(
            include_box_ids=[int(x) for x in dec_d.get("include_box_ids", []) if 1 <= int(x) <= num_local_boxes],
            exclude_box_ids=[int(x) for x in dec_d.get("exclude_box_ids", []) if 1 <= int(x) <= num_local_boxes],
            missed_subject_boxes_xyxy=[tuple(int(v) for v in b) for b in dec_d.get("missed_subject_boxes_xyxy", [])],
            missed_subject_boxes_norm1000=[[int(v) for v in b] for b in dec_d.get("missed_subject_boxes_norm1000", [])],
            source="cache",
            reason="cache_hit",
            task_id=task_id,
            finish_reason=dec_d.get("finish_reason"),
            latency_ms=0.0,
            usage=dict(dec_d.get("usage", {})),
        )
    except Exception:
        return None


def save_cached_vision_audit(
    cfg: VisionAssistConfig,
    task_id: str,
    decision: VisionAuditDecision,
    *,
    num_local_boxes: int,
) -> Path:
    path = _resolve_cache_path(cfg, task_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "task_id": task_id,
        "model": cfg.model,
        "num_local_boxes": int(num_local_boxes),
        "saved_at_unix": round(time.time(), 2),
        "decision": decision.to_dict(),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


HttpPostFn = Callable[[str, dict[str, str], dict[str, Any], float], tuple[int, dict[str, Any]]]


def _default_http_post(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: float,
) -> tuple[int, dict[str, Any]]:
    import httpx

    with httpx.Client(timeout=timeout_s) as client:
        resp = client.post(url, headers=headers, json=payload)
        try:
            body = resp.json()
        except Exception:
            body = {"raw_text": resp.text[:500]}
        return int(resp.status_code), body


class DeepSeekVisionSubjectAuditor:
    """Standalone single-shot DeepSeek Vision auditor with caching, budget cap, and safe fallback."""

    def __init__(
        self,
        cfg: VisionAssistConfig,
        *,
        budget: Optional[VisionAssistBudget] = None,
        http_post: Optional[HttpPostFn] = None,
    ) -> None:
        self.cfg = cfg
        self.budget = budget if budget is not None else VisionAssistBudget(max_calls=int(cfg.max_batch_calls))
        self._http_post: HttpPostFn = http_post or _default_http_post

    def _resolve_api_key(self) -> Optional[str]:
        if self.cfg.api_key and self.cfg.api_key.strip():
            return self.cfg.api_key.strip()
        env_val = os.environ.get(self.cfg.api_key_env, "").strip()
        if env_val:
            return env_val
        # Fallback: read from git-ignored repo-root .env if present (never logged or serialized)
        repo_env = Path(__file__).resolve().parent.parent.parent / ".env"
        if repo_env.is_file():
            try:
                prefix = f"{self.cfg.api_key_env}="
                for line in repo_env.read_text(encoding="utf-8").splitlines():
                    s = line.strip()
                    if not s or s.startswith("#") or not s.startswith(prefix):
                        continue
                    val = s[len(prefix) :].strip().strip('"').strip("'")
                    if val:
                        return val
            except Exception:
                pass
        return None

    def build_request_payload(
        self,
        annotated_thumb_rgb: np.ndarray,
        box_summary: str,
        *,
        image_width: int,
        image_height: int,
    ) -> dict[str, Any]:
        """Build OpenAI-compatible DeepSeek Vision Chat Completions payload."""
        data_uri = _encode_rgb_to_jpeg_data_uri(annotated_thumb_rgb, quality=self.cfg.jpeg_quality)
        user_text = _USER_PROMPT_TEMPLATE.format(w=image_width, h=image_height, box_summary=box_summary)
        sys_prompt = _ANIME_SYSTEM_PROMPT if self.cfg.domain == "anime" else _SYSTEM_PROMPT
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": data_uri,
                                "detail": self.cfg.detail,
                            },
                        },
                    ],
                },
            ],
            "max_tokens": int(self.cfg.max_tokens),
            "temperature": 0.0,
        }
        if self.cfg.disable_thinking:
            # Matches DeepSeek official extra_body={"thinking": {"type": "disabled"}}
            payload["thinking"] = {"type": "disabled"}
        return payload

    def audit(
        self,
        image_rgb: np.ndarray,
        subject_alpha: Optional[np.ndarray],
        person_instances: list[PersonInstance],
        *,
        subject_valid: bool,
        task_id: Optional[str] = None,
    ) -> VisionAuditDecision:
        """Run at most ONE cloud audit call (or return cache/skipped/fallback without raising)."""
        h, w = image_rgb.shape[:2]
        resolved_tid = compute_image_task_id(image_rgb, explicit_task_id=task_id)

        should_run, trig_reason = should_trigger_vision_assist(
            self.cfg,
            subject_valid=subject_valid,
            subject_alpha=subject_alpha,
            person_instances=person_instances,
        )
        if not should_run:
            return VisionAuditDecision(source="skipped", reason=trig_reason, task_id=resolved_tid)

        # 1. Check task_id cache first (never spends batch quota or network!)
        cached = load_cached_vision_audit(self.cfg, resolved_tid, num_local_boxes=len(person_instances))
        if cached is not None:
            return cached

        # 2. Check unified batch + per-image call limit
        if not self.budget.can_spend(image_key=resolved_tid):
            return VisionAuditDecision(
                source="skipped",
                reason=self.budget.deny_reason(image_key=resolved_tid),
                task_id=resolved_tid,
            )

        # 3. Check API key (never fail local pipeline if missing)
        api_key = self._resolve_api_key()
        if not api_key:
            return VisionAuditDecision(
                source="fallback",
                reason=f"missing_api_key_env_{self.cfg.api_key_env}",
                task_id=resolved_tid,
            )

        # 4. Build single low-detail annotated thumbnail and send ONE request (no retries!)
        thumb_rgb, box_summary = render_audit_thumbnail(
            image_rgb,
            subject_alpha,
            person_instances,
            max_side=int(self.cfg.thumbnail_max_side),
        )
        payload = self.build_request_payload(
            thumb_rgb,
            box_summary,
            image_width=w,
            image_height=h,
        )
        url = f"{self.cfg.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        t0 = time.perf_counter()
        self.budget.spend(image_key=resolved_tid)
        try:
            status_code, resp_body = self._http_post(url, headers, payload, float(self.cfg.timeout_s))
        except Exception as exc:
            return VisionAuditDecision(
                source="fallback",
                reason=f"request_error:{type(exc).__name__}",
                task_id=resolved_tid,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if status_code < 200 or status_code >= 300:
            return VisionAuditDecision(
                source="fallback",
                reason=f"http_status_{status_code}",
                task_id=resolved_tid,
                latency_ms=latency_ms,
            )

        choices = resp_body.get("choices") if isinstance(resp_body, dict) else None
        if not isinstance(choices, list) or not choices:
            return VisionAuditDecision(
                source="fallback",
                reason="empty_choices",
                task_id=resolved_tid,
                latency_ms=latency_ms,
            )

        first = choices[0] if isinstance(choices[0], dict) else {}
        finish_reason = str(first.get("finish_reason") or "")
        usage = dict(resp_body.get("usage", {})) if isinstance(resp_body.get("usage"), dict) else {}
        self.budget.record_usage(usage)

        # Truncated output is discarded immediately per contract (no retry!)
        if finish_reason == "length":
            return VisionAuditDecision(
                source="fallback",
                reason="truncated_output_discarded",
                task_id=resolved_tid,
                finish_reason=finish_reason,
                latency_ms=latency_ms,
                usage=usage,
            )

        msg = first.get("message") if isinstance(first.get("message"), dict) else {}
        content = msg.get("content")
        if not isinstance(content, str):
            return VisionAuditDecision(
                source="fallback",
                reason="non_text_content",
                task_id=resolved_tid,
                finish_reason=finish_reason,
                latency_ms=latency_ms,
                usage=usage,
            )

        decision = parse_vision_audit_json(
            content,
            image_width=w,
            image_height=h,
            num_local_boxes=len(person_instances),
            max_missed_boxes=int(self.cfg.max_missed_boxes),
        )
        if decision is None:
            return VisionAuditDecision(
                source="fallback",
                reason="malformed_json_discarded",
                task_id=resolved_tid,
                finish_reason=finish_reason,
                latency_ms=latency_ms,
                usage=usage,
            )

        decision.source = "api"
        decision.reason = trig_reason
        decision.task_id = resolved_tid
        decision.finish_reason = finish_reason or "stop"
        decision.latency_ms = latency_ms
        decision.usage = usage

        try:
            save_cached_vision_audit(self.cfg, resolved_tid, decision, num_local_boxes=len(person_instances))
        except Exception:
            pass
        return decision


# ==============================================================================
# Title & Subtitle Split Verification / Rescue Auditor (DeepSeek Vision)
# ==============================================================================


@dataclass
class TitleAuditDecision:
    """Structured audit returned by DeepSeek Vision checking title/subtitle split completeness."""

    title_split_ok: bool = True
    issue: str = "ok"
    title_boxes_xyxy: list[tuple[int, int, int, int]] = field(default_factory=list)
    subtitle_boxes_xyxy: list[tuple[int, int, int, int]] = field(default_factory=list)
    title_boxes_norm1000: list[list[int]] = field(default_factory=list)
    subtitle_boxes_norm1000: list[list[int]] = field(default_factory=list)
    source: str = "none"  # "api" | "cache" | "skipped" | "fallback"
    reason: Optional[str] = None
    task_id: Optional[str] = None
    finish_reason: Optional[str] = None
    latency_ms: float = 0.0
    usage: dict[str, Any] = field(default_factory=dict)

    def has_rescue_boxes(self) -> bool:
        return bool(self.title_boxes_xyxy or self.subtitle_boxes_xyxy)

    def to_dict(self) -> dict[str, Any]:
        return {
            "title_split_ok": bool(self.title_split_ok),
            "issue": self.issue,
            "title_boxes_xyxy": [list(b) for b in self.title_boxes_xyxy],
            "subtitle_boxes_xyxy": [list(b) for b in self.subtitle_boxes_xyxy],
            "title_boxes_norm1000": [list(b) for b in self.title_boxes_norm1000],
            "subtitle_boxes_norm1000": [list(b) for b in self.subtitle_boxes_norm1000],
            "source": self.source,
            "reason": self.reason,
            "task_id": self.task_id,
            "finish_reason": self.finish_reason,
            "latency_ms": round(float(self.latency_ms), 2),
            "usage": dict(self.usage),
        }


def should_trigger_title_audit(
    cfg: VisionAssistConfig,
    *,
    local_title_ok: bool,
    combined_rgba: Optional[np.ndarray],
) -> tuple[bool, str]:
    """Decide whether DeepSeek Vision should verify/rescue the poster's title extraction."""
    if cfg.mode == "off":
        return False, "mode_off"
    if cfg.mode == "per_image":
        return True, "per_image_mode"
    if cfg.force_call:
        return True, "user_forced"
    # cost_saver mode: trigger when local extraction failed OR extracted alpha looks empty/oversized
    if not local_title_ok or combined_rgba is None:
        return True, "local_title_extraction_failed"
    cov = float(np.mean(combined_rgba[:, :, 3] > 24))
    if cov < 0.0025 or cov > 0.35:
        return True, f"suspicious_title_coverage_{cov:.4f}"
    return False, "local_title_ok_cost_saver_skip"


def render_title_audit_thumbnail(
    poster_rgb: np.ndarray,
    title_rgba: Optional[np.ndarray] = None,
    subtitle_rgba: Optional[np.ndarray] = None,
    *,
    max_side: int = 512,
) -> np.ndarray:
    """Render a SINGLE-panel annotated poster thumbnail (<= max_side) for 1:1 coordinate title audit.

    Extracted main title strokes are tinted semi-transparent CYAN (+ cyan bbox) and subtitle
    strokes are tinted semi-transparent YELLOW (+ yellow bbox), guaranteeing exact 0..1000
    coordinate correspondence with zero multi-panel offset ambiguity.
    """
    h, w = poster_rgb.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w)))
    tw = max(64, int(round(w * scale)))
    th = max(64, int(round(h * scale)))
    canvas = cv2.resize(poster_rgb, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)

    boxes_to_draw: list[tuple[tuple[int, int, int, int], tuple[int, int, int]]] = []
    for rgba, tint_rgb in ((title_rgba, (0, 245, 255)), (subtitle_rgba, (255, 225, 40))):
        if rgba is None or rgba.shape[:2] != (h, w):
            continue
        a_s = cv2.resize(rgba[:, :, 3], (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        mask = a_s > 0.12
        if not np.any(mask):
            continue
        blend = (a_s * 0.65)[:, :, None]
        tint = np.array(tint_rgb, dtype=np.float32)[None, None, :]
        canvas = np.where(mask[:, :, None], canvas * (1.0 - blend) + tint * blend, canvas)
        ys, xs = np.where(mask)
        boxes_to_draw.append(((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())), tint_rgb))

    out = np.clip(np.rint(canvas), 0, 255).astype(np.uint8)
    for (x0, y0, x1, y1), col in boxes_to_draw:
        cv2.rectangle(out, (x0, y0), (x1, y1), col, 2)
    return out


def parse_title_audit_json(
    raw_text: str,
    *,
    image_width: int,
    image_height: int,
    max_boxes_per_role: int = 2,
) -> Optional[TitleAuditDecision]:
    """Validate DeepSeek Vision title audit JSON into safe pixel-space guided crop boxes."""
    data = _extract_json_object(raw_text)
    if data is None:
        return None
    if not isinstance(data.get("title_split_ok"), bool):
        return None

    title_ok = bool(data["title_split_ok"])
    issue = str(data.get("issue") or ("ok" if title_ok else "incomplete_title"))[:64]

    def _parse_boxes(key: str) -> tuple[list[tuple[int, int, int, int]], list[list[int]]]:
        raw = data.get(key, [])
        if not isinstance(raw, list):
            return [], []
        out_px: list[tuple[int, int, int, int]] = []
        out_norm: list[list[int]] = []
        min_w = max(20, int(round(image_width * 0.03)))
        min_h = max(12, int(round(image_height * 0.015)))
        for box in raw:
            if len(out_px) >= max_boxes_per_role:
                break
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            try:
                coords = [float(v) for v in box]
            except (TypeError, ValueError):
                continue
            if max(coords) <= 1.05 and min(coords) >= 0.0:
                coords = [v * 1000.0 for v in coords]
            nx0, ny0, nx1, ny1 = [int(round(max(0.0, min(1000.0, v)))) for v in coords]
            if nx1 <= nx0 or ny1 <= ny0:
                continue
            px0 = int(round(nx0 * image_width / 1000.0))
            py0 = int(round(ny0 * image_height / 1000.0))
            px1 = int(round(nx1 * image_width / 1000.0))
            py1 = int(round(ny1 * image_height / 1000.0))
            bw, bh = px1 - px0, py1 - py0
            if bw < min_w or bh < min_h:
                continue
            if (bw * bh) / float(max(1, image_width * image_height)) > 0.65:
                continue
            out_px.append((px0, py0, px1, py1))
            out_norm.append([nx0, ny0, nx1, ny1])
        return out_px, out_norm

    t_px, t_norm = _parse_boxes("title_boxes")
    s_px, s_norm = _parse_boxes("subtitle_boxes")
    return TitleAuditDecision(
        title_split_ok=title_ok,
        issue=issue,
        title_boxes_xyxy=t_px,
        subtitle_boxes_xyxy=s_px,
        title_boxes_norm1000=t_norm,
        subtitle_boxes_norm1000=s_norm,
        source="api",
    )


def _resolve_title_cache_path(cfg: VisionAssistConfig, task_id: str) -> Path:
    root = Path(cfg.cache_dir) if cfg.cache_dir else (default_outputs_root() / "vision_assist_cache")
    return root / f"title_audit_{task_id}.json"


def load_cached_title_audit(cfg: VisionAssistConfig, task_id: str) -> Optional[TitleAuditDecision]:
    path = _resolve_title_cache_path(cfg, task_id)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("model") != cfg.model:
            return None
        d = payload.get("decision", {})
        return TitleAuditDecision(
            title_split_ok=bool(d.get("title_split_ok", True)),
            issue=str(d.get("issue", "ok")),
            title_boxes_xyxy=[tuple(int(v) for v in b) for b in d.get("title_boxes_xyxy", [])],
            subtitle_boxes_xyxy=[tuple(int(v) for v in b) for b in d.get("subtitle_boxes_xyxy", [])],
            title_boxes_norm1000=[[int(v) for v in b] for b in d.get("title_boxes_norm1000", [])],
            subtitle_boxes_norm1000=[[int(v) for v in b] for b in d.get("subtitle_boxes_norm1000", [])],
            source="cache",
            reason="cache_hit",
            task_id=task_id,
            finish_reason=d.get("finish_reason"),
            latency_ms=0.0,
            usage=dict(d.get("usage", {})),
        )
    except Exception:
        return None


def save_cached_title_audit(cfg: VisionAssistConfig, task_id: str, decision: TitleAuditDecision) -> Path:
    path = _resolve_title_cache_path(cfg, task_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "task_id": task_id,
        "model": cfg.model,
        "saved_at_unix": round(time.time(), 2),
        "decision": decision.to_dict(),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


class DeepSeekVisionTitleAuditor:
    """Single-shot DeepSeek Vision auditor verifying & rescuing poster title/subtitle splits."""

    def __init__(
        self,
        cfg: VisionAssistConfig,
        *,
        budget: Optional[VisionAssistBudget] = None,
        http_post: Optional[HttpPostFn] = None,
    ) -> None:
        self.cfg = cfg
        self.budget = budget if budget is not None else VisionAssistBudget(max_calls=int(cfg.max_batch_calls))
        self._http_post: HttpPostFn = http_post or _default_http_post

    def _resolve_api_key(self) -> Optional[str]:
        return DeepSeekVisionSubjectAuditor(self.cfg)._resolve_api_key()

    def build_request_payload(
        self,
        audit_thumb_rgb: np.ndarray,
        *,
        image_width: int,
        image_height: int,
        local_status: str,
    ) -> dict[str, Any]:
        data_uri = _encode_rgb_to_jpeg_data_uri(audit_thumb_rgb, quality=self.cfg.jpeg_quality)
        user_text = _TITLE_AUDIT_USER_PROMPT.format(w=image_width, h=image_height, local_status=local_status)
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": _TITLE_AUDIT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {
                            "type": "image_url",
                            "image_url": {"url": data_uri, "detail": self.cfg.detail},
                        },
                    ],
                },
            ],
            "max_tokens": int(self.cfg.max_tokens),
            "temperature": 0.0,
        }
        if self.cfg.disable_thinking:
            payload["thinking"] = {"type": "disabled"}
        return payload

    def audit(
        self,
        poster_rgb: np.ndarray,
        *,
        title_rgba: Optional[np.ndarray] = None,
        subtitle_rgba: Optional[np.ndarray] = None,
        local_title_ok: bool = True,
        local_error: Optional[str] = None,
        task_id: Optional[str] = None,
    ) -> TitleAuditDecision:
        """Verify whether title/subtitle split succeeded; return guided rescue boxes if not."""
        h, w = poster_rgb.shape[:2]
        resolved_tid = compute_image_task_id(poster_rgb, explicit_task_id=task_id)

        combined_rgba: Optional[np.ndarray] = None
        if title_rgba is not None or subtitle_rgba is not None:
            combined_rgba = np.zeros((h, w, 4), dtype=np.uint8)
            if title_rgba is not None and title_rgba.shape[:2] == (h, w):
                combined_rgba = title_rgba.copy()
            if subtitle_rgba is not None and subtitle_rgba.shape[:2] == (h, w):
                m = subtitle_rgba[:, :, 3] > 0
                combined_rgba[m] = subtitle_rgba[m]

        should_run, trig_reason = should_trigger_title_audit(
            self.cfg,
            local_title_ok=local_title_ok,
            combined_rgba=combined_rgba,
        )
        if not should_run:
            return TitleAuditDecision(title_split_ok=local_title_ok, source="skipped", reason=trig_reason, task_id=resolved_tid)

        cached = load_cached_title_audit(self.cfg, resolved_tid)
        if cached is not None:
            return cached

        if not self.budget.can_spend(image_key=resolved_tid):
            return TitleAuditDecision(
                title_split_ok=local_title_ok,
                source="skipped",
                reason=self.budget.deny_reason(image_key=resolved_tid),
                task_id=resolved_tid,
            )

        api_key = self._resolve_api_key()
        if not api_key:
            return TitleAuditDecision(
                title_split_ok=local_title_ok,
                source="fallback",
                reason=f"missing_api_key_env_{self.cfg.api_key_env}",
                task_id=resolved_tid,
            )

        local_status = "failed (" + (local_error[:80] if local_error else "no title extracted") + ")" if not local_title_ok else "extracted_locally"
        thumb = render_title_audit_thumbnail(
            poster_rgb,
            title_rgba=title_rgba,
            subtitle_rgba=subtitle_rgba,
            max_side=int(self.cfg.thumbnail_max_side),
        )
        payload = self.build_request_payload(
            thumb, image_width=w, image_height=h, local_status=local_status
        )
        url = f"{self.cfg.base_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

        t0 = time.perf_counter()
        self.budget.spend(image_key=resolved_tid)
        try:
            status_code, resp_body = self._http_post(url, headers, payload, float(self.cfg.timeout_s))
        except Exception as exc:
            return TitleAuditDecision(
                title_split_ok=local_title_ok,
                source="fallback",
                reason=f"request_error:{type(exc).__name__}",
                task_id=resolved_tid,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if status_code < 200 or status_code >= 300:
            return TitleAuditDecision(
                title_split_ok=local_title_ok,
                source="fallback",
                reason=f"http_status_{status_code}",
                task_id=resolved_tid,
                latency_ms=latency_ms,
            )

        choices = resp_body.get("choices") if isinstance(resp_body, dict) else None
        if not isinstance(choices, list) or not choices:
            return TitleAuditDecision(
                title_split_ok=local_title_ok,
                source="fallback",
                reason="empty_choices",
                task_id=resolved_tid,
                latency_ms=latency_ms,
            )

        first = choices[0] if isinstance(choices[0], dict) else {}
        finish_reason = str(first.get("finish_reason") or "")
        usage = dict(resp_body.get("usage", {})) if isinstance(resp_body.get("usage"), dict) else {}
        self.budget.record_usage(usage)
        if finish_reason == "length":
            return TitleAuditDecision(
                title_split_ok=local_title_ok,
                source="fallback",
                reason="truncated_output_discarded",
                task_id=resolved_tid,
                finish_reason=finish_reason,
                latency_ms=latency_ms,
                usage=usage,
            )

        msg = first.get("message") if isinstance(first.get("message"), dict) else {}
        content = msg.get("content")
        if not isinstance(content, str):
            return TitleAuditDecision(
                title_split_ok=local_title_ok,
                source="fallback",
                reason="non_text_content",
                task_id=resolved_tid,
                finish_reason=finish_reason,
                latency_ms=latency_ms,
                usage=usage,
            )

        dec = parse_title_audit_json(content, image_width=w, image_height=h)
        if dec is None:
            return TitleAuditDecision(
                title_split_ok=local_title_ok,
                source="fallback",
                reason="malformed_json_discarded",
                task_id=resolved_tid,
                finish_reason=finish_reason,
                latency_ms=latency_ms,
                usage=usage,
            )

        dec.source = "api"
        dec.reason = trig_reason
        dec.task_id = resolved_tid
        dec.finish_reason = finish_reason or "stop"
        dec.latency_ms = latency_ms
        dec.usage = usage
        try:
            save_cached_title_audit(self.cfg, resolved_tid, dec)
        except Exception:
            pass
        return dec
