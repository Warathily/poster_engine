"""Unified Automatic Track Router (Track 1 Live-Action | Track 2 Anime | Track 3 Graphic Flat).

Purely image-driven (never reads filenames or dataset directory names) with a clean
multi-tier decision strategy:
  1. Manual override (`requested_track != "auto"`) returns immediately.
  2. Deterministic clean-scene blank/minimalist guard catches pure typography posters
     (e.g. solid yellow/paper backdrop after title removal) in <30 ms on CPU.
  3. Content-hash disk cache (`outputs/track_route_cache/`) avoids repeat GPU/API calls
     when re-running or adjusting downstream card parameters.
  4. Semantic visual style classifier (`qwen3_vl` local 2B NF4 already cached on disk,
     or optional `deepseek` vision API respecting `VisionAssistBudget`) accurately separates
     live-action photography (character vs scenic), 2D/cel/painterly anime, and flat graphic
     design / op-art / photomosaic posters.
  5. Pure-CPU heuristic fallback (`heuristic`) guarantees zero-crash offline operation.
"""

from __future__ import annotations

import base64
import gc
import hashlib
import io
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional

import cv2
import numpy as np
from PIL import Image

from poster_engine.config import default_outputs_root
from poster_engine.layers.anime_depth import AnimeBackdropStyle
from poster_engine.layers.graphic_flat_depth import analyze_graphic_backdrop
from poster_engine.layers.live_action_depth import SceneMode
from poster_engine.layers.vision_assist import (
    DEFAULT_DEEPSEEK_BASE_URL,
    DEFAULT_DEEPSEEK_VISION_MODEL,
    VisionAssistBudget,
)


def _resolve_deepseek_api_key(env_name: str = "DEEPSEEK_API_KEY") -> Optional[str]:
    env_val = os.environ.get(env_name, "").strip()
    if env_val:
        return env_val
    repo_env = Path(__file__).resolve().parent.parent.parent / ".env"
    if repo_env.is_file():
        try:
            prefix = f"{env_name}="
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

RequestedTrack = Literal["auto", "live_action", "anime", "graphic_flat"]
ResolvedTrack = Literal["live_action", "anime", "graphic_flat"]
RouterBackend = Literal["auto", "heuristic", "qwen3_vl", "deepseek"]

_TRACK_ROUTER_PROMPT = """Classify this movie/anime/TV poster into the best 2.5D card layering track.
Look ONLY at the visual medium and artwork composition:
1. track = "live_action": Live-action photography, photorealistic CGI film, or painted realism cinema poster (real actors, realistic landscapes, realistic ships/buildings, realistic sharks/creatures).
   - scene_mode = "character" if there is a prominent person/hero/ensemble cast or clear foreground subject.
   - scene_mode = "scenic" if it is a wide landscape, architectural facade, canyon, or cityscape with tiny/no close-up hero.
2. track = "anime": 2D/3D Japanese anime, cel-shaded animation, Studio Ghibli / Makoto Shinkai painterly anime, or stylized animated films (Spider-Verse, Akira, Evangelion, Slam Dunk).
   - backdrop_style = "graphic_flat" (white paper or solid flat background), "cel_multiplane" (cel-shaded background), or "painterly_scenic" (painted sky/clouds/scenery).
3. track = "graphic_flat": Pure flat graphic design, minimalist typography-only poster, silkscreen/Saul Bass geometric spirals, op-art concentric rings, or photomosaic grid where 3D depth warping would ruin the flat graphic design (The Shining yellow poster, Vertigo spiral, Moon concentric rings, Truman Show mosaic).

Pick EXACTLY ONE value for each field (never output pipe characters '|').
Reply ONLY with one compact JSON object (no markdown fences). Example:
{"track":"live_action","scene_mode":"scenic","backdrop_style":"auto","confidence":0.92,"reason":"wide realistic canyon and statues"}"""


@dataclass
class TrackRouteDecision:
    requested_track: RequestedTrack
    selected_track: ResolvedTrack
    live_scene_mode: SceneMode = "character"
    anime_backdrop_style: AnimeBackdropStyle = "auto"
    source: str = "local_heuristic"
    confidence: float = 0.75
    reason: str = ""
    signals: dict[str, Any] = field(default_factory=dict)
    time_ms: float = 0.0
    peak_vram_mb: float = 0.0
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_rgb_fingerprint(image_rgb: np.ndarray) -> str:
    """Fast deterministic content hash on a normalized 256 px thumbnail."""
    h, w = image_rgb.shape[:2]
    sc = min(1.0, 256.0 / float(max(h, w)))
    tw, th = max(32, int(round(w * sc))), max(32, int(round(h * sc)))
    sm = cv2.resize(image_rgb, (tw, th), interpolation=cv2.INTER_AREA)
    h_obj = hashlib.sha256()
    h_obj.update(f"{w}x{h}:".encode("ascii"))
    h_obj.update(sm.tobytes())
    return h_obj.hexdigest()[:16]


def _estimate_mosaic_grid_score(gray: np.ndarray) -> float:
    """Detect regular rectangular photomosaic grids (e.g. Truman Show) via 1D edge projection peaks."""
    h, w = gray.shape[:2]
    if min(h, w) < 128:
        return 0.0
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    col_prof = np.mean(gx, axis=0)
    row_prof = np.mean(gy, axis=1)

    def _periodicity(sig: np.ndarray) -> float:
        s = sig - float(np.mean(sig))
        std = float(np.std(s))
        if std < 1e-4:
            return 0.0
        s = s / std
        spec = np.abs(np.fft.rfft(s))
        # Ignore DC and very low frequencies (macro layout); inspect tile frequencies (6..60 tiles across poster)
        lo = max(6, len(spec) // 32)
        hi = min(len(spec), max(lo + 4, len(spec) // 2))
        band = spec[lo:hi]
        if band.size < 4:
            return 0.0
        peak = float(np.max(band))
        med = float(np.median(band)) + 1e-4
        return peak / med

    return float(min(_periodicity(col_prof), _periodicity(row_prof)))


def extract_poster_style_signals(
    poster_rgb: np.ndarray,
    *,
    clean_scene_rgb: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Extract fast, image-only visual statistics (CPU < 35 ms) for track routing."""
    h, w = poster_rgb.shape[:2]
    sc = min(1.0, 512.0 / float(max(h, w)))
    sm = cv2.resize(poster_rgb, (max(64, int(round(w * sc))), max(64, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(sm, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gmag = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))

    flat_ratio = float(np.mean(gmag < 10.0))
    mid_texture_ratio = float(np.mean((gmag >= 10.0) & (gmag <= 45.0)))
    strong_edge_ratio = float(np.mean(gmag > 60.0))
    edge_to_midtex = strong_edge_ratio / max(0.01, mid_texture_ratio)

    q = (sm // 24).astype(np.int32)
    keys = q[:, :, 0] * 121 + q[:, :, 1] * 11 + q[:, :, 2]
    _, cnts = np.unique(keys, return_counts=True)
    cnts.sort()
    dominant_2bin_ratio = float(cnts[-2:].sum() / float(keys.size))
    quantized_color_count = int(np.sum(cnts > keys.size * 0.005))

    hsv = cv2.cvtColor(sm, cv2.COLOR_RGB2HSV)
    sat_p90 = float(np.percentile(hsv[:, :, 1], 90)) / 255.0
    sat_mean = float(np.mean(hsv[:, :, 1])) / 255.0

    px = sm.reshape(-1, 3).astype(np.float32)
    c_min = px.min(axis=1)
    c_max = px.max(axis=1)
    near_white_ratio = float(np.mean((c_min >= 230.0) & ((c_max - c_min) <= 24.0)))
    near_black_ratio = float(np.mean(c_max <= 26.0))
    mosaic_grid_score = _estimate_mosaic_grid_score(gray)

    signals: dict[str, Any] = {
        "width": int(w),
        "height": int(h),
        "flat_ratio": round(flat_ratio, 4),
        "mid_texture_ratio": round(mid_texture_ratio, 4),
        "strong_edge_ratio": round(strong_edge_ratio, 4),
        "edge_to_midtex_ratio": round(edge_to_midtex, 3),
        "dominant_2bin_ratio": round(dominant_2bin_ratio, 4),
        "quantized_color_count": quantized_color_count,
        "sat_p90": round(sat_p90, 4),
        "sat_mean": round(sat_mean, 4),
        "near_white_ratio": round(near_white_ratio, 4),
        "near_black_ratio": round(near_black_ratio, 4),
        "mosaic_grid_score": round(mosaic_grid_score, 3),
    }

    if clean_scene_rgb is not None:
        clean_stats = analyze_graphic_backdrop(clean_scene_rgb)
        signals["clean_flat_ratio"] = clean_stats["flat_ratio"]
        signals["clean_dominant_color_ratio"] = clean_stats["dominant_color_ratio"]
        signals["clean_is_nearly_blank"] = clean_stats["is_nearly_blank"]
    else:
        signals["clean_is_nearly_blank"] = False

    return signals


def classify_poster_track_heuristic(
    poster_rgb: np.ndarray,
    *,
    clean_scene_rgb: Optional[np.ndarray] = None,
    signals: Optional[dict[str, Any]] = None,
    requested_track: RequestedTrack = "auto",
) -> TrackRouteDecision:
    """Fast 100%-CPU fallback router using purely image-derived visual statistics."""
    t0 = time.perf_counter()
    sig = signals or extract_poster_style_signals(poster_rgb, clean_scene_rgb=clean_scene_rgb)

    # 1. Pure typography / blank paper backdrop after clean-scene removal -> Track 3
    if sig.get("clean_is_nearly_blank"):
        return TrackRouteDecision(
            requested_track=requested_track,
            selected_track="graphic_flat",
            source="local_graphic_guard",
            confidence=0.95,
            reason="clean_scene_nearly_blank_typography_poster",
            signals=sig,
            time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    flat = float(sig["flat_ratio"])
    mtex = float(sig["mid_texture_ratio"])
    e2m = float(sig["edge_to_midtex_ratio"])
    dom2 = float(sig["dominant_2bin_ratio"])
    qcol = int(sig["quantized_color_count"])
    sat90 = float(sig["sat_p90"])
    white = float(sig["near_white_ratio"])
    mosaic = float(sig["mosaic_grid_score"])

    # 2. Photomosaic grid or op-art concentric ring graphic design -> Track 3
    if mosaic >= 8.5 or (e2m >= 3.25 and mtex <= 0.165):
        return TrackRouteDecision(
            requested_track=requested_track,
            selected_track="graphic_flat",
            source="local_heuristic",
            confidence=0.84,
            reason="op_art_or_photomosaic_graphic_pattern",
            signals=sig,
            time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    # 3. Bold silkscreen / minimalist colored graphic poster (non-white-paper anime) -> Track 3
    if flat >= 0.48 and mtex <= 0.145 and dom2 >= 0.30 and white < 0.35 and sat90 >= 0.65:
        return TrackRouteDecision(
            requested_track=requested_track,
            selected_track="graphic_flat",
            source="local_heuristic",
            confidence=0.82,
            reason="flat_silkscreen_or_minimalist_graphic",
            signals=sig,
            time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    # 4. Crisp white-paper / flat-cel anime illustration -> Track 2
    if (white >= 0.35 and flat >= 0.45 and mtex <= 0.20) or (
        flat >= 0.44 and mtex <= 0.18 and qcol <= 40 and sat90 >= 0.72
    ):
        bstyle: AnimeBackdropStyle = "graphic_flat" if white >= 0.35 else "cel_multiplane"
        return TrackRouteDecision(
            requested_track=requested_track,
            selected_track="anime",
            anime_backdrop_style=bstyle,
            source="local_heuristic",
            confidence=0.72,
            reason="crisp_flat_cel_or_white_paper_illustration",
            signals=sig,
            time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    # 5. Default conservative live-action character-locked anti-tear mode -> Track 1
    return TrackRouteDecision(
        requested_track=requested_track,
        selected_track="live_action",
        live_scene_mode="character",
        source="local_heuristic",
        confidence=0.62,
        reason="default_live_action_character_safe",
        signals=sig,
        time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def parse_track_route_json(raw_text: str) -> dict[str, Any]:
    """Strictly parse compact VLM/DeepSeek JSON routing response."""
    txt = (raw_text or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    m = re.search(r"\{.*\}", txt, flags=re.S)
    if not m:
        raise ValueError(f"路由响应未包含 JSON 对象: {txt[:120]}")
    data = json.loads(m.group(0))
    if not isinstance(data, dict):
        raise ValueError("路由响应 JSON 不是对象")

    track = str(data.get("track", "")).strip().lower()
    if track not in ("live_action", "anime", "graphic_flat"):
        raise ValueError(f"非法 track 值: {track!r}")

    scene_mode = str(data.get("scene_mode", "character")).strip().lower()
    if scene_mode not in ("character", "scenic"):
        scene_mode = "character"

    bstyle = str(data.get("backdrop_style", "auto")).strip().lower()
    if bstyle not in ("auto", "graphic_flat", "cel_multiplane", "painterly_scenic"):
        bstyle = "auto"

    try:
        conf = float(data.get("confidence", 0.85))
    except (TypeError, ValueError):
        conf = 0.85
    conf = float(np.clip(conf, 0.0, 1.0))
    reason = str(data.get("reason", "")).strip()[:160]
    return {
        "track": track,
        "scene_mode": scene_mode,
        "backdrop_style": bstyle,
        "confidence": round(conf, 4),
        "reason": reason,
    }


def _classify_with_qwen3_vl(poster_rgb: np.ndarray) -> tuple[dict[str, Any], float]:
    """Run local NF4 Qwen3-VL-2B-Instruct single-pass style classification (<=2.4 GB VRAM)."""
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    from poster_engine.typography.title_locator import MODEL_ID, MODEL_REVISION

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，跳过本地 Qwen3-VL 路由")

    model = None
    inputs = None
    generated = None
    try:
        torch.cuda.reset_peak_memory_stats()
        processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
            dtype=torch.float16,
            attn_implementation="sdpa",
            use_kernels=False,
            device_map={"": "cuda"},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            ),
        ).eval()

        img = Image.fromarray(poster_rgb)
        img.thumbnail((512, 512), Image.Resampling.LANCZOS)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": _TRACK_ROUTER_PROMPT},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda")
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=110, do_sample=False)
        raw = processor.batch_decode(
            generated[:, inputs.input_ids.shape[1] :],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        parsed = parse_track_route_json(raw)
        peak_vram = round(torch.cuda.max_memory_allocated() / float(2**20), 2)
        return parsed, peak_vram
    finally:
        del inputs, generated, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _classify_with_deepseek(
    poster_rgb: np.ndarray,
    *,
    model: str = DEFAULT_DEEPSEEK_VISION_MODEL,
    base_url: str = DEFAULT_DEEPSEEK_BASE_URL,
    api_key: Optional[str] = None,
    timeout_s: float = 18.0,
    task_id: Optional[str] = None,
    vision_budget: Optional[VisionAssistBudget] = None,
    transport: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Single compact DeepSeek Vision call (512 px, detail='low', no retry, respects budget)."""
    key = api_key or _resolve_deepseek_api_key("DEEPSEEK_API_KEY")
    if transport is None and not key:
        raise RuntimeError("DEEPSEEK_API_KEY 未配置")
    if vision_budget is not None:
        if not vision_budget.can_spend(image_key=task_id):
            raise RuntimeError(f"VisionAssistBudget 限制: {vision_budget.deny_reason(image_key=task_id)}")

    img = Image.fromarray(poster_rgb)
    img.thumbnail((512, 512), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": 160,
        "temperature": 0.0,
        "extra_body": {"thinking": {"type": "disabled"}},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _TRACK_ROUTER_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"},
                    },
                ],
            }
        ],
    }

    if transport is not None:
        resp = transport(payload)
    else:
        import urllib.request

        url = base_url.rstrip("/") + "/chat/completions"
        body = dict(payload)
        extra = body.pop("extra_body", None)
        if isinstance(extra, dict):
            body.update(extra)
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as fh:
            resp = json.loads(fh.read().decode("utf-8"))

    choices = resp.get("choices") or []
    if not choices:
        raise ValueError("DeepSeek 返回空 choices")
    if choices[0].get("finish_reason") == "length":
        raise ValueError("DeepSeek 路由输出被截断")
    content = choices[0].get("message", {}).get("content", "")
    usage = resp.get("usage") or {}
    if vision_budget is not None:
        vision_budget.spend(image_key=task_id)
        vision_budget.record_usage(usage)
    return parse_track_route_json(str(content))


def resolve_poster_track(
    poster_rgb: np.ndarray,
    *,
    requested_track: RequestedTrack = "auto",
    router_backend: RouterBackend = "auto",
    clean_scene_rgb: Optional[np.ndarray] = None,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
    task_id: Optional[str] = None,
    vision_budget: Optional[VisionAssistBudget] = None,
    vlm_fn: Optional[Callable[[np.ndarray], tuple[dict[str, Any], float]]] = None,
    deepseek_transport: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None,
) -> TrackRouteDecision:
    """Resolve the optimal processing track (`live_action` | `anime` | `graphic_flat`)."""
    t0 = time.perf_counter()
    signals = extract_poster_style_signals(poster_rgb, clean_scene_rgb=clean_scene_rgb)

    if requested_track != "auto":
        return TrackRouteDecision(
            requested_track=requested_track,
            selected_track=requested_track,
            live_scene_mode="character",
            anime_backdrop_style="auto",
            source="manual_override",
            confidence=1.0,
            reason=f"manual_override:{requested_track}",
            signals=signals,
            time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    # Hard safety guard: if clean_scene is nearly blank solid paper after title removal -> Track 3 immediately
    if signals.get("clean_is_nearly_blank"):
        return TrackRouteDecision(
            requested_track="auto",
            selected_track="graphic_flat",
            source="local_graphic_guard",
            confidence=0.96,
            reason="clean_scene_nearly_blank_typography_poster",
            signals=signals,
            time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    if router_backend == "heuristic":
        return classify_poster_track_heuristic(
            poster_rgb,
            clean_scene_rgb=clean_scene_rgb,
            signals=signals,
            requested_track=requested_track,
        )

    fp = compute_rgb_fingerprint(poster_rgb)
    cdir = Path(cache_dir) if cache_dir is not None else (default_outputs_root() / "track_route_cache")
    cache_file = cdir / f"route_{fp}_{router_backend}.json"
    if use_cache and cache_file.is_file():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("selected_track") in ("live_action", "anime", "graphic_flat"):
                return TrackRouteDecision(
                    requested_track="auto",
                    selected_track=cached["selected_track"],
                    live_scene_mode=cached.get("live_scene_mode", "character"),
                    anime_backdrop_style=cached.get("anime_backdrop_style", "auto"),
                    source=f"cache:{cached.get('source', 'unknown')}",
                    confidence=float(cached.get("confidence", 0.85)),
                    reason=str(cached.get("reason", "cached_route")),
                    signals=signals,
                    time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    peak_vram_mb=0.0,
                    cache_hit=True,
                )
        except Exception:
            pass

    parsed: Optional[dict[str, Any]] = None
    source_tag = "local_heuristic"
    peak_vram = 0.0
    errors: list[str] = []

    if router_backend == "deepseek":
        try:
            parsed = _classify_with_deepseek(
                poster_rgb,
                task_id=task_id or fp,
                vision_budget=vision_budget,
                transport=deepseek_transport,
            )
            source_tag = "deepseek_vision"
        except Exception as exc:
            errors.append(f"deepseek:{type(exc).__name__}:{exc}")
    elif router_backend in ("auto", "qwen3_vl"):
        try:
            fn = vlm_fn or _classify_with_qwen3_vl
            parsed, peak_vram = fn(poster_rgb)
            source_tag = "local_vlm_qwen3"
        except Exception as exc:
            errors.append(f"qwen3_vl:{type(exc).__name__}:{exc}")

    if parsed is None:
        fallback = classify_poster_track_heuristic(
            poster_rgb,
            clean_scene_rgb=clean_scene_rgb,
            signals={**signals, "router_fallback_errors": errors},
            requested_track=requested_track,
        )
        fallback.time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return fallback

    # Post-VLM safety guard for extreme photomosaic grids (e.g. Truman Show) if VLM labels live_action
    selected_track: ResolvedTrack = parsed["track"]
    reason = parsed["reason"] or source_tag
    if selected_track == "live_action" and float(signals.get("mosaic_grid_score", 0.0)) >= 9.0:
        selected_track = "graphic_flat"
        reason = f"mosaic_grid_safety_override (vlm={parsed['track']})"

    decision = TrackRouteDecision(
        requested_track="auto",
        selected_track=selected_track,
        live_scene_mode=parsed["scene_mode"],
        anime_backdrop_style=parsed["backdrop_style"],
        source=source_tag,
        confidence=float(parsed["confidence"]),
        reason=reason,
        signals=signals,
        time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        peak_vram_mb=peak_vram,
        cache_hit=False,
    )
    if use_cache:
        try:
            cdir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(decision.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    return decision
