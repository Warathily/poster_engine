"""Image-only semantic title localization. No size-based role classification."""

from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from PIL import Image

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
MODEL_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"

PROMPT = '''Locate only the actual movie name printed on this poster, including its
sequel/episode subtitle if visibly printed. Read the image, not a filename.
Exclude actor/director names, credits, taglines, awards, dates, studio/streaming
logos and slogans. A small sequel subtitle is still part of the movie name.
For example in THE LORD OF THE RINGS: THE FELLOWSHIP OF THE RING, the former is
title and the latter subtitle; A LEGEND COMES TO LIFE is a tagline, not a title.
In STAR WARS: THE FORCE AWAKENS, STAR WARS is title and THE FORCE AWAKENS subtitle.
Do not invent a subtitle from movie knowledge: include only visibly printed text.
Return only JSON with this exact structure:
{"regions":[{"role":"title","text":"visible movie name","bbox":[x0,y0,x1,y1]},
{"role":"subtitle","text":"visible sequel subtitle","bbox":[x0,y0,x1,y1]}]}
Coordinates are integers on a 0..1000 normalized image. Tight boxes around the
lettering, not entire poster bands. Separate boxes for distinct printed lines.
Boxes must NOT overlap. A title box must exclude the subtitle line underneath it.
Do not put actors, studio logos, taglines or billing in these boxes. Include
alternate-language movie-name lettering if present. Omit subtitle entries if none
is visible. Return {"regions":[]} if the movie name cannot be read reliably.'''


@dataclass(frozen=True)
class TitleRegion:
    role: str
    text: str
    bbox_xyxy: tuple[int, int, int, int]


def merge_global_and_zoom_regions(
    global_regions: list[TitleRegion], zoom_regions: list[TitleRegion]
) -> list[TitleRegion]:
    """Combine global and zoomed detections without duplicating roles or clipping wide titles."""
    normalize = lambda s: "".join(c for c in s.casefold() if c.isalnum())

    def overlap_ratio(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        if inter <= 0:
            return 0.0
        area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / min(area_a, area_b)

    titles = [r for r in zoom_regions if r.role == "title"] or [r for r in global_regions if r.role == "title"]
    global_titles = [r for r in global_regions if r.role == "title"]
    subtitles = [r for r in zoom_regions if r.role == "subtitle"] or [r for r in global_regions if r.role == "subtitle"]
    title_norms = [normalize(t.text) for t in titles]
    filtered_subs: list[TitleRegion] = []
    for sub in subtitles:
        sn = normalize(sub.text)
        duplicate = False
        for t, tn in zip(titles, title_norms):
            if sn and sn == tn:
                duplicate = True
                break
            if overlap_ratio(sub.bbox_xyxy, t.bbox_xyxy) >= 0.75 and (sn in tn or tn in sn):
                duplicate = True
                break
        if not duplicate:
            filtered_subs.append(sub)

    # If the zoom pass shrank the horizontal span of the same title, preserve
    # the wider horizontal extent seen in the global pass so edge glyphs aren't clipped.
    # When there is no subtitle underneath and zoom severely shrank height (< 85%),
    # also preserve the global vertical extent (e.g. tall condensed titles like PERFECT BLUE).
    if len(titles) == 1 and len(global_titles) == 1:
        zt, gt = titles[0], global_titles[0]
        if normalize(zt.text) == normalize(gt.text) and overlap_ratio(zt.bbox_xyxy, gt.bbox_xyxy) >= 0.5:
            zx0, zy0, zx1, zy1 = zt.bbox_xyxy
            gx0, gy0, gx1, gy1 = gt.bbox_xyxy
            nx0, nx1 = min(zx0, gx0), max(zx1, gx1)
            if not filtered_subs and (zy1 - zy0) < 0.85 * max(1, gy1 - gy0):
                ny0, ny1 = min(zy0, gy0), max(zy1, gy1)
            else:
                ny0, ny1 = zy0, zy1
            titles = [TitleRegion("title", zt.text, (nx0, ny0, nx1, ny1))]

    return titles + filtered_subs


def parse_title_regions(raw: str, width: int, height: int) -> list[TitleRegion]:
    """Accept the declared schema only; duplicate same-role regions are errors."""
    payload = raw.strip()
    if payload.startswith("```json\n") and payload.endswith("\n```"):
        payload = payload[8:-4]
    data = json.loads(payload)
    if not isinstance(data, dict) or set(data) != {"regions"} or not isinstance(data["regions"], list):
        raise ValueError("标题定位输出必须包含 regions 数组")
    result = []
    for item in data["regions"]:
        if not isinstance(item, dict) or set(item) != {"role", "text", "bbox"}:
            raise ValueError("标题区域必须包含 role、text、bbox")
        if item["role"] not in ("title", "subtitle"):
            raise ValueError("标题定位包含非主副标题角色")
        if not isinstance(item["text"], str) or not item["text"].strip():
            raise ValueError("标题区域缺少可见文字")
        box = item["bbox"]
        if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box):
            raise ValueError("bbox 必须为四个 0..1000 的整数")
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000):
            raise ValueError("标题框越界或面积为零")
        # Use one rounding rule for both ends so adjacent normalized lines
        # sharing an edge do not acquire a fabricated one-pixel overlap.
        pixels = (round(x0 * width / 1000), round(y0 * height / 1000),
                  round(x1 * width / 1000), round(y1 * height / 1000))
        if pixels[0] >= pixels[2] or pixels[1] >= pixels[3]:
            raise ValueError("标题框在原图上不足一个像素")
        for prev in result:
            a, b, c, d = prev.bbox_xyxy
            if prev.role == item["role"] and max(a, pixels[0]) < min(c, pixels[2]) and max(b, pixels[1]) < min(d, pixels[3]):
                raise ValueError("同角色标题定位框重复，停止导出")
        result.append(TitleRegion(item["role"], item["text"].strip(), pixels))
    if not any(r.role == "title" for r in result):
        raise ValueError("图像模型未确认电影主标题；未生成文字图层")
    if len(result) > 12:
        raise ValueError("标题区域超过本机固定上限 12")
    return result


def _maybe_precache_track_route(model: Any, processor: Any, image_rgb: np.ndarray) -> None:
    """Piggyback 512px track classification on an already-loaded Qwen3-VL model (~0.8s, 0 extra loads)."""
    try:
        from poster_engine.config import default_outputs_root
        from poster_engine.layers.track_router import (
            _TRACK_ROUTER_PROMPT,
            TrackRouteDecision,
            compute_rgb_fingerprint,
            extract_poster_style_signals,
            parse_track_route_json,
        )

        fp = compute_rgb_fingerprint(image_rgb)
        cdir = default_outputs_root() / "track_route_cache"
        auto_cache = cdir / f"route_{fp}_auto.json"
        if auto_cache.is_file():
            return

        thumb = Image.fromarray(image_rgb)
        thumb.thumbnail((512, 512), Image.Resampling.LANCZOS)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": thumb},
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
        try:
            with torch.inference_mode():
                gen = model.generate(**inputs, max_new_tokens=110, do_sample=False)
            raw = processor.batch_decode(
                gen[:, inputs.input_ids.shape[1] :],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
        finally:
            del inputs
            if "gen" in locals():
                del gen

        parsed = parse_track_route_json(raw)
        signals = extract_poster_style_signals(image_rgb)
        selected = parsed["track"]
        reason = parsed["reason"] or "local_vlm_qwen3"
        if selected == "live_action" and float(signals.get("mosaic_grid_score", 0.0)) >= 9.0:
            selected = "graphic_flat"
            reason = f"mosaic_grid_safety_override (vlm={parsed['track']})"
        decision = TrackRouteDecision(
            requested_track="auto",
            selected_track=selected,
            live_scene_mode=parsed["scene_mode"],
            anime_backdrop_style=parsed["backdrop_style"],
            source="local_vlm_qwen3",
            confidence=float(parsed["confidence"]),
            reason=reason,
            signals=signals,
        )
        cdir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(decision.to_dict(), ensure_ascii=False, indent=2)
        auto_cache.write_text(payload, encoding="utf-8")
        (cdir / f"route_{fp}_qwen3_vl.json").write_text(payload, encoding="utf-8")
    except Exception:
        # Never break title localization if optional route precaching fails
        pass


class MovieTitleLocator:
    """A 2B vision model loaded alone on CUDA, released before Hi-SAM."""

    def __init__(self, *, keep_loaded: bool = False) -> None:
        self.keep_loaded = keep_loaded
        self._processor: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> tuple[Any, Any]:
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

        if not torch.cuda.is_available():
            raise RuntimeError("本机固定配置要求 CUDA；没有切换 CPU 或旧分类器")
        if self._model is not None and self._processor is not None:
            return self._model, self._processor
        self._processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        self._model = Qwen3VLForConditionalGeneration.from_pretrained(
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
        return self._model, self._processor

    def unload(self) -> None:
        self._model = None
        self._processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def locate(self, image_rgb: np.ndarray) -> tuple[list[TitleRegion], dict[str, Any]]:
        inputs = None
        generated = None
        try:
            torch.cuda.reset_peak_memory_stats()
            model, processor = self._ensure_loaded()
            # Piggyback fast track classification while Qwen3-VL is already warm (~0.8s, saves ~10s reload later!)
            _maybe_precache_track_route(model, processor, image_rgb)

            image = Image.fromarray(image_rgb)
            image.thumbnail((896, 896), Image.Resampling.LANCZOS)
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image}, {"type": "text", "text": PROMPT},
            ]}]
            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt",
            ).to("cuda")
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=768, do_sample=False)
            raw = processor.batch_decode(
                generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
            try:
                regions = parse_title_regions(raw, image_rgb.shape[1], image_rgb.shape[0])
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{exc}; 模型原文：{raw}") from exc
            global_raw = raw
            global_regions = regions
            # Second image-only pass zooms the title cluster. Small sequel text
            # can disappear at full-poster scale even though the main logo is read.
            h, w = image_rgb.shape[:2]
            left = min(r.bbox_xyxy[0] for r in regions)
            top = min(r.bbox_xyxy[1] for r in regions)
            right = max(r.bbox_xyxy[2] for r in regions)
            bottom = max(r.bbox_xyxy[3] for r in regions)
            px, py = max(16, round((right-left)*0.12)), max(16, round((bottom-top)*0.25))
            left, top, right, bottom = max(0,left-px), max(0,top-py), min(w,right+px), min(h,bottom+py)
            zoom = Image.fromarray(image_rgb[top:bottom, left:right])
            zoom.thumbnail((1008,1008), Image.Resampling.LANCZOS)
            messages = [{"role": "user", "content": [
                {"type": "image", "image": zoom},
                {"type": "text", "text": PROMPT + "\nThis is a zoomed movie-title crop. Carefully check for a SMALL sequel subtitle between or below the large logo lines. Do NOT label taglines (e.g. 'INSPIRED BY TRUE EVENTS', 'THE STORY OF A LIFETIME') or director/studio credits (e.g. 'FROM THE DIRECTOR OF...') as subtitle. Coordinates refer to this crop only."},
            ]}]
            del inputs, generated
            inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                  return_dict=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=768, do_sample=False)
            raw = processor.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)[0]
            try:
                local = parse_title_regions(raw, right-left, bottom-top)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"标题放大核验失败：{exc}; 模型原文：{raw}") from exc
            zoom_regions = [TitleRegion(r.role, r.text, (r.bbox_xyxy[0]+left, r.bbox_xyxy[1]+top,
                       r.bbox_xyxy[2]+left, r.bbox_xyxy[3]+top)) for r in local]
            # A second pass must not silently delete a real subtitle already visible
            # in the global pass, nor duplicate the main title as a subtitle.
            regions = merge_global_and_zoom_regions(global_regions, zoom_regions)
            return regions, {"model_id": MODEL_ID, "revision": MODEL_REVISION,
                             "quantization": "nf4_double_quant_fp16",
                             "global_raw_response": global_raw, "zoom_box_xyxy": [left,top,right,bottom],
                             "raw_response": raw,
                             "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20, 2)}
        finally:
            del inputs, generated
            if not self.keep_loaded:
                self.unload()
