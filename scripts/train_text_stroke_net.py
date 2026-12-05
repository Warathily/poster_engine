"""GPU Training Script for TextStrokeNet (Trained Strictly on 18 Dev Posters).

Generates pixel-exact ground-truth text stroke alpha training pairs by compositing
realistic multi-script movie-poster typography (wide-tracked titles, condensed billing
blocks, colored/white/gold/blue/red/dim-grey strokes, drop shadows, gradient backgrounds,
and colored foreground distractors) onto real background patches sampled EXCLUSIVELY from
the 18-poster Dev split (ZERO leakage from the 12-poster Held-Out Val split!).
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from torch.utils.data import DataLoader, Dataset

from poster_engine.benchmark_layers import build_stratified_split
from poster_engine.dataset import PosterDataset
from poster_engine.io_utils import read_image_rgb, write_json
from poster_engine.layers.text_stroke_net import (
    DEFAULT_TEXT_STROKE_WEIGHTS,
    TextStrokeNet,
    build_crop_features,
)

LATIN_SNIPPETS = [
    "INTERSTELLAR",
    "LIFE OF PI",
    "D A R K",
    "D U N E",
    "G R A V I T Y",
    "THE MATRIX",
    "I N C E P T I O N",
    "J A W S",
    "VERTIGO",
    "STAR WARS",
    "PARASITE",
    "FROM ACADEMY AWARD WINNING DIRECTOR",
    "A NETFLIX ORIGINAL SERIES",
    "IN THEATRES AND IMAX NOVEMBER 7",
    "MATTHEW McCONAUGHEY ANNE HATHAWAY",
    "FOX 2000 PICTURES PRESENTS A PRODUCTION",
    "DIRECTED BY ALFONSO CUARON",
    "ALL EPISODES DECEMBER 1",
    "DON'T LET GO",
    "OCTOBER 22",
    "1 9 1 7",
]

CJK_SNIPPETS = [
    "千と千尋の神隠し",
    "宮崎駿 監督作品",
    "もののけ姫",
    "君の名は。",
    "流浪地球",
    "大年初一",
    "星际穿越",
    "トンネルのむこうは、",
    "不思議の町でした。",
    "製作総指揮 徳間康快",
]


def discover_fonts() -> tuple[list[Path], list[Path]]:
    fonts_dir = Path(r"C:\Windows\Fonts")
    latin_names = [
        "arial.ttf", "arialbd.ttf", "ARIALN.TTF", "ARIALNB.TTF", "ariblk.ttf",
        "AGENCYR.TTF", "AGENCYB.TTF", "BASKVILL.TTF", "BOD_R.TTF", "BOD_B.TTF",
        "BOD_CR.TTF", "BOD_CB.TTF", "bahnschrift.ttf", "BROADW.TTF", "calibri.ttf",
        "calibrib.ttf", "georgia.ttf", "georgiab.ttf", "impact.ttf", "times.ttf",
        "timesbd.ttf", "trebuc.ttf", "verdana.ttf", "verdanab.ttf", "BRUSHSCI.TTF",
    ]
    cjk_names = [
        "msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simkai.ttf", "simsun.ttc",
        "msgothic.ttc", "msmincho.ttc", "YuGothB.ttc", "YuGothM.ttc", "Deng.ttf", "Dengb.ttf",
    ]
    latin = [fonts_dir / n for n in latin_names if (fonts_dir / n).is_file()]
    cjk = [fonts_dir / n for n in cjk_names if (fonts_dir / n).is_file()]
    return latin, cjk


def _pick_contrasting_text_color(bg_crop: np.ndarray, rng: random.Random) -> tuple[int, int, int]:
    mean_l = float(np.mean(cv2.cvtColor(bg_crop, cv2.COLOR_RGB2GRAY)))
    mode = rng.random()
    if mode < 0.35:
        # Pure/off white or dim grey on dark/medium backgrounds
        if mean_l < 155:
            v = rng.randint(95, 255)  # includes low-contrast dim grey like Gravity!
            return (v, v, rng.randint(max(80, v - 15), min(255, v + 10)))
        v = rng.randint(5, 85)
        return (v, v, v)
    if mode < 0.55:
        # Poster blue / gold / crimson / yellow
        palette = [
            (32, 78, 168),   # Life of Pi blue
            (215, 35, 30),   # Netflix / Jaws red
            (210, 175, 95),  # Gold billing / Star Wars
            (130, 105, 65),  # Bronze gold on light boat
            (240, 215, 50),  # Bright poster yellow
            (25, 35, 55),    # Deep navy/charcoal
        ]
        c = rng.choice(palette)
        return tuple(int(np.clip(v + rng.randint(-18, 18), 0, 255)) for v in c)
    # Random high-contrast color
    for _ in range(6):
        c = (rng.randint(10, 250), rng.randint(10, 250), rng.randint(10, 250))
        lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
        if abs(lum - mean_l) > 38:
            return c
    return (245, 245, 245) if mean_l < 128 else (20, 20, 20)


class SyntheticPosterTextDataset(Dataset):
    """Pre-generates realistic poster-text crops ONCE into RAM (float16) so GPU trains at 100% speed."""

    def __init__(
        self,
        bg_images: list[np.ndarray],
        latin_fonts: list[Path],
        cjk_fonts: list[Path],
        num_samples: int,
        crop_h: int = 128,
        crop_w: int = 384,
        seed: int = 42,
    ) -> None:
        self.bg_images = bg_images
        self.latin_fonts = latin_fonts
        self.cjk_fonts = cjk_fonts
        self.num_samples = num_samples
        self.crop_h = crop_h
        self.crop_w = crop_w
        self.base_seed = seed
        self._font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
        self._xs = np.empty((num_samples, 7, crop_h, crop_w), dtype=np.float16)
        self._ys = np.empty((num_samples, 1, crop_h, crop_w), dtype=np.float16)
        t0 = time.perf_counter()
        for i in range(num_samples):
            x_np, y_np = self._generate_one(i)
            self._xs[i] = x_np.astype(np.float16)
            self._ys[i] = y_np.astype(np.float16)
        print(
            f"  Pre-generated {num_samples} samples into RAM in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    def _get_font(self, font_path: Path, size: int) -> ImageFont.ImageFont:
        key = (str(font_path), int(size))
        f = self._font_cache.get(key)
        if f is None:
            try:
                f = ImageFont.truetype(str(font_path), size=int(size))
            except Exception:
                f = ImageFont.load_default()
            self._font_cache[key] = f
        return f

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self._xs[idx].astype(np.float32)),
            torch.from_numpy(self._ys[idx].astype(np.float32)),
        )

    def _generate_one(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        rng = random.Random(self.base_seed + idx * 9973)
        bg_src = self.bg_images[rng.randrange(len(self.bg_images))]
        sh, sw = bg_src.shape[:2]

        # Sample a random scale & crop from real Dev poster
        scale = rng.uniform(0.35, 1.15)
        need_h = max(64, int(self.crop_h / scale))
        need_w = max(128, int(self.crop_w / scale))
        if need_h < sh and need_w < sw:
            y0 = rng.randint(0, sh - need_h)
            x0 = rng.randint(0, sw - need_w)
            patch = bg_src[y0 : y0 + need_h, x0 : x0 + need_w]
        else:
            patch = bg_src
        bg = cv2.resize(patch, (self.crop_w, self.crop_h), interpolation=cv2.INTER_AREA).copy()

        # Occasionally inject a bold colored distractor patch (teaches CNN NOT to copy red sleeves/objects!)
        if rng.random() < 0.35:
            dx0 = rng.randint(0, self.crop_w - 60)
            dy0 = rng.randint(0, self.crop_h - 30)
            dx1 = min(self.crop_w, dx0 + rng.randint(40, 160))
            dy1 = min(self.crop_h, dy0 + rng.randint(30, 100))
            dcol = (rng.randint(20, 235), rng.randint(20, 235), rng.randint(20, 235))
            cv2.ellipse(
                bg,
                ((dx0 + dx1) // 2, (dy0 + dy1) // 2),
                ((dx1 - dx0) // 2, (dy1 - dy0) // 2),
                rng.randint(0, 180),
                0,
                360,
                dcol,
                -1,
            )
            bg = cv2.GaussianBlur(bg, (5, 5), 1.5)

        use_cjk = bool(self.cjk_fonts) and rng.random() < 0.32
        if use_cjk:
            text = rng.choice(CJK_SNIPPETS)
            font_path = rng.choice(self.cjk_fonts)
            font_size = rng.choice([28, 34, 42, 52, 62])
        else:
            text = rng.choice(LATIN_SNIPPETS)
            font_path = rng.choice(self.latin_fonts)
            font_size = rng.choice([18, 24, 32, 42, 54, 64])

        font = self._get_font(font_path, font_size)
        text_color = _pick_contrasting_text_color(bg, rng)
        stroke_layer = Image.new("RGBA", (self.crop_w, self.crop_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(stroke_layer)

        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
        if tw > self.crop_w - 36 or th > self.crop_h - 32:
            ratio = min((self.crop_w - 36) / float(tw), (self.crop_h - 32) / float(th))
            new_sz = max(12, int(font_size * ratio))
            font = self._get_font(font_path, new_sz)
            bbox = draw.textbbox((0, 0), text, font=font)
            tw, th = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])

        tx = rng.randint(16, max(16, self.crop_w - tw - 16))
        ty = rng.randint(14, max(14, self.crop_h - th - 14))

        comp_layer = Image.new("RGBA", (self.crop_w, self.crop_h), (0, 0, 0, 0))
        if rng.random() < 0.35:
            sh_img = Image.new("RGBA", (self.crop_w, self.crop_h), (0, 0, 0, 0))
            sh_draw = ImageDraw.Draw(sh_img)
            sh_draw.text((tx + 2, ty + 2), text, font=font, fill=(0, 0, 0, rng.randint(80, 170)))
            sh_img = sh_img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.8, 2.2)))
            comp_layer = Image.alpha_composite(comp_layer, sh_img)

        stroke_w = rng.choice([0, 0, 0, 1, 2]) if font_size >= 28 else 0
        stroke_fill = (10, 10, 10, 255) if sum(text_color) > 350 else (240, 240, 240, 255)
        alpha_val = rng.randint(205, 255)
        draw.text(
            (tx, ty),
            text,
            font=font,
            fill=(*text_color, alpha_val),
            stroke_width=stroke_w,
            stroke_fill=stroke_fill if stroke_w > 0 else None,
        )
        comp_layer = Image.alpha_composite(comp_layer, stroke_layer)

        gt_arr = np.asarray(stroke_layer, dtype=np.float32)
        gt_alpha = np.clip(gt_arr[:, :, 3] / 255.0, 0.0, 1.0)

        comp_arr = np.asarray(comp_layer, dtype=np.float32)
        ca = comp_arr[:, :, 3:4] / 255.0
        rgb_comp = np.clip(comp_arr[:, :, :3] * ca + bg.astype(np.float32) * (1.0 - ca), 0, 255).astype(np.uint8)
        if rng.random() < 0.30:
            q = rng.randint(68, 92)
            ok, enc = cv2.imencode(".jpg", cv2.cvtColor(rgb_comp, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
            if ok:
                rgb_comp = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

        ys, xs = np.where(gt_alpha > 0.1)
        poly_mask = np.zeros((self.crop_h, self.crop_w), dtype=np.uint8)
        if ys.size > 0:
            px0 = max(0, int(xs.min()) - rng.randint(3, 10))
            py0 = max(0, int(ys.min()) - rng.randint(3, 8))
            px1 = min(self.crop_w - 1, int(xs.max()) + rng.randint(3, 10))
            py1 = min(self.crop_h - 1, int(ys.max()) + rng.randint(3, 8))
            poly_mask[py0 : py1 + 1, px0 : px1 + 1] = 255

        ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
        ring_mask = (cv2.dilate(poly_mask, ring_k) > 0) & (poly_mask == 0)

        feat = build_crop_features(rgb_comp, poly_mask, ring_mask)
        return feat, gt_alpha[None, :, :].astype(np.float32)


def _loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1e-5
    dice = 1.0 - (2.0 * inter / denom).mean()

    # Gradient/edge L1 loss keeps letterforms razor-sharp
    gx_p = probs[:, :, :, 1:] - probs[:, :, :, :-1]
    gx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    gy_p = probs[:, :, 1:, :] - probs[:, :, :-1, :]
    gy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    edge = F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t)
    return 0.45 * bce + 0.35 * dice + 0.20 * edge


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training TextStrokeNet on device: {device}", flush=True)

    ds = PosterDataset()
    splits = build_stratified_split(ds)
    dev_posters = splits["dev"]
    print(f"Using strictly {len(dev_posters)} Dev posters for background crops (0 Val leakage).", flush=True)

    bg_images = [read_image_rgb(p.path) for p in dev_posters]
    latin_fonts, cjk_fonts = discover_fonts()
    print(f"Discovered {len(latin_fonts)} Latin fonts + {len(cjk_fonts)} CJK fonts.", flush=True)

    # Split Dev background images 15 train / 3 internal synthetic-val for clean early selection
    train_bgs = bg_images[:15]
    synth_val_bgs = bg_images[15:]

    train_ds = SyntheticPosterTextDataset(train_bgs, latin_fonts, cjk_fonts, num_samples=1800, seed=1001)
    val_ds = SyntheticPosterTextDataset(synth_val_bgs, latin_fonts, cjk_fonts, num_samples=320, seed=9001)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    model = TextStrokeNet(in_ch=7, base=24).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"TextStrokeNet parameters: {n_params:,}", flush=True)

    epochs = 30
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_dice = 0.0
    history = []
    out_weights = DEFAULT_TEXT_STROKE_WEIGHTS
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(x)
                loss = _loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_loss += float(loss.item()) * x.size(0)
        sched.step()
        tr_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        val_mae = 0.0
        with torch.inference_mode():
            for x, y in val_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    logits = model(x)
                    loss = _loss_fn(logits, y)
                probs = torch.sigmoid(logits).float()
                inter = (probs * y).sum(dim=(1, 2, 3))
                denom = probs.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3)) + 1e-5
                dice = (2.0 * inter / denom).mean()
                mae = (probs - y).abs().mean()
                val_loss += float(loss.item()) * x.size(0)
                val_dice += float(dice.item()) * x.size(0)
                val_mae += float(mae.item()) * x.size(0)
        val_loss /= len(val_ds)
        val_dice /= len(val_ds)
        val_mae /= len(val_ds)

        rec = {
            "epoch": ep,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_dice": round(val_dice, 5),
            "val_alpha_mae": round(val_mae, 5),
        }
        history.append(rec)
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(
                {
                    "model_name": "TextStrokeNet",
                    "base": 24,
                    "best_val_dice": round(best_dice, 5),
                    "epoch": ep,
                    "dev_posters": [p.asset_id for p in dev_posters],
                    "state_dict": model.state_dict(),
                },
                out_weights,
            )
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"Epoch {ep:02d}/{epochs} | tr_loss={tr_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_dice={val_dice:.4f} | val_mae={val_mae:.4f} | best_dice={best_dice:.4f}",
                flush=True,
            )

    elapsed = round(time.perf_counter() - t_start, 2)
    summary = {
        "device": str(device),
        "params": n_params,
        "epochs": epochs,
        "train_time_sec": elapsed,
        "best_val_dice": round(best_dice, 5),
        "weights_path": str(out_weights),
        "dev_posters_used": [p.asset_id for p in dev_posters],
        "history": history,
    }
    write_json(out_weights.with_suffix(".metrics.json"), summary)
    print(f"Training finished in {elapsed}s! Best synthetic val Dice: {best_dice:.4f} -> {out_weights}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
