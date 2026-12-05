"""Phase 3: Qwen-Image-Layered Official-Contract Adapter with Hardware Feasibility Guard.

Based on official HuggingFace repository `Qwen/Qwen-Image-Layered` (`model_index.json`):
  - Pipeline class: `diffusers.QwenImageLayeredPipeline`
  - Architecture: `QwenImageTransformer2DModel` + `AutoencoderKLQwenImage` + `Qwen2_5_VLForConditionalGeneration`
  - Hardware requirement:
      * BF16 weights: ~15+ GB VRAM (requires 16-24 GB GPU)
      * FP8 / 4-bit quantized: ~8-12 GB VRAM (requires >= 10-12 GB GPU)
  - On the current machine (NVIDIA RTX 3060 Laptop GPU, 6144 MiB total VRAM), native execution
    exceeds available VRAM. This adapter inspects actual GPU VRAM & installed `diffusers` version
    and honestly reports `skipped_insufficient_vram` or `skipped_missing_dependency` — never
    faking success or returning fabricated layers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch

from poster_engine.layers.seethrough_backend import MultiLayerStack, ParallaxLayer

MIN_VRAM_GB_BF16 = 16.0
MIN_VRAM_GB_QUANTIZED = 10.0


@dataclass
class QwenHardwareReport:
    available: bool
    status: str
    reason: str
    gpu_name: str
    total_vram_gb: float
    free_vram_gb: float
    diffusers_has_pipeline: bool
    model_id: str = "Qwen/Qwen-Image-Layered"

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "status": self.status,
            "reason": self.reason,
            "gpu_name": self.gpu_name,
            "total_vram_gb": round(self.total_vram_gb, 2),
            "free_vram_gb": round(self.free_vram_gb, 2),
            "diffusers_has_pipeline": self.diffusers_has_pipeline,
            "model_id": self.model_id,
            "required_vram_gb_bf16": MIN_VRAM_GB_BF16,
            "required_vram_gb_quantized": MIN_VRAM_GB_QUANTIZED,
        }


class QwenImageLayeredAdapter:
    """Hardware-guarded adapter for Qwen/Qwen-Image-Layered end-to-end RGBA decomposition."""

    def __init__(self, model_id: str = "Qwen/Qwen-Image-Layered") -> None:
        self.model_id = model_id
        self._pipe: Any = None

    def check_hardware_support(self) -> QwenHardwareReport:
        has_cuda = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if has_cuda else "CPU-only"
        total_gb = 0.0
        free_gb = 0.0
        if has_cuda:
            free_b, total_b = torch.cuda.mem_get_info(0)
            total_gb = total_b / (1024.0 ** 3)
            free_gb = free_b / (1024.0 ** 3)

        has_pipe = False
        try:
            import diffusers  # type: ignore

            has_pipe = hasattr(diffusers, "QwenImageLayeredPipeline")
        except Exception:
            has_pipe = False

        if not has_cuda:
            return QwenHardwareReport(
                available=False,
                status="skipped_no_cuda",
                reason="Qwen-Image-Layered requires CUDA GPU (>= 10 GB VRAM quantized / >= 16 GB BF16).",
                gpu_name=gpu_name,
                total_vram_gb=total_gb,
                free_vram_gb=free_gb,
                diffusers_has_pipeline=has_pipe,
                model_id=self.model_id,
            )

        if total_gb < MIN_VRAM_GB_QUANTIZED:
            return QwenHardwareReport(
                available=False,
                status="skipped_insufficient_vram",
                reason=(
                    f"Detected {gpu_name} with {total_gb:.2f} GB total VRAM ({free_gb:.2f} GB free); "
                    f"Qwen-Image-Layered requires >= {MIN_VRAM_GB_QUANTIZED:.0f} GB (FP8/4-bit) "
                    f"or >= {MIN_VRAM_GB_BF16:.0f} GB (BF16)."
                ),
                gpu_name=gpu_name,
                total_vram_gb=total_gb,
                free_vram_gb=free_gb,
                diffusers_has_pipeline=has_pipe,
                model_id=self.model_id,
            )

        if not has_pipe:
            return QwenHardwareReport(
                available=False,
                status="skipped_missing_dependency",
                reason="Installed diffusers does not expose `QwenImageLayeredPipeline` (requires diffusers>=0.36+).",
                gpu_name=gpu_name,
                total_vram_gb=total_gb,
                free_vram_gb=free_gb,
                diffusers_has_pipeline=has_pipe,
                model_id=self.model_id,
            )

        return QwenHardwareReport(
            available=True,
            status="ready",
            reason="Hardware and diffusers dependency satisfied.",
            gpu_name=gpu_name,
            total_vram_gb=total_gb,
            free_vram_gb=free_gb,
            diffusers_has_pipeline=has_pipe,
            model_id=self.model_id,
        )

    def decompose(
        self,
        image_rgb: np.ndarray,
        *,
        num_layers: int = 4,
        num_inference_steps: int = 28,
        source_path: str = "",
    ) -> tuple[Optional[MultiLayerStack], QwenHardwareReport]:
        """Run Qwen-Image-Layered if hardware permits; otherwise return (None, honest hardware report)."""
        report = self.check_hardware_support()
        if not report.available:
            return None, report

        from PIL import Image
        from diffusers import QwenImageLayeredPipeline  # type: ignore

        if self._pipe is None:
            self._pipe = QwenImageLayeredPipeline.from_pretrained(
                self.model_id, torch_dtype=torch.bfloat16
            )
            self._pipe.enable_model_cpu_offload()

        pil_img = Image.fromarray(image_rgb, mode="RGB").convert("RGBA")
        out = self._pipe(
            image=pil_img,
            layers=int(num_layers),
            num_inference_steps=int(num_inference_steps),
        )
        raw_layers = out.images[0] if isinstance(out.images[0], list) else out.images

        h, w = image_rgb.shape[:2]
        parallax_layers: list[ParallaxLayer] = []
        n = max(1, len(raw_layers))
        for idx, pil_l in enumerate(raw_layers):
            rgba = np.asarray(pil_l.convert("RGBA").resize((w, h), Image.BILINEAR), dtype=np.uint8)
            z = round(0.15 + 0.78 * (idx / max(1, n - 1)), 4)
            parallax_layers.append(
                ParallaxLayer(
                    name=f"qwen_layer_{idx:02d}",
                    rgba=rgba,
                    closeness=z,
                    is_background=(idx == 0),
                    is_rigid=True,
                    depth_map_01=None,
                    metadata={"source_model": self.model_id},
                )
            )

        stack = MultiLayerStack(
            canvas_width=w,
            canvas_height=h,
            layers=parallax_layers,
            source_type="qwen_image_layered",
            source_path=source_path,
            metadata={"qwen_hardware": report.to_dict()},
        )
        return stack, report
