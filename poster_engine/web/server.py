"""FastAPI backend for the minimalist Poster Card Studio frontend.

Responsibilities:
  - `GET /api/health`: system & CUDA readiness check
  - `GET /api/settings`, `PUT /api/settings`, `POST /api/settings/reset`: persistent user settings
  - `POST /api/jobs`: accept a single uploaded poster image and enqueue unified parsing
  - `GET /api/jobs/{job_id}`: live job status, human-friendly progress, and result metadata
  - `GET /api/jobs/{job_id}/preview`: serve generated composite / clean scene / parallax preview
  - `GET /api/jobs/{job_id}/download`: download the validated Protocol v2.1.0 `.zip` Card Bundle
  - Serves built React/Tailwind static assets from `frontend/dist/` at `/` (SPA fallback)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Literal, Optional
from urllib.parse import quote
import uuid
import zipfile

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from poster_engine.card_pipeline import UnifiedCardConfig, UnifiedCardPipeline
from poster_engine.config import default_outputs_root
from poster_engine.diagnostics import generate_bundle_diagnostics

ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

TRACK_LABELS_ZH = {
    "live_action": "真人影视",
    "anime": "动画番剧",
    "graphic_flat": "平面图形",
}


class StudioSettings(BaseModel):
    """User-configurable settings managed exclusively from the Settings page."""

    # Basic parsing
    requested_track: Literal["auto", "live_action", "anime", "graphic_flat"] = "auto"
    router_backend: Literal["auto", "heuristic", "qwen3_vl", "deepseek"] = "auto"
    removal_scope: Literal["all_text", "title_only"] = "all_text"
    reuse_caches: bool = True

    # Layering & visual polish
    live_scene_mode: Literal["auto", "character", "scenic"] = "auto"
    live_scenic_layers: int = Field(default=3, ge=1, le=4)
    anime_backdrop_style: Literal["auto", "graphic_flat", "cel_multiplane", "painterly_scenic"] = "auto"
    anime_max_char_planes: int = Field(default=2, ge=1, le=2)
    graphic_enable_emblem_cutout: bool = True
    enable_bokeh: bool = False
    bokeh_intensity: float = Field(default=0.45, ge=0.0, le=1.0)
    title_shadow_mode: Literal["auto", "on", "off"] = "auto"

    # Hardware & optional cloud assist (defaults to verified best GPU config)
    device: Literal["auto", "cuda", "cpu"] = "cuda"
    max_working_side: int = Field(default=2048, ge=0, le=8192)
    depth_model: Literal["da3_small", "da2_small"] = "da3_small"
    inpaint_backend: Literal["lama", "opencv_fast"] = "lama"
    title_audit_mode: Literal["off", "cost_saver", "per_image"] = "cost_saver"
    subject_vision_assist: Literal["off", "cost_saver", "per_image"] = "off"
    include_diagnostics: bool = False

    def to_pipeline_config(self) -> UnifiedCardConfig:
        shadow_opt = None if self.title_shadow_mode == "auto" else (self.title_shadow_mode == "on")
        return UnifiedCardConfig(
            requested_track=self.requested_track,
            router_backend=self.router_backend,
            removal_scope=self.removal_scope,
            reuse_caches=self.reuse_caches,
            live_scene_mode=self.live_scene_mode,
            live_scenic_layers=self.live_scenic_layers,
            anime_backdrop_style=self.anime_backdrop_style,
            anime_max_char_planes=self.anime_max_char_planes,
            graphic_enable_emblem_cutout=self.graphic_enable_emblem_cutout,
            device=self.device,
            max_working_side=self.max_working_side,
            depth_model=self.depth_model,
            inpaint_backend=self.inpaint_backend,
            enable_bokeh=self.enable_bokeh,
            bokeh_intensity=self.bokeh_intensity,
            enable_title_shadow=shadow_opt,
            title_audit_mode=self.title_audit_mode,
            subject_vision_assist=self.subject_vision_assist,
            include_diagnostics=self.include_diagnostics,
            export_zip=True,
            validate_export=True,
        )


@dataclass
class StudioJobState:
    job_id: str
    filename: str
    upload_path: Path
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    stage_label: str = "排队等待处理…"
    created_at: float = 0.0
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    error: Optional[str] = None
    asset_id: Optional[str] = None
    track: Optional[str] = None
    layer_count: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None
    bundle_dir: Optional[Path] = None
    zip_path: Optional[Path] = None
    zip_size_bytes: Optional[int] = None
    bundle_valid: Optional[bool] = None
    bundle_profile: str = "production"
    diagnostics_dir: Optional[Path] = None
    has_diagnostics: bool = False
    has_foil_mask: bool = False
    has_rim_mask: bool = False
    layers_summary: list[dict[str, Any]] = None  # type: ignore[assignment]
    recommended_max_shift_ratio: float = 0.009
    recommended_focus_depth: float = 0.50

    def __post_init__(self) -> None:
        if self.layers_summary is None:
            self.layers_summary = []

    def to_public_dict(self) -> dict[str, Any]:
        now = time.time()
        if self.finished_at is not None and self.started_at is not None:
            elapsed = max(0.0, self.finished_at - self.started_at)
        elif self.started_at is not None:
            elapsed = max(0.0, now - self.started_at)
        else:
            elapsed = 0.0

        data: dict[str, Any] = {
            "job_id": self.job_id,
            "filename": self.filename,
            "status": self.status,
            "stage_label": self.stage_label,
            "elapsed_s": round(elapsed, 1),
            "error": self.error,
        }
        if self.status == "completed":
            data.update(
                {
                    "asset_id": self.asset_id,
                    "track": self.track,
                    "track_label_zh": TRACK_LABELS_ZH.get(self.track or "", self.track or "智能分层"),
                    "layer_count": self.layer_count,
                    "width": self.width,
                    "height": self.height,
                    "zip_size_bytes": self.zip_size_bytes,
                    "bundle_valid": self.bundle_valid,
                    "bundle_profile": self.bundle_profile,
                    "has_diagnostics": self.has_diagnostics,
                    "has_foil_mask": self.has_foil_mask,
                    "has_rim_mask": self.has_rim_mask,
                    "recommended_max_shift_ratio": self.recommended_max_shift_ratio,
                    "recommended_focus_depth": self.recommended_focus_depth,
                    "layers": self.layers_summary,
                    "preview_url": f"/api/jobs/{self.job_id}/preview",
                    "parallax_preview_url": f"/api/jobs/{self.job_id}/preview?kind=parallax_grid",
                    "dof_preview_url": f"/api/jobs/{self.job_id}/preview?kind=dof_bokeh",
                    "sheet_preview_url": f"/api/jobs/{self.job_id}/preview?kind=layers_contact_sheet",
                    "clean_preview_url": f"/api/jobs/{self.job_id}/preview?kind=clean_scene",
                    "download_url": f"/api/jobs/{self.job_id}/download",
                }
            )
        return data


@dataclass
class StudioBatchState:
    batch_id: str
    job_ids: list[str]
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    stage_label: str = "排队等待批量处理…"
    completed_count: int = 0
    total_count: int = 0
    created_at: float = 0.0
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    batch_zip_path: Optional[Path] = None
    batch_zip_size_bytes: Optional[int] = None
    error: Optional[str] = None


def _sanitize_stem(filename: str) -> str:
    stem = Path(filename).stem.strip()
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", stem)
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._")
    return (cleaned[:64] or "poster")


class SettingsStore:
    """Thread-safe JSON persistence for StudioSettings."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def load(self) -> StudioSettings:
        with self._lock:
            if not self.path.is_file():
                return StudioSettings()
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                return StudioSettings.model_validate(raw)
            except Exception:
                return StudioSettings()

    def save(self, settings: StudioSettings) -> StudioSettings:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(settings.model_dump(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return settings

    def reset(self) -> StudioSettings:
        return self.save(StudioSettings())


class StudioJobManager:
    """Serialized single-GPU background job queue for safe 6 GB VRAM execution."""

    def __init__(
        self,
        outputs_root: Path,
        pipeline_factory: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.outputs_root = Path(outputs_root)
        self.uploads_dir = self.outputs_root / "studio_uploads"
        self.bundles_dir = self.outputs_root / "studio_bundles"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.bundles_dir.mkdir(parents=True, exist_ok=True)

        self._pipeline_factory = pipeline_factory or (lambda dev: UnifiedCardPipeline(device=dev))
        self._jobs: dict[str, StudioJobState] = {}
        self._batches: dict[str, StudioBatchState] = {}
        self._jobs_lock = threading.Lock()
        self._gpu_lock = threading.Lock()

    def _populate_completed_job(self, job: StudioJobState, res: Any) -> None:
        job.asset_id = res.asset_id
        job.track = res.route.selected_track
        job.layer_count = len(res.layer_stack.layers)
        job.width = int(res.manifest["source"]["width"])
        job.height = int(res.manifest["source"]["height"])
        job.bundle_dir = res.bundle_dir
        job.zip_path = res.zip_path
        job.zip_size_bytes = (
            int(res.zip_path.stat().st_size)
            if (res.zip_path is not None and res.zip_path.is_file())
            else 0
        )
        job.bundle_valid = bool(res.bundle_valid)
        job.bundle_profile = str(res.manifest.get("bundle_profile", "full"))
        preview_map = res.manifest.get("preview") or {}
        job.has_diagnostics = bool(preview_map.get("parallax_grid"))
        masks = res.manifest.get("masks") or {}
        job.has_foil_mask = bool(masks.get("title_foil_mask"))
        job.has_rim_mask = bool(masks.get("subject_rim_mask"))
        defaults = res.manifest.get("card_render_defaults") or {}
        job.recommended_max_shift_ratio = float(defaults.get("recommended_max_shift_ratio", 0.009))
        job.recommended_focus_depth = float(defaults.get("recommended_focus_depth", 0.50))
        job.layers_summary = [
            {
                "index": int(ly["index"]),
                "name": str(ly["name"]),
                "role": str(ly.get("role", "subject")),
                "closeness": float(ly["closeness"]),
                "is_background": bool(ly.get("is_background", False)),
                "is_rigid": bool(ly.get("is_rigid", True)),
                "allow_depth_warp": bool(ly.get("allow_depth_warp", False)),
                "url": f"/api/jobs/{job.job_id}/asset/{ly['rgba_file']}",
            }
            for ly in (res.manifest.get("layers") or [])
        ]
        job.stage_label = "闪卡资源包已生成，可互动预览或下载"
        job.status = "completed"
        job.finished_at = time.time()

    def submit_batch(
        self,
        files_payload: list[tuple[str, bytes]],
        settings: StudioSettings,
    ) -> StudioBatchState:
        if not files_payload:
            raise ValueError("请至少选择一张海报图片")
        batch_id = uuid.uuid4().hex[:12]
        jobs: list[StudioJobState] = []
        targets: list[tuple[Path, Path]] = []

        for filename, raw_bytes in files_payload:
            ext = Path(filename).suffix.lower()
            if ext not in ALLOWED_IMAGE_SUFFIXES:
                ext = ".png"
            job_id = uuid.uuid4().hex[:12]
            safe_stem = _sanitize_stem(filename)
            upload_path = self.uploads_dir / f"{job_id}_{safe_stem}{ext}"
            upload_path.write_bytes(raw_bytes)
            try:
                with Image.open(upload_path) as im:
                    im.verify()
            except Exception as exc:
                upload_path.unlink(missing_ok=True)
                raise ValueError(f"文件 {filename} 不是有效图片（{exc}）") from exc
            job = StudioJobState(
                job_id=job_id,
                filename=filename,
                upload_path=upload_path,
                status="queued",
                stage_label="等待批量处理…",
                created_at=time.time(),
            )
            jobs.append(job)
            targets.append((upload_path, self.bundles_dir / f"{safe_stem}_{job_id}"))

        batch = StudioBatchState(
            batch_id=batch_id,
            job_ids=[j.job_id for j in jobs],
            status="queued",
            stage_label=f"已接收 {len(jobs)} 张海报，准备阶段批处理…",
            total_count=len(jobs),
            created_at=time.time(),
        )
        with self._jobs_lock:
            for j in jobs:
                self._jobs[j.job_id] = j
            self._batches[batch_id] = batch

        cfg = settings.to_pipeline_config()
        worker = threading.Thread(
            target=self._run_batch_worker,
            args=(batch, jobs, targets, cfg),
            daemon=True,
        )
        worker.start()
        return batch

    def get_batch(self, batch_id: str) -> Optional[StudioBatchState]:
        with self._jobs_lock:
            return self._batches.get(batch_id)

    def batch_to_public_dict(self, batch: StudioBatchState) -> dict[str, Any]:
        now = time.time()
        if batch.finished_at is not None and batch.started_at is not None:
            elapsed = max(0.0, batch.finished_at - batch.started_at)
        elif batch.started_at is not None:
            elapsed = max(0.0, now - batch.started_at)
        else:
            elapsed = 0.0
        with self._jobs_lock:
            items = [self._jobs[jid].to_public_dict() for jid in batch.job_ids if jid in self._jobs]
        data: dict[str, Any] = {
            "batch_id": batch.batch_id,
            "status": batch.status,
            "stage_label": batch.stage_label,
            "completed_count": batch.completed_count,
            "total_count": batch.total_count,
            "elapsed_s": round(elapsed, 1),
            "error": batch.error,
            "items": items,
        }
        if batch.status == "completed" and batch.batch_zip_path and batch.batch_zip_path.is_file():
            data["download_url"] = f"/api/batches/{batch.batch_id}/download"
            data["zip_size_bytes"] = batch.batch_zip_size_bytes
        return data

    def _run_batch_worker(
        self,
        batch: StudioBatchState,
        jobs: list[StudioJobState],
        targets: list[tuple[Path, Path]],
        cfg: UnifiedCardConfig,
    ) -> None:
        with self._gpu_lock:
            batch.status = "running"
            batch.started_at = time.time()
            for j in jobs:
                j.status = "running"
                j.started_at = batch.started_at
            try:
                pipeline = self._pipeline_factory(cfg.device)

                def _on_prog(stage: str, done: int, total: int, label: Optional[str]) -> None:
                    batch.stage_label = f"{stage}{f' · {label}' if label else ''}"
                    if stage == "分层合成与资源包打包":
                        batch.completed_count = done

                if hasattr(pipeline, "run_batch"):
                    results = pipeline.run_batch(targets, cfg=cfg, on_progress=_on_prog)
                else:
                    results = []
                    for idx, (src_p, out_d) in enumerate(targets, start=1):
                        _on_prog("分层合成与资源包打包", idx - 1, len(targets), src_p.stem)
                        try:
                            r = pipeline.run(src_p, cfg=cfg, output_dir=out_d)
                            results.append({"ok": True, "result": r, "error": None})
                        except Exception as exc:
                            results.append({"ok": False, "result": None, "error": str(exc)})
                        _on_prog("分层合成与资源包打包", idx, len(targets), src_p.stem)

                completed = 0
                for j, item in zip(jobs, results):
                    if item.get("ok") and item.get("result") is not None:
                        self._populate_completed_job(j, item["result"])
                        completed += 1
                    else:
                        j.status = "failed"
                        j.error = str(item.get("error") or "处理失败")
                        j.stage_label = "处理失败"
                        j.finished_at = time.time()

                batch.completed_count = completed
                # Pack all individual completed card zips into ONE fast ZIP_STORED archive
                batch_zip = self.bundles_dir / f"card_batch_{batch.batch_id}.zip"
                with zipfile.ZipFile(batch_zip, "w", compression=zipfile.ZIP_STORED) as zf:
                    for idx, j in enumerate(jobs, start=1):
                        if j.status == "completed" and j.zip_path and j.zip_path.is_file():
                            arcname = f"{idx:02d}_{_sanitize_stem(j.filename)}_card_bundle.zip"
                            zf.write(j.zip_path, arcname=arcname, compress_type=zipfile.ZIP_STORED)
                batch.batch_zip_path = batch_zip
                batch.batch_zip_size_bytes = int(batch_zip.stat().st_size) if batch_zip.is_file() else 0
                batch.stage_label = f"批量生成完毕（成功 {completed}/{len(jobs)} 张）"
                batch.status = "completed"
                batch.finished_at = time.time()
            except Exception as exc:
                batch.status = "failed"
                batch.error = str(exc) or type(exc).__name__
                batch.stage_label = "批量处理失败"
                batch.finished_at = time.time()
                for j in jobs:
                    if j.status in ("queued", "running"):
                        j.status = "failed"
                        j.error = batch.error
                        j.finished_at = batch.finished_at

    def submit(self, filename: str, raw_bytes: bytes, settings: StudioSettings) -> StudioJobState:
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_IMAGE_SUFFIXES:
            ext = ".png"
        job_id = uuid.uuid4().hex[:12]
        safe_stem = _sanitize_stem(filename)
        upload_path = self.uploads_dir / f"{job_id}_{safe_stem}{ext}"
        upload_path.write_bytes(raw_bytes)

        # Verify image decodability immediately before enqueuing
        try:
            with Image.open(upload_path) as im:
                im.verify()
        except Exception as exc:
            upload_path.unlink(missing_ok=True)
            raise ValueError(f"无法读取该图片文件，请上传有效的 JPG / PNG / WebP 海报（{exc}）") from exc

        job = StudioJobState(
            job_id=job_id,
            filename=filename,
            upload_path=upload_path,
            status="queued",
            stage_label="已接收海报，等待开始解析…",
            created_at=time.time(),
        )
        with self._jobs_lock:
            self._jobs[job_id] = job

        cfg = settings.to_pipeline_config()
        out_dir = self.bundles_dir / f"{safe_stem}_{job_id}"
        worker = threading.Thread(
            target=self._run_worker,
            args=(job, cfg, out_dir),
            daemon=True,
        )
        worker.start()
        return job

    def get(self, job_id: str) -> Optional[StudioJobState]:
        with self._jobs_lock:
            return self._jobs.get(job_id)

    def _run_worker(self, job: StudioJobState, cfg: UnifiedCardConfig, out_dir: Path) -> None:
        with self._gpu_lock:
            job.status = "running"
            job.started_at = time.time()
            job.stage_label = "正在自动解析海报文字、背景与立体分层，请稍候…"
            try:
                pipeline = self._pipeline_factory(cfg.device)
                res = pipeline.run(job.upload_path, cfg=cfg, output_dir=out_dir)
                self._populate_completed_job(job, res)
            except Exception as exc:
                job.status = "failed"
                job.error = str(exc) or type(exc).__name__
                job.stage_label = "处理未能完成，请重试或检查设置"
                job.finished_at = time.time()


def create_studio_app(
    *,
    outputs_root: Optional[Path] = None,
    frontend_dist: Optional[Path] = None,
    pipeline_factory: Optional[Callable[[str], Any]] = None,
) -> FastAPI:
    """Create the FastAPI app serving both the REST API and the built React frontend."""
    out_root = Path(outputs_root) if outputs_root is not None else default_outputs_root()
    repo_root = Path(__file__).resolve().parent.parent.parent
    dist_dir = Path(frontend_dist) if frontend_dist is not None else (repo_root / "frontend" / "dist")

    settings_store = SettingsStore(out_root / "studio_settings.json")
    job_manager = StudioJobManager(out_root, pipeline_factory=pipeline_factory)

    app = FastAPI(title="Poster Card Studio API", version="2.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:7868",
            "http://localhost:7868",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        cuda_ok = False
        gpu_name: Optional[str] = None
        try:
            import torch

            cuda_ok = bool(torch.cuda.is_available())
            if cuda_ok:
                gpu_name = str(torch.cuda.get_device_name(0))
        except Exception:
            cuda_ok = False
        return {
            "status": "ok",
            "protocol_version": "2.1.0",
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
        }

    @app.get("/api/settings")
    def api_get_settings() -> dict[str, Any]:
        return settings_store.load().model_dump()

    @app.put("/api/settings")
    def api_put_settings(payload: StudioSettings) -> dict[str, Any]:
        saved = settings_store.save(payload)
        return saved.model_dump()

    @app.post("/api/settings/reset")
    def api_reset_settings() -> dict[str, Any]:
        return settings_store.reset().model_dump()

    @app.post("/api/jobs")
    async def api_create_job(file: UploadFile = File(...)) -> JSONResponse:
        if not file.filename:
            raise HTTPException(status_code=400, detail="请先选择要上传的海报图片")
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="上传的文件为空")
        if len(raw) > 50 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="单张图片不能超过 50 MB")
        current_settings = settings_store.load()
        try:
            job = job_manager.submit(file.filename, raw, current_settings)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(status_code=202, content=job.to_public_dict())

    @app.post("/api/batches")
    async def api_create_batch(files: list[UploadFile] = File(...)) -> JSONResponse:
        if not files:
            raise HTTPException(status_code=400, detail="请至少选择一张海报图片")
        if len(files) > 100:
            raise HTTPException(status_code=400, detail="单次批量最多支持 100 张海报")
        payload: list[tuple[str, bytes]] = []
        for f in files:
            raw = await f.read()
            if not raw:
                continue
            if len(raw) > 50 * 1024 * 1024:
                raise HTTPException(status_code=413, detail=f"文件 {f.filename} 超过 50 MB 限制")
            payload.append((f.filename or "poster.png", raw))
        if not payload:
            raise HTTPException(status_code=400, detail="未读取到有效图片文件")
        current_settings = settings_store.load()
        try:
            batch = job_manager.submit_batch(payload, current_settings)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(status_code=202, content=job_manager.batch_to_public_dict(batch))

    @app.get("/api/batches/{batch_id}")
    def api_get_batch(batch_id: str) -> dict[str, Any]:
        batch = job_manager.get_batch(batch_id)
        if batch is None:
            raise HTTPException(status_code=404, detail="未找到对应批量任务")
        return job_manager.batch_to_public_dict(batch)

    @app.get("/api/batches/{batch_id}/download")
    def api_batch_download(batch_id: str) -> FileResponse:
        batch = job_manager.get_batch(batch_id)
        if batch is None or batch.status != "completed" or batch.batch_zip_path is None or not batch.batch_zip_path.is_file():
            raise HTTPException(status_code=404, detail="批量资源包尚未就绪")
        dl_name = f"poster_cards_batch_{batch.batch_id}.zip"
        return FileResponse(
            batch.batch_zip_path,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{dl_name}"'},
        )

    @app.get("/api/jobs/{job_id}")
    def api_get_job(job_id: str) -> dict[str, Any]:
        job = job_manager.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="未找到对应处理任务")
        return job.to_public_dict()

    @app.post("/api/jobs/{job_id}/diagnostics")
    def api_job_generate_diagnostics(job_id: str) -> dict[str, Any]:
        """On-demand QA diagnostic preview generator (runs standalone without bloating the production ZIP)."""
        job = job_manager.get(job_id)
        if job is None or job.status != "completed" or job.bundle_dir is None:
            raise HTTPException(status_code=404, detail="任务尚未完成，无法生成质检图")
        diag_dir = job.bundle_dir.parent / f"{job.bundle_dir.name}_diagnostics"
        report = generate_bundle_diagnostics(job.bundle_dir, output_dir=diag_dir)
        job.diagnostics_dir = diag_dir
        job.has_diagnostics = True
        return {
            "job": job.to_public_dict(),
            "diagnostics": report,
        }

    @app.get("/api/jobs/{job_id}/preview")
    def api_job_preview(
        job_id: str,
        kind: Literal[
            "card_composite",
            "parallax_grid",
            "clean_scene",
            "dof_bokeh",
            "layers_contact_sheet",
            "depth_vis",
        ] = Query("card_composite"),
    ) -> FileResponse:
        job = job_manager.get(job_id)
        if job is None or job.status != "completed" or job.bundle_dir is None:
            raise HTTPException(status_code=404, detail="预览尚未就绪")
        rel_map = {
            "card_composite": "preview/card_composite.png",
            "parallax_grid": "preview/parallax_grid.png",
            "clean_scene": "scene/clean_scene.png",
            "dof_bokeh": "preview/dof_bokeh.png",
            "layers_contact_sheet": "preview/layers_contact_sheet.png",
            "depth_vis": "scene/depth_vis.png",
        }
        diag_map = {
            "card_composite": "card_composite.png",
            "parallax_grid": "parallax_grid.png",
            "dof_bokeh": "dof_bokeh.png",
            "layers_contact_sheet": "layers_contact_sheet.png",
            "depth_vis": "depth_vis.png",
        }
        candidates: list[Path] = [job.bundle_dir / rel_map[kind]]
        if job.diagnostics_dir is not None and kind in diag_map:
            candidates.append(job.diagnostics_dir / diag_map[kind])
        # In compact production mode, layers/00_bg_scene.png serves as the clean background preview
        if kind == "clean_scene" and job.layers_summary:
            bg_rel = job.layers_summary[0].get("url", "").split("/asset/")[-1]
            if bg_rel:
                candidates.append(job.bundle_dir / bg_rel)
        for target in candidates:
            if target.is_file():
                return FileResponse(target, media_type="image/png")
        raise HTTPException(status_code=404, detail="预览图片尚未生成，可在测试质检标签页按需生成")

    @app.get("/api/jobs/{job_id}/asset/{rel_path:path}")
    def api_job_asset(job_id: str, rel_path: str) -> FileResponse:
        job = job_manager.get(job_id)
        if job is None or job.status != "completed" or job.bundle_dir is None:
            raise HTTPException(status_code=404, detail="资源尚未就绪")
        bundle_root = job.bundle_dir.resolve()
        target = (bundle_root / rel_path).resolve()
        if not str(target).startswith(str(bundle_root)) or not target.is_file():
            raise HTTPException(status_code=404, detail="请求的分层文件不存在")
        suffix = target.suffix.lower()
        media = "image/png" if suffix == ".png" else ("application/json" if suffix == ".json" else "application/octet-stream")
        return FileResponse(target, media_type=media)

    @app.get("/api/jobs/{job_id}/download")
    def api_job_download(job_id: str) -> FileResponse:
        job = job_manager.get(job_id)
        if job is None or job.status != "completed" or job.zip_path is None or not job.zip_path.is_file():
            raise HTTPException(status_code=404, detail="资源包尚未生成或已失效")
        download_name = f"{_sanitize_stem(job.filename)}_card_bundle.zip"
        ascii_fallback = re.sub(r"[^A-Za-z0-9_.-]+", "_", download_name) or "card_bundle.zip"
        headers = {
            "Content-Disposition": (
                f'attachment; filename="{ascii_fallback}"; '
                f"filename*=UTF-8''{quote(download_name)}"
            )
        }
        return FileResponse(job.zip_path, media_type="application/zip", headers=headers)

    # Serve built Vite production assets at `/`
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="studio-assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        if dist_dir.is_dir():
            cand = (dist_dir / full_path).resolve()
            if full_path and cand.is_file() and str(cand).startswith(str(dist_dir.resolve())):
                return FileResponse(cand)
            index_html = dist_dir / "index.html"
            if index_html.is_file():
                return FileResponse(index_html)
        return JSONResponse(
            status_code=503,
            content={
                "detail": "前端尚未构建，请先在 frontend 目录执行 `npm install && npm run build`。"
            },
        )

    return app
