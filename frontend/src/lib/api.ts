export interface StudioSettings {
  requested_track: "auto" | "live_action" | "anime" | "graphic_flat";
  router_backend: "auto" | "heuristic" | "qwen3_vl" | "deepseek";
  removal_scope: "all_text" | "title_only";
  reuse_caches: boolean;

  live_scene_mode: "auto" | "character" | "scenic";
  live_scenic_layers: number;
  anime_backdrop_style: "auto" | "graphic_flat" | "cel_multiplane" | "painterly_scenic";
  anime_max_char_planes: number;
  graphic_enable_emblem_cutout: boolean;
  enable_bokeh: boolean;
  bokeh_intensity: number;
  title_shadow_mode: "auto" | "on" | "off";

  device: "auto" | "cuda" | "cpu";
  max_working_side: number;
  depth_model: "da3_small" | "da2_small";
  inpaint_backend: "lama" | "opencv_fast";
  title_audit_mode: "off" | "cost_saver" | "per_image";
  subject_vision_assist: "off" | "cost_saver" | "per_image";
  include_diagnostics: boolean;
}

export interface StudioLayer {
  index: number;
  name: string;
  role: string;
  closeness: number;
  is_background: boolean;
  is_rigid: boolean;
  allow_depth_warp: boolean;
  url: string;
}

export interface StudioJob {
  job_id: string;
  filename: string;
  status: "queued" | "running" | "completed" | "failed";
  stage_label: string;
  elapsed_s: number;
  error?: string | null;
  asset_id?: string;
  track?: string;
  track_label_zh?: string;
  layer_count?: number;
  width?: number;
  height?: number;
  zip_size_bytes?: number;
  bundle_valid?: boolean;
  bundle_profile?: "production" | "full" | string;
  has_diagnostics?: boolean;
  has_foil_mask?: boolean;
  has_rim_mask?: boolean;
  recommended_max_shift_ratio?: number;
  recommended_focus_depth?: number;
  layers?: StudioLayer[];
  preview_url?: string;
  parallax_preview_url?: string;
  dof_preview_url?: string;
  sheet_preview_url?: string;
  clean_preview_url?: string;
  download_url?: string;
}

async function parseJsonOrThrow<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `请求失败 (${res.status})`;
    try {
      const body = await res.json();
      if (body && typeof body.detail === "string") {
        msg = body.detail;
      }
    } catch {
      // ignore non-JSON body
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export interface StudioHealth {
  status: string;
  protocol_version: string;
  cuda_available: boolean;
  gpu_name?: string | null;
}

export async function fetchHealth(): Promise<StudioHealth> {
  const res = await fetch("/api/health");
  return parseJsonOrThrow<StudioHealth>(res);
}

export async function fetchSettings(): Promise<StudioSettings> {
  const res = await fetch("/api/settings");
  return parseJsonOrThrow<StudioSettings>(res);
}

export async function saveSettings(settings: StudioSettings): Promise<StudioSettings> {
  const res = await fetch("/api/settings", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(settings),
  });
  return parseJsonOrThrow<StudioSettings>(res);
}

export async function resetSettings(): Promise<StudioSettings> {
  const res = await fetch("/api/settings/reset", { method: "POST" });
  return parseJsonOrThrow<StudioSettings>(res);
}

export async function submitPosterJob(file: File): Promise<StudioJob> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/api/jobs", {
    method: "POST",
    body: form,
  });
  return parseJsonOrThrow<StudioJob>(res);
}

export interface StudioBatch {
  batch_id: string;
  status: "queued" | "running" | "completed" | "failed";
  stage_label: string;
  completed_count: number;
  total_count: number;
  elapsed_s: number;
  error?: string | null;
  items: StudioJob[];
  download_url?: string;
  zip_size_bytes?: number;
}

export async function fetchJob(jobId: string): Promise<StudioJob> {
  const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
  return parseJsonOrThrow<StudioJob>(res);
}

export async function submitPosterBatch(files: File[]): Promise<StudioBatch> {
  const form = new FormData();
  for (const f of files) {
    form.append("files", f);
  }
  const res = await fetch("/api/batches", {
    method: "POST",
    body: form,
  });
  return parseJsonOrThrow<StudioBatch>(res);
}

export async function fetchBatch(batchId: string): Promise<StudioBatch> {
  const res = await fetch(`/api/batches/${encodeURIComponent(batchId)}`);
  return parseJsonOrThrow<StudioBatch>(res);
}

export async function generateJobDiagnostics(jobId: string): Promise<{ job: StudioJob }> {
  const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/diagnostics`, {
    method: "POST",
  });
  return parseJsonOrThrow<{ job: StudioJob }>(res);
}
