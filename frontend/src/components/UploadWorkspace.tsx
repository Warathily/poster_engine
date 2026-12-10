import * as React from "react";
import {
  AlertCircle,
  CheckCircle2,
  Download,
  Eye,
  ImagePlus,
  Loader2,
  RefreshCw,
  Sparkles,
  X,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { InteractiveCardPreview } from "@/components/InteractiveCardPreview";
import {
  fetchBatch,
  fetchJob,
  submitPosterBatch,
  submitPosterJob,
  type StudioBatch,
  type StudioJob,
} from "@/lib/api";
import { cn, formatBytes } from "@/lib/utils";

interface UploadWorkspaceProps {
  onOpenSettings: () => void;
}

export function UploadWorkspace({ onOpenSettings }: UploadWorkspaceProps) {
  const fileInputRef = React.useRef<HTMLInputElement | null>(null);
  const [selectedFiles, setSelectedFiles] = React.useState<File[]>([]);
  const [previewUrls, setPreviewUrls] = React.useState<string[]>([]);
  const [isDragging, setIsDragging] = React.useState(false);

  // Single-poster state
  const [job, setJob] = React.useState<StudioJob | null>(null);
  // Multi-poster batch state
  const [batch, setBatch] = React.useState<StudioBatch | null>(null);
  const [inspectedBatchJobId, setInspectedBatchJobId] = React.useState<string | null>(null);

  const [submitting, setSubmitting] = React.useState(false);
  const [errorMsg, setErrorMsg] = React.useState<string | null>(null);

  const isBatchMode = selectedFiles.length > 1 || batch !== null;
  const isBusy =
    submitting ||
    job?.status === "queued" ||
    job?.status === "running" ||
    batch?.status === "queued" ||
    batch?.status === "running";
  const isSingleCompleted = !isBatchMode && job?.status === "completed";
  const isBatchCompleted = isBatchMode && batch?.status === "completed";

  const pickFiles = React.useCallback((fileList: File[] | FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const valid = Array.from(fileList).filter((f) => f.type.startsWith("image/"));
    if (valid.length === 0) {
      setErrorMsg("请上传图片文件（支持 JPG、PNG、WebP）");
      return;
    }
    setErrorMsg(null);
    setJob(null);
    setBatch(null);
    setInspectedBatchJobId(null);
    setSelectedFiles(valid);
    setPreviewUrls((prev) => {
      prev.forEach((u) => URL.revokeObjectURL(u));
      return valid.map((f) => URL.createObjectURL(f));
    });
  }, []);

  React.useEffect(() => {
    return () => {
      previewUrls.forEach((u) => URL.revokeObjectURL(u));
    };
  }, [previewUrls]);

  // Allow Ctrl+V / Cmd+V pasting poster(s) directly
  React.useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      if (isBusy) return;
      const items = e.clipboardData?.items;
      if (!items) return;
      const pasted: File[] = [];
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const f = item.getAsFile();
          if (f) pasted.push(f);
        }
      }
      if (pasted.length > 0) pickFiles(pasted);
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [isBusy, pickFiles]);

  // Poll single job
  React.useEffect(() => {
    if (!job || (job.status !== "queued" && job.status !== "running")) return;
    const timer = window.setInterval(async () => {
      try {
        const updated = await fetchJob(job.job_id);
        setJob(updated);
        if (updated.status === "failed") {
          setErrorMsg(updated.error || "生成失败，请重试");
        }
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "无法获取处理进度");
      }
    }, 1200);
    return () => window.clearInterval(timer);
  }, [job]);

  // Poll batch job
  React.useEffect(() => {
    if (!batch || (batch.status !== "queued" && batch.status !== "running")) return;
    const timer = window.setInterval(async () => {
      try {
        const updated = await fetchBatch(batch.batch_id);
        setBatch(updated);
        if (updated.status === "failed") {
          setErrorMsg(updated.error || "批量生成失败，请重试");
        }
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "无法获取批量进度");
      }
    }, 1500);
    return () => window.clearInterval(timer);
  }, [batch]);

  const handleReset = () => {
    previewUrls.forEach((u) => URL.revokeObjectURL(u));
    setSelectedFiles([]);
    setPreviewUrls([]);
    setJob(null);
    setBatch(null);
    setInspectedBatchJobId(null);
    setErrorMsg(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const handleGenerate = async () => {
    if (selectedFiles.length === 0 || isBusy) return;
    setSubmitting(true);
    setErrorMsg(null);
    try {
      if (selectedFiles.length === 1) {
        const created = await submitPosterJob(selectedFiles[0]);
        setJob(created);
      } else {
        const createdBatch = await submitPosterBatch(selectedFiles);
        setBatch(createdBatch);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "上传失败，请重试");
    } finally {
      setSubmitting(false);
    }
  };

  const inspectedJob = React.useMemo(() => {
    if (!batch || !inspectedBatchJobId) return null;
    return batch.items.find((it) => it.job_id === inspectedBatchJobId && it.status === "completed") || null;
  }, [batch, inspectedBatchJobId]);

  return (
    <div className="mx-auto flex w-full max-w-2xl flex-col items-center px-4 py-10 sm:py-16">
      {/* Minimalist Hero */}
      <div className="mb-8 text-center space-y-2.5">
        <h1 className="text-2xl font-semibold tracking-tight sm:text-3xl">
          上传海报，生成闪卡资源包
        </h1>
        <p className="text-sm text-muted-foreground sm:text-base">
          支持单张或一次拖入几十张海报，自动批量加速并导出标准闪卡资源包
        </p>
      </div>

      {/* Hidden native input supporting single or multi-select */}
      <input
        ref={fileInputRef}
        type="file"
        multiple
        accept="image/png,image/jpeg,image/webp,image/bmp"
        className="sr-only"
        aria-label="选择海报图片"
        onChange={(e) => pickFiles(e.target.files)}
      />

      {/* State 1: Empty Upload Zone */}
      {selectedFiles.length === 0 && (
        <Card className="w-full overflow-hidden">
          <CardContent className="p-4 sm:p-6">
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                pickFiles(e.dataTransfer.files);
              }}
              className={cn(
                "group relative flex w-full flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-16 text-center transition-all duration-200 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                isDragging
                  ? "border-primary bg-primary/[0.04] scale-[0.995]"
                  : "border-border hover:border-foreground/30 hover:bg-muted/40"
              )}
            >
              <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-secondary text-foreground transition-transform duration-200 group-hover:scale-105">
                <ImagePlus className="h-6 w-6" />
              </div>
              <p className="text-base font-medium text-foreground">
                点击选择海报，或将单张 / 多张图片拖拽到这里
              </p>
              <p className="mt-1.5 text-xs text-muted-foreground">
                支持 JPG、PNG、WebP；一次拖入多张将自动开启阶段批量加速
              </p>
            </button>
          </CardContent>
        </Card>
      )}

      {/* Single-Poster Flow */}
      {selectedFiles.length === 1 && !isBatchMode && (
        <Card className="w-full overflow-hidden">
          <CardContent className="p-5 sm:p-7 space-y-6">
            {isSingleCompleted && job ? (
              <InteractiveCardPreview job={job} />
            ) : (
              <div className="relative mx-auto flex max-h-[420px] w-full items-center justify-center overflow-hidden rounded-xl bg-muted/50 border border-border/60">
                <img
                  src={previewUrls[0] || ""}
                  alt={selectedFiles[0].name}
                  className={cn(
                    "max-h-[420px] w-auto max-w-full object-contain transition-all duration-300",
                    isBusy && "opacity-75 scale-[0.99]"
                  )}
                />

                {isBusy && (
                  <div className="pointer-events-none absolute inset-0 overflow-hidden bg-background/25 backdrop-blur-[1px]">
                    <div className="animate-shimmer h-full w-1/2 bg-gradient-to-r from-transparent via-white/20 to-transparent dark:via-white/10" />
                  </div>
                )}

                {!isBusy && (
                  <Button
                    type="button"
                    variant="secondary"
                    size="icon"
                    onClick={handleReset}
                    aria-label="移除当前图片"
                    className="absolute right-3 top-3 h-8 w-8 rounded-full bg-background/85 backdrop-blur-sm shadow-sm hover:bg-background"
                  >
                    <X className="h-4 w-4" />
                  </Button>
                )}
              </div>
            )}

            {!isBusy && !isSingleCompleted && (
              <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
                <div className="min-w-0">
                  <p className="truncate text-sm font-medium text-foreground">
                    {selectedFiles[0].name}
                  </p>
                  <p className="text-xs text-muted-foreground">
                    {formatBytes(selectedFiles[0].size)} · 已锁定最佳 GPU 配置
                  </p>
                </div>
                <div className="flex items-center gap-2.5 shrink-0">
                  <Button
                    type="button"
                    variant="outline"
                    onClick={() => fileInputRef.current?.click()}
                  >
                    更换图片
                  </Button>
                  <Button type="button" size="lg" onClick={handleGenerate} className="px-6">
                    <Sparkles className="h-4 w-4" />
                    生成资源包
                  </Button>
                </div>
              </div>
            )}

            {isBusy && (
              <div className="space-y-3" role="status" aria-live="polite">
                <div className="flex items-center justify-between text-sm">
                  <span className="inline-flex items-center gap-2 font-medium text-foreground">
                    <Loader2 className="h-4 w-4 animate-spin text-muted-foreground" />
                    {job?.stage_label || "正在上传并准备解析…"}
                  </span>
                  <span className="tabular-nums text-xs text-muted-foreground">
                    {job ? `${job.elapsed_s.toFixed(0)} 秒` : "0 秒"}
                  </span>
                </div>
                <div className="relative h-1.5 w-full overflow-hidden rounded-full bg-secondary">
                  <div className="animate-shimmer h-full w-2/5 rounded-full bg-primary" />
                </div>
                <p className="text-xs text-muted-foreground">
                  首次解析约需 15–45 秒（已开启 OCR 常驻与模型融合加速），完成后即可互动预览与下载
                </p>
              </div>
            )}

            {isSingleCompleted && job && (
              <div className="space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="inline-flex items-center gap-2 text-sm font-medium text-emerald-700 dark:text-emerald-400">
                    <CheckCircle2 className="h-4 w-4" />
                    资源包已生成完毕
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {job.track_label_zh && <Badge variant="secondary">{job.track_label_zh}</Badge>}
                    {typeof job.layer_count === "number" && (
                      <Badge variant="outline">{job.layer_count} 个图层</Badge>
                    )}
                    {job.zip_size_bytes ? (
                      <Badge variant="outline">{formatBytes(job.zip_size_bytes)}</Badge>
                    ) : null}
                  </div>
                </div>

                <div className="flex flex-col gap-2.5 sm:flex-row">
                  <Button asChild size="lg" className="flex-1">
                    <a href={job.download_url} download>
                      <Download className="h-4 w-4" />
                      下载闪卡资源包 (.zip)
                    </a>
                  </Button>
                  <Button type="button" variant="outline" size="lg" onClick={handleReset}>
                    <RefreshCw className="h-4 w-4" />
                    处理下一张
                  </Button>
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      )}

      {/* Multi-Poster Batch Flow */}
      {isBatchMode && (
        <Card className="w-full overflow-hidden">
          <CardContent className="p-5 sm:p-7 space-y-5">
            {/* Inline 3D inspector when clicking a completed item in the batch */}
            {inspectedJob && (
              <div className="space-y-3 pb-4 border-b border-border/60">
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate text-sm font-medium text-foreground">
                    正在预览：{inspectedJob.filename}
                  </span>
                  <Button
                    type="button"
                    variant="ghost"
                    size="sm"
                    onClick={() => setInspectedBatchJobId(null)}
                  >
                    收起预览
                  </Button>
                </div>
                <InteractiveCardPreview job={inspectedJob} />
              </div>
            )}

            {/* Pre-submit thumbnail strip */}
            {!batch && (
              <>
                <div className="flex items-center justify-between">
                  <div>
                    <p className="text-sm font-semibold text-foreground">
                      已选择 {selectedFiles.length} 张海报
                    </p>
                    <p className="text-xs text-muted-foreground">
                      将采用单模型常驻阶段批处理，大幅减少模型反复加载时间
                    </p>
                  </div>
                  <Button type="button" variant="ghost" size="sm" onClick={handleReset}>
                    清空重选
                  </Button>
                </div>

                <div className="grid grid-cols-4 gap-2 sm:grid-cols-6 max-h-60 overflow-y-auto pr-1">
                  {selectedFiles.map((f, i) => (
                    <div
                      key={`${f.name}-${i}`}
                      className="overflow-hidden rounded-lg border border-border/60 bg-muted/40"
                    >
                      <img
                        src={previewUrls[i]}
                        alt={f.name}
                        className="aspect-[2/3] w-full object-cover"
                      />
                    </div>
                  ))}
                </div>

                <div className="flex flex-col gap-2.5 sm:flex-row">
                  <Button type="button" size="lg" className="flex-1" onClick={handleGenerate}>
                    <Sparkles className="h-4 w-4" />
                    开始批量生成 ({selectedFiles.length} 张)
                  </Button>
                  <Button
                    type="button"
                    variant="outline"
                    size="lg"
                    onClick={() => fileInputRef.current?.click()}
                  >
                    重新选择
                  </Button>
                </div>
              </>
            )}

            {/* Live Batch Progress */}
            {batch && (batch.status === "queued" || batch.status === "running") && (
              <div className="space-y-3" role="status" aria-live="polite">
                <div className="flex items-center justify-between text-sm">
                  <span className="inline-flex items-center gap-2 font-medium text-foreground">
                    <Loader2 className="h-4 w-4 animate-spin text-muted-foreground" />
                    {batch.stage_label}
                  </span>
                  <span className="tabular-nums text-xs text-muted-foreground">
                    {batch.completed_count}/{batch.total_count} · {batch.elapsed_s.toFixed(0)} 秒
                  </span>
                </div>
                <div className="relative h-2 w-full overflow-hidden rounded-full bg-secondary">
                  {batch.completed_count > 0 ? (
                    <div
                      className="h-full rounded-full bg-primary transition-all duration-300"
                      style={{
                        width: `${Math.min(100, Math.round((batch.completed_count / Math.max(1, batch.total_count)) * 100))}%`,
                      }}
                    />
                  ) : (
                    <div className="animate-shimmer h-full w-2/5 rounded-full bg-primary" />
                  )}
                </div>
                <p className="text-xs text-muted-foreground">
                  多图批量模式下每个 AI 模型仅加载一次并顺序处理全部海报，单张平均耗时大幅下降
                </p>
              </div>
            )}

            {/* Completed Batch List + Pack-All Download */}
            {isBatchCompleted && batch && (
              <div className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="inline-flex items-center gap-2 text-sm font-medium text-emerald-700 dark:text-emerald-400">
                    <CheckCircle2 className="h-4 w-4" />
                    {batch.stage_label}（耗时 {batch.elapsed_s.toFixed(1)} 秒）
                  </div>
                  {batch.zip_size_bytes ? (
                    <Badge variant="outline">总计 {formatBytes(batch.zip_size_bytes)}</Badge>
                  ) : null}
                </div>

                <div className="max-h-72 divide-y divide-border/60 overflow-y-auto rounded-xl border border-border/70">
                  {batch.items.map((item) => (
                    <div
                      key={item.job_id}
                      className="flex items-center justify-between gap-3 px-3.5 py-2.5 text-xs"
                    >
                      <div className="min-w-0 flex-1">
                        <p className="truncate font-medium text-foreground">{item.filename}</p>
                        <p className="text-[11px] text-muted-foreground">
                          {item.status === "completed"
                            ? `${item.track_label_zh || ""} · ${item.layer_count || 0} 个图层 · ${formatBytes(item.zip_size_bytes)}`
                            : item.error || "处理失败"}
                        </p>
                      </div>
                      {item.status === "completed" && (
                        <div className="flex items-center gap-1.5 shrink-0">
                          <Button
                            type="button"
                            variant="ghost"
                            size="sm"
                            onClick={() => setInspectedBatchJobId(item.job_id)}
                          >
                            <Eye className="h-3.5 w-3.5" />
                            预览
                          </Button>
                          <Button asChild variant="outline" size="sm">
                            <a href={item.download_url} download>
                              <Download className="h-3.5 w-3.5" />
                            </a>
                          </Button>
                        </div>
                      )}
                    </div>
                  ))}
                </div>

                <div className="flex flex-col gap-2.5 sm:flex-row">
                  {batch.download_url && (
                    <Button asChild size="lg" className="flex-1">
                      <a href={batch.download_url} download>
                        <Download className="h-4 w-4" />
                        打包下载全部资源包 (.zip)
                      </a>
                    </Button>
                  )}
                  <Button type="button" variant="outline" size="lg" onClick={handleReset}>
                    <RefreshCw className="h-4 w-4" />
                    处理下一批
                  </Button>
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      )}

      {/* Clear error alert */}
      {errorMsg && (
        <div
          role="alert"
          className="mt-4 flex w-full items-start gap-2.5 rounded-xl border border-destructive/30 bg-destructive/5 px-4 py-3 text-sm text-destructive"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <div className="flex-1">{errorMsg}</div>
        </div>
      )}

      <p className="mt-6 text-center text-xs text-muted-foreground">
        默认配置已自动适配真人、动画与平面海报。需要查看或微调？前往右上角{" "}
        <button
          type="button"
          onClick={onOpenSettings}
          className="underline underline-offset-4 hover:text-foreground transition-colors cursor-pointer"
        >
          设置
        </button>
      </p>
    </div>
  );
}
