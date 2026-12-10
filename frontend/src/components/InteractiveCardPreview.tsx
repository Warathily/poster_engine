import * as React from "react";
import { FlaskConical, Hand, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { generateJobDiagnostics, type StudioJob, type StudioLayer } from "@/lib/api";
import { cn } from "@/lib/utils";

type PreviewTab = "interactive" | "layers" | "diagnostics";

const ROLE_LABELS_ZH: Record<string, string> = {
  background: "背景底图",
  midground: "中景分层",
  subject: "前景主体",
  shadow: "悬浮微投影",
  subtitle: "副标题",
  title: "主标题",
};

function layerLabel(ly: StudioLayer): string {
  return ROLE_LABELS_ZH[ly.role] || ly.name;
}

interface InteractiveCardPreviewProps {
  job: StudioJob;
}

export function InteractiveCardPreview({ job }: InteractiveCardPreviewProps) {
  const [tab, setTab] = React.useState<PreviewTab>("interactive");
  const [hasInteracted, setHasInteracted] = React.useState(false);
  const [diagReady, setDiagReady] = React.useState(Boolean(job.has_diagnostics));
  const [diagLoading, setDiagLoading] = React.useState(false);
  const [diagError, setDiagError] = React.useState<string | null>(null);
  const [diagStamp, setDiagStamp] = React.useState(0);

  React.useEffect(() => {
    setDiagReady(Boolean(job.has_diagnostics));
    setDiagError(null);
  }, [job.job_id, job.has_diagnostics]);

  const handleGenerateDiagnostics = async () => {
    setDiagLoading(true);
    setDiagError(null);
    try {
      await generateJobDiagnostics(job.job_id);
      setDiagReady(true);
      setDiagStamp((n) => n + 1);
    } catch (err) {
      setDiagError(err instanceof Error ? err.message : "生成质检图失败");
    } finally {
      setDiagLoading(false);
    }
  };

  const stageRef = React.useRef<HTMLDivElement | null>(null);
  const targetRef = React.useRef({ x: 0, y: 0, active: false });
  const currentRef = React.useRef({ x: 0, y: 0 });
  const [tilt, setTilt] = React.useState({ x: 0, y: 0 });

  // Smooth spring-damped animation loop for tactile 3D parallax feel
  React.useEffect(() => {
    if (tab !== "interactive") return;
    let rafId = 0;
    const tick = () => {
      const t = targetRef.current;
      const c = currentRef.current;
      const ease = t.active ? 0.14 : 0.08;
      c.x += (t.x - c.x) * ease;
      c.y += (t.y - c.y) * ease;
      if (Math.abs(c.x - t.x) > 0.0005 || Math.abs(c.y - t.y) > 0.0005 || t.active) {
        setTilt({ x: c.x, y: c.y });
      }
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [tab]);

  const updatePointer = (clientX: number, clientY: number) => {
    const el = stageRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const nx = ((clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
    const ny = ((clientY - rect.top) / Math.max(1, rect.height)) * 2 - 1;
    targetRef.current = {
      x: Math.max(-1, Math.min(1, nx)),
      y: Math.max(-1, Math.min(1, ny)),
      active: true,
    };
    if (!hasInteracted) setHasInteracted(true);
  };

  const resetPointer = () => {
    targetRef.current = { x: 0, y: 0, active: false };
  };

  const layers = job.layers ?? [];
  const aspectW = job.width || 2;
  const aspectH = job.height || 3;
  const focusDepth = job.recommended_focus_depth ?? 0.5;
  // Slightly amplify preview parallax for clear interactive depth feedback while keeping edges covered
  const baseShiftPct = Math.min(3.4, Math.max(1.6, (job.recommended_max_shift_ratio ?? 0.009) * 260));

  const rotY = tilt.x * 11;
  const rotX = -tilt.y * 8;
  const sheenX = 50 + tilt.x * 38;
  const sheenY = 50 + tilt.y * 38;

  const tabs: { id: PreviewTab; label: string }[] = [
    { id: "interactive", label: "3D 视差预览" },
    { id: "layers", label: `拆解图层 (${layers.length})` },
    { id: "diagnostics", label: "测试质检图" },
  ];

  return (
    <div className="space-y-3.5">
      {/* Compact segmented view toggle */}
      <div
        role="tablist"
        aria-label="结果预览模式"
        className="flex flex-wrap items-center justify-center gap-1 rounded-xl bg-muted/70 p-1"
      >
        {tabs.map((item) => {
          const active = tab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => setTab(item.id)}
              className={cn(
                "rounded-lg px-3 py-1.5 text-xs font-medium transition-all cursor-pointer",
                active
                  ? "bg-background text-foreground shadow-xs"
                  : "text-muted-foreground hover:text-foreground"
              )}
            >
              {item.label}
            </button>
          );
        })}
      </div>

      {/* Tab 1: Interactive 3D Multi-Layer Card Preview */}
      {tab === "interactive" && (
        <div
          ref={stageRef}
          onMouseMove={(e) => updatePointer(e.clientX, e.clientY)}
          onMouseLeave={resetPointer}
          onTouchMove={(e) => {
            const touch = e.touches[0];
            if (touch) updatePointer(touch.clientX, touch.clientY);
          }}
          onTouchEnd={resetPointer}
          className="relative flex min-h-[380px] sm:min-h-[440px] w-full items-center justify-center overflow-hidden rounded-xl border border-border/60 bg-muted/45 p-5 select-none"
          style={{ perspective: "1000px" }}
        >
          <div
            className="relative overflow-hidden rounded-2xl shadow-[0_18px_45px_rgba(0,0,0,0.22)] ring-1 ring-black/10 dark:ring-white/10 will-change-transform"
            style={{
              aspectRatio: `${aspectW} / ${aspectH}`,
              height: "min(410px, 65vh)",
              maxWidth: "100%",
              transform: `rotateX(${rotX.toFixed(2)}deg) rotateY(${rotY.toFixed(2)}deg)`,
              transformStyle: "preserve-3d",
            }}
          >
            {layers.length > 0 ? (
              layers.map((ly) => {
                const relZ = ly.closeness - focusDepth;
                const txPct = -tilt.x * relZ * baseShiftPct * 1.45;
                const tyPct = -tilt.y * relZ * baseShiftPct * 1.15;
                const scale = ly.is_background ? 1.07 : 1.04;
                return (
                  <img
                    key={ly.index}
                    src={ly.url}
                    alt={layerLabel(ly)}
                    draggable={false}
                    className="pointer-events-none absolute inset-0 h-full w-full object-cover will-change-transform"
                    style={{
                      transform: `translate3d(${txPct.toFixed(2)}%, ${tyPct.toFixed(2)}%, 0) scale(${scale})`,
                    }}
                  />
                );
              })
            ) : (
              <img
                src={job.preview_url}
                alt={job.filename}
                draggable={false}
                className="pointer-events-none h-full w-full object-cover"
              />
            )}

            {/* Subtle dynamic card gloss sheen */}
            <div
              className="pointer-events-none absolute inset-0 transition-opacity duration-300"
              style={{
                opacity: Math.min(0.45, Math.hypot(tilt.x, tilt.y) * 0.42),
                background: `radial-gradient(circle at ${sheenX.toFixed(1)}% ${sheenY.toFixed(1)}%, rgba(255,255,255,0.42) 0%, rgba(255,255,255,0.08) 38%, transparent 72%)`,
                mixBlendMode: "soft-light",
              }}
            />
          </div>

          {/* Gentle interaction hint */}
          <div
            className={cn(
              "pointer-events-none absolute bottom-3 left-1/2 -translate-x-1/2 inline-flex items-center gap-1.5 rounded-full bg-background/85 px-3 py-1 text-[11px] font-medium text-muted-foreground shadow-sm backdrop-blur-sm border border-border/60 transition-opacity duration-500",
              hasInteracted ? "opacity-0" : "opacity-100"
            )}
          >
            <Hand className="h-3 w-3" />
            移动鼠标体验 3D 分层视差
          </div>
        </div>
      )}

      {/* Tab 2: Decomposed Transparent RGBA Layers */}
      {tab === "layers" && (
        <div className="rounded-xl border border-border/60 bg-muted/40 p-4">
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
            {layers.map((ly) => (
              <div
                key={ly.index}
                className="overflow-hidden rounded-xl border border-border/70 bg-card"
              >
                <div
                  className="flex aspect-[2/3] w-full items-center justify-center p-2"
                  style={{
                    backgroundImage:
                      "linear-gradient(45deg, rgba(128,128,128,0.16) 25%, transparent 25%), linear-gradient(-45deg, rgba(128,128,128,0.16) 25%, transparent 25%), linear-gradient(45deg, transparent 75%, rgba(128,128,128,0.16) 75%), linear-gradient(-45deg, transparent 75%, rgba(128,128,128,0.16) 75%)",
                    backgroundSize: "16px 16px",
                    backgroundPosition: "0 0, 0 8px, 8px -8px, -8px 0px",
                  }}
                >
                  <img
                    src={ly.url}
                    alt={layerLabel(ly)}
                    className="max-h-full max-w-full object-contain"
                  />
                </div>
                <div className="flex items-center justify-between border-t border-border/60 px-2.5 py-2 text-xs">
                  <span className="font-medium text-foreground truncate">
                    {ly.index + 1}. {layerLabel(ly)}
                  </span>
                  <span className="text-[11px] tabular-nums text-muted-foreground shrink-0">
                    z={ly.closeness.toFixed(2)}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Tab 3: On-Demand QA / Diagnostics Module (decoupled from compact production bundle) */}
      {tab === "diagnostics" && (
        <div className="rounded-xl border border-border/60 bg-muted/40 p-4">
          {!diagReady ? (
            <div className="flex flex-col items-center justify-center gap-3 py-10 text-center">
              <div className="flex h-11 w-11 items-center justify-center rounded-xl border border-border/70 bg-background text-muted-foreground">
                <FlaskConical className="h-5 w-5" />
              </div>
              <div className="space-y-1 max-w-md">
                <p className="text-sm font-medium text-foreground">
                  精简资源包默认不生成多余预览图
                </p>
                <p className="text-xs text-muted-foreground">
                  已省去 65%–80% 存储空间与额外渲染耗时。需要排查多角度视差、景深散景或图层对照表时，可在此按需临时生成（不会增大已打包的 .zip）。
                </p>
              </div>
              {diagError && <p className="text-xs text-destructive">{diagError}</p>}
              <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={handleGenerateDiagnostics}
                disabled={diagLoading}
              >
                {diagLoading ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    正在生成质检图…
                  </>
                ) : (
                  <>
                    <FlaskConical className="h-3.5 w-3.5" />
                    按需生成测试质检图
                  </>
                )}
              </Button>
            </div>
          ) : (
            <div className="space-y-4">
              {job.parallax_preview_url && (
                <div className="space-y-1.5">
                  <p className="text-xs font-medium text-muted-foreground">左 / 中 / 右 多角度视差对比</p>
                  <div className="flex w-full items-center justify-center overflow-hidden rounded-lg border border-border/60 bg-background p-2">
                    <img
                      src={`${job.parallax_preview_url}&v=${diagStamp}`}
                      alt="左中右多角度视差对比"
                      className="max-h-[360px] w-full rounded object-contain"
                    />
                  </div>
                </div>
              )}
              {job.dof_preview_url && (
                <div className="space-y-1.5">
                  <p className="text-xs font-medium text-muted-foreground">分层景深虚化参考</p>
                  <div className="flex max-h-[360px] w-full items-center justify-center overflow-hidden rounded-lg border border-border/60 bg-background p-2">
                    <img
                      src={`${job.dof_preview_url}&v=${diagStamp}`}
                      alt="分层景深虚化参考"
                      className="max-h-[340px] w-auto max-w-full rounded object-contain"
                    />
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
