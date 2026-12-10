import * as React from "react";
import { ArrowLeft, Check, Cpu, RotateCcw, Sparkles } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import {
  fetchHealth,
  fetchSettings,
  resetSettings,
  saveSettings,
  type StudioHealth,
  type StudioSettings,
} from "@/lib/api";

interface SettingsPageProps {
  onBack: () => void;
}

const OPTIMAL_GPU_PRESET: Omit<
  StudioSettings,
  "reuse_caches" | "subject_vision_assist" | "max_working_side" | "include_diagnostics"
> = {
  requested_track: "auto",
  router_backend: "auto",
  removal_scope: "all_text",
  live_scene_mode: "auto",
  live_scenic_layers: 3,
  anime_backdrop_style: "auto",
  anime_max_char_planes: 2,
  graphic_enable_emblem_cutout: true,
  enable_bokeh: false,
  bokeh_intensity: 0.45,
  title_shadow_mode: "auto",
  device: "cuda",
  depth_model: "da3_small",
  inpaint_backend: "lama",
  title_audit_mode: "cost_saver",
};

function SpecRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between gap-4 py-3 text-sm">
      <span className="text-muted-foreground">{label}</span>
      <span className="font-medium text-foreground text-right">{value}</span>
    </div>
  );
}

export function SettingsPage({ onBack }: SettingsPageProps) {
  const [settings, setSettings] = React.useState<StudioSettings | null>(null);
  const [health, setHealth] = React.useState<StudioHealth | null>(null);
  const [loading, setLoading] = React.useState(true);
  const [saving, setSaving] = React.useState(false);
  const [savedNotice, setSavedNotice] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);

  React.useEffect(() => {
    let active = true;
    Promise.all([fetchSettings(), fetchHealth().catch(() => null)])
      .then(([s, h]) => {
        if (!active) return;
        setSettings(s);
        setHealth(h);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "加载设置失败");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const persist = async (next: StudioSettings) => {
    const merged: StudioSettings = { ...next, ...OPTIMAL_GPU_PRESET };
    setSettings(merged);
    setSaving(true);
    setError(null);
    try {
      const saved = await saveSettings(merged);
      setSettings(saved);
      setSavedNotice(true);
      window.setTimeout(() => setSavedNotice(false), 1800);
    } catch (err) {
      setError(err instanceof Error ? err.message : "保存设置失败");
    } finally {
      setSaving(false);
    }
  };

  const handleReset = async () => {
    setSaving(true);
    setError(null);
    try {
      const defaults = await resetSettings();
      setSettings(defaults);
      setSavedNotice(true);
      window.setTimeout(() => setSavedNotice(false), 1800);
    } catch (err) {
      setError(err instanceof Error ? err.message : "恢复默认失败");
    } finally {
      setSaving(false);
    }
  };

  if (loading || !settings) {
    return (
      <div className="mx-auto w-full max-w-2xl px-4 py-12 text-center text-sm text-muted-foreground">
        {error ? error : "正在加载设置…"}
      </div>
    );
  }

  const subjectAssistOn = settings.subject_vision_assist !== "off";

  return (
    <div className="mx-auto w-full max-w-2xl px-4 py-8 sm:py-12 space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <Button type="button" variant="outline" size="sm" onClick={onBack}>
            <ArrowLeft className="h-4 w-4" />
            返回上传
          </Button>
          <div>
            <h1 className="text-xl font-semibold tracking-tight">设置</h1>
            <p className="text-xs text-muted-foreground">已锁定本机最佳 GPU 配置，开箱即用</p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          {savedNotice && (
            <span className="inline-flex items-center gap-1 text-xs font-medium text-emerald-700 dark:text-emerald-400">
              <Check className="h-3.5 w-3.5" />
              已保存
            </span>
          )}
          <Button type="button" variant="ghost" size="sm" onClick={handleReset} disabled={saving}>
            <RotateCcw className="h-3.5 w-3.5" />
            恢复默认
          </Button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-destructive/30 bg-destructive/5 px-4 py-3 text-sm text-destructive">
          {error}
        </div>
      )}

      {/* Optimal GPU Preset Summary */}
      <Card>
        <CardHeader className="pb-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <CardTitle className="inline-flex items-center gap-2">
              <Sparkles className="h-4 w-4" />
              最佳 GPU 预设（已启用）
            </CardTitle>
            <Badge variant={health?.cuda_available ? "success" : "secondary"}>
              <Cpu className="h-3 w-3" />
              {health?.cuda_available
                ? `CUDA GPU 就绪${health.gpu_name ? ` · ${health.gpu_name}` : ""}`
                : "GPU (CUDA)"}
            </Badge>
          </div>
          <CardDescription>
            已按本机实测最佳效果自动固定底层模型与防撕裂参数，无需手动调参
          </CardDescription>
        </CardHeader>
        <CardContent className="divide-y divide-border/60">
          <SpecRow label="计算设备" value="NVIDIA GPU (CUDA 顺序低显存模式)" />
          <SpecRow label="海报识别与路由" value="自动识别（真人影视 / 动画番剧 / 平面图形）" />
          <SpecRow label="文字与底图修复" value="主副标题提取（含艺术字省成本补抠）· 全去字 Big-LaMa 修复" />
          <SpecRow label="景深与防撕裂" value="DA3-Small · 主体锁形锐利基线 · 自动导出光学遮罩" />
          <SpecRow
            label="输出格式"
            value={
              settings.include_diagnostics
                ? "完整归档包 v2.1.0（含质检预览图）"
                : "精简景深闪卡包 v2.1.0（仅含分层 + 遮罩，省 65%–80% 空间）"
            }
          />
        </CardContent>
      </Card>

      {/* Minimal Practical Preferences */}
      <Card>
        <CardHeader className="pb-3">
          <CardTitle>常用选项</CardTitle>
          <CardDescription>仅保留日常可能调整的轻量开关</CardDescription>
        </CardHeader>
        <CardContent className="divide-y divide-border/60">
          <div className="flex items-center justify-between gap-4 py-3.5">
            <div className="space-y-1">
              <Label className="text-sm font-medium text-foreground">
                超清扫描件智能 2K 加速（推荐）
              </Label>
              <p className="text-xs text-muted-foreground">
                自动将超过 2048 px 的超大 4K/5K 海报缩放到 2K 视网膜级分辨率，提速 2–4 倍且大幅减小资源包体积；普通尺寸海报保持原分辨率不动
              </p>
            </div>
            <Switch
              checked={settings.max_working_side > 0}
              onCheckedChange={(checked) =>
                persist({ ...settings, max_working_side: checked ? 2048 : 0 })
              }
            />
          </div>

          <div className="flex items-center justify-between gap-4 py-3.5">
            <div className="space-y-1">
              <Label className="text-sm font-medium text-foreground">复用历史缓存</Label>
              <p className="text-xs text-muted-foreground">
                重复上传同一张海报时直接复用已验证缓存，大幅缩短等待时间
              </p>
            </div>
            <Switch
              checked={settings.reuse_caches}
              onCheckedChange={(checked) => persist({ ...settings, reuse_caches: checked })}
            />
          </div>

          <div className="flex items-center justify-between gap-4 py-3.5">
            <div className="space-y-1">
              <Label className="text-sm font-medium text-foreground">
                打包附带测试质检图（默认关闭）
              </Label>
              <p className="text-xs text-muted-foreground">
                关闭时仅导出 3D 视差与景深所需的图层、深度与光学遮罩，大幅缩小资源包体积；需要排查时也可在结果页「测试质检图」标签按需临时生成
              </p>
            </div>
            <Switch
              checked={settings.include_diagnostics}
              onCheckedChange={(checked) =>
                persist({ ...settings, include_diagnostics: checked })
              }
            />
          </div>

          <div className="flex items-center justify-between gap-4 py-3.5">
            <div className="space-y-1">
              <Label className="text-sm font-medium text-foreground">
                暗部/复杂群像主体云端补查（省成本模式）
              </Label>
              <p className="text-xs text-muted-foreground">
                默认关闭；艺术字标题补抠已默认随最佳配置开启，仅在复杂暗部人物漏抠时可开启此项
              </p>
            </div>
            <Switch
              checked={subjectAssistOn}
              onCheckedChange={(checked) =>
                persist({
                  ...settings,
                  subject_vision_assist: checked ? "cost_saver" : "off",
                })
              }
            />
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
