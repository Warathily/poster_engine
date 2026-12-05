# Poster Intelligence Engine V2.0.0 里程碑归档记录

- **归档版本**：`v2.0.0`（资源协议保持向下兼容 `v1.0.0` + V2 扩展字段）
- **归档日期**：`2026-12-05`
- **运行硬件**：Windows + NVIDIA GeForce RTX 3060 Laptop GPU（6144 MiB 显存，CUDA 12.6 / Driver 591.86）
- **Python 环境**：`F:\CondaEnvs\poster_engine_venv`（Python 3.12.14，PyTorch 2.13.0+cu126，Gradio 6.33.0，PaddleOCR 3.8.0 CPU-only `enable_mkldnn=False`）

## 1. 本次归档核心能力基线

1. **文字优先因果分层（Phase 2）**
   - 独立维护 `ocr_region_mask`、`text_alpha_mask`、`text_removal_mask`，仅沿大标题真实笔画窄带生成 `text_free_scene_rgb`。
   - 严格非遮罩零篡改：`inpainting.py` 改用向内 `distanceTransform` 羽化并锁定 `mask == 0` 原始像素，**30/30 张海报 `non_mask_max_diff == 0`**。
   - 文字层去背景色溢 + 透明边缘颜色外扩，消除半透明边缘暗环。
   - 深度估计、BiRefNet 主体分割与 LDI 空间分层均严格运行于 `text_free_scene_rgb`，彻底杜绝标题渗入空间层。
   - 修复 `title_rescue.py` 在低对比度常规单词旁误检雕像石纹的缺陷，同时保留 `04_dark`/`06_dune`/`29_truman_show` 宽字距标题字母补救。

2. **LDI + SLIDE 深度感知可变多层与 DepthFlow WebGL 渲染（Phase 3 & 4）**
   - 自适应一维多阈值 Otsu 空间分层（1–4 空间层 + 刚性文字层 = 2–5 层 RGBA），RGB 引导滤波贴合真实轮廓。
   - LDI 局部窄带遮挡补全（基于最大视差位移 `~2×max_shift` 仅补全边缘揭示带，并阻断前景色彩渗入）。
   - 每个空间层独立携带平滑外推的 16-bit 深度贴图；文字层严格刚性保护（`is_rigid=True`）。
   - WebGL 端全面切换至 **Premultiplied Alpha** 缩放与混合，并接入 DepthFlow 两阶段粗-精光线步进着色器。
   - 保留单层 POM 模式、BiRefNet 文字优先三层模式、See-through 二次元多层 PSD 模式，支持 `auto` 自动路由与人工切换。

3. **开源替代技术实机评估结论**
   - `Qwen-Image-Layered`：已按官方 `QwenImageLayeredPipeline` 规范实现硬件守卫适配器 [qwen_layered_adapter.py](file:///G:/闪卡/poster_engine/layers/qwen_layered_adapter.py)；实测 RTX 3060 6 GB（可用 5.00 GB）不满足 10–16 GB 显存要求，诚实标记 `skipped_insufficient_vram`，待高显存机器/云端 GPU 节点再行启用。

## 2. 实测验收基线（不可篡改参考）

### 《指环王》（`02_lotr_fellowship`）Bad Case 对比
- `legacy_3layer`：PSNR `32.79 dB` | SSIM `0.9660` | MAE `1.475` | 笔画 MAE `1.633`
- `text_first_3layer`：PSNR **`38.76 dB`** | SSIM **`0.9850`** | MAE **`0.538`** | 笔画 MAE **`0.423`**
- `ldi_depth_layers`（5 层）：PSNR **`38.05 dB`** | SSIM **`0.9831`** | MAE **`0.632`** | 笔画 MAE **`0.446`**

### 30 张海报全量回归均值（`yaw=+10°`, `max_shift_ratio=0.025`）
- `legacy_3layer`：PSNR `28.57 dB` | SSIM `0.9514` | MAE `2.656` | 文字区 MAE `13.226` | 笔画 MAE `4.609`
- `text_first_3layer`：PSNR **`30.95 dB`** (+2.38 dB) | SSIM **`0.9690`** | MAE **`1.508`** (-43%) | 笔画 MAE **`1.696`** (-63%) | 非遮罩零篡改 `30/30`
- `ldi_depth_layers`：PSNR **`30.68 dB`** (+2.11 dB) | SSIM **`0.9663`** | MAE **`1.633`** (-39%) | 笔画 MAE **`1.706`** (-63%) | 平均 `4.53` 层 | 非遮罩零篡改 `30/30`
- 全程峰值显存：`1602.6 MiB`（RTX 3060 6 GB 零 OOM）

## 3. 归档产物位置
- **本地 Git 里程碑标签**：`v2.0.0`（位于 `G:\闪卡\.git`）
- **自包含归档压缩包**：`G:\闪卡\archives\poster_engine_v2.0.0_20261205.zip`
- **校验清单**：`G:\闪卡\archives\poster_engine_v2.0.0_20261205_manifest.json`
- **评测证据目录**：
  - `outputs/evaluations/lotr_v2_badcase/`
  - `outputs/evaluations/v2_regression_30/`

## 4. 下一步演进建议（供下阶段立项参考）
1. **收藏卡实时渲染引擎对接（材质与光学特效层）**：基于当前已固化的多图层 RGBA + 独立 16-bit 深度 + 文字 Alpha 遮罩，叠加烫金/镭射全息高光（仅作用于文字 Alpha 或主体边缘）、亚克力折射/厚度边框、物理陀螺仪/光影反射。
2. **批量生产管线与资产包一键导出**：针对全量海报批量生成标准 V2 Asset Bundle（WebGL / Three.js / Unity / 客户端可直接消费的统一 `asset_manifest.json` + 压缩纹理）。
3. **语义分析与高显存扩展**：接入 DeepSeek 视觉/语义策略选择，或在 ≥16 GB GPU 环境下启用 `Qwen-Image-Layered` 进行端到端对比评测。
