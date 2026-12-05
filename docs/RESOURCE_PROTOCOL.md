# Poster Intelligence Engine — 海报解析资源协议（v1.0.0）

## 1. 设计目标

本协议定义海报自动解析引擎输出的标准化资源包（Asset Bundle）格式，用于将解析阶段与独立实时收藏卡渲染引擎解耦。协议遵循：

1. **只读源保护**：原始测试集与用户上传源文件永不覆盖；所有派生资源输出到独立目录 `outputs/assets/<asset_id>/`。
2. **明确空间与深度语义**：统一像素坐标系、深度方向、深度数值范围与遮罩语义，杜绝不同模型间方向混淆。
3. **消融与可追溯**：完整保留原始浮点深度、原始 OCR 输出、后处理配置参数、处理报告与耗时/显存记录。
4. **可扩展与可版本化**：`protocol_version = "1.0.0"`，并为 SAM 2、Alpha Matting、LaMa、多图层重建、语义分析与自动策略选择预留独立字段。

---

## 2. 目录结构规范

单张海报在某一运行配置下的资源包位于 `<bundle_dir>/`（默认 `outputs/assets/<poster_id>_<slug>/<run_id>/`）：

```text
<bundle_dir>/
├── source/
│   └── original.<ext>                 # 原始海报工作副本（逐字节复制，不重新压缩）
├── depth/
│   ├── raw_depth.npy                  # 原始模型浮点深度 float32, shape=(H, W)（对齐原图分辨率）
│   ├── raw_depth_vis.png              # 原始深度伪彩可视化（uint8 RGB, 标注方向）
│   ├── refined_depth_float.npy        # 统一方向+校正后的归一化近度图 float32 in [0.0, 1.0]
│   ├── refined_depth_16bit.png        # 校正后 16 位无符号灰度深度贴图 uint16 in [0, 65535]
│   └── refined_depth_vis.png          # 校正后深度伪彩可视化（uint8 RGB）
├── ocr/
│   ├── ocr_raw.json                   # PaddleOCR 原始输出与检测/识别失败明细
│   ├── ocr_vis.png                    # 文字多边形与识别结果可视化（uint8 RGB）
│   ├── text_mask_hard.png             # 文字多边形扩展二值保护区（uint8, 0 或 255）
│   └── text_mask_soft.png             # 带羽化过渡的文字保护权重遮罩（uint8, 0~255）
├── preview/
│   ├── parallax_left.png              # 左侧观察角真实视差渲染图
│   ├── parallax_center.png            # 正视角参考图
│   ├── parallax_right.png             # 右侧观察角真实视差渲染图
│   ├── parallax_up.png                # 上俯仰角真实视差渲染图
│   ├── parallax_down.png              # 下俯仰角真实视差渲染图
│   └── parallax_grid.png              # 多角度视差拼接预览图
├── asset_manifest.json                # 资源描述文件（供渲染引擎读取的主协议文件）
└── processing_report.json             # 完整处理报告（耗时、显存、警告、降级状态、消融参数）
```

---

## 3. 统一坐标系与数值规范

### 3.1 图像尺寸与像素坐标系
- 所有导出图像（`refined_depth_16bit.png`、`text_mask_soft.png`、`raw_depth.npy` 等）均与工作副本 `source/original.<ext>` 保持 **完全一致的分辨率 `(W, H)`**，不进行裁切或强行拉伸。
- 像素坐标系采用标准图像坐标系：
  - 原点 `(0, 0)` 位于左上角；
  - `x ∈ [0, W - 1]` 向右递增，`y ∈ [0, H - 1]` 向下递增；
  - 归一化 UV 坐标 `u = x / (W - 1) ∈ [0, 1]`，`v = y / (H - 1) ∈ [0, 1]`（WebGL 采样时如使用左下角原点则由着色器做 `1.0 - v` 翻转）。

### 3.2 统一深度语义（Closeness / Normalized Disparity）
不同深度估计模型的原始输出类型和方向不同：
- **Depth Anything V2 Small (`depth-anything/Depth-Anything-V2-Small-hf`)**：相对逆深度（disparity），原始数值 **越大越近**（`near_is_larger = true`）。
- **Depth Anything 3 Small (`depth-anything/DA3-SMALL`)**：相对距离深度（positive relative depth），原始数值 **越小越近**（`near_is_larger = false`，对应官方 `1 / depth` 转换）。

协议规定所有**校正后导出深度**统一转换为 **归一化近度（Normalized Closeness）**：
- `refined_depth_float.npy`：`float32`，范围 `[0.0, 1.0]`
  - **`1.0` = 最近前景（near plane，最大正向视差）**
  - **`0.0` = 最远背景（far plane，最小/负向视差）**
- `refined_depth_16bit.png`：`uint16` 单通道 PNG，范围 `[0, 65535]`
  - 映射关系：`uint16 = round(clip(closeness, 0.0, 1.0) * 65535)`
  - 解码关系：`closeness = uint16 / 65535.0`
- 原始输出 `depth/raw_depth.npy` 保持模型原生浮点值不做方向翻转，并在 `asset_manifest.json` 的 `depth.raw_space` 字段中明确标注 `depth_type` 与 `near_is_larger`。

### 3.3 文字保护遮罩语义
- **重要声明**：第一阶段文字遮罩由 PaddleOCR 检测多边形经外扩与羽化生成，表示**区域级文字保护权重（region-level protection mask）**，**不是**像素级文字笔画 Alpha 遮罩（像素级 Alpha Matting 为后续扩展接口）。
- `ocr/text_mask_soft.png`：`uint8` 单通道灰度图，范围 `[0, 255]`
  - `255`（权重 `1.0`）：强文字保护区，在深度后处理中施加局部平面化/刚性位移约束；
  - `1..254`（权重 `w ∈ (0, 1)`）：羽化过渡带，平滑混合文字保护深度与背景连续深度，防止视差撕裂；
  - `0`（权重 `0.0`）：非文字区域。

### 3.4 平面降级策略（Flat Fallback）
当深度输出出现以下异常时，引擎在报告中记录 `fallback_to_flat = true` 及具体原因，并可输出恒定平面深度图（默认 `0.5`）：
- 原始深度包含大量 `NaN/Inf` 或有效像素不足；
- 深度动态范围退化（例如 `p98 - p2` 过小）；
- 文字覆盖面积极高或文字区域深度剧烈撕裂且用户/策略启用了自动降级。

---

## 4. `asset_manifest.json` 核心字段

```json
{
  "protocol_version": "1.0.0",
  "asset_id": "01_interstellar",
  "created_at": "2026-12-04T10:00:00+08:00",
  "source": {
    "original_filename": "01_interstellar.jpg",
    "relative_path": "source/original.jpg",
    "sha256": "...",
    "width": 1381,
    "height": 2015,
    "format": "JPEG",
    "color_mode": "RGB",
    "bytes": 465528,
    "dataset_meta": {}
  },
  "coordinate_system": {
    "origin": "top_left",
    "x_axis": "right",
    "y_axis": "down",
    "uv_range": [0.0, 1.0]
  },
  "depth": {
    "model_key": "da2_small",
    "model_id": "depth-anything/Depth-Anything-V2-Small-hf",
    "raw_file": "depth/raw_depth.npy",
    "raw_vis_file": "depth/raw_depth_vis.png",
    "raw_space": {
      "depth_type": "relative_disparity",
      "near_is_larger": true,
      "is_metric": false,
      "min": 0.0,
      "max": 1.0
    },
    "refined_float_file": "depth/refined_depth_float.npy",
    "refined_16bit_file": "depth/refined_depth_16bit.png",
    "refined_vis_file": "depth/refined_depth_vis.png",
    "refined_space": {
      "encoding": "uint16_normalized_closeness",
      "range": [0, 65535],
      "near_value": 65535,
      "far_value": 0,
      "fallback_to_flat": false,
      "fallback_reason": null
    }
  },
  "text_protection": {
    "engine": "paddleocr",
    "mask_semantics": "region_polygon_soft_protection_not_pixel_alpha",
    "raw_file": "ocr/ocr_raw.json",
    "vis_file": "ocr/ocr_vis.png",
    "hard_mask_file": "ocr/text_mask_hard.png",
    "soft_mask_file": "ocr/text_mask_soft.png",
    "detected_boxes": 0,
    "recognized_boxes": 0,
    "recognition_failed_boxes": 0,
    "text_coverage_ratio": 0.0
  },
  "parallax_preview": {
    "max_shift_ratio": 0.025,
    "depth_strength": 1.0,
    "views": {}
  },
  "extensions": {
    "sam2_subject_segmentation": null,
    "text_alpha_matting": null,
    "lama_inpainting": null,
    "multi_layer_reconstruction": null,
    "deepseek_semantic_analysis": null,
    "auto_render_strategy": null
  }
}
```
