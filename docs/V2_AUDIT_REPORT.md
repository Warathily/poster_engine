# 海报自动解析引擎 V2 — 第一阶段：现有实现源码审计报告

> 审计基准：2026-12-05，基于工作区 `G:\闪卡\poster_engine\` 实际源码逐行核验，全部路径与行号均对应真实代码。

---

## 审计问题清单（按根因严重度排序）

### 1. 执行顺序颠倒，各模型独立以含文字原始海报为输入
- **涉及代码**：
  - `poster_engine/pipeline.py:114-119`：`run_depth(poster, image_rgb, ...)` 先在含文字的原图上估计深度，之后才调用 `run_ocr(...)`。
  - `poster_engine/layers/reconstructor.py:164-216`：`BiRefNetSubjectSegmenter.predict_alpha(image_rgb, ...)` 在第 170 行直接吃含文字原图，甚至早于第 216 行的文字抠图执行。
- **实际后果**：
  - 深度模型将高对比标题/发光字体误判为凸起或凹陷几何结构；
  - BiRefNet 将醒目的底部电影主标题（如《指环王》金色 `THE LORD OF THE RINGS`、《阿基拉》红色标题）直接吸入 Layer 1 主体层，导致后续不得不对 Layer 1 做二次补丁式擦除，仍留残边。

### 2. 三类文字遮罩语义混用，缺少独立维护与保存
- **涉及代码**：
  - `poster_engine/layers/reconstructor.py:235-237`：
    ```python
    text_poly_hole = _build_text_polygon_mask(h, w, filtered_ocr_boxes)
    if np.any(text_alpha > 0.15):
        text_poly_hole |= (text_alpha > 0.15).astype(np.uint8) * 255
    ```
- **实际问题**：
  - 将 **OCR 区域遮罩（`ocr_region_mask`）**、**像素级文字 Alpha 遮罩（`text_alpha_mask`）** 与 **文字背景移除遮罩（`text_removal_mask`）** 混为一谈；
  - 把松散的大 OCR 矩形整块交给 Big-LaMa 擦除，在标题背景包含精细物体（如《指环王》峡谷与小船、《少年派》船体绳结）时擦伤了文字周围本不该修改的真实像素。

### 3. Straight Alpha 与 Premultiplied Alpha 混用 + 半透明边缘未去背景色污染
- **涉及代码**：
  - `poster_engine/lab/multilayer_webgl.py:24-36`：`_encode_layer_data_uri` 直接调用 `cv2.resize(arr, (target_w, target_h), interpolation=cv2.INTER_AREA)` 对 Straight Alpha RGBA 缩放，导致 `alpha=0` 像素的隐藏 RGB 渗入半透明边缘产生杂色晕边。
  - `poster_engine/lab/multilayer_webgl.py:342-354`：使用 `gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)` 搭配 `gl.LINEAR` 采样且未开启 `UNPACK_PREMULTIPLY_ALPHA_WEBGL`，硬件双线性插值在边缘必然产生暗边/彩边。
  - `poster_engine/layers/reconstructor.py:333`：`text_rgba = np.concatenate([image_rgb, text_a_u8[:, :, None]], axis=-1)` 直接使用原图混合像素 `I = α·F + (1-α)·B` 作为文字层颜色，在半透明抗锯齿边缘叠回背景时会二次混入背景色（`α²·F + (1-α²)·B`），造成字边发灰或发暗。

### 4. 背景修复修改了不需要修复的区域
- **涉及代码**：
  - `poster_engine/layers/inpainting.py:142-145`（以及 `88-90`）：
    ```python
    soft = cv2.GaussianBlur((mask_u8 > 0).astype(np.float32), (5, 5), 1.0)[:, :, None]
    blended = out_arr.astype(np.float32) * soft + image_rgb.astype(np.float32) * (1.0 - soft)
    ```
- **实际后果**：对二值 `mask_u8 > 0` 直接做 5×5 高斯模糊会把 `mask_u8 == 0` 外部 2–3 像素的未遮挡原始像素也置为 `soft > 0`，导致非修复区的真实海报像素被 LaMa 缩放重采样结果轻微污染（零视差下产生不必要误差）。

### 5. LaMa 大面积主体擦除造成原始场景信息严重损失
- **涉及代码**：
  - `poster_engine/layers/reconstructor.py:243-260`：将整个 BiRefNet 主体区域（常占 40%–70% 画面，如《指环王》40.7%、《复仇者联盟4》58.5%）整块挖空交给 Big-LaMa 补全。
- **实际后果**：LaMa 面对大面积空洞只能生成低频灰雾，彻底丢失原图场景纹理；而 2.5D 视差最大位移仅约 `2.5%` 图宽（约 20–40 像素），真正露出的遮挡区仅为深度跳变边界附近的窄带（Local Disocclusion Band）。

### 6. 图层分辨率与坐标一致性审计结论
- **核验结果**：`reconstructor.py` 生成的各图层与 `image_rgb` 严格保持一致分辨率 `(W, H)` 与左上角原点坐标系；但 `multilayer_webgl.py` 在纹理下采样与 WebGL 混合阶段存在上述第 3 条 Alpha 规范缺陷，需在 V2 中一并根治。

---

## V2 增量改造目标对应表

| 审计缺陷 | V2 改造落点 |
| --- | --- |
| 执行顺序颠倒 | 第二阶段：**文字优先管线** — 先提取文字并生成 `text_free_scene`，再在无字工作图上执行深度估计与主体/LDI 分层 |
| 三类遮罩混用 | 第二阶段：独立输出并保存 `ocr_region_mask`、`text_alpha_mask`、`text_removal_mask` |
| Alpha 混用与字边杂色 | 第二阶段：文字层背景色去污染 + Premultiplied Alpha 安全缩放 + WebGL `UNPACK_PREMULTIPLY_ALPHA_WEBGL` + `blendFunc(ONE, ONE_MINUS_SRC_ALPHA)` |
| 非修复区被污染 | 第二阶段：`inpainting.py` 强制 `mask == 0` 处 `soft = 0.0`（逐像素 0 误差保留原图）并增加非修复区不可变断言 |
| LaMa 大面积毁坏场景 + 固定三层僵化 | 第三/四阶段：**LDI 深度感知可变分层（2–5 层 + 局部窄带遮挡补全 + 每层独立深度图 + DepthFlow 两阶段着色器）** |
