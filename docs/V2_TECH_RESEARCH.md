# 海报自动解析引擎 V2 — 第三阶段：开源替代技术调研与接入决策

> 基于 2026-12-05 实测硬件（Windows / NVIDIA GeForce RTX 3060 Laptop GPU 6144 MiB 显存，当前桌面已占 ~1.7 GB，可用 ~4.3 GB）与各项目官方仓库/HuggingFace 实查结果。

---

## 1. Qwen-Image-Layered

- **官方仓库**：`https://github.com/QwenLM/Qwen-Image-Layered`
- **官方权重**：`https://huggingface.co/Qwen/Qwen-Image-Layered`（已核查 `model_index.json`：`QwenImageLayeredPipeline`，含 `QwenImageTransformer2DModel` + `Qwen2_5_VLForConditionalGeneration` + `AutoencoderKLQwenImage` + `FlowMatchEulerDiscreteScheduler`，共 33 个文件，BF16 原始体积约 **15 GB**）
- **实查显存需求**：
  - 官方 BF16 推理需 **16–24 GB VRAM**（RTX 3090/4090 级）；
  - 社区 FP8 / GGUF 量化版仍需 **8–12 GB VRAM**（且需较长 50-step diffusion 耗时）。
- **本机 RTX 3060 6 GB 可行性结论**：
  - **无法在本机 6 GB 显存下安全跑通标准推理（直接 OOM）**；严格遵守“未实际运行的实验不得标记为成功”原则，本机测试不强行下载 15 GB 权重或伪造成功结论。
  - **工程接入策略**：在 `poster_engine/layers/qwen_layered_adapter.py` 中提供基于官方 `QwenImageLayeredPipeline` 接口的**规范适配层与显存前置体检（VRAM >= 12 GB 检查）**，当迁移至 16GB/24GB GPU 环境时可直接启用，而在 6 GB 本机环境清晰返回 `skipped_insufficient_vram` 诊断记录。

---

## 2. 3D Photography Using Context-Aware Layered Depth Inpainting (LDI)

- **官方仓库**：`https://github.com/vt-vl-lab/3d-photo-inpainting`（CVPR 2020）
- **核心算法思想**：
  1. 在连续深度图上通过深度不连续边缘（Depth Discontinuities）定位真实遮挡边界（occlusion boundaries）；
  2. 将场景沿深度跳变切分为多个前后景深层，**仅在被前景遮挡的局部窄带区域（Local Disocclusion Context）执行色彩与深度补全**，而非整块抹除整个前景主体；
  3. 每层保留自身的真实局部深度值，合成多视角时不丢失 90%+ 的原始场景细节。
- **本机可行性与 V2 接入方式**：
  - 经典仓库依赖较老的 PyTorch 1.x / CUDA 10 自定义网格权重，但核心 LDI 分层 + 局部遮挡窄带补全算法可完全基于本项目现有的 **DA2-Small / DA3-Small 深度 + Big-LaMa 局部窄带补全 + RGB Guided 软边缘（融合 SLIDE 思路）** 原生在 PyTorch 2.13 + CUDA 12.6 上高效实现，显存峰值仅 ~1.1 GB，单张 3–6 秒！

---

## 3. SLIDE（Single Image 3D Photography with Soft Layering and Depth-aware Inpainting）

- **官方资源**：Google Research ICCV 2021 Oral，项目页 `https://varunjampani.github.io/slide/`，论文 `arXiv:2109.01068`（官方未开源独立 GitHub 仓库）。
- **核心改进（相比硬切分 LDI）**：
  - 采用 **Soft Layering（软分层 Alpha 过渡）**：使用 RGB 引导软遮罩替代硬二值切分，保留发丝、树梢、雕塑轮廓与半透明边界；
  - **Depth-Aware Local Inpainting**：仅补全前后景边界处因视角移动真正会露出的窄带空洞（宽度由最大视差位移 `max_shift_px` 决定，通常 `1.5~2.0 × max_shift_px`），极大避免大面积补全伪影。
- **V2 融合落点**：直接融入 `poster_engine/layers/ldi_reconstructor.py`，实现 **LDI + SLIDE 软分层混合算法**（可变 2–5 层 + 仅补全 `1.8 × max_shift_px` 局部遮挡窄带 + 每层独立 16-bit 深度图）。

---

## 4. DepthFlow（BrokenSource/DepthFlow）

- **官方仓库**：`https://github.com/BrokenSource/DepthFlow`（AGPL-3.0，已直接查阅 `depthflow/resources/depthflow.glsl` 共 214 行官方着色器源码）
- **核心着色器技术要点（已核查源码）**：
  1. **两阶段粗到精光线步进（Two-stage Overshoot + Fine Reverse March）**：Stage 0 以较粗步长 `probe` 向前探测首次穿透深度表面，Stage 1 以精细步长 `quality` 反向精确定位交点，比固定步长线性 POM 显著减少边缘锯齿与深度悬崖撕裂；
  2. **稳态焦点平面（`steady` / `focus`）与 `safe = 1.0 - height` 安全起点**：围绕焦点平面做对称偏移并跳过空域采样，增强空间纵深稳定性；
  3. **多模式协同**：在 V2 中将 DepthFlow 的两阶段精确深度步进算法引入 **单层 POM 模式** 以及 **LDI 多层中每个空间图层的独立局部深度微视差**，同时保持文字图层 100% 刚性无扭曲。

---

## 5. V2 多模式架构选型总结

| 模式 | 适用海报类型 | 显存需求 | 核心优势 |
| --- | --- | :---: | --- |
| `single_pom`（保留并升级 DepthFlow 两阶段步进） | 极近景特写、纯平面/低景深海报、对照基准 | ~0.3 GB | 保留原图 100% 像素，无补全伪影 |
| `text_first_3layer`（第二阶段优化三层） | 单/双主角清晰居中实拍或动画海报 | ~1.6 GB | 先除字再做深度/主体，主体无文字残留、零字洞 |
| `ldi_depth_layers`（第三/四阶段 LDI+SLIDE 可变分层） | 风景、建筑、多层次远近景（如《指环王》《布达佩斯》《盗梦空间》） | ~1.1 GB | **按真实深度分层（2–5 层），仅补全局部窄带，不破坏原图场景，每层自带独立深度图** |
| `variable_rgba_psd`（See-through 多层 PSD） | 二次元角色立绘/番剧拆层 | 离线子进程 | 最多 23 层部件级 RGBA 刚性视差 |
| `qwen_image_layered`（预留规范适配器） | 未来 16–24 GB VRAM 环境端到端 RGBA 拆层 | ≥12–16 GB | 本机 6 GB 显存自动检测并明确标注受限跳过 |
