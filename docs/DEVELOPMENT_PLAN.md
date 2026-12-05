# Poster Intelligence Engine — 开发计划与环境审计

## 1. 本机实测环境（2026-12-04）

| 项目 | 实测结果 |
| --- | --- |
| 操作系统 | Windows |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU（6144 MiB 显存） |
| 显卡驱动 / CUDA | Driver `591.86` / CUDA `13.1` |
| 项目隔离环境 | `F:\CondaEnvs\poster_engine`（克隆自本机 `F:\CondaEnvs\pytorch`） |
| Python / PyTorch | Python `3.12.14` / PyTorch `2.13.0+cu126`（CUDA 可用） |
| 测试集 | `poster_dataset_download_kit/dataset/`（30/30 张海报已校验完整，含 `manifest.json` / `download_report.json`） |

## 2. 依赖选型与冲突规避策略

1. **Depth Anything V2 Small**：通过官方 HuggingFace `transformers` (`AutoImageProcessor` + `AutoModelForDepthEstimation`) 加载 `depth-anything/Depth-Anything-V2-Small-hf`。
2. **Depth Anything 3 Small**：直接克隆官方仓库 `ByteDance-Seed/depth-anything-3` 至 `third_party/depth-anything-3`，以 `--no-deps` 安装并补齐实际推理依赖（`einops`、`omegaconf`、`addict`、`huggingface_hub`、`safetensors`、`matplotlib`、`imageio`、`trimesh` 等），使用 PyTorch 原生 `F.scaled_dot_product_attention` 避免 Windows 下 `xformers`/`pycolmap` 编译冲突。
3. **PaddleOCR（多语言）**：安装 CPU 版 `paddlepaddle` + `paddleocr`，既可支持中/英/日海报文字检测与识别，又彻底避免 Windows 下 PyTorch CUDA DLL 与 Paddle GPU CUDA DLL 冲突，且不占用 RTX 3060 的 6 GB 显存。
4. **单模型显存管理**：`DepthModelManager` 保证任意时刻 GPU 仅驻留一个深度估计模型；切换模型时主动卸载旧模型、`gc.collect()` 并调用 `torch.cuda.empty_cache()`。
5. **Windows 中文路径兼容**：全部 OpenCV 读写封装为 `np.fromfile`/`cv2.imdecode` 与 `cv2.imencode`/`Path.write_bytes`；PaddleOCR 统一输入已解码的图像数组。

## 3. 分阶段里程碑

1. **阶段 1（基础设施）**：隔离环境、资源协议 v1.0、测试集管理模块（动态扫描 + SHA-256 + 完整性校验 + 单张/批量接口）。
2. **阶段 2（双深度模型）**：接入 DA2-Small 与 DA3-Small，实测单张海报 GPU 推理与 CPU 降级，验证原始深度数值方向、耗时与峰值显存。
3. **阶段 3（文字检测与保护遮罩）**：接入 PaddleOCR，支持中/英/日，分离检测与识别失败，导出原始 JSON、可视化与区域级羽化保护遮罩。
4. **阶段 4（深度后处理与真实视差）**：实现可独立开关的消融后处理管线（方向统一、分位截断、边缘感知平滑、主体轮廓保护、文字区域平面化/位移约束、羽化过渡、最大位移限制、平面降级）及真实基于深度图的视差渲染器。
5. **阶段 5（Poster Lab 实验室）**：基于 Gradio + 真实深度纹理驱动的 WebGL 视差预览组件，支持测试集浏览、上传、模型切换、消融参数调节、双方案对比与资源包导出。
6. **阶段 6（测试集评测）**：先对 6 类海报各选 1 张代表性样本执行 A/B/C/D 四组对照实验并记录真实耗时、显存、文字保护指标与人工评测表模板；支持一键扩展至全部 30 张海报。
