# 项目状态与源码上传说明

更新日期：2026-12-08。仓库：https://github.com/Warathily/poster_engine

## 当前目标与版本边界

近期目标：从原始海报提取标题、演员姓名、宣传语及演职员文字，保留原图字体外观，形成可编辑的独立透明图层。当前优先优化文字提取；深度估计、场景分层及视差渲染保留为已有能力。

- `v2.0.0`：2026-12-05 的本地历史里程碑，详见 `V2_MILESTONE_ARCHIVE.md`。
- 本次源码上传：包含该基线之后的 `poster_engine/typography/`、单张和批量文字提取脚本，以及实验室文字提取页签。
- 已新增电影主副标题专用流程，详见 `TITLE_EXTRACTION.md`；旧版全部文字引擎保留作对照。新流程仍需按实际海报验证，不标记为生产就绪。

## 本机硬件与运行环境

2026-12-08 实测：Intel Core i9-12900H、NVIDIA GeForce RTX 3060 Laptop GPU（6144 MiB）、系统可见物理内存约 15.80 GiB、显卡驱动 591.86。

历史运行环境记录为 Windows、Python 3.12.14、PyTorch 2.13.0+cu126，隔离环境路径为 `F:\CondaEnvs\poster_engine_venv`。此路径属于原开发电脑，不是其他机器的安装要求。现有 `requirements.txt` 不是精确锁文件。

旧版全部文字基线使用 Hi-SAM ViT-L TextSeg + HierText 双权重、CUDA FP16、PaddleOCR CPU；旧版 CLI 的 `ultra` 最多 12 块，旧实验室最多 10 块。新的主副标题 CLI 与实验室共用 `TitleProfile` 固定配置，不使用旧版质量档位；其语义模型与分块规则见 `TITLE_EXTRACTION.md`。没有将固定配置称为参数搜索证明的最优方案。

## 运行资源准备

在仓库根目录准备外部源码：

```powershell
git clone https://github.com/ymy-k/Hi-SAM.git third_party/Hi-SAM
```

按 [Hi-SAM 官方说明](https://github.com/ymy-k/Hi-SAM) 获取 SAM ViT-L 主干及 TextSeg、HierText 对应的 SAM-TS-L 权重，保存为代码实际读取的路径：

```text
models/hisam/sam_vit_l_0b3195.pth
models/hisam/sam_tss_l_textseg.pth
models/hisam/sam_tss_l_hiertext.pth
```

Hi-SAM 依赖和项目依赖需安装在所用 Python 环境中。PaddleOCR 和 LaMa 等模型还需要各自权重缓存或首次联网下载。当前 Hi-SAM 资源缺失时会自动回退到旧文字引擎，复现时必须核对结果中实际后端，不能仅依据 `ultra` 名称判断。

仅使用文字提取 CLI 时不需要运行深度模型。使用完整深度功能时，Depth Anything 3 外部源码来自 https://github.com/ByteDance-Seed/depth-anything-3.git，需按 `requirements.txt` 和原开发文档准备。

## 历史评测与已知问题

本机已有的 `outputs/typography_engine_30/typography_benchmark_report.md` 记录了 30 张历史评测。生成目录没有上传；下表是该文件的历史摘要，本次没有重新运行 GPU 评测。

| 指标 | 旧基线 | Hi-SAM ultra |
| --- | ---: | ---: |
| OCR 框命中比例 | 99.6% | 88.6% |
| 零视差重合成 PSNR | 32.62 dB | 34.71 dB |
| 文字笔画 MAE | 1.690 | 2.516 |
| 平均时间 | 4040 ms | 20962 ms |

历史新引擎峰值显存记录为 3124.5 MiB。框命中比例只要求框内有一定面积的提取像素，不是完整文字召回真值；重合成指标也不能证明提取层干净。不能据此声称新引擎全面优于旧基线。

已检查的问题：

1. 分割置信度经固定阈值拉伸后直接用作 Alpha，低置信度笔画可能变淡；大小字体使用同类后处理。
2. 多模型最大值融合缺少充分的误提取约束；已有结果中包括背景纹理进入文字层、标题缺笔画。
3. 颜色反解依赖修复背景，修复偏差会影响字边；颜色外扩还会改写部分低 Alpha 像素。
4. 分类依赖位置、尺寸及关键词规则，存在宣传语分为标题等错误。
5. 分类图层从阈值笔画的紧边界构建，边缘 Alpha 完整性需要专项校验。

## 下一阶段实施顺序

1. 将文字定位、局部高清分割、边缘 Alpha 估计分开；保留标题上下文，改善小字分块覆盖。
2. 字体可靠内部保留原图颜色，仅在边缘窄带去污染；背景补全作为独立功能。
3. 输出全部文字层及逐文字对象图层，保存原图位置；分类作为辅助信息，支持修正和合并拆分。
4. 增加框选补提取、擦除误提取、笔画修补等局部操作。
5. 先验收已有问题样本，再运行 30 张回归；检查漏笔画、误提取、黑白底色边、图层合并一致性和人工修正成本。

## 上传范围与授权说明

上传项目源代码、文档、数据集下载清单和脚本，以及原仓库已跟踪的 `text_stroke_net_v1.pt` 小模型及训练指标。保留原 Git 历史与 `v2.0.0` 标签。

按 `.gitignore` 排除海报原图、`third_party/`、Hi-SAM 大权重、`outputs/`、归档包和日志。本次没有选择或新增项目开源许可证；第三方源码、模型及海报资源分别遵守其原有条款。上传源码不代表取得这些外部资源的再分发授权。
