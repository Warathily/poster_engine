# 电影主副标题提取

关联任务：[Issue #1](https://github.com/Warathily/poster_engine/issues/1)。

## 范围与入口

仅凭输入海报图像自动判断电影主标题和可见副标题，不要求填写片名，也不读取测试集片名来指导识别。演员表、主创名单、宣传语、日期、奖项和平台标识不属于输出。小字号本身不是排除依据，电影副标题仍保留。

```powershell
python scripts/run_title_single.py --input "海报文件的实际路径"
```

输入也可为测试集的精确 `asset_id`，如 `02_lotr_fellowship`。可通过 `--output-dir` 指定输出目录。实验室第 5 页签为新的主副标题流程，第 6 页签保留旧版全部文字作对照。

## 固定本机配置

- RTX 3060 Laptop 6 GB，CUDA，单图顺序执行。
- 语义定位：`Qwen/Qwen3-VL-2B-Instruct`，固定修订 `89644892e4d85e24eaac8bacfd4f463576704203`，NF4 双重量化、FP16 计算、SDPA；关闭需要 Triton 的自动 kernels。
- 图像语义先读取最长边 896 像素的全图，再读取最长边 1008 像素的标题区域放大图；两次输出原文及修订写入报告。放大步骤不会默默删除全图已发现的副标题。
- 定位模型卸载后，执行 PaddleOCR CPU 局部文本核验，再加载 Hi-SAM ViT-L。主标题融合 TextSeg 与 HierText，副标题使用 HierText。
- 超大标题裁剪按 1024 像素分块、192 像素重叠，最多 12 块；不对整张海报的演员表分块。
- Hi-SAM 卸载后加载 `hustvl/vitmatte-small-composition-1k`（修订 `6a58ad7646403c1df626fbd746900aec7361ea1d`），使用自动生成的三值图在 12 像素未知带内估计 Alpha。每次最多处理 1024 像素裁块，保持原始分辨率。
- 对颜色分布紧凑且与背景反差很强的字体，恢复与已确认笔画相连的同色像素，补回分割断笔，不填平字母内孔。
- 字体内部使用原图颜色，边缘反解前景色；仅给完全透明像素外扩颜色，不改写已有半透明边缘。

安装新增依赖：`python -m pip install -r requirements-title.txt`。首次运行下载约 4 GB 的语义模型原始权重（加载时量化）及约 103 MB 的 Alpha 模型；缓存不进入 Git。Hi-SAM 源码和三份权重仍需按 `PROJECT_STATUS.md` 准备。模型来源：[Qwen 官方模型](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)、[Hi-SAM](https://github.com/ymy-k/Hi-SAM)、[ViTMatte](https://huggingface.co/hustvl/vitmatte-small-composition-1k)；量化实现：[Transformers bitsandbytes](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes)。

## 定位与失败边界

不能将语义模型的近似矩形当作精确文字轮廓。局部 OCR 将已识别文字与模型给出的主副标题文本进行明确的大小写、空格和标点归一化比较，以收紧副标题并排除附近的非片名文字；这只是自然语言转录匹配，不推断字段或键名。

副标题局部 OCR 覆盖不足时停止导出，不用演员表或宣传语顶替。模型结构错误、主标题未确认、同角色定位框重复、缺少 CUDA/权重或分块上限不足时也明确失败。主副标题矩形可因字形装饰相交，像素归属在 OCR 对齐后拆分。自动语义判断仍会出错；正常导出不代表已经通过人工画质验收。

## 输出

默认目录：`outputs/movie_titles/<海报文件名主体>/`。

- `title_rgba.png`、`subtitle_rgba.png`、`combined_rgba.png`：原图大小的主、副标题和合并层；没有副标题时副标题层透明。
- `located_titles.png`：定位叠加图。
- `preview_white.png`、`preview_black.png`、`preview_checker_dark.png`：底衬检查图。
- `title_closeup.png`：标题局部原图、浅底、深底纵向对比。
- `title_manifest.json`：源图哈希、坐标、相对路径、原始语义响应、局部 OCR、配置、时间和显存。

Straight Alpha RGBA，同原图坐标系；源图只读。本流程不生成无字场景图，也不重新生成字体；被前景遮挡的字形不会凭空补画。

## 验证

```powershell
python -m unittest discover -s tests -v
python scripts/verify_movie_titles.py
```

GPU 脚本对已有四张问题海报检查转录、副标题保留、图层不重复和《指环王》的宣传语/演员表排除区域；这不是像素级抠图真值评测。必须继续检查 `title_closeup.png` 的缺笔画和色边。

浏览器测试使用真实 Chrome 和运行于 `127.0.0.1:7861` 的实验室：`python tests/title_ui_smoke.py`。点击第 5 页签、运行提取、检查结果和实际下载 ZIP；截图与控制台记录保存至 `outputs/title_validation/browser/`。
