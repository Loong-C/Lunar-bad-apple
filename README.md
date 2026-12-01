# Lunar Bad Apple!!

一个用**月球表面地图**逐帧还原并播放经典黑白剪影动画 **Bad Apple!!** 的项目。

核心思路：将 Bad Apple!! 视频降采样并二值化为逐帧剪影图像，再从 NASA 高分辨率月球表面全图中寻找与每一帧视觉结构最相似的月表区域，最终将匹配出的月表图像串联成月球版 Bad Apple!! 视频。

---

## 目录结构

```text
Lunar-bad-apple/
├── prepare.py                    # Bad Apple!! 视频分帧、降采样与二值化脚本
├── preprocess.py                 # 月表彩色图与高程图的多分位数全分辨率二值化脚本
├── README.md
├── .gitignore
└── data/
    ├── bad-apple.mp4             # Bad Apple!! 原始视频 (512×384, 30 fps, 6573 帧)
    ├── bad-apple-img/            # 降采样并二值化后的逐帧 PNG (00001.png ~ 06573.png)
    ├── moon/
    │   ├── lroc_color_poles_8k.tif  # NASA CGI Moon Kit 8K 月表彩色纹理图 (8192×4096)
    │   └── ldem_16.tif              # NASA CGI Moon Kit LOLA 月表高程图 (5760×2880, float32 km)
    ├── moon-processed/           # 多分位数二值化后的全分辨率月表图（不降采样）
    │   ├── color/                # lroc_color_poles_8k_q05.png ~ q95.png (8192×4096)
    │   └── ldem/                 # ldem_16_q05.png ~ q95.png (5760×2880)
    └── moon-chosen/              # [后续阶段] 存放逐帧匹配选出的最像的月球表面图像
```

> 注：原始视频、8K 月表 TIFF 以及数千张帧图像体积较大，已在 `.gitignore` 中排除，仓库通过 `.gitkeep` 保留目录结构，可按下方说明快速获取与复现。

---

## 数据来源

1. **Bad Apple!! 原始影绘 PV**
   - 视觉原作：あにら（Anira），音乐：Alstroemeria Records（东方 Project 同人作品）
   - 获取源：[Internet Archive - bad-apple-pv_202307](https://archive.org/details/bad-apple-pv_202307)（原版 512×384, 30 fps）
   - 本地路径：`data/bad-apple.mp4`

2. **NASA CGI Moon Kit — 月表 8K 彩色地图与 LOLA 高程图**
   - 来源：[NASA Scientific Visualization Studio (SVS #4720) — CGI Moon Kit](https://svs.gsfc.nasa.gov/4720)（基于 LRO / LROC 与 LOLA 数据）
   - 彩色纹理图：
     - 直接下载：`https://svs.gsfc.nasa.gov/vis/a000000/a004700/a004720/lroc_color_poles_8k.tif`
     - 规格：8192×4096 RGB TIFF（约 48.3 MiB）
     - 本地路径：`data/moon/lroc_color_poles_8k.tif`
   - 高程 / 位移图（Displacement Map）：
     - 直接下载：`https://svs.gsfc.nasa.gov/vis/a000000/a004700/a004720/ldem_16.tif`
     - 规格：5760×2880（16 px/deg），32-bit float TIFF（约 63.3 MiB），像素值直接表示相对于 1737.4 km 参考球面的高程（单位：km，范围约 -8.98 km ~ +10.69 km）
     - 本地路径：`data/moon/ldem_16.tif`（若软件不支持浮点 TIFF，也可从同页下载 16-bit 无符号整型版本 `ldem_16_uint.tif`）

---

## 快速开始

### 1. 环境依赖

- Python 3.10+
- `opencv-python`
- `numpy`

```bash
pip install opencv-python numpy
```

### 2. 生成降采样二值化帧 (`prepare.py`)

确保 `data/bad-apple.mp4` 已就位后运行：

```bash
python prepare.py
```

默认行为：
- 读取 `data/bad-apple.mp4` 的全部帧（共 6,573 帧，30 fps）
- 转为灰度图后使用区域插值 (`cv2.INTER_AREA`) 降采样至 **128×96**（保持原视频 4:3 比例）
- 使用**带纯色帧保护的 Otsu 自适应阈值二值化**：
  - 对正常剪影帧自动采用 Otsu 算法确定最佳分割阈值；
  - 对纯黑/纯白或低对比度过渡帧（动态范围 `< 40` 或标准差 `< 12.0`）回退至固定阈值 `128`，避免压缩噪点被放大为雪花杂点
- 输出按顺序 5 位补零命名的纯黑白 PNG（像素值严格为 `0` 或 `255`）至 `data/bad-apple-img/`（`00001.png` ~ `06573.png`）

支持通过命令行参数自定义分辨率、帧率与二值化方式：

```bash
python prepare.py \
  --video data/bad-apple.mp4 \
  --output data/bad-apple-img \
  --width 128 \
  --height 96 \
  --method otsu \
  --threshold 128
```

若需要同时进行时间降采样（例如 15 fps），可指定 `--fps`：

```bash
python prepare.py --fps 15
```

### 3. 月表图多分位数二值化 (`preprocess.py`)

在不降采样的前提下，分别以多个分位数（默认 `5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95`）作为阈值对 `lroc_color_poles_8k.tif`（8192×4096）和 `ldem_16.tif`（5760×2880）进行二值化，保留不同明暗比例下的月海、高地与环形山纹理，分类保存至 `data/moon-processed/color/` 和 `data/moon-processed/ldem/`：

```bash
python preprocess.py
```

支持通过 `--quantiles` 自定义分位数列表：

```bash
python preprocess.py --quantiles 10 20 30 40 50 60 70 80 90
```

---

## 项目进度

- [x] 下载 Bad Apple!! 原始视频至 `data/`
- [x] 下载 NASA CGI Moon Kit `lroc_color_poles_8k.tif` 与高程图 `ldem_16.tif` 至 `data/moon/`
- [x] 编写 `prepare.py`，生成降采样二值化帧至 `data/bad-apple-img/`
- [x] 编写 `preprocess.py`，以多分位数全分辨率二值化月表图并分类输出至 `data/moon-processed/`
- [ ] 从月球表面地图中逐帧检索最相似区域并输出至 `data/moon-chosen/`
- [ ] 合成月球表面版 Bad Apple!! 视频并对齐音轨
