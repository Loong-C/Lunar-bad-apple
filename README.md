# Lunar Bad Apple!!

一个用**月球表面地图**逐帧还原并播放经典黑白剪影动画 **Bad Apple!!** 的项目。

核心思路：将 Bad Apple!! 视频降采样并二值化为逐帧剪影图像，再从 NASA 高分辨率月球表面全图中寻找与每一帧视觉结构最相似的月表区域，最终将匹配出的月表图像串联成月球版 Bad Apple!! 视频。

---

## 目录结构

```text
Lunar-bad-apple/
├── prepare.py                    # Bad Apple!! 视频分帧、降采样与二值化脚本
├── preprocess.py                 # 月表彩色图与高程图的多尺度金字塔 + 多分位数二值化脚本
├── match.py                      # GPU 加速多尺度月表匹配脚本（保留原图回切元数据）
├── render.py                     # 根据 matches.json 回切真实月表并合成带音轨视频脚本
├── README.md
├── .gitignore
├── output/                       # 渲染输出的视频文件（.gitignore 忽略大体积 MP4）
└── data/
    ├── bad-apple.mp4             # Bad Apple!! 原始视频 (512×384, 30 fps, 6573 帧)
    ├── bad-apple-img/            # 降采样并二值化后的逐帧 PNG (00001.png ~ 06573.png)
    ├── moon/
    │   ├── lroc_color_poles_8k.tif  # NASA CGI Moon Kit 8K 月表彩色纹理图 (8192×4096)
    │   └── ldem_16.tif              # NASA CGI Moon Kit LOLA 月表高程图 (5760×2880, float32 km)
    ├── moon-processed/           # 五级多尺度金字塔 × 11 档分位数二值化月表图（共 110 张）
    │   ├── manifest.json         # 记录全部 110 张图的精确二值化阈值与分布统计
    │   ├── color/
    │   │   └── s1/ s2/ s4/ s8/ s16/ # 8192×4096 ~ 512×256
    │   └── ldem/
    │       └── s1/ s2/ s4/ s8/ s16/ # 5760×2880 ~ 360×180
    └── moon-chosen/              # 按图源分离存放的逐帧匹配结果与回切元数据
        ├── color/                # 纯实拍月表 (LROC) 匹配帧与 matches.json
        └── ldem/                 # 纯高程地形 (LOLA) 匹配帧与 matches.json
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
- `torch`（建议 CUDA 版本以启用 GPU 加速）
- `tqdm`
- `matplotlib` / `Pillow`（仅预览对比图与读取 TIFF 头信息时需要）

```bash
pip install opencv-python numpy torch tqdm matplotlib pillow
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

### 3. 构建多尺度金字塔与多分位数二值化 (`preprocess.py`)

对 `lroc_color_poles_8k.tif`（8192×4096）和 `ldem_16.tif`（5760×2880）构建五级精确整除金字塔 `s1 / s2 / s4 / s8 / s16`（其中 `s1` 为原分辨率不降采样），并对每一尺度分别以 11 档分位数（`5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95`）作为阈值二值化，分类保存至 `data/moon-processed/{color,ldem}/s{scale}/`（共 110 张，约 25.3 MiB），同时生成阈值清单 `data/moon-processed/manifest.json` 供后续回切与对比度增强使用：

```bash
python preprocess.py
```

支持通过 `--scales` 与 `--quantiles` 自定义尺度与分位数列表：

```bash
python preprocess.py --scales 1 2 4 8 16 --quantiles 5 10 20 30 40 50 60 70 80 90 95
```

### 4. GPU 逐帧匹配与原数据记录 (`match.py`)

采用**两阶段由粗到精方案（支持零成本反色 + 水平镜像 + 连续任意角度旋转 + 断点续跑 + 阈值对比度增强）**，默认仅搜索 **`s1`**（实测 `s1` 即可包揽几乎全部最优匹配且耗时砍半），并通过 `--kind` 将 **实拍月表纹理（`color`）** 与 **高程地形（`ldem`）** 严格分开搜索与存放，避免成片画风割裂：
1. **Stage 1（全局 GPU 批量 FFT）**：为每个粗角度（默认每 `30°`，12 个角度）× 水平镜像构建三值旋转掩码模板 $T_\theta = W_\theta - 2 B_\theta \in \{-1, 0, +1\}$，单次 `irfft2` 同时求得精确有效区误差（`argmin`）与**零额外 FFT 成本的反色匹配**（`argmax`），保留每帧 Top-32 空间多样化候选；
2. **Stage 2（GPU 连续角度与位置精调）**：利用 `torch.nn.functional.grid_sample` 在原生二值图上对 Top-32 候选做 `±15°` 内 `1°` 细扫与局部平移 × `0.5°` 精调，最终精确回切原图无黑边；
3. **分块落盘与断点续跑**：每处理 `--chunk-size`（默认 `200`）帧原子写入一次 `data/moon-chosen/<kind>/matches.json`，支持随时中断后用 `--resume` 接续；
4. **基于二值化阈值的真实月表增强**：每帧元数据保存精确 `threshold`，`crop_real_lunar_patch()` 默认以该阈值为中心施加纹理保留型幂次 S 曲线（`--real-tone threshold`，`--tone-gamma 0.55`，也可切回 `raw`）。

```bash
# 仅跑纯实拍月表 (color, s1)，支持断点续跑 -> data/moon-chosen/color/
python match.py --kind color --all --resume

# 仅跑纯地形高程 (ldem, s1)，支持断点续跑 -> data/moon-chosen/ldem/
python match.py --kind ldem --all --resume

# 两者分别独立匹配（--kind both 为默认，互不混排）
python match.py --kind both --start 1150 --end 1269 --resume

# 如需同时搜索多尺度金字塔，可显式指定 --scales
python match.py --kind color --scales 1 2 4 8 16 --frame 01000.png
```

`data/moon-chosen/<kind>/matches.json` 为每帧保留了可直接无黑边旋转回切真实月表原图的完整几何与阈值元数据：
- `source_map`：`data/moon/lroc_color_poles_8k.tif` 或 `data/moon/ldem_16.tif`
- `orig_cx`, `orig_cy`, `orig_w`, `orig_h`：原始高分辨率月表图上的精确切片中心与尺寸
- `angle`, `flip_h`, `inverted`：连续旋转角（度）、水平镜像标志、极性反色标志
- `threshold`, `threshold_unit`：命中图对应的精确二值化阈值（灰度值或高程 km），供后期纹理保留对比度增强使用
- `binary_map`, `map_kind`, `scale`, `quantile`, `cx`, `cy`, `error`, `accuracy`

### 5. 回切真实月表并合成带音轨视频 (`render.py`)

读取 `data/moon-chosen/<kind>/matches.json`，直接从原始 NASA 8K 彩色图或高程图无黑边旋转回切每一帧，应用阈值对比度增强，并通过 `ffmpeg` 压制 H.264 MP4 并按帧区间精准对齐 `data/bad-apple.mp4` 原片音轨：

```bash
# 渲染 1920×1080 Full HD 极简成品展示版（左侧 1360×1020 纯净高清实拍月表，右侧原片小屏 + 光学准星全月定位 + 瑞士网格遥测）
python render.py --kind color --layout showcase --output output/lunar_bad_apple_color_showcase_1080p.mp4

# 渲染纯实拍月表版（可加 --hud 叠加实时月球经纬度与准确率）
python render.py --kind color --hud --output output/lunar_bad_apple_color.mp4

# 渲染纯高程地形版
python render.py --kind ldem --hud --output output/lunar_bad_apple_ldem.mp4

# 渲染三联对比版：原片 | 纯实拍月表 (color) | 纯地形高程 (ldem)
python render.py --layout compare-kinds --start 1150 --end 1269 --output output/pilot_color_vs_ldem.mp4
```

---

## 全片实测成绩（6,573 帧 · 30 fps · RTX 4060 Ti · `s1`）

| 版本 | 匹配帧数 | 全片平均准确率 | 准确率范围 | 镜像帧占比 | 反色帧占比 | 匹配耗时 | 成片输出 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1080p 横屏成品展示版 (`color`)** | 6,573 / 6,573 | **`90.93%`** | `71.97% ~ 100.00%` | `48.9%` (3,211) | `56.2%` (3,694) | 渲染 `3.1 min` | `output/lunar_bad_apple_color_showcase_1080p.mp4` |
| **纯实拍纹理版 (`color`)** | 6,573 / 6,573 | **`90.93%`** | `71.97% ~ 100.00%` | `48.9%` (3,211) | `56.2%` (3,694) | `85.8 min` | `output/lunar_bad_apple_color.mp4` (`_hud.mp4`) |
| **纯地形高程版 (`ldem`)** | 6,573 / 6,573 | **`92.97%`** | `75.50% ~ 100.00%` | `48.2%` (3,167) | `52.9%` (3,476) | `53.7 min` | `output/lunar_bad_apple_ldem.mp4` (`_hud.mp4`) |
| **双版本三联对比** | 6,573 / 6,573 | — | — | — | — | 渲染 `< 30 s` | `output/lunar_bad_apple_compare_kinds.mp4` |

---

## 项目进度

- [x] 下载 Bad Apple!! 原始视频至 `data/`
- [x] 下载 NASA CGI Moon Kit `lroc_color_poles_8k.tif` 与高程图 `ldem_16.tif` 至 `data/moon/`
- [x] 编写 `prepare.py`，生成降采样二值化帧至 `data/bad-apple-img/`
- [x] 编写 `preprocess.py`，构建五级多尺度金字塔并多分位数二值化输出至 `data/moon-processed/{color,ldem}/s*/`
- [x] 编写 `match.py`，实现 GPU 两阶段 `s1` 匹配（`color`/`ldem` 严格分离、任意角度旋转、镜像、反色、断点续跑与阈值记录）
- [x] 编写 `render.py`，支持无黑边旋转回切真实月表、阈值对比度增强、月球经纬度 HUD 与原片音轨对齐
- [x] 完成全片 6,573 帧纯 `color` 与纯 `ldem` 双版本匹配并渲染全部 3 分 39 秒完整版月球表面 Bad Apple!! 视频
