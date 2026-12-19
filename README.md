# StarItem — Linux Port Version

[![License: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Model: CC BY-NC-SA 4.0](https://img.shields.io/badge/model-CC%20BY--NC--SA%204.0-orange.svg)](LICENSE-MODEL.md)
[![Upstream](https://img.shields.io/badge/upstream-TheFlareStar-Re%2FStarItem-blue.svg)](https://github.com/TheFlareStar-Re/StarItem)

**输入一个物品名，生成 Minecraft 风格的 16×16 物品贴图。** 每次出四张，挑喜欢的保存成 PNG。

这是 [TheFlareStar-Re/StarItem](https://github.com/TheFlareStar-Re/StarItem)（Rust + egui，仅 Windows x64）的**非官方 Linux 移植版**，
用 Python 3 + onnxruntime + Tkinter 重写，面向 Proot / Termux / 普通 Linux 桌面。
模型权重仍是上游 SIC-1.2 原样文件（从 `StarItem_SIC-1.2.exe` 中提取并做过 SHA-256 校验）。

> 仓库名沿用原作者仓库名 `StarItem` 加后缀 `Linux Port Version`：`UNSA-studio/StarItem-Linux-Port-Version`。
> 许可与署名见 [NOTICE.md](NOTICE.md)。

![StarItem Linux 界面](docs/screenshot.jpg)

## 特性

- 一个 `staritem.sh` 启动，不需要显卡，CPU 推理（AX86 / ARM64 均可）。
- 中文、英文都可以输入：`红宝石镐`、`golden crown`、`闹钟`、`潜水艇`。
- 每次出四张 16×16 透明背景 PNG，可逐个保存或一键全存。
- 与上游逐项一致的能力：
  - **引导强度**（默认 5.5）、**步数**（默认 30）、**随机种子**、**名称补全**
  - **画风**：手绘 0.0 ↔ 合成 1.0（`src_mix`），或自动
  - **网络**：自动 / Mo（`unet.onnx`）/ Jang（`unet_names.onnx`）/ 接力（前 20% 步数 Mo，其后 Jang）
  - **参考图**：透明背景直接抠 / 纯色背景边界抠 / 实拍照片用 U²-Net（`matting.onnx`）抠主体；
    「变化幅度」「跟随颜色」与原版一致
  - 同样输入 + 同样种子 = 同样 16×16 像素（与上游参考实现逐像素比对通过）

## 安装

需要：Python 3.10+（已在 3.12 上验证）、以下 Python 包：

```bash
pip install numpy onnxruntime tokenizers pillow
apt-get install -y python3-tk python3-pil.imagetk   # Debian/Ubuntu（Proot 里同样适用）
```

需要 CJK 字体显示中文，Debian/Ubuntu 可装 `fonts-noto-cjk`；没有图形显示时脚本会用 `Xvfb` 起一个虚拟屏。

### 1. 获取模型文件（约 570 MB，不放进仓库）

把 `unet.onnx`、`unet_names.onnx`、`text_encoder.onnx`、`tokenizer.json`、`aliases.json`、
`known_names.json`、`manifest.json`、`matting.onnx`（可选）放进同一个目录，默认读取：
`/sdcard/StarItem-Linux/models`（也可用环境变量 `STARITEM_MODELS` 或 `--models` 指定）。

> ⚠️ 上游仓库 **不带模型权重**（`.gitignore` 里有 `*.onnx`，GitHub Releases 目前也是空的），
> 权重通过官网的下载页分发（夸克网盘 / OneDrive，都是约 511 MB 的单独模型包或 605 MB 的客户端 exe）。

模型获取来源（任选）：

1. **官网下载页** —— <https://item.star117.dev> 的「下载模型 约 511 MB」/「下载客户端 约 605 MB」。
   中文版跳夸克网盘，英文版跳 OneDrive。拿到的是单独的模型包时直接解到 `/sdcard/StarItem-Linux/models`；
   拿到的是 exe 时用下面的 `extract_from_exe.py` 提取。
2. **手头的 `StarItem_SIC-1.2.exe`**（或从网盘拿到的 exe）—— 本地提取 + SHA-256 校验：
   ```bash
   python3 scripts/extract_from_exe.py /path/to/StarItem_SIC-1.2.exe --out /sdcard/StarItem-Linux/models
   ```
3. **`scripts/fetch_models.sh`** —— 它先用本地已有模型目录，找不到才会去试 GitHub Release（多半会是空的），
   最后会提示你上面的官方下载地址。**不要指望它自动下到模型**，因为上游根本没往 GitHub 发 Release。

模型清单与 SHA-256 仍以 `models/manifest.json` 为准（来自上游 `client/models/manifest.json`）；
脚本在提取时用它声明的 `size` 与 `sha256` 做校验。完整的模型包还包含 `coverage.json`
（每个日常物品的训练贴图数）和 `matting.onnx`（参考照片抠主体用），这两个是可选项，缺了也能跑。

### 2. 运行

```bash
./staritem.sh                       # 图形界面（详情见下）
./staritem.sh "红宝石镐"             # 命令行生成
./staritem.sh "golden crown" --seed 7 --count 4
./staritem.sh cli --search camera   # 搜索已知物品名
```

或者直接调用模块：

```bash
export STARITEM_MODELS=/sdcard/StarItem-Linux/models
python3 -m staritem                 # 图形界面
python3 -m staritem cli "红宝石镐"   # 命令行
```

## 高级 CLI：`staritem-adv`（详细参数 + 风格保留）

```bash
./staritem.sh adv generate "红宝石镐" --steps 30 --guidance 5.5 --style 0.0 --network relay
./staritem.sh adv generate "红宝石镐" --seed 7 --save-style forest.gpl     # 存风格（GIMP 调色板）
./staritem.sh adv generate "木盾" --style-file forest.gpl                  # 复用风格（锁调色板）
./staritem.sh adv generate "木盾" --palette "a8322b f4e1c1" --palette-lock 0.9
./staritem.sh adv style show forest.gpl
./staritem.sh adv style convert forest.toml forest.hex
./staritem.sh adv style extract 我的.gpl sprite-out/        # 从已有贴图取主色
./staritem.sh adv doctor
```

**风格文件不用 JSON**，按扩展名识别：

| 格式 | 扩展名 | 用途 |
|---|---|---|
| TOML | `.toml` | 完整档案（画风/网络/引导/步数/种子/调色板），零依赖，推荐 |
| YAML | `.yaml` `.yml` | 完整档案（需 PyYAML） |
| INI | `.ini` `.cfg` | 完整档案（`[style]` 段） |
| GIMP Palette | `.gpl` | 调色板（GIMP / Aseprite 可直接导入；参数放 `# staritem:` 注释） |
| JASC-PAL | `.pal` `.jasc` | 调色板 |
| Lospec HEX | `.hex` | 调色板（一行一个 rrggbb） |

完整参数与用法见 **[docs/ADVANCED_CLI.md](docs/ADVANCED_CLI.md)**。

## 图形界面

选项与上游一致（详见下方表格）：

| 选项 | 作用 |
|---|---|
| 引导强度 | 越高越贴近描述，越低几张图之间的变化越多。默认 5.5。 |
| 步数 | 采样步数，默认 30。调高会变慢，画质提升有限。 |
| 随机种子 | 取消勾选后可以填固定种子，同样的输入会得到同样的图。 |
| 名称补全 | 常见叫法自动补成模型见过的完整名称，如「闹钟」补成「闹钟, alarm clock」。 |
| 画风 | 「手绘」偏向模组贴图画法，「合成」偏向日常物品画法；勾「自动」由客户端决定。 |
| 网络 | 自动 / Mo / Jang / 接力。 |
| 参考图 | 可选。选一张物体的图片或照片，生成的贴图会照着它的形状和颜色画；「变化幅度」「跟随颜色」控制贴近程度。 |

快捷操作：双击结果卡片看大图；「保存」逐个保存；底部「全部保存到文件夹」一次存四张并附一张拼图预览。
参考图可用拖放（Linux 桌面上把文件拖进窗口；Proot 里用「选择图片…」按钮）。

命令行参数与 GUI 一一对应，`python3 -m staritem cli --help` 查看全部。

## 与 Windows 版的差异

- Windows 版是 Rust + egui 的单个 exe，模型内嵌；Linux 版是 Python + Tkinter，模型目录外置（需自行下载/提取）。
- Python 版目前无暗色主题自动切换（预留 `theme.py` 风格配色常量，默认宣纸浅色；可在 `staritem/gui.py` 中改 `DARK`）。
- 其余数值/采样/网络路由/参考图算法均逐行对齐。

## 许可

- **代码**：MIT，见 [LICENSE](LICENSE)（保留上游 `Copyright (c) 2026 TheFlareStar`，新增移植代码亦为 MIT）。
- **模型权重**：CC BY-NC-SA 4.0，见 [LICENSE-MODEL.md](LICENSE-MODEL.md) —— 非商业，署名并同许可共享。
- **抠图模型** `matting.onnx`（U²-Net-p）：Apache-2.0，见 [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt)、
  [licenses/matting.LICENSE.txt](licenses/matting.LICENSE.txt)。
- **文本编码器** multilingual-e5-small：MIT。
- 训练数据署名与来源：[DATA_SOURCES.md](DATA_SOURCES.md)（来自上游仓库）。

## 致谢

- 原作者 **TheFlareStar**（[TheFlareStar-Re/StarItem](https://github.com/TheFlareStar-Re/StarItem)）：模型、训练、原 Windows 客户端与全部设计。
- 素材作者名单见 [DATA_SOURCES.md](DATA_SOURCES.md)。
- Linux 移植：UNSA Studio（[UNSA-studio](https://github.com/UNSA-studio)）。