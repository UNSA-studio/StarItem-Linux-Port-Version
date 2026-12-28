# NOTICE / 来源与修改说明

本项目是 **[TheFlareStar-Re/StarItem](https://github.com/TheFlareStar-Re/StarItem)**（作者 TheFlareStar）的**非官方 Linux 移植版**。

- 上游仓库：https://github.com/TheFlareStar-Re/StarItem
- 上游许可：代码 MIT（`LICENSE`），模型权重 CC BY-NC-SA 4.0（`LICENSE-MODEL.md`）
- 本仓库作者：UNSA Studio（https://github.com/UNSA-studio）
- 本仓库名称沿用上游仓库名 `StarItem`，加后缀 `Linux Port Version`：`StarItem-Linux-Port-Version`

## 本移植版做了什么

1. **反编译 / 提取**：Windows 版 `StarItem_SIC-1.2.exe`（Rust + egui 编译产物）中的内置模型文件被原样提取，
   并通过上游 `client/models/manifest.json` 的 SHA-256 校验：
   - `unet.onnx`（Mo 网络，243,021,748 字节）
   - `unet_names.onnx`（Jang 网络，243,021,748 字节）
   - `text_encoder.onnx`（multilingual-e5-small 转换，76,114,147 字节）
   - `matting.onnx`（U²-Net-p 抠图模型，4,574,862 字节，自 exe 内嵌数据里定位）
   - `tokenizer.json`、`aliases.json`、`known_names.json`、`manifest.json`（取自上游仓库）
2. **重写客户端**：上游客户端是 Rust + egui（仅 Windows x64）。本移植版用 **Python 3 + onnxruntime + Tkinter**
   重写图形界面与推理引擎，逻辑逐步对齐上游 `client/src/engine.rs` 与 `client/src/main.rs`：
   - 分词（tokenizers，32 长度截断/填充）
   - 文本编码（`last_hidden_state` → Mo，`names_hidden_state` → Jang）
   - 余弦噪声表 + v-prediction DDIM 采样、classifier-free guidance
   - Mo / Jang / 接力（前 20% 步数 Mo、其余 Jang）三种出图网络与 `auto` 路由
   - 名称补全（aliases）、画风/合成度（`src_mix`）
   - 参考图底稿：透明背景直接抠、纯色背景边界抠、实拍图 U²-Net 抠主体；颜色跟随 `keep_colors`
3. **默认推理仍使用上游原始模型**。可选的 `training/` 实验从 SIC-1.2 的 Mo ONNX 提取参数，用原创 16×16 像素模板及中英文部件标注进行非商业微调。生成的参数补丁、微调权重按 CC BY-NC-SA 4.0 许可，不随本仓库分发。
4. `training/model.py` 和 `training/diffusion.py` 源自 TheFlareStar 的 [StarItem 训练代码](https://github.com/TheFlareStar-Re/StarItem/tree/d07d65a5e69ddd32b9dd7a1d919b9766189cc4bf/train)，保留 [MIT 许可](training/LICENSE.upstream)。移植版增加相邻样本共享噪声的可选对照采样模式。

## 许可义务（务必遵守）

- **代码**（本移植版新增的 Python 代码）：沿用上游 **MIT License**，见 [LICENSE](LICENSE)。
  原版权声明 `Copyright (c) 2026 TheFlareStar` 已保留，本移植版新增代码版权归 UNSA Studio，同样以 MIT 许可发布。
- **模型权重**（`unet.onnx` / `unet_names.onnx` / `text_encoder.onnx` 以及从其派生的文件）：
  **CC BY-NC-SA 4.0**（署名-非商业性使用-相同方式共享），见 [LICENSE-MODEL.md](LICENSE-MODEL.md)。
  - 不能商用；
  - 再分发必须署名（TheFlareStar / TheFlareStar-Re/StarItem）并链接许可；
  - 修改后须以相同许可发布。
- **抠图模型** `matting.onnx`：U²-Net-p（Apache-2.0），见 [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt)
  与 [licenses/matting.LICENSE.txt](licenses/matting.LICENSE.txt)。
- **文本编码器** multilingual-e5-small：MIT（intfloat/multilingual-e5-small）。
- 训练数据来源与逐项署名见 [DATA_SOURCES.md](DATA_SOURCES.md)。

## 模型文件不随本仓库提交

模型合计约 570 MB，超出 GitHub 单仓库建议体积，**不放进 Git 仓库**。
权重不在 GitHub 上：上游 `TheFlareStar-Re/StarItem` 的仓库与 Releases 都不含模型文件，
官方下载渠道是官网 <https://item.star117.dev> 的「下载模型 约 511 MB」（夸克网盘 / OneDrive）
或「下载客户端 约 605 MB」exe。拿到模型包直接解到模型目录即可；
拿到 exe 则用 `scripts/extract_from_exe.py` 提取（按 `manifest.json` 的 size/sha256 校验）。
（本仓库的 `scripts/extract_from_exe.py` 保留了从 `StarItem_SIC-1.2.exe` 提取模型并校验 SHA-256 的脚本，
供自备 exe 的用户复现。）
