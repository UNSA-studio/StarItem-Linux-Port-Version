# 原生 16×16 像素微调试验

从 SIC-1.2 的 Mo 开始，只更新交叉注意力 K/V 和输出头（2,757,380 个参数）。不从零训练，不修改默认模型，不把写实大图缩小充当像素画训练数据。代码沿用 MIT；原权重及派生补丁为 CC BY-NC-SA 4.0，非商业用途，须保留上游署名与数据来源。`model.py`、`diffusion.py` 源自 TheFlareStar 的 StarItem，许可见 `LICENSE.upstream`。

## 数据与边界

- 12 个原创部件模板、8 组颜色/材质调色板；672 张原生透明贴图，336 对交换配色。
- 留出 96 张，按完整颜色组合划分；交换两方向必须同一 split，避免泄漏。
- 3277 条中英文本含空提示词；冻结原有文本编码器，缓存其特征。
- 这是受控的小样本关系学习试验，不是完整 Minecraft 素材集，也不保证复杂长描述理解。颜色与材质相关联，材质指标不能证明独立理解纹理或物理材质。

## 本地准备

需 Python 3.10+、PyTorch 2.x（支持 meta / assign）、numpy、Pillow、onnx、onnxruntime、tokenizers；云端提交另需 Kaggle CLI。模型文件由用户自行取得，见项目 `LICENSE-MODEL.md`。以下从仓库根目录执行：

```bash
python training/bridge.py check --models /sdcard/StarItem-Linux/models --work /sdcard/StarItem-Linux/pixel-pilot
python training/bridge.py prepare --models /sdcard/StarItem-Linux/models --work /sdcard/StarItem-Linux/pixel-pilot
python training/kaggle_pilot.py local-test --work /sdcard/StarItem-Linux/pixel-pilot
```

`check` 校验原版文件的 SHA-256、还原 502 个张量，并对比 ONNX 与 PyTorch 数值输出。`prepare` 生成原生模板图像、配对索引、文本特征。`local-test` 使用与云端相同的内联脚本运行 CPU 单步 smoke；它只能证明流水线可用，不能证明模型有效。

## Kaggle 私有试训

凭据只放在当前用户私有的 `~/.kaggle/access_token`（目录 700、文件 600）或外部注入的 `KAGGLE_API_TOKEN`；不要放入工作区、脚本、公开日志或 Git。不要把导出整个环境的命令用于日志。环境变量/文件均为明文配置，不是加密保险库；不可信子进程不应继承变量。令牌过期或撤销后需更新。

```bash
python training/kaggle_pilot.py upload --work /sdcard/StarItem-Linux/pixel-pilot
python training/kaggle_pilot.py push --work /sdcard/StarItem-Linux/pixel-pilot --steps 600 --batch 24
python training/kaggle_pilot.py status --work /sdcard/StarItem-Linux/pixel-pilot
python training/kaggle_pilot.py pull --work /sdcard/StarItem-Linux/pixel-pilot
```

上传白名单只有 `mo.npz`、`pairs.npz` 及两份模型许可/来源说明；不会递归上传目录。Dataset 创建默认私有，Kernel 明确私有、GPU 开启、联网关闭、最长 1800 秒。不需要在 Kernel 中安装包或提供 API 密钥。提交状态保存在实验目录的 `kaggle-job.json`，训练脚本内容哈希决定 Kernel 名称。

**不要删除任务记录反复 push。** 提交前先写记录，网络异常时先查 `status` 或 Kaggle 页面，防止重复消耗 GPU。`QUEUED` 是排队，不代表训练已经运行。下载仅限规定产物；校验输入哈希、补丁哈希、训练步数和 batch，拒绝把 smoke 结果当正式产物。

## 怎么看结果

- `metrics.json`：固定噪声与时间步，用正确/交换描述比较同一目标的去噪误差。包含中英文颜色/材质四组，共 384 次比较；高于 0.5 只是描述区分信号，不能等同生成成功率。
- `before.png`、`after.png`：相同种子、相邻交换样本共用初始噪声，30 步 DDIM / CFG 5.5。每块左侧目标、右侧生成；相邻两行交换部件颜色。用最近邻放大而非平滑插值。
- `samples`：48 对生成样本的模板着色方向代理、透明轮廓 IoU、空图计数。代理不是物品识别器；须结合视觉检查，不能只凭损失下降验收。
- `patch.npz`：仅可训练参数，不含完整基础模型；`provenance.json` 记录输入及补丁哈希。

原版 Minecraft 风格、未见物品和长描述仍须另做固定种子盲评。本试验没有通用提示词保真度测试，不能仅靠当前指标排除灾难性遗忘。即使关系指标提高，也不自动替换默认模型。

## 导出到独立目录

取回并核验产物后，将 PATCH 替换为该次输出目录中的 `patch.npz`：

```bash
python training/bridge.py export --models /sdcard/StarItem-Linux/models --work /sdcard/StarItem-Linux/pixel-pilot --patch PATCH --out /sdcard/StarItem-Linux/pixel-pilot/adapted-model
```

导出直接替换原 ONNX 中对应 initializer，复制必要配套文件、署名与许可，并记录适配说明。目标目录必须不存在，禁止覆盖原模型。正式应用前仍须做固定种子 CLI 对照生成及数值一致性检查。
