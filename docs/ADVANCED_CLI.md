# `staritem-adv` 高级命令行 与 风格文件（style file）

`staritem-adv` 是 `staritem`（简明 CLI）之外的高级命令行入口：参数更全、支持批量提示词、
支持**风格保留**（`--style-file` / `--save-style`）。

```bash
# 三种等价调用方式
staritem-adv generate "红宝石镐"        # 装包后（pip install -e .）
python3 -m staritem.advanced_cli generate "红宝石镐"
./staritem.sh adv generate "红宝石镐"   # 仓库内的启动脚本

staritem-adv "红宝石镐"                 # 不带子命令 = generate
```

---

## 1. 子命令总览

| 子命令 | 作用 |
|---|---|
| `generate`（别名 `gen`） | 生成贴图（完整参数、批量提示词、参考图、风格文件） |
| `style show` | 显示一个风格文件的内容（人读表格；`--json` 给机器读） |
| `style convert` | 风格格式互转（如 `.toml` → `.gpl`、`.gpl` → `.yaml`） |
| `style new` | 新建一份风格文件（参数 + 调色板） |
| `style extract` | 从 PNG 图片/目录里取主色，写成风格文件（`.gpl` / `.hex` / `.toml` …） |
| `search` | 在 `aliases.json`（12371 个已知叫法）里搜索 |
| `doctor` | 检查 Python 依赖、模型目录（size 对账）、风格格式支持 |

`staritem-adv --help` 看总览，`staritem-adv generate --help` 看完整参数。

---

## 2. `generate` 全部参数

### 基本

| 参数 | 默认 | 说明 |
|---|---|---|
| `prompts…` | — | 物品名或一句描述（中英文都行），可多个，每个各出 `--count` 张 |
| `--prompt-file FILE` | — | 从文件读提示词（每行一条，`#` 开头为注释），可多次 |
| `--models DIR` | 自动查找 | 模型目录：`STARITEM_MODELS` → `./models` → `/sdcard/StarItem-Linux/models` |
| `--out DIR` | `/sdcard/StarItem-Linux/sprite-out` | 输出目录 |
| `--count N` | 4 | 每次生成几张（1~16） |
| `--seed N` | — | 随机种子；多个提示词时第 i 个用 `seed+i` |
| `--random-seed` | 关 | 强制随机种子（忽略风格文件与 `--seed`） |
| `--steps N` | 30 | 去噪步数（越大越慢，画质提升有限） |
| `--guidance G` | 5.5 | 引导强度 CFG；越高越贴描述，越低越自由 |
| `--style F` | 自动 | 画风 `src_mix`：`0.0` 手绘（模组贴图画法）~ `1.0` 合成（日常物品画法） |
| `--network {auto,mo,jang,relay}` | auto | `auto` 自动路由；`mo`=Mo（`unet.onnx`）；`jang`=Jang（`unet_names.onnx`）；`relay`=接力（前 20% 步 Mo，其后 Jang） |
| `--no-expand` | 关 | 关闭名称补全（不把「闹钟」补成「闹钟, alarm clock」） |

### 风格 / 调色板（风格保留）

| 参数 | 默认 | 说明 |
|---|---|---|
| `--style-file FILE` | — | 加载风格文件（按扩展名识别格式）；**可多次，后面的覆盖前面的** |
| `--style-format FMT` | 自动 | 强制 `--style-file` 的格式（`toml`/`yaml`/`ini`/`gpl`/`pal`/`hex`） |
| `--palette "aabbcc 334455"` | — | 直接给调色板（空格/逗号分隔，或 `aabbcc334455` 连写）；覆盖风格文件里的 |
| `--palette-lock F` | 0.85¹ | 调色板锁定强度 `0~1`：0=不锁，0.85≈强烈趋近，1.0=**完全落到调色板** |
| `--no-palette` | 关 | 忽略风格文件里的调色板 |
| `--save-style FILE` | — | 生成后把「生效参数 + 输出图主色」存成风格文件（按扩展名选格式，可用 `--save-style-format` 强制） |
| `--style-name NAME` | 文件名 | 写给 `--save-style` 的风格名称 |
| `--palette-colors N` | 24 | 保存/提取调色板时取前 N 个主色 |
| `--save-palette` | 关 | 每张结果单独存一份 `<slug>_<seed>_palette.gpl` |

¹ 只给调色板（或只给调色板格式文件）时的默认值；完整档案里用自己的 `palette_strength`。

**优先级**：显式 CLI 参数 > `--style-file` 里的值 > 模型默认值。

调色板锁定的实现：`lock_palette()` 用 redmean 近似感知距离找最近色，再按 `strength` 线性混合原始颜色与最近色：
`out = (1-k)*orig + k*nearest`。**只改不透明像素的颜色，不动透明度。**

### 参考图

| 参数 | 默认 | 说明 |
|---|---|---|
| `--ref IMG` | — | 参考图：透明背景直接抠 / 纯色背景按边界抠 / 实拍照片用 U²-Net（`matting.onnx`）抠主体 |
| `--ref-strength F` | 0.65 | 变化幅度 0.3~0.9（越小编越像底稿） |
| `--ref-colors F` | 0.7 | 跟随颜色 0.0~1.0（`keep_colors` 的 YCbCr 混合强度） |

### 输出 / 运行

| 参数 | 默认 | 说明 |
|---|---|---|
| `--scale N` | 10 | 预览拼图放大倍数（10 → 160×160） |
| `--no-preview` | 关 | 不写预览拼图 |
| `--name-template T` | `{slug}_{seed}_{index}` | 输出文件名模板；可用 `{slug} {seed} {index} {prompt} {count}` |
| `--threads N` | min(8,核数) | ONNX Runtime 线程数（等价环境变量 `STARITEM_THREADS`） |
| `--json` | 关 | stdout 只输出 JSON 结果（仅数据；不是风格文件） |
| `--quiet` / `-q` | 关 | 安静模式：只留结果行 |
| `--keep-going` | 关 | 某条提示词失败时继续后面的 |
| `--dry-run` | 关 | 只打印生效参数，不真正生成 |
| `--search Q` | — | 省略提示词时顺带查一下已知叫法 |

---

## 3. 风格文件格式（都不是 JSON）

按扩展名自动识别：

### 完整档案（参数 + 调色板）

| 扩展名 | 格式 | 备注 |
|---|---|---|
| `.toml` | TOML | Python 3.11+ 内置 `tomllib`，**零额外依赖**，推荐 |
| `.yaml` / `.yml` | YAML | 需要 `PyYAML`（`pip install pyyaml`），有则可用 |
| `.ini` / `.cfg` | INI | 标准库 `configparser`，`[style]` 段 |

**字段（全部可省略）**：

```toml
name = "暖色调"              # 名称
style = 0.25                 # 画风 src_mix: 0.0 手绘 ~ 1.0 合成（别名 src_mix）
network = "relay"            # auto / mo / jang / relay
guidance = 6.5               # 引导强度
steps = 36                   # 步数
seed = 7                     # 种子
palette_strength = 0.8       # 调色板锁定强度 0..1（别名 palette_lock）
palette = ["a8322b", "f4e1c1", "3b1e1e"]   # rrggbb（也接受 #rrggbb / [r,g,b]）
source = "…"                 # 自由文本（导出说明，可省略）
```

`.yaml` 与 `.ini` 写法同字段：

```yaml
name: 暖色调
style: 0.25
network: relay
guidance: 6.5
steps: 36
palette_strength: 0.8
palette: ['#a8322b', '#f4e1c1', '#3b1e1e']
```

```ini
[style]
name = 暖色调
style = 0.25
network = relay
guidance = 6.5
steps = 36
palette_strength = 0.8
palette = a8322b f4e1c1 3b1e1e
```

### 调色板格式（给像素画工具用）

| 扩展名 | 格式 | 说明 |
|---|---|---|
| `.gpl` | GIMP Palette（GIMP / Aseprite 通用） | 参数放在 `# staritem: style=0.25 network=relay …` 注释行里，GIMP/Aseprite 会忽略注释 |
| `.pal` / `.jasc` | JASC-PAL（`JASC-PAL / 0100 / N / R G B …`） | 像素工具常用；只有调色板，没有参数 |
| `.hex` | Lospec HEX（一行一个 `rrggbb`，`;` 开头为注释） | Lospec 网站下载的 palette 格式 |

`.gpl` 示例（可被 GIMP/Aseprite 直接导入）：

```
GIMP Palette
Name: 暖色调
Columns: 3
# staritem: style=0.25 network=relay guidance=6.5 steps=36 palette_strength=0.8
#
168  50  43	#a8322b
244 225 193	#f4e1c1
 59  30  30	#3b1e1e
```

**只给调色板格式时**：`palette_strength` 取默认 0.85（除非文件里写了 `palette_strength=…`）。

---

## 4. 风格保留：典型用法

### 4.1 从一次满意的生成里「存下风格」

```bash
# 生成并同时把「生效参数 + 输出图主色」存成风格文件
staritem-adv generate "红宝石镐" --seed 7 --save-style forest.gpl
staritem-adv generate "红宝石镐" --seed 7 --save-style forest.toml --palette-colors 12

# 单独存一份逐张调色板
staritem-adv generate "木盾" --seed 3 --save-palette
# → 木盾_3_palette.gpl
```

`--save-style` 会写入：本次生效的 `style` / `network` / `guidance` / `steps` / `seed`（只写你显式指定的），
以及从输出图提取的主色调色板（默认 24 色，用 `--palette-colors` 调整）。

### 4.2 复用风格「换个物品画」

```bash
staritem-adv generate "木盾" --style-file forest.gpl        # 调色板 + 参数(若在注释里)
staritem-adv generate "木盾" --style-file forest.toml       # 完整档案
staritem-adv generate "木盾" --style-file forest.toml --palette-lock 1.0   # 完全锁色
staritem-adv generate "木盾" --style-file a.yaml --style-file b.ini        # 多层覆盖
```

### 4.3 直接给调色板 / 临时改

```bash
staritem-adv generate "木盾" --palette "a8322b f4e1c1" --palette-lock 0.8
staritem-adv generate "木盾" --style-file forest.toml --no-palette   # 只用参数，不锁色
staritem-adv generate "木盾" --style-file forest.toml --network relay --steps 40  # CLI 覆盖风格文件
```

### 4.4 从图片提取风格

```bash
# 从你已有的贴图 / 生成结果取主色
staritem-adv style extract 我的风格.gpl sprite-out/
staritem-adv style extract 我的风格.hex sprite-out/ --max-colors 16
staritem-adv style extract 我的风格.toml sprite-out/ --style 0.2 --network relay
```

### 4.5 格式互转与查看

```bash
staritem-adv style show forest.toml
staritem-adv style show forest.gpl --json
staritem-adv style convert forest.yaml forest.gpl
staritem-adv style convert forest.gpl forest.ini
staritem-adv style new warm.ini --style 0.3 --network relay --palette "a8322b f4e1c1" --palette-lock 0.9
```

---

## 5. 批量与脚本化

```bash
# 提示词文件（每行一条，# 注释）
cat > prompts.txt <<'EOF'
# 营地主城装饰
红宝石镐
木盾
# 武器
golden crown
red potion
EOF

staritem-adv generate --prompt-file prompts.txt --count 4 --seed 100 --style-file forest.toml

# 逐条自定义覆盖（每条各自 --save-style）
staritem-adv generate "木盾" --style-file forest.toml --palette-lock 1.0 -q

# 机器可读（注意：--json 只是结果数据，不是风格文件）
staritem-adv generate "木盾" --json > result.json
```

---

## 6. 与简明 `staritem` CLI 的关系

| | `staritem`（cli.py） | `staritem-adv`（advanced_cli.py） |
|---|---|---|
| 目的 | 简单一行出图 | 完整参数、批处理、脚本化 |
| 参数 | `--count/--seed/--steps/--guidance/--style/--network/--ref/--ref-strength/--ref-colors/--no-expand/--out/--json` | 上面全部 + 风格文件、调色板、批量提示词文件、文件名模板、线程数、dry-run、`--search/--quiet/--keep-going` |
| 子命令 | 无 | `generate` `style` `search` `doctor` |
| 风格文件 | ✘ | ✔（`.toml .yaml .ini .gpl .pal .hex`） |

两者都用同一个 `staritem.engine.Engine`，出图结果一致（同 seed 同参数）。

---

## 7. 依赖

```bash
pip install numpy onnxruntime tokenizers pillow
pip install pyyaml        # 仅 .yaml / .yml 风格文件需要；其它格式不用
```

`.toml`（Python 3.11+ 内置 `tomllib`）、`.ini`（`configparser`）、`.gpl/.pal/.hex` 全部零额外依赖。
