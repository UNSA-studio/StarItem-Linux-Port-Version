# AGENTS.md —— 给 AI Agent 的 StarItem CLI 使用手册

> 这份文档是**给 AI Agent / 脚本**看的。人类用户请看 [README.md](README.md)；
> GUI（`staritem` 命令）是给人类用的窗口程序，Agent **不要**去操控它（慢、依赖 X11、没法可靠读回结果）。
> Agent 一律用 **`sic`**（高级 CLI）。

---

## 0. 三条最重要的规则

1. **永远用 `sic`，不要用 GUI**（不要启动 `staritem`、不要 `xvfb-run staritem`）。
2. **要机器读的结果就加 `--json`**，此时 stdout **只有一行 JSON**，其它日志全走 stderr。
   解析时读 stdout 的最后一行完整 JSON 即可。
3. **同一提示词 + 同一 seed + 同一参数 = 完全相同的 16×16 像素**。复现/对比时固定 `--seed`。

---

## 1. 环境事实（先读，省得踩坑）

| 项 | 值 |
|---|---|
| 命令 | `sic`（= `staritem-adv`，装在 `/usr/local/bin/sic`，已进 Proot site-packages 与 PATH） |
| 来源 | `UNSA-studio/StarItem-Linux-Port-Version`（`python3 -m staritem.advanced_cli` 等价） |
| 模型目录 | 默认自动找：`$STARITEM_MODELS` → `./models` → `/sdcard/StarItem-Linux/models` |
| 当前机器上的模型 | `/sdcard/StarItem-Linux/models`（SIC-1.2，含 unet / unet_names / text_encoder / matting） |
| 默认输出目录 | `/sdcard/StarItem-Linux/sprite-out`（建议每次显式 `--out` 到自己的 tmp 目录，别污染公共目录） |
| 输出图尺寸 | 固定 **16×16 RGBA**（PNG，透明背景） |
| 交付格式 | 每张 `<slug>_<seed>_<1..N>.png` + 一张 `<slug>_<seed>_preview.png` 拼图 |
| 无网络依赖 | 完全离线运行，不要尝试联网下载模型 |
| 需要 X11？ | **不需要**。CLI 纯文本 + 文件输出 |
| CPU 线程 | 默认 min(8, CPU核数)；用 `--threads N` 或环境变量 `STARITEM_THREADS` 改 |
| 模型日志 | 已静音（`onnxruntime.set_default_logger_severity(3)`），stderr 不再有 telemetry 噪声 |

**耗时参考（这台机器，8 核 ARM，steps=30 count=4 默认）**
| 任务 | 时间 |
|---|---|
| `--steps 30 --count 1` | ~10–15 秒 |
| `--steps 30 --count 4` | ~30–45 秒 |
| `--steps 30 --count 4` + 参考图 | ~35–50 秒（+U²-Net 抠图） |
| `--steps 2 --count 1`（调试/占位用） | ~5–8 秒 |
| 加载模型（每次进程启动） | ~1–3 秒（text_encoder + unet） |

> 每次调用会重新加载模型（3–5 秒）。要生成很多条提示词：**用 `--prompt-file` 一次跑一批**，不要每条起一个进程。

---

## 2. 命令速查（Agent 只需要这几个）

```bash
# 1) 环境自检（第一件事：确认模型和依赖在不在）
sic doctor

# 2) 生成（最常用）—— 机器可读
sic generate "红宝石镐" --seed 7 --out /tmp/si --json

# 3) 批量（一次跑很多条，省模型加载时间）
sic generate --prompt-file prompts.txt --seed 100 --count 4 --out /tmp/si --json

# 4) 搜索已知物品名（不知道该怎么叫时）
sic search "ruby" --json --limit 10

# 5) 风格：读 / 写 / 转换 / 提取
sic style show style.toml --json
sic style new warm.toml --style 0.25 --network relay --palette "a8322b f4e1c1"
sic style convert warm.toml warm.gpl
sic style extract pal.gpl /tmp/si/          # 从 PNG 取主色

# 6) 试参数不真生成（不出图、不加载模型）
sic generate "木盾" --style-file warm.toml --dry-run

# 7) 版本 / 品牌横幅（不加载模型）
sic --version
sic banner            # 完整字符画横幅（裸跑 sic 也会打印）
sic banner wordmark   # 只有 SIC 字块
sic banner tiny       # 一行
```

### 子命令 / 退出码

| 子命令 | 作用 |
|---|---|
| `generate`（别名 `gen`；**省略子命令默认就是它**） | 生成贴图 |
| `style show/convert/new/extract` | 风格文件管理 |
| `search QUERY` | 在 12371 条已知叫法（aliases.json）里搜 |
| `doctor` | 环境 / 依赖 / 模型文件 size 对账 / 风格格式支持 |
| `banner [full\|wordmark\|line\|tiny]` | 打印字符画品牌横幅（不加载模型） |
| `--version` / `-V` | 单行版本信息 |

| 退出码 | 含义 |
|---|---|
| `0` | 成功（含 `--dry-run`、`--help`） |
| `1` | 运行错误：模型目录缺文件、风格文件不存在/格式错、参考图处理失败 |
| `2` | 参数错误：没给提示词、`--count` 不在 1~16、argparse 报错 |

静态检查类命令（`style show`、`search`、`doctor`）**不加载模型**，秒回。
`generate` 无 `--dry-run` 才加载模型。

---

## 3. `--json` 输出契约（最重要）

加了 `--json`：
- **stdout**：一个 JSON 对象（单条提示词）或 JSON 数组（多条）。
- **stderr**：进度条等日志（可丢）。
- 不要被 stderr 干扰——只解析 stdout。

### 单条提示词（对象）
```json
{
  "prompt": "红宝石镐",
  "sent_to_model": "红宝石镐",
  "seed": 7,
  "steps": 30,
  "guidance": 5.5,
  "style": 0.0,
  "network_request": "auto",
  "networks": ["jang", "jang", "jang", "jang"],
  "route": "known_item",
  "files": ["/tmp/si/红宝石镐_7_1.png", "…_2.png", "…_3.png", "…_4.png"],
  "preview": "/tmp/si/红宝石镐_7_preview.png",
  "ref": null,
  "palette_locked": false,
  "palette_strength": 0.0
}
```

关键字段含义：

| 字段 | 含义 |
|---|---|
| `prompt` | 你传入的提示词 |
| `sent_to_model` | 实际送给模型的文本（**名称补全后**，如「闹钟」→「闹钟, alarm clock」） |
| `seed` | 实际用的种子（`--random-seed` 或没给 `--seed` 时是随机的，**要复现必须把这个值记下来**） |
| `networks` | 每张图各自用了哪个网络：`mo` / `jang` / `relay` |
| `route` | `known_item` / `everyday_object` / `mixed` / `forced` / `single` |
| `files` | 输出 PNG 绝对路径（**按 index 顺序，第 1 张是 files[0]**） |
| `preview` | 预览拼图路径（`--no-preview` 时为 `null`） |
| `ref` | 参考图信息或 `null`（`{file, background, by_model}`） |
| `palette_locked` | 是否做了调色板锁定 |

> 多提示词（`--prompt-file` 或多于一个位置参数）时，stdout 是**数组**，每个元素同上结构。
> `--json` 可与 `--quiet` 同用（结果一样：stdout 只有 JSON，stderr 更安静）。

### 没有提示词却给了 `--json`？
仍然会打印错误到 stderr 并退出码 2（stdout 为空）。读 JSON 前先检查 `returncode == 0`。

---

## 4. 参数速查（Agent 真正会动的那些）

### 生成核心

| 参数 | 取值 | 说明 / 建议 |
|---|---|---|
| `prompts …` | 文本 | 物品名前最好先 `search` 看有没有已知叫法 |
| `--count N` | 1–16（默认 4） | 4 张是官方风格；只要 1 张做预览/占位用 `--count 1` 更快：1 张 ≈ 1/4 时间 |
| `--seed N` | 0–999999999 | **复现必须给**。不给时默认 `seed = n`（第 n 条提示词）；`--random-seed` 强制随机 |
| `--steps N` | 常用 20–50，默认 30 | 30 是官方默认。**调试/占位用 `--steps 4`（快但丑）**。>50 几乎无提升，别浪费 |
| `--guidance G` | 常用 4–8，默认 5.5 | 越高越贴描述；6.5–7.5 更紧密；<4 更自由（容易跑偏） |
| `--style F` | 0.0–1.0 | **0.0 = 手绘（模组贴图画法）**；1.0 = 合成（日常物品画法）。不传 = 自动（按别名） |
| `--network` | `auto/mo/jang/relay` | `auto` 最好，别乱动。`mo`=更听颜色词；`jang`=认名字准；`relay`=接力 |
| `--no-expand` | flag | 关闭名称补全（默认会补全成模型认识的完整名，**通常别关**） |

### 输出 / 运行

| 参数 | 说明 |
|---|---|
| `--out DIR` | 输出目录。**Agent 每次都显式指定**，例如 `/tmp/si-<task>/` 或 `/sdcard/StarItem-Linux/sprite-out/` |
| `--json` | stdout 纯 JSON（见 §3） |
| `--no-preview` | 不写预览拼图（只要 PNG 时用） |
| `--name-template` | 默认 `{slug}_{seed}_{index}`。可用 `{slug} {seed} {index} {prompt} {count}` |
| `--scale N` | 预览放大倍数（默认 10 → 160×160）。预览图不是成品，别用预览图当结果 |
| `--threads N` | 默认 8。手机上别开太大，4~8 就行 |
| `--quiet` / `-q` | 只留错误 + 最终结果行（不用 `--json` 时省屏） |
| `--keep-going` | 批量时某条失败继续（默认失败就停） |
| `--dry-run` | 打印生效参数，**不加载模型**（调参前检查用） |
| `--models DIR` | 仅当模型不在默认位置时用；**通常别传**（默认会找到 `/sdcard/StarItem-Linux/models`） |

### 参考图（可选，`--ref`）

```bash
sic generate "红宝石镐" --ref my_photo.png --out /tmp/si --json
```
- 透明背景 PNG → 直接抠；纯色背景 → 按四边颜色抠；实拍照片 → 走 U²-Net（matting.onnx）。
- `--ref-strength F`（0.3–0.9，默认 0.65）：越小越像参考图。
- `--ref-colors F`（0–1，默认 0.7）：跟随参考图颜色的强度。
- 不想用参考图就别传 `--ref`（白送一次抠图耗时）。

### 风格 / 调色板（见 §5）

`--style-file` `--style-format` `--palette` `--palette-lock` `--no-palette`
`--save-style` `--save-style-format` `--style-name` `--palette-colors` `--save-palette`

### 不用 GUI 确认参数的技巧
```bash
# 只加载参数不加载模型，看看实际会用什么（不花时间）
sic generate "木盾" --style-file warm.toml --dry-run
# 输出：生效参数 + 提示词数量 + 模型目录 + 输出目录
```

---

## 5. 风格文件（style file）—— 给 Agent 的操作提示

风格 = 生成参数（画风/网络/引导/步数/种子）+ 调色板（RGB + 锁定强度）。

**格式（都不是 JSON，别造 .json）**：
| 扩展名 | 格式 | 内容 |
|---|---|---|
| `.toml` | TOML | 完整档案（推荐，零依赖） |
| `.yaml` `.yml` | YAML | 完整档案（需 PyYAML） |
| `.ini` `.cfg` | INI | 完整档案（`[style]` 段） |
| `.gpl` | GIMP Palette | 调色板（参数可写在 `# staritem:` 注释行） |
| `.pal` `.jasc` | JASC-PAL | 调色板 |
| `.hex` | Lospec HEX | 调色板（一行一个 rrggbb） |

**读/写用 CLI，不要手拼文件**（除非你很清楚格式）：
```bash
sic style new s.toml --name warm --style 0.3 --network relay \
             --guidance 6.5 --steps 36 --palette "a8322b f4e1c1" --palette-lock 0.8
sic style show s.toml --json     # 机器读
sic style convert s.toml s.gpl   # 格式互转
sic style extract pal.gpl /tmp/si/   # 从生成的 PNG 取主色
```

**优先级**：CLI 显式参数 > `--style-file`（多次时后面覆盖前面）> 模型默认。
**只给调色板格式**（`--palette "…"` 或只给 `.gpl`）时锁定强度默认 0.85。
**锁定强度**：`0`=不锁，`0.85`≈强烈趋近，`1.0`=**精确落在调色板颜色上**（不改透明度）。
`--no-palette` 忽略风格文件里的调色板。

**存风格（保留本次的「风格」）**：
```bash
sic generate "红宝石镐" --seed 7 --save-style forest.gpl --out /tmp/si --json
# → 从本次输出图提取主色 + 生效参数 → forest.gpl
```
`--save-style` 只写**你显式指定**的 style/network/guidance/steps/seed（自动路由下那些是按图决定的，不写死）；调色板总会写。

还原某次生成：
```bash
sic generate "木盾" --style-file forest.gpl --style-file forest.toml --seed 7 --out /tmp/si2 --json
```

---

## 6. Agent 标准工作流

### A. 生成一张图并读回结果（最常用）
```bash
OUT=$(mktemp -d)
sic generate "红宝石镐" --seed 7 --count 1 --out "$OUT" --json > "$OUT/result.json"
python3 - "$OUT/result.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
print(r["files"][0], r["seed"], r["networks"])
PY
```

### B. 批量生成（**别逐条起进程**）
```bash
cat > /tmp/prompts.txt <<'EOF'
# 营地装饰
红宝石镐
木盾
金苹果
EOF
sic generate --prompt-file /tmp/prompts.txt --seed 100 --count 4 \
             --out /tmp/si-batch --json > /tmp/si-batch/results.json
```

### C. 先 search 再 generate（提高命中率）
```bash
sic search "pickaxe" --json --limit 20
# 看 known_names[*].name，挑一个当提示词；full_name 会作为 sent_to_model
```

### D. 检查环境 / 排错
```bash
sic doctor                      # 依赖、模型 size 对账、格式支持
sic generate "x" --dry-run      # 只验证参数，不加载模型
```

### E. 冒烟测试（几秒）
```bash
sic generate "test" --steps 4 --count 1 --seed 1 --out /tmp/smoke --json
```
`--steps 4` 出图很丑但很快 —— **只用于确认链路通，不要当结果交付**。

---

## 7. 常见错误 → 处理

| 现象 / stderr | 原因 | 处理 |
|---|---|---|
| `错误：模型目录里没有 manifest.json` | 模型目录不对 / 环境变量指错 | 用 `doctor` 看「模型目录」实际值；不传 `--models` 让它自动找 |
| `错误：模型目录缺少文件：…` | 模型不全 | 去官网 https://item.star117.dev 拿 SIC-1.2 模型包，或 `scripts/extract_from_exe.py` 提取 |
| `没有提示词。给个物品名…`（rc=2） | 没给 prompts | 加提示词；或 `--prompt-file` |
| `--count 必须在 1~16 之间`（rc=2） | `--count` 越界 | 改 1–16；**要 1 张图用 `--count 1`** |
| `错误：风格文件不存在`（rc=1） | 路径错 | 检查路径；`style new` 先创建 |
| `错误：unknown style format` 类 | 扩展名不认识 | 用 `.toml/.yaml/.ini/.gpl/.pal/.hex`，或 `--style-format toml` 强制 |
| `读不了这张图片：…` | 参考图路径错/格式坏 | 检查 `--ref` 路径 |
| `没能从这张图里分出一个物体` | 参考图背景太乱、主体不突出 | 换图，或先手工抠好透明底 PNG |
| 输出里 `sent_to_model` 和 `prompt` 不一样 | 名称补全生效（正常） | 不想要就 `--no-expand` |
| `--network relay` 但 `networks` 里有 `jang` | 接力就是 Mo→Jang 混合（正常） | — |
| 跑一半被杀 / OOM | 同时跑太多、或手机内存小 | 一次一批（别并发），`--threads 4`；`--count 1` |

### 不要做的
- ❌ 别启动 GUI（`staritem` 无参数）— 它需要 X11，会挂住。
- ❌ 别在 `--json` 时把 stdout 与 stderr 混进同一个文件后整体 json.loads。
- ❌ 别把 `--out` 指向 `/` 或工作区根目录。
- ❌ 别传 `--steps 200` — 没意义，纯烧时间。
- ❌ 别用 `--models` 硬编码路径（默认自动找到）。
- ❌ 别改仓库里 `models/` 目录下的 json 文件（那是模型元数据，改了会挂）。
- ❌ 别用 `.json` 当风格文件（风格格式刻意不用 JSON）。

---

## 8. 快速参考卡（复制即用）

```bash
# 环境自检
sic doctor

# 出图（JSON 结果到 stdout）
sic generate "红宝石镐" --seed 7 --count 1 --out /tmp/si --json

# 批量
sic generate --prompt-file /tmp/p.txt --seed 100 --out /tmp/si --json

# 一条流水的命令产出 4 张 + 预热预览
sic generate "golden crown" --seed 42 --out /tmp/si --json | tee /tmp/si/r.json

# 调色板锁定（完全落在 3 色上）
sic generate "木盾" --palette "a8322b f4e1c1 3b1e1e" --palette-lock 1.0 --out /tmp/si --json

# 存风格、再复用
sic generate "红宝石镐" --seed 7 --save-style /tmp/forest.gpl --out /tmp/si --json
sic generate "木盾" --style-file /tmp/forest.gpl --out /tmp/si2 --json

# 搜索已知名
sic search ruby --limit 10 --json

# 只验证参数
sic generate "x" --style-file /tmp/forest.gpl --dry-run
```

---

## 9. 环境变量

| 变量 | 作用 |
|---|---|
| `STARITEM_MODELS` | 模型目录（优先于默认查找） |
| `STARITEM_THREADS` | ONNX Runtime 线程数（等价 `--threads`） |

---

## 10. 来源与许可（Agent 引用时别丢）

- 上游：<https://github.com/TheFlareStar-Re/StarItem>（TheFlareStar，MIT 代码 / CC BY-NC-SA 4.0 模型）
- 本移植版：<https://github.com/UNSA-studio/StarItem-Linux-Port-Version>
- 模型权重：CC BY-NC-SA 4.0（**非商业**，署名并同许可共享）。详见 [NOTICE.md](NOTICE.md) / [LICENSE-MODEL.md](LICENSE-MODEL.md)。
- 更多人类向文档：[README.md](README.md)、[docs/ADVANCED_CLI.md](docs/ADVANCED_CLI.md)

## 联合数据集命令（无 AI 推理）

`dataset` 是顶层命令，不是生成提示词。`sic dataset init --out FILE` 创建空来源清单；`build --manifest FILE --out DIR` 构建；`verify --dataset DIR` 核验；`export --dataset DIR --record SOURCE/NAMESPACE:MODEL --out DIR` 导出单条记录。支持 `--json`，成功输出一个 JSON，出错 stderr/退出码 1，参数错误退出码 2。

全部输入必须是本地资源；无需 ONNX 权重。不运行 Mod、不下载或上传资产。来源及依赖均需显式许可审核；不要自动批准第三方资产。输出目录必须不存在。导出是模型/贴图资产树，不是安装包，不能称为新生成 AI 或模型编辑器。完整格式与范围见 [docs/DATASET.md](docs/DATASET.md)。
