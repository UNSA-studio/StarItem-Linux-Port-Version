
# Changelog

## 未发布（贴图与模型联合数据管线）

- 新增 `sic dataset init/build/verify/export`，支持本地 JAR、ZIP 与资源目录，不执行 Mod 代码。
- 解析静态 JSON 父模型、贴图变量、部件、UV 与本地化名称，保留原始 PNG/JSON 和来源许可。
- 加入许可依赖检查、去重训练清单、分组防泄漏、隔离记录、哈希核验和单样本资产导出。
- 加入离线原创资源测试；不更改版本号、不替换默认模型、不上传第三方资产。

## 未发布（原生像素微调工具）

- 新增 SIC-1.2 Mo 的 ONNX / PyTorch 参数桥接、数值一致性检查和独立导出。
- 新增原创 16×16 部件配色样本、中英提示词、留出颜色组合及共享噪声对照。
- 新增部分参数微调器与私有 Kaggle 提交 / 状态 / 校验下载脚本，拒绝重复提交。
- 新增训练文档与离线测试；模型、补丁、训练输入及认证信息不提交 Git。
- 不更改客户端版本号，不替换默认模型；试训结果不代表正式质量改进。

## 2026-12-19（`sic` 命令 + 品牌横幅）

- 新增 **`sic`** 命令（pyproject `[project.scripts]` 里的短名），与 `staritem-adv` 完全等价
- 新增 `staritem/banner.py`：纯 ASCII 品牌横幅（四角星 logo + SIC 字块 + 单行 + tiny）
  - 裸跑 `sic`（无参数）打印完整横幅 + 提示（正式 CLI 的欢迎屏）
  - `sic banner [full|wordmark|line|tiny]`、`sic --version` / `-V`
  - 自动检测 TTY / `NO_COLOR`，非 TTY 时不着色（管道友好）
- `install.sh` 自检列出 `sic` 并检查 PATH 是否包含 scripts 目录（通常 `/usr/local/bin`）
- 文档（README / AGENTS.md / docs/ADVANCED_CLI.md）里的命令示例统一改用 `sic`

## 2026-12-19（Agent 文档 + CLI 修修补补）

- 新增 `AGENTS.md`：给 AI Agent 的 CLI 使用手册（参数速查、`--json` 输出契约、退出码、耗时参考、
  常见错误表、标准工作流、不要做的事）；README 增加指向它的入口
- 修复 `staritem-adv generate --help` 崩溃（help 文本里的 `%` 未转义）
- 修复 `--count` 越界（0 或 >16）时会走到 PIL 报 `cannot write empty image` 的问题，
  现在在参数阶段就报错并返回退出码 2（`--count` 合法范围 1~16）
- 静音 onnxruntime 的 telemetry 警告（`set_default_logger_severity(3)`），stderr 不再被污染

## 2026-12-19（安装脚本）

- 新增 `install.sh`：一键安装（检查依赖 → 装进 site-packages → 自检 → 提示模型是否就绪）
  - 自动检测 PEP 668（`EXTERNALLY-MANAGED`）并加 `--break-system-packages`
  - `--dev` 可编辑安装、`--no-deps` 跳过依赖检查、`--uninstall` 卸载
  - 普通安装后会清掉仓库里的 `build/` 和 `*.egg-info`
- README 的「安装」章节改写为一条 `bash install.sh`

## v1.2.0-linux.2 — 2026-12-19

### 新增：`staritem-adv` 高级命令行（详细参数 + 风格保留）

- 新增 `staritem/advanced_cli.py`（子命令式：`generate` / `style` / `search` / `doctor`）
  - `generate` 增加完整参数：`--prompt-file`（批量提示词）、`--random-seed`、`--name-template`、
    `--threads`、`--scale`、`--no-preview`、`--dry-run`、`--quiet`、`--keep-going`、`--json`、`--search`，以及全部风格/调色板参数
  - `style` 子命令：`show` / `convert` / `new` / `extract`
  - `search`：在 12371 条已知叫法里搜
  - `doctor`：环境 / 依赖 / 模型文件 size 对账 / 风格格式支持
  - 支持无子命令简写：`staritem-adv "红宝石镐"` == `staritem-adv generate "红宝石镐"`
  - 子命令前可写 `--models DIR`（`staritem.sh adv ...` 会自动前置该参数）
- 新增入口：
  - `./staritem.sh adv ...` / `python -m staritem adv ...` / `python -m staritem.advanced_cli ...`
  - `pyproject.toml` 增加 `staritem-adv = staritem.advanced_cli:main`；可选依赖 `yaml = ["pyyaml>=5.4"]`
- 新增 `--threads N`（或环境变量 `STARITEM_THREADS`）覆盖 ONNX Runtime 线程数（`engine.make_session`）

### 新增：风格文件（style file）—— 不使用 JSON

- 新增 `staritem/style.py`：
  - 完整档案：`.toml`（推荐，零依赖） / `.yaml` `.yml`（需 PyYAML） / `.ini` `.cfg`
  - 调色板：`.gpl`（GIMP Palette，GIMP/Aseprite 通用；参数写在 `# staritem:` 注释行）、
    `.pal` `.jasc`（JASC-PAL）、`.hex`（Lospec）
  - 字段：`name` `style`（src_mix） `network` `guidance` `steps` `seed` `palette_strength` `palette` `source`
  - 多文件合并（后面的覆盖前面的）；显式 CLI 参数覆盖风格文件
- 风格保留能力：
  - `--save-style FILE`：生成后把「生效参数 + 输出图主色」存成风格文件
  - `--style-file FILE`（可多次）：复用风格，包括调色板锁定
  - `--palette` / `--palette-lock` / `--no-palette` / `--save-palette` / `--palette-colors`
  - 调色板锁定 `lock_palette()`：按 redmean 近似感知距离找最近色，`out = (1-k)*orig + k*nearest`；
    `--palette-lock 1.0` 时输出精确落在调色板上（不改透明度）
  - 引擎 `Engine.generate()` 新增 `palette` 与 `palette_strength` 参数

### 其他

- `engine.make_session` 支持 `STARITEM_THREADS` 环境变量
- 新增 `docs/ADVANCED_CLI.md`（完整参数表、格式说明、用法示例）
- 新增 `tests/test_style_and_cli.py`（62 项回归测试：6 格式往返、错误处理、调色板锁定、CLI 解析）
- README 增加「高级 CLI」一节与文档链接
- 修复 `style convert` 未传 `--from-format` 时读错格式的问题
- 修复子命令前 `--models` 参数被位置参数吞掉的 argc/argv 解析问题

## v1.2.0 — 2026-12-19

- 首次发布：StarItem Linux 移植版（Python + onnxruntime + Tkinter），模型自 SIC-1.2 exe 提取并 SHA-256 校验