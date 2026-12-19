#!/usr/bin/env bash
# StarItem Linux 移植版 一键安装（装进当前 Python 环境 / Proot 的 site-packages）
#
# 用法：
#   bash install.sh            # 装依赖 + 装包（普通安装，真装进 site-packages）
#   bash install.sh --uninstall
#   bash install.sh --no-deps  # 跳过 Python 依赖检查/安装
#   bash install.sh --dev      # 可编辑安装（-e，改仓库代码立即生效）
#
# 装完得到：staritem（GUI）、staritem-cli（简明 CLI）、staritem-adv（高级 CLI）
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
MODE=install
DEV=""
NO_DEPS=""

while [ $# -gt 0 ]; do
  case "$1" in
    --uninstall) MODE=uninstall ;;
    --dev|-e) DEV="-e" ;;
    --no-deps) NO_DEPS=1 ;;
    -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "未知参数：$1（--help 看用法）" >&2; exit 2 ;;
  esac
  shift
done

command -v "$PY" >/dev/null 2>&1 || { echo "✘ 找不到 $PY，先装 Python 3.10+"; exit 1; }

if [ "$MODE" = uninstall ]; then
  "$PY" -m pip uninstall -y staritem --break-system-packages || "$PY" -m pip uninstall -y staritem || exit 1
  echo "✔ 已卸载 staritem"
  exit 0
fi

"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' \
  || { echo "✘ 需要 Python 3.10+（当前 $("$PY" -c 'import sys;print(sys.version.split()[0])')）"; exit 1; }
echo "✔ Python $("$PY" -c 'import sys;print(sys.version.split()[0])')"

# PEP 668：Ubuntu 24（含 Proot）标记了 EXTERNALLY-MANAGED，需要 --break-system-packages
PIP_ARGS=""
if "$PY" -c 'import os,sysconfig,sys; sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_path("stdlib"),"EXTERNALLY-MANAGED")) else 1)'; then
  PIP_ARGS="--break-system-packages"
  echo "· 检测到 PEP 668（EXTERNALLY-MANAGED），自动加 --break-system-packages"
fi

# 依赖检查（只查基础 4 个；PyYAML 可选）
if [ -z "$NO_DEPS" ]; then
  MISSING=$("$PY" -c '
import importlib.util as u
print(" ".join(p for m,p in [("numpy","numpy"),("onnxruntime","onnxruntime"),("tokenizers","tokenizers"),("PIL","pillow")] if u.find_spec(m) is None))
')
  if [ -n "$MISSING" ]; then
    echo "· 缺少 Python 包：$MISSING → 安装"
    "$PY" -m pip install $PIP_ARGS $MISSING || { echo "✘ 依赖安装失败"; exit 1; }
  else
    echo "✔ Python 依赖已齐全（numpy / onnxruntime / tokenizers / pillow）"
  fi
  NO_DEPS=1
fi
"$PY" -c 'import yaml' 2>/dev/null || echo "· 可选：pip install pyyaml 可启用 .yaml 风格文件"

# 装包
[ -n "$NO_DEPS" ] && DEPS_ARG="--no-deps" || DEPS_ARG=""
# shellcheck disable=SC2086
"$PY" -m pip install $PIP_ARGS $DEPS_ARG $DEV "$HERE" || { echo "✘ 安装失败（权限不足？请用 root 或 venv）"; exit 1; }

# 普通安装（非 -e）会把 setuptools 的 build/ 与 *.egg-info 留在仓库里，顺手清掉
if [ -z "$DEV" ]; then
  rm -rf "$HERE/build" "$HERE"/*.egg-info
fi

# 自检（在 /tmp 下查，避免 cwd 是仓库目录时 import 命中本地源码）
echo
WHERE="$(cd /tmp && "$PY" -c 'import staritem;print(staritem.__file__)' 2>/dev/null)"
echo "✔ $("$PY" -m pip show staritem 2>/dev/null | sed -n 's/^Version: /staritem v/p')  模块：$WHERE"
SCRIPTS_DIR=$("$PY" -c 'import sysconfig;print(sysconfig.get_path("scripts"))')
for c in sic staritem staritem-cli staritem-adv; do
  if command -v "$c" >/dev/null 2>&1; then
    echo "  $c -> $(command -v "$c")"
  else
    echo "  [!] 找不到 $c（它在 $SCRIPTS_DIR 里，需要加进 PATH）"
  fi
done
case ":$PATH:" in
  *":$SCRIPTS_DIR:"*) echo "  OK  PATH 已包含 $SCRIPTS_DIR（直接敲 sic 即可）" ;;
  *) echo "  [!] $SCRIPTS_DIR 不在 PATH 里，请加：export PATH=\"$SCRIPTS_DIR:\$PATH\"" ;;
esac

MODELS="${STARITEM_MODELS:-/sdcard/StarItem-Linux/models}"
if [ -f "$MODELS/manifest.json" ] && [ -f "$MODELS/unet.onnx" ]; then
  echo "✔ 模型目录就绪：$MODELS"
else
  echo "⚠ 没找到模型（$MODELS）——模型不在 GitHub，去 https://item.star117.dev 下载"
  echo "  或从 exe 提取： python3 scripts/extract_from_exe.py StarItem_SIC-1.2.exe --out $MODELS"
fi
echo "试试： sic  /  sic doctor  /  sic generate \"红宝石镐\" --seed 7"