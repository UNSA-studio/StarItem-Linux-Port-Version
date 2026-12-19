#!/usr/bin/env bash
# StarItem Linux 移植版启动脚本（Proot / Termux / 普通 Linux 通用）
# 用法：
#   ./staritem.sh                         图形界面
#   ./staritem.sh "红宝石镐"               命令行生成（简明 CLI）
#   ./staritem.sh cli "红宝石镐" --seed 7
#   ./staritem.sh adv generate "红宝石镐" --style-file forest.gpl   # 高级 CLI（详细参数 + 风格保留）
#   ./staritem.sh adv style show forest.toml
#   ./staritem.sh adv doctor
# 模型目录默认放在 /sdcard/StarItem-Linux/models（可用 STARITEM_MODELS 覆盖）
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS="${STARITEM_MODELS:-/sdcard/StarItem-Linux/models}"
if [ ! -f "$MODELS/manifest.json" ] && [ -f "$HERE/models/manifest.json" ]; then
  MODELS="$HERE/models"
fi
export STARITEM_MODELS="$MODELS"
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"

# 没有图形显示时自动开一个虚拟屏（方便在纯 SSHD 里跑）
if [ -z "${DISPLAY:-}" ] && [ -z "${WAYLAND_DISPLAY:-}" ]; then
  DISPLAY=:99
  export DISPLAY
  if ! [ -e "/tmp/.X11-unix/X99" ] && command -v Xvfb >/dev/null 2>&1; then
    Xvfb :99 -screen 0 1280x800x24 >/dev/null 2>&1 &
    sleep 1
  fi
fi

if [ "$#" -eq 0 ] || [ "$1" = "gui" ]; then
  shift 2>/dev/null || true
  exec python3 -m staritem gui --models "$MODELS" "$@"
fi
if [ "$1" = "adv" ] || [ "$1" = "advanced" ]; then
  shift
  exec python3 -m staritem.advanced_cli --models "$MODELS" "$@"
fi
if [ "$1" = "cli" ] || [ "$1" = "--cli" ]; then
  shift
  exec python3 -m staritem cli --models "$MODELS" "$@"
fi
exec python3 -m staritem cli --models "$MODELS" "$@"
