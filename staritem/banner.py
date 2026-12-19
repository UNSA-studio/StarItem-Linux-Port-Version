#!/usr/bin/env python3
"""StarItem 的终端品牌横幅（ASCII art）。

只用 `/ \\ | - _ ' ,` 这类字符拼，不用图片、不用外框字符（终端字体兼容性最好）。
三个尺寸：
  full()        完整横幅：左侧四角星 logo + 右侧信息 + 常用命令
  wordmark()    SIC 字块
  one_line()    单行标语
  tiny()        极简一行（生成时贴在 stderr 顶部，不干扰 stdout）
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

VERSION = "1.2.0"
MODEL = "SIC-1.2"

# 左侧 logo：四角星（双层轮廓），每行定宽 13 列
LOGO = [
    "      /\\     ",
    "     /  \\    ",
    "    /    \\   ",
    "   /  /\\  \\  ",
    "  /  /  \\  \\ ",
    " /  /    \\  \\",
    " \\  \\    /  /",
    "  \\  \\  /  / ",
    "   \\  \\/  /  ",
    "    \\    /   ",
    "     \\  /    ",
    "      \\/     ",
]

# 名称用 - | / \ _ 拼的字块（SIC）
WORDMARK = [
    " ___ ___ ___ ",
    "/ __|_ _/ __|",
    "\\__ \\| | (__ ",
    "|___/___\\___|",
]


def _c(code: str, text: str) -> str:
    """ANSI 上色；非 TTY 或 NO_COLOR 时原样返回。"""
    if os.environ.get("NO_COLOR") or not getattr(sys.stdout, "isatty", lambda: False)():
        return text
    return f"\033[{code}m{text}\033[0m"


INK = "38;5;251"    # 墨色
SEAL = "38;5;131"   # 朱砂（星点/强调）
MUTED = "38;5;245"  # 次要信息
GREEN = "38;5;109"  # 黛青（命令）

RULE = "-" * 33


def _find_models() -> str:
    cands = []
    env = os.environ.get("STARITEM_MODELS")
    if env:
        cands.append(Path(env))
    here = Path(__file__).resolve().parent.parent
    cands += [here / "models", Path("/sdcard/StarItem-Linux/models")]
    for c in cands:
        if (c / "manifest.json").is_file() and (c / "unet.onnx").is_file():
            return str(c)
    return "（未找到，运行 sic doctor 查看）"


def _info_lines(show_paths: bool = True) -> list[str]:
    lines = [
        _c(INK, "StarItem") + "   " + _c(SEAL, MODEL) + _c(MUTED, f"   v{VERSION}"),
        _c(MUTED, RULE),
        _c(INK, "Text to 16x16 item sprites"),
        _c(MUTED, "Linux Port Version · UNSA Studio"),
    ]
    if show_paths:
        lines += [
            _c(MUTED, RULE),
            _c(MUTED, "Models  ") + _find_models(),
            _c(MUTED, "Output  ") + os.environ.get(
                "STARITEM_OUT", "/sdcard/StarItem-Linux/sprite-out"
            ),
            _c(MUTED, "Python  ") + f"{sys.version.split()[0]}  ·  {os.cpu_count()} threads",
        ]
    lines += [
        _c(MUTED, RULE),
        _c(GREEN, 'sic generate "红宝石镐"') + _c(MUTED, "    生成 4 张"),
        _c(GREEN, "sic generate --help") + _c(MUTED, "          全部参数"),
        _c(GREEN, "sic doctor") + _c(MUTED, "                   环境自检"),
        _c(GREEN, "sic --help") + _c(MUTED, "                  命令一览"),
    ]
    return lines


def full(show_paths: bool = True) -> str:
    """完整横幅：左侧 logo + 右侧信息。"""
    left = LOGO
    right = _info_lines(show_paths)
    rows = max(len(left), len(right))
    out = []
    for i in range(rows):
        l = _c(SEAL, left[i]) if i < len(left) else " " * 13
        r = right[i] if i < len(right) else ""
        out.append(f"{l}  {r}".rstrip())
    return "\n".join(out)


def wordmark() -> str:
    """只有 SIC 字块。"""
    out = [_c(SEAL, ln) for ln in WORDMARK]
    out.append(_c(MUTED, f"  StarItem {MODEL} · v{VERSION} · Linux Port Version"))
    return "\n".join(out)


def one_line() -> str:
    """单行标语。"""
    return (
        _c(INK, "StarItem")
        + " "
        + _c(SEAL, MODEL)
        + _c(MUTED, f"  v{VERSION}  ·  Linux Port Version  ·  Text to 16x16 item sprites")
    )


def tiny() -> str:
    """一行带星的极简标识（生成时贴在 stderr 顶部，不干扰 stdout）。"""
    return _c(SEAL, " * ") + _c(INK, "StarItem") + _c(MUTED, f" {MODEL} · v{VERSION}")


if __name__ == "__main__":
    print(full())
    print()
    print(wordmark())
    print()
    print(one_line())
    print(tiny())
