#!/usr/bin/env python3
"""StarItem 风格文件（style file）—— 常见非 JSON 格式的读写与烘焙。

「风格」包含两部分：
1. 生成参数：画风 src_mix(0.0 手绘 ~ 1.0 合成)、网络(auto/mo/jang/relay)、引导强度、步数、种子
2. 调色板：一组 RGB 颜色 + 锁定强度（生成结果的颜色按强度向调色板靠拢）

支持的文件格式（按扩展名自动识别）：
  .toml / .yaml / .yml / .ini  —— 完整风格档案（参数 + 调色板）
  .gpl                          —— GIMP / Aseprite 调色板（GIMP Palette，元数据放在注释行）
  .pal / .jasc                  —— JASC-PAL 调色板（JASC-PAL 0100 N ...）
  .hex                          —— Lospec 十六进制调色板（一行一个 rrggbb）

写法上尽量保守，保证生成的文件能被 GIMP / Aseprite / Lospec 等工具直接导入：
GPL 的元数据只放在以 `#` 开头的注释行里（`# staritem: style=0.0 network=auto ...`）。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# 格式表
# ---------------------------------------------------------------------------
FULL_FORMATS = ("toml", "yaml", "ini")
PALETTE_FORMATS = ("gpl", "pal", "hex")
ALL_FORMATS = FULL_FORMATS + PALETTE_FORMATS

EXT_TO_FORMAT = {
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".ini": "ini",
    ".cfg": "ini",
    ".gpl": "gpl",
    ".pal": "pal",
    ".jasc": "pal",
    ".hex": "hex",
}

FORMAT_EXT = {
    "toml": ".toml",
    "yaml": ".yaml",
    "ini": ".ini",
    "gpl": ".gpl",
    "pal": ".pal",
    "hex": ".hex",
}

PALETTE_ONLY_DEFAULT_STRENGTH = 0.85  # 只给调色板时默认的锁定强度


class StyleError(Exception):
    """风格文件读写/解析错误。"""


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------
@dataclass
class Style:
    """一份风格。None 表示「不指定」，由调用方回退到模型默认值。"""

    name: str = ""
    style: Optional[float] = None  # src_mix: 0 手绘 ~ 1 合成
    network: Optional[str] = None  # auto / mo / jang / relay
    guidance: Optional[float] = None
    steps: Optional[int] = None
    seed: Optional[int] = None
    palette_strength: float = 0.0  # 0..1，调色板锁定强度
    palette: list[tuple[int, int, int]] = field(default_factory=list)
    source: str = ""  # 生成/导出来源说明（可选）

    # -- 辅助 ---------------------------------------------------------
    def has_palette(self) -> bool:
        return bool(self.palette)

    def palette_hex(self) -> list[str]:
        return ["%02x%02x%02x" % tuple(c) for c in self.palette]

    def is_empty(self) -> bool:
        return not (
            self.name
            or self.style is not None
            or self.network is not None
            or self.guidance is not None
            or self.steps is not None
            or self.seed is not None
            or self.palette
        )

    def copy(self) -> "Style":
        return Style(
            name=self.name,
            style=self.style,
            network=self.network,
            guidance=self.guidance,
            steps=self.steps,
            seed=self.seed,
            palette_strength=self.palette_strength,
            palette=list(self.palette),
            source=self.source,
        )


# ---------------------------------------------------------------------------
# 颜色工具
# ---------------------------------------------------------------------------
def parse_color(value) -> tuple[int, int, int]:
    """接受 '#aabbcc' / 'aabbcc' / [r,g,b] / (r,g,b)。"""
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return (int(value[0]) & 255, int(value[1]) & 255, int(value[2]) & 255)
    if isinstance(value, str):
        s = value.strip().lstrip("#")
        if len(s) == 3:
            s = "".join(ch * 2 for ch in s)
        if len(s) == 6:
            try:
                return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
            except ValueError:
                pass
    raise StyleError(f"无法识别的颜色：{value!r}")


def color_to_hex(c: Sequence[int]) -> str:
    return "%02x%02x%02x" % (int(c[0]) & 255, int(c[1]) & 255, int(c[2]) & 255)


def extract_palette(images: Iterable[np.ndarray], max_colors: int = 24) -> list[tuple[int, int, int]]:
    """从一张或多张 RGBA 精灵里按出现次数取主色（忽略全透明像素）。"""
    counts: dict[tuple[int, int, int], int] = {}
    for img in images:
        arr = np.asarray(img)
        if arr.ndim != 3 or arr.shape[2] < 4:
            continue
        opaque = arr[..., 3] > 0
        if not opaque.any():
            continue
        px = arr[opaque][:, :3]
        uniq, cnt = np.unique(px.reshape(-1, 3), axis=0, return_counts=True)
        for row, c in zip(uniq, cnt):
            key = (int(row[0]), int(row[1]), int(row[2]))
            counts[key] = counts.get(key, 0) + int(c)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [c for c, _ in ranked[: max(1, int(max_colors))]]


def _redmean_distance(rgb: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """rgb: (N,3) float32; palette: (P,3) float32 → 距离 (N,P)。redmean 近似感知距离。"""
    r1 = rgb[:, 0:1]
    g1 = rgb[:, 1:2]
    b1 = rgb[:, 2:3]
    r2 = palette[None, :, 0]
    g2 = palette[None, :, 1]
    b2 = palette[None, :, 2]
    rmean = (r1 + r2) * 0.5
    dr = r1 - r2
    dg = g1 - g2
    db = b1 - b2
    return (2.0 + rmean / 256.0) * dr * dr + 4.0 * dg * dg + (2.0 + (255.0 - rmean) / 256.0) * db * db


def lock_palette(sprite: np.ndarray, palette: Sequence[Sequence[int]], strength: float) -> np.ndarray:
    """把不透明像素的颜色按强度向调色板最近色靠拢（strength 0..1）。不改动透明度。"""
    if strength <= 0.0 or not palette:
        return sprite
    arr = np.asarray(sprite)
    if arr.ndim != 3 or arr.shape[2] != 4:
        return sprite
    k = float(min(max(strength, 0.0), 1.0))
    out = arr.copy()
    flat = arr.reshape(-1, 4)
    dst = out.reshape(-1, 4)
    opaque = flat[:, 3] > 0
    if not opaque.any():
        return out
    rgb = flat[opaque, :3].astype(np.float32)
    pal = np.asarray([list(c) for c in palette], dtype=np.float32)
    dist = _redmean_distance(rgb, pal)
    nearest = pal[np.argmin(dist, axis=1)]
    blended = (1.0 - k) * rgb + k * nearest
    dst[opaque, :3] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# 各格式读写
# ---------------------------------------------------------------------------
def _toml_quote(s: str) -> str:
    return json.dumps(str(s), ensure_ascii=False)


def _fmt_float(v) -> str:
    return ("%g" % float(v)) if isinstance(v, (int, float)) else str(v)


def _write_toml(st: Style) -> str:
    lines = [
        "# StarItem style file (TOML)",
        "# 画风: 0.0 手绘 ~ 1.0 合成；palette 为 rrggbb；palette_strength 0..1 锁定强度",
    ]
    if st.name:
        lines.append(f"name = {_toml_quote(st.name)}")
    if st.style is not None:
        lines.append(f"style = {_fmt_float(st.style)}")
    if st.network is not None:
        lines.append(f"network = {_toml_quote(st.network)}")
    if st.guidance is not None:
        lines.append(f"guidance = {_fmt_float(st.guidance)}")
    if st.steps is not None:
        lines.append(f"steps = {int(st.steps)}")
    if st.seed is not None:
        lines.append(f"seed = {int(st.seed)}")
    if st.palette or st.palette_strength:
        lines.append(f"palette_strength = {_fmt_float(st.palette_strength)}")
    if st.palette:
        items = ", ".join(_toml_quote("%02x%02x%02x" % c) for c in st.palette)
        lines.append(f"palette = [{items}]")
    if st.source:
        lines.append(f"source = {_toml_quote(st.source)}")
    return "\n".join(lines) + "\n"


def _read_toml(text: str) -> Style:
    try:
        import tomllib
    except ModuleNotFoundError:  # Python < 3.11
        try:
            import tomli as tomllib  # type: ignore
        except ModuleNotFoundError as e:
            raise StyleError("读取 TOML 需要 Python 3.11+（内置 tomllib）或安装 tomli") from e
    data = tomllib.loads(text)
    return _style_from_dict(data)


def _write_yaml(st: Style) -> str:
    try:
        import yaml
    except ModuleNotFoundError as e:
        raise StyleError("写 YAML 需要 PyYAML（pip install pyyaml）") from e
    d = _style_to_dict(st)
    return yaml.safe_dump(d, allow_unicode=True, sort_keys=False)


def _read_yaml(text: str) -> Style:
    try:
        import yaml
    except ModuleNotFoundError as e:
        raise StyleError("读 YAML 需要 PyYAML（pip install pyyaml）") from e
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise StyleError("YAML 顶层应该是映射（key: value）")
    return _style_from_dict(data)


def _write_ini(st: Style) -> str:
    lines = ["[style]"]
    if st.name:
        lines.append(f"name = {st.name}")
    if st.style is not None:
        lines.append(f"style = {_fmt_float(st.style)}")
    if st.network is not None:
        lines.append(f"network = {st.network}")
    if st.guidance is not None:
        lines.append(f"guidance = {_fmt_float(st.guidance)}")
    if st.steps is not None:
        lines.append(f"steps = {int(st.steps)}")
    if st.seed is not None:
        lines.append(f"seed = {int(st.seed)}")
    if st.palette or st.palette_strength:
        lines.append(f"palette_strength = {_fmt_float(st.palette_strength)}")
    if st.palette:
        lines.append("palette = " + " ".join("%02x%02x%02x" % c for c in st.palette))
    if st.source:
        lines.append(f"source = {st.source}")
    return "\n".join(lines) + "\n"


def _read_ini(text: str) -> Style:
    import configparser

    cp = configparser.ConfigParser(interpolation=None)
    cp.optionxform = str  # 保留大小写
    try:
        cp.read_string(text)
    except configparser.Error as e:
        raise StyleError(f"INI 解析失败：{e}") from e
    if cp.has_section("style"):
        data = dict(cp.items("style"))
    elif cp.defaults():
        data = dict(cp.defaults())
    else:
        raise StyleError("INI 里没有 [style] 段")
    if "palette" in data and isinstance(data["palette"], str):
        data["palette"] = [c for c in re.split(r"[\s,]+", data["palette"].strip()) if c]
    return _style_from_dict(data)


def _style_to_dict(st: Style) -> dict:
    d: dict = {}
    if st.name:
        d["name"] = st.name
    if st.style is not None:
        d["style"] = float(st.style)
    if st.network is not None:
        d["network"] = st.network
    if st.guidance is not None:
        d["guidance"] = float(st.guidance)
    if st.steps is not None:
        d["steps"] = int(st.steps)
    if st.seed is not None:
        d["seed"] = int(st.seed)
    if st.palette or st.palette_strength:
        d["palette_strength"] = float(st.palette_strength)
    if st.palette:
        d["palette"] = ["#%02x%02x%02x" % c for c in st.palette]
    if st.source:
        d["source"] = st.source
    return d


def _style_from_dict(data: dict) -> Style:
    st = Style()

    def num(key):
        v = data.get(key)
        if v is None:
            return None
        try:
            return float(v)
        except (TypeError, ValueError) as e:
            raise StyleError(f"字段 {key} 不是数字：{v!r}") from e

    name = data.get("name") or data.get("style_name") or ""
    st.name = str(name)
    if (v := num("style")) is not None:
        st.style = v
    elif (v := num("src_mix")) is not None:
        st.style = v
    net = data.get("network")
    if net:
        net = str(net).strip().lower()
        if net not in ("auto", "mo", "jang", "relay"):
            raise StyleError(f"network 只能是 auto/mo/jang/relay，得到 {net!r}")
        st.network = net
    if (v := num("guidance")) is not None:
        st.guidance = v
    steps = data.get("steps")
    if steps is not None:
        try:
            st.steps = int(steps)
        except (TypeError, ValueError) as e:
            raise StyleError(f"steps 不是整数：{steps!r}") from e
    seed = data.get("seed")
    if seed is not None:
        try:
            st.seed = int(seed)
        except (TypeError, ValueError) as e:
            raise StyleError(f"seed 不是整数：{seed!r}") from e
    if (v := num("palette_strength")) is not None:
        st.palette_strength = min(max(v, 0.0), 1.0)
    elif (v := num("palette_lock")) is not None:
        st.palette_strength = min(max(v, 0.0), 1.0)
    pal = data.get("palette")
    if pal:
        if isinstance(pal, str):
            pal = [c for c in re.split(r"[\s,]+", pal.strip()) if c]
        st.palette = [parse_color(c) for c in pal]
    src = data.get("source")
    if src:
        st.source = str(src)
    return st


def _write_gpl(st: Style) -> str:
    cols = max(1, min(8, len(st.palette) or 1))
    lines = ["GIMP Palette", "Name: " + (st.name or "StarItem"), f"Columns: {cols}"]
    meta = []
    if st.style is not None:
        meta.append(f"style={_fmt_float(st.style)}")
    if st.network is not None:
        meta.append(f"network={st.network}")
    if st.guidance is not None:
        meta.append(f"guidance={_fmt_float(st.guidance)}")
    if st.steps is not None:
        meta.append(f"steps={int(st.steps)}")
    if st.seed is not None:
        meta.append(f"seed={int(st.seed)}")
    if st.palette_strength:
        meta.append(f"palette_strength={_fmt_float(st.palette_strength)}")
    if meta:
        lines.append("# staritem: " + " ".join(meta))
    lines.append("#")
    for r, g, b in st.palette:
        label = f"#{r:02x}{g:02x}{b:02x}"
        lines.append(f"{r:3d} {g:3d} {b:3d}\t{label}")
    return "\n".join(lines) + "\n"


def _read_gpl(text: str) -> Style:
    st = Style()
    lines = text.splitlines()
    if not lines or not lines[0].strip().lower().startswith("gimp palette"):
        raise StyleError("不是 GIMP Palette 文件（第一行应为 'GIMP Palette'）")
    for raw in lines[1:]:
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("name:"):
            st.name = line.split(":", 1)[1].strip()
            continue
        if low.startswith("columns:"):
            continue
        if line.startswith("#"):
            body = line.lstrip("#").strip()
            if body.lower().startswith("staritem:"):
                for tok in body.split(":", 1)[1].split():
                    if "=" not in tok:
                        continue
                    k, v = tok.split("=", 1)
                    _apply_meta_kv(st, k, v)
            continue
        m = re.match(r"^\s*(\d+)\s+(\d+)\s+(\d+)(?:\s+(.*))?$", raw)
        if m:
            r, g, b = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if not (0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255):
                raise StyleError(f"GPL 颜色超出 0-255：{raw!r}")
            st.palette.append((r, g, b))
    if st.palette and st.palette_strength == 0.0:
        st.palette_strength = PALETTE_ONLY_DEFAULT_STRENGTH
    return st


def _apply_meta_kv(st: Style, k: str, v: str) -> None:
    k = k.strip().lower()
    try:
        if k == "style":
            st.style = float(v)
        elif k == "network":
            st.network = v.strip().lower()
        elif k == "guidance":
            st.guidance = float(v)
        elif k == "steps":
            st.steps = int(v)
        elif k == "seed":
            st.seed = int(v)
        elif k in ("palette_strength", "palette_lock"):
            st.palette_strength = min(max(float(v), 0.0), 1.0)
    except ValueError as e:
        raise StyleError(f"GPL 注释里的元数据 {k}={v!r} 无法解析：{e}") from e


def _write_pal(st: Style) -> str:
    lines = ["JASC-PAL", "0100", str(len(st.palette))]
    for r, g, b in st.palette:
        lines.append(f"{r} {g} {b}")
    return "\n".join(lines) + "\n"


def _read_pal(text: str) -> Style:
    st = Style()
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) < 3 or lines[0] != "JASC-PAL":
        raise StyleError("不是 JASC-PAL 文件（第一行应为 'JASC-PAL'）")
    try:
        n = int(lines[2])
    except ValueError as e:
        raise StyleError(f"JASC-PAL 第三行应为颜色数量，得到 {lines[2]!r}") from e
    for line in lines[3 : 3 + n]:
        parts = line.split()
        if len(parts) < 3:
            raise StyleError(f"JASC-PAL 颜色行应为 'R G B'，得到 {line!r}")
        st.palette.append((int(parts[0]) & 255, int(parts[1]) & 255, int(parts[2]) & 255))
    if st.palette:
        st.palette_strength = PALETTE_ONLY_DEFAULT_STRENGTH
    return st


def _write_hex(st: Style) -> str:
    lines = ["; StarItem palette (Lospec .hex), one rrggbb per line"]
    lines += ["%02x%02x%02x" % c for c in st.palette]
    return "\n".join(lines) + "\n"


def _read_hex(text: str) -> Style:
    st = Style()
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("#"):
            line = line[1:]
        if len(line) == 3:
            line = "".join(ch * 2 for ch in line)
        if re.fullmatch(r"[0-9a-fA-F]{6}", line):
            st.palette.append(parse_color(line))
        else:
            raise StyleError(f"HEX 调色板里有无法识别的行：{raw!r}")
    if st.palette:
        st.palette_strength = PALETTE_ONLY_DEFAULT_STRENGTH
    return st


_WRITERS = {
    "toml": _write_toml,
    "yaml": _write_yaml,
    "ini": _write_ini,
    "gpl": _write_gpl,
    "pal": _write_pal,
    "hex": _write_hex,
}
_READERS = {
    "toml": _read_toml,
    "yaml": _read_yaml,
    "ini": _read_ini,
    "gpl": _read_gpl,
    "pal": _read_pal,
    "hex": _read_hex,
}


# ---------------------------------------------------------------------------
# 对外 API
# ---------------------------------------------------------------------------
def detect_format(path) -> str:
    p = Path(path)
    fmt = EXT_TO_FORMAT.get(p.suffix.lower())
    if fmt is None:
        raise StyleError(
            f"不认识风格文件格式 {p.suffix!r}；支持："
            + ", ".join("." + FORMAT_EXT[f] for f in ALL_FORMATS)
            + "（或 --style-format 强制指定）"
        )
    return fmt


def save_style(style: Style, path, fmt: Optional[str] = None) -> Path:
    p = Path(path)
    fmt = (fmt or detect_format(p)).lower()
    if fmt not in _WRITERS:
        raise StyleError(f"不支持的风格格式：{fmt}（可选 {', '.join(ALL_FORMATS)}）")
    if fmt in PALETTE_FORMATS and not style.palette:
        raise StyleError(f"{fmt} 是调色板格式，但这份风格里没有调色板（palette 为空）")
    if not p.suffix and fmt:
        p = p.with_suffix(FORMAT_EXT[fmt])
    if p.parent and not p.parent.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(_WRITERS[fmt](style), encoding="utf-8")
    return p


def load_style(path, fmt: Optional[str] = None) -> Style:
    p = Path(path)
    if not p.is_file():
        raise StyleError(f"风格文件不存在：{p}")
    fmt = (fmt or detect_format(p)).lower()
    if fmt not in _READERS:
        raise StyleError(f"不支持的风格格式：{fmt}")
    text = p.read_text(encoding="utf-8")
    st = _READERS[fmt](text)
    if not st.name:
        st.name = p.stem
    return st


def describe(st: Style) -> str:
    """人读的风格摘要（表格文本，不是 JSON）。"""
    rows = [
        ("名称", st.name or "（未命名）"),
        (
            "画风 src_mix",
            "（未指定）"
            if st.style is None
            else f"{st.style:.2f}  " + ("手绘" if st.style < 0.5 else "合成"),
        ),
        ("网络", st.network or "（未指定）"),
        ("引导强度 guidance", "（未指定）" if st.guidance is None else f"{st.guidance:g}"),
        ("步数 steps", "（未指定）" if st.steps is None else str(st.steps)),
        ("种子 seed", "（未指定）" if st.seed is None else str(st.seed)),
        ("调色板锁定强度", f"{st.palette_strength:g}"),
        ("调色板颜色数", str(len(st.palette))),
        (
            "调色板",
            " ".join("#" + color_to_hex(c) for c in st.palette) if st.palette else "（无）",
        ),
    ]
    w = max(len(k) for k, _ in rows)
    out = [f"{k:<{w}}  {v}" for k, v in rows]
    if st.source:
        out.append(f"{'来源':<{w}}  {st.source}")
    return "\n".join(out)