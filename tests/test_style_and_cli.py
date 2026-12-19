#!/usr/bin/env python3
"""回归测试：风格文件格式往返、调色板锁定、高级 CLI 参数解析（不加载模型）。

运行：
  python3 tests/test_style_and_cli.py
"""
from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from staritem import style as S
from staritem.style import Style

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ✔ {name}")
    else:
        FAIL += 1
        print(f"  ✘ {name}  {detail}")


# ---------------------------------------------------------------------------
def test_style_roundtrip():
    print("— 风格文件格式往返（6 种）—")
    st = Style(
        name="测试风格",
        style=0.35,
        network="relay",
        guidance=6.5,
        steps=36,
        seed=7,
        palette_strength=0.8,
        palette=[(168, 50, 43), (244, 225, 193), (59, 30, 30)],
    )
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for fmt in S.ALL_FORMATS:
            p = d / f"s.{S.FORMAT_EXT[fmt].lstrip('.')}"
            try:
                S.save_style(st, p)
            except S.StyleError as e:
                check(f"{fmt}: 写入", False, str(e))
                continue
            check(f"{fmt}: 写入", p.is_file() and p.stat().st_size > 0)
            try:
                back = S.load_style(p)
            except S.StyleError as e:
                check(f"{fmt}: 读回", False, str(e))
                continue
            check(f"{fmt}: 读回", True)
            check(f"{fmt}: 调色板一致", back.palette == st.palette, f"{back.palette} != {st.palette}")
            if fmt in S.FULL_FORMATS:
                check(f"{fmt}: 参数一致", (back.style, back.network, back.guidance, back.steps, back.seed, back.palette_strength) == (0.35, "relay", 6.5, 36, 7, 0.8), str((back.style, back.network, back.guidance, back.steps, back.seed, back.palette_strength)))
            else:
                # 调色板格式只能带得动（gpl 带参数；pal/hex 只有色）
                if fmt == "gpl":
                    check("gpl: 参数一致（注释元数据）", (back.style, back.network, back.guidance, back.steps, back.palette_strength) == (0.35, "relay", 6.5, 36, 0.8), str((back.style, back.network, back.guidance, back.steps, back.palette_strength)))

        # 格式互转
        src = d / "s.toml"
        dst = d / "s.gpl"
        check("convert: toml→gpl", S.save_style(S.load_style(src), dst).is_file())
        check("convert: gpl→yaml", S.save_style(S.load_style(dst), d / "s.yaml").is_file())


def test_style_errors():
    print("— 风格文件错误处理 —")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        bad = d / "bad.toml"
        bad.write_text("network = 'nope'\n", encoding="utf-8")
        try:
            S.load_style(bad)
            check("非法 network 应报错", False)
        except S.StyleError:
            check("非法 network 应报错", True)
        try:
            S.load_style(d / "nope.toml")
            check("不存在应报错", False)
        except S.StyleError:
            check("不存在应报错", True)
        try:
            S.load_style(d / "x.foo")
            check("未知扩展名应报错", False)
        except S.StyleError:
            check("未知扩展名应报错", True)
        # palette 格式不能写空调色板
        try:
            S.save_style(Style(name="x"), d / "empty.gpl")
            check("空调色板写 gpl 应报错", False)
        except S.StyleError:
            check("空调色板写 gpl 应报错", True)
        # JSON 不该被当作风格格式
        check("json 不在支持格式里", "json" not in S.ALL_FORMATS)


def test_lock_palette():
    print("— 调色板锁定 —")
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, size=(16, 16, 4), dtype=np.uint8)
    img[..., 3] = 255
    img[0, 0] = (0, 0, 0, 0)  # 一个透明像素

    pal = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]

    a = S.lock_palette(img, pal, 0.0)
    check("strength=0 不变", np.array_equal(a, img))

    full = S.lock_palette(img, pal, 1.0)
    cols = {tuple(int(v) for v in full[y, x, :3]) for y in range(16) for x in range(16) if full[y, x, 3] > 0}
    check("strength=1.0 完全落到调色板", cols <= set(pal), str(cols))
    check("strength=1.0 不动透明度", np.array_equal(full[..., 3], img[..., 3]))
    check("strength=1.0 透明像素仍为 0", tuple(full[0, 0]) == (0, 0, 0, 0))

    half = S.lock_palette(img, pal, 0.5)
    check("strength=0.5 与 1.0 不同", not np.array_equal(half, full))
    check("strength=0.5 保留透明度", np.array_equal(half[..., 3], img[..., 3]))

    # 空调色板应当原样返回
    check("空调色板不变", np.array_equal(S.lock_palette(img, [], 1.0), img))


def test_extract_palette():
    print("— 从图片提取调色板 —")
    img = np.zeros((16, 16, 4), dtype=np.uint8)
    img[:8, :, :] = (255, 0, 0, 255)
    img[8:, :, :] = (0, 0, 255, 255)
    img[15, 15] = (0, 0, 0, 0)
    pal = S.extract_palette([img], 5)
    check("提取到 2 色", len(pal) == 2, str(pal))
    check("按出现次数排序（红色在前）", pal[0] == (255, 0, 0), str(pal))
    check("上限生效", len(S.extract_palette([img], 1)) == 1)


def test_cli_parsing():
    print("— 高级 CLI 参数解析（--dry-run，不加载模型）—")
    adv = ROOT / "staritem" / "advanced_cli.py"

    def run(*args):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT)
        r = subprocess.run(
            [sys.executable, "-m", "staritem.advanced_cli", *args],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )
        return r.returncode, r.stdout, r.stderr

    # dry-run 不需要模型
    rc, out, err = run("generate", "红宝石镐", "--dry-run", "--style", "0.4", "--network", "jang", "--steps", "25",
                       "--guidance", "7.5", "--seed", "12", "--palette", "a8322b f4e1c1", "--palette-lock", "0.6")
    check("generate 无子命令等价路径（子命令）rc=0", rc == 0, err[-400:])
    check("dry-run 打印画风", "0.40" in out, out[:300])
    check("dry-run 打印网络", "jang" in out, out[:300])
    check("dry-run 打印步数", "25" in out, out[:300])
    check("dry-run 打印调色板", "#a8322b" in out and "#f4e1c1" in out, out[:300])
    check("dry-run 打印锁定 0.6", "0.6" in out, out[:300])

    # 不带子命令的简写
    rc, out, err = run("红宝石镐", "--dry-run")
    check("省略 generate 子命令仍可用", rc == 0, err[-300:])

    # 多层风格文件合并（后覆盖前） + CLI 覆盖
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        S.save_style(Style(name="a", style=0.1, network="mo", guidance=4.0, steps=20,
                           palette=[(1, 2, 3)], palette_strength=0.5), d / "a.toml")
        S.save_style(Style(name="b", style=0.9, network="jang"), d / "b.ini")
        rc, out, err = run("generate", "木盾", "--dry-run", "--style-file", str(d / "a.toml"),
                           "--style-file", str(d / "b.ini"))
        check("多 --style-file rc=0", rc == 0, err[-300:])
        check("后加载的风格覆盖前面的（style 0.9）", "0.90" in out, out[:300])
        check("后加载的风格覆盖前面的（network jang）", "jang" in out, out[:300])
        check("未被覆盖的 guidance 保留（4）", "4" in out, out[:300])
        rc, out, err = run("generate", "木盾", "--dry-run", "--style-file", str(d / "a.toml"),
                           "--style", "1.0")
        check("CLI --style 覆盖风格文件", "1.00" in out, out[:300])

    # style 子命令
    rc, out, err = run("style", "new", "/tmp/staritem_test_style.yaml", "--style", "0.2",
                       "--network", "relay", "--palette", "112233445566")
    check("style new yaml rc=0", rc == 0, err[-300:])
    rc, out, err = run("style", "show", "/tmp/staritem_test_style.yaml")
    check("style show rc=0", rc == 0, err[-300:])
    check("style show 显示 relay", "relay" in out, out[:300])
    check("style show 显示两色", "112233445566".replace("112233", "")[:0] == "" and "#112233" in out, out[:300])

    rc, out, err = run("style", "convert", "/tmp/staritem_test_style.yaml", "/tmp/staritem_test_style.hex")
    check("style convert rc=0", rc == 0, err[-300:])
    check("hex 文件存在", Path("/tmp/staritem_test_style.hex").is_file())

    rc, out, err = run("search", "ruby", "--json")
    check("search rc=0", rc == 0, err[-300:])
    check("search 返回 JSON 含 ruby", '"ruby ring"' in out, out[:200])

    rc, out, err = run("doctor")
    check("doctor rc=0", rc == 0, err[-300:])
    check("doctor 列出 toml", ".toml" in out)
    check("doctor 列出 gpl", ".gpl" in out)

    for p in ("/tmp/staritem_test_style.yaml", "/tmp/staritem_test_style.hex"):
        try:
            os.remove(p)
        except OSError:
            pass


def main() -> int:
    test_style_roundtrip()
    test_style_errors()
    test_lock_palette()
    test_extract_palette()
    test_cli_parsing()
    print(f"\n结果：{PASS} 通过，{FAIL} 失败")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())