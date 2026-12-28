#!/usr/bin/env python3
"""StarItem 高级命令行（staritem-adv）—— 详细参数 + 风格保留（style file）。

子命令：
  generate / gen   生成贴图（完整参数、批量提示词、参考图、风格文件）
  style            风格文件管理：show / convert / new / extract
  search           在已知物品名里搜索
  doctor           检查依赖、模型与运行环境

设计要点：
- 优先级：显式 CLI 参数 > --style-file 中的值 > 模型默认值
- 风格文件支持常见非 JSON 格式：.toml .yaml/.yml .ini（完整档案）与 .gpl .pal/.jasc .hex（调色板）
- --save-style 把「本次实际生效的参数 + 输出图主色调色板」存成风格文件，供以后 --style-file 复现

不带子命令时等同于 generate（兼容 `staritem-adv "红宝石镐"` 这类用法）。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import banner as B
from . import style as S
from .engine import DEFAULT_GUIDANCE, DEFAULT_STEPS, Engine, EngineError, SIDE
from .style import Style, StyleError


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def find_models_default() -> Path:
    cands = []
    env = os.environ.get("STARITEM_MODELS")
    if env:
        cands.append(Path(env))
    here = Path(__file__).resolve().parent.parent
    cands += [
        here / "models",
        Path("/sdcard/StarItem-Linux/models"),
        Path("/storage/emulated/0/StarItem-Linux/models"),
    ]
    for c in cands:
        if (c / "manifest.json").is_file() and (c / "unet.onnx").is_file():
            return c
    return cands[0] if cands else Path("models")


def slug(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text).strip("_") or "item"


def norm_format(value: str) -> str:
    f = str(value).strip().lower().lstrip(".")
    aliases = {"jasc": "pal", "cfg": "ini", "yml": "yaml"}
    f = aliases.get(f, f)
    if f not in S.ALL_FORMATS:
        raise StyleError(f"不支持的格式 {value!r}（可选：{', '.join(S.ALL_FORMATS)}）")
    return f


def preview_grid(sprites, scale: int = 10, bg=(246, 243, 235)) -> Image.Image:
    """把若干张 16x16 精灵放大拼成一行（带浅色底，方便看透明区域）。"""
    side = SIDE * scale
    out = Image.new("RGBA", (side * len(sprites), side), (*bg, 255))
    for i, sp in enumerate(sprites):
        img = Image.fromarray(sp, "RGBA").resize((side, side), Image.NEAREST)
        out.alpha_composite(img, (i * side, 0))
    return out


def spinner(verbose: bool):
    """返回一个 progress 回调：显示进度行（stderr）。"""
    state = {"last": 0.0}

    def cb(done, total):
        if not verbose:
            return
        now = time.time()
        if done >= total or now - state["last"] > 0.3:
            state["last"] = now
            pct = 100.0 * done / max(total, 1)
            w = 24
            filled = int(w * done / max(total, 1))
            bar = "█" * filled + "·" * (w - filled)
            sys.stderr.write(f"\r  [{bar}] {pct:5.1f}%  ({done}/{total})")
            sys.stderr.flush()
            if done >= total:
                sys.stderr.write("\n")
                sys.stderr.flush()

    return cb


def _eff_style(args: argparse.Namespace) -> Style:
    """按「CLI 参数 > --style-file > 空」的优先级得到一份实际生效的 Style。"""
    st = Style()
    for path in args.style_file or []:
        try:
            loaded = S.load_style(path, norm_format(args.style_format) if args.style_format else None)
        except StyleError as e:
            raise SystemExit(f"风格文件读取失败：{e}")
        # 后出现的覆盖先出现的（只覆盖非 None）
        if loaded.name:
            st.name = loaded.name
        if loaded.style is not None:
            st.style = loaded.style
        if loaded.network is not None:
            st.network = loaded.network
        if loaded.guidance is not None:
            st.guidance = loaded.guidance
        if loaded.steps is not None:
            st.steps = loaded.steps
        if loaded.seed is not None:
            st.seed = loaded.seed
        if loaded.palette:
            st.palette = list(loaded.palette)
            st.palette_strength = loaded.palette_strength
        st.source = loaded.source or st.source

    # CLI 显式参数覆盖
    if args.style is not None:
        st.style = args.style
    if args.network is not None:
        st.network = args.network
    if args.guidance is not None:
        st.guidance = args.guidance
    if args.steps is not None:
        st.steps = args.steps
    if args.seed is not None:
        st.seed = args.seed
    if args.palette_lock is not None:
        st.palette_strength = args.palette_lock
    if args.no_palette:
        st.palette = []
        st.palette_strength = 0.0
    if args.palette:
        try:
            st.palette = _parse_palette_arg(args.palette)
        except StyleError as e:
            raise SystemExit(f"--palette 解析失败：{e}")
        if args.palette_lock is None and st.palette_strength == 0.0:
            st.palette_strength = S.PALETTE_ONLY_DEFAULT_STRENGTH
    return st


def _read_prompt_file(path: str) -> list[str]:
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"提示词文件不存在：{p}")
    out = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        out.append(line)
    return out


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------
def cmd_generate(args: argparse.Namespace) -> int:
    prompts: list[str] = list(args.prompts or [])
    for pf in args.prompt_file or []:
        prompts += _read_prompt_file(pf)

    if args.search is not None and not prompts:
        return _do_search(args.search, args.models, args.limit, args.json)

    if not prompts:
        print("没有提示词。给个物品名，比如：staritem-adv \"红宝石镐\"", file=sys.stderr)
        return 2

    if not (1 <= int(args.count) <= 16):
        print(f"--count 必须在 1~16 之间（得到 {args.count}）", file=sys.stderr)
        return 2

    models = Path(args.models) if args.models else find_models_default()
    if args.threads:
        os.environ["STARITEM_THREADS"] = str(args.threads)

    st = _eff_style(args)

    if args.dry_run:
        print("—— 生效参数（dry-run）——")
        print(S.describe(st))
        print(f"提示词：{len(prompts)} 条 → {prompts[:5]}{' …' if len(prompts) > 5 else ''}")
        print(f"模型目录：{models}")
        print(f"输出目录：{args.out}")
        return 0

    try:
        eng = Engine(models)
    except EngineError as e:
        print(f"错误：{e}", file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 参考图（只解析一次）
    draft = None
    ref_info = None
    if args.ref:
        try:
            draft, by_model, background = eng.reference_draft(args.ref)
        except EngineError as e:
            print(f"错误：{e}", file=sys.stderr)
            return 1
        ref_info = {"file": os.path.basename(args.ref), "background": background, "by_model": by_model}
        if not args.quiet:
            print(
                f"参考图：{ref_info['file']}（背景：{background}{'，模型抠图' if by_model else ''}）",
                file=sys.stderr,
            )

    progress = spinner(not args.quiet)
    records = []

    defaults_steps = int(eng.bin.defaults.get("steps", DEFAULT_STEPS) or DEFAULT_STEPS)
    defaults_guidance = float(eng.bin.defaults.get("guidance", DEFAULT_GUIDANCE) or DEFAULT_GUIDANCE)

    for n, prompt in enumerate(prompts):
        if args.random_seed:
            seed = int.from_bytes(os.urandom(4), "little") % 1_000_000_000
        elif st.seed is not None:
            seed = int(st.seed) + n
        else:
            seed = n

        steps = int(st.steps) if st.steps is not None else defaults_steps
        guidance = float(st.guidance) if st.guidance is not None else defaults_guidance
        network = st.network or "auto"
        style_val = st.style  # None → 由引擎按别名/默认决定

        if not args.quiet:
            print(
                f"[{n + 1}/{len(prompts)}] {prompt}  seed={seed} steps={steps} guidance={guidance:g} net={network}",
                file=sys.stderr,
            )

        try:
            out = eng.generate(
                prompt,
                count=int(args.count),
                seed=seed,
                steps=steps,
                guidance=guidance,
                style=style_val,
                use_expand=not args.no_expand,
                network=network,
                init_draft=draft,
                ref_strength=float(args.ref_strength),
                ref_colors=float(args.ref_colors),
                palette=st.palette or None,
                palette_strength=float(st.palette_strength) if st.palette else 0.0,
                progress=progress,
            )
        except EngineError as e:
            print(f"生成失败：{e}", file=sys.stderr)
            if not args.keep_going:
                return 1
            continue

        s = slug(prompt)
        files = []
        for k, sp in enumerate(out["sprites"]):
            name = args.name_template.format(
                slug=s, seed=seed, index=k + 1, prompt=prompt, count=len(out["sprites"])
            )
            if not name.lower().endswith(".png"):
                name += ".png"
            p = out_dir / name
            Image.fromarray(sp, "RGBA").save(p)
            files.append(str(p))

        preview_path = None
        if not args.no_preview:
            preview_path = str(out_dir / f"{s}_{seed}_preview.png")
            preview_grid(out["sprites"], int(args.scale)).save(preview_path)

        rec = {
            "prompt": prompt,
            "sent_to_model": out["prompt"],
            "seed": seed,
            "steps": steps,
            "guidance": guidance,
            "style": out["style"],
            "network_request": network,
            "networks": out["networks"],
            "route": out["route"],
            "files": files,
            "preview": preview_path,
            "ref": ref_info,
            "palette_locked": bool(st.palette) and st.palette_strength > 0,
            "palette_strength": st.palette_strength if st.palette else 0.0,
        }
        if args.save_palette:
            pal = S.extract_palette(out["sprites"], int(args.palette_colors))
            pal_path = out_dir / f"{s}_{seed}_palette.gpl"
            st_pal = Style(
                name=f"{s}-{seed}",
                palette=pal,
                palette_strength=args.palette_lock or S.PALETTE_ONLY_DEFAULT_STRENGTH,
            )
            S.save_style(st_pal, pal_path)
            rec["palette_file"] = str(pal_path)
        records.append(rec)

        if not args.quiet:
            print(f"  → {len(files)} 张 + 预览：{preview_path or '（跳过）'}", file=sys.stderr)
            print(f"    提示词送模型：{out['prompt']}", file=sys.stderr)

    # 保存风格（实际生效的 + 输出图主色）
    if args.save_style:
        sprites_all = []
        for rec in records:
            for f in rec["files"]:
                try:
                    sprites_all.append(np.asarray(Image.open(f).convert("RGBA")))
                except Exception:
                    pass
        save = st.copy()
        if args.style_name:
            save.name = args.style_name
        elif not save.name:
            save.name = Path(args.save_style).stem
        if sprites_all:
            save.palette = S.extract_palette(sprites_all, int(args.palette_colors))
            if args.palette_lock is not None:
                save.palette_strength = args.palette_lock
            elif save.palette_strength == 0.0:
                save.palette_strength = S.PALETTE_ONLY_DEFAULT_STRENGTH
        save.source = "staritem-adv generate " + " ".join(prompts[:3]) + (" …" if len(prompts) > 3 else "")
        try:
            saved = S.save_style(
                save,
                args.save_style,
                norm_format(args.save_style_format) if args.save_style_format else None,
            )
        except StyleError as e:
            print(f"风格保存失败：{e}", file=sys.stderr)
            return 1
        if not args.quiet:
            print(
                f"风格已保存：{saved}（{len(save.palette)} 色·锁定 {save.palette_strength:g}）",
                file=sys.stderr,
            )
        for rec in records:
            rec["style_file"] = str(saved)

    if args.json:
        import json

        print(json.dumps(records if len(records) != 1 else records[0], ensure_ascii=False))
    elif not args.quiet:
        for rec in records:
            nets = ",".join(rec["networks"])
            stv = "—" if rec["style"] is None else f"{rec['style']:.2f}"
            print(f"[{rec['prompt']}] seed={rec['seed']} style={stv} net={nets} → {rec['files'][0]} …")

    return 0


# ---------------------------------------------------------------------------
# style 子命令
# ---------------------------------------------------------------------------
def cmd_style_show(args: argparse.Namespace) -> int:
    try:
        fmt = norm_format(args.format) if args.format else None
        st = S.load_style(args.path, fmt)
    except StyleError as e:
        print(f"错误：{e}", file=sys.stderr)
        return 1
    if args.json:
        import json

        d = S._style_to_dict(st)
        d["format"] = fmt or S.detect_format(args.path)
        print(json.dumps(d, ensure_ascii=False))
    else:
        print(S.describe(st))
    return 0


def cmd_style_convert(args: argparse.Namespace) -> int:
    try:
        st = S.load_style(args.input, norm_format(args.from_format) if args.from_format else None)
        path = S.save_style(st, args.output, norm_format(args.to_format) if args.to_format else None)
    except StyleError as e:
        print(f"错误：{e}", file=sys.stderr)
        return 1
    print(f"已转换：{args.input} → {path}")
    print(S.describe(st))
    return 0


def _parse_palette_arg(token: str) -> list[tuple[int, int, int]]:
    """'aabbcc 334455' / '#aabbcc,#334455' / 'aabbcc334455'（连写）→ 颜色列表。"""
    parts = [t for t in token.replace(",", " ").split() if t]
    if len(parts) == 1 and len(parts[0]) > 6 and len(parts[0]) % 6 == 0 and not parts[0].startswith("#"):
        s = parts[0]
        parts = [s[i : i + 6] for i in range(0, len(s), 6)]
    return [S.parse_color(c) for c in parts]


def cmd_style_new(args: argparse.Namespace) -> int:
    st = Style(name=args.name or Path(args.output).stem)
    if args.style is not None:
        st.style = float(args.style)
    if args.network is not None:
        st.network = args.network
    if args.guidance is not None:
        st.guidance = float(args.guidance)
    if args.steps is not None:
        st.steps = int(args.steps)
    if args.seed is not None:
        st.seed = int(args.seed)
    if args.palette:
        try:
            st.palette = _parse_palette_arg(args.palette)
        except StyleError as e:
            print(f"错误：{e}", file=sys.stderr)
            return 1
        st.palette_strength = float(args.palette_lock) if args.palette_lock is not None else S.PALETTE_ONLY_DEFAULT_STRENGTH
    elif args.palette_lock is not None:
        st.palette_strength = float(args.palette_lock)
    try:
        path = S.save_style(st, args.output, norm_format(args.format) if args.format else None)
    except StyleError as e:
        print(f"错误：{e}", file=sys.stderr)
        return 1
    print(f"已创建：{path}")
    print(S.describe(st))
    return 0


def cmd_style_extract(args: argparse.Namespace) -> int:
    """从一张或多张图片里取主色，写成风格文件（.gpl/.hex/.toml/...）。"""
    imgs = []
    for pattern in args.images:
        p = Path(pattern)
        if p.is_dir():
            paths = sorted(x for x in p.iterdir() if x.suffix.lower() == ".png")
        else:
            paths = [p]
        for q in paths:
            if not q.is_file():
                print(f"跳过不存在的：{q}", file=sys.stderr)
                continue
            try:
                imgs.append(np.asarray(Image.open(q).convert("RGBA")))
            except Exception as e:  # noqa: BLE001
                print(f"读不了 {q}：{e}", file=sys.stderr)
    if not imgs:
        print("错误：没有可读的图片", file=sys.stderr)
        return 1
    pal = S.extract_palette(imgs, int(args.max_colors))
    st = Style(
        name=args.name or Path(args.output).stem,
        palette=pal,
        palette_strength=float(args.palette_lock)
        if args.palette_lock is not None
        else S.PALETTE_ONLY_DEFAULT_STRENGTH,
    )
    if args.style is not None:
        st.style = float(args.style)
    if args.network is not None:
        st.network = args.network
    if args.guidance is not None:
        st.guidance = float(args.guidance)
    if args.steps is not None:
        st.steps = int(args.steps)
    st.source = f"extracted from {len(imgs)} image(s)"
    try:
        path = S.save_style(st, args.output, norm_format(args.format) if args.format else None)
    except StyleError as e:
        print(f"错误：{e}", file=sys.stderr)
        return 1
    print(f"已提取 {len(pal)} 色 → {path}")
    print(S.describe(st))
    return 0


def cmd_style(args: argparse.Namespace) -> int:
    if args.style_cmd == "show":
        return cmd_style_show(args)
    if args.style_cmd == "convert":
        return cmd_style_convert(args)
    if args.style_cmd == "new":
        return cmd_style_new(args)
    if args.style_cmd == "extract":
        return cmd_style_extract(args)
    parser = build_parser()
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction) and "style" in action.choices:
            action.choices["style"].print_help()
            break
    return 0


# ---------------------------------------------------------------------------
# search / doctor
# ---------------------------------------------------------------------------
def _do_search(query: str, models: str | None, limit: int, as_json: bool) -> int:
    models_dir = Path(models) if models else find_models_default()
    aliases = {}
    apath = models_dir / "aliases.json"
    if apath.is_file():
        import json

        raw = json.loads(apath.read_text(encoding="utf-8"))
        aliases = {k: (v[0], float(v[1])) for k, v in raw.items()}
    q = query.strip().lower()
    hits = sorted((k for k in aliases if q in k), key=lambda k: (len(k), k))[: max(1, int(limit))]
    if as_json:
        import json

        print(
            json.dumps(
                {
                    "query": query,
                    "count": len(hits),
                    "known_names": [
                        {"name": k, "full_name": aliases[k][0], "style": aliases[k][1]} for k in hits
                    ],
                },
                ensure_ascii=False,
            )
        )
    else:
        print(f"在 {len(aliases)} 个已知叫法中搜索 {query!r}：{len(hits)} 条")
        for k in hits:
            pair, sty = aliases[k]
            print(f"  {k:<28} {pair:<44} style={sty:g}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    return _do_search(args.query, args.models, args.limit, args.json)


def cmd_doctor(args: argparse.Namespace) -> int:
    def line(k, v):
        print(f"{k:<22}{v}")

    print("— 环境 —")
    line("Python", sys.version.split()[0] + f"  ({sys.executable})")
    for mod in ("numpy", "onnxruntime", "tokenizers", "PIL", "yaml", "tkinter"):
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", getattr(m, "TkVersion", "?"))
            line(mod, f"✔ {ver}")
        except Exception as e:  # noqa: BLE001
            line(mod, f"✘ {type(e).__name__}: {e}")
    line("CPU 线程", f"{os.cpu_count()}  （STARITEM_THREADS={os.environ.get('STARITEM_THREADS', '未设置')}）")
    line("DISPLAY", os.environ.get("DISPLAY", "（未设置）"))

    print("\n— 模型 —")
    models = Path(args.models) if args.models else find_models_default()
    line("模型目录", str(models))
    man = models / "manifest.json"
    if man.is_file():
        import json

        try:
            m = json.loads(man.read_text(encoding="utf-8"))
            line("模型版本", m.get("model_version", "?"))
            files = m.get("files", {})
            for key, ent in files.items():
                p = models / ent["name"]
                if p.is_file():
                    size_ok = p.stat().st_size == int(ent.get("size", p.stat().st_size))
                    line(
                        f"  {key}",
                        f"✔ {p.name}  {p.stat().st_size} 字节"
                        + ("" if size_ok else "  ⚠ 大小与 manifest 不一致"),
                    )
                else:
                    optional = key in ("aliases", "known_names", "unet_names", "coverage")
                    line(f"  {key}", f"{'·' if optional else '✘'} 缺少 {ent['name']}")
            for extra in ("matting.onnx", "coverage.json"):
                p = models / extra
                line(
                    f"  额外 {extra}",
                    ("✔ " + str(p.stat().st_size) + " 字节") if p.is_file() else "· 未提供（可选）",
                )
        except Exception as e:  # noqa: BLE001
            line("manifest.json", f"✘ 无法解析：{e}")
    else:
        line("manifest.json", "✘ 不存在")

    print("\n— 风格文件格式 —")
    line("完整档案", " / ".join(S.FORMAT_EXT[f] for f in S.FULL_FORMATS))
    line("调色板", " / ".join(S.FORMAT_EXT[f] for f in S.PALETTE_FORMATS))
    try:
        import yaml  # noqa: F401

        line("YAML 支持", "✔（PyYAML）")
    except Exception:
        line("YAML 支持", "✘ 未安装 PyYAML（.yaml 不可用，其余格式不受影响）")
    print('\n适合：staritem-adv generate "红宝石镐" --out <目录>')
    return 0


# ---------------------------------------------------------------------------
# argparse
# ---------------------------------------------------------------------------
def _add_generate_args(p: argparse.ArgumentParser):
    p.add_argument("prompts", nargs="*", help="物品名或一句描述（中英文都行），可多个")
    p.add_argument(
        "--prompt-file",
        action="append",
        metavar="FILE",
        help="从文件读提示词（每行一条，# 开头为注释），可多次",
    )
    p.add_argument(
        "--models",
        metavar="DIR",
        help="模型目录（默认自动查找：STARITEM_MODELS / ./models / /sdcard/StarItem-Linux/models）",
    )
    p.add_argument(
        "--out",
        default="/sdcard/StarItem-Linux/sprite-out",
        metavar="DIR",
        help="输出目录（默认 /sdcard/StarItem-Linux/sprite-out）",
    )
    p.add_argument("--count", type=int, default=4, metavar="N", help="每次生成几张 1~16（默认 4）")
    p.add_argument("--seed", type=int, default=None, metavar="N", help="随机种子；多个提示词时第 i 个用 seed+i")
    p.add_argument("--random-seed", action="store_true", help="强制随机种子（忽略风格文件与 --seed）")
    p.add_argument(
        "--steps", type=int, default=None, metavar="N", help=f"去噪步数（默认 {DEFAULT_STEPS}；越大越慢、提升有限）"
    )
    p.add_argument(
        "--guidance",
        type=float,
        default=None,
        metavar="G",
        help=f"引导强度 CFG（默认 {DEFAULT_GUIDANCE}；越高越贴描述，越低越自由）",
    )
    p.add_argument(
        "--style",
        type=float,
        default=None,
        metavar="F",
        help="画风 src_mix：0.0 手绘（模组贴图画法）~ 1.0 合成（日常物品画法）；不传则自动",
    )
    p.add_argument(
        "--network",
        choices=["auto", "mo", "jang", "relay"],
        default=None,
        help="出图网络：auto=自动；mo=Mo；jang=Jang；relay=接力（前 20%% 步 Mo，其后 Jang）",
    )
    p.add_argument("--no-expand", action="store_true", help="关闭名称补全（不把常见叫法补成完整名称）")

    # 风格
    g = p.add_argument_group("风格 / 调色板（风格保留）")
    g.add_argument(
        "--style-file",
        action="append",
        metavar="FILE",
        help="加载风格文件（.toml/.yaml/.ini/.gpl/.pal/.hex 按扩展名识别）；可多次，后面的覆盖前面的",
    )
    g.add_argument("--style-format", metavar="FMT", help="强制指定 --style-file 的格式（toml/yaml/ini/gpl/pal/hex）")
    g.add_argument(
        "--palette",
        metavar="COLORS",
        help="直接给调色板：'aabbcc 334455' 或 '#aabbcc,#334455'（覆盖风格文件里的）",
    )
    g.add_argument("--palette-lock", type=float, default=None, metavar="F", help="调色板锁定强度 0~1（默认：只给调色板时 0.85）")
    g.add_argument("--no-palette", action="store_true", help="忽略风格文件里的调色板")
    g.add_argument("--save-style", metavar="FILE", help="本次生成后，把生效参数 + 输出图主色存成风格文件（按扩展名选格式）")
    g.add_argument("--save-style-format", metavar="FMT", help="强制 --save-style 的格式")
    g.add_argument("--style-name", metavar="NAME", help="写给 --save-style 的风格名称")
    g.add_argument("--palette-colors", type=int, default=24, metavar="N", help="保存/提取调色板时取前 N 个主色（默认 24）")
    g.add_argument("--save-palette", action="store_true", help="同时把每张结果的调色板单独存为 <slug>_<seed>_palette.gpl")

    # 参考图
    r = p.add_argument_group("参考图")
    r.add_argument("--ref", metavar="IMG", help="参考图：透明背景直接抠、纯色背景按边抠、实拍图用 U²-Net 抠主体")
    r.add_argument("--ref-strength", type=float, default=0.65, metavar="F", help="变化幅度 0.3~0.9（默认 0.65）")
    r.add_argument("--ref-colors", type=float, default=0.7, metavar="F", help="跟随颜色 0.0~1.0（默认 0.7）")

    # 输出
    o = p.add_argument_group("输出")
    o.add_argument("--scale", type=int, default=10, metavar="N", help="预览 PNG 放大倍数（默认 10 → 160x160）")
    o.add_argument("--no-preview", action="store_true", help="不要预览拼图")
    o.add_argument(
        "--name-template",
        default="{slug}_{seed}_{index}",
        help="输出文件名模板（默认 {slug}_{seed}_{index}；可用 {prompt} {count}）",
    )
    o.add_argument("--threads", type=int, default=None, metavar="N", help="ONNX Runtime 线程数（默认 min(8, CPU 核数)）")
    o.add_argument("--json", action="store_true", help="结果以 JSON 输出到 stdout（仅数据，不是风格文件）")

    # 其它
    o.add_argument("--quiet", "-q", action="store_true", help="安静模式，只输出错误")
    o.add_argument("--keep-going", action="store_true", help="某条提示词失败时继续后面的")
    o.add_argument("--dry-run", action="store_true", help="只打印生效参数，不真正生成")
    o.add_argument("--search", metavar="Q", help="不给提示词时，在已知物品名里搜索")
    o.add_argument("--limit", type=int, default=40, help="--search 结果条数（默认 40）")


def cmd_banner(args) -> int:
    """打印品牌字符画横幅。"""
    kind = getattr(args, "kind", None) or "full"
    if kind == "wordmark":
        print(B.wordmark())
    elif kind == "line":
        print(B.one_line())
    elif kind == "tiny":
        print(B.tiny())
    else:
        print(B.full(show_paths=not getattr(args, "no_paths", False)))
    return 0


def cmd_version(args) -> int:
    """`sic --version`：单行版本信息。"""
    print(B.one_line())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="staritem-adv",
        description="StarItem 高级命令行（SIC-1.2 物品贴图生成器，Linux 移植版）—— 详细参数 + 风格保留",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""示例：
  staritem-adv "红宝石镐"                         等价于 staritem-adv generate "红宝石镐"
  staritem-adv generate "红宝石镐" --seed 7 --steps 30 --guidance 5.5 --style 0.0
  staritem-adv generate "golden crown" --network relay --out out/
  staritem-adv generate "red mug" --ref photo.png --ref-strength 0.65 --ref-colors 0.7
  staritem-adv generate "红宝石镐" --save-style forest.gpl          # 存成调色板风格
  staritem-adv generate "木盾" --style-file forest.gpl               # 复用风格（锁调色板）
  staritem-adv generate "木盾" --palette "a8322b f4e1c1" --palette-lock 0.8
  staritem-adv style show forest.toml
  staritem-adv style convert forest.yaml forest.gpl
  staritem-adv style extract my.gpl sprite-out/                      # 从生成结果取主色
  staritem-adv style new warm.ini --style 0.3 --network relay --palette "a8322b f4e1c1"
  staritem-adv doctor

风格文件格式（都不带 JSON）：
  .toml / .yaml / .yml / .ini  完整档案（画风、网络、引导、步数、种子、调色板）
  .gpl / .pal / .jasc / .hex   调色板（GIMP/Aseprite、JASC-PAL、Lospec HEX）
  不指定格式时按扩展名判断；可用 --style-format / --save-style-format 强制指定。
""",
    )

    parser.add_argument("--version", "-V", action="store_true", help="显示版本信息后退出")
    sub = parser.add_subparsers(dest="cmd", metavar="命令")
    from .dataset import add_parser as add_dataset_parser
    add_dataset_parser(sub)


    pg = sub.add_parser(
        "generate",
        aliases=["gen"],
        help="生成贴图",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="生成贴图（详细参数见下）",
    )
    _add_generate_args(pg)
    pg.set_defaults(func=cmd_generate)

    pb = sub.add_parser("banner", help="打印字符画品牌横幅")
    pb.add_argument("kind", nargs="?", default="full", choices=["full", "wordmark", "line", "tiny"], help="横幅样式（默认 full）")
    pb.add_argument("--no-paths", action="store_true", help="不显示模型/输出路径")

    ps = sub.add_parser("style", help="风格文件管理（show/convert/new/extract）", formatter_class=argparse.RawDescriptionHelpFormatter)
    ssub = ps.add_subparsers(dest="style_cmd", metavar="操作")

    p1 = ssub.add_parser("show", help="显示风格文件内容")
    p1.add_argument("path")
    p1.add_argument("--format", metavar="FMT")
    p1.add_argument("--json", action="store_true")
    p1.add_argument("--models", metavar="DIR", help=argparse.SUPPRESS)

    p2 = ssub.add_parser("convert", help="风格格式互转")
    p2.add_argument("input")
    p2.add_argument("output")
    p2.add_argument("--from-format", metavar="FMT")
    p2.add_argument("--to-format", metavar="FMT")
    p2.add_argument("--models", metavar="DIR", help=argparse.SUPPRESS)

    p3 = ssub.add_parser("new", help="新建一份风格文件")
    p3.add_argument("output")
    p3.add_argument("--name")
    p3.add_argument("--style", type=float)
    p3.add_argument("--network", choices=["auto", "mo", "jang", "relay"])
    p3.add_argument("--guidance", type=float)
    p3.add_argument("--steps", type=int)
    p3.add_argument("--seed", type=int)
    p3.add_argument("--palette", help="颜色列表：'aabbcc 334455' / '#aabbcc,#334455' / 'aabbcc334455' 连写")
    p3.add_argument("--palette-lock", type=float, metavar="F")
    p3.add_argument("--format", metavar="FMT")
    p3.add_argument("--models", metavar="DIR", help=argparse.SUPPRESS)

    p4 = ssub.add_parser("extract", help="从图片提取主色写成风格文件")
    p4.add_argument("output")
    p4.add_argument("images", nargs="+", help="PNG 文件或目录")
    p4.add_argument("--max-colors", type=int, default=24)
    p4.add_argument("--name")
    p4.add_argument("--palette-lock", type=float, metavar="F")
    p4.add_argument("--style", type=float)
    p4.add_argument("--network", choices=["auto", "mo", "jang", "relay"])
    p4.add_argument("--guidance", type=float)
    p4.add_argument("--steps", type=int)
    p4.add_argument("--format", metavar="FMT")
    p4.add_argument("--models", metavar="DIR", help=argparse.SUPPRESS)

    p5 = sub.add_parser("search", help="搜索已知物品名")
    p5.add_argument("query")
    p5.add_argument("--models", metavar="DIR")
    p5.add_argument("--limit", type=int, default=40)
    p5.add_argument("--json", action="store_true")

    p6 = sub.add_parser("doctor", help="检查环境、依赖与模型")
    p6.add_argument("--models", metavar="DIR")

    return parser


def _split_models(argv: list[str]) -> tuple[list[str], list[str]]:
    """把 argv 里任意位置的 `--models DIR` / `--models=DIR` 抽出来。"""
    glob: list[str] = []
    out: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--models" and i + 1 < len(argv):
            glob += [tok, argv[i + 1]]
            i += 2
            continue
        if tok.startswith("--models="):
            glob.append(tok)
            i += 1
            continue
        out.append(tok)
        i += 1
    return out, glob


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    # 0. 无参数：正式 CLI 的「欢迎屏」——品牌字符画 + 提示
    if not argv:
        print(B.full())
        print()
        print("Try:  sic --help     或  sic generate --help")
        return 0
    if argv[0] in ("--version", "-V"):
        return cmd_version(None)

    # 1. 抽出所有 --models，随后统一放到最末尾（每个子命令都支持）
    argv, glob_models = _split_models(argv)

    # 2. 子命令识别：开头不是已知子命令就补 generate
    known = {"generate", "gen", "style", "search", "doctor", "banner", "dataset"}
    if argv and argv[0] in ("-h", "--help"):
        pass
    elif argv and argv[0] not in known:
        argv = ["generate"] + argv

    # 3. --models 放回最末尾
    argv = argv + glob_models

    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = getattr(args, "cmd", None)
    if cmd in ("generate", "gen"):
        return cmd_generate(args)
    if cmd == "style":
        return cmd_style(args)
    if cmd == "search":
        return cmd_search(args)
    if cmd == "dataset":
        from .dataset import run_cli
        return run_cli(args)
    if cmd == "doctor":
        return cmd_doctor(args)
    if cmd == "banner":
        return cmd_banner(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())