#!/usr/bin/env python3
"""StarItem Linux 移植版命令行接口。

用法示例：
  python -m staritem.cli "红宝石镐" --out /sdcard/StarItem-Linux/sprite-out --seed 7
  python -m staritem.cli "golden crown" --count 4 --steps 30 --guidance 5.5 --network auto
  python -m staritem.cli "red mug" --ref photo.png --ref-strength 0.65 --ref-colors 0.7
  python -m staritem.cli --search camera
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from PIL import Image

from .engine import DEFAULT_GUIDANCE, DEFAULT_STEPS, Engine, EngineError, SIDE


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
    return cands[0]


def slug(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text).strip("_") or "item"


def preview_grid(sprites, scale=10) -> Image.Image:
    side = SIDE * scale
    out = Image.new("RGBA", (side * len(sprites), side + 20), (246, 243, 235, 255))
    for i, sp in enumerate(sprites):
        img = Image.fromarray(sp, "RGBA").resize((side, side), Image.NEAREST)
        out.alpha_composite(img, (i * side, 0))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="StarItem 物品贴图生成器（Linux 移植版，SIC-1.2）")
    ap.add_argument("prompts", nargs="*", help="物品名或一句描述（中英文都行）")
    ap.add_argument("--models", default=None, help="模型目录（默认自动查找）")
    ap.add_argument("--out", default="/sdcard/StarItem-Linux/sprite-out", help="输出目录")
    ap.add_argument("--count", type=int, default=4, help="每次生成几张（默认 4）")
    ap.add_argument("--seed", type=int, default=None, help="固定随机种子")
    ap.add_argument("--steps", type=int, default=None, help=f"去噪步数（默认 {DEFAULT_STEPS}）")
    ap.add_argument("--guidance", type=float, default=None, help=f"引导强度（默认 {DEFAULT_GUIDANCE}）")
    ap.add_argument("--style", type=float, default=None, help="画风 0.0 手绘 ~ 1.0 合成（不传则自动）")
    ap.add_argument("--no-expand", action="store_true", help="关闭名称补全")
    ap.add_argument(
        "--network", default="auto", choices=["auto", "mo", "jang", "relay"], help="出图网络（默认 auto）"
    )
    ap.add_argument("--ref", default=None, help="参考图路径（透明或纯色背景；实拍图自动抠主体）")
    ap.add_argument("--ref-strength", type=float, default=0.65, help="变化幅度 0.3~0.9（默认 0.65）")
    ap.add_argument("--ref-colors", type=float, default=0.7, help="跟随颜色 0.0~1.0（默认 0.7）")
    ap.add_argument("--search", default=None, help="在已知物品名里搜索（不生成）")
    ap.add_argument("--list-prompts", action="store_true", help="列出所有已知叫法（数量）")
    ap.add_argument("--json", action="store_true", help="以 JSON 输出结果")
    args = ap.parse_args(argv)

    models = Path(args.models) if args.models else find_models_default()

    if args.search is not None or args.list_prompts:
        if not (models / "manifest.json").is_file():
            print(json.dumps({"error": f"模型目录不存在：{models}"}, ensure_ascii=False))
            return 1
        aliases = {}
        if (models / "aliases.json").is_file():
            raw = json.loads((models / "aliases.json").read_text(encoding="utf-8"))
            aliases = {k: v[0] for k, v in raw.items()}
        if args.list_prompts:
            print(json.dumps({"count": len(aliases)}, ensure_ascii=False))
            return 0
        q = args.search.strip().lower()
        hits = sorted((k for k in aliases if q in k), key=lambda k: (len(k), k))[:60]
        print(
            json.dumps(
                {
                    "query": args.search,
                    "known_names": [{"name": k, "full_name": aliases[k]} for k in hits],
                },
                ensure_ascii=False,
            )
        )
        return 0

    if not args.prompts:
        ap.print_help()
        return 0

    try:
        eng = Engine(models)
    except EngineError as e:
        print(json.dumps({"error": str(e)}, ensure_ascii=False))
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    draft = None
    ref_info = None
    if args.ref:
        try:
            draft, by_model, background = eng.reference_draft(args.ref)
        except EngineError as e:
            print(json.dumps({"error": str(e)}, ensure_ascii=False))
            return 1
        ref_info = {"file": os.path.basename(args.ref), "background": background, "by_model": by_model}
        Image.fromarray(draft, "RGBA").save(out_dir / f"{slug(Path(args.ref).stem)}_ref.png")

    results = []
    for n, prompt in enumerate(args.prompts):
        seed = (args.seed + n) if args.seed is not None else int.from_bytes(os.urandom(4), "little")
        out = eng.generate(
            prompt,
            count=args.count,
            seed=seed,
            steps=args.steps or int(eng.bin.defaults.get("steps", DEFAULT_STEPS) or DEFAULT_STEPS),
            guidance=args.guidance or float(eng.bin.defaults.get("guidance", DEFAULT_GUIDANCE) or DEFAULT_GUIDANCE),
            style=args.style,
            use_expand=not args.no_expand,
            network=args.network,
            init_draft=draft,
            ref_strength=args.ref_strength,
            ref_colors=args.ref_colors,
            progress=None if args.json else (lambda d, w: print(f"\r生成中 {d}/{w}", end="", file=sys.stderr, flush=True)),
        )
        if not args.json:
            print("", file=sys.stderr)
        s = slug(prompt)
        files = []
        for k, sp in enumerate(out["sprites"]):
            p = out_dir / f"{s}_{seed}_{k + 1}.png"
            Image.fromarray(sp, "RGBA").save(p)
            files.append(str(p))
        prev = out_dir / f"{s}_{seed}_preview.png"
        preview_grid(out["sprites"], 10).save(prev)
        rec = {
            "prompt": prompt,
            "sent_to_model": out["prompt"],
            "style": out["style"],
            "seed": seed,
            "route": out["route"],
            "networks": out["networks"],
            "files": files,
            "preview": str(prev),
            "ref": ref_info,
        }
        results.append(rec)
        if not args.json:
            print(f"[{prompt}] 种子 {seed} · 网络 {out['networks']} · 画风 {out['style']}")
            print(f"  提示词送给模型：{out['prompt']}")
            print(f"  输出：{prev}")

    if args.json:
        print(json.dumps(results if len(results) > 1 else results[0], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())