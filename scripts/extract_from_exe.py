#!/usr/bin/env python3
"""从 Windows 版 StarItem_SIC-1.2.exe 中提取内置 ONNX 模型并校验 SHA-256。

原理（纯字节搜索，无 .NET 反射）：
  exe 的 .rdata 段里直接内嵌了模型原始字节（Rust include_bytes!），
  ONNX 是 protobuf，每个模型以 `08 <ir_version> 12 <len> "pytorch"` 开头。
  按上游 client/models/manifest.json 声明的 size 逐个试探并校验 sha256 即可确认边界。

用法：
  python3 scripts/extract_from_exe.py StarItem_SIC-1.2.exe --out /sdcard/StarItem-Linux/models
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

# ONNX 模型 protobuf 抬头签名（pytorch 导出的 ir_version 6/8）
SIGNATURES = [
    b"\x08\x06\x12\x07pytorch",
    b"\x08\x08\x12\x07pytorch",
    b"\x08\x07\x12\x07pytorch",
]


def sha256_range(fh, pos: int, size: int) -> str:
    fh.seek(pos)
    h = hashlib.sha256()
    left = size
    while left > 0:
        chunk = fh.read(min(4 * 1024 * 1024, left))
        if not chunk:
            break
        h.update(chunk)
        left -= len(chunk)
    return h.hexdigest()


def scan_signatures(fh, chunk: int = 8 * 1024 * 1024):
    """流式扫描所有签名所在偏移。"""
    pos = []
    fh.seek(0)
    off = 0
    prev = b""
    while True:
        block = fh.read(chunk)
        if not block:
            break
        data = prev + block
        base = off - len(prev)
        for sig in SIGNATURES:
            i = 0
            while True:
                j = data.find(sig, i)
                if j < 0:
                    break
                pos.append(base + j)
                i = j + 1
        prev = block[-len(max(SIGNATURES, key=len)):]
        off += len(block)
    return sorted(set(pos))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="从 StarItem_SIC-1.2.exe 提取内置 ONNX 模型")
    ap.add_argument("exe", help="StarItem_SIC-1.2.exe 路径")
    ap.add_argument("--out", default="/sdcard/StarItem-Linux/models", help="模型输出目录")
    ap.add_argument(
        "--manifest", default=None, help="manifest.json 路径（默认用仓库内的 client/models/manifest.json）"
    )
    ap.add_argument("--no-copy-manifest", action="store_true", help="不要拷贝 manifest/tokenizer/aliases/known")
    args = ap.parse_args(argv)

    exe = Path(args.exe)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    manifest_path = Path(args.manifest) if args.manifest else None
    if manifest_path is None:
        for cand in (
            REPO / "models" / "manifest.json",
            REPO / "StarItem" / "client" / "models" / "manifest.json",
            REPO / "client" / "models" / "manifest.json",
        ):
            if cand.is_file():
                manifest_path = cand
                break
    if manifest_path is None or not manifest_path.is_file():
        print("找不到 manifest.json：请用 --manifest 指定，或先 clone 上游仓库。", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    want = {}
    for key, ent in manifest["files"].items():
        if ent.get("sha256") and ent.get("size"):
            want[key] = (int(ent["size"]), ent["sha256"])

    exe_size = exe.stat().st_size
    print(f"扫描 {exe.name}（{exe_size} 字节）…", flush=True)

    with exe.open("rb") as fh:
        candidates = scan_signatures(fh)
        print(f"找到 {len(candidates)} 处 ONNX 签名候选", flush=True)
        found = {}
        for key, (size, sha) in want.items():
            for c in candidates:
                for delta in (0, 1, 2, 3):
                    pos = c - delta
                    if pos < 0 or pos + size > exe_size:
                        continue
                    if sha256_range(fh, pos, size) == sha:
                        found[key] = pos
                        break
                if key in found:
                    break
            if key in found:
                pos = found[key]
                dst = out / manifest["files"][key]["name"]
                print(f"[ok] {key} @ 0x{pos:x} -> {dst}", flush=True)
                fh.seek(pos)
                left = size
                with dst.open("wb") as o:
                    while left > 0:
                        b = fh.read(min(4 * 1024 * 1024, left))
                        if not b:
                            break
                        o.write(b)
                        left -= len(b)
            else:
                print(f"[!] {key}: 未能在 exe 中找到（size={size}, sha={sha[:12]}…）", file=sys.stderr)

    # matting.onnx：不在 manifest 的 files 里（从 exe 中提取：约 4.5MB，U²-Net，输入 [1,3,320,320]）。
    # 模型末尾紧接一段 JSON（"format": 1, ...）。逐个候选试过去，用 onnxruntime 验证。
    if "matting" not in found:
        with exe.open("rb") as fh:
            done = False
            for c in candidates:
                for delta in (0, 1, 2, 3):
                    pos = c - delta
                    if pos < 0:
                        continue
                    fh.seek(pos)
                    tail = fh.read(8 * 1024 * 1024)
                    j = tail.find(b'{\r\n "format"')
                    if j < 0:
                        j = tail.find(b'{"format"')
                    if not (3_000_000 < j < 6_000_000):
                        continue
                    blob = tail[:j]
                    dst = out / "matting.onnx"
                    dst.write_bytes(blob)
                    try:
                        import onnxruntime as ort

                        sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
                        ins = sess.get_inputs()
                        if ins and ins[0].shape == [1, 3, 320, 320]:
                            print(
                                f"[ok] matting @ 0x{pos:x} -> {dst}（{len(blob)} 字节，"
                                f"sha256 {hashlib.sha256(blob).hexdigest()[:16]}…）",
                                flush=True,
                            )
                            done = True
                            break
                    except Exception:
                        dst.unlink(missing_ok=True)
                if done:
                    break

    if not args.no_copy_manifest:
        src_dir = manifest_path.parent
        for name in ("manifest.json", "tokenizer.json", "aliases.json", "known_names.json", "matting.LICENSE.txt"):
            s = src_dir / name
            if s.is_file():
                shutil.copy2(s, out / name)
        print(f"已拷贝 manifest/tokenizer/aliases/known 到 {out}")

    print("完成。若部分文件缺失，可对照 README 用 fetch_models.sh 补齐。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())