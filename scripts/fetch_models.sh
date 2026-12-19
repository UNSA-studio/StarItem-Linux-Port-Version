#!/usr/bin/env bash
# 获取 StarItem 模型（SIC-1.2）。
#
# ⚠️ 注意：上游仓库 TheFlareStar-Re/StarItem **不托管模型权重**（.gitignore 里有 *.onnx，
#    GitHub Releases 也是空的）。权重的官方渠道是官网 https://item.star117.dev
#    的「下载模型 约 511 MB」（夸克网盘 / OneDrive）或「下载客户端 约 605 MB」exe。
#    本脚本的用途只有两个：
#      1) 把已有模型目录复制/整理到目标目录；
#      2) 从你手头的 StarItem_SIC-1.2.exe 提取（调用 extract_from_exe.py）。
#    它也会试一下 GitHub Release，但多半拿不到东西 —— 这是上游没有 Release 导致的。
#
# 用法： bash scripts/fetch_models.sh [输出目录]
# 默认输出到 /sdcard/StarItem-Linux/models（可用 STARITEM_MODELS 覆盖）
set -u
OUT="${1:-${STARITEM_MODELS:-/sdcard/StarItem-Linux/models}}"
mkdir -p "$OUT"
echo "模型输出目录：$OUT"

# 这里只放"从哪里下载"的策略：优先用本地已有模型目录，其次 GitHub Release。
# 上游仓库： https://github.com/TheFlareStar-Re/StarItem
UP_REPO="${STARITEM_UPSTREAM_REPO:-TheFlareStar-Re/StarItem}"
# 上游 release 的 exe 名（约 605 MB，含全部模型）
EXE_NAME="StarItem_SIC-1.2.exe"

have_all() {
  for f in manifest.json unet.onnx unet_names.onnx text_encoder.onnx tokenizer.json; do
    [ -f "$OUT/$f" ] || return 1
  done
  return 0
}

if have_all; then
  echo "模型目录已完整（$OUT），无需下载。"
  exit 0
fi

# 1) 本地缓存/已有副本
for cand in /sdcard/StarItem-Linux/models /storage/emulated/0/StarItem-Linux/models "$HOME/StarItem-Linux/models"; do
  if [ "$cand" = "$OUT" ]; then continue; fi
  if [ -f "$cand/unet.onnx" ]; then
    echo "从本地已有模型目录复制：$cand -> $OUT"
    cp -n "$cand"/* "$OUT"/ 2>/dev/null || true
    if have_all; then echo "已复制完成。"; exit 0; fi
  fi
done

# 2) 从 GitHub Release 下载 exe 再提取（需要 scripts/extract_from_exe.py）
TMP="$(mktemp -d 2>/dev/null || echo /tmp/staritem_dl)"
mkdir -p "$TMP"
echo "尝试从 GitHub Release 下载..."
python3 - "$UP_REPO" "$TMP" "$EXE_NAME" <<'PY'
import json, sys, urllib.request, os
repo, tmp, exe_name = sys.argv[1], sys.argv[2], sys.argv[3]
api = f"https://api.github.com/repos/{repo}/releases"
try:
    req = urllib.request.Request(api, headers={"Accept":"application/vnd.github+json","User-Agent":"StarItem-Linux-Port"})
    rels = json.load(urllib.request.urlopen(req, timeout=30))
except Exception as e:
    print("  GitHub API 失败：", e); sys.exit(1)
url = None
for r in rels:
    for a in r.get("assets", []):
        if a["name"] == exe_name or a["name"].endswith(".exe"):
            url = a["browser_download_url"]; break
    if url: break
if not url:
    print("  未在 release 里找到 exe。可自行到 https://github.com/%s/releases 下载。" % repo)
    sys.exit(1)
print("  下载：", url)
dst = os.path.join(tmp, exe_name)
urllib.request.urlretrieve(url, dst)
print("  完成：", dst, os.path.getsize(dst), "字节")
PY
STATUS=$?
if [ $STATUS -eq 0 ] && [ -f "$TMP/$EXE_NAME" ]; then
  echo "从 exe 提取模型..."
  python3 "$(dirname "${BASH_SOURCE[0]}")/extract_from_exe.py" "$TMP/$EXE_NAME" --out "$OUT"
  rm -rf "$TMP"
  if have_all; then echo "模型就绪：$OUT"; exit 0; fi
fi

echo "自动获取失败（上游 GitHub 上没有 Release，这是正常的）。请任选其一："
echo "  A. 用你手头的 StarItem_SIC-1.2.exe： python3 scripts/extract_from_exe.py <exe> --out \"$OUT\""
echo "  B. 到官网 https://item.star117.dev 的「下载模型」拿 SIC-1.2 模型包，解到 \"$OUT\""
echo "     （中文版走夸克网盘，英文版走 OneDrive；约 511 MB）"
echo "  C. 到官网「下载客户端」拿 exe（约 605 MB），再按 A 提取"
exit 1