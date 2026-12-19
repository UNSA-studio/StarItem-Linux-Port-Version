#!/usr/bin/env python3
"""StarItem 推理引擎（SIC-1.2, ONNX CPU）—— Linux 移植版。

逐行对齐开源客户端 client/src/engine.rs 与 skill/staritem-sprites/scripts/generate.py：
- 分词用 tokenizer.json（已内置截断/填充到 32）
- 文本编码 multilingual-e5-small -> last_hidden_state (Mo) / names_hidden_state (Jang)
- 余弦噪声表 + v-prediction DDIM 采样
- 两个出图网络：unet.onnx (Mo) 与 unet_names.onnx (Jang)，支持 Relay 接力
- 参考图底稿（透明/纯色背景直接抠；实拍图用 matting.onnx U2-Net 抠出主体）+ 颜色跟随

只依赖 numpy / onnxruntime / tokenizers / pillow。
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer

# 只保留 Error 及以上级别的日志：默认 Warning 会在 stderr 打一条 telemetry 提示，
# 会污染 CLI/Agent 的 stderr 解析（stdout 不受影响）。
try:
    ort.set_default_logger_severity(3)
except Exception:  # 极老版本没有此 API
    pass

# --------------------------------------------------------------------------
# 常量（对齐 engine.rs）
# --------------------------------------------------------------------------
RELAY = 0.2  # 接力：Mo 画前 20% 的步数，其余交给 Jang
MIXED = ("relay", "mo", "relay", "jang")  # 非已知名字时第 k 张图由谁画
SIDE = 16  # 模型只训练过 16x16
N_MATTE = 320  # U2-Net 输入边长

DEFAULT_STEPS = 30
DEFAULT_GUIDANCE = 5.5


# --------------------------------------------------------------------------
# 工具函数
# --------------------------------------------------------------------------
def is_cjk_char(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def is_cjk(text: str) -> bool:
    return any(is_cjk_char(ch) for ch in text)


def ends_with_word(text: str, key: str) -> bool:
    """text 是否以 key 这个叫法结尾。中文叫法直接匹配；英文叫法前面必须是词边界。"""
    if not text.endswith(key):
        return False
    head = text[: len(text) - len(key)]
    if is_cjk(key):
        return True
    return not head or not head[-1].isalnum()


def alias_key(text: str, aliases: dict):
    """最长的、text 以它结尾的已知叫法。"""
    found = [k for k in aliases if ends_with_word(text, k)]
    return max(found, key=len) if found else None


def expand(text: str, aliases: dict):
    """名称补全：返回 (送给模型的提示词, 画风 or None)。对齐 engine.rs::lookup。"""
    key = alias_key(text, aliases)
    if key is None:
        return text, None
    pair, style = aliases[key]
    if key == text and text in pair.split(", "):
        return pair, style
    return (text if pair in text else f"{text}, {pair}"), style


def cosine_alphas_cumprod(steps: int) -> np.ndarray:
    """余弦噪声表，和训练 / engine.rs::cosine_alphas_cumprod 一致。"""
    x = np.linspace(0, steps, steps + 1, dtype=np.float64)
    f = np.cos((x / steps + 0.008) / 1.008 * math.pi / 2) ** 2
    betas = np.minimum(1 - f[1:] / f[:-1], 0.999)
    return np.cumprod(1 - betas).astype(np.float32).astype(np.float64)


def round_ties_even(x: float) -> int:
    """Rust f64::round_ties_even 等价（Python round 同为银行家舍入）。"""
    return int(round(float(x)))


class EngineError(Exception):
    pass


# --------------------------------------------------------------------------
# 模型目录 / manifest
# --------------------------------------------------------------------------
class ModelBin:
    """解析模型目录下的 manifest.json 与附属文件。"""

    def __init__(self, folder):
        self.folder = Path(folder)
        if not (self.folder / "manifest.json").is_file():
            raise EngineError(f"模型目录里没有 manifest.json：{self.folder}")
        self.manifest = json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))
        self.files = self.manifest["files"]
        self.version = self.manifest.get("model_version", "")
        self.text_cfg = self.manifest["text"]
        self.diff_cfg = self.manifest["diffusion"]
        self.max_len = int(self.text_cfg["max_len"])
        self.dim = int(self.text_cfg["dim"])
        self.lowercase = bool(self.text_cfg.get("lowercase", True))
        self.names_output = self.text_cfg.get("names_output")
        self.timesteps = int(self.diff_cfg["timesteps"])
        self.has_source = bool(self.manifest.get("has_source"))
        self.defaults = self.manifest.get("defaults", {})
        self.sizes = self.manifest.get("sizes", {"16": 0})
        self.trained_sizes = self.manifest.get("trained_sizes", [16])
        self.trained_32 = 32 in self.trained_sizes

        tok_entry = self.files.get("tokenizer")
        if not tok_entry or not (self.folder / tok_entry["name"]).is_file():
            raise EngineError("模型目录里没有 tokenizer.json")
        self.tokenizer = Tokenizer.from_file(str(self.folder / tok_entry["name"]))

        aliases_entry = self.files.get("aliases")
        self.aliases = {}
        if aliases_entry and (self.folder / aliases_entry["name"]).is_file():
            try:
                raw = json.loads((self.folder / aliases_entry["name"]).read_text(encoding="utf-8"))
                self.aliases = {k: (v[0], float(v[1])) for k, v in raw.items()}
            except Exception:
                self.aliases = {}

        self.known = set()
        known_entry = self.files.get("known_names")
        if known_entry and (self.folder / known_entry["name"]).is_file():
            try:
                self.known = set(json.loads((self.folder / known_entry["name"]).read_text(encoding="utf-8")))
            except Exception:
                self.known = set()

        self.has_names_net = bool(
            self.files.get("unet_names")
            and self.names_output
            and (self.folder / self.files["unet_names"]["name"]).is_file()
        )
        self.has_matting = (self.folder / "matting.onnx").is_file()
        self.matting_license = ""
        lic = self.folder / "matting.LICENSE.txt"
        if lic.is_file():
            self.matting_license = lic.read_text(encoding="utf-8")
        self.coverage = {}
        cov = self.folder / "coverage.json"
        if cov.is_file():
            try:
                self.coverage = json.loads(cov.read_text(encoding="utf-8"))
            except Exception:
                self.coverage = {}

    def path_of(self, key: str) -> Path:
        return self.folder / self.files[key]["name"]


# --------------------------------------------------------------------------
# ONNX 会话
# --------------------------------------------------------------------------
def make_session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    try:
        default_threads = min(8, max(1, os.cpu_count() or 4))
    except Exception:
        default_threads = 4
    # 允许通过环境变量 STARITEM_THREADS 覆盖（CLI --threads 会设置它）
    env_threads = os.environ.get("STARITEM_THREADS", "").strip()
    if env_threads:
        try:
            threads = max(1, min(64, int(env_threads)))
        except ValueError:
            threads = default_threads
    else:
        threads = default_threads
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


class Engine:
    """装载模型，提供 encode / generate / reference_draft。行为对齐原 Rust 客户端。"""

    def __init__(self, folder):
        self.bin = ModelBin(folder)
        self._validate()
        try:
            self.text = make_session(self.bin.path_of("text_encoder"))
            self.mo = make_session(self.bin.path_of("unet"))
        except Exception as e:  # noqa: BLE001
            raise EngineError(f"模型加载失败：{e}")
        self.jang = None  # 第二个网络按需加载
        self.matting_session = None
        self.alphas = cosine_alphas_cumprod(self.bin.timesteps)
        self._text_outs = [o.name for o in self.text.get_outputs()]

    def _validate(self):
        needed = ["manifest.json", "unet.onnx", "text_encoder.onnx", "tokenizer.json"]
        missing = [n for n in needed if not (self.bin.folder / n).is_file()]
        if missing:
            raise EngineError("模型目录缺少文件：" + ", ".join(missing) + f"（目录：{self.bin.folder}）")

    # -- 网络按需加载 ------------------------------------------------
    def _jang_session(self):
        if self.jang is None and self.bin.has_names_net:
            self.jang = make_session(self.bin.path_of("unet_names"))
        return self.jang

    def two_networks(self) -> bool:
        return self.bin.has_names_net

    def _matting(self):
        if self.matting_session is None:
            self.matting_session = make_session(self.bin.folder / "matting.onnx")
        return self.matting_session

    # -- 文本编码 -----------------------------------------------------
    def encode(self, prompt: str):
        """返回 ([mo_feat, jang_feat], mask)。每份 feat 为 (max_len*dim,) float32 平铺。"""
        text = prompt.strip()
        if self.bin.lowercase:
            text = text.lower()
        enc = self.bin.tokenizer.encode(text)
        ids = np.array([enc.ids], dtype=np.int64)
        att = np.array([enc.attention_mask], dtype=np.int64)
        length = self.bin.max_len
        if ids.shape[1] != length:
            raise EngineError(f"分词结果长度 {ids.shape[1]} 和模型要求的 {length} 不一致")
        jang_ok = self.bin.has_names_net and self.bin.names_output in self._text_outs
        wanted = ["last_hidden_state"] + ([self.bin.names_output] if jang_ok else [])
        outs = self.text.run(wanted, {"input_ids": ids, "attention_mask": att})
        mo = np.asarray(outs[0], dtype=np.float32).reshape(-1)
        jang = np.asarray(outs[1], dtype=np.float32).reshape(-1) if jang_ok else mo
        return [mo, jang], att[0].astype(bool)

    # -- 抠图 ---------------------------------------------------------
    def matting_mask(self, rgb: np.ndarray, w: int, h: int) -> np.ndarray:
        """U2-Net 显著性掩码。对齐 engine.rs::matting_mask / generate.py::matting_mask。"""
        N = N_MATTE
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB").resize((N, N), Image.BILINEAR)
        x = np.asarray(im).astype(np.float32)
        peak = max(float(x.max()), 1e-6)
        x = (x / peak - mean) / std
        x = x.transpose(2, 0, 1)[None].astype(np.float32)
        sess = self._matting()
        pred = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
        lo, hi = float(pred.min()), float(pred.max())
        span = max(hi - lo, 1e-6)
        ys = np.minimum((np.arange(h) * N) // h, N - 1)
        xs = np.minimum((np.arange(w) * N) // w, N - 1)
        return (pred[ys][:, xs] - lo) / span >= 0.5

    @staticmethod
    def main_parts(mask: np.ndarray, ratio: float = 0.05) -> np.ndarray:
        """去掉比最大块小得多的零碎块（4 连通）。对齐 engine.rs::main_parts。"""
        h, w = mask.shape
        cells = mask.reshape(-1).tolist()
        label = [0] * (h * w)
        sizes = [0]
        for start in range(h * w):
            if not cells[start] or label[start]:
                continue
            n = len(sizes)
            label[start] = n
            stack, count = [start], 0
            while stack:
                i = stack.pop()
                count += 1
                x = i % w
                y = i // w
                for j in (
                    i - 1 if x > 0 else -1,
                    i + 1 if x + 1 < w else -1,
                    i - w if y > 0 else -1,
                    i + w if y + 1 < h else -1,
                ):
                    if j >= 0 and cells[j] and not label[j]:
                        label[j] = n
                        stack.append(j)
            sizes.append(count)
        least = max(ratio * max(sizes), 1.0)
        keep = np.array(sizes) >= least
        return keep[np.array(label).reshape(h, w)]

    # -- 参考图 -> 16x16 底稿 -----------------------------------------
    def reference_draft(self, path):
        """把一张图变成 16x16 RGBA 底稿。

        返回 (rgba (16,16,4) uint8, by_model bool, background str)。
        对齐 engine.rs::reference_draft + generate.py::load_reference。
        """
        SIDE_ = SIDE
        TOLERANCE = 40.0
        try:
            im = Image.open(path).convert("RGBA")
        except Exception as e:  # noqa: BLE001
            raise EngineError(f"读不了这张图片：{e}")
        w, h = im.size
        px = np.asarray(im).astype(np.float32)  # (h, w, 4)

        # 比 256 更细的细节在 16x16 里留不住，先缩小
        k = (max(w, h) + 255) // 256
        if k > 1:
            solid_all = bool((px[..., 3] == 255.0).all())
            nw, nh = max(w // k, 1), max(h // k, 1)
            if solid_all:
                yy = np.minimum(np.arange(nh)[:, None] * k + np.arange(k)[None, :], h - 1)
                xx = np.minimum(np.arange(nw)[:, None] * k + np.arange(k)[None, :], w - 1)
                small = np.zeros((nh, nw, 4), dtype=np.float32)
                for y in range(nh):
                    rows = px[yy[y]]  # (k, w, 4)
                    for x in range(nw):
                        small[y, x, :3] = rows[:, xx[x], :3].mean(axis=(0, 1))
                small[..., 3] = 255.0
                px = small
            else:
                px = px[np.minimum(np.arange(nh) * k, h - 1)][:, np.minimum(np.arange(nw) * k, w - 1)]
            w, h = nw, nh

        total = float(w * h)
        opaque = px[..., 3] >= 128.0
        by_model = False
        background = "transparent"

        if (1.0 - float(opaque.mean())) < 0.02:  # 透明像素不到 2%：当作没有透明区域
            border_rgb = np.concatenate([px[0, :, :3], px[-1, :, :3], px[:, 0, :3], px[:, -1, :3]], axis=0)
            bg = np.median(border_rgb, axis=0)
            dist_border = np.linalg.norm(border_rgb - bg, axis=1)
            if (dist_border <= TOLERANCE).mean() >= 0.85:
                background = "plain"
                close = np.linalg.norm(px[..., :3] - bg, axis=2) <= TOLERANCE
                cells = close.reshape(-1).tolist()
                border_idx = (
                    list(range(w))
                    + list(range((h - 1) * w, h * w))
                    + [y * w for y in range(h)]
                    + [y * w + w - 1 for y in range(h)]
                )
                reached = [False] * (h * w)
                stack = [i for i in border_idx if 0 <= i < h * w and cells[i]]
                while stack:
                    i = stack.pop()
                    if reached[i]:
                        continue
                    reached[i] = True
                    x = i % w
                    y = i // w
                    for j in (
                        i - 1 if x > 0 else -1,
                        i + 1 if x + 1 < w else -1,
                        i - w if y > 0 else -1,
                        i + w if y + 1 < h else -1,
                    ):
                        if j >= 0 and not reached[j] and cells[j]:
                            stack.append(j)
                opaque = ~np.array(reached, dtype=bool).reshape(h, w)
            elif self.bin.has_matting:
                background = "model"
                opaque = self.main_parts(self.matting_mask(px[..., :3], w, h))
                by_model = True
            else:
                raise EngineError(
                    "这张图的背景不是纯色，而模型目录里没有 matting.onnx，没法抠出物体。"
                    "换一张抠好的图或纯色背景的图。"
                )

        kept = float(opaque.sum()) / total
        if not (0.01 <= kept <= 0.97):
            raise EngineError("没能从这张图里分出一个物体。换一张物体更突出、背景更简单的图试试。")

        ys, xs = np.where(opaque)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        side = max(bw, bh)
        ox, oy = (side - bw) // 2, (side - bh) // 2
        scale = side / SIDE_

        sub_px = px[y0 : y1 + 1, x0 : x1 + 1]
        sub_op = opaque[y0 : y1 + 1, x0 : x1 + 1]

        color = np.zeros((SIDE_, SIDE_, 3), dtype=np.float32)
        solid = np.zeros((SIDE_, SIDE_), dtype=bool)
        for cy in range(SIDE_):
            fy0, fy1 = cy * scale, (cy + 1) * scale
            sy_from, sy_to = int(math.floor(fy0)), min(int(math.ceil(fy1)), side)
            for cx in range(SIDE_):
                fx0, fx1 = cx * scale, (cx + 1) * scale
                sx_from, sx_to = int(math.floor(fx0)), min(int(math.ceil(fx1)), side)
                total_w = 0.0
                acc = np.zeros(3, dtype=np.float64)
                for sy in range(sy_from, sy_to):
                    wy = max(min(fy1, sy + 1.0) - max(fy0, sy), 0.0)
                    if wy <= 0:
                        continue
                    ay = sy - oy
                    if ay < 0 or ay >= bh:
                        continue
                    for sx in range(sx_from, sx_to):
                        wx = max(min(fx1, sx + 1.0) - max(fx0, sx), 0.0)
                        if wx <= 0:
                            continue
                        ax = sx - ox
                        if ax < 0 or ax >= bw:
                            continue
                        if not sub_op[ay, ax]:
                            continue
                        weight = wy * wx
                        total_w += weight
                        acc += weight * sub_px[ay, ax, :3]
                if total_w / (scale * scale) >= 0.5:
                    solid[cy, cx] = True
                    color[cy, cx] = (acc / total_w).astype(np.float32)

        pad = np.pad(solid, 1, mode="constant", constant_values=False)
        inside = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
        color = np.where((solid & ~inside)[..., None], color * 0.55, color)

        out = np.zeros((SIDE_, SIDE_, 4), dtype=np.uint8)
        out[..., :3] = np.clip(color, 0, 255).round().astype(np.uint8)
        out[..., 3] = np.where(solid, 255, 0).astype(np.uint8)
        out[~solid] = 0
        return out, by_model, background

    # -- keep_colors（对齐 engine.rs: YCbCr 直算） --------------------
    @staticmethod
    def keep_colors(sprite: np.ndarray, draft: np.ndarray, amount: float) -> np.ndarray:
        if amount <= 0.0:
            return sprite
        out = sprite.copy()
        sp = sprite.reshape(-1, 4)
        dr_flat = draft.reshape(-1, 4)
        oo = out.reshape(-1, 4)
        for p in range(SIDE * SIDE):
            if sp[p][3] == 0:
                continue
            db = dr_flat[p]
            if db[3] == 0:
                continue
            r, g, b = float(sp[p][0]), float(sp[p][1]), float(sp[p][2])
            dr, dg, dbb = float(db[0]), float(db[1]), float(db[2])
            ay = 0.299 * r + 0.587 * g + 0.114 * b
            acb = -0.168736 * r - 0.331264 * g + 0.5 * b
            acr = 0.5 * r - 0.418688 * g - 0.081312 * b
            by = 0.299 * dr + 0.587 * dg + 0.114 * dbb
            bcb = -0.168736 * dr - 0.331264 * dg + 0.5 * dbb
            bcr = 0.5 * dr - 0.418688 * dg - 0.081312 * dbb
            gain = min(max(ay / max(by, 1.0), 0.0), 2.0)
            cb = (1.0 - amount) * acb + amount * bcb * gain
            cr = (1.0 - amount) * acr + amount * bcr * gain
            rgb = (ay + 1.402 * cr, ay - 0.344136 * cb - 0.714136 * cr, ay + 1.772 * cb)
            for c in range(3):
                oo[p][c] = int(min(max(round(rgb[c]), 0.0), 255.0))
        return out

    # -- 采样 ---------------------------------------------------------
    def _sample(self, plan, x, ctx_pair, mask, null_pair, null_mask, ts, first, guidance, style, size=16, progress=None):
        """plan 是 mo / jang / relay；x 是 (b,4,s,s) float32。对齐 engine.rs::denoise。"""
        s = size
        dim = self.bin.dim
        length = self.bin.max_len
        b = x.shape[0]

        def stack_ctx(slot):
            pair = ctx_pair[slot].reshape(length, dim)
            null = null_pair[slot].reshape(length, dim)
            return np.concatenate(
                [np.repeat(pair[None], b, axis=0), np.repeat(null[None], b, axis=0)], axis=0
            )

        ctx_by = {"mo": stack_ctx(0)}
        if self.bin.has_names_net:
            ctx_by["jang"] = stack_ctx(1)
        else:
            ctx_by["jang"] = ctx_by["mo"]
        mask2 = np.concatenate([np.repeat(mask[None], b, axis=0), np.repeat(null_mask[None], b, axis=0)], axis=0)
        size_idx = np.full(2 * b, int(self.bin.sizes.get(str(s), 0)), dtype=np.int64)
        steps = len(ts)
        handoff = round(RELAY * steps)

        for i in range(first, steps):
            t = int(ts[i])
            name = plan if plan != "relay" else ("mo" if i < handoff else "jang")
            use_jang = name == "jang" and self.bin.has_names_net
            if use_jang:
                self._jang_session()
            sess = self.jang if use_jang else self.mo
            ctx = ctx_by["jang" if use_jang else "mo"]
            feed = {
                "x": np.concatenate([x, x], axis=0).astype(np.float32),
                "t": np.full(2 * b, t, dtype=np.int64),
                "ctx": ctx,
                "mask": mask2,
                "size_idx": size_idx,
            }
            if self.bin.has_source and style is not None:
                feed["src_mix"] = np.full(2 * b, float(style), dtype=np.float32)
            v = sess.run(["v"], feed)[0]
            v_cond, v_null = v[:b], v[b:]
            v = v_null + guidance * (v_cond - v_null)
            ac = self.alphas[t]
            a = math.sqrt(float(ac))
            sg = math.sqrt(max(0.0, 1.0 - float(ac)))
            x0 = np.clip(a * x - sg * v, -1.0, 1.0)
            if i == steps - 1:
                x = x0.astype(np.float32)
            else:
                eps = (x - a * x0) / sg
                nxt = self.alphas[int(ts[i + 1])]
                x = (math.sqrt(float(nxt)) * x0 + math.sqrt(max(0.0, 1.0 - float(nxt))) * eps).astype(
                    np.float32
                )
            if progress:
                progress()
        return x

    # -- 路由 ----------------------------------------------------------
    def route(self, text: str):
        """返回 (route 名, 第 k 张用哪个网络 的函数)。text 为已 lowercase 的提示词。"""
        if not self.bin.has_names_net:
            return "single", lambda k: "mo"
        key = alias_key(text, self.bin.aliases)
        if key is not None and (key == text or self.bin.aliases[key][0] in text):
            return "everyday_object", lambda k: "jang"
        if text in self.bin.known:
            return "known_item", lambda k: "jang"
        return "mixed", lambda k: MIXED[k % len(MIXED)]

    # -- 生成主流程 ----------------------------------------------------
    def generate(
        self,
        prompt: str,
        count: int = 4,
        seed: int = 0,
        steps: int = DEFAULT_STEPS,
        guidance: float = DEFAULT_GUIDANCE,
        style=None,
        use_expand: bool = True,
        network: str = "auto",
        init_draft=None,
        ref_strength: float = 0.65,
        ref_colors: float = 0.7,
        palette=None,
        palette_strength: float = 0.0,
        progress=None,
    ):
        """生成 count 张 16x16 RGBA 精灵。返回 dict（sprites / prompt / style / networks / route）。

        palette + palette_strength：生成后把颜色按强度向给定调色板最近色靠拢（风格保留用）。
        """
        text = prompt.strip()
        if self.bin.lowercase:
            text = text.lower()
        if use_expand:
            expanded, known_style = expand(text, self.bin.aliases)
        else:
            expanded, known_style = text, None
        if style is None:
            style = known_style if known_style is not None else float(self.bin.defaults.get("source", 0.0))

        route, pick = self.route(text)
        two = self.bin.has_names_net
        if not two:
            route = "single"
            pick = lambda k: "mo"  # noqa: E731
        elif network != "auto":
            route = "forced"
            pick = lambda k, _n=network: _n  # noqa: E731
        networks = [pick(k) for k in range(count)]

        ctxs, mask = self.encode(expanded)
        nulls, null_mask = self.encode("")
        size = SIDE
        total = self.bin.timesteps
        steps = max(2, int(steps))
        ts = [round_ties_even((total - 1) * (1.0 - i / (steps - 1))) for i in range(steps)]

        rng = np.random.default_rng(seed)
        x = rng.standard_normal((count, 4, size, size)).astype(np.float32)

        first = 0
        use_ref = init_draft is not None and ref_strength < 1.0
        if use_ref:
            first = min(steps - 1, round_ties_even((1.0 - ref_strength) * steps))
            ac = self.alphas[ts[first]]
            keep, noise = math.sqrt(float(ac)), math.sqrt(max(0.0, 1.0 - float(ac)))
            draft = init_draft.astype(np.float32).transpose(2, 0, 1) / 127.5 - 1.0
            draft[:, init_draft[..., 3] == 0] = -1.0
            x = (keep * draft[None] + noise * x).astype(np.float32)

        work = (steps - first) * sum(1 for n in ("mo", "jang", "relay") if n in networks)
        done = 0

        def tick():
            nonlocal done
            done += 1
            if progress:
                progress(done, work)

        for name in ("mo", "jang", "relay"):
            rows = [k for k, n in enumerate(networks) if n == name]
            if not rows:
                continue
            part = self._sample(
                name, x[rows].copy(), ctxs, mask, nulls, null_mask, ts, first, float(guidance), style, size, tick
            )
            x[rows] = part

        rgba = np.clip((x.transpose(0, 2, 3, 1) + 1.0) * 127.5, 0, 255).round().astype(np.uint8)
        opaque = rgba[..., 3] >= 128
        rgba[..., 3] = np.where(opaque, 255, 0)
        rgba[~opaque] = 0
        sprites = [rgba[k] for k in range(count)]
        if use_ref:
            sprites = [self.keep_colors(sp, init_draft, ref_colors) for sp in sprites]
        if palette and palette_strength > 0.0:
            from .style import lock_palette

            sprites = [lock_palette(sp, palette, palette_strength) for sp in sprites]
        return {
            "sprites": sprites,
            "prompt": expanded,
            "style": float(style) if self.bin.has_source else None,
            "networks": networks,
            "route": route,
        }