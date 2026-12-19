#!/usr/bin/env python3
"""StarItem Linux 移植版 —— Tkinter 图形界面。

界面/交互对齐原版 Rust egui 客户端（client/src/main.rs + theme.rs）：
- "星の · 水墨" 配色：宣纸底、墨色字、黛青主色、朱砂点缀
- 顶部标题 + 输入框 + 生成按钮
- 选项行：引导强度 / 步数 / 随机种子 / 名称补全
- 画风行（自动 / 手绘 0.0~1.0 合成）+ 网络选择（自动 / Mo / Jang / 接力）
- 参考图行：选择图片、缩略底稿、移除/换一张、变化幅度 / 跟随颜色
- 四张结果卡片，逐个保存或全部保存到文件夹，点开看大图
"""
from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageFont, ImageTk

from .engine import DEFAULT_GUIDANCE, DEFAULT_STEPS, Engine, EngineError

# ---------------------------------------------------------------------------
# 配色（theme.rs LIGHT / DARK）
# ---------------------------------------------------------------------------
LIGHT = dict(
    bg="#f6f3eb",
    surface="#fcfbf7",
    soft="#ede9df",
    ink="#1f1e1b",
    muted="#6e6a62",
    line="#dfd9cc",
    green="#2e4a4e",
    green_soft="#e3e6df",
    seal="#a8342b",
)
DARK = dict(
    bg="#141413",
    surface="#1c1c1a",
    soft="#262522",
    ink="#e9e5db",
    muted="#a49f94",
    line="#34322e",
    green="#a8c4be",
    green_soft="#253030",
    seal="#d5594c",
)

EXAMPLES_ZH = ["红宝石镐", "golden crown", "草莓蛋糕", "青铜头盔", "red potion", "紫色的剑"]
EXAMPLES_EN = ["ruby pickaxe", "red potion", "strawberry cake", "bronze helmet", "amethyst", "purple sword"]

COUNT = 4
SCALE = 10  # 16x16 放大到 160x160 显示


# ---------------------------------------------------------------------------
# 字体
# ---------------------------------------------------------------------------
def pick_font_family(root) -> str:
    """选一个能显示中文的字体。"""
    import tkinter.font as tkfont

    fams = set(tkfont.families(root))
    for cand in (
        "Noto Sans CJK SC",
        "Noto Serif CJK SC",
        "WenQuanYi Micro Hei",
        "Source Han Sans CN",
        "Microsoft YaHei",
        "DejaVu Sans",
    ):
        if cand in fams:
            return cand
    return "TkDefaultFont"


# ---------------------------------------------------------------------------
# 小工具：把 RGBA 精灵放大并画棋盘格底
# ---------------------------------------------------------------------------
def sprite_to_image(rgba, side=160, checker=None) -> Image.Image:
    img = Image.fromarray(rgba, "RGBA").resize((side, side), Image.NEAREST)
    if checker is None:
        checker = (255, 255, 255)
    bg = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    d = ImageDraw.Draw(bg)
    c1 = (237, 233, 223, 255)
    c2 = (252, 251, 247, 255)
    cell = max(4, side // 16)
    for y in range(0, side, cell):
        for x in range(0, side, cell):
            col = c2 if ((x // cell + y // cell) % 2 == 0) else c1
            d.rectangle([x, y, x + cell - 1, y + cell - 1], fill=col)
    bg.alpha_composite(img)
    return bg


def sprite_to_strip(sprites, scale=10) -> Image.Image:
    side = 16 * scale
    out = Image.new("RGBA", (side * len(sprites), side), (0, 0, 0, 0))
    for i, sp in enumerate(sprites):
        out.alpha_composite(sprite_to_image(sp, side), (i * side, 0))
    return out


def safe_slug(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text).strip("_") or "item"


def default_out_dir() -> Path:
    for p in (Path("/sdcard/StarItem-Linux/sprite-out"), Path.home() / "StarItem"):
        try:
            p.mkdir(parents=True, exist_ok=True)
            return p
        except Exception:
            continue
    return Path.cwd()


def find_models() -> Path:
    """找模型目录：环境变量 STARITEM_MODELS → 脚本旁的 models → /sdcard/StarItem-Linux/models。"""
    import os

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


# ---------------------------------------------------------------------------
# 主窗口
# ---------------------------------------------------------------------------
class App(tk.Tk):
    def __init__(self, models_dir=None, auto_prompt=None, auto_ref=None, shot=None):
        super().__init__()
        self.title("StarItem")
        try:
            self.tk.call("tk", "scaling", 1.0)
        except Exception:
            pass
        self.geometry("960x700")
        self.minsize(800, 600)
        self.configure(bg=LIGHT["bg"])

        self.palette = dict(LIGHT)  # 可在设置里切暗色（预留）
        self.font_family = pick_font_family(self)
        self._setup_style()

        self.models_dir = Path(models_dir) if models_dir else find_models()
        self.out_dir = default_out_dir()
        self.engine: Engine | None = None
        self.state = "loading"
        self.events: queue.Queue = queue.Queue()
        self.jobs: queue.Queue = queue.Queue()
        self.worker_thread = None

        # ---- 用户可调参数（对应 main.rs 的字段）----
        self.prompt_var = tk.StringVar()
        self.size = 16
        self.guidance_var = tk.DoubleVar(value=DEFAULT_GUIDANCE)
        self.steps_var = tk.IntVar(value=DEFAULT_STEPS)
        self.random_seed_var = tk.BooleanVar(value=True)
        self.seed_var = tk.IntVar(value=0)
        self.expand_var = tk.BooleanVar(value=True)
        self.auto_style_var = tk.BooleanVar(value=True)
        self.style_var = tk.DoubleVar(value=0.0)
        self.has_style = True
        self.two_networks = True
        self.network_var = tk.StringVar(value="auto")

        # ---- 参考图 ----
        self.reference = None  # (name, draft_rgba ndarray, thumb PhotoImage)
        self.ref_strength_var = tk.DoubleVar(value=0.65)
        self.ref_colors_var = tk.DoubleVar(value=0.65)
        self.ref_name_var = tk.StringVar(value="")

        # ---- 结果 ----
        self.results = []  # list[ndarray]
        self.result_networks = []
        self.result_prompt = ""
        self.progress_var = tk.DoubleVar(value=0.0)
        self.status_var = tk.StringVar(value="正在准备模型…")
        self.count_var = tk.IntVar(value=COUNT)
        self.model_mean_var = tk.StringVar(value="")
        self.result_meta_var = tk.StringVar(value="")

        self._build_ui()
        self.after(100, self._poll_events)

        if auto_ref:
            self.after(300, lambda: self.load_reference(auto_ref))
        self.auto_prompt = auto_prompt
        if auto_prompt:
            self.prompt_var.set(auto_prompt)
        if shot:
            import os

            self.shot_path = shot
            delay = int(os.environ.get("STARITEM_SHOT_DELAY", "1500"))
            self.after(delay, self._take_shot)

        self._start_worker()

    # ---- 主题 ----
    def _setup_style(self):
        p = self.palette
        st = ttk.Style(self)
        try:
            st.theme_use("clam")
        except Exception:
            pass
        st.configure(".", background=p["bg"], foreground=p["ink"], font=(self.font_family, 10))
        st.configure("TFrame", background=p["bg"])
        st.configure("Card.TFrame", background=p["surface"], relief="flat")
        st.configure("TLabel", background=p["bg"], foreground=p["ink"])
        st.configure("Muted.TLabel", background=p["bg"], foreground=p["muted"], font=(self.font_family, 9))
        st.configure("Card.TLabel", background=p["surface"], foreground=p["ink"])
        st.configure("CardMuted.TLabel", background=p["surface"], foreground=p["muted"], font=(self.font_family, 9))
        st.configure(
            "Accent.TButton",
            background=p["green"],
            foreground=p["bg"],
            borderwidth=0,
            font=(self.font_family, 11, "bold"),
            padding=(16, 8),
        )
        st.map(
            "Accent.TButton",
            background=[("active", p["green"]), ("disabled", p["soft"])],
            foreground=[("disabled", p["muted"])],
        )
        st.configure("TButton", background=p["surface"], foreground=p["ink"], borderwidth=1, padding=(8, 4))
        st.configure("TEntry", fieldbackground=p["surface"], foreground=p["ink"])
        st.configure("TCheckbutton", background=p["bg"], foreground=p["ink"])
        st.map("TCheckbutton", background=[("active", p["bg"])])
        st.configure("TScale", background=p["bg"], troughcolor=p["soft"])
        st.configure("TRadiobutton", background=p["bg"], foreground=p["ink"])
        st.configure("TProgressbar", background=p["green"], troughcolor=p["soft"])
        st.configure("TSeparator", background=p["line"])

    def _btn(self, parent, text, command, accent=False, **kw):
        return ttk.Button(parent, text=text, command=command, style="Accent.TButton" if accent else "TButton", **kw)

    # ---- 界面 ----
    def _build_ui(self):
        p = self.palette
        root = ttk.Frame(self, padding=16)
        root.pack(fill="both", expand=True)

        # 顶部：标题 + 版本 + 许可
        head = ttk.Frame(root)
        head.pack(fill="x")
        ttk.Label(head, text="StarItem", font=(self.font_family, 18, "bold")).pack(side="left")
        self.version_label = ttk.Label(head, text="", style="Muted.TLabel")
        self.version_label.pack(side="left", padx=8)
        self.lic_link = ttk.Label(head, text="许可", foreground=p["green"], cursor="hand2")
        self.lic_link.pack(side="right")
        self.lic_link.bind("<Button-1>", lambda e: self.show_licenses())

        # 输入行
        row = ttk.Frame(root)
        row.pack(fill="x", pady=(12, 6))
        self.prompt_entry = ttk.Entry(row, textvariable=self.prompt_var, font=(self.font_family, 12))
        self.prompt_entry.pack(side="left", fill="x", expand=True, ipady=6)
        self.prompt_entry.bind("<Return>", lambda e: self.start())
        self.gen_btn = self._btn(row, "生成  ↗", self.start, accent=True)
        self.gen_btn.pack(side="left", padx=(8, 0))

        # 例子
        ex = ttk.Frame(root)
        ex.pack(fill="x", pady=(0, 6))
        ttk.Label(ex, text="试试：", style="Muted.TLabel").pack(side="left")
        for word in EXAMPLES_ZH[:4]:
            b = ttk.Label(ex, text=word, foreground=p["green"], cursor="hand2")
            b.pack(side="left", padx=4)
            b.bind("<Button-1>", lambda e, w=word: self.prompt_var.set(w))

        # 选项行
        opt = ttk.Frame(root)
        opt.pack(fill="x", pady=(4, 4))
        ttk.Label(opt, text="引导强度", style="Muted.TLabel").pack(side="left")
        ttk.Scale(opt, variable=self.guidance_var, from_=1.0, to=10.0, length=110).pack(side="left", padx=(2, 10))
        ttk.Label(opt, text="步数", style="Muted.TLabel").pack(side="left")
        ttk.Scale(opt, variable=self.steps_var, from_=10, to=50, length=90).pack(side="left", padx=(2, 10))
        ttk.Checkbutton(opt, text="随机种子", variable=self.random_seed_var).pack(side="left")
        self.seed_spin = ttk.Spinbox(opt, from_=0, to=999999999, width=8, textvariable=self.seed_var)
        self.seed_spin.pack(side="left", padx=(2, 10))
        ttk.Checkbutton(opt, text="名称补全", variable=self.expand_var).pack(side="left")

        # 画风 + 网络
        sty = ttk.Frame(root)
        sty.pack(fill="x", pady=(4, 4))
        ttk.Label(sty, text="画风", style="Muted.TLabel").pack(side="left")
        ttk.Checkbutton(sty, text="自动", variable=self.auto_style_var).pack(side="left", padx=(4, 6))
        ttk.Label(sty, text="手绘", style="Muted.TLabel").pack(side="left")
        ttk.Scale(sty, variable=self.style_var, from_=0.0, to=1.0, length=120).pack(side="left", padx=(2, 6))
        ttk.Label(sty, text="合成", style="Muted.TLabel").pack(side="left")
        ttk.Separator(sty, orient="vertical").pack(side="left", fill="y", padx=10)
        ttk.Label(sty, text="网络", style="Muted.TLabel").pack(side="left")
        for val, label in (("auto", "自动"), ("mo", "Mo"), ("jang", "Jang"), ("relay", "接力")):
            ttk.Radiobutton(sty, text=label, value=val, variable=self.network_var).pack(side="left", padx=2)

        # 参考图行
        ref = ttk.Frame(root)
        ref.pack(fill="x", pady=(4, 4))
        ttk.Label(ref, text="参考图", style="Muted.TLabel").pack(side="left")
        self.ref_pick_btn = self._btn(ref, "选择图片…", self.pick_reference)
        self.ref_pick_btn.pack(side="left", padx=(4, 6))
        self.ref_thumb_label = ttk.Label(ref, text="")
        self.ref_thumb_label.pack(side="left")
        self.ref_name_label = ttk.Label(ref, textvariable=self.ref_name_var, style="Muted.TLabel")
        self.ref_name_label.pack(side="left", padx=4)
        self.ref_clear_btn = ttk.Label(ref, text="移除", foreground=p["green"], cursor="hand2")
        self.ref_clear_btn.pack(side="left", padx=(4, 2))
        self.ref_clear_btn.bind("<Button-1>", lambda e: self.clear_reference())
        self.ref_hint = ttk.Label(
            ref, text="可选。一个物体的图片或照片", style="Muted.TLabel"
        )
        self.ref_hint.pack(side="left", padx=6)
        ttk.Label(ref, text="变化幅度", style="Muted.TLabel").pack(side="left", padx=(10, 0))
        ttk.Scale(ref, variable=self.ref_strength_var, from_=0.3, to=0.9, length=80).pack(side="left", padx=(2, 0))
        ttk.Label(ref, text="跟随颜色", style="Muted.TLabel").pack(side="left", padx=(8, 0))
        ttk.Scale(ref, variable=self.ref_colors_var, from_=0.0, to=1.0, length=80).pack(side="left", padx=(2, 0))

        # 状态 + 进度条
        strow = ttk.Frame(root)
        strow.pack(fill="x", pady=(8, 4))
        ttk.Label(strow, textvariable=self.status_var, style="Muted.TLabel").pack(side="left")
        self.progress = ttk.Progressbar(strow, variable=self.progress_var, maximum=100, length=220)
        self.progress.pack(side="right")

        # 结果卡片区
        cards = ttk.Frame(root)
        cards.pack(fill="both", expand=True, pady=(8, 0))
        self.card_frames = []
        for i in range(COUNT):
            cards.columnconfigure(i, weight=1)
            cf = ttk.Frame(cards, style="Card.TFrame", padding=8)
            cf.grid(row=0, column=i, sticky="nsew", padx=4)
            img_label = ttk.Label(cf, style="Card.TLabel", text="", anchor="center")
            img_label.grid(row=0, column=0, columnspan=2)
            net_label = ttk.Label(cf, style="CardMuted.TLabel", text="")
            net_label.grid(row=1, column=0, sticky="w", pady=(6, 0))
            save_btn = self._btn(cf, "保存", lambda k=i: self.save_one(k))
            save_btn.grid(row=1, column=1, sticky="e", pady=(6, 0))
            cf.bind("<Double-Button-1>", lambda e, k=i: self.show_big(k))
            img_label.bind("<Double-Button-1>", lambda e, k=i: self.show_big(k))
            self.card_frames.append(dict(frame=cf, img=img_label, net=net_label, btn=save_btn))
        cards.rowconfigure(0, weight=1)

        # 底部：保存全部 + 元信息
        foot = ttk.Frame(root)
        foot.pack(fill="x", pady=(10, 0))
        self.save_all_btn = ttk.Label(foot, text="全部保存到文件夹 →", foreground=p["green"], cursor="hand2")
        self.save_all_btn.pack(side="left")
        self.save_all_btn.bind("<Button-1>", lambda e: self.save_all())
        ttk.Label(foot, textvariable=self.result_meta_var, style="Muted.TLabel").pack(side="right")

        self._update_ref_ui()

    # ---- 参考图 UI ----
    def _update_ref_ui(self):
        if self.reference is None:
            self.ref_thumb_label.configure(image="")
            self.ref_thumb_label.image = None
            self.ref_name_var.set("")
            self.ref_pick_btn.configure(text="选择图片…")
            self.ref_clear_btn.pack_forget()
        else:
            name, draft, photo = self.reference
            self.ref_thumb_label.configure(image=photo)
            self.ref_thumb_label.image = photo
            self.ref_name_var.set(name[:18] + ("…" if len(name) > 18 else ""))
            self.ref_pick_btn.configure(text="换一张")
            self.ref_clear_btn.pack(side="left", padx=(4, 2))
        self.ref_hint.pack_forget() if False else None

    def pick_reference(self):
        path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[("图片", "*.png *.jpg *.jpeg *.webp *.bmp"), ("所有文件", "*.*")],
        )
        if path:
            self.load_reference(path)

    def load_reference(self, path):
        if self.engine is None:
            messagebox.showinfo("StarItem", "模型还没加载完，稍等一下再选参考图。")
            return
        try:
            draft, by_model, background = self.engine.reference_draft(path)
        except EngineError as e:
            messagebox.showerror("StarItem", str(e))
            return
        img = sprite_to_image(draft, 24)
        photo = ImageTk.PhotoImage(img)
        self.reference = (Path(path).name, draft, photo)
        self._update_ref_ui()
        hint = "（物体由模型抠出）" if by_model else ""

    def clear_reference(self):
        self.reference = None
        self._update_ref_ui()

    # ---- 后台线程 ----
    def _start_worker(self):
        self.worker_thread = threading.Thread(target=self._worker, daemon=True)
        self.worker_thread.start()

    def _worker(self):
        try:
            self.events.put(("status", "正在加载模型…"))
            self.engine = Engine(self.models_dir)
            info = dict(
                version=self.engine.bin.version,
                steps=int(self.engine.bin.defaults.get("steps", DEFAULT_STEPS) or DEFAULT_STEPS),
                guidance=float(self.engine.bin.defaults.get("guidance", DEFAULT_GUIDANCE) or DEFAULT_GUIDANCE),
                two=self.engine.two_networks(),
                has_style=self.engine.bin.has_source,
                trained_32=self.engine.bin.trained_32,
            )
            self.events.put(("ready", info))
        except Exception as e:  # noqa: BLE001
            self.events.put(("failed", str(e)))
            return

        while True:
            job = self.jobs.get()
            if job is None:
                return
            req = job
            try:
                def prog(d, w):
                    self.events.put(("progress", d, w))
                    self.events.put(("repaint",))

                out = self.engine.generate(
                    req["prompt"],
                    count=COUNT,
                    seed=req["seed"],
                    steps=req["steps"],
                    guidance=req["guidance"],
                    style=req["style"],
                    use_expand=req["expand"],
                    network=req["network"],
                    init_draft=req["draft"],
                    ref_strength=req["ref_strength"],
                    ref_colors=req["ref_colors"],
                    progress=prog,
                )
                self.events.put(("done", out, req["seed"]))
            except Exception as e:  # noqa: BLE001
                self.events.put(("status", f"生成失败：{e}"))

    # ---- 事件循环 ----
    def _poll_events(self):
        try:
            while True:
                ev = self.events.get_nowait()
                kind = ev[0]
                if kind == "status":
                    self.status_var.set(ev[1])
                elif kind == "ready":
                    info = ev[1]
                    self.state = "ready"
                    self.version_label.configure(text=f"v{info['version']}")
                    self.two_networks = info["two"]
                    self.has_style = info["has_style"]
                    self.steps_var.set(info["steps"])
                    self.guidance_var.set(round(info["guidance"], 1))
                    if not self.has_style:
                        self.style_var.set(0.0)
                    self.status_var.set("就绪")
                    if getattr(self, "auto_prompt", None):
                        p = self.auto_prompt
                        self.auto_prompt = None
                        self.prompt_var.set(p)
                        self.after(50, self.start)
                elif kind == "failed":
                    self.state = "broken"
                    self.status_var.set("模型不可用")
                    messagebox.showerror("StarItem", f"模型加载失败：{ev[1]}")
                elif kind == "progress":
                    d, w = ev[1], ev[2]
                    self.progress_var.set(100.0 * d / max(w, 1))
                elif kind == "repaint":
                    self.update_idletasks()
                elif kind == "done":
                    self.state = "ready"
                    self._show_results(ev[1], ev[2])
        except queue.Empty:
            pass
        self.after(80, self._poll_events)

    def _show_results(self, out, seed):
        self.results = out["sprites"]
        self.result_networks = out["networks"]
        self.result_prompt = out["prompt"]
        self.progress_var.set(100.0)
        status = f"完成 · 种子 {seed}"
        if out.get("style") is not None:
            status += f" · 画风 {out['style']:.1f}"
        if out["prompt"] and out["prompt"] != self.prompt_var.get().strip().lower():
            status += f" · 已补全为：{out['prompt']}"
        self.status_var.set(status)
        names = {"mo": "Mo", "jang": "Jang", "relay": "接力"}
        for i, sp in enumerate(self.results):
            img = sprite_to_image(sp, 160)
            photo = ImageTk.PhotoImage(img)
            cf = self.card_frames[i]
            cf["img"].configure(image=photo)
            cf["img"].image = photo
            net = out["networks"][i] if i < len(out["networks"]) else ""
            cf["net"].configure(text=names.get(net, net))
        self.result_meta_var.set(f"提示词：{out['prompt']}" if out["prompt"] else "")

    # ---- 动作 ----
    def start(self):
        if self.state != "ready":
            return
        prompt = self.prompt_var.get().strip()
        if not prompt:
            return
        seed = (
            int.from_bytes(__import__("os").urandom(4), "little") % 1_000_000_000
            if self.random_seed_var.get()
            else int(self.seed_var.get())
        )
        if not self.random_seed_var.get():
            self.seed_var.set(seed)
        else:
            self.seed_var.set(seed)
        draft = self.reference[1] if self.reference else None
        style = None if self.auto_style_var.get() else float(self.style_var.get())
        req = dict(
            prompt=prompt,
            seed=seed,
            steps=int(self.steps_var.get()),
            guidance=float(self.guidance_var.get()),
            style=style,
            expand=bool(self.expand_var.get()),
            network=self.network_var.get(),
            draft=draft,
            ref_strength=float(self.ref_strength_var.get()),
            ref_colors=float(self.ref_colors_var.get()),
        )
        self.state = "busy"
        self.result_prompt = prompt
        self.progress_var.set(0.0)
        self.status_var.set("正在生成…")
        for cf in self.card_frames:
            cf["img"].configure(text="…")
            cf["img"].configure(image="")
            cf["img"].image = None
        self.jobs.put(req)

    def _stem(self, index):
        slug = safe_slug(self.result_prompt)
        return f"{slug}_{index + 1}.png"

    def save_one(self, index):
        if index >= len(self.results):
            return
        sp = self.results[index]
        path = filedialog.asksaveasfilename(
            title="保存贴图",
            initialdir=str(self.out_dir),
            initialfile=self._stem(index),
            defaultextension=".png",
            filetypes=[("PNG 图片", "*.png")],
        )
        if not path:
            return
        Image.fromarray(sp, "RGBA").save(path)
        self.status_var.set(f"已保存到 {path}")

    def save_all(self):
        if not self.results:
            return
        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            saved = 0
            failed = 0
            for i, sp in enumerate(self.results):
                try:
                    Image.fromarray(sp, "RGBA").save(self.out_dir / self._stem(i))
                    saved += 1
                except Exception:
                    failed += 1
            shot = sprite_to_strip(self.results, 10)
            try:
                shot.save(self.out_dir / f"{safe_slug(self.result_prompt)}_preview.png")
            except Exception:
                pass
            msg = f"已保存到 {self.out_dir}（{saved} 张）"
            if failed:
                msg += f"，{failed} 张保存失败"
            self.status_var.set(msg)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("StarItem", f"保存失败：{e}")

    def show_big(self, index):
        if index >= len(self.results):
            return
        sp = self.results[index]
        top = tk.Toplevel(self)
        top.title(self._stem(index))
        top.configure(bg=self.palette["bg"])
        img = sprite_to_image(sp, 480)
        photo = ImageTk.PhotoImage(img)
        lbl = ttk.Label(top, image=photo)
        lbl.image = photo
        lbl.pack(padx=16, pady=16)
        ttk.Button(top, text="保存…", command=lambda: self.save_one(index)).pack(pady=(0, 12))

    def _take_shot(self):
        try:
            import subprocess

            self.update_idletasks()
            subprocess.run(
                ["import", "-window", "root", str(self.shot_path)],
                check=False,
                timeout=20,
            )
        except Exception:
            pass
        import os

        os._exit(0)  # 后台线程还在跑，正常 destroy 会在 tk 退出时崩，直接退出

    def show_licenses(self):
        text = "StarItem SIC-1.2 —— 开源项目 TheFlareStar-Re/StarItem（MIT / Apache-2.0）\n\n模型许可见仓库 LICENSE-MODEL.md 与 licenses/ 目录。\n"
        if self.engine and self.engine.bin.matting_license:
            text += "\n--- 抠图模型（U2-Net）许可 ---\n" + self.engine.bin.matting_license[:4000]
        top = tk.Toplevel(self)
        top.title("许可")
        top.geometry("680x520")
        t = tk.Text(top, wrap="word", bg=self.palette["surface"], fg=self.palette["ink"])
        t.pack(fill="both", expand=True)
        t.insert("1.0", text)
        t.configure(state="disabled")


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="StarItem Linux 客户端（SIC-1.2 贴图生成）")
    ap.add_argument("--models", default=None, help="模型目录（含 manifest.json / unet.onnx 等）")
    ap.add_argument("--prompt", default=None, help="启动后用这个提示词自动生成一次")
    ap.add_argument("--ref", default=None, help="启动时带上的参考图")
    ap.add_argument("--screenshot", default=None, help="截一张界面图后退出（调试用）")
    args = ap.parse_args(argv)
    app = App(models_dir=args.models, auto_prompt=args.prompt, auto_ref=args.ref, shot=args.screenshot)
    app.mainloop()


if __name__ == "__main__":
    main()