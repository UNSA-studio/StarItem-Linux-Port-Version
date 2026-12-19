"""StarItem Linux 移植版 —— 把 Minecraft 风格 16×16 物品贴图生成器带进 Proot Linux。

来源：反编译 analysis + 开源仓库 TheFlareStar-Re/StarItem（Rust + egui 客户端，模型 SIC-1.2）。
本包用 Python + onnxruntime + Tkinter 重新实现：
- engine.py  推理引擎（对齐 client/src/engine.rs）
- gui.py     Tkinter 图形界面（对齐 client/src/main.rs 的交互与 theme.rs 配色）
- cli.py     命令行接口
"""
__version__ = "1.2.0"
