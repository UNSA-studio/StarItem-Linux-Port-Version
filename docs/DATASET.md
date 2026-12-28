# 贴图＋模型联合数据管线

这是数据构建工具，不是已经训练好的生成器，也不是内置模型编辑器。它不运行 Mod、不开启 Java、不联网下载资产、不上传 Kaggle、不自动认定资产许可。默认推理模型与客户端版本号保持不变。

## 已实现的范围

- 本地 JAR、ZIP 与资源目录；按 Java 1.21.1 静态 JSON 模型子集处理。
- 父模型继承、贴图变量递归、跨来源的唯一资源引用。当前来源优先；跨来源同名不唯一则隔离，不猜测资源包加载顺序。
- 长方体部件：保留原始命名、坐标、元素旋转、每面 UV、面旋转、显示变换；缺省 UV 保持缺省，不编造数值。原始模型 JSON 同时保存，供回溯与导出。
- `item/generated`、`item/handheld` 等内建平面物品链仅作为 `texture_only`；不会伪造为三维训练样本。若来源提供了这些父模型的实体文件，则读取其实际依赖链。
- 贴图默认必须原生 16×16；可明确选择 `--size 32`，绝不做写实大图缩小、双线性缩放或补帧。原始 PNG 字节保留。
- 关联同来源的中文与英文注册名。本地化名称不是部件级描述，不会把物品名扩写成未经核实的颜色、材质或结构标签。
- 模型、贴图、许可及来源哈希；原始字节存储去重，规范化像素与几何去重；独立的训练与验证清单。
- 导出单条样本的原始模型依赖、贴图、许可与归属记录，方便外部编辑或后续训练。

格式依据：NeoForge 1.21–1.21.1 的 Models 文档：
`https://docs.neoforged.net/docs/1.21.1/resources/client/models/`

## 不支持就隔离，不假装兼容

自定义模型加载器、根变换、动态 overrides、运行时着色的面、实体模型、动画、bbmodel、缺失父模型或贴图、循环引用、全透明图、非指定原生尺寸会进入隔离清单。未关联到已接受模型的 PNG 会登记为 unpaired，不会悄悄加入训练。普通字段与原始 JSON 可以回溯，但本工具不执行渲染器、UV 展开器或三维预览。

## 来源清单与许可审核

```bash
sic dataset init --out /sdcard/StarItem-Linux/sources.json
```

初始化清单的 `sources` 是空数组，不包含假素材。加入你已有的本地来源，例如：

```json
{
  "schema": "sic-joint-dataset-v1",
  "sources": [
    {
      "id": "example",
      "group": "example-family",
      "path": "/sdcard/StarItem-Linux/asset-sources/example.jar",
      "url": "",
      "revision": "",
      "approval": {
        "allow_training": false,
        "license_id": "",
        "attribution": "",
        "evidence": "LICENSE",
        "reviewer": "",
        "review_notes": ""
      }
    }
  ]
}
```

上面是格式例子，不是可直接使用的资产或授权。确认代码许可是否同时覆盖图像和模型、资产单独声明及署名要求后，再由有权审核的人填写字段并明确批准。`allow_training` 必须是布尔值 `true`，不能写字符串。审核人、许可标识、归属、审核说明和非空 UTF-8 许可证据缺一不可。工具只检查记录完备性，不能替你验证授权真实性或判断法律权利。

`evidence` 是 JAR/ZIP 内部或资源目录内部的相对文件路径；来源 `path` 若为相对路径，则相对于清单所在目录。`sha256` 可选：压缩包用整个文件哈希，目录用工具报告的 `asset_tree_sha256`，可据此固定后续导入输入。来源目录必须稳定，不要在导入期间修改。

父模型和贴图只要有一个来自未经批准的来源，整条样本就不能进入训练。许可与审核记录属于人工声明，不因文件带有 MIT 字样而自动批准。

## 构建、校验与导出

```bash
sic dataset build --manifest /sdcard/StarItem-Linux/sources.json \
  --out /sdcard/StarItem-Linux/joint-dataset --size 16 \
  --validation-fraction 0.2 --seed 0 --json

sic dataset verify --dataset /sdcard/StarItem-Linux/joint-dataset --json

sic dataset export --dataset /sdcard/StarItem-Linux/joint-dataset \
  --record example/example:item/widget \
  --out /sdcard/StarItem-Linux/exported-widget --json
```

`--record` 必须使用 `index.jsonl` 的完整 id，即 `来源id/命名空间:模型路径`。示例 id 不是保证存在的资产。所有输出目录必须不存在；不允许覆盖旧数据集、把输出写回来源目录或在数据集内部导出。

导出结果只是可编辑的 `assets/` 树、`licenses/`、`NOTICE.json` 和校验清单，不是可安装的 Mod，也不冒充有 `pack.mcmeta` 的可导入资源包。内建原版父模型仍由目标运行环境提供。

## 输出结构

```text
joint-dataset/
  summary.json               统计、限制、训练/验证是否为空的告警
  sources.json               来源、资产树哈希、批准状态、许可说明
  index.jsonl                全部获准记录，包括重复来源的可追溯别名
  train.jsonl                仅非重复、可训练记录
  validation.jsonl           仅非重复、留出记录
  quarantine.jsonl           被拒绝的模型及明确原因
  unpaired-textures.jsonl    未关联到获准模型的 PNG 清单（不复制进训练）
  models/<sha256>.json       原始 JSON，不擅自重写作者内容
  textures/<sha256>.png      原始 PNG，不重采样
  licenses/<source-id>.txt   原始许可证据
  checksums.json             文件清单与完整性哈希（不是数字签名）
```

每条获准记录保留 `parts`、`resolved_model`、`textures`、`model_files`、`dependencies`、`families`、`captions`、`group`、`split`、`dedup_key` 与 `duplicate_of`。贴图中的全透明像素 RGB 会在计算去重哈希时归零，但原始文件不改。

同来源组、同父模型家族、共享相同规范化像素的记录会组成连通分组，整个分组只进一个 split。同一 Mod 的不同版本应显式使用相同 `group`。这比逐图随机切分保守；多个 Mod 共用基础贴图时可能合并成很大组。若验证集为空，应补充独立来源而不是关闭防泄漏。

重复模型/图像仍保留在总索引供追溯，但 `train.jsonl` 和 `validation.jsonl` 每个规范化几何/贴图组合只保留一条。当前不会自动合并重复样本的不同语言名称，别名可以从总索引补查。

## 边界与资源限制

压缩包不解压到磁盘，不加载脚本。拒绝绝对路径、`..`、反斜杠、重复 ZIP 成员、符号链接、加密资源和高压缩比大成员。单成员上限 16 MiB、单来源所选资源总计 512 MiB、单 JSON 上限 1 MiB、最多 100000 个来源目录项/ZIP 成员、最多 30000 个模型。输出模型/贴图字节上限 512 MiB，模型 JSON 缓存最多 128 项。大量来源应分批构建，不能假定手机能一次处理无限多素材。

构建使用临时目录，全部校验后才提交最终目录；失败不会留下貌似成功的数据集。校验会检查文件清单、字节哈希、许可证据、重复引用和分组泄漏。它不是防恶意伪造的签名系统，不会证明手写的来源声明是真实授权。

目前尚未提供将此 JSONL 联合语料直接输入新生成网络的训练器；不要把它直接替换成旧试训的 `pairs.npz`。几何生成、部件语义标注、可视化编辑器和模型生成训练仍是后续工作。