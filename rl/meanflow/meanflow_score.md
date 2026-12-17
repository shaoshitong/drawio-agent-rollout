# MeanFlow V3.1 编译与评分

[评分器](meanflow_score.py)以金标 XML 在同一画布上的可见内容为目标。[适配器](meanflow_adapter.py)负责把分数对应回模型实际生成的 token。[在线接口](meanflow_d5_online.py)把结果交给训练进程，浏览器只在独立 CPU 进程中运行。

## 运行离线检查

使用 Python 3.11 或更高版本，在仓库根目录安装本项目的 `compare` 依赖。另备一个能运行 Chromium 的本地环境和与 [仓库渲染器](../../drawio/runtime/editor.py) 的 `WAR_SHA` 相符的官方编辑器归档。训练向量测试还需安装 PyTorch。禁用 Python 断言会导致预检失败。

把下面的配置保存到仓库外的 JSON 文件。将编辑器和浏览器文件名换成实际文件名。所有相对路径均相对于配置文件所在目录。这里的最小配置只用于检查，未包含训练数据。

```json
{
  "runtime": "meanflow_work",
  "score": {
    "war": "assets/draw.war",
    "chrome": "assets/chromium",
    "workers": 2
  }
}
```

将环境变量 `MEANFLOW_CONFIG` 指向这份文件。先核查本地源码、浏览器及归档来源，再执行下面的命令。

```sh
export PYTHONPATH="$PWD:$PWD/rl/meanflow"
export CUDA_VISIBLE_DEVICES=""
python -m meanflow_score_config prepare
```

将输出的 `source_sha256` 和 `browser_sha256` 合并到配置中的 `score` 对象，保留原有字段，再运行测试。

```sh
python -m unittest -v meanflow_score_check.CompilerTests meanflow_score_check.RenderTests
python -m unittest -v meanflow_score_check.ActorTests
```

测试即时构造图形，覆盖 XML 校验、整页截图拒绝、原生渲染、遮挡面积计权、多画与漏画、同题信用分配和系统 token 掩码。官方编辑器需要绑定临时本机回环端口，浏览器外部请求由仓库的离线运行时阻止。

`prepare` 在 `runtime` 下生成源码与浏览器的两份摘要清单。它记录当前字节，不能替代对依赖来源的审查。浏览器清单覆盖可执行文件、编辑器归档及归档旁提供的 `lib`、`fonts` 和 `fonts.conf`。可用 `score.browser_manifest` 指定另一个清单文件名。源码或浏览器改变后，使用独立运行目录重新生成并核对。请将配置、清单、缓存和输入输出留在仓库外。

## 单条评分

给定可信金标 XML、同尺寸输入 PNG 和待评 XML，可按下例直接检查整图分和逐项得分。调用时传入 XML 文本。此例假设金标与输入画布原点和比例一致。对需要缩放或平移的训练参考，使用 [target](meanflow_d5_gold.py) 的原生对齐逻辑。

```python
from meanflow_adapter import compile_target, evaluate
from meanflow_d5_gold import runtime
from meanflow_layers import frame
from PIL import Image

def score_answer(reference_xml, answer_xml, png):
    with Image.open(png) as image:
        size = image.size
    with runtime() as browser:
        reference = compile_target(browser, reference_xml, frame(*size))
        return evaluate(browser, reference, answer_xml, size, png, None, 0)
```

`None` 表示没有动作 token 的边界，仅做视觉评分。训练时由 `Window.push` 从原动作 ID 和分词器恢复 UTF-8 字节边界，保留系统注入部分和 EOS 的位置。不要事后重新分词。

## 在线接线

- `score.pairs_root` 指向训练数据根目录。`meanflow_pairs.jsonl` 含 5,344 条记录，每条提供 `episode_id`、`canvas`、`gold_sha` 和 `sha256`。对应子目录应含 `meanflow.xml` 和 `image.png`。两个摘要分别校验 XML 和 PNG。用 `score.train_sha256` 校验整份 JSONL 文件的原始字节。
- `score.fixed_file` 指向含 32 条记录的评测 JSONL，每条提供 `episode_id`、`canvas` 和 `ir_text`。用 `score.fixed_sha256` 校验原始字节。`score.fixed_images` 中每张 PNG 的文件名由题号加 `.png` 组成。
- `score.python` 可指定独立 CPU 解释器，默认沿用当前解释器。独立环境必须能加载同一份仓库代码和渲染依赖。`score.workers` 默认为 20。训练进程保留其 GPU 环境，只有 CPU 子进程清空设备列表。
- 训练在 rank 0 建立 `Window("train", rows)`。每步使用 256 题，每题 5 条回答。按原始槽号提交，完成后调用 `plan(records, window)`，再用 `apply(sample, record, scale)` 写入损失中的优势向量。评测使用 `Window("fixed", rows)` 及 `fixed(rows, items, window)`。

## 如何理解分数

1. 编译器限制编辑性、资源引用及截图范围。`image=crop(x,y,w,h)` 只从可信输入图片中裁剪。截图单元的几何属性另外指定粘贴位置。只贴整页或引用外部资源的回答会被拒绝。
2. 原生渲染区分每个对象的图形与文字，并检查各层重新合成后的图像。匹配只确定比较对象。位置、大小、颜色和细节分别占 30%、25%、25%、20%。漏掉的可见目标记零。
3. 每项金标权重与可见面积的平方根成正比，归一化后得到加权质量总和 `B`。多画成本之和为 `E`。已匹配预测按自身成本乘 `(1 - q)²` 累加为 `R`，其中 `q` 是单项质量。整图奖励为 `min(1, B / (1 + E + R))`。
4. 同题内对整图分做标准化。局部质量按同一个金标项跨合法回答标准化，合法漏画记零，非法回答不参与这一列的统计。局部系数为 0.6。标准差下限分别为 0.01 和混合后的 1。多余对象单独承担相对成本。
5. 编译失败的整图分为零。整组均失败时，仅对可核验的错误位置分配局部扣分。系统强制写入的 token 不参与更新。渲染器依赖缺失、运行时故障和无法对应到源码的评分会抛错，便于区分基础设施问题与回答错误。
