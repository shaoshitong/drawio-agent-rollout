# Draw.io Image-to-IR RL (`rl/`)

本目录包含面向 **PNG 图像 → 可编辑 Draw.io JSONL IR** 的端到端强化学习训练实现（**v7.1 Conditional GDPO**），基于 `AReaL`（FSDP2 Actor + SGLang 多模态流式 Rollout + Ray 分布式调度）与仓库内置 `drawio.compiler` 编译器构建。

相比离线 SFT，本 RL 框架直接以 **Draw.io 编译器规范化后的图结构匹配质量** 为在线奖励，结合 **条件分组归一化（Conditional GDPO）**、**80% IR / 20% `<think>` 精确段权重分配**、**IR 逐行细粒度 Token 级奖励** 和 **两段式流式循环早停**，实现稳定的长上下文（64K）强化学习参数更新。

---

## MeanFlow XML 训练

[A14 训练与恢复](meanflow/README.md) · [V3.1 评分和测试](meanflow/meanflow_score.md) · [离线实验台账](meanflow/index.html)

## 编译器评分 V1

在仓库根目录使用 Python 3.11 及以上版本。离线评分只依赖 NumPy 和本仓库编译器。回放不请求推理服务。单元测试还需要 pytest。

```bash
python -m pytest -q test
python -m rl.meanflow_release
python -m rl.meanflow_judge --version V1 < meanflow_saved.jsonl
python -m rl.meanflow_judge --version V0 < meanflow_saved.jsonl
```

每行输入提供 `episode_id`、`canvas`（宽、高）、`gold_ir_text`、`stop_reason` 和 `completions`（含原始 `</think>` 及 XML）。只保存回答的归档可改传 `answer` 和 `has_think_close`，输出会标记 `answer_only=true`，此时无法重建原思考奖励。输出包含本次复算的 `critic_reward`，截断预算成本仍由训练管线计算。

- 训练配对使用金标 XML 的 SHA-256 作为 `gold_ir_text`。用 `--pairs-root` 或 `MEANFLOW_PAIRS_ROOT` 指向配对目录，按 `<episode_id>/meanflow.xml` 取文件并验证哈希。图匹配沿用原有对齐。尺寸按可见节点旋转后的范围估算缩放，排除连线子标签，平移不改尺寸。缺少导出变换时无法精确还原任意裁切或上采样。
- 固定评测使用无损金标 JSONL 字符串。按 IR → XML → IR 复编，校验一致性。金标与预测使用给定画布，样式保持原单位。直接给 `graph_critic.evaluate_canonical_graphs` 传已编译图也可按版本打分。
- 现有训练入口使用 JSONL。新增的 `meanflow_judge.judge` 接受 J 组 XML 轨迹字段，`run` 只离线复算。切换外部训练器时应单独建立新运行和签名，沿用其原有检查点校验、归一化、失败成本和 token 权重。仓库中的张量版 GDPO 与 J 组的分组方差门限不同。

### 计分规则

仅金标可见文字、描边和箭头决定尺寸项。有效值由 [32.6.1 样式表](https://github.com/jgraph/drawio/blob/v32.6.1/src/main/webapp/styles/default.xml)、样式顺序和继承关系决定。普通连接线按 mxConnector 的 marker 尺寸比较，`flexArrow` 按 mxArrowConnector 的尺寸换算。头部尺寸和线宽分别计分。泳道标题、顶点箭头和固定形状箭头不计连接线端头尺寸。

只有 `html=1` 才解释标签。支持内联 `font-size` 的 px、pt、pc、in、cm、mm、em、rem、百分比和常用 HTML 字号。多字号按对应金标非空白字符加权，单字号按对象比较。解析器不渲染页面，动态 CSS、外部样式和自定义形状存在覆盖限制。文字相似度仍使用原来的归一化逻辑。

对正有限的金标尺寸 t 和预测尺寸 p，尺寸分为 `1 / (1 + (2 * abs(p - t) / t) ** 2)`。缺省属性先解析默认值。预测缺失、无效数值或不可解释的金标尺寸均保留分母并得零。适用尺寸等权平均，与非尺寸项各占一半。仅一组适用时用该组。节点和连线的样式权重仍为 0.25、0.20。严格正确数由对象总分是否达到 0.85 决定，可以随样式分改变。

`style_score` 是匹配对象均分，`coverage` 是匹配数除以目标数，`r_style` 为两者乘积。四类诊断前缀为 `size_font_`、`size_border_`、`size_line_`、`size_arrow_`。每个字号对象或每个箭头端各计一次。字段包括适用数、双方缺省数、金标未解析数与原因、预测缺失或无效数、相似度及有效值相对误差。解读均值时同时查看 `count` 和 `error_count`。没有观测值时相应均值写 0。

### 版本隔离

默认 V1。旧阈值回放指定 V0。两者在当前代码下各有独立的 `reward_signature`，由模块哈希、编译器版本和奖励版本计算。训练入口打印清单并将预期签名传到评分端，默认试验名已独立。历史运行的原始签名仍须用原始清单验证。完整旧仓库见 [V0](https://github.com/shaoshitong/drawio-agent-rollout/tree/V0)。不同评分版本的分值不能直接用来判断模型质量变化。

## 目录结构

```text
rl/
├── README.md                  # 本说明文档
├── __init__.py
├── train.py                   # AReaL PPOTrainer 入口，挂接 GDPO advantage 与验证合同
├── gdpo.py                    # v7.1 Conditional GDPO + 动态失败下限 + 80/20 段权重分配
├── workflow.py                # SGLang 流式 Rollout、两段式循环早停、Token 级奖励回填
├── meanflow_judge.py          # 直接 XML 评分与离线复算
├── meanflow_reward.py         # 连续尺寸分与诊断
├── meanflow_release.py        # 评分版本及模块校验
├── critic.py                  # 编译器评分封装（缓存 Gold 图、覆盖率门控 5 维标量）
├── graph_critic.py            # 规范化 IR 编译、纯 NumPy Hungarian 二分图匹配、O(T) Token-行映射
├── dataset.py                 # 复杂度课程排序 + LPT 窗口负载均衡 + 相对路径解析
└── configs/
    └── gdpo_v71_64k.yaml      # 3 节点 12 GPU（4 Rollout + 8 FSDP2）可移植配置模板
```

---

## Hugging Face 数据来源（无本地硬编码路径）

所有训练、验证、金标及 SFT 冷启动数据均托管于 Hugging Face 私有数据集仓库，**代码中不包含任何本地或集群绝对路径**：

| 用途 | Hugging Face 仓库 | 对应路径 / 目录 | 规模与说明 |
|---|---|---|---|
| **主 Img→IR 合并语料（SFT & RL）** | [`sst12345/meanflow-32ba4b-backup-20261201`](https://huggingface.co/datasets/sst12345/meanflow-32ba4b-backup-20261201) | `meanflow_32ba4b_ir_merged_20261202/` | `104,557` 条图像-IR 样本（`base=70,000`, `paired=9,561`, `submission=12,800`, `submission_zbw=12,196`），含 `sft.jsonl`、`episodes.jsonl`、`dataset.json` 与分片压缩包 |
| **金标配对数据（Gold Pairs）** | [`sst12345/meanflow-32ba4b-backup-20261201`](https://huggingface.co/datasets/sst12345/meanflow-32ba4b-backup-20261201) | `meanflow_32ba4b_data/meanflow_32ba4b_gold_20261120/` | `5,344` 对参考图 + 可编辑金标 draw.io XML（`meanflow_32ba4b_gold_pairs.tar.zst`） |
| **质量分级与课程子集（Scored）** | [`sst12345/meanflow-32ba4b-backup-20261201`](https://huggingface.co/datasets/sst12345/meanflow-32ba4b-backup-20261201) | `meanflow_32ba4b_data/meanflow_32ba4b_scored_20261125/` | `7,856` 对评分样本（`6,507` 严格配对），附 `curriculum/data_source.json` |
| **冻结评测集（Eval）** | [`sst12345/meanflow-32ba4b-backup-20261201`](https://huggingface.co/datasets/sst12345/meanflow-32ba4b-backup-20261201) | `meanflow_32ba4b_data/meanflow_32ba4b_eval_20261125/` | `50` 张标准评测参考图（`meanflow_32ba4b_eval_rollouts.tar.gz`） |
| **补充提交分片（Submissions）** | [`sst12345/meanflow-32ba4b-submissions`](https://huggingface.co/datasets/sst12345/meanflow-32ba4b-submissions) | `submissions/` | 原始 PNG、IR payload、编译回执与 reasoning 补充包 |
| **金标与教师轨迹归档** | [`sst12345/png-to-editable-drawio-20261120`](https://huggingface.co/datasets/sst12345/png-to-editable-drawio-20261120) | `data/gold-pairs/`, `sft/checkpoints/` | 原始金标配对与早期 SFT 权重归档 |

### 下载与准备本地工作目录

```bash
# 1. 登录 Hugging Face（需具备私有仓库访问权限）
huggingface-cli login

# 2. 下载主 Img->IR 索引及所需数据分片到任意工作目录（例如 ./data）
export RL_DATA_ROOT="$(pwd)/data"
huggingface-cli download sst12345/meanflow-32ba4b-backup-20261201 \
  --repo-type dataset \
  --include "meanflow_32ba4b_ir_merged_20261202/*" \
  --local-dir "$RL_DATA_ROOT"

# 按 meanflow_32ba4b_ir_merged_20261202/dataset.json 中的 archives 清单下载并解压 episodes/ 目录
# 解压后保持相对路径 episodes/... 位于 $RL_DATA_ROOT 下
```

`rl/dataset.py` 接受 JSONL 中每行包含：
- `episode_id`（或 `id`）
- `prompt_text`
- `image_path`（支持相对路径，自动基于 `RL_DATA_ROOT` 或 JSONL 所在目录解析）
- `gold_xml_path`（可选，相对路径同样自动解析）或 `ir_text`（可直接编译为 Gold 图）
- `canvas`（`[width, height]` 或 `{"width": ..., "height": ...}`）、`num_nodes`、`num_edges`

---

## 核心算法设计（v7.1 Conditional GDPO）

### 1. 编译器规范化图匹配评分（`graph_critic.py` & `critic.py`）
- 候选 JSONL IR 经 `drawio.compiler.compiler.compile_ir_jsonl(..., emit_jsonl=False)` 规范化为 `CanonicalGraph`；
- 与预编译的 Gold 图通过**纯 NumPy 精确 Hungarian 二分图匹配**对齐对象，并经 `compiled.source_map` 映射回原始 JSONL 行；
- 输出 5 个正交维度的标量得分（未通过编译或触发循环早停则全部置 `0.0`）：
  - `r_compile`：是否编译通过且可编辑（`0/1`）
  - `r_recall`：节点与边的综合召回/精度（`recall_score`）
  - `r_box`：`box_score * coverage`（几何边界对齐，乘以覆盖率防少画刷高分）
  - `r_style`：`style_score * coverage`（颜色/线条/形状样式对齐）
  - `r_label`：`label_score * coverage`（归一化文本标签匹配）

### 2. 条件分组归一化 + 动态失败下限（`gdpo.py`）
对每个 Prompt 的 `G = 8` 条采样轨迹分组计算优势值：
- **5 维权重**：`GDPO_WEIGHTS = (2.0, 1.4, 1.0, 0.8, 0.6)`，对应 `(r_compile, r_recall, r_box, r_style, r_label)`；
- **编译维度（`r_compile`）**：全组 8 条一起做零均值单位方差 z-score；
- **质量子维度（`r_recall / r_box / r_style / r_label`）**：仅在**编译通过子集（`compiled`）**内做条件 z-score（防止未编译的大量 `0` 值扭曲均值与方差），对未编译轨迹赋予**动态失败下限** `a_c.min() - 0.5`（而非固定 `0` 或 `-1`），彻底消除“编译通过但低分轨迹反而比未编译失败轨迹优势更低”的倒挂现象；
- 加权求和后再做一次组内标准化并裁剪至 `[-6.0, +6.0]`。

### 3. 精确 80% IR / 20% `<think>` 段梯度权重（`gdpo.py` & `workflow.py`）
长思考链路中 `<think>` token 数往往远多于最终 JSONL IR token 数；若按 token 等权，梯度会被 `<think>` 稀释。`v7.1` 通过逐轨迹动态缩放 `seg_adv_scale`：
- 令总 IR 梯度权重占整条序列的 **80%**，`<think>` 占 **20%**（IR 倍率上限 `IR_SCALE_CAP = 8.0`）；
- 通过 `token_rewards` 精确代数注入，使最终每个 token 的优势严格满足：
  \[
  A_{\text{final}}(t) = s_{\text{seg}}(t) \cdot \big(A_{\text{gdpo}} + r_{\text{local}}(t)\big)
  \]
- 同步叠加 **IR 逐行细粒度局部奖励**（`r_local`：正确匹配行正向奖励、多余/错配行轻微负反馈，不附带额外尾部 `missing_ratio` 惩罚）。

### 4. 两段式流式循环早停（`workflow.py`）
使用 SGLang 流式生成（`max_new_tokens=60000`, `context_length=65536`），实时监控并中止退化循环，避免浪费 Rollout 算力：
1. **思考段（`<think>` 内）**：长行（≥24 字符）重复达到 5 次，或滑动 64 字符窗口高度重复，立即中止；
2. **回答段（IR JSONL）**：检测单行超长（≥2400 字符）、连续同构签名模板重复（`repeat_sig_loop`）或自增 ID/坐标连续越界漂移（`coord_drift_oob`）时立即中止，标记 `stop_reason="abort"` 并给予明确负向反馈。

---

## 启动与恢复训练

### 环境依赖
- Python 3.12 + PyTorch（FSDP2）
- `AReaL`（`PPOTrainer`、`areal.infra.rpc.rpc_server`）
- `SGLang`（启用多模态与 FA3 attention）
- `Ray` 集群（默认配置为 3 节点 × 4 GPU = 12 GPU：4 卡 SGLang Rollout + 8 卡 FSDP2 Actor）
- 本仓库可编辑安装：`pip install -e '.[compare,data]'`

### 启动命令

```bash
export RL_WORKDIR="./runs"
export RL_MODEL_PATH="/path/to/your-sft-checkpoint"      # 由 Img->IR SFT 产出的初始权重
export RL_TRAIN_JSONL="$RL_DATA_ROOT/train_aligned.jsonl"
export RL_VAL_JSONL="$RL_DATA_ROOT/val_eval32.jsonl"
export RL_CODE_DIR="$(pwd)/rl"
export DRAWIO_REPO="$(pwd)"
export RL_PYTHON="$(which python)"

# 在 Ray Head 节点启动（recover.mode=auto 支持断点自动续训，完整保留优化器与 Cosine LR 状态）
python rl/train.py --config rl/configs/gdpo_v71_64k.yaml
```

可通过命令行覆盖任意配置项，例如调整节点数、学习率或训练步数：
```bash
python rl/train.py --config rl/configs/gdpo_v71_64k.yaml \
  cluster.n_nodes=1 cluster.n_gpus_per_node=8 \
  rollout.backend="sglang:d2p1t1" actor.backend="fsdp:d6p1t1" \
  total_train_steps=100
```

---

## 已验证训练与评测表现

在 3 节点 12 GPU 64K 上下文配置下，从 Img→IR SFT checkpoint 启动后：

- **验证集 `val_eval32`（Step 15 → Step 30）**：
  - 编译通过率 / 正常 EOS 率（`r_compile` / `stop_eos`）：`46.88% → 56.25%`（**`+9.38%`**，截断率 `0.0%`）
  - 循环早停率（`loop_aborted`）：`53.12% → 43.75%`（**`-9.38%`**）
  - 综合奖励（`global_reward`）：`-0.5784 → -0.4116`（**`+0.1668`**）
  - 结构维度全面提升：`r_box 0.2841 → 0.3345`、`r_style 0.2255 → 0.2767`、`r_label 0.3029 → 0.3431`、`r_recall 0.2637 → 0.2920`
- **v7.1 升级后断点续训验收（Step 30 → Step 31+）**：
  - 完整恢复优化器与 Cosine LR（`lr = 9.99e-7`，无重新 warmup）；
  - 全批 8/8 触发 `[V7.1-GDPO] seg80_20`，`grad_norm = 0.378` 稳定更新无 NaN/OOM。
