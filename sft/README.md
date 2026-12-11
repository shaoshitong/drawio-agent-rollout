# Draw.io SFT 数据采集、导出与监督微调（`sft/`）

本目录提供教师轨迹采集、去重归档、逐决策导出与上下文完整性核验工具，并对应 Hugging Face 上已发布的两套 SFT 数据与权重资产。

---

## 代码结构

```text
sft/
├── README.md          # 本说明文档
├── one_rollout.py     # 单图教师采集入口（显式 --runtime 与环境变量 API key）
├── episode.py         # 单 episode 完整请求/回复与渲染生命周期记录
├── gateway.py         # 教师推理网关适配
├── interruption.py    # 中断回复与未知工具结果隔离标注
├── store.py           # 去重无损请求/回复及图片对象归档（SQLite ledger）
├── export_sft.py      # 将 Generator 决策展开为 prompt + completion + images + tools
├── audit_completed.py # 已完成 episode 完整性审计
└── verify.py          # 按目标 Qwen processor 核验图片占位、thinking、BPE 边界与上下文长度
```

---

## Hugging Face SFT 数据源与权重（无本地绝对路径）

目前已有两条已完成数据构建与训练验证的 SFT 路线，所有数据与 checkpoint 均发布于 Hugging Face 私有仓库：

### 路线 A：Causal CoT 教师轨迹逐决策 SFT（Agentic Multi-Turn）
- **HF 仓库**：[`sst12345/png-to-editable-drawio-20261120`](https://huggingface.co/datasets/sst12345/png-to-editable-drawio-20261120)
- **数据目录**：`sft/causal-cot-v2-20261123/`
  - 规模：`200` 条完整任务轨迹，共 `21,103` 条决策样本（`train 17,839` / `validation 3,264`）
  - 关键文件：`curriculum-final.jsonl`、`rewrites-merged.jsonl`、`rewrites.tar.zst`、`train-config.json`、`source-dependencies.json`、`rewrite-audit.json`
  - 源数据依赖：同仓库 `data/audited-teacher-111.tar.zst`、`data/audited-teacher-part02-78.tar.zst`、`data/audited-teacher-part03-10.tar.zst`、`data/audited-teacher-part04-1.tar.zst`
  - 已验证全参 SFT 配置（见 `train-config.json`）：
    - `max_seq_length = 32768`（实际最大 `32,616`），保留当前因果压缩思考，移除历史 thinking
    - `thinking_loss_weight = 0.7`，代码/工具参数/最终回答权重 `1.0`
    - `lr = 5e-6`，`vision_lr_ratio = 0.2`，8 阶段难度课程采样
- **已发布 SFT 权重**：
  - 全参 SFT 推理权重：`sft/checkpoints/full-step45-inference-20261121.tar.zst`
  - Qwen3.5-9B 轨迹 LoRA 权重：`checkpoints/qwen35-9b-trajectory-lora-step35.tar.gz`

### 路线 B：Direct Image→IR SFT（`rl/` 冷启动基座）
- **HF 仓库**：[`sst12345/meanflow-32ba4b-backup-20261201`](https://huggingface.co/datasets/sst12345/meanflow-32ba4b-backup-20261201)
- **核心合并数据目录**：`meanflow_32ba4b_ir_merged_20261202/`
  - 规模：`104,557` 张图像与对应可编辑 Draw.io JSONL IR（`sft.jsonl`, `episodes.jsonl`, `dataset.json`, `shards/`）
  - 分区构成：`base = 70,000`、`paired = 9,561`、`submission = 12,800`、`submission_zbw = 12,196`（含 `original_cot`、`reasoning_summary` 与无 CoT 样本标记）
- **配套 SFT / Replay 子集**（同仓库 `meanflow_32ba4b_data/`）：
  - `meanflow_32ba4b_sft_pairs_20261125/`：`9,561` 对 / `19,122` 条 SFT 行
  - `meanflow_32ba4b_replay_20261126/`：`75,140` 条回放数据（`15,140` 含 CoT + `60,000` 无 CoT，`7,127` 张图）
- **补充提交包**：[`sst12345/meanflow-32ba4b-submissions`](https://huggingface.co/datasets/sst12345/meanflow-32ba4b-submissions)（`submissions/`）
- 本路线训练出的 Img→IR SFT checkpoint 直接作为 [`rl/`](../rl/README.md) 阶段 Conditional GDPO 强化学习的初始 Actor 权重。

---

## 数据下载示例

```bash
huggingface-cli login

# 路线 A：下载 Causal CoT SFT 清单与依赖
huggingface-cli download sst12345/png-to-editable-drawio-20261120 \
  --repo-type dataset \
  --include "sft/causal-cot-v2-20261123/*" \
  --local-dir ./sft_data

# 路线 B：下载 Direct Image->IR 合并语料索引
huggingface-cli download sst12345/meanflow-32ba4b-backup-20261201 \
  --repo-type dataset \
  --include "meanflow_32ba4b_ir_merged_20261202/*" \
  --local-dir ./img2ir_data
```

下载后按各自目录内的 `README.txt` / `README.md` 与 `source-dependencies.json` / `dataset.json` 解压到统一根目录即可，无需修改样本内容或哈希。

---

## 教师轨迹采集与导出 CLI

```bash
# 1. 资源预检与单图教师采集
python sft/one_rollout.py --image ./input.png --runtime ./runtime --out ./new-run --check
python sft/one_rollout.py --image ./input.png --runtime ./runtime --out ./new-run

# 2. 导出逐决策索引 JSONL（需经 materialize() 解析 archive 构建训练样本）
python sft/export_sft.py --store ./archive --output ./decisions.jsonl

# 3. 使用目标模型 processor 核验上下文长度与 BPE 边界
python sft/verify.py --root ./collection \
  --qwen-processor Qwen/Qwen3.5-9B --output ./context-audit.json
```

> 注：Reviewer 回复与工具结果属于观察（observation），不计入监督目标；中断回复与未知工具结果由 `interruption.py` 单独标注，避免混入完整正样本。
