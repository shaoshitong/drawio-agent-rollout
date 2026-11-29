# Img→IR 30,000 条交接

总目标为 100,000 条去重后的 Img→IR SFT 数据。原执行端负责 70,000 条，本分支负责 30,000 条。本批固定分配 30,000 张已筛选和去重的 HKUST arXiv 原图，每个输入 PNG 最多派发一次。

## 权限和环境

- 使用 macOS 或 Linux、Python 3.12+ 和 Codex CLI。
- Codex CLI 使用执行者自己的 ChatGPT 登录额度。检查 `codex login status` 显示 `Logged in using ChatGPT`。若 CLI 未加入 PATH，可用 `IMG2IR_CODEX_BIN` 指定其绝对路径。
- 输入可从 Hugging Face 匿名下载。回传前用 `hf auth login` 登录有数据集写权限的账号。源码分支和 HF 数据集的访问权限各自独立。
- 工作目录建议预留 50 GB。下载的 TAR 总计约 17.34 GB，其余空间用于解包、生成和打包。

```bash
git clone --branch codex/img2ir-30k-handoff https://github.com/shaoshitong/drawio-agent-rollout.git
cd drawio-agent-rollout
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'huggingface_hub>=0.35,<3' Pillow
codex login
codex login status
```

## 下载和采集

从 HF 固定提交 `f4ab7c56c98ad5d354ed2e8950e3204cea0156d2` 下载。选取 `shard-00678.tar` 至 `shard-00911.tar` 的全部 29,952 张，再取 `shard-00912.tar` 内 `manifest.jsonl` 的前 48 条。共下载 235 个 TAR，生成队列恰好包含 30,000 张。[已核验的 Hugging Face 快照](https://huggingface.co/datasets/sst12345/png-to-editable-drawio-20261120/tree/f4ab7c56c98ad5d354ed2e8950e3204cea0156d2/hkust-arxiv-originals/paper-figures-full-scan-v1)

下载器逐归档校验字节数和 SHA-256，再校验入选 PNG 的 SHA-256、数量及唯一性。输入队列保留原图的 arXiv 链接和逐图许可证链接。

```bash
WORK_DIR="$HOME/img2ir-hkust-30k"
python handoff/img2ir-30k/run.py download --work "$WORK_DIR"
python handoff/img2ir-30k/run.py run --work "$WORK_DIR"
```

采集固定使用 `gpt-6.2-sol`、`medium`、12 路并行。每张图提交一个无工具的视觉请求，直接返回 IR。编译器逐条验证可编辑结构、画布和编译往返固定点。训练行只保存最终 IR，XML 由编译器在验收过程中生成。

中断后用同一个 `WORK_DIR` 重跑原命令。请保留 `generated/.ir-requests/` 派发账本、每例回执和输入快照，一张图的已缓存响应会被复用。已派发但缺回包的原图留在原账本中，进度从尚未派发的原图继续。如遇 Codex 用量限制，等额度恢复后用同一目录续跑。退出码 3 表示本轮未达到目标，`generated/accepted.jsonl` 给出当前验收清单。固定的 30,000 张全部处理后若仍有生成失败，请在交接时报告验收数和缺口。

## 打包和回传

```bash
python handoff/img2ir-30k/run.py pack --work "$WORK_DIR"
hf auth login
hf upload sst12345/png-to-editable-drawio-20261120 "$WORK_DIR/result" \
  img2ir-codex-30k/output --repo-type dataset --revision img2ir-codex-30k
```

打包器要求恰好 30,000 个唯一 PNG 哈希，并检查每条都是 Codex Sol medium 的单轮结果。上传目录包含 `catalog.json`、`episodes.jsonl`、`sft.jsonl`、`input-index.jsonl` 和 canonical IR 分片。`catalog.json` 记录固定的 HF 输入提交及目录，`input-index.jsonl` 为每张 PNG 记录归档名和归档内的完整成员路径。合并时用 PNG SHA-256 对照原执行端的 70,000 条，并核对两端合计 100,000 个唯一输入。
