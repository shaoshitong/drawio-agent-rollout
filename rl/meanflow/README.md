# MeanFlow V3.1 与 A14

本目录保存 A14 的同步训练实现和对应的 V3.1 评分器。机器配置、模型后端、数据、密钥和运行回执由部署方提供。可以独立打开台账和测试评分器。完整训练需要与父存档相容的模型、优化器、分词器和首次采样记录。

## 看实验结果

下载 [index.html](index.html) 后用浏览器直接打开。页面自带汇总数据，可切换实验、选择横轴和评分版本、比较曲线并导出 CSV。它是离线快照，A14 收录到第 22 步。

- 33 组实验共 1,443 条主线更新，另存 21 条续训前记录。固定评测有 95 批主线记录，另列 2 批旧记录或复测。
- 训练曲线的同题方差先在每题的多条回答上计算总体方差，再对题目取平均。比较不同批量时可按累计题数对齐。
- 不同奖励版本的绝对分数不能直接比较。优先选相同题目、相同评分版本的固定评测。缺失数据留空。页面仅包含汇总指标和实验参数。

## 看代码

| 环节 | 实现 |
| --- | --- |
| 单次 XML 回答与截图 | [提示和格式](meanflow_markup63.py)、[坐标裁剪](../../drawio/compiler/meanflow_crop.py)、[图片对应关系](../../drawio/compare/meanflow_picture.py) |
| 编译与评分 | [运行说明](meanflow_score.md)、[可见层与几何评分](meanflow_score.py)、[组内分配和 token 对齐](meanflow_adapter.py)、[训练桥接](meanflow_d5_online.py) |
| 长度与目标函数 | [分段成本](meanflow_pdd_reference.py)、[轨迹权重](meanflow_component.py)、[重要性权重与梯度](meanflow_objective_v59.py) |
| 32 卡同步更新 | [训练主循环](meanflow_train_v76.py)、[阶段交接](meanflow_phase_v76.py)、[采样](meanflow_collect_v76.py)、[常驻引擎](meanflow_resident/README.md) |
| 存档 | [父优化器重分片](meanflow_pdd_v49_partition.py)、[逐步存档与保留策略](meanflow_commit_v76.py) |

文件名后缀保留了各模块的实现版本。每项功能只保留训练链路所用的实现。共享的编译、匹配与渲染代码来自本仓库。V3.1 需要旧评分路径提供诊断信息，最终训练向量由 `meanflow_d5_online.apply` 写入。仅观察旧字段 `global_reward` 不能还原每个 token 的更新。

## 复核逻辑

使用 Python 3.11 以上版本，保留断言。从仓库根目录执行，先阅读[离线编译与评分检查](meanflow_score.md)。评分器需要项目的 `compare` 依赖、本地 Chromium 和符合校验的官方编辑器资源。训练逻辑检查另外使用 PyTorch、Transformers、Requests 和 Safetensors。

```sh
export PYTHONPATH="$PWD:$PWD/rl/meanflow"
CUDA_VISIBLE_DEVICES="" python -B -m unittest -v meanflow_training_check
```

这套 CPU 检查覆盖原始批量的 1,280 个槽位、160 次梯度累积对应的调度、长度预算、种子序列对应的游标、学习率、元数据保护和回环通信边界。测试使用构造输入。它不加载训练权重，无法证明某个推理引擎或 GPU 部署可用。

## A14 实验定义

| 项目 | 取值 |
| --- | --- |
| 起点 | B12 第 20 步，保留 FP32 Adam 主权重、矩和累计 960 题的游标 |
| 第 21 步 | 复用同一策略已校验的两份采样，每份 640 条。丢弃旧批量的预取队列 |
| 后续步骤 | 每次更新后将同一份策略传给 8 个 TP4 引擎，四机各采 64 题，逐题保留 5 条回答 |
| 训练 | 4 机各 8 卡，EP4 × DP8，每次更新 256 题，1,280 条回答，160 次累积 |
| 采样与学习率 | 温度 1.0，top-p 0.95，KL 系数 0，学习率 1e-6，重要性比率裁剪到 [0.8, 1.2] |
| 训练长度 | 98,304 个 token，含展开后的输入与系统补入的 token。固定评测最多生成 131,072 个 token，开启思考与两段循环检测 |
| 训练信号 | 局部权重 0.6，语法修正 0.75，覆盖修正 0，思考段权重 0.2，超预算思考线性斜率 0.75，逐轨迹归一化 |
| 存档 | 每次更新先写本地盘，异步提交共享存储。确认完整发布和逐分片校验后仅保留最近 5 份本次运行的存档 |

这些参数对应一次具体实验。代码从上述边界导入 12 份父优化器分片，并将其重分为 32 份。它没有通用的任意存档续训入口。

## 部署接口

只在自有的可信部署上运行。沿用评分说明中的仓库外 JSON 和 `MEANFLOW_CONFIG`，所有相对路径均以配置文件所在目录为基准。每台机器使用相同的逻辑目录布局和同一版源码。用 `score.python` 指定独立的 CPU 渲染环境。`runtime` 是该节点的可写本地运行目录。不要在源码目录存放运行产物。

`train` 对象需要以下字段。部署方应从已验证的发布记录独立取得摘要。不得对不可信文件现场计算摘要后直接信任。

| 字段 | 约定 |
| --- | --- |
| `run`、`parent`、`original`、`base_label` | 新运行、B12、首次采样运行和基座标签。前三者使用不同的 `meanflow_` 名称 |
| `workers`、`ports` | 四个按节点编号排序的主机名，两个按引擎顺序排列的本机回环端口 |
| `runtime_mount`、`archive_mount`、`archive_root`、`logs_root` | 本地和共享挂载点，存档根与共享日志根。新运行使用独立子目录 |
| `baseline`、`resume`、`parent_archive`、`parent_logs` | 基座目录、已校验的本地父存档、同一步独立共享副本、含父运行 ready 和 handoff 的目录 |
| `original_rollout`、`pending_header` | 首次采样的两个 half 文件及回执所在目录，父队列去掉 payload 的头部对象 |
| `actor_python`、`engine_python`、`resident_state`、`watch_script`、`auth_file` | 训练与引擎解释器、引擎本地状态目录、已有守护进程的脚本、独立密钥文件 |
| `model` | 本地可信后端的 `module` 及其 `indexer`、`attention`、`gated_residual`、`embedding_layer`、`norm` 类名。后端必须满足 [查询分块](meanflow_query_v11.py) 使用的接口 |
| `lengths_sha256` | 从已校验的金标与原分词器生成的长度表摘要 |
| `pins` | 以下各组小写 SHA-256 字符串 |

- 父运行使用 `parent_hand`、`parent_ready`、`parent_release`、`parent_signature`、`parent_policy`、`parent_manifest`、`parent_queue`、`parent_images`、`parent_critic`、`parent_graph`。
- 模型与数据使用 `baseline`、`backend`、`processor`、`pair_archive`、`images`、`first_0`、`first_1`。图片序列的校验顺序见 [load_data](meanflow_runtime.py)。旧清单中的绝对路径仅作一致性检查，读取图片时从配置的根目录按题号定位。
- 进程与传输使用 `entry_command`、`watch_command`、`hold_command`、`watch_script`、`resident`、`gate`。三个命令摘要针对各自进程的原始 cmdline 字节。`resident` 的计算见 [resident_digest](meanflow_runtime.py)。
- 四个重分片清单使用 `partition_0` 至 `partition_3`。

部署系统提供已运行的常驻引擎和真实探测回执。按[常驻推理说明](meanflow_resident/README.md)检查外部引擎，配置 `resident.source_sha256`。每台的两个 TP4 进程需满足 [check_job](meanflow_motor_v76.py) 的设备和启动参数约束。首次门控记录保存在新运行本地目录的 `meanflow_first/meanflow_gate.json`。它绑定四机进程身份、两路引擎、权重校验、释放显存后的采样结果和首次回答回执。门控证据由部署系统生成，仓库不代造这些记录。

### 按顺序核验

1. 先在所有机器运行评分器的 `prepare` 并核对摘要。准备 5,344 份配对数据和 32 道固定题。配对目录还需有 `meanflow_proof.json`，其中 `sha256` 对应 `pair_archive`。在每台机器执行 `python -B -m meanflow_runtime lengths`，核验后填入 `train.lengths_sha256`，再执行 `python -B -m meanflow_runtime verify`。
2. 在各机使用下面的 CPU 命令检查并生成当前节点所需的 8 份优化器分片。`PARENT_STEP` 是已校验的本地父存档目录，`NODE` 为 0 至 3。核对四份输出清单，填好各自摘要。
3. 确保启动环境中 `MASTER_ADDR`、`MASTER_PORT` 与可见的 8 张本机设备正确。用 `python -B -m meanflow_prepare handoff` 生成共享的交接文件，审核后把输出值设置为 `MEANFLOW_HANDOFF_SHA`。四机分别执行 `python -B -m meanflow_prepare check --node "$NODE"`。
4. 通过检查后，由部署系统在各节点执行 `python -B -m meanflow_prepare start --node "$NODE"`。核对 `ready.json` 的完整模型与优化器自检结果后，由操作者原子发布 `meanflow_go`。它必须包含一致的 `run`、`step`、`signature`、`version` 和 `action`，起始值为第 20 步、当前运行名加 `-20` 和 `start`。后续采样和训练在同一批 GPU 上自动交替。

```sh
CUDA_VISIBLE_DEVICES="" python -B -m meanflow_pdd_v49_partition --source "$PARENT_STEP" --check-only
CUDA_VISIBLE_DEVICES="" python -B -m meanflow_pdd_v49_partition --source "$PARENT_STEP" --node "$NODE"
```

校验依赖已有模型后端与真实回执。仓库内提供评分与 CPU 回归测试，公开配置适配版尚未重新执行 32 卡训练。
