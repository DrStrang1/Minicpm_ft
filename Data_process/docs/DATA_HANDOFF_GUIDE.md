# MiniCPM-o 4.5 Anchor + TAIL 数据准备与预处理交接说明

> **适用对象**：负责数据准备与预处理的同事  
> **核心原则**：对 AFS 原始数据目录（`$AFS_PREFIX`）**全程严格只读**，所有中间缓存与最终产出均写入自定义可写目录 `$WORK_DIR`。

---

## 一、一眼看懂全流程：哪几步是“数据预处理”？

整个链路分为三块：**做数据（预处理）→ 验数据（体检）→ 训模型（微调）**。  
如果本次交接只负责**纯数据预处理**，核心只需执行 **Step 1 + Step 2**（若下游也要训练发声模块 Talker，再顺手跑 **Step 4**）。

| 步骤 | 命令阶段 | 所属板块 | 通俗说明 |
| :--- | :--- | :---: | :--- |
| **Step 0** | `patch` | 微调框架 | 给 `minicpm_ft` 打补丁，使其支持每秒变长文本（TAIL）；**纯预处理无需关心** |
| **Step 1** | `align` | ✅ **核心预处理 ①** | 用 `MMS_FA` 给每段助手录音做“卡拉 OK 逐词打轴”，得到每个词的起止毫秒数 |
| **Step 2** | `build` | ✅ **核心预处理 ②** | **最核心步骤**：过滤无权限样本、修路径、截掉未说出口的词、按 1 秒格装入 TAIL 变长文字，生成 4 份 `.tail.jsonl` |
| **Step 3** | `verify` | 🔍 **预处理验收** | 逐条体检 Step 2 产出的 `.tail.jsonl`：核对变长分块、零答案泄漏、打断/附和标记、长度上限 |
| **Step 4** | `s3` | ✅ **音频预处理 ③** | 用 `s3tokenizer` 把助手 `.wav` 提前转成 25Hz S3 离散语音码缓存（仅 Stage 2 训练 Talker 需要） |
| **Step 5** | `check` | 微调框架 | 微调框架开训前安检；**纯预处理无需关心** |
| **Step 6** | `thinker` | 正式微调（大脑） | 训练 Thinker（`audio_proj + llm`），学习听音频、判断打断/附和、输出 TAIL 文本 |
| **Step 7** | `talker` | 正式微调（嘴巴） | 冻结 Thinker，训练 Talker（`tts_proj + tts_decoder`），把文字与隐状态转成 25Hz S3 语音码 |

---

## 二、AFS 原始数据源目录（全程只读，严禁修改/写入）

| 角色 | 环境变量 | 说明 |
| :--- | :--- | :--- |
| 原始标注目录 | `STAGE2_DIR` | 包含 Count 和 Step 各自的打断与附和 JSON 文件。 |
| Count 打断元信息 | `COUNT_META` | 指向 Count 的 `segment_clip_metainfo.jsonl`。 |
| Step 打断元信息 | `STEP_META` | 指向 Step 的 `segment_clip_metainfo.jsonl`。 |
| 原始音频挂载目录 | `AFS_PREFIX` | 当元信息中的路径相对于数据挂载点时，指定该挂载点。 |

### 关于 WAV 版本的重要说明

- 打断样本使用元信息中对应的真实截断版 WAV，音频与 `spoken_prefix` 对齐。
- 附和样本使用完整音频，预处理会跳过不可读的条目。

---

## 三、各步骤使用的 Data 目录总表（输入 → 输出）

假设个人可写工作目录为 **`$WORK_DIR`**（例如 `/your_writable_dir/anchor_tail_work`）：

| 步骤 | 读取的输入数据目录 | 生成的输出数据目录 | 所需硬件 |
| :--- | :--- | :--- | :--- |
| **Step 1** (`align`) | • AFS `STAGE2_DIR`（4 个原始 JSON）<br>• AFS `COUNT_META` + `STEP_META`<br>• AFS 上述 3 个目录下的**助手 WAV** | `$WORK_DIR/word_alignments/shard_*.jsonl`<br>（助手 WAV 词级毫秒时间戳缓存，支持断点续跑） | GPU（单卡/多卡均可，亦支持 CPU） |
| **Step 2** (`build`) | • AFS `STAGE2_DIR` + `COUNT_META` + `STEP_META`<br>• AFS 上述 3 个目录下的**用户 & 助手 WAV**（验权 + 读时长）<br>• `$WORK_DIR/word_alignments/shard_*.jsonl`<br>• `$MODEL_DIR`（仅读 Tokenizer） | **`$WORK_DIR/manifests/`**（核心交付物）：<br>• `anchor_count_interruption.tail.jsonl` (936)<br>• `anchor_step_interruption.tail.jsonl` (7,238)<br>• `anchor_count_backchannel.tail.jsonl` (30)<br>• `anchor_step_backchannel.tail.jsonl` (2,800)<br>• `build_stats.json` | 纯 CPU |
| **Step 3** (`verify`) | • `$WORK_DIR/manifests/*.tail.jsonl`<br>• `$MODEL_DIR`（仅读 Tokenizer）<br>• `$REPO_ROOT/minicpm_ft`（打补丁后的序列化器） | • `$WORK_DIR/validation_report.md`<br>• `$WORK_DIR/validation_report.json` | 纯 CPU |
| **Step 4** (`s3`) | • `$WORK_DIR/manifests/*.tail.jsonl`<br>• 清单指向的 AFS **助手 WAV** | **`$WORK_DIR/s3_cache/`**（含 `READY.json`）<br>（助手 WAV 的 25Hz S3 离散语音码缓存） | GPU（单卡/多卡均可） |
| **Step 5** (`check`) | • `$WORK_DIR/manifests/*.tail.jsonl`<br>• `$WORK_DIR/s3_cache/` | 无落盘（终端输出 PASS/FAIL） | 纯 CPU |
| **Step 6** (`thinker`) | • `$WORK_DIR/manifests/*.tail.jsonl`<br>• 清单指向的 AFS **用户 16kHz WAV**<br>• `$MODEL_DIR`（MiniCPM-o 4.5 权重）<br>*（不读助手 WAV，不用 `s3_cache`）* | `$WORK_DIR/outputs/thinker/` | GPU |
| **Step 7** (`talker`) | • `$WORK_DIR/manifests/*.tail.jsonl`<br>• 清单指向的 AFS **用户 16kHz WAV**<br>• **`$WORK_DIR/s3_cache/`**<br>• `$WORK_DIR/outputs/thinker/`（冻结） | `$WORK_DIR/outputs/talker/` | GPU |

> **存储提醒**：`*.tail.jsonl` 中仅记录 AFS 原始 WAV 的绝对路径，**不会复制原始音频**，占用磁盘很小；后续训练节点只需能只读挂载 `$AFS_PREFIX` 即可直接读取。

---

## 四、所需开源组件与外部权重缓存目录

所有依赖均**完全开源**，支持联网自动下载或提前拷贝权重离线加载：

| 环境变量 / 默认缓存目录 | 用到的步骤 | 开源组件 | 下载内容与体积 |
| :--- | :--- | :--- | :--- |
| `$TORCH_HOME`<br>（默认 `~/.cache/torch`） | Step 1 (`align`) | `torchaudio.pipelines.MMS_FA`<br>（Meta 开源语音强制对齐模型） | 首次运行自动下载约 **1.2 GB** 权重 |
| `$MODEL_DIR` | Step 2 / 3 / 6 / 7 | `openbmb/MiniCPM-o-4_5` | **仅做 Step 2 预处理只需里面几个 MB 的 `tokenizer*` 文件**（调试阶段可用 `--tokenizer-mode approx` 零下载） |
| `~/.cache/s3tokenizer`<br>（支持 `--download-root` 指定） | Step 4 (`s3`) | `s3tokenizer` / `minicpmo-utils[tts]`<br>（`speech_tokenizer_v2_25hz`） | 首次运行自动下载几百 MB 权重（仅训 Talker 需要） |

---

## 五、卡数配置说明（无需改代码）

- `step1_align_words.py` 本身默认**单卡**（`--device cuda:0 --num-shards 1 --shard-index 0`），也支持 `--device cpu`。
- `step2_build_tail_manifest.py` 和 `step3_verify_tail_manifest.py` 全程**纯 CPU**。
- 外层脚本 `run_all.sh` 默认 `NUM_GPUS=8`，可根据实际空闲卡数直接用环境变量覆盖：

```bash
# 例 1：单卡执行 Step 1 对齐
CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 WORK_DIR=/your/work_out ./scripts/run_all.sh align

# 例 2：指定 4 张空闲卡执行 Step 1 对齐
CUDA_VISIBLE_DEVICES=2,3,4,5 NUM_GPUS=4 WORK_DIR=/your/work_out ./scripts/run_all.sh align

# Step 2 构建 TAIL 清单（自动合并所有 shard_*.jsonl，纯 CPU）
MODEL_DIR=/path/to/MiniCPM-o-4_5 WORK_DIR=/your/work_out ./scripts/run_all.sh build
```

---

## 六、核心原理速查（TAIL 分块 & 两阶段训练 Data Flow）

### 1. TAIL 变长分块怎么处理？（一句话原理）
把第 $t$ 秒模型实际开口说出的词，装进第 $t$ 秒对应的 1 秒 chunk（不强制固定每格 $K$ 个词），并加两条保护：
1. **300ms 提前量（Look-ahead）**：满足 `abs_word_ms < (b + 1) * 1000 + 300` 的词提前装入第 `b` 格，让大脑比嘴巴快半拍；单格上限 18 token，超出自动顺延至下一格，空格子从邻格借词或压缩。
2. **打断轮次零泄漏**：仅对真正说出口的前半句 `spoken_prefix` 在 `[start_block, control_block - 1]` 分块；打断点 `control_block` 触发 `<|interrupt|>`，未说出口的台词绝不进入输入和 Loss。

### 2. Thinker vs. Talker 神经网络训练数据流

- **Stage 1：Thinker（大脑 + 耳朵）**
  - **输入**：用户完整 16kHz WAV（每秒 10 个音频特征向量）+ 自回归历史上下文。
  - **监督目标（Loss）**：每秒控制决策 token（`<|listen|>` / `<|speak|>` / `<|interrupt|>` / `<|chunk_eos|>` / `<|turn_eos|>`，权重 `1.5`）+ **TAIL 变长模型文字**（权重 `1.0`）。
  - **不负责**：完全不管 S3 speech token（`audio_loss = 0`）。

- **Stage 2：Talker（嘴巴 / 发声）**
  - **输入**：冻结的 Thinker 在每个 `<|speak|>` 格子里吐出的融合条件向量 $\text{Emb}_{\text{text}}(\text{TAIL文字}) + \text{L2Norm}(\text{tts\_proj}(h_{\text{Thinker}}))$ + `<audio_bos>` + 历史 S3 语音码嵌入。
  - **监督目标（Loss）**：Step 4 从助手 WAV 提出来的 **25Hz S3 speech token**（每秒约 25 个离散码，`audio_loss = 1.0`），完整轮次末尾预测 `<audio_eos>`（`6561`），被打断轮次末尾不预测 `<audio_eos>`。
  - **不负责**：完全不管文字和控制决策（`text_loss = 0`，`control_loss = 0`）。

---

## 七、交接交付物清单（给下游训练的最小集合）

完成纯数据预处理后，只需将以下目录移交（或提供只读访问权限）：
1. **`$WORK_DIR/manifests/`**（必需）：4 份 `.tail.jsonl` + `build_stats.json`
2. **`$WORK_DIR/s3_cache/`**（可选，若下游需微调 Stage 2 Talker 则必需）：25Hz S3 缓存 + `READY.json`
3. **`$WORK_DIR/validation_report.md`**（建议随附）：Step 3 体检报告，证明零报错、零答案泄漏
