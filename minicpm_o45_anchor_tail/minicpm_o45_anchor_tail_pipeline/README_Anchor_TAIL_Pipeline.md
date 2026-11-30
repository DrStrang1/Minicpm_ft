# MiniCPM-o 4.5 Omni-Flow + TAIL 数据预处理与微调流水线说明

> **一句话目标**：严格按照 MiniCPM-o 4.5 原论文的 **Omni-Flow + TAIL（时间对齐变长交错）** 设计，基于开源的 `Omni-Interaction-Agent/minicpm_ft` 做最小化补丁，将 AFS 上的 `anchor_count` 和 `anchor_step` 数据集清洗、对齐并转换为可直接用于 **Stage 1（Thinker）+ Stage 2（Talker）** 纯音频后训练的标准数据集。

---

## 一、先用大白话看懂：我们要处理什么数据？

### 1. 这批数据在考模型什么能力？
两类核心任务，都在测全双工语音模型**“能不能边说边记住自己说到哪了”**（Anchor 能力）：
- **`anchor_count`（数数/按序背诵追踪）**：例如模型正在背 `"Monday, Tuesday, Wednesday, Thursday, Friday..."`，用户在第 4.38 秒突然插话问 `"Which day comes next?"` → 模型要立刻停下（`<|interrupt|>`），并准确答出 `"The next day is Saturday."`。
- **`anchor_step`（长段落/多步骤位置追踪）**：模型正在分步骤讲解代码、流程或故事，中途被用户打断追问 `"What did you say before that?"` 或 `"Resume from where you stopped"` → 模型要准确停下并从被打断点精准接续或复述。

### 2. 为什么要混入部分 `backchannel`（用户附和）数据？
如果只拿 `interruption`（100% 必打断）微调，模型会变得“过于敏感”——只要说话时麦克风有一点人声就立刻闭嘴。  
同目录下的 `*_backchannel.json` 正好是 **1:1 对应的对比负样本**：
- **同样的前半段对话、同样的第 4.38 秒**：
  - 在 `interruption` 里：用户问真实问题 → 模型必须立刻 **`<|interrupt|>`**；
  - 在 `backchannel` 里：用户只说了一声 `"uhuh"` → 模型必须**忍住不打断，继续 `<|speak|>` 把话说完**。

### 3. 准备数据

按 [数据准备说明](DATA_HANDOFF_GUIDE.md) 设置 `STAGE2_DIR`、`COUNT_META`、`STEP_META` 和 `AFS_PREFIX`。预处理会跳过不可读条目，分别生成 Count 和 Step 的打断与附和清单。通过 YAML 的 `manifest_sample_counts` 设置训练时每份清单的采样数量。

---

## 二、为什么必须做这 3 件事？（核心设计原理）

1. **为什么不能直接用原 JSON 里的 `alignments[0]["text"]`？**
   原 `stage2/*.json` 里把被中断轮存成了**未打断前的完整全文**（例如写全了 `"Monday ... Sunday."`），但实际打断时只说到 `"Friday"`。如果直接送进训练，模型还没被打断就已经在自己记忆里把 `"Saturday, Sunday"` 说完了，会**严重泄漏 Anchor 答案**！  
   → **我们的做法**：预处理自动关联同目录的 `segment_clip_metainfo.jsonl`，精确取出真实说出口的截断前缀（`"Monday ... Friday"`）和真实被中断 WAV；只把未说出口的后缀作为 1 个占位块放在 `control_block` 上，由框架 `interrupts.py` 自动屏蔽，**确保 0 答案泄漏**。

2. **为什么一定要恢复原论文的 TAIL（变长文本 + 25Hz 语音）？**
   `minicpm_ft` 原代码把每 1 秒 `<unit>` 的文本硬切成了固定长度（如 `K=8` token/秒），但真实英语口语语速只有 `3~4` token/秒。固定切分会导致“脑子提前 5 秒写完台词，嘴巴才播到一半”，直接毁掉 Anchor 定位精度。  
   → **我们的做法**：
   - 先用 **词级强制对齐（`step1_align_words.py`）** 标出每个词在真实 WAV 里的毫秒起止时间；
   - 再按论文 **TAIL + 有界 Look-Ahead（默认 `300ms`）** 动态把每一秒真实说出的词塞进对应的 1 秒 `<unit>`（每块变长 `1~18` tokens），语音侧严格锁死 **25Hz（`S = 25` S3 tokens / 秒）**；
   - 配合仅 40 行的最小补丁 `patches/minicpm_ft_tail.patch`，让 `minicpm_ft` 直接按 TAIL 变长切分训练，并在推理时恢复原生 `max_new_speak_tokens_per_chunk = 20` 让模型自主吐 `<|chunk_eos|>`。

3. **为什么不重新切割用户 WAV 落盘？**
   原数据集的顶层 `audios[0]` 已经是 **16kHz 单声道整轨用户录音**（非说话区间实测为严格 `0.0` 静音）。预处理只需在 JSONL 里记录每轮用户的 `[start_ms, end_ms]` 切片坐标，`minicpm_ft` 会在 DataLoader 里直接按区间读取，**省去数十 GB 磁盘拷贝且完全不碰原文件**。

---

## 三、交付文件夹目录结构

```text
minicpm_o45_anchor_tail_pipeline/
├── README_Anchor_TAIL_Pipeline.md         # 流程与操作说明
├── patches/
│   ├── minicpm_ft_tail.patch              # 直接 git apply 到 Omni-Interaction-Agent 的 TAIL 最小补丁
│   └── PATCH_GUIDE.md                     # 补丁逐行说明与应用/还原命令
├── scripts/
│   ├── step1_align_words.py               # 第 1 步：多卡并行词级强制对齐（MMS_FA / 均匀兜底，断点续跑）
│   ├── step2_build_tail_manifest.py       # 第 2 步：双源只读关联 + 跳过无权限 backchannel + TAIL 切分 + 中断打标
│   ├── step3_verify_tail_manifest.py      # 第 3 步：调用打补丁后的真实 minicpm_ft 逐条校验零泄漏与格式合法性
│   └── run_all.sh                         # 一键串联总控脚本（支持分阶段执行）
└── configs/
│   ├── anchor_tail_thinker.yaml           # Stage 1 Thinker 纯 Audio + TAIL 训练配置
│   └── anchor_tail_talker.yaml            # Stage 2 Talker（25Hz S=25）训练配置
```

---

## 四、保姆级执行步骤（从零跑到训练）

### 环境准备
确保已安装 `Omni-Interaction-Agent` 的 Conda 环境（含 `torch`, `torchaudio`, `transformers`, `s3tokenizer`），并准备好 `MiniCPM-o-4_5` 本地权重目录：
```bash
git clone https://github.com/Omni-Interaction-Gander/Omni-Interaction-Agent.git
cd Omni-Interaction-Agent
conda env create -f environment.yml
conda activate gander
```

### 方式 A：使用 `scripts/run_all.sh` 一键/分阶段运行（推荐）

设置好 4 个路径环境变量后，按阶段依次执行即可（全流程**只读 AFS**，所有产物写入你指定的 `WORK_DIR`）：

```bash
export REPO_ROOT=/path/to/Omni-Interaction-Agent
export MODEL_DIR=/path/to/MiniCPM-o-4_5
export WORK_DIR=/path/to/work_out
export NUM_GPUS=8

cd /path/to/minicpm_o45_anchor_tail_pipeline

# 建议先跑完整的数据准备 + 验收流程（Step 0 ~ Step 5）：
./scripts/run_all.sh patch      # Step 0: 给 minicpm_ft 打上 TAIL 最小补丁
./scripts/run_all.sh align      # Step 1: 8 卡并行提取全量可读助手 WAV 的词级时间戳（MMS_FA）
./scripts/run_all.sh build      # Step 2: 构建 4 份 TAIL OmniSample JSONL（自动跳过 0o600 样本）
./scripts/run_all.sh verify     # Step 3: 用真实 minicpm_ft 序列化器校验零泄漏与长度上限
./scripts/run_all.sh s3         # Step 4: 8 卡并行提取 25Hz S3Tokenizer v2 缓存 + READY.json
./scripts/run_all.sh check      # Step 5: 运行官方 prepare_data.sh check 最终验收

# 数据验收全部 PASS 后，启动两阶段微调：
./scripts/run_all.sh thinker    # Step 6: Stage 1 训练 Thinker (audio_proj + llm, control_loss=1.5)
./scripts/run_all.sh talker     # Step 7: Stage 2 冻结 Thinker，训练 Talker (tts_proj + tts_decoder, S=25)
```

> **如何单独调整 `backchannel` 参与比例？**  
> 预处理完成后，直接编辑 `configs/anchor_tail_thinker.yaml` 里的 `data.manifest_sample_counts`：
> - 全用全部可读（约 25.7% backchannel）：`manifest_sample_counts: []`（即 `[936, 7238, 30, 2800]`）
> - 调小到约 18% backchannel：`manifest_sample_counts: [936, 7238, 30, 1800]`
> - 调小到约 10% backchannel：`manifest_sample_counts: [936, 7238, 30, 900]`
> **无需重跑预处理和 S3 提取！**

---

### 方式 B：单步命令拆解（方便调试或抽样试跑）

```bash
# 1. 词级强制对齐（加 --max-per-file 10 可先小规模试跑）
python3 scripts/step1_align_words.py \
  --out-cache "$WORK_DIR/word_alignments/shard_0.jsonl" \
  --backend mms_fa --device cuda:0

# 2. 构建 4 份 TAIL JSONL
python3 scripts/step2_build_tail_manifest.py \
  --mcpmft-root "$REPO_ROOT/minicpm_ft" \
  --out-dir "$WORK_DIR/manifests" \
  --align-cache "$WORK_DIR/word_alignments/shard_0.jsonl" \
  --tokenizer-mode hf --tokenizer-path "$MODEL_DIR" \
  --lookahead-ms 300 --max-tokens-per-unit 18

# 3. 逐条验证（确保 0 报错、0 Anchor 答案泄漏）
python3 scripts/step3_verify_tail_manifest.py \
  --manifests \
    "$WORK_DIR/manifests/anchor_count_interruption.tail.jsonl" \
    "$WORK_DIR/manifests/anchor_step_interruption.tail.jsonl" \
    "$WORK_DIR/manifests/anchor_count_backchannel.tail.jsonl" \
    "$WORK_DIR/manifests/anchor_step_backchannel.tail.jsonl" \
  --mcpmft-root "$REPO_ROOT/minicpm_ft" \
  --tokenizer-mode hf --tokenizer-path "$MODEL_DIR" \
  --s-speech 25 \
  --report-json "$WORK_DIR/validation_report.json" \
  --report-md "$WORK_DIR/validation_report.md"
```

---

## 五、常见问题速查

| 问题 | 原因与处理方式 |
| --- | --- |
| 跑 `step1_align_words.py` 时没有下载 `MMS_FA` 模型权限/离线环境 | 可先在一台联网机器缓存 `torchaudio.pipelines.MMS_FA` 权重到 `TORCH_HOME`，或临时传 `--backend proportional` 跑通全流程验证 |
| 跑训练时报错 `Invalid unit_text_chunks_str` 或固定按 `K` 切了 | 检查是否在 `$REPO_ROOT` 下正确执行了 `git apply patches/minicpm_ft_tail.patch` |
| 以后属主开放了 `-no_interruption` 的 `0o600` 权限怎么办？ | 什么代码都不用改！直接重跑 `align -> build -> verify -> s3`，新获读权限的 `backchannel` 条目会重新接受可读性检查 |
| 评测时怎么启用原生 TAIL？ | 使用 `DuplexParams(tail_adaptive_text=True, max_new_speak_tokens_per_chunk=20, talker_speech_tokens_per_unit=25)` |
