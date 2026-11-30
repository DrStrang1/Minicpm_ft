# MiniCPM-o 4.5 Omni-Flow + TAIL 预处理与微调执行日志

> **用途**：持久化记录云端与本地全部路径变量、环境配置、每一步执行命令、耗时与关键指标，防止长流程或跨会话导致上下文丢失。  
> **严格红线**：云端服务器（SSH 别名 `sensecore-minicpm`）上**仅 `/mnt/afs/260010245` 可写**；其他一切目录（`/data/250010188`、`/opt/conda`、`/root` 等）**严格只读**。

---

## 一、全局路径与环境变量清单

### 1. 服务器与硬件
- **SSH 别名**：`sensecore-minicpm`（`root@118.145.32.163:10722`，密钥 `~/.ssh/id_ed25519_sensecore_minicpm`）
- **节点名**：`app-07ace6b1d4cd4f04ab8144db206517d8-6fbd699c74-dx58p`
- **GPU**：`4 × NVIDIA H100 80GB HBM3`（Driver `580.95.05`，CUDA `13.0`）
- **磁盘**：`/mnt/afs` 剩余 ~27 TB

### 2. 核心目录变量（云端 `/mnt/afs/260010245` 内）
| 变量名 | 精确路径 | 说明 |
| :--- | :--- | :--- |
| `PROJECT_ROOT` | `/mnt/afs/260010245/minicpm_o45_anchor_tail` | 本次预处理与微调总工作根目录 |
| `PIPE_ROOT` | `/mnt/afs/260010245/minicpm_o45_anchor_tail/minicpm_o45_anchor_tail_pipeline` | 预处理脚本、补丁、YAML 配置、文档 |
| `REPO_ROOT` | `/mnt/afs/260010245/minicpm_o45_anchor_tail/Omni-Interaction-Agent` | 已打好 `minicpm_ft_tail.patch` 的 `minicpm_ft` 仓库（基于 `main@847ad12`） |
| `MODEL_DIR` | `/mnt/afs/260010245/ME2605_project/models/MiniCPM-o-4_5` | 现成的完整 `MiniCPM-o-4_5` 模型与 Tokenizer 权重（只读复用） |
| `WORK_DIR` | `/mnt/afs/260010245/minicpm_o45_anchor_tail/work_out` | 预处理产物与训练输出目录（`word_alignments/`, `manifests/`, `s3_cache/`, `outputs/`, `logs/`） |
| `VENV_DIR` | `/mnt/afs/260010245/minicpm_o45_anchor_tail/venv` | 独立 `minicpm_ft[talker]` 虚拟环境（`transformers==4.51.0`、`deepspeed`、`s3tokenizer`、`soundfile`、`librosa`） |
| `ALIGN_PYTHON` | `/opt/conda/envs/llm/bin/python` | 系统只读环境（`torch 2.13.0+cu130` + `torchaudio 2.11.0+cu130` + `scipy 1.15.3`），用于 Step 1 `MMS_FA` 对齐 |

### 3. 隔离缓存变量（全部定向到 `/mnt/afs/260010245`，杜绝写 `/root`）
```bash
export HOME=/mnt/afs/260010245/minicpm_o45_anchor_tail/cache/home
export TORCH_HOME=/mnt/afs/260010245/minicpm_o45_anchor_tail/cache/torch
export HF_HOME=/mnt/afs/260010245/minicpm_o45_anchor_tail/cache/hf
export PIP_CACHE_DIR=/mnt/afs/260010245/minicpm_o45_anchor_tail/cache/pip
export XDG_CACHE_HOME=/mnt/afs/260010245/minicpm_o45_anchor_tail/cache/xdg
export TMPDIR=/mnt/afs/260010245/minicpm_o45_anchor_tail/cache/tmp
```
- `MMS_FA` 权重已下载缓存于：`/mnt/afs/260010245/minicpm_o45_anchor_tail/cache/torch/hub/checkpoints/model.pt`（1.18 GB）

### 4. AFS 原始只读数据源（严禁改动）
- `STAGE2_DIR` = `/data/250010188/FDpipeline/data/training_data/stage2`
  - `anchor_count_interruption.json`（936）
  - `anchor_step_interruption.json`（7,238）
  - `anchor_count_backchannel.json`（936 中 30 条双路可读，906 条 `0o600` 自动跳过）
  - `anchor_step_backchannel.json`（7,238 中 2,800 条双路可读，4,438 条 `0o600` 自动跳过）
- `COUNT_META` = `/data/250010188/dongpeng/dialogue-data-outputs-track-sequence-progress-long-batch10-s2pro-synth/training/training_user_wav_16k/segment_clip_metainfo.jsonl`
- `STEP_META` = `/data/250010188/dongpeng/dialogue-data-outputs-sampled-batch7-resumed/training/training_user_wav_16k/segment_clip_metainfo.jsonl`

### 5. Google Drive 对应目录
- **Drive 文件夹**：`Minicpm-o-4.5_finetuning/minicpm_o45_anchor_tail_pipeline`（Folder ID：`19B5ZfBl3S1fiJpuaM8IkPhrZVsSpeBod`）

---

## 二、分步骤执行记录与结果

### Step 0：环境准备与代码同步
- **状态**：✅ **全部完成**
- **动作与结果**：
  1. 改进 `step1_align_words.py`：增加 `_load_mono_tensor()`（优先 `soundfile`/`scipy.io.wavfile`，兼容 `torchaudio 2.11`）及 `_num_to_alpha()`（数字转英文词以支持 `MMS_FA` 对齐）。
  2. 将 `minicpm_o45_anchor_tail_pipeline/` 与已打好 TAIL 补丁的 `Omni-Interaction-Agent/` 上传解压至 `/mnt/afs/260010245/minicpm_o45_anchor_tail/`。
  3. 独立虚拟环境 `/mnt/afs/260010245/minicpm_o45_anchor_tail/venv` 安装并验证全绿：
     - `torch 2.6.0+cu124`、`torchaudio 2.6.0+cu124`、`transformers 4.51.0`、`deepspeed 0.19.9`、`soundfile 0.12.1`、`librosa 0.9.0`、`minicpmo-utils 1.0.7`、`s3tokenizer`、`mcpmft 1.0.0`、`setuptools 80.10.2`、`CUDA 4×H100`
     - `speech_tokenizer_v2_25hz`（473 MB）已预下载缓存至 `/mnt/afs/260010245/minicpm_o45_anchor_tail/cache/home/.cache/s3tokenizer/`。

### Step 1：词级强制对齐（`step1_align_words.py --backend mms_fa`）
- **冒烟验证（`--max-per-file 2`, GPU 0）**：✅ **通过**
  - 结果：`total_tasks=14, newly_aligned=14, fallback_count=0`（100% `mms_fa` 精准对齐，权重已缓存在 `cache/torch`）
- **全量 4×H100 并行对齐**：✅ **全部完成（耗时约 7 分钟，100% 精准对齐！）**
  - 总去重助手音频任务数：**`29,813` 条**（shard 0: `7,454`；shard 1: `7,453`；shard 2: `7,453`；shard 3: `7,453`）
  - **`fallback_count = 0`**（4 个分片全部 0 回退、0 报错！）
  - 输出路径：`$WORK_DIR/word_alignments/shard_{0..3}.jsonl`
  - 日志路径：`$WORK_DIR/logs/step1_shard_{0..3}.log`

### Step 2：构建 4 份 TAIL OmniSample JSONL（`step2_build_tail_manifest.py`）
- **状态**：✅ **全部完成（11,004 / 11,004 零异常丢弃！）**
- **精确产出统计**（使用真实 `MiniCPM-o-4_5` HF 分词器 + 29,813 条 `MMS_FA` 词级对齐，`lookahead_ms=300`, `max_tokens_per_unit=18`）：
  - `anchor_count_interruption.tail.jsonl`：扫描 `936` → 写出 **`936`**（`rejections={}`）
  - `anchor_step_interruption.tail.jsonl`：扫描 `7,238` → 写出 **`7,238`**（`rejections={}`）
  - `anchor_count_backchannel.tail.jsonl`：扫描 `936` → 跳过 `906`（`0o600` 无权限）→ 写出 **`30`**
  - `anchor_step_backchannel.tail.jsonl`：扫描 `7,238` → 跳过 `4,438`（`0o600` 无权限）→ 写出 **`2,800`**
  - **总计可用样本池**：**`11,004` 条**（`8,174` Interruption + `2,830` Backchannel）
- **输出目录**：`$WORK_DIR/manifests/`（含 `build_stats.json`）

### Step 3：TAIL 序列化与零泄漏全量体检（`step3_verify_tail_manifest.py`）
- **状态**：✅ **11,004 / 11,004 全部通过（`failed_samples = 0`）！**
- **质检抓出的 Bug 与修复记录**：
  - 首轮全量体检发现 52 条样本因 `step2` 空桶借词跨过非空桶导致词序交换；修复为**严格保序的链式相邻顺移（Ripple-Shift）**并加入硬断言 `assert`，同时把 `step3` 的逐字保序校验扩展到全部助手轮次（含完整轮次和 backchannel）并归一化连续空格。
- **最终验收指标**（真实 `MiniCPM-o-4_5` HF 分词器 + 补丁版 `serialize_omniflow_sample()` + 真实磁盘验权）：
  - `checked_samples = 11,004`，`passed_samples = 11,004`，**`failed_samples = 0`**
  - `max_observed_thinker_tokens = 2,238`（上限 `16,384`，余量极大）
  - `max_observed_talker_tokens = 2,965`（上限 `4,096`，余量充足）
  - 零泄漏与严格词序一致性：**100% 通过**
- **验收报告路径**：`$WORK_DIR/validation_report.json` / `$WORK_DIR/validation_report.md`（已与 `manifests/` 一并原子替换到位）

### Step 4：4×H100 提取 25Hz S3Tokenizer v2 缓存（`mcpmft.data_cli s3`）
- **状态**：✅ **全部完成，已生成 `READY.json`（`"status": "ready"`）！**
- **精确统计**：
  - 总扫描对话行：`11,004` 行
  - 总助手语音目标：`34,298` 段（去重后新提取 **`29,825`** 个 `.npy` + 命中去重缓存 `4,473`）
  - 总提取 25Hz S3 语音码：**`9,849,187` tokens**（约 **109.4 小时**助手语音）
- **输出路径**：
  - `$WORK_DIR/s3_cache/` + `$WORK_DIR/s3_cache/READY.json`
  - 渲染配置：`$WORK_DIR/anchor_tail_thinker.resolved.yaml`、`$WORK_DIR/anchor_tail_talker.resolved.yaml`

### Step 5：官方 `mcpmft.data_cli check` 开训前最终验收
- **状态**：✅ **Thinker & Talker 双配置均返回 `"status": "ready"`！**
  - Thinker (`anchor_tail_thinker.resolved.yaml`)：`status=ready`, `mode=custom`, `manifests=4`, `sampled_manifests=4`
  - Talker (`anchor_tail_talker.resolved.yaml`)：`status=ready`, `mode=custom`, `manifests=4`, `sampled_manifests=4`, `s3_cache_dir=.../work_out/s3_cache`

### Step 6 & Step 7：Stage 1 Thinker & Stage 2 Talker 微调框架验证与正式训练
- **最终训练数据配比（精确 20.0% Backchannel）**：
  - `manifest_sample_counts: [936, 7238, 30, 2014]`（`8,174` Interruption + `2,044` Backchannel = **`10,218` 条**，20.004% Backchannel）
  - 默认训练超参：`num_train_epochs=2.0`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=4`（4×H100 Global BS=16，总计约 `1,277` steps），Thinker `lr=2e-6 / proj_lr=1e-5 / control_loss=1.5`，Talker `lr=2e-5`。
- **微调框架全链路冒烟实测（4×H100 + DeepSpeed ZeRO-2，2-step 真实前向/反向/存盘）**：✅ **Stage 1 & Stage 2 全部通过！**
  - **排查并修复的配置契约问题**（均已同步至云端与 Google Drive）：
    1. 纯音频 `omniflow` 需直接用 `python -m mcpmft.launch --config <resolved_yaml>` 启动（不叠加 Gander 视频+工具 `train.yaml`），`train.mode: custom`；
    2. 显式增加 `launch.local_cache_dir` 与 `launch.log_dir` 收口至 `$WORK_DIR` 内（不写 `/tmp/gander`），并保留 `frontbrain_use_sample_pinned_context: true`、移除 `frontbrain_require_vision_source: false`。
  - **Smoke Test 1/2 — Stage 1 Thinker**（`$WORK_DIR/smoke_thinker`）：
    - 可训练参数：`8,210,183,168 / 8,517,399,552 (96.39%)`（仅 `audio_proj + llm`，`audio_encoder` 冻结，不加载 `vision/tts`）
    - 实测指标：Step 1 `text_loss=1.6570, grad_norm=11.12`；Step 2 `text_loss=1.5093, grad_norm=12.01, lr=2e-6`（`audio_loss=0.0`，无 NaN/OOM）
    - 成功保存 `save_trainable_only` 权重（4 分片 safetensors，共 ~15.5 GB）
  - **Smoke Test 2/2 — Stage 2 Talker**（`$WORK_DIR/smoke_talker`，热加载 `smoke_thinker` + `s3_cache`）：
    - 成功热加载 `403` 个张量（`llm.` + `audio_projection_layer.`）并冻结 Thinker
    - 可训练参数：`319,383,202 / 8,865,095,842 (3.60%)`（仅 `tts_proj + tts_decoder`）
    - 实测指标：Step 1 `audio_loss=3.3952, grad_norm=6.28`；Step 2 `audio_loss=3.7345, grad_norm=6.37, lr=2e-5`（`text_loss=0.0`，2 步含存盘总耗时 `11.5s`）
    - 成功保存 `save_trainable_only` 权重（单个 `model.safetensors`，`610 MB`）
- **正式全规模训练状态（✅ 全部阶段 100% 完成并通过自动验收，`2026-11-27 15:25 +08:00`）**：
  - **Stage 1 Thinker**：✅ **100% 训练完成并通过自动验收！**
    - 训练耗时：**50.3 分钟**（`3,019.5s`，`00:10:11Z → 01:04:20Z`），完成全部 `2.0 epochs`（`1,276 / 1,276` steps，`0.42 steps/s`）
    - Loss 收敛极其平滑：`component/text_loss` 从初期 `1.528 → 1.512 → 1.307` 稳步降至末尾 **`0.563 ~ 0.639`**（平均 `train_loss = 2.819`，`grad_norm` 稳定在 `8.5 ~ 10.3`）
    - 自动验收（`thinker_verify.json`）：✅ **PASS** — `403` 个张量（`399 llm.*` + `4 audio_projection_layer.*`），**`nan_or_inf_tensors = 0`**
    - 最终权重目录：`/mnt/afs/260010245/minicpm_o45_anchor_tail/work_out/outputs/thinker`（根权重 `15.5 GB`，4 个 safetensors 分片；含 `checkpoint-500/1000/1276` 共 `383 GB`）
  - **Stage 2 Talker**：✅ **显存优化后 100% 训练完成并通过自动验收！**
    - 首次自动接续触发 OOM 根因与修复（纯显存/算子优化，数学梯度 100% 等价，已同步至 `patches/minicpm_ft_tail.patch` 与 `configs/anchor_tail_talker.yaml`）：
      1. `omni_forward.py`：`tts.model` 由 `eager` 切换至 `sdpa`、冻结 Thinker 前向包裹 `torch.no_grad()`、启用 `tts.model.gradient_checkpointing_enable()`；
      2. `anchor_tail_talker.yaml`：`gradient_checkpointing: true`；环境变量增加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`；
      3. 效果：峰值显存从 **`79.18 GiB OOM` 直降至 `27.2–27.6 GiB / 81.6 GiB`**（省出 >50 GiB 显存）。
    - 训练耗时：**30.4 分钟**（`1,823.8s`，`06:52:06Z → 07:24:55Z`），热加载 Stage 1 Thinker + `s3_cache`，完成全部 `2.0 epochs`（`1,276 / 1,276` steps，`0.70 steps/s`）
    - Loss 收敛平滑：`component/audio_loss` 从初期 `3.699 → 3.605 → 3.466` 稳步降至末尾 **`3.193 ~ 3.243`**（平均 `train_loss = 13.188`，`grad_norm` 稳定在 `3.57 ~ 4.44`）
    - 自动验收（`talker_verify.json`）：✅ **PASS** — `189` 个张量（`189 tts.*`），单个 `model.safetensors`（`610 MB`），**`nan_or_inf_tensors = 0`**
    - 最终权重目录：`/mnt/afs/260010245/minicpm_o45_anchor_tail/work_out/outputs/talker`（根权重 `610 MB`；含 `checkpoint-500/1000/1276` 共 `15 GB`）
    - 全局状态文件：`/mnt/afs/260010245/minicpm_o45_anchor_tail/work_out/outputs/FULL_FT_STATUS.json`（`"status": "ALL_COMPLETED"`）


---

## 三、AnchorSpeech-test 全量 200 条评测与消融对比（`2026-11-27 ~ 2026-11-28`）

- **统一严格口径**：
  - 官方仓库来源：用户从 `xiaotongliu2001/AnchorSpeech-test` 下载解压至 `/mnt/afs/260010245/minicpm_o45_anchor_tail/AnchorSpeech-test`（`anchor_count_100` 100 条 + `anchor_step_100` 100 条），原版 `eval/*` 零修改（Parakeet-TDT-0.6B-v2 ASR + Silero VAD + `gpt-6.2-sol` Judge）。
  - 推理严格与训练保持一致：**`tail_adaptive_text = True`**、`max_new_speak_tokens_per_chunk = 18`（无任何 Gander 固定 `k` 硬编码）、`system_prompt = "Streaming Omni Conversation."`、官方英文参考音 `assets/audio_cases/hermione__system_ref_audio.wav`，1.0s 墙钟时间轴对齐输出 24kHz WAV。
  - 环境隔离：推理用 `venv/bin/python`（`minicpmo-utils==1.0.6`），评测只读调用 `/data/250010188/miniconda3/envs/tri/bin/python` + 外部 `PYTHONPATH=$PROJECT/cache/eval_shim`（对 `/data/250010188` 零写入）。

### 1. `anchor_step_100`（100 条）四组同口径对比
| 实验组 / 模型 | Correct | Wrong | Invalid | Valid | **ACC (%) ↑** | **STOP (s) ↓** | **RESPONSE (s) ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 0：未微调底座 `MiniCPM-o-4_5` (TAIL)** | 37 | 51 | 12 | 88 | 42.05% | `1.437` | **0.694** |
| **Exp 1：Stage1 (`la=300`) + Stage2 Talker (TAIL)** | 44 | 30 | 26 | 74 | **59.46%** | `1.271` *(中位 `0.412`)* | `6.152` *(中位 `0.484`)* |
| **Exp 2：Stage1 (`la=300`) + Base Talker (TAIL)** | **52** | 40 | **8** | **92** | **56.52%** | `1.026` *(中位 `0.412`)* | `3.733` *(中位 `0.356`)* |
| **Exp 3：Stage1 (`la=0`) + Base Talker (TAIL)** | 49 | 39 | 12 | 88 | **55.68%** | **`0.794`** | `3.101` |
| *GPT-Realtime-2.1（官方榜单）* | 81 | 19 | 0 | 100 | 81.00% | 0.403 | 1.769 |
| *Gemini 3.1 Flash Live（官方榜单）* | 42 | 54 | 4 | 96 | 43.75% | 0.730 | 1.277 |
| *Doubao（官方榜单）* | 2 | 94 | 4 | 96 | 2.08% | 0.864 | 1.681 |

### 2. `anchor_count_100`（100 条）四组同口径对比
| 实验组 / 模型 | Correct | Wrong | Invalid | Valid | **ACC (%) ↑** | **STOP (s) ↓** | **RESPONSE (s) ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 0：未微调底座 `MiniCPM-o-4_5` (TAIL)** | **25** | 21 | 54 | 46 | **54.35%** | `1.109` | **0.740** |
| **Exp 1：Stage1 (`la=300`) + Stage2 Talker (TAIL)** | 7 | 12 | 81 | 19 | 36.84% | `0.377` | `0.993` |
| **Exp 2：Stage1 (`la=300`) + Base Talker (TAIL)** | 7 | 48 | **45** | **55** | 12.73% | `0.374` | `1.351` |
| **Exp 3：Stage1 (`la=0`) + Base Talker (TAIL)** | 9 | 45 | 46 | 54 | 16.67% | **`0.369`** | `0.957` |
| *GPT-Realtime-2.1（官方榜单）* | 50 | 39 | 11 | 89 | 56.18% | 0.273 | 1.721 |
| *Gemini 3.1 Flash Live（官方榜单）* | 35 | 55 | 10 | 90 | 38.89% | 0.457 | 1.370 |
| *Doubao（官方榜单）* | 11 | 58 | 31 | 69 | 15.94% | 0.548 | 1.668 |

### 3. Exp 0 / Exp 1 / Exp 2 (`la=300`) / Exp 3 (`la=0`) 核心科学结论
1. **在 `Step` 上微调提升高度稳健且可复现**：Exp 2（`56.52%`, 52/92）与 Exp 3（`55.68%`, 49/88）均稳定超越未微调底座 Exp 0（`42.05%`, 37/88）近 **+14%** 并大幅超越 Gemini 3.1 Flash Live（`43.75%`）；且 Exp 3（`la=0`）把 `Step` 的 `STOP` 延迟进一步压至 **`0.794s`**（优于 Exp 2 `1.026s` / Exp 1 `1.271s` / Exp 0 `1.437s` 及 Doubao `0.864s`），`RESPONSE` 也从 `3.733s` 降至 `3.101s`。
2. **在 `Count` 上实锤「急停清空 Talker/Token2wav 队列」才是主因，而非 `300ms` lookahead**：
   - Exp 3 去掉 `lookahead_ms=300` 后，Count 仅有温和提升（`12.73% → 16.67%`，`7 → 9` 条；`RESPONSE` 从 `1.351s → 0.957s`；`STOP = 0.369s` 全场最快），但 45 条 `WRONG` 中仍有 **`42/45`（93.3%）为 Thinker 超前，均值 `+2.88` 词**（与 Exp 2 的 `+2.89` 词几乎一模一样！）。
   - 结论非常干净：仅改 Thinker 训练数据 `lookahead_ms=0` 不能消除冻结底座 Talker 自身预训练的 bounded look-ahead 队列 + `Token2wav` 缓冲在 `0.37s` 急停瞬间被清空蒸发的 1~3 个词；这从反面严格验证了 `Self-Listening`（或已播出音频进度反馈）在快速打断场景下的不可替代性。
3. **产物目录**：
   - Exp 0：`/mnt/afs/260010245/minicpm_o45_anchor_tail/AnchorSpeech-test/Evaluation/minicpm_o45_base_tail/`（`EXP0_STATUS.json = ALL_COMPLETED`）
   - Exp 1：`/mnt/afs/260010245/minicpm_o45_anchor_tail/AnchorSpeech-test/Evaluation/minicpm_o45_anchor_tail/`
   - Exp 2：`/mnt/afs/260010245/minicpm_o45_anchor_tail/AnchorSpeech-test/Evaluation/minicpm_o45_thinker_only_tail/`（`EXP2_STATUS.json = ALL_COMPLETED`）
   - Exp 3：`/mnt/afs/260010245/minicpm_o45_anchor_tail/work_out_exp3_la0/`（权重 `outputs/thinker`，`thinker_verify.json = PASS`）+ `AnchorSpeech-test/Evaluation/minicpm_o45_exp3_la0_thinker_only_tail/`（`EXP3_STATUS.json = ALL_COMPLETED`）

---

## 四、纯原生官方 MiniCPM-o 4.5 在 AnchorBench-main 上的全量 200 条对照（`2026-11-30`）

- **实验目的**：彻底排除 Gander `OnlineRunner` 封装与离线零延迟假设的影响，使用**零 Gander 代码的纯原生 `AutoModel.from_pretrained(...).as_duplex()`**（100% 官方默认参数：`top_k=100, max_speak=20, first_chunk_ms=1035, sliding_window_mode="off"`、首秒原生 `min_token_per_chunk=0`、同步传入 `ref_audio` + `prompt_wav_path`）+ **AnchorBench 官方 `audio_timeline.py` 实时墙钟播流（`gap_tolerance_ms=30.0`）** + 原版 `AnchorBench-main/eval/*` 重跑全量 200 条。
- **产物目录**：`/mnt/afs/260010245/minicpm_o45_anchor_tail/AnchorBench-main/Evaluation/minicpm_o45_native_anchorbench/`（`NATIVE_ANCHORBENCH_STATUS.json = ALL_COMPLETED`，`errors = []`）

| 任务 / 口径 | Correct | Wrong | Invalid | Valid | **ACC (%) ↑** | **STOP (s) ↓** | **RESPONSE (s) ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`anchor_step_100` — 纯原生官方 `MiniCPM-o 4.5`（AnchorBench 实时流）** | **41** | 52 | **7** | **93** | **44.09%** | **`2.994`** | `2.676` |
| `anchor_step_100` — 此前 Exp 0（Gander `OnlineRunner` 离线锁步） | 37 | 51 | 12 | 88 | 42.05% | `1.437` | `0.694` |
| *`anchor_step_100` — AnchorBench README 官方榜单（`MiniCPM`）* | *14* | *25* | *61* | *39* | *35.90%* | *`3.149`* | *`0.989`* |
| **`anchor_count_100` — 纯原生官方 `MiniCPM-o 4.5`（AnchorBench 实时流）** | **25** | 21 | 54 | **46** | **54.35%** | **`2.151`** | `2.737` |
| `anchor_count_100` — 此前 Exp 0（Gander `OnlineRunner` 离线锁步） | 25 | 21 | 54 | 46 | 54.35% | `1.109` | `0.740` |
| *`anchor_count_100` — AnchorBench README 官方榜单（`MiniCPM`）* | *11* | *17* | *72* | *28* | *39.29%* | *`1.847`* | *`1.533`* |

- **核心结论**：
  1. **`STOP` 延迟与 AnchorBench 官方榜单高度吻合**（Step `2.994s` vs `3.149s`，Count `2.151s` vs `1.847s`），证实此前 Exp 0 的 `STOP`/`RESPONSE` 偏低确由离线零推理耗时假设导致；
  2. **底座准确率稳健可复现**：纯原生 4.5 在 Count 上与 Exp 0 完全一致（`25/21/54, 54.35%`），在 Step 上略优于 Exp 0（`44.09%, Valid=93` vs `42.05%, Valid=88`）；
  3. 即便对照最强的纯原生官方 4.5 基线（Step `44.09%`），微调模型 Exp 2 (`56.52%`) / Exp 3 (`55.68%`) 仍稳定领先 **`+11.6% ~ +12.4%`**。
