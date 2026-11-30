# Data_process — AnchorSpeech 全双工 TAIL 数据构造框架

本目录包含将原始 AnchorSpeech 多轮双工数据（用户长音频 + 助手分轮音频 + 打断/附和时间戳）转化为 **MiniCPM-o 4.5 Omni-Flow + TAIL** 1 秒时间轴对齐训练数据的完整代码。

## 文件说明

| 文件 | 阶段 | 职责 |
|---|---|---|
| `step1_align_words.py` | Step 1 | 4×H100 并行运行 `MMS_FA` 词级强制对齐，为 29,813 条去重助手 WAV 生成精确词级毫秒时间戳（`fallback_count = 0`） |
| `step2_build_tail_manifest.py` | Step 2 | 按 1s 时间格构建 4 份 TAIL `OmniSample` JSONL（`max_tokens_per_unit=18`、Ripple-Shift 严格保序借词、支持 `--lookahead-ms 300` 或 `0`、跳过无权限 backchannel） |
| `step3_verify_tail_manifest.py` | Step 3 | 对全部 11,004 条样本运行真实 HF 分词器 + 补丁版 `serialize_duplex_sample` 全量体检（验证 0 泄漏、严格逐字保序与长度上限） |
| `run_data_process.sh` | Step 1–5 | 一键驱动全流程（含调用 `mcpmft.data_cli s3` 提取 25Hz S3Tokenizer v2 缓存与 `check` 验收） |
| `docs/DATA_HANDOFF_GUIDE.md` | 文档 | 原始 AFS 数据源路径、JSON 字段契约与验收口径 |

## 快速执行

```bash
MODEL_DIR=/mnt/afs/260010245/ME2605_project/models/MiniCPM-o-4_5 \
WORK_DIR=/mnt/afs/260010245/minicpm_o45_anchor_tail/work_out \
NUM_GPUS=4 LOOKAHEAD_MS=300 \
bash Data_process/run_data_process.sh all
```
