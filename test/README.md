# test — 推理与 AnchorBench 全双工评测框架

本目录集中存放 **MiniCPM-o 4.5** 在 [AnchorBench](https://github.com/xiaotongliu2001/AnchorBench)（`anchor_count_100` + `anchor_step_100`，共 200 条）上的两套推理与评测代码，与 `Data_process/`、`Finetune/` 并列。

## 目录结构

| 子目录 / 文件 | 口径说明 |
|---|---|
| `gander_eval/run_eval_minicpm_gander.py` | Gander `OnlineRunner` + TAIL 严格训练—推理一致（`tail_adaptive_text=True, max_speak=18`）离线锁步推理脚本（Exp 0~3 使用） |
| `gander_eval/run_eval_gander_suite.sh` | 调用 `run_eval_minicpm_gander.py` + 官方 `eval/*`（Parakeet ASR + Silero VAD + `gpt-6.2-sol` Judge + 延迟计算）的完整评测套件 |
| `gander_eval/run_eval_exp0_base.sh` | Exp 0（底座 + Gander 离线口径）一键启动脚本 |
| `gander_eval/run_eval_exp2_thinker.sh` | Exp 2（`la=300` Stage 1 Thinker + Base Talker）一键启动脚本 |
| `anchorbench_native/anchorbench_minicpm_native.py` | **纯原生官方 `MiniCPM-o 4.5` (`model.as_duplex()`)** 实时墙钟流适配器（零 Gander 代码，100% 官方默认参数，直接调用 AnchorBench `audio_timeline.py`） |
| `anchorbench_native/run_anchorbench_native_suite.sh` | 纯原生官方 `MiniCPM-o 4.5` 单任务 AnchorBench 全流程评测套件 |
| `anchorbench_native/run_anchorbench_native_200.sh` | 纯原生官方 `MiniCPM-o 4.5` 全量 200 条（Count + Step）4×H100 `nohup` 一键启动脚本 |

## 常用启动命令

```bash
# 1) 纯原生官方 MiniCPM-o 4.5 在 AnchorBench 上的全量 200 条实时墙钟流评测
nohup bash test/anchorbench_native/run_anchorbench_native_200.sh \
  > AnchorBench-main/Evaluation/minicpm_o45_native_anchorbench/run.log 2>&1 < /dev/null &

# 2) Gander + TAIL 离线评测（以 Exp 2 Thinker-only 为例）
nohup bash test/gander_eval/run_eval_exp2_thinker.sh \
  > work_out/logs/exp2_thinker_only_tail_200.log 2>&1 < /dev/null &
```
