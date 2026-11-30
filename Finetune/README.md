# Finetune — MiniCPM-o 4.5 Omni-Flow + TAIL 两阶段微调框架

本目录包含实际运行的两阶段全双工微调核心框架（已打好 TAIL 与显存优化补丁的 `minicpm_ft`）、训练配置、补丁归档，以及训练启动脚本。推理与评测代码位于并列的 [`test/`](../test/) 目录。

## 目录结构

| 路径 | 说明 |
|---|---|
| `minicpm_ft/` | 基于 `Omni-Interaction-Agent` 打好 TAIL + SDPA/GC 显存优化补丁的 `mcpmft` 训练与序列化核心包（已剔除未使用的 `gander_runtime`、`examples` 等冗余代码） |
| `configs/anchor_tail_thinker.yaml` | Stage 1 Thinker 配置（4×H100 ZeRO-2，`audio_proj + llm`，`lr=2e-6 / proj_lr=1e-5`，`control_loss=1.5`，精确 20% Backchannel 配比 `10,218` 条/epoch） |
| `configs/anchor_tail_talker.yaml` | Stage 2 Talker 配置（热加载 Stage 1 Thinker + 冻结 Thinker，仅训 `tts_proj + tts_decoder`，`lr=2e-5`，SDPA + GC 峰值显存 27.6 GiB） |
| `patches/` | 相对上游 `Omni-Interaction-Agent@847ad12` 的完整补丁文件 `minicpm_ft_tail.patch` 及说明 |
| `scripts/run_stage1_stage2_ft.sh` | 正式全量 Stage 1 Thinker → 自动 NaN/张量验收 → Stage 2 Talker 启动脚本 |
| `scripts/run_exp3_la0_ft.sh` | Exp 3（`lookahead_ms=0`）重构数据 + Thinker-only 微调 + 联动 `test/` 200 条评测脚本 |

## 常用启动命令

```bash
# 安装可编辑微调核心包
pip install --no-deps --no-build-isolation -e Finetune/minicpm_ft

# 1) 全量两阶段微调（Exp 1 / Exp 2 权重来源）
nohup bash Finetune/scripts/run_stage1_stage2_ft.sh > work_out/logs/full_ft_master.log 2>&1 < /dev/null &

# 2) Exp 3 (lookahead_ms=0) 重建 manifest + Thinker-only 微调 + 评测
nohup bash Finetune/scripts/run_exp3_la0_ft.sh > work_out_exp3_la0/logs/exp3.log 2>&1 < /dev/null &
```
