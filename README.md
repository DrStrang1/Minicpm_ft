# MiniCPM-o 4.5 Omni-Flow + TAIL Full-Duplex Fine-Tuning

本仓库整理了 **MiniCPM-o 4.5 (9B)** 在 AnchorSpeech 全双工数据集上实际运行的完整代码，收口为 **`Data_process/`**、**`Finetune/`** 与 **`test/`** 三大并列框架（剔除了未使用的上游冗余组件、模型权重、音频缓存及第三方评测仓库副本）。

## 仓库结构

```text
Minicpm_ft/
├── README.md                          # 总览与实验结果汇总
├── PREPROCESS_AND_FT_LOG.md           # 完整预处理、微调与评测执行日志
├── Data_process/                      # 【框架一：数据预处理与 TAIL 时间轴对齐】
│   ├── README.md
│   ├── step1_align_words.py           # 4×H100 MMS_FA 词级强制对齐（29,813 条，0 回退）
│   ├── step2_build_tail_manifest.py   # TAIL 1s 分桶 + Ripple-Shift 保序（支持 la=300/0ms）
│   ├── step3_verify_tail_manifest.py  # 11,004 条零泄漏与严格词序全量体检
│   ├── run_data_process.sh            # Step 1~5 一键驱动脚本（含 25Hz S3 缓存提取）
│   └── docs/DATA_HANDOFF_GUIDE.md
├── Finetune/                          # 【框架二：Omni-Flow + TAIL 两阶段微调】
│   ├── README.md
│   ├── minicpm_ft/                    # TAIL 补丁版 mcpmft 核心训练/序列化包
│   ├── configs/                       # Stage 1 Thinker & Stage 2 Talker YAML 配置
│   ├── patches/                       # 相对上游 Omni-Interaction-Agent 的完整补丁
│   └── scripts/                       # Stage 1/2 全量微调 & Exp 3 (la=0) 训练脚本
└── test/                              # 【框架三：推理与 AnchorBench 评测】
    ├── README.md
    ├── gander_eval/                   # Gander + TAIL 离线锁步评测脚本（Exp 0~3）
    └── anchorbench_native/            # 纯原生官方 MiniCPM-o 4.5 实时墙钟流评测脚本
```

> 评测基准请独立获取官方仓库 [AnchorBench](https://github.com/xiaotongliu2001/AnchorBench)，配合 `test/` 中的推理适配器使用。

---

## 核心实验结果汇总（AnchorSpeech-test / AnchorBench，200 条）

### 1) `anchor_step_100` (Walkthrough)
| 实验组 / 评测口径 | Correct | Wrong | Invalid | Valid | **ACC (%) ↑** | **STOP (s) ↓** | **RESP (s) ↓** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **原生底座：官方 `MiniCPM-o 4.5`（零 Gander + AnchorBench 实时流）** | 41 | 52 | **7** | **93** | 44.09% | 2.994 | 2.676 |
| **Exp 0：未微调底座 MiniCPM-o 4.5（Gander 离线锁步）** | 37 | 51 | 12 | 88 | 42.05% | 1.437 | 0.694 |
| **Exp 1：Stage1 (`la=300`) + Stage2 Talker 全量** | 44 | 30 | 26 | 74 | **59.46%** | 1.271 | 6.152 *(中位 0.484)* |
| **Exp 2：Stage1 (`la=300`) + Base Talker** | **52** | 40 | 8 | 92 | **56.52%** | 1.026 | 3.733 *(中位 0.356)* |
| **Exp 3：Stage1 (`la=0`) + Base Talker** | 49 | 39 | 12 | 88 | **55.68%** | **0.794** | 3.101 |
| *参考：AnchorBench 官方榜单 `MiniCPM`* | *14* | *25* | *61* | *39* | *35.90%* | *3.149* | *0.989* |

### 2) `anchor_count_100` (Counting)
| 实验组 / 评测口径 | Correct | Wrong | Invalid | Valid | **ACC (%) ↑** | **STOP (s) ↓** | **RESP (s) ↓** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **原生底座：官方 `MiniCPM-o 4.5`（零 Gander + AnchorBench 实时流）** | **25** | 21 | 54 | 46 | **54.35%** | 2.151 | 2.737 |
| **Exp 0：未微调底座 MiniCPM-o 4.5（Gander 离线锁步）** | **25** | 21 | 54 | 46 | **54.35%** | 1.109 | 0.740 |
| **Exp 1：Stage1 (`la=300`) + Stage2 Talker 全量** | 7 | 12 | 81 | 19 | 36.84% | 0.377 | 0.993 |
| **Exp 2：Stage1 (`la=300`) + Base Talker** | 7 | 48 | **45** | **55** | 12.73% | 0.374 | 1.351 |
| **Exp 3：Stage1 (`la=0`) + Base Talker** | 9 | 45 | 46 | 54 | 16.67% | **0.369** | 0.957 |
| *参考：AnchorBench 官方榜单 `MiniCPM`* | *11* | *17* | *72* | *28* | *39.29%* | *1.847* | *1.533* |
