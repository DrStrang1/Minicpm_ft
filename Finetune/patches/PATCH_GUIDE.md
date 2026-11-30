# `minicpm_ft` 最小 TAIL 补丁说明 (`minicpm_ft_tail.patch`)

为了**严格复现 MiniCPM-o 4.5 原论文的 Omni-Flow + TAIL（Time-Aligned Interleaving）设计**，我们在 `Omni-Interaction-Agent/minicpm_ft` 上仅做了 **2 处最小化修改**（总计约 40 行代码），100% 向下兼容原框架默认行为。

## 修改内容

### 1. `minicpm_ft/mcpmft/data/serialize_duplex.py`（训练端支持 TAIL 变长文本块）
- **原逻辑**：无条件按固定步长 `K` 硬切分文本 `text_chunks = [text_ids[i : i + K] for i in range(0, len(text_ids), K)]`。
- **补丁后**：优先读取 `turn.meta["unit_text_token_ids"]` 或 `turn.meta["unit_text_chunks_str"]`（由预处理脚本根据词级强制对齐时间戳 + 有界 Look-Ahead 算出的每 1 秒变长文本块），直接作为 `text_chunks`；当字段不存在时自动回退原固定 `K` 切分。
- **配套语音对齐**：配合 YAML 中 `duplex_speech_tokens_per_unit: 25`（25Hz = 1.0 秒/unit），实现每个 1 秒 unit 内 **变长 TAIL 文本 ↔ 25 个 S3 语音 token** 的精确 1:1 时间锁定。

### 2. `minicpm_ft/mcpmft/infer/online.py`（推理/评测端解除固定 `K` 硬截断）
- **原逻辑**：`replay_first_token()` 在输出满 `speak_text_tokens_per_unit` 个词后，强制用 logits mask 逼模型吐 `<|chunk_eos|>` 或 `<|turn_eos|>`。
- **补丁后**：在 `DuplexParams` 新增 `tail_adaptive_text: bool = False`。
  - 设为 `True` 且设 `max_new_speak_tokens_per_chunk = 20` 时，取消固定 `K` 硬截断，恢复 MiniCPM-o 4.5 原论文的 **开环 TAIL 自适应生成**（模型自主决定每 1 秒吐几个词后发出 `<|chunk_eos|>`），同时保留 `<|interrupt|>` (`151707`) 原生打断能力。

## 如何应用与还原

```bash
cd /path/to/Omni-Interaction-Agent

# 检查补丁能否干净应用
git apply --check /path/to/minicpm_o45_anchor_tail_pipeline/patches/minicpm_ft_tail.patch

# 应用补丁
git apply /path/to/minicpm_o45_anchor_tail_pipeline/patches/minicpm_ft_tail.patch

# 如需还原
git apply -R /path/to/minicpm_o45_anchor_tail_pipeline/patches/minicpm_ft_tail.patch
```
