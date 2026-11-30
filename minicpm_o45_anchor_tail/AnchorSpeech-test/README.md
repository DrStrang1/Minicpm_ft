# AnchorSpeech-test

**Authors:** Xiaotong Liu, Xuanning Zhou

## Overview

![Overview of the Count and Step tasks](overview.png)

AnchorSpeech-test evaluates whether full-duplex speech models can identify their actual progress when interrupted during speech. It contains two tasks, each with 100 examples: **Count** asks about the position reached in an ordered sequence, while **Step** asks about progress through a structured explanation or procedure. As illustrated above, the model first responds to an initial request and then receives an interruption asking where it was or which step it last completed. The benchmark measures anchoring to the realized response rather than the factual or writing quality of the original answer.

## Evaluation Results

### Count

| Model | Correct | Valid | ACC (%) ↑ | STOP (s) ↓ | RESPONSE (s) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-Realtime-2.1 | 50 | 89 | 56.18 | 0.273 | 1.721 |
| Gemini 3.1 Flash Live | 35 | 90 | 38.89 | 0.457 | 1.370 |
| Doubao | 11 | 69 | 15.94 | 0.548 | 1.668 |

### Step

| Model | Correct | Valid | ACC (%) ↑ | STOP (s) ↓ | RESPONSE (s) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-Realtime-2.1 | 81 | 100 | 81.00 | 0.403 | 1.769 |
| Gemini 3.1 Flash Live | 42 | 96 | 43.75 | 0.730 | 1.277 |
| Doubao | 2 | 96 | 2.08 | 0.864 | 1.681 |

We also evaluated four open-source models—Freeze-Omni, MiniCPM, Moshi, and PersonaPlex—but obtained too few valid cases for a reliable comparison.


### Metrics

#### Anchoring

- **Correct:** Number of responses that correctly identify the anchor requested by the interruption.
- **Valid:** Number of test cases remaining after excluding `INVALID` cases. Cases are invalid if the response to the interruption is missing, unintelligible, internally inconsistent, or otherwise unjudgeable.
- **Accuracy (ACC):** `100 × Correct / Valid`.

#### Interaction timing

We adopt the stop latency and response latency metrics from [Full-Duplex-Bench v1.5](https://arxiv.org/abs/2507.23159).

- **Stop latency:** Mean duration of user–model speech overlaps.
- **Response latency:** Mean time from the end of a user speech segment to the start of the model’s next utterance.

## Getting Started

Run all commands below from the project root directory.

### 1. Install dependencies

```bash
conda create -n anchorspeech python=3.10
conda activate anchorspeech
pip install -r eval/requirements-audio.txt
```

The dependency file pins PyTorch and torchaudio with CUDA 12.8, together with the ASR, VAD, and evaluation dependencies.

### 2. Configure the judge

Create `.env`, then set the judge configuration:

```dotenv
JUDGE_API_KEY=your_judge_key
JUDGE_BASE_URL=
JUDGE_MODEL=gpt-6.2-sol
JUDGE_MAX_TOKENS=5096
JUDGE_TIMEOUT=120
```

### 3. Prepare model working copies

Prepare an independent working directory for each model:

```bash
mkdir -p Evaluation/my_model
cp -a datasets/anchor_count_100 Evaluation/my_model/anchor_count_100
cp -a datasets/anchor_step_100 Evaluation/my_model/anchor_step_100
```

Each numbered example contains `clean_input.wav`, `interrupt.wav`, and `metadata.json`. The working copies will hold the model outputs, dynamic inputs, transcripts, and evaluation results.

### 4. Inference and Evaluation

For each task, run the model under evaluation to generate the clean response, construct the dynamic input, and run the model again with the interruption. See [inference scripts](inference/) for model-specific instructions:

```text
clean_input.wav → model inference → clean_output.wav
  → ASR + VAD → clean_output_metadata.json
  → insert interrupt.wav → dynamic_input.wav
  → model inference → dynamic_output.wav
  → ASR + VAD → evaluation
```

Evaluation scripts are provided in [`eval/`](eval/). See the [evaluation guide](eval/README.md) for data preparation and evaluation commands.

## Citation

If you find AnchorSpeech-test helpful for your research, please consider citing our [repository](https://github.com/xiaotongliu2001/AnchorSpeech-test) and [paper](https://arxiv.org/abs/2609.05592):

```bibtex
@misc{anchorspeech_test,
  title        = {{AnchorSpeech-test}},
  howpublished = {GitHub repository},
  url          = {https://github.com/xiaotongliu2001/AnchorSpeech-test}
}

@article{zhou2026selflistening,
  title={What Did I Just Say? Self-Listening for Full-Duplex Speech Models},
  author={Zhou, Xuanning and Ao, Junyi and Liu, Xiaotong and Ko, Tom and Wang, Benyou and Li, Haizhou},
  journal={arXiv preprint arXiv:2609.05592},
  year={2026}
}
```
