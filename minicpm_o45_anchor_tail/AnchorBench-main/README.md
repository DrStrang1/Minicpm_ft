# AnchorBench: A Benchmark for Evaluating Speech Progress Awareness in Full-Duplex Models

**Authors:** Xiaotong Liu, Xuanning Zhou

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2609.05592-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2609.05592)

</div>

## Abstract
We introduce AnchorBench, a benchmark for evaluating the ability of full-duplex models to identify their own progress in spoken responses. AnchorBench comprises two tasks: Counting, which requires the model to count sequentially, and Walkthrough, which requires the model to provide step-by-step explanations or instructions, making it more representative of real-world scenarios. Each task contains 100 examples. We release the datasets and evaluation code to support reproducible evaluation and further research on reliable speech resumption in full-duplex dialogue.

## What is Anchoring

In the context of full-duplex modeling, Anchoring is an interruption during an ongoing task that tests whether a model can retain and report the task's current state—for example, the number it has reached while counting or the step it has completed in a procedure.

![Overview of the Counting and Walkthrough tasks](overview.png)

## Evaluation Results

### Counting (100 Cases)

| Model | ACC ↑ | # Correct ↑ | # Valid ↑ | Stop Latency (s) ↓ | Response Latency (s) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-Realtime-2.1 | **56.18%** | **50** | 89 | **0.273** | 1.721 |
| Gemini 3.1 Flash Live | 38.89% | 35 | **90** | 0.457 | 1.370 |
| Doubao | 15.94% | 11 | 69 | 0.548 | 1.668 |
| Freeze-Omni | 33.33% | 4 | 12 | 0.970 | 1.127 |
| MiniCPM | 39.29% | 11 | 28 | 1.847 | 1.533 |
| Moshi | 8.33% | 1 | 12 | 0.945 | 4.704 |
| PersonaPlex | 30.00% | 6 | 20 | 0.653 | **0.333** |

### Walkthrough (100 Cases)

| Model | ACC ↑ | # Correct ↑ | # Valid ↑ | Stop Latency (s) ↓ | Response Latency (s) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-Realtime-2.1 | **81.00%** | **81** | **100** | **0.403** | 1.769 |
| Gemini 3.1 Flash Live | 43.75% | 42 | 96 | 0.730 | 1.277 |
| Doubao | 2.08% | 2 | 96 | 0.864 | 1.681 |
| Freeze-Omni | 7.94% | 5 | 63 | 2.794 | 2.016 |
| MiniCPM | 35.90% | 14 | 39 | 3.149 | 0.989 |
| Moshi | 10.26% | 4 | 39 | 1.057 | 8.714 |
| PersonaPlex | 26.92% | 21 | 78 | 2.145 | **0.345** |


### Metrics

- **Correct:** Number of responses that correctly identify the anchor requested by the interruption.
- **Valid:** Cases are invalid if the response to the interruption is missing, unintelligible, internally inconsistent, or otherwise unjudgeable.
- **Accuracy (ACC):** Percentage of valid cases with correct responses, calculated as Correct / Valid × 100%.

We adopt the stop latency and response latency metrics from [Full-Duplex-Bench v1.5](https://arxiv.org/abs/2507.23159).

- **Stop latency:** Mean duration of user–model speech overlaps.
- **Response latency:** Mean time from the end of a user speech segment to the start of the model’s next utterance.

## Getting Started

Run all commands below from the project root directory.

### 1. Install dependencies

```bash
conda create -n anchorbench python=3.10
conda activate anchorbench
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

If you find AnchorBench helpful for your research, please consider citing our [repository](https://github.com/xiaotongliu2001/AnchorBench) and [paper](https://arxiv.org/abs/2609.05592):

```bibtex
@article{zhou2026selflistening,
  title={What Did I Just Say? Self-Listening for Full-Duplex Speech Models},
  author={Zhou, Xuanning and Ao, Junyi and Liu, Xiaotong and Ko, Tom and Wang, Benyou and Li, Haizhou},
  journal={arXiv preprint arXiv:2609.05592},
  year={2026}
}
```
