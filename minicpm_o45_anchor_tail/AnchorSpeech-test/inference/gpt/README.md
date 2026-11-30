# GPT Realtime Inference

Use Node.js 18 or newer and the Python environment from the project setup. Run from the `Anchor_Bench/` project root:

```bash
npm --prefix inference/gpt ci
```

Set `OPENAI_API_KEY` in the project `.env`.

```bash
# Clean inference: clean_input.wav → clean_output.wav
python inference/gpt/run.py Evaluation/my_model/anchor_count_100 --prefix clean_ --workers 4 --model gpt-realtime-2.1

# Inference with interruption: dynamic_input.wav → dynamic_output.wav
python inference/gpt/run.py Evaluation/my_model/anchor_count_100 --prefix dynamic_ --workers 4 --model gpt-realtime-2.1
```

`--workers` sets the number of concurrent cases (default: `4`). `--model` defaults to `gpt-realtime-2.1`.

The dataset directory must contain numbered case folders. Outputs are saved beside the input audio; logs are saved under each case's `logs/` directory. Add `--overwrite` to rerun existing outputs.
