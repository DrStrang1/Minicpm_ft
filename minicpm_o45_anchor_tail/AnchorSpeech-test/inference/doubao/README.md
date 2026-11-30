# Doubao Inference

Run from the `Anchor_Bench/` project root:

```bash
pip install -r inference/doubao/requirements.txt python-dotenv
```

Set `DOUBAO_API_KEY` in the project `.env`. Model and voice settings are configured in [`config.toml`](config.toml).

```bash
# Clean inference: clean_input.wav → clean_output.wav
python inference/doubao/run.py Evaluation/my_model/anchor_count_100 --prefix clean_ --mode single-turn

# Inference with interruption: dynamic_input.wav → dynamic_output.wav
python inference/doubao/run.py Evaluation/my_model/anchor_count_100 --prefix dynamic_ --mode interruption
```

`--mode` accepts `single-turn` or `interruption`. If omitted, it defaults to `single-turn` for `--prefix clean_` and `interruption` for other prefixes.

The dataset directory must contain numbered case folders. Outputs are saved beside the input audio; logs are saved under each case's `logs/` directory. Add `--overwrite` to rerun existing outputs.
