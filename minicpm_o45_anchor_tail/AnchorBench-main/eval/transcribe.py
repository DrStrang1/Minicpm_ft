"""Transcribe full audio with the CUDA Parakeet backend used by asr2.py."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from common import load_environment, sample_directories, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root_dir", type=Path, help="Directory containing numbered sample folders")
    parser.add_argument("--audio-name", required=True, help="Exact filename, e.g. clean_output.wav")
    parser.add_argument("--model-path", type=Path, help="Optional local Parakeet .nemo checkpoint")
    args = parser.parse_args()
    load_environment()
    samples = sample_directories(args.root_dir)
    paths = [sample / args.audio_name for sample in samples]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    import nemo.collections.asr as nemo_asr
    import soundfile as sf

    if args.model_path:
        model = nemo_asr.models.ASRModel.restore_from(str(args.model_path)).cuda()
    else:
        model = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt-0.6b-v2").cuda()
    for path in paths:
        audio, rate = sf.read(path, always_2d=True)
        with tempfile.TemporaryDirectory() as temporary:
            mono = Path(temporary) / "mono.wav"
            sf.write(mono, audio.mean(axis=1), rate)
            hypothesis = model.transcribe([str(mono)], timestamps=True)[0]
        chunks = [
            {"text": word["word"], "timestamp": [word["start"], word["end"]]} for word in hypothesis.timestamp["word"]
        ]
        write_json(path.with_suffix(".json"), {"text": " ".join(c["text"] for c in chunks).strip(), "chunks": chunks})
        print(f"Transcribed {path}", flush=True)


if __name__ == "__main__":
    main()
