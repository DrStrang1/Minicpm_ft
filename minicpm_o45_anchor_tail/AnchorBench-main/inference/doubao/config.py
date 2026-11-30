from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib


DEFAULT_PCM = "pcm"
PCM_S16LE = "pcm_s16le"
OGG_OPUS = "ogg_opus"
SPEECH_OPUS = "speech_opus"


@dataclass
class DemoConfig:
    api_key: str = ""
    search_api_key: str = ""
    model: str = "1.2.6.1"
    instructions: str = "You are a helpful voice assistant. Answer the user's latest request directly and concisely."
    speaker: str = "zh_male_xiaotian_jupiter_bigtts"
    asr_format: str = DEFAULT_PCM
    tts_format: str = PCM_S16LE
    endpoint_url: str = "wss://openspeech.bytedance.com/api/v3/duplex/realtime/dialogue"
    enable_tools: bool = False
    raw: dict[str, Any] = field(default_factory=dict)


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name)
    if isinstance(value, dict):
        return value
    return {}


def load_config(path: str | Path = "config.toml") -> DemoConfig:
    config_path = Path(path)
    with config_path.open("rb") as f:
        data = tomllib.load(f)

    session = _section(data, "session")
    endpoint = _section(data, "endpoint")

    cfg = DemoConfig(raw=data)
    # Prefer environment variables so paid credentials never need to be written
    # into benchmark configs or copied into result directories.
    cfg.api_key = os.environ.get("DOUBAO_API_KEY") or cfg.api_key
    cfg.search_api_key = os.environ.get("DOUBAO_SEARCH_API_KEY") or cfg.search_api_key
    cfg.model = session.get("model") or cfg.model
    cfg.instructions = session.get("instructions") or cfg.instructions
    cfg.speaker = session.get("speaker") or cfg.speaker
    cfg.asr_format = session.get("asr_format") or cfg.asr_format
    cfg.tts_format = session.get("tts_format") or cfg.tts_format
    cfg.enable_tools = bool(session.get("enable_tools", cfg.enable_tools))
    cfg.endpoint_url = endpoint.get("url") or cfg.endpoint_url
    return cfg
