"""Offline fixtures for Whisper data tests. Synthetic data only."""
from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np

RATE = 16000


def tiny_model():
    from transformers import WhisperConfig, WhisperForConditionalGeneration

    config = WhisperConfig(vocab_size=51865, d_model=16, encoder_layers=1, decoder_layers=1,
                           encoder_attention_heads=2, decoder_attention_heads=2,
                           encoder_ffn_dim=32, decoder_ffn_dim=32, decoder_start_token_id=50258,
                           pad_token_id=50257, bos_token_id=50257, eos_token_id=50257)
    return WhisperForConditionalGeneration(config)


def stub_encode(text):
    return [50258, 50287, 50359, 50363, *(ord(c) for c in text), 50257]


def write_wav(path: Path, samples, rate: int = RATE, channels: int = 1, width: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as stream:
        stream.setnchannels(channels)
        stream.setsampwidth(width)
        stream.setframerate(rate)
        stream.writeframes(np.asarray(samples, dtype='<i2').tobytes())


def write_split(root: Path, name: str, count: int) -> Path:
    """Write `count` one-second clips and a Task 1 style JSONL under root/private_outputs/data."""
    root = Path(root)
    data_dir = root / 'private_outputs' / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)
    t = np.arange(RATE) / RATE
    tone = (1000 * np.sin(2 * np.pi * 220 * t)).astype('<i2')
    rows = []
    for i in range(count):
        filename = f'{name}_{i:03d}.wav'
        write_wav(data_dir / filename, tone)
        rows.append({
            'clip_id': f'{name}-{i:03d}',
            'audio_path': f'private_outputs/data/{filename}',
            'text': f'naan office-ku varen {i}',
            'duration_s': 1.0,
            'speaker_id': f'{name}-spk-{i}',
            'recording_id': f'{name}-rec-{i}',
            'reference_status': 'machine_draft',
        })
    jsonl_path = data_dir / f'{name}.jsonl'
    with jsonl_path.open('w', encoding='utf-8', newline='') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    return jsonl_path
