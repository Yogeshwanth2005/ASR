"""Cloud upload helpers: which local files a Modal run needs, and where they land remotely."""
from __future__ import annotations

import json
from pathlib import Path

SPLIT_FILES = ('train.jsonl', 'val.jsonl', 'split_report.json')


def files_to_upload(root: Path, data_dir: Path) -> list[tuple[Path, str]]:
    """Return (local_path, remote_path) pairs for a split folder and its referenced audio.

    Remote paths are POSIX paths relative to ``root/private_outputs``. Audio paths in the JSONL
    rows are relative to ``root``; each must stay inside ``root/private_outputs`` and exist.
    """
    root = Path(root).resolve()
    private = root / 'private_outputs'
    split_dir = (root / data_dir).resolve()
    pairs: dict[str, Path] = {}

    for name in SPLIT_FILES:
        local = split_dir / name
        if not local.is_file():
            raise FileNotFoundError(f'missing split file: {local}')
        pairs[_remote(private, local)] = local

    for name in ('train.jsonl', 'val.jsonl'):
        for row in _rows(split_dir / name):
            audio = (root / row['audio_path']).resolve()
            if not audio.is_relative_to(private):
                raise ValueError(f'audio_path escapes private_outputs: {row["audio_path"]!r}')
            if not audio.is_file():
                raise FileNotFoundError(f'referenced audio is missing: {audio}')
            pairs[_remote(private, audio)] = audio

    return [(pairs[remote], remote) for remote in sorted(pairs)]


def _remote(private: Path, local: Path) -> str:
    return local.relative_to(private).as_posix()


def _rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows
