"""Run Whisper tiny/base fine-tuning on a Modal T4 GPU, writing runs to the `tanglish-asr` volume.

Usage (run from the repo root; uploading audio needs the project owner's approval):
    modal run experiments/modal_finetune.py::upload --data-dir private_outputs/finetune_data_v1
    modal run experiments/modal_finetune.py::main --model tiny --run-name tiny-smoke --smoke
    modal run experiments/modal_finetune.py::main --model tiny --run-name tiny-v1
"""
import json
import re
from pathlib import Path

import modal

from tanglish_asr.cloud import files_to_upload

REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = Path('/root/asr')
RUN_NAME_PATTERN = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]*')

app = modal.App('tanglish-whisper-finetune')
volume = modal.Volume.from_name('tanglish-asr', create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version='3.11')
    .pip_install_from_requirements('requirements-modal.txt')
    .add_local_python_source('tanglish_asr')
)


@app.function(image=image, gpu='T4', timeout=6 * 3600, retries=modal.Retries(max_retries=3),
              volumes={str(REMOTE_ROOT / 'private_outputs'): volume})
def train_remote(model: str, run_name: str, data_dir: str, epochs: int, smoke: bool) -> dict:
    from tanglish_asr.finetune import TrainConfig, train

    if smoke:
        epochs, max_train, max_val = 1, 64, 16
    else:
        max_train, max_val = None, None
    config = TrainConfig(
        model=model,
        root=REMOTE_ROOT,
        # finetune.train opens data_dir relative to the process cwd, so pass it absolute.
        data_dir=REMOTE_ROOT / data_dir,
        output_dir=Path('private_outputs/runs') / run_name,
        epochs=epochs,
        num_workers=4,
        max_train_samples=max_train,
        max_val_samples=max_val,
        resume=True,
    )
    summary = train(config, on_checkpoint=volume.commit)
    volume.commit()
    return summary


@app.local_entrypoint()
def upload(data_dir: str = 'private_outputs/finetune_data_v1') -> None:
    pairs = files_to_upload(REPO_ROOT, Path(data_dir))
    total = 0
    with volume.batch_upload(force=True) as batch:
        for local_path, remote_path in pairs:
            batch.put_file(local_path, remote_path)
            total += local_path.stat().st_size
    print(f'uploaded {len(pairs)} files, {total / 1e6:.1f} MB')


@app.local_entrypoint()
def main(model: str, run_name: str, data_dir: str = 'private_outputs/finetune_data_v1',
         epochs: int = 8, smoke: bool = False) -> None:
    if not RUN_NAME_PATTERN.fullmatch(run_name):
        raise SystemExit(f'run_name must match [A-Za-z0-9][A-Za-z0-9_-]*, got {run_name!r}')
    summary = train_remote.remote(model, run_name, data_dir, epochs, smoke)
    print(json.dumps(summary, allow_nan=False))
