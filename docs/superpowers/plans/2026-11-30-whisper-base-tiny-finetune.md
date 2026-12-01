# Whisper Tiny and Base Full Fine-Tuning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fully fine-tune `openai/whisper-tiny` and `openai/whisper-base` on the drafted IndicVoices Tanglish clips so they write Roman-script Tanglish, training on a Modal GPU, and report WER/CER against the untuned models.

**Architecture:** A stdlib step turns the draft sheets into speaker-separated `train.jsonl` and `val.jsonl`. Small modules in `src/tanglish_asr/` handle data, scoring and a resumable training loop, all testable offline with a tiny random model. A thin Modal script uploads only the referenced audio and runs the same trainer on a GPU.

**Tech Stack:** Python 3.11, PyTorch, Hugging Face Transformers, `unittest`, Modal.

**Spec:** No separate spec document. Requirements come from the project conversation of 2026-11-30 and from `docs/roman_tanglish_annotation_policy.md`, `CONTRIBUTING.md` and `README.md`.

## Global Constraints

- Python `>=3.11,<3.12`, in `.venv`.
- Pins: `torch==2.14.1`, `numpy==2.4.6`, `transformers==5.19.0`, `tokenizers==0.23.3`, `safetensors==0.8.0`, `huggingface_hub==2.2.0`, `modal==1.5.1`.
- Models: only `openai/whisper-tiny` and `openai/whisper-base`. Full fine-tune with `conv1` and `conv2` frozen. No LoRA.
- Whisper prompt for training **and** inference: language `ta`, task `transcribe`, no timestamps.
- Every output goes inside `private_outputs/`. A run never overwrites an earlier run.
- Audio, transcripts and model weights never enter git. The repo is public: no transcript text or speaker IDs in docs, tests, commits or PRs.
- Open every text file with an explicit encoding (`utf-8`; `utf-8-sig` for CSVs). The machine is Windows.
- References are machine drafts. Every report says so unless a human approved the clip.
- Tests run offline: `.venv\Scripts\python.exe -m unittest discover -s tests`. Torch tests raise `unittest.SkipTest` if torch or transformers is missing.
- Do not modify `experiments/train_whisper_small_aligned.py` or `experiments/evaluate_whisper_checkpoint.py`.
- Never commit on `main`.

## Data facts (measured 2026-11-30)

| Item | Value |
|---|---|
| Dataset folder | `private_outputs/Indic Voices` |
| Draft sheets | `transcription/batches/pilot/pilot_100_drafts.csv`, `transcription/batches/train/train_001..021_drafts.csv` |
| Draft columns used | `clip_id`, `roman_transcript`, `audio_issue` |
| Manifest (same name without `_drafts`) | `clip_id`, `audio_path` (relative to dataset folder), `duration_s`, `speaker_id`, `recording_id` |
| Drafted clips / with audio | 3,250 / 3,192 |
| With audio and `audio_issue == none` | 2,616 clips, 6.47 h, 1,175 speakers |
| Clip length | 3.0 to 24.8 s |
| Drafted speakers also in dev or test | 0 |
| Human-approved drafts | 0 |

`index.csv` and the batch README are stale. Do not read them; glob the draft sheets.

## Decisions to confirm before execution

1. **Excluded clips:** anything with `audio_issue` other than `none` (policy rule 7: cut or unclear audio stays pending), a `[` marker, or no audio.
2. **Validation set:** about 10% of clean audio, speaker- and recording-separated, taken from the drafted train clips. Dev has no Roman drafts in the batch sheets.
3. **What the scores mean:** WER on unreviewed drafts measures agreement with the drafting model, not accuracy. Task 6 includes a human review of 100 validation clips for a real number.
4. **No final test:** a test-split evaluation needs human Roman transcripts and is outside this plan.
5. **IndicVoices' own transcripts are not used:** the candidate CSVs hold published Tamil-script text and an automatic `roman_draft` for every clip. Its spelling differs widely from the drafts (WER 0.59, CER 0.20 between them).
6. **Upload permission:** `CONTRIBUTING.md` says not to upload recordings elsewhere. The project owner must approve the Modal upload in Task 6.
7. **Provenance:** `existing_drafts_provenance.csv` still has `<TO_BE_FILLED>` fields for the pilot and batches 001-002. Fill them truthfully or report them as unknown.

## Review Focus

1. A Modal job is preempted or times out mid-epoch: rerunning resumes from the last complete epoch (Task 4).
2. Splits are rebuilt, then an old run is resumed: the trainer refuses (Task 4).
3. A draft sheet and its manifest disagree, or a clip appears in two batches: the build stops and names the clip (Task 1).
4. The review CSV is edited in Excel and a row is `approved` with no reviewer or time zone: scoring stops with a clear error (Task 3).
5. Upload is rerun, or the data folder holds private sheets: only referenced WAVs and the three split files are sent (Task 5).

## File Structure

| File | Responsibility |
|---|---|
| `src/tanglish_asr/indicvoices.py` | Load drafts, filter, split by speaker, write splits |
| `src/tanglish_asr/whisper_data.py` | Audio loading, dataset, collator, processor and model setup |
| `src/tanglish_asr/whisper_eval.py` | Transcribe a split and score it |
| `src/tanglish_asr/finetune.py` | Training loop, checkpoints, resume |
| `src/tanglish_asr/cloud.py` | List the files to upload |
| `experiments/modal_finetune.py` | Modal app: upload and train |
| `requirements-modal.txt` | Pins for the Modal image |
| `tests/whisper_stubs.py` | Tiny random model and stub helpers |

---

### Task 0: Branch and environment

**Files:** none committed.

- [ ] **Step 1: Create the branch**

Run: `git checkout -b yogeshwanth/whisper-tiny-base-finetune`

- [ ] **Step 2: Create the environment**

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements-lock.txt -r requirements-training.txt modal==1.5.1
uv pip install --python .venv\Scripts\python.exe --no-deps -e .
```

If a pin has no Windows build, stop and report which one. Do not change pins without asking.

- [ ] **Step 3: Verify the baseline**

Run: `.venv\Scripts\python.exe -m unittest discover -s tests`
Expected: `Ran 28 tests` and `OK`.

---

### Task 1: Build speaker-separated splits

**Files:**
- Create: `src/tanglish_asr/indicvoices.py`
- Test: `tests/test_indicvoices.py`

**Interfaces:**
- Consumes: `tanglish_asr.common.sha256(path) -> str` for the split-file hashes only. The ordering hashes below are over strings: use `hashlib.sha256(text.encode("utf-8")).hexdigest()`.
- Reads: `<dataset_dir>/dev_candidates.csv` and `<dataset_dir>/test_candidates.csv` (`speaker_id` column) for the speaker-overlap check.
- Produces:
  - `load_drafts(dataset_dir: Path) -> list[dict]` with keys `clip_id: str`, `text: str` (stripped, otherwise verbatim), `audio_issue: str`, `audio_file: Path`, `duration_s: float`, `speaker_id: str`, `recording_id: str`
  - `filter_rows(rows) -> tuple[list[dict], dict[str, int]]`; each excluded row counts once, under the first matching reason in this order: `missing_audio`, `audio_issue`, `bracket_marker`, `empty_text`, `non_latin`, `too_long` (> 30 s), `bad_audio_format` (not 16 kHz mono 16-bit)
  - `split_rows(rows, val_fraction: float = 0.10, seed: int = 42) -> tuple[list[dict], list[dict]]`
  - `build_splits(dataset_dir: Path, output_dir: Path, root: Path, val_fraction: float = 0.10, seed: int = 42) -> dict`
  - JSONL row: `clip_id`, `audio_path` (relative to `root`, forward slashes), `text`, `duration_s`, `speaker_id`, `recording_id`, `reference_status: "machine_draft"`
  - CLI: `python -m tanglish_asr.indicvoices --dataset_dir DIR --output_dir DIR [--val_fraction 0.10] [--seed 42]` (root is the current directory); prints the report as JSON

- [ ] **Step 1: Write the failing tests**

The helper `make_dataset(root, clips)` writes `private_outputs/data/transcription/batches/train/train_001.csv` and `train_001_drafts.csv`, a silent WAV per clip (skipped when `audio=False`), and `dev_candidates.csv` / `test_candidates.csv` with a `speaker_id` column. `clip(id, speaker, recording, text="naan office-ku varen", issue="none", seconds=4.0, audio=True)` builds one entry. `row(...)` builds an in-memory loaded row with the same defaults.

```python
def test_filter_counts_each_excluded_clip_once(self):
    kept, excluded = filter_rows(load_drafts(self.dataset([
        clip('a', 's1', 'r1'), clip('b', 's2', 'r2', audio=False, issue='unclear'),
        clip('c', 's3', 'r3', issue='cut_end'), clip('d', 's4', 'r4', text='naan [unclear] varen'),
        clip('e', 's5', 'r5', text='நான் varen'), clip('f', 's6', 'r6', text='  ')])))
    self.assertEqual([r['clip_id'] for r in kept], ['a'])
    self.assertEqual(excluded, {'missing_audio': 1, 'audio_issue': 1, 'bracket_marker': 1,
                                'non_latin': 1, 'empty_text': 1})

def test_wrong_audio_format_is_excluded(self):
    # one clip whose WAV is rewritten at 8 kHz after make_dataset
    self.assertEqual(excluded, {'bad_audio_format': 1})

def test_split_never_shares_speakers_or_recordings(self):
    rows = [row(f'c{i}', speaker=f's{i//2}', recording=f'r{(i+1)//2}') for i in range(40)]
    rows += [row(f'd{i}', speaker=f't{i}', recording=f'q{i}') for i in range(40)]
    train, val = split_rows(rows)
    for key in ('speaker_id', 'recording_id'):
        self.assertFalse({r[key] for r in train} & {r[key] for r in val})
    self.assertEqual(len(train) + len(val), len(rows))
    self.assertTrue(train and val)

def test_split_is_deterministic_and_independent_of_row_order(self):
    self.assertEqual({r['clip_id'] for r in split_rows(rows)[1]},
                     {r['clip_id'] for r in split_rows(rows[::-1])[1]})

def test_split_with_a_single_group_fails(self):
    with self.assertRaises(ValueError):
        split_rows([row('a', speaker='s', recording='r'), row('b', speaker='s', recording='r')])

def test_mismatched_ids_name_the_clip(self):
    # the drafts sheet has an extra clip 'zz' that the manifest lacks
    with self.assertRaisesRegex(ValueError, 'zz'):
        load_drafts(dataset_dir)

def test_clip_in_two_batches_fails(self):
    # clip 'dupclip' is listed in train_001 and train_002
    with self.assertRaisesRegex(ValueError, 'dupclip'):
        load_drafts(dataset_dir)

def test_speaker_also_in_dev_or_test_fails(self):
    with self.assertRaisesRegex(ValueError, 'dev'):
        build_splits(dataset_with_dev_speaker, output, root)

def test_build_writes_splits_report_and_review_sheet(self):
    report = build_splits(dataset_dir, output, root)
    first = json.loads((output / 'train.jsonl').read_text(encoding='utf-8').splitlines()[0])
    self.assertEqual(first['reference_status'], 'machine_draft')
    self.assertTrue(first['audio_path'].startswith('private_outputs/'))
    self.assertTrue((root / first['audio_path']).is_file())
    self.assertEqual(report['train_clips'] + report['val_clips'], report['kept'])
    with (output / 'val_review.csv').open(encoding='utf-8-sig', newline='') as stream:
        review = list(csv.DictReader(stream))
    self.assertEqual(len(review), report['val_clips'])
    self.assertEqual({r['review_status'] for r in review}, {'pending'})

def test_build_refuses_existing_output_or_outside_private_outputs(self):
    for bad in (existing_dir, root / 'elsewhere'):
        with self.assertRaises(ValueError):
            build_splits(dataset_dir, bad, root)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv\Scripts\python.exe -m unittest tests.test_indicvoices -v`
Expected: errors, `No module named 'tanglish_asr.indicvoices'`.

- [ ] **Step 3: Implement `src/tanglish_asr/indicvoices.py`**

Stdlib only. Group clips by connected components over speaker and recording (union-find). Order groups by `sha256(f"{seed}:{smallest clip_id}")`, move groups to validation until it holds at least `val_fraction` of total seconds, and require at least one group on each side.

Report keys: `kept`, `excluded`, `train_clips`, `val_clips`, `train_hours`, `val_hours`, `train_speakers`, `val_speakers`, `seed`, `val_fraction`, `train_sha256`, `val_sha256`, `reference_status`. Save it as `split_report.json`.

`val_review.csv` columns: `clip_id`, `audio_path`, `duration_s`, `draft_text`, `corrected_text`, `review_status`, `reviewer`, `reviewed_at`. Order rows by `sha256(f"{seed}:{clip_id}")`, so the first N rows are a random sample.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv\Scripts\python.exe -m unittest tests.test_indicvoices -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```powershell
git add src/tanglish_asr/indicvoices.py tests/test_indicvoices.py
git commit -m "feat: build speaker-separated IndicVoices splits"
```

---

### Task 2: Whisper data and model setup

**Files:**
- Create: `src/tanglish_asr/whisper_data.py`, `tests/whisper_stubs.py`
- Test: `tests/test_whisper_data.py`

**Interfaces:**
- Consumes: the JSONL row format from Task 1
- Produces:
  - `LANGUAGE = "ta"`, `TASK = "transcribe"`, `START_TOKEN = 50258`, `MAX_LABEL_TOKENS = 448`
  - `read_split(path: Path) -> list[dict]`
  - `load_wav(path: Path) -> numpy.ndarray` (float32 in [-1, 1])
  - `SpeechDataset(records: list[dict], root: Path, feature_extractor, encode: Callable[[str], list[int]])`; item: `{"input_features": Tensor[80, 3000], "labels": list[int], "clip_id": str}`, where `labels = encode(text)[1:]`
  - `collate(items: list[dict]) -> dict` with `input_features: Tensor[B, 80, 3000]` and `labels: LongTensor[B, L]` padded with `-100`
  - `load_processor(model_id: str) -> WhisperProcessor` with the tokenizer prefix set to `LANGUAGE`/`TASK`
  - `prepare_model(model) -> model`: freeze `model.model.encoder.conv1` and `conv2`; set `generation_config.language`, `.task`, `forced_decoder_ids = None`, `suppress_tokens = []` (the default list suppresses symbols such as `+` and `:`, which appear in the drafts; it does not touch the in-word hyphen of `office-ku`. This matches `experiments/train_whisper_small_aligned.py`)
  - In `tests/whisper_stubs.py`: `tiny_model()`, `stub_encode(text) -> list[int]`, `write_split(root, name, count) -> Path`

- [ ] **Step 1: Write the stubs**

```python
def tiny_model():
    config = WhisperConfig(vocab_size=51865, d_model=16, encoder_layers=1, decoder_layers=1,
                           encoder_attention_heads=2, decoder_attention_heads=2,
                           encoder_ffn_dim=32, decoder_ffn_dim=32, decoder_start_token_id=50258,
                           pad_token_id=50257, bos_token_id=50257, eos_token_id=50257)
    return WhisperForConditionalGeneration(config)

def stub_encode(text):
    return [50258, 50287, 50359, 50363, *(ord(c) for c in text), 50257]
```

`write_split` writes `count` one-second WAVs under `root/private_outputs/data/` and a matching `<name>.jsonl` next to them. Tests use the real `WhisperFeatureExtractor()`, which needs no download.

- [ ] **Step 2: Write the failing tests**

```python
def test_labels_drop_only_the_start_token(self):
    item = SpeechDataset(records, root, WhisperFeatureExtractor(), stub_encode)[0]
    self.assertEqual(item['labels'], stub_encode(records[0]['text'])[1:])
    self.assertEqual(tuple(item['input_features'].shape), (80, 3000))

def test_shifted_decoder_input_matches_the_inference_prompt(self):
    batch = collate([dataset[0]])
    shifted = shift_tokens_right(batch['labels'], 50257, 50258)
    self.assertEqual(shifted[0, :4].tolist(), [50258, 50287, 50359, 50363])

def test_collate_pads_labels_with_ignore_index(self):
    batch = collate([short_item, long_item])
    self.assertEqual(batch['labels'].shape[1], len(long_item['labels']))
    self.assertEqual(batch['labels'][0, len(short_item['labels']):].unique().tolist(), [-100])

def test_encoder_without_start_token_is_rejected(self):
    with self.assertRaises(ValueError):
        SpeechDataset(records, root, extractor, lambda text: [1, 2])[0]

def test_overlong_transcript_names_the_clip(self):
    with self.assertRaisesRegex(ValueError, records[0]['clip_id']):
        SpeechDataset(records, root, extractor, lambda text: [50258] + [1] * 449)[0]

def test_wrong_sample_rate_is_rejected(self):
    with self.assertRaises(ValueError):
        load_wav(eight_khz_wav)

def test_prepare_model_freezes_convolutions(self):
    model = prepare_model(tiny_model())
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    self.assertTrue(all('conv' in n or 'encoder.embed_positions' in n for n in frozen))
    self.assertFalse(model.model.encoder.conv1.weight.requires_grad)
    self.assertFalse(model.model.encoder.conv2.weight.requires_grad)
    self.assertEqual(model.generation_config.language, 'ta')
    self.assertEqual(model.generation_config.suppress_tokens, [])
```

(Whisper itself fixes the encoder position embeddings.)

- [ ] **Step 3: Run to verify they fail**

Run: `.venv\Scripts\python.exe -m unittest tests.test_whisper_data -v`
Expected: errors, module not found.

- [ ] **Step 4: Implement `src/tanglish_asr/whisper_data.py`**

- [ ] **Step 5: Run to verify they pass**

Run: `.venv\Scripts\python.exe -m unittest tests.test_whisper_data -v`
Expected: all PASS.

- [ ] **Step 6: Check the real tokenizer (needs internet, once)**

Run: `.venv\Scripts\python.exe -c "from tanglish_asr.whisper_data import load_processor; print(load_processor('openai/whisper-tiny').tokenizer('naan varen').input_ids[:4])"`
Expected: `[50258, 50287, 50359, 50363]`

- [ ] **Step 7: Commit**

```powershell
git add src/tanglish_asr/whisper_data.py tests/whisper_stubs.py tests/test_whisper_data.py
git commit -m "feat: add Whisper dataset and model setup"
```

---

### Task 3: Evaluation

**Files:**
- Create: `src/tanglish_asr/whisper_eval.py`
- Test: `tests/test_whisper_eval.py`

**Interfaces:**
- Consumes: `read_split`, `load_wav`, `load_processor`, `prepare_model`; `evaluate.score_pairs`, `evaluate.check_review`, `evaluate.script_stats`, `normalize.cleanup`
- Produces:
  - `generate_texts(model, processor, input_features) -> list[str]`: greedy, `language="ta"`, `task="transcribe"`, `max_new_tokens=440`, no repetition penalty (repetitions are real speech under policy rule 1)
  - `load_reviews(path: Path, records: list[dict]) -> dict[str, str]`: approved clip ID to reference (`corrected_text`, or `draft_text` if empty)
  - `score_split(records: list[dict], hypotheses: list[str], reviews: dict[str, str] | None = None) -> dict` with keys `clips`, `machine_draft_all: {"raw", "cleaned"}`, `human_reviewed: None | {"clips", "raw", "cleaned"}`, `roman_compliant_fraction`
  - CLI: `python -m tanglish_asr.whisper_eval --model ID_OR_DIR --split FILE --output_json FILE [--review_csv FILE] [--root .] [--batch_size 8]`; the JSON also stores `model`, `split_sha256` and each clip's `clip_id` and `prediction`

- [ ] **Step 1: Write the failing tests**

`record(clip_id, text)` builds a split row.

```python
def test_scores_raw_and_cleaned_separately(self):
    result = score_split([record('a', 'Naan varen.')], ['naan varen'])
    self.assertEqual(result['machine_draft_all']['cleaned']['wer'], 0)
    self.assertEqual(result['machine_draft_all']['raw']['wer'], 1.0)
    self.assertIsNone(result['human_reviewed'])

def test_human_scores_use_only_approved_references(self):
    records = [record('a', 'naan varen'), record('b', 'sari okay')]
    result = score_split(records, ['naan poren', 'sari okay'], {'a': 'naan poren'})
    self.assertEqual(result['human_reviewed']['clips'], 1)
    self.assertEqual(result['human_reviewed']['cleaned']['wer'], 0)
    self.assertEqual(result['machine_draft_all']['cleaned']['wer'], 0.25)

def test_tamil_script_output_is_not_roman_compliant(self):
    self.assertEqual(score_split([record('a', 'naan')], ['நான்'])['roman_compliant_fraction'], 0)

def test_hypothesis_count_must_match(self):
    with self.assertRaises(ValueError):
        score_split([record('a', 'naan')], [])

def test_pending_and_rejected_rows_are_ignored(self):
    for status in ('pending', 'rejected'):
        self.assertEqual(load_reviews(self.sheet(status=status), self.records), {})

def test_empty_correction_keeps_the_draft(self):
    self.assertEqual(load_reviews(self.sheet(corrected=''), self.records), {'a': 'naan varen'})

def test_approved_row_needs_reviewer_and_timezone(self):
    for kwargs in ({'reviewer': ''}, {'reviewed_at': '2026-12-01T10:00:00'}, {'reviewed_at': ''}):
        with self.assertRaises(ValueError):
            load_reviews(self.sheet(**kwargs), self.records)

def test_stale_unknown_or_misspelled_rows_fail(self):
    for kwargs in ({'draft': 'changed'}, {'clip_id': 'zz'}, {'status': 'aproved'}):
        with self.assertRaises(ValueError):
            load_reviews(self.sheet(**kwargs), self.records)
```

`self.records` is `[record('a', 'naan varen')]`. `self.sheet(...)` writes a one-row `val_review.csv` with `utf-8-sig` (as Excel saves it) and returns its path. Defaults: clip `a`, draft `naan varen`, status `approved`, empty correction, a reviewer and a time-zone-aware timestamp.

- [ ] **Step 2: Run to verify they fail**

Run: `.venv\Scripts\python.exe -m unittest tests.test_whisper_eval -v`
Expected: errors, module not found.

- [ ] **Step 3: Implement `src/tanglish_asr/whisper_eval.py`**

The CLI refuses an `output_json` that exists or is outside `private_outputs/`, uses CUDA if available, and calls `prepare_model` so the untuned baseline gets the same prompt settings.

- [ ] **Step 4: Run to verify they pass**

Run: `.venv\Scripts\python.exe -m unittest tests.test_whisper_eval -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```powershell
git add src/tanglish_asr/whisper_eval.py tests/test_whisper_eval.py
git commit -m "feat: score Whisper transcripts with review-aware metrics"
```

---

### Task 4: Resumable trainer

**Files:**
- Create: `src/tanglish_asr/finetune.py`
- Test: `tests/test_finetune.py`

**Interfaces:**
- Consumes: `SpeechDataset`, `collate`, `read_split`, `load_processor`, `prepare_model`, `generate_texts`, `score_pairs`, `cleanup`, `common.sha256`
- Produces:
  - `MODELS = {"tiny": "openai/whisper-tiny", "base": "openai/whisper-base"}`
  - `resolve_model(name: str) -> str` (anything else raises `ValueError`; there is no fallback model)
  - `TrainConfig` dataclass: `model: str`, `root: Path`, `data_dir: Path`, `output_dir: Path`, `epochs: int = 8`, `batch_size: int = 16`, `grad_accum: int = 1`, `learning_rate: float = 1e-5`, `weight_decay: float = 0.01`, `warmup_fraction: float = 0.1`, `patience: int = 3`, `seed: int = 42`, `num_workers: int = 0`, `max_train_samples: int | None = None`, `max_val_samples: int | None = None`, `resume: bool = False`
  - `Components` dataclass: `model`, `feature_extractor`, `encode: Callable[[str], list[int]]`, `transcribe: Callable[[model, Tensor], list[str]]`, `save: Callable[[Path], None]` (writes model and processor)
  - `load_components(model_id: str) -> Components`
  - `train(config: TrainConfig, components: Components | None = None, on_checkpoint: Callable[[], None] = lambda: None) -> dict` returning `epochs_run`, `best_val_wer`, `best_epoch`
  - CLI: `python -m tanglish_asr.finetune --model {tiny,base} --data_dir DIR --output_dir DIR`, plus one flag per remaining `TrainConfig` field (root is the current directory)

Run directory: `run_config.json` (config, model ID, model commit hash, train and val SHA-256, torch and transformers versions), `metrics.jsonl` (`epoch`, `train_loss`, `val_loss`, `val_wer`, `val_cer`, `learning_rate`, `seconds`), `best_model/`, `last/training_state.pt`.

- [ ] **Step 1: Write the failing tests**

`self.config(**overrides)` builds a config over `write_split` data (4 train, 2 val, batch 2, output `self.out`). `self.components()` wraps `tiny_model()`, the real feature extractor, `stub_encode`, a `transcribe` that always returns `'x'` per clip, and a `save` that writes `saved.txt`. `interrupt` raises `KeyboardInterrupt`.

```python
def test_only_tiny_and_base_are_accepted(self):
    self.assertEqual(resolve_model('base'), 'openai/whisper-base')
    for bad in ('small', 'openai/whisper-base', ''):
        with self.assertRaises(ValueError):
            resolve_model(bad)

def test_run_writes_checkpoints_metrics_and_provenance(self):
    train(self.config(epochs=2), self.components())
    self.assertTrue((self.out / 'best_model' / 'saved.txt').is_file())
    self.assertTrue((self.out / 'last' / 'training_state.pt').is_file())
    self.assertEqual([m['epoch'] for m in self.metrics()], [1, 2])
    self.assertIn('train_sha256', json.loads((self.out / 'run_config.json').read_text(encoding='utf-8')))

def test_training_changes_decoder_weights_but_not_convolutions(self):
    parts = self.components()
    decoder = parts.model.model.decoder.layers[0].fc1.weight
    conv = parts.model.model.encoder.conv1.weight
    before = decoder.detach().clone(), conv.detach().clone()
    train(self.config(epochs=2, learning_rate=1e-2), parts)
    self.assertFalse(torch.equal(before[0], decoder.detach().cpu()))
    self.assertTrue(torch.equal(before[1].cpu(), conv.detach().cpu()))

def test_stops_after_patience_without_improvement(self):
    result = train(self.config(epochs=10, patience=2), self.components())
    self.assertEqual((result['epochs_run'], result['best_epoch']), (3, 1))

def test_resume_continues_after_the_last_complete_epoch(self):
    with self.assertRaises(KeyboardInterrupt):
        train(self.config(epochs=3), self.components(), on_checkpoint=interrupt)
    train(self.config(epochs=3, resume=True), self.components())
    self.assertEqual([m['epoch'] for m in self.metrics()], [1, 2, 3])

def test_resume_restores_the_saved_weights(self):
    with self.assertRaises(KeyboardInterrupt):
        train(self.config(epochs=2), self.components(), on_checkpoint=interrupt)
    saved = torch.load(self.out / 'last' / 'training_state.pt',
                       map_location='cpu', weights_only=False)['model']
    fresh, seen = self.components(), {}
    def capture_first_forward(model, args):
        if not seen:
            seen.update({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    fresh.model.register_forward_pre_hook(capture_first_forward)
    train(self.config(epochs=2, resume=True), fresh)
    self.assertTrue(all(torch.equal(saved[k], seen[k]) for k in saved))

def test_resume_refuses_changed_data(self):
    train(self.config(epochs=1), self.components())
    self.append_row_to_train_split()
    with self.assertRaisesRegex(ValueError, 'train_sha256'):
        train(self.config(epochs=2, resume=True), self.components())

def test_finished_run_is_not_retrained(self):
    train(self.config(epochs=1), self.components())
    train(self.config(epochs=1, resume=True), self.components())
    self.assertEqual(len(self.metrics()), 1)

def test_resume_without_saved_state_starts_fresh(self):
    self.assertEqual(train(self.config(epochs=1, resume=True), self.components())['epochs_run'], 1)

def test_resume_after_crash_before_first_state_starts_over(self):
    # simulates preemption after the epoch-1 metrics line but before training_state.pt
    with self.assertRaises(KeyboardInterrupt):
        train(self.config(epochs=1), self.components(), on_checkpoint=interrupt)
    (self.out / 'last' / 'training_state.pt').unlink()
    train(self.config(epochs=1, resume=True), self.components())
    self.assertEqual([m['epoch'] for m in self.metrics()], [1])

def test_existing_or_outside_output_is_refused(self):
    self.out.mkdir(parents=True)
    with self.assertRaises(ValueError):
        train(self.config(), self.components())
    with self.assertRaises(ValueError):
        train(self.config(output_dir=self.root / 'elsewhere'), self.components())

def test_non_finite_loss_stops_the_run(self):
    parts = self.components()
    with torch.no_grad():
        parts.model.model.decoder.layers[0].fc1.weight.fill_(float('nan'))
    with self.assertRaises(RuntimeError):
        train(self.config(), parts)
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv\Scripts\python.exe -m unittest tests.test_finetune -v`
Expected: errors, module not found.

- [ ] **Step 3: Implement `src/tanglish_asr/finetune.py`**

- `train` calls `prepare_model` on the model it is given.
- AdamW over trainable parameters; linear warmup and decay; gradient clip 1.0; `drop_last=False`.
- On CUDA: `torch.autocast("cuda", dtype=torch.float16)` with `torch.amp.GradScaler`. On CPU: float32.
- Seed each epoch with `seed + epoch`, including the shuffle generator, so a resumed run sees the same order.
- Write `run_config.json` before the first epoch.
- After each epoch, in this order: validation loss and cleaned WER/CER; save `best_model/` when WER improves; append the metrics line; write `training_state.pt` (model, optimizer, scheduler, scaler, epoch, best WER, best epoch, stale count, finished flag) to a temporary file and `os.replace` it; call `on_checkpoint()`. The state file is the commit point.
- On resume, first check that `model`, `train_sha256`, `val_sha256`, `batch_size`, `grad_accum`, `learning_rate` and `seed` match `run_config.json`; the error names the mismatched key. Then drop any `metrics.jsonl` lines whose epoch is past the saved state (all of them when there is no state yet), so a crash between the two writes leaves no duplicate or orphan line. Then, if the state is finished, return its summary.
- `finished` is true when the epoch limit or patience is reached.

- [ ] **Step 4: Run the whole suite**

Run: `.venv\Scripts\python.exe -m unittest discover -s tests`
Expected: `OK`.

- [ ] **Step 5: Commit**

```powershell
git add src/tanglish_asr/finetune.py tests/test_finetune.py
git commit -m "feat: add resumable Whisper tiny/base trainer"
```

---

### Task 5: Modal job

**Files:**
- Create: `src/tanglish_asr/cloud.py`, `experiments/modal_finetune.py`, `requirements-modal.txt`
- Modify: `README.md` (add a "Fine-tuning Whisper tiny and base" section with the Task 6 commands; correct the intro, which says the base model is Whisper-small with LoRA)
- Test: `tests/test_cloud.py`

**Interfaces:**
- Consumes: `finetune.TrainConfig`, `finetune.train`, the split folder from Task 1
- Produces: `files_to_upload(root: Path, data_dir: Path) -> list[tuple[Path, str]]`, pairs of local path and POSIX path relative to `root/private_outputs`

- [ ] **Step 1: Write the failing tests**

The fixture has `data_dir = root/private_outputs/splits` (the three split files plus `val_review.csv`) and audio in `root/private_outputs/data/` (`a.wav`, `b.wav` referenced; `c.wav` and a candidates CSV not referenced).

```python
def test_lists_only_split_files_and_referenced_audio(self):
    remote = sorted(r for _, r in files_to_upload(self.root, self.data_dir))
    self.assertEqual(remote, ['data/a.wav', 'data/b.wav', 'splits/split_report.json',
                              'splits/train.jsonl', 'splits/val.jsonl'])

def test_missing_audio_stops_the_upload(self):
    (self.root / 'private_outputs/data/a.wav').unlink()
    with self.assertRaises(FileNotFoundError):
        files_to_upload(self.root, self.data_dir)

def test_audio_outside_private_outputs_is_refused(self):
    self.point_first_row_at('private_outputs/../secret.wav')
    with self.assertRaises(ValueError):
        files_to_upload(self.root, self.data_dir)
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv\Scripts\python.exe -m unittest tests.test_cloud -v`
Expected: errors, module not found.

- [ ] **Step 3: Implement `files_to_upload` in `src/tanglish_asr/cloud.py`**, checking that each path stays inside `private_outputs/` before checking that it exists. Rerun; expected PASS.

- [ ] **Step 4: Write `requirements-modal.txt`** with the six non-Modal pins from Global Constraints.

- [ ] **Step 5: Write `experiments/modal_finetune.py`**

| Setting | Value |
|---|---|
| App name | `tanglish-whisper-finetune` |
| Volume | `modal.Volume.from_name("tanglish-asr", create_if_missing=True)` mounted at `/root/asr/private_outputs` |
| Image | `debian_slim(python_version="3.11")`, `pip_install_from_requirements("requirements-modal.txt")`, `add_local_python_source("tanglish_asr")` |
| Function | `gpu="T4"`, `timeout=6 * 3600`, `retries=modal.Retries(max_retries=3)` |
| Training | `root=/root/asr`, `output_dir=private_outputs/runs/<run_name>`, `resume=True`, `num_workers=4`, `on_checkpoint=volume.commit` |

Entrypoints:
- `upload(data_dir: str)`: `volume.batch_upload(force=True)` with `put_file` for each pair from `files_to_upload`; print the file count and total MB.
- `main(model: str, run_name: str, data_dir: str = "private_outputs/finetune_data_v1", epochs: int = 8, smoke: bool = False)`: `smoke` sets 1 epoch, 64 train and 16 validation samples. Reject a `run_name` not matching `[A-Za-z0-9][A-Za-z0-9_-]*`.

- [ ] **Step 6: Verify the script loads without launching anything**

Run: `.venv\Scripts\python.exe -m modal run experiments/modal_finetune.py::main --help`
Expected: help listing `--model`, `--run-name`, `--data-dir`, `--epochs`, `--smoke`.

- [ ] **Step 7: Run the whole suite and commit**

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests
git add src/tanglish_asr/cloud.py experiments/modal_finetune.py requirements-modal.txt tests/test_cloud.py README.md
git commit -m "feat: run Whisper fine-tuning on Modal"
```

---

### Task 6: Run it and report

**Files:**
- Create: `docs/whisper_tiny_base_results.md` (numbers only, no transcript text or speaker IDs)

All commands run from the repo root, after `$env:PYTHONUTF8 = "1"; $py = ".venv\Scripts\python.exe"`.

- [ ] **Step 1: Build the splits**

Run: `& $py -m tanglish_asr.indicvoices --dataset_dir "private_outputs/Indic Voices" --output_dir private_outputs/finetune_data_v1`
Expected: `kept` 2616; `excluded` `{"missing_audio": 58, "audio_issue": 576}`; `val_hours` about 0.65. If the 91 missing clips have been downloaded since, `kept` is higher and `missing_audio` is absent.

- [ ] **Step 2: Local smoke run on CPU**

Run: `& $py -m tanglish_asr.finetune --model tiny --data_dir private_outputs/finetune_data_v1 --output_dir private_outputs/runs/local_smoke --epochs 3 --batch_size 4 --max_train_samples 16 --max_val_samples 4`
Expected: three metrics lines with `train_loss` falling.

- [ ] **Step 3: Score the untuned baselines**

```powershell
foreach ($m in 'tiny','base') { & $py -m tanglish_asr.whisper_eval --model openai/whisper-$m --split private_outputs/finetune_data_v1/val.jsonl --output_json private_outputs/eval/baseline_$m.json }
```
Expected: two JSON files. A very high WER is normal, since the untuned models mostly write Tamil script.

- [ ] **Step 4: STOP. Get the owner's approval to upload**

State what is sent (the split JSONL files, the report and the referenced WAVs) and where (a Modal Volume), and ask for an explicit yes. Do not continue without it.

- [ ] **Step 5: Upload**

Run: `& $py -m modal run experiments/modal_finetune.py::upload --data-dir private_outputs/finetune_data_v1`
Expected: file count equals kept clips + 3.

- [ ] **Step 6: GPU smoke run, then estimate cost**

```powershell
& $py -m modal run experiments/modal_finetune.py::main --model tiny --run-name tiny_smoke --smoke
& $py -m modal run experiments/modal_finetune.py::main --model tiny --run-name tiny_probe --epochs 1
```
Report seconds per epoch, projected hours for 8 epochs of tiny and base, and cost at the current rate on modal.com/pricing. Get a yes before the full runs.

- [ ] **Step 7: Full runs**

```powershell
& $py -m modal run --detach experiments/modal_finetune.py::main --model tiny --run-name tiny_v1
& $py -m modal run --detach experiments/modal_finetune.py::main --model base --run-name base_v1
```
If a job stops, run the same command again; it resumes. If `val_wer` is still falling at epoch 8, report that and ask before a longer run under a new run name.

- [ ] **Step 8: Download**

```powershell
New-Item -ItemType Directory -Force private_outputs/runs | Out-Null
foreach ($r in 'tiny_v1','base_v1') { & $py -m modal volume get tanglish-asr runs/$r private_outputs/runs/ }
```
Expected: `private_outputs/runs/<run>/best_model/model.safetensors` for both.

- [ ] **Step 9: Human review of the validation sample**

A person listens to the first 100 rows of `val_review.csv`, fills `corrected_text` where needed, and sets `review_status`, `reviewer` and `reviewed_at`. An agent must not fill these fields.

- [ ] **Step 10: Final scoring**

```powershell
foreach ($m in 'tiny','base') {
  & $py -m tanglish_asr.whisper_eval --model private_outputs/runs/${m}_v1/best_model --split private_outputs/finetune_data_v1/val.jsonl --review_csv private_outputs/finetune_data_v1/val_review.csv --output_json private_outputs/eval/${m}_v1.json
  & $py -m tanglish_asr.whisper_eval --model openai/whisper-$m --split private_outputs/finetune_data_v1/val.jsonl --review_csv private_outputs/finetune_data_v1/val_review.csv --output_json private_outputs/eval/baseline_${m}_reviewed.json
}
```

- [ ] **Step 11: Write the results and commit**

`docs/whisper_tiny_base_results.md` holds: split counts, exclusions, run settings, best epoch, and for each of the four models WER/CER (raw and cleaned) on all drafts and on the human-reviewed sample, plus the Roman-script fraction. State that checkpoints were selected on this validation set, so it is not an independent test, and list any unfilled draft provenance.

```powershell
git add docs/whisper_tiny_base_results.md
git commit -m "docs: report Whisper tiny and base fine-tuning results"
```
