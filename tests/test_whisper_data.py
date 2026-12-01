"""Offline tests for Whisper dataset and model setup. Synthetic audio and text only."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import numpy as np
    import torch
    from transformers import WhisperFeatureExtractor
    from transformers.models.whisper.modeling_whisper import shift_tokens_right
except ImportError as error:  # pragma: no cover - depends on the environment
    raise unittest.SkipTest(f'torch/transformers unavailable: {error}')

from tanglish_asr.whisper_data import (MAX_LABEL_TOKENS, START_TOKEN, SpeechDataset, collate,
                                       load_wav, prepare_model, read_split)
from whisper_stubs import stub_encode, tiny_model, write_split, write_wav


class WhisperDataTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.extractor = WhisperFeatureExtractor()
        jsonl = write_split(self.root, 'train', 3)
        self.records = read_split(jsonl)
        self.dataset = SpeechDataset(self.records, self.root, self.extractor, stub_encode)

    def tearDown(self):
        self._tmp.cleanup()

    def test_constants_match_whisper_prompt(self):
        self.assertEqual(START_TOKEN, 50258)
        self.assertEqual(MAX_LABEL_TOKENS, 448)

    def test_read_split_returns_task1_rows(self):
        self.assertEqual(len(self.records), 3)
        self.assertEqual(self.records[0]['clip_id'], 'train-000')
        self.assertTrue(self.records[0]['audio_path'].startswith('private_outputs/'))

    def test_load_wav_returns_float32_in_unit_range(self):
        path = self.root / 'ramp.wav'
        write_wav(path, [0, 16384, -32768, 32767])
        samples = load_wav(path)
        self.assertEqual(samples.dtype, np.float32)
        self.assertTrue(np.all(samples >= -1.0) and np.all(samples <= 1.0))
        self.assertAlmostEqual(float(samples[1]), 0.5, places=4)

    def test_wrong_sample_rate_is_rejected(self):
        path = self.root / 'eight_khz.wav'
        write_wav(path, [0] * 800, rate=8000)
        with self.assertRaises(ValueError):
            load_wav(path)

    def test_stereo_is_rejected(self):
        path = self.root / 'stereo.wav'
        write_wav(path, [0] * 200, channels=2)
        with self.assertRaises(ValueError):
            load_wav(path)

    def test_labels_drop_only_the_start_token(self):
        item = self.dataset[0]
        self.assertEqual(item['labels'], stub_encode(self.records[0]['text'])[1:])
        self.assertEqual(tuple(item['input_features'].shape), (80, 3000))
        self.assertEqual(item['clip_id'], self.records[0]['clip_id'])

    def test_shifted_decoder_input_matches_the_inference_prompt(self):
        batch = collate([self.dataset[0]])
        shifted = shift_tokens_right(batch['labels'], 50257, 50258)
        self.assertEqual(shifted[0, :4].tolist(), [50258, 50287, 50359, 50363])

    def test_collate_pads_labels_with_ignore_index(self):
        short_item = self.dataset[0]
        long_text = 'naan office-ku varen ' * 5
        long_item = {'input_features': short_item['input_features'],
                     'labels': stub_encode(long_text)[1:], 'clip_id': 'long'}
        batch = collate([short_item, long_item])
        self.assertEqual(tuple(batch['input_features'].shape), (2, 80, 3000))
        self.assertEqual(batch['labels'].dtype, torch.long)
        self.assertEqual(batch['labels'].shape[1], len(long_item['labels']))
        self.assertEqual(batch['labels'][0, len(short_item['labels']):].unique().tolist(), [-100])

    def test_encoder_without_start_token_is_rejected(self):
        dataset = SpeechDataset(self.records, self.root, self.extractor, lambda text: [1, 2])
        with self.assertRaises(ValueError):
            dataset[0]

    def test_overlong_transcript_names_the_clip(self):
        dataset = SpeechDataset(self.records, self.root, self.extractor,
                                lambda text: [50258] + [1] * 449)
        with self.assertRaisesRegex(ValueError, self.records[0]['clip_id']):
            dataset[0]

    def test_prepare_model_freezes_convolutions(self):
        model = prepare_model(tiny_model())
        frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
        self.assertTrue(all('conv' in n or 'encoder.embed_positions' in n for n in frozen))
        self.assertFalse(model.model.encoder.conv1.weight.requires_grad)
        self.assertFalse(model.model.encoder.conv2.weight.requires_grad)
        self.assertTrue(model.model.decoder.embed_tokens.weight.requires_grad)
        self.assertEqual(model.generation_config.language, 'ta')
        self.assertEqual(model.generation_config.task, 'transcribe')
        self.assertIsNone(model.generation_config.forced_decoder_ids)
        self.assertEqual(model.generation_config.suppress_tokens, [])


if __name__ == '__main__':
    unittest.main()
