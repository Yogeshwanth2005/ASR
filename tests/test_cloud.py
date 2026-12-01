"""Offline tests for the Modal upload file list. Synthetic files only."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from tanglish_asr.cloud import files_to_upload


class FilesToUploadTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data_dir = self.root / 'private_outputs' / 'splits'
        self.data_dir.mkdir(parents=True)
        audio = self.root / 'private_outputs' / 'data'
        audio.mkdir(parents=True)
        for name in ('a.wav', 'b.wav', 'c.wav'):
            (audio / name).write_bytes(b'RIFF')
        (audio / 'candidates.csv').write_text('clip_id\n', encoding='utf-8')
        rows = [
            {'clip_id': 'a', 'audio_path': 'private_outputs/data/a.wav', 'text': 'one'},
            {'clip_id': 'b', 'audio_path': 'private_outputs/data/b.wav', 'text': 'two'},
        ]
        self._write_jsonl('train.jsonl', rows[:1])
        self._write_jsonl('val.jsonl', rows[1:])
        (self.data_dir / 'split_report.json').write_text('{}\n', encoding='utf-8')
        (self.data_dir / 'val_review.csv').write_text('clip_id\n', encoding='utf-8')

    def tearDown(self):
        self._tmp.cleanup()

    def _write_jsonl(self, name, rows):
        text = ''.join(json.dumps(row) + '\n' for row in rows)
        (self.data_dir / name).write_text(text, encoding='utf-8')

    def point_first_row_at(self, audio_path):
        rows = [json.loads(line) for line in
                (self.data_dir / 'train.jsonl').read_text(encoding='utf-8').splitlines()]
        rows[0]['audio_path'] = audio_path
        self._write_jsonl('train.jsonl', rows)

    def test_lists_only_split_files_and_referenced_audio(self):
        remote = sorted(r for _, r in files_to_upload(self.root, self.data_dir))
        self.assertEqual(remote, ['data/a.wav', 'data/b.wav', 'splits/split_report.json',
                                  'splits/train.jsonl', 'splits/val.jsonl'])

    def test_local_paths_point_at_the_real_files(self):
        pairs = dict((r, l) for l, r in files_to_upload(self.root, self.data_dir))
        self.assertEqual(pairs['data/a.wav'].resolve(),
                         (self.root / 'private_outputs/data/a.wav').resolve())
        self.assertEqual(pairs['splits/train.jsonl'].resolve(),
                         (self.data_dir / 'train.jsonl').resolve())

    def test_missing_audio_stops_the_upload(self):
        (self.root / 'private_outputs/data/a.wav').unlink()
        with self.assertRaises(FileNotFoundError):
            files_to_upload(self.root, self.data_dir)

    def test_audio_outside_private_outputs_is_refused(self):
        self.point_first_row_at('private_outputs/../secret.wav')
        with self.assertRaises(ValueError):
            files_to_upload(self.root, self.data_dir)

    def test_audio_path_outside_private_outputs_prefix_is_refused(self):
        self.point_first_row_at('Data/a.wav')
        with self.assertRaises(ValueError):
            files_to_upload(self.root, self.data_dir)


if __name__ == '__main__':
    unittest.main()
