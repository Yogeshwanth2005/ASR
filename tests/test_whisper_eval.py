"""Offline tests for Whisper evaluation. Synthetic text only; no model is loaded."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import torch  # noqa: F401
    from transformers import WhisperProcessor  # noqa: F401
except ImportError as error:  # pragma: no cover - depends on the environment
    raise unittest.SkipTest(f'torch/transformers unavailable: {error}')

from tanglish_asr.whisper_eval import check_output_path, check_references, load_reviews, score_split

REVIEW_FIELDS = ['clip_id', 'audio_path', 'duration_s', 'draft_text', 'corrected_text',
                 'review_status', 'reviewer', 'reviewed_at']


def record(clip_id, text):
    return {'clip_id': clip_id, 'audio_path': f'private_outputs/data/{clip_id}.wav', 'text': text,
            'duration_s': 1.0, 'speaker_id': f'spk-{clip_id}', 'recording_id': f'rec-{clip_id}',
            'reference_status': 'machine_draft'}


class ScoreSplitTests(unittest.TestCase):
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

    def test_all_clips_block_is_labelled_as_machine_draft(self):
        result = score_split([record('a', 'naan varen')], ['naan varen'])
        self.assertEqual(result['machine_draft_all']['reference_status'], 'machine_draft')

    def test_empty_review_mapping_gives_no_human_block(self):
        result = score_split([record('a', 'naan varen')], ['naan varen'], {})
        self.assertIsNone(result['human_reviewed'])

    def test_tamil_script_output_is_not_roman_compliant(self):
        self.assertEqual(score_split([record('a', 'naan')], ['நான்'])['roman_compliant_fraction'], 0)

    def test_hypothesis_count_must_match(self):
        with self.assertRaises(ValueError):
            score_split([record('a', 'naan')], [])


class LoadReviewsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.records = [record('a', 'naan varen')]

    def tearDown(self):
        self._tmp.cleanup()

    def sheet(self, clip_id='a', draft='naan varen', status='approved', corrected='',
              reviewer='Reviewer One', reviewed_at='2026-12-01T10:00:00+05:30'):
        path = self.dir / f'val_review_{len(list(self.dir.iterdir()))}.csv'
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
            writer.writeheader()
            writer.writerow({'clip_id': clip_id, 'audio_path': f'private_outputs/data/{clip_id}.wav',
                             'duration_s': '1.0', 'draft_text': draft, 'corrected_text': corrected,
                             'review_status': status, 'reviewer': reviewer,
                             'reviewed_at': reviewed_at})
        return path

    def test_pending_and_rejected_rows_are_ignored(self):
        for status in ('pending', 'rejected'):
            self.assertEqual(load_reviews(self.sheet(status=status), self.records), {})

    def test_empty_correction_keeps_the_draft(self):
        self.assertEqual(load_reviews(self.sheet(corrected=''), self.records), {'a': 'naan varen'})

    def test_correction_replaces_the_draft(self):
        self.assertEqual(load_reviews(self.sheet(corrected='naan poren'), self.records),
                         {'a': 'naan poren'})

    def test_approved_row_needs_reviewer_and_timezone(self):
        for kwargs in ({'reviewer': ''}, {'reviewed_at': '2026-12-01T10:00:00'}, {'reviewed_at': ''}):
            with self.assertRaises(ValueError):
                load_reviews(self.sheet(**kwargs), self.records)

    def test_unparseable_or_naive_timestamp_names_the_clip(self):
        records = [record('clip-7', 'naan varen')]
        for stamp in ('2026-12-01 10:00', 'yesterday', ''):
            with self.assertRaisesRegex(ValueError, 'clip-7'):
                load_reviews(self.sheet(clip_id='clip-7', reviewed_at=stamp), records)

    def test_stale_unknown_or_misspelled_rows_fail(self):
        for kwargs in ({'draft': 'changed'}, {'clip_id': 'zz'}, {'status': 'aproved'}):
            with self.assertRaises(ValueError):
                load_reviews(self.sheet(**kwargs), self.records)


class ReferenceCheckTests(unittest.TestCase):
    def test_clean_references_pass(self):
        check_references([record('a', 'naan varen')], {'a': 'naan poren'})
        check_references([record('a', 'naan varen')], None)

    def test_record_text_empty_after_cleanup_names_the_clip(self):
        with self.assertRaisesRegex(ValueError, 'bad-clip'):
            check_references([record('good', 'naan varen'), record('bad-clip', ' ... ')], None)

    def test_approved_review_text_empty_after_cleanup_names_the_clip(self):
        with self.assertRaisesRegex(ValueError, 'a'):
            check_references([record('a', 'naan varen')], {'a': '?!'})


class OutputPathTests(unittest.TestCase):
    def test_output_must_be_inside_private_outputs_and_not_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'private_outputs').mkdir()
            check_output_path(root, root / 'private_outputs' / 'eval.json')
            with self.assertRaises(ValueError):
                check_output_path(root, root / 'eval.json')
            existing = root / 'private_outputs' / 'old.json'
            existing.write_text('{}', encoding='utf-8')
            with self.assertRaises(ValueError):
                check_output_path(root, existing)


if __name__ == '__main__':
    unittest.main()
