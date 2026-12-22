"""Compare independent labels without reading marks from the export."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from bench.check_reference_copies import conflicts

try:
    import pymupdf
except ImportError:
    pymupdf = None


@unittest.skipIf(pymupdf is None, 'This test needs PyMuPDF.')
class ReferenceCopies(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        pdf = Path(directory.name) / 'pages.pdf'
        with pymupdf.open() as doc:
            for title in ('First', 'First', 'Other'):
                doc.new_page(width=200, height=200).insert_text((10, 20), title)
            doc.save(pdf)
        self.first = dict(pdf=str(pdf), page=1, marks=[dict(mark='crescendo', x=21, x2=74, y=56,
                                                            onset=0, end_bar=1, end_onset=2)])
        self.second = dict(self.first, page=2, marks=[dict(self.first['marks'][0], onset=0.0, end_onset=3)])

    def test_identical_pages_disagree_on_release(self):
        result, = conflicts([self.first, self.second])
        self.assertEqual(result['fields'], ['end_onset'])
        self.assertEqual(result['first']['mark']['end_onset'], 2)
        self.assertEqual(result['second']['mark']['end_onset'], 3)

    def test_other_printing(self):
        self.assertEqual(list(conflicts([self.first, dict(self.second, page=3)])), [])

    def test_missing_fields_and_distinct_hairpins(self):
        mark = self.second['marks'][0]
        for other in (dict(mark, end_onset=None), dict(mark, x2=90), dict(mark, mark='diminuendo')):
            self.assertEqual(list(conflicts([self.first, dict(self.second, marks=[other])])), [])

    def test_overlapping_voices(self):
        mark = self.second['marks'][0]
        second = dict(self.second, marks=[dict(mark, voice=1), dict(mark, voice=2)])
        self.assertEqual(list(conflicts([self.first, second])), [])

    def test_invalid_page(self):
        with self.assertRaises(ValueError):
            list(conflicts([self.first, dict(self.second, page=0)]))
