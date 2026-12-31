"""Compare independent labels without reading marks from the export."""
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from bench.check_reference_copies import conflicts, main, possible_conflicts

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

    def test_nearby_labels_require_review(self):
        shifted = dict(self.second, marks=[dict(self.second['marks'][0], x=20.8, y=55.8, x2=74.1)])
        self.assertEqual(list(conflicts([self.first, shifted])), [])
        pair, = possible_conflicts([self.first, shifted])
        self.assertEqual(pair['fields'], ['end_onset'])
        self.assertEqual(pair['first']['mark']['x'], 21)
        self.assertEqual(pair['second']['mark']['x'], 20.8)
        self.assertTrue(pair['review'])
        self.assertEqual(list(possible_conflicts([self.first, self.second])), [])

    def test_nearby_labels_require_the_same_printed_marks(self):
        mark = dict(self.second['marks'][0], x=21.3)
        for changes in (dict(x2=75), dict(mark='diminuendo'), dict(text='other'), dict(end_onset=None)):
            with self.subTest(changes=changes):
                row = dict(self.second, marks=[dict(mark, **changes)])
                self.assertEqual(list(possible_conflicts([self.first, row])), [])
        other = dict(self.second, marks=[mark], page=3)
        self.assertEqual(list(possible_conflicts([self.first, other])), [])
        extra = dict(self.second, marks=[mark, dict(mark, x=101)])
        self.assertEqual(list(possible_conflicts([self.first, extra])), [])

    def test_nearby_check_requires_a_unique_pair(self):
        a = self.first['marks'][0]
        b = self.second['marks'][0]
        first = dict(self.first, marks=[a, dict(a, x=21.1)])
        second = dict(self.second, marks=[dict(b, x=21.2), dict(b, x=21.3)])
        self.assertEqual(list(possible_conflicts([first, second])), [])

    def test_nearby_check_keeps_partial_fields_and_matches_reordered_labels(self):
        level = dict(mark='pp', staff=1, placement='above', x=90.2, y=80.1)
        first = dict(self.first, marks=[self.first['marks'][0], level])
        other = dict(level, staff=0, placement='below', x=89.9, y=79.8, onset=0)
        second = dict(self.second, marks=[other, self.first['marks'][0]])
        pair, = possible_conflicts([first, second])
        self.assertEqual(pair['fields'], ['staff', 'placement'])
        self.assertNotIn('onset', pair['first']['mark'])

    def test_similar_printing_keeps_a_separate_result(self):
        pdf = self.first['pdf']
        with pymupdf.open() as doc:
            for dx in (0.0, 0.25):
                page = doc.new_page(width=200, height=200)
                page.draw_line((20 + dx, 60), (130 + dx, 60))
                page.insert_text((10 + dx, 20), 'First')
            doc.save(pdf)
        self.assertEqual(list(conflicts([self.first, self.second])), [])
        pair, = possible_conflicts([self.first, self.second])
        self.assertTrue(pair['review'])

    def test_optional_check_excludes_reserved_pages(self):
        source = Path(self.first['pdf'])
        reference = source.with_suffix('.jsonl')
        shifted = dict(self.second, marks=[dict(self.second['marks'][0], x=21.25)])
        original = ''.join(json.dumps(row) + '\n' for row in (self.first, shifted))
        reference.write_text(original)
        cases = [({}, [], 0), ({}, ['--similar'], 1), ({source.resolve(): {2}}, ['--similar'], 0)]
        for reserved, flag, count in cases:
            with self.subTest(reserved=reserved, flag=flag):
                output = StringIO()
                with (
                    patch('sys.argv', ['copies', str(reference), *flag]),
                    patch('bench.reserved_pages.index', return_value=reserved),
                    redirect_stdout(output), redirect_stderr(StringIO()),
                ):
                    self.assertEqual(main(), count)
                rows = list(map(json.loads, output.getvalue().splitlines()))
                self.assertEqual(len(rows), count)
                if rows:
                    self.assertTrue(rows[0]['review'])
        self.assertEqual(reference.read_text(), original)

    def test_invalid_page(self):
        with self.assertRaises(ValueError):
            list(conflicts([self.first, dict(self.second, page=0)]))
