"""Check that incomplete references cannot prove recognition accuracy."""
import io
import json
import tempfile
import unittest
from pathlib import Path

from bench.compare_markings import compare, evaluate


class ReferenceTest(unittest.TestCase):
    def test_single_match(self):
        p = dict(mark='p', x=100, y=125)
        self.assertEqual(compare([p, p], [p]), ([p], []))
        self.assertEqual(compare([p], [p, p]), ([], [p]))
        self.assertEqual(compare([p, dict(p, x=97)], [p, dict(p, x=102)]), ([], []))

    def test_time_and_end(self):
        mark = dict(mark='crescendo', x=20, y=15, x2=100, bar=1, onset=2, end_onset=3)
        for field in ('x2', 'onset', 'bar', 'end_onset'):
            other = dict(mark, **{field: 50})
            self.assertEqual(compare([mark], [other]), ([mark], [other]))

    def test_partial_reference(self):
        with tempfile.TemporaryDirectory() as d:
            ref, report = Path(d) / 'labels', Path(d) / 'report'
            ref.write_text(json.dumps(dict(pdf='a', page=1, coverage='partial', marks=[])))
            page = dict(page=1, mode='vector', marks=[dict(mark='p', x=40, y=40)], errors={})
            report.write_text(json.dumps(dict(pdf='a', pages=[page], errors={})))
            counts = evaluate(ref, [report], 'dynamics', io.StringIO())
            self.assertEqual(counts['unverified'], 1)
            self.assertEqual(counts['extra'], 0)
            self.assertEqual(counts['exact_pages'], 0)


if __name__ == '__main__':
    unittest.main()
