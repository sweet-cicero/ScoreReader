"""Check that incomplete references cannot prove recognition accuracy."""
import io
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from bench.audit_markings import _audit, _jobs, page_marks
from bench.compare_markings import compare, evaluate


class ReferenceTest(unittest.TestCase):
    def test_inverted_fermata_on_the_lower_voice(self):
        mark = dict(mark='fermata', x=35, y=68, placement='below', voice=2)
        cup = dict(mark, fermata_inverted=True)
        self.assertEqual(compare([cup], [mark]), ([cup], [mark]))
        self.assertEqual(compare([cup], [cup]), ([], []))

    def test_note_and_rest_at_the_same_time(self):
        mark = dict(mark='fermata', x=32, y=24, placement='above', onset=1)
        rest = dict(mark, rest=True)
        self.assertEqual(compare([rest], [mark]), ([rest], [mark]))
        self.assertEqual(compare([rest], [rest]), ([], []))
        self.assertEqual(compare([mark], [rest]), ([], []))

    def test_missing_extent_of_a_change(self):
        note = dict(mark='cresc.', text='poco a poco cresc.', x=10, y=25)
        full = dict(note, suffix='al fine')
        self.assertEqual(compare([full], [note]), ([full], [note]))
        self.assertEqual(compare([full], [full]), ([], []))

    def test_images_in_score_directories(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'pages').mkdir()
            score = root / 'pages' / 'hymn.PNG'
            for file in (score, root / 'hymn.clean.png', root / 'hymn.layers.png', root / 'hymn.staves.PNG'):
                file.touch()
            self.assertEqual(_jobs([root], 'auto'), [])
            self.assertEqual(_jobs([root, score], 'auto', images=True), [(score, [], 'auto')])
            self.assertEqual(_jobs([root], 'scan', images=True), [(score, [], 'scan')])

    def test_whole_score_includes_pages_outside_the_reference(self):
        with tempfile.TemporaryDirectory() as d:
            score, labels = Path(d) / 'test.PDF', Path(d) / 'labels.jsonl'
            score.touch()
            labels.write_text('\n'.join(json.dumps(dict(pdf=str(score), page=i)) for i in (3, 1, 3)))
            self.assertEqual(_jobs([labels], 'scan'), [(score, [1, 3], 'scan')])
            for source in (score, Path(d)):
                for inputs in ([source, labels], [labels, source]):
                    self.assertEqual(_jobs(inputs, 'auto'), [(score, [], 'auto')])

    def test_skipped_page_cannot_hide_a_pitch_reference(self):
        labels = {1: [dict(mark='sharp'), dict(mark='flat')]}
        with patch('bench.audit_markings.cli.drawn', return_value=None), \
                patch('bench.audit_markings.cli.drawn_byzantine', return_value=None), \
                patch('bench.audit_markings.cli._is_digital_prose_page', return_value=True):
            checked, blank = _audit((Path('score.png'), [1, 2], 'auto', labels))['pages']
        self.assertEqual(checked['mode'], 'prose')
        self.assertEqual(checked['pitch_check'], dict(labels=2, skipped=2))
        self.assertIn('pitch_reference', checked['errors'])
        self.assertEqual(blank['errors'], {})
        self.assertNotIn('pitch_check', blank)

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

    def test_editorial_and_prefix_accidentals_on_one_note(self):
        prefix = dict(mark='sharp', x=100, y=125)
        above = dict(prefix, editorial=True, placement='above', parentheses=True)
        self.assertEqual(compare([prefix, above], [above]), ([prefix], []))
        self.assertEqual(compare([above], [prefix]), ([above], [prefix]))
        self.assertEqual(compare([prefix, above], [above, prefix]), ([], []))
        plain = dict(above, parentheses=False)
        self.assertEqual(compare([above], [plain]), ([above], [plain]))

    def test_voice_and_pitch_must_match_the_same_accidental(self):
        upper = dict(staff=0, place=-4, onset=1, bar=0, voice=1, x=140,
                     step='F', octave=4, alter=1, accidental='sharp')
        lower = dict(upper, step='D', place=-6, voice=2)
        page = dict(layers=dict(staves=[dict(rows=[40, 45, 50, 55, 60])]), notes=[upper, lower])
        a, b = page_marks(page)
        self.assertEqual((a['step'], b['step']), ('F', 'D'))
        self.assertEqual(compare([a, b], [b, a], scan=True), ([], []))
        swapped = [dict(a, voice=2), dict(b, voice=1)]
        self.assertEqual(compare(swapped, [a, b], scan=True), (swapped, [a, b]))
        for other in (dict(a, alter=0), dict(a, octave=5)):
            self.assertEqual(compare([other], [a]), ([other], [a]))
        # Older reports contain only the position and event.
        old = {k: v for k, v in a.items() if k not in ('step', 'octave', 'alter')}
        self.assertEqual(compare([a], [old]), ([], []))

    def test_accidentals_on_shared_heads_ison_and_graces(self):
        note = dict(x=140, staff=0, place=-7, bar=1, voice=1, onset=2, accidental='natural')
        grace = dict(note, x=120, place=0, accidental='sharp', onset=Fraction(2))
        page = dict(vector=True, vec_staves=[dict(rows=[40, 50, 60, 70, 80])],
                    parts=[[dict(graces=[grace])]], notes=[dict(note, ison=True), dict(note, ison=True, voice=2)])
        self.assertEqual([(m['mark'], m['x'], m['y']) for m in page_marks(page)],
                         [('natural', 140, 95), ('sharp', 120, 60)])

        ordinary, small = page_marks(page)
        self.assertNotIn('grace', ordinary)
        self.assertTrue(small['grace'])
        wrong = dict(small, grace=False)
        self.assertEqual(compare([small], [wrong]), ([small], [wrong]))
        json.dumps(page_marks(page))
        for n, x in zip(page['notes'], [110, 120]):
            n.update(accidental_x=x, accidental_y=95)
        self.assertEqual(len(page_marks(page)), 3)

    def test_ison_cue_position(self):
        note = dict(ison=True, ison_x=124, ison_y=18, x=140, staff=0, place=-7, bar=1, voice=1,
                    onset=2, accidental='sharp')
        page = dict(vec_staves=[dict(rows=[40, 50, 60, 70, 80])], notes=[note, dict(note, onset=3, x=180)])
        mark, = page_marks(page)
        ref = dict(mark='sharp', x=124, y=18, ison=True)
        self.assertEqual(compare([ref], [mark]), ([], []))
        self.assertEqual(compare([ref], [dict(mark, ison=False)])[0], [ref])

    def test_positions_cannot_verify_attachment(self):
        with tempfile.TemporaryDirectory() as d:
            ref, report = Path(d) / 'labels', Path(d) / 'report'
            wedge = dict(mark='crescendo', x=20, x2=87, y=105, staff=0, bar=0, voice=1,
                         placement='above', onset=0, end_bar=1, end_onset=2)
            row = dict(pdf='a', page=1, coverage='complete', marks=[wedge])
            page = dict(page=1, mode='scan', marks=[wedge], errors={})
            report.write_text(json.dumps(dict(pdf='a', pages=[page], errors={})))
            ref.write_text(json.dumps(row))
            self.assertEqual(evaluate(ref, [report], 'dynamics', io.StringIO())['exact_pages'], 1)
            for field in ('staff', 'bar', 'voice', 'placement', 'onset', 'x2', 'end_bar', 'end_onset'):
                partial = {k: v for k, v in wedge.items() if k != field}
                ref.write_text(json.dumps(dict(row, marks=[partial])))
                counts = evaluate(ref, [report], 'dynamics', io.StringIO())
                self.assertEqual(counts['matched_pages'], 1)
                self.assertEqual(counts['without_assignment'], 1)
                self.assertEqual(counts['exact_pages'], 0)
            ref.write_text(json.dumps(row) + '\n' + json.dumps(row))
            with self.assertRaisesRegex(ValueError, 'Duplicate reference'):
                evaluate(ref, [report], 'dynamics', io.StringIO())

    def test_location_and_assignment_counts(self):
        with tempfile.TemporaryDirectory() as d:
            ref, report = Path(d) / 'labels', Path(d) / 'report'
            p = dict(mark='p', x=100, y=80)
            level = dict(p, staff=0, bar=0, voice=1, placement='above', onset=1)
            row = dict(pdf='a', page=1, coverage='complete', marks=[p, level])
            ref.write_text(json.dumps(row))
            for marks, located, assigned in [([level], 1, 1), ([dict(level, voice=2), p], 2, 0),
                                             ([level, dict(p, x=140)], 1, 1)]:
                page = dict(page=1, mode='vector', marks=marks, errors={})
                report.write_text(json.dumps(dict(pdf='a', pages=[page], errors={})))
                counts = evaluate(ref, [report], 'dynamics', io.StringIO())
                self.assertEqual(counts['located'], located)
                self.assertEqual(counts['assigned_matches'], assigned)
                self.assertEqual(counts['missed'], 1)
                self.assertEqual(counts['exact_pages'], 0)

    def test_partial_reruns_do_not_verify_a_joined_export(self):
        with tempfile.TemporaryDirectory() as d:
            ref, report = Path(d) / 'labels', Path(d) / 'report'
            ref.write_text('\n'.join(json.dumps(dict(pdf='a', page=i, coverage='complete', marks=[]))
                                     for i in (1, 2)))
            pages = [dict(page=i, mode='vector', marks=[], errors={}) for i in (1, 2)]
            full = dict(pdf='a', pages=pages, errors={})
            first = dict(full, pages=pages[:1])
            last = dict(full, pages=pages[1:])
            for rows, expected in [([first, last], 1), ([full, last], 1), ([first, last, full], 0)]:
                report.write_text('\n'.join(map(json.dumps, rows)))
                counts = evaluate(ref, [report], 'dynamics', io.StringIO())
                self.assertEqual(counts['exact_pages'], 2)
                self.assertEqual(counts['unverified_joins'], expected)
            report.write_text(json.dumps(full) + '\n' + json.dumps(dict(pdf='b', pages=[], errors={'open': 'error'})))
            output = io.StringIO()
            counts = evaluate(ref, [report], 'dynamics', output)
            self.assertEqual(counts['empty_reports'], 1)
            self.assertEqual(json.loads(output.getvalue())['pdf'], 'b')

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
