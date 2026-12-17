"""Check parallel swells over a whole note and two half notes."""
import unittest

from scorereader.dynamics import attach


def _notes(*events):
    return dict(notes=[dict(x=x, onset=t, length=d, voice=1) for x, t, d in events])


def _read(separate=False, missing=False, offset=0):
    staves = [dict(x0=10, x1=400, rows=[y + 10 * n for n in range(5)], system=i if separate else 0,
                   number=0 if separate else i, barlines=[10, 110, 175, 265, 400])
              for i, y in enumerate((100, 220))]
    bars = {0: [_notes((50, 0, 1), (92, 1, 1)), _notes((130, 0, 4)), _notes((193, 0, 2), (233, 2, 1))],
            1: [_notes((50, 0, 1), (92, 1, 1)), _notes((135, 0, 2), (162, 2, 2)),
                _notes((198, 0, 2), (237, 2, 2))]}
    marks = [dict(mark='crescendo', x=92, x2=132, y=86),
             dict(mark='diminuendo', x=154, x2=193, y=86),
             dict(mark='crescendo', x=110, x2=141, y=206),
             dict(mark='diminuendo', x=175 + offset, x2=213 + offset, y=206)]
    if missing:
        marks.pop(2)
    return {(m['staff'], m['mark']): (m['bar'], m['onset'], m['end_bar'], m['end_onset'])
            for m in attach(staves, bars, marks)}


class DividedHairpinsTest(unittest.TestCase):
    def test_two_half_notes_identify_the_change_in_the_other_part(self):
        actual = _read()
        for staff in (0, 1):
            self.assertEqual(actual[staff, 'crescendo'], (0, 1, 1, 0))
            self.assertEqual(actual[staff, 'diminuendo'], (1, 2, 2, 0))

    def test_require_a_matching_pair_in_the_same_system(self):
        for options in [dict(separate=True), dict(missing=True), dict(offset=25)]:
            with self.subTest(options=options):
                self.assertEqual(_read(**options)[0, 'diminuendo'], (1, 0, 2, 0))
