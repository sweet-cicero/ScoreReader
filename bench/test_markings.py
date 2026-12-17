"""Check the relation between printed markings and score events."""
import unittest
from fractions import Fraction

from scorereader.markings import attach, update_notes


class MarkingsTest(unittest.TestCase):
    def setUp(self):
        self.staves = [dict(x0=10, x1=300, rows=[100, 110, 120, 130, 140])]
        self.notes = [dict(x=x, onset=on, length=1, voice=v, midi=midi) for x, on, v, midi in (
            (55, 0, 1, 64), (55, 0, 2, 60), (95, Fraction(2, 3), 1, 62), (155, 2, 1, 67))]
        self.bar = dict(notes=self.notes, rests=[dict(x=220, onset=3, length=1, voice=1)])

    def test_voices_and_rests(self):
        records = attach(self.staves, {0: [self.bar]}, [
            dict(x=55, y=82, mark='turn'), dict(x=55, y=152, mark='accent'),
            dict(x=55, y=153, mark='accent'), dict(x=85, y=94, mark='breath-mark'),
            dict(x=220, y=95, mark='fermata'), dict(x=220, y=95, mark='staccato'),
        ])
        self.assertEqual(len(records), 4)
        self.assertEqual(self.notes[0]['ornaments'], ['turn'])
        self.assertEqual(self.notes[0]['articulations'], ['breath-mark'])
        self.assertEqual(self.notes[1]['articulations'], ['accent'])
        self.assertTrue(self.bar['rests'][0]['fermata'])
        report = {}
        update_notes([(self.notes[1], report)])
        self.assertEqual(report, {'articulations': ['accent']})

    def test_breath_after_a_long_note(self):
        bar = dict(notes=[dict(x=60, onset=0, length=4), dict(x=210, onset=4, length=1)])
        result = attach(self.staves, {0: [bar]}, [dict(x=198, y=91, mark='breath-mark')])
        self.assertEqual(result[0]['onset'], 0)
        self.assertEqual(bar['notes'][0]['articulations'], ['breath-mark'])

    def test_opening_tempo_above_a_large_gap(self):
        mark = dict(x=56, y=-120, text='Andante', mark='andante', staff=0)
        self.assertEqual(attach(self.staves, {0: [self.bar]}, [mark]), [])
        result = attach(self.staves, {0: [self.bar]}, [dict(mark, opening=True)])
        self.assertEqual(result[0]['onset'], 0)

    def test_directions(self):
        records = attach(self.staves, {0: [self.bar]}, [
            dict(x=97, y=82, mark='ritardando', text='rit.'), dict(x=302, y=80, mark='fine'),
            dict(x=55, y=90, mark='unknown'),
        ])
        self.assertEqual(len(records), 2)
        self.assertEqual(self.bar['markings'][0]['onset'], Fraction(2, 3))
        self.assertEqual(self.bar['markings'][0]['text'], 'rit.')
        self.assertEqual(self.bar['markings'][1]['onset'], 3)


if __name__ == '__main__':
    unittest.main()
