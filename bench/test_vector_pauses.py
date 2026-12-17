"""Check the position of pauses in printed music."""
import unittest

from scorereader.markings import attach


class VectorPauses(unittest.TestCase):
    staves = [dict(x0=0, x1=300, lines=[100, 110, 120, 130, 140])]

    def test_breath_above_a_held_note(self):
        upper = dict(x=50, onset=0, length=2, voice=1)
        lower = [dict(x=x, onset=i, length=1, voice=2) for i, x in enumerate((50, 95))]
        bar = dict(notes=[upper, *lower])
        for y, voice, onset in [(87, 1, 0), (153, 2, 1)]:
            with self.subTest(voice=voice):
                mark = dict(x=110, y=y, mark='breath-mark')
                record, = attach(self.staves, {0: [bar]}, [mark])
                self.assertEqual((record['voice'], record['onset']), (voice, onset))
        self.assertEqual(upper['articulations'], ['breath-mark'])
        self.assertEqual(lower[1]['articulations'], ['breath-mark'])

    def test_breath_between_two_phrases(self):
        for x in (149, 150, 153):
            with self.subTest(x=x):
                notes = [dict(x=60, onset=0, length=3), dict(x=x, onset=3, length=1)]
                mark = dict(x=150, y=90, mark='breath-mark')
                record, = attach(self.staves, {0: [dict(notes=notes)]}, [mark])
                self.assertEqual(record['onset'], 0)
                self.assertNotIn('articulations', notes[1])

    def test_caesura_after_a_rest(self):
        prior = dict(notes=[dict(x=80, onset=2, length=2)])
        rest = dict(x=128, onset=0, length=1)
        new = dict(notes=[dict(x=175, onset=1, length=1)], rests=[rest])
        pause = dict(x=150, y=92, mark='caesura')
        record, = attach(self.staves, {0: [prior, new]}, [pause])
        self.assertEqual((record['bar'], record['onset']), (0, 2))
        self.assertNotIn('articulations', rest)
        record, = attach(self.staves, {0: [new]}, [pause])
        self.assertEqual(record['onset'], 0)
        self.assertEqual(rest['articulations'], ['caesura'])

    def test_breath_above_a_unison(self):
        bar = dict(notes=[dict(x=55, onset=0, length=4, voice=1, midi=60),
                          dict(x=72, onset=0, length=4, voice=2, midi=60)])
        pause = dict(x=130, y=90, mark='breath-mark')
        record, = attach(self.staves, {0: [bar]}, [pause])
        self.assertEqual(record['voice'], 1)
