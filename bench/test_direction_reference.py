"""Test the independent reference with small PDF text and line samples."""
import unittest

from bench.direction_reference import assignments


def _line(x, y, end, bottom):
    return dict(type='s', rect=(x, y, end, bottom), items=[('l', (x, y), (end, bottom))])


def _symbol(value, x, y=80):
    return dict(font='Maestro', size=20, chars=[(ord(value), 0, (x - 3, y), (x - 3, y - 10, x + 3, y))])


class DirectionReferenceTest(unittest.TestCase):
    def setUp(self):
        self.lines = [_line(20, y, 410, y) for y in range(70, 91, 5)]
        self.stems = [_line(x + 3, 62, x + 3, 80) for x in (80, 110, 140)]
        self.paths = self.lines + self.stems
        self.spans = [_symbol('&', 28, 85), _symbol('œ', 80), _symbol('˙', 110), _symbol('œ', 140)]
        self.tempo = dict(mark='metronome', text='♩ = 60', x=35, y=48, size=16)
        self.level = dict(mark='mf', x=140, y=98, size=20)

    def test_original_geometry_replaces_assignments(self):
        labels = [dict(self.tempo, voice=2, onset=12, bar=7, staff=8), self.level]
        tempo, level = assignments(labels, self.spans, self.paths)
        self.assertEqual(tempo, dict(self.tempo, bar=0, staff=0, voice=1, onset=0, placement='above',
                                     target_x=80, target_y=80))
        self.assertEqual(level, dict(self.level, bar=0, staff=0, voice=1, onset=3, placement='below',
                                     target_x=140, target_y=80))

    def test_unverified_voice(self):
        self.assertEqual(assignments([self.tempo], self.spans + [_symbol('œ', 80, 75)], self.paths), [])
        self.assertEqual(assignments([self.tempo], self.spans, self.paths + [_line(77, 80, 77, 97)]), [])
        self.assertEqual(assignments([self.tempo], self.spans, self.lines), [])

    def test_adjacent_ison_and_long_heading(self):
        ison = _symbol('w', 85, 85)
        self.assertEqual(assignments([self.tempo], self.spans + [ison], self.paths), [])
        fast = dict(mark='fast', x=110, y=48, size=12)
        self.assertEqual(assignments([fast], self.spans, self.paths), [])
        labels = assignments([self.tempo, fast], self.spans, self.paths)
        self.assertEqual([m['onset'] for m in labels], [0, 1])

    def test_duration_and_measure_limits(self):
        for blocker in ('Œ', 'J', '.', 'w'):
            with self.subTest(blocker=blocker):
                self.assertEqual(assignments([self.level], self.spans + [_symbol(blocker, 88)], self.paths), [])
        self.assertEqual(assignments([self.level], self.spans, self.paths + [_line(97, 70, 97, 90)]), [])
        beam = dict(type='f', rect=(83, 61, 113, 64), items=[])
        self.assertEqual(assignments([self.level], self.spans, self.paths + [beam]), [])

    def test_unsupported_staff_and_ambiguous_directions(self):
        self.assertEqual(assignments([self.level], self.spans, self.paths[1:]), [])
        self.assertEqual(assignments([self.level], self.spans[1:], self.paths), [])
        for change in (dict(mark='crescendo'), dict(x=124), dict(y=80), dict(y=115)):
            with self.subTest(change=change):
                self.assertEqual(assignments([dict(self.level, **change)], self.spans, self.paths), [])


if __name__ == '__main__':
    unittest.main()
