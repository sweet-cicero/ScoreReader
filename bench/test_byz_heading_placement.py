"""Check the position and time of instructions beside a melody."""
import unittest

from scorereader import byz_repeats


def _read(text, x, y):
    words = [dict(text=t, x0=x + 32 * i, x1=x + 32 * i + 30, top=y - 5, bottom=y + 5)
             for i, t in enumerate(text.split())]
    rows = [dict(y=b, top=b - 20, size=20, items=[dict(x0=110, x1=150)]) for b in (60, 120)]
    events = [dict(row=i) for i in (0, 0, 1, 1)]
    _, (mark,) = byz_repeats.read(words, rows, events)
    return mark


class HeadingPlacementTest(unittest.TestCase):
    def test_ending_starts_on_first_note_even_if_heading_is_lower(self):
        for y, side in [(114, 'above'), (126, 'below')]:
            with self.subTest(y=y):
                mark = _read('3rd Time:', 20, y)
                self.assertEqual((mark['staff'], mark['_event'], mark['placement']), (1, 2, side))

    def test_repeat_beside_the_last_neume(self):
        mark = _read('(repeat "All things are filled" above)', 170, 106)
        self.assertEqual((mark['staff'], mark['placement']), (1, 'below'))
        self.assertNotIn('_event', mark)

    def test_repeat_above_music_stays_with_previous_row(self):
        for x, y in [(100, 106), (170, 93)]:
            with self.subTest(x=x, y=y):
                mark = _read('(repeat "All things are filled" above)', x, y)
                self.assertEqual(mark['staff'], 0)
