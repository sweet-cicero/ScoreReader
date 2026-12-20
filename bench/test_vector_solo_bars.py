"""Check short barlines in a chant melody."""
import unittest

from scorereader import vector


class SoloBarlineTest(unittest.TestCase):
    def read(self, tick, lower=None, near=False, top_offset=0):
        staves, strokes, heads = [], [], []
        for system, y in enumerate((100, 240, 380)):
            i = len(staves)
            staves.append(dict(index=i, system=system, gap=6, x0=40, x1=320, top=y))
            heads.extend(dict(staff=i, x0=x, x1=x + 8, cx=x + 4, whole=False) for x in (80, 177, 222))
            if lower is not None:
                staves.append(dict(index=i + 1, system=system, gap=6, x0=40, x1=320, top=y + 60))
                heads.append(dict(staff=i + 1, x0=80, x1=90, cx=85, whole=lower))
            if tick:
                x = 150 if system == 2 else 320
                strokes.append(dict(x=x, top=y - 3, bottom=y + 4.2))
            else:
                strokes.append(dict(x=175 if near else 150, top=y + top_offset, bottom=y + 12))
        bars = vector._short_barlines(staves, strokes, heads)
        if tick:
            self.assertEqual([staff['short_styles'] for staff in staves], [{320: 'tick'}, {320: 'tick'}, {150: 'tick'}])
        return bars

    def test_short_divisions_can_start_inside_the_top_line(self):
        self.assertEqual(self.read(False, top_offset=0.8), {0: 0, 1: 1, 2: 2})
        self.assertFalse(self.read(False, top_offset=1.1))

    def test_ticks_at_the_right_edge(self):
        self.assertEqual(self.read(True), {2: 2})

    def test_ison_below_melody(self):
        self.assertEqual(self.read(False, lower=True), {0: 0, 1: 2, 2: 4})

    def test_other_moving_voice(self):
        self.assertEqual(self.read(False, lower=False), {})

    def test_strokes_near_notes(self):
        self.assertEqual(self.read(False, near=True), {})


if __name__ == '__main__':
    unittest.main()
