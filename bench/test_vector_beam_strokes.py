"""Check beams that the printer draws with horizontal strokes."""
from types import SimpleNamespace
import unittest

from scorereader.vector import _strokes


def strokes(width, spacing, count):
    lines = []
    for i in range(count):
        y = 137.52 + i * spacing
        lines.append(dict(pts=[(100, y), (140, y)], linewidth=width))
    return _strokes(SimpleNamespace(lines=lines, curves=[], rects=[]))


class BeamStrokeTest(unittest.TestCase):
    def test_a_beam_at_300_dpi(self):
        width = 72 / 300
        level, upright, shapes = strokes(width, width, 13)
        self.assertEqual((level, upright), ([], []))
        beam, = shapes
        self.assertAlmostEqual(beam['thick'], 13 * width)

    def test_a_gap_keeps_the_strokes_separate(self):
        level, upright, shapes = strokes(0.12, 0.24, 13)
        self.assertEqual((len(level), upright, shapes), (13, [], []))

    def test_a_beam_at_600_dpi(self):
        width = 72 / 600
        level, upright, shapes = strokes(width, width, 26)
        self.assertEqual((level, upright), ([], []))
        beam, = shapes
        self.assertAlmostEqual(beam['thick'], 26 * width)


    def test_sloping_beam_with_short_flat_ends(self):
        from scorereader.vector import _at

        outline = [(140, 41), (140.2, 41), (140.2, 44), (100.2, 50), (100, 50), (100, 47)]
        page = SimpleNamespace(lines=[], rects=[], curves=[dict(fill=True, pts=outline)])
        _, _, shapes = _strokes(page)
        beam, = shapes
        self.assertFalse(beam.get('bow'))
        self.assertEqual(_at(beam['points'], 100), (47, 50))
        self.assertEqual(_at(beam['points'], 140.2), (41, 44))
        # Keep a slur with a long curve and a bracket with unequal ends separate from beams.
        for replacement in [(120, 34), (140.2, 48)]:
            outline[2] = replacement
            _, _, shapes = _strokes(page)
            self.assertTrue(shapes[0]['bow'])
