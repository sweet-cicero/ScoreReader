"""Check the time of a chant melody with stemless ison cues."""
import unittest

from scorereader.drone import stemless_isons
from scorereader.music import build_staff, held


def head(i, x, place=-4, stem=True):
    stems = [dict(x=x + 10, direction='up')] if stem else []
    return dict(staff=i, cx=x, x0=x - 12, x1=x + 12, place=place, hollow=not stem,
                stems=stems, tails={'up': 0} if stem else {})


class StemlessIsonTest(unittest.TestCase):
    def setUp(self):
        self.staves = [dict(x0=10, x1=500, rows=[20, 40, 60, 80, 100], space=20) for i in range(2)]
        self.heads = [head(0, 70, stem=False), head(0, 110), head(0, 190), head(0, 270),
                      head(0, 350, place=-2), head(0, 350, place=-5, stem=False),
                      head(1, 70, stem=False), head(1, 110), head(1, 190)]

    def test_the_melody_and_ison_start_together(self):
        melody, cues = stemless_isons(self.staves, self.heads, {})
        self.assertEqual([[m['x'] for m in row] for row in cues.values()], [[70, 350], [70]])
        staff = self.staves[0]
        measures = build_staff(staff, [h for h in melody if h['staff'] == 0], [], 'G', 0, 20)
        self.assertEqual([n['onset'] for n in measures[0]], [0, 1, 2, 3])

        def pitch(mark):
            return build_staff(staff, [], [], 'G', 0, 20, [[[mark]]])[0][0]

        bar, = held(measures, [cues[0]], pitch, 20, {})
        self.assertEqual([(n['onset'], n['length'], n['midi']) for n in bar], [(0, 3, 64), (3, 1, 62)])

    def test_a_whole_note_before_a_barline_is_not_a_cue(self):
        melody, cues = stemless_isons(self.staves, self.heads, {0: [95]})
        self.assertEqual(cues, {})
        self.assertEqual(melody, self.heads)

    def test_keep_the_whole_notes_in_a_score_with_two_voices(self):
        self.heads[2]['stems'].append(dict(x=180, direction='down'))
        melody, cues = stemless_isons(self.staves, self.heads, {})
        self.assertEqual(cues, {})
        self.assertEqual(melody, self.heads)
