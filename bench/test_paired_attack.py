"""Check printed chord positions with opposing flags."""
import unittest

from scorereader.music import staff_columns


class PairedAttackTest(unittest.TestCase):
    def test_displaced_chord(self):
        def head(x, place, direction, stem_x):
            return dict(cx=x, cy=80 - 10 * place, x0=x - 10, x1=x + 10, place=place, hollow=False,
                        stems=[dict(direction=direction, x=stem_x)], tails={direction: 1}, dot=True)

        heads = [head(100, -3, 'up', 111), head(100, -1, 'up', 111), head(141, 1, 'down', 129)]
        staff = dict(x0=0, x1=200, rows=[40, 60, 80, 100, 120], space=20)

        def columns():
            return staff_columns(staff, heads, [], 20)[0]

        self.assertEqual(len(columns()), 2)
        for h in heads:
            h['paired_attack'] = 100
        self.assertEqual(len(columns()), 1)
        self.assertEqual([e['voice'] for e in columns()[0]], [1, 1, 2])
        heads[-1]['paired_attack'] = 141
        self.assertEqual(len(columns()), 2)
