"""Check for false half notes beside the crossbars of an accidental."""
import unittest

from scorereader.symbols import without_accidental_heads


class SharpCrossbarTest(unittest.TestCase):
    def setUp(self):
        down = dict(x=65, direction='down', slim=10)
        net = dict(acc=[0.92, 0.08])
        self.extra = dict(staff=0, cx=76, cy=90, hollow=True, from_hole=True,
                          stems=[down], sign=1, notenet=net)
        self.upper = dict(staff=0, cx=94, cy=90, hollow=True, stems=[dict(direction='up')], notenet=net)
        self.lower = dict(staff=0, cx=92, cy=110, hollow=True, stems=[dict(direction='down')], sign=1,
                          notenet=dict(acc=[0.01, 0.99]))

    def read(self, bars=()):
        heads = [self.extra, self.lower, self.upper]
        return without_accidental_heads(dict(staves=[dict(space=20)]), heads, {0: bars})

    def test_natural_before_a_lower_whole_note(self):
        self.extra.update(sign=None)
        self.extra['stems'][0].update(x=77, end=132)
        self.lower.update(sign=0, stems=[], notenet=dict(acc=[.01, .01, .01, .97]))
        self.assertEqual(self.read(), [self.lower, self.upper])
        self.assertEqual(len(self.read([81])), 3)
        self.extra['stems'][0].update(end=155)
        self.assertEqual(len(self.read()), 3)
        self.extra['stems'][0].update(end=132)
        self.lower['stems'] = [dict(direction='down')]
        self.assertEqual(len(self.read()), 3)
        self.lower.update(stems=[], sign=None)
        self.assertEqual(len(self.read()), 3)

    def test_remove_only_the_crossbar(self):
        self.assertEqual(self.read(), [self.lower, self.upper])
        self.assertEqual(self.lower['sign'], 1)
        self.assertNotIn('sign', self.upper)

    def test_preserve_an_independent_note(self):
        self.assertEqual(len(self.read([86])), 3)
        self.extra['stems'][0]['slim'] = 36
        self.assertEqual(len(self.read()), 3)
        self.extra['stems'][0]['slim'] = 10
        self.extra['notenet'] = dict(acc=[0.1, 0.9])
        self.assertEqual(len(self.read()), 3)

    def test_require_the_chord_and_its_sharp(self):
        self.lower['sign'] = None
        self.assertEqual(len(self.read()), 3)
        self.lower['sign'] = 1
        self.upper['sign'] = 1
        self.assertEqual(len(self.read()), 3)
        self.upper['sign'] = None
        self.lower['cy'] += 20
        self.assertEqual(len(self.read()), 3)
