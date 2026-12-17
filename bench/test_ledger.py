"""Check quarters near the first ledger line in two-part systems."""
import unittest
from unittest.mock import patch

import numpy as np

from scorereader import ledger


def head(x, direction, place, hollow=False, staff=0, **fields):
    return dict(cx=x, staff=staff, place=place, hollow=hollow, tails={direction: 0},
                stems=[dict(x=x + (14 if direction == 'up' else -14), direction=direction)], **fields)


class LedgerTest(unittest.TestCase):
    def setUp(self):
        staves = [dict(space=20, rows=list(range(y, y + 81, 20)), system=0) for y in (40, 240)]
        ink = np.zeros((400, 490), np.uint8)
        ink[143:146, 90:161] = 1
        ink[147:154, 119:130] = 1
        ink[136:141, 138:145] = 1
        self.layers = dict(staves=staves, ink=ink, _handwritten_page=True,
                           strokes=[dict(x=120, y0=144, y1=197, slim=True)])
        self.bars = {0: [30, 440], 1: [33, 438]}
        self.heads = [head(100, 'up', -5, True, ledgers=[144]), head(201, 'down', -8, raw_cy=154, ledgers=[144]),
                      head(260, 'up', -4, True), head(300, 'down', -5), head(365, 'down', -7, raw_cy=144, ledgers=[144]),
                      head(97, 'up', 2, True, 1), head(98, 'down', -2, True, 1)]
        self.scores = dict(kind=np.ones((5, 1)), acc=np.ones((5, 1)))

    def read(self, rests=()):
        with patch.object(ledger.notenet, 'predict', return_value=self.scores):
            size = len(self.heads)
            ledger.restore_quarters(self.layers, self.heads, self.bars, rests, {})
            return self.heads[size:]

    def test_lower_voice_and_ledger_alignment(self):
        added, = self.read()
        self.assertEqual((added['place'], added['stems'][0]['direction']), (-6, 'down'))
        self.assertTrue(added['from_fragment'])
        self.assertEqual((self.heads[1]['place'], self.heads[4]['place']), (-7, -6))
        self.assertEqual(self.read(), [])

    def test_second_ledger(self):
        self.layers['ink'][164, 182:221] = 1
        self.read()
        self.assertEqual(self.heads[1]['place'], -8)

    def test_context(self):
        self.assertEqual(self.read([dict(staff=0, x=145)]), [])
        self.heads.pop()
        self.assertEqual(self.read(), [])
        self.assertEqual(self.heads[1]['place'], -8)

    def test_ink(self):
        self.layers['ink'][:142] = 0
        self.assertEqual(self.read(), [])

    def test_model(self):
        self.scores['kind'][:3] = 0.2
        self.assertEqual(self.read(), [])
        self.scores['kind'][:] = 1
        self.scores['acc'][0] = 0
        self.assertEqual(self.read(), [])
        self.assertEqual(self.heads[1]['place'], -8)

    def test_upper_voice(self):
        self.layers['strokes'] = [dict(x=360, y0=80, y1=110, slim=True)]
        self.layers['ink'][127:133, 338:346] = 1
        self.layers['ink'][127:133, 352:360] = 1
        self.heads = [head(95, 'up', -4, True, dot=True), head(100, 'down', -5, True), head(213, 'down', -6),
                      head(345, 'down', -7, True, ledgers=[140], notenet={'kind': [0.98]}),
                      head(340, 'up', 2, staff=1), head(340, 'down', -2, staff=1)]
        self.layers['strokes'][0]['slim'] = False
        self.assertEqual(self.read(), [])
        self.layers['strokes'][0]['slim'] = True
        added, = self.read()
        self.assertEqual((added['place'], added['stems'][0]['direction']), (-5, 'up'))
        self.assertEqual(self.read(), [])
