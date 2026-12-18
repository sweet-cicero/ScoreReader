"""Check detached upper stems on repeated handwritten notes."""
import unittest

from scorereader.music import staff_columns
from scorereader.symbols import restore_unison_stems


def quarter(x, unison=False):
    stems = [dict(direction='down', x=x - 12, end=203, length=53)]
    if unison:
        stems.append(dict(direction='up', x=x + 12, end=90, length=60))
    return dict(staff=0, cx=x, cy=150, x0=x - 12, x1=x + 12, place=0, hollow=False,
                stems=stems, tails={stem['direction']: 0 for stem in stems})


class UnisonStemTest(unittest.TestCase):
    def setUp(self):
        staff = dict(space=20, rows=[110, 130, 150, 170, 190], x0=0, x1=330)
        self.stroke = dict(x=120, y0=88, y1=138, slim=True)
        self.layers = dict(staves=[staff], strokes=[self.stroke], _handwritten_page=True)
        self.heads = [quarter(100), quarter(190, unison=True)]
        self.bars = {0: []}

    def test_two_voices_share_the_pickup(self):
        self.stroke.update(y1=151, y0=86)
        upper = dict(quarter(202), place=2, cy=130, stems=[dict(direction='up', x=214, end=73, length=57)])
        notes = [quarter(100), quarter(200), upper, quarter(255), quarter(296)]
        restore_unison_stems(self.layers, notes, {0: [151]})
        bar = staff_columns(self.layers['staves'][0], notes, [151], 20)[0]
        self.assertEqual([n['voice'] for n in bar[0]], [1, 2])
        for end, edges in [(130, [151]), (151, []), (151, [121, 151])]:
            self.stroke['y1'] = end
            notes[0] = quarter(100)
            restore_unison_stems(self.layers, notes, {0: edges})
            self.assertEqual(len(notes[0]['stems']), 1)
        notes[2] = quarter(202)
        restore_unison_stems(self.layers, notes, {0: [151]})
        self.assertEqual(len(notes[0]['stems']), 1)

    def test_detached_stem_on_the_last_dotted_half(self):
        first = dict(quarter(70, unison=True), hollow=True)
        middle = quarter(150)
        last = dict(quarter(235), hollow=True, dot=True)
        self.stroke.update(x=246, y0=107, y1=138)
        notes = [first, middle, last]
        restore_unison_stems(self.layers, notes, {0: [246]})
        self.assertEqual(len(last['stems']), 1)
        first['place'] = 2
        restore_unison_stems(self.layers, notes, self.bars)
        self.assertEqual(len(last['stems']), 1)
        first['place'] = 0
        restore_unison_stems(self.layers, notes, self.bars)
        self.assertEqual(last['tails'], {'up': 0, 'down': 0})
        bar, = staff_columns(self.layers['staves'][0], notes, [], 20)
        self.assertEqual([(n['voice'], n['length']) for n in bar[-1]], [(1, 3), (2, 3)])

    def test_restore_first_upper_stem(self):
        restore_unison_stems(self.layers, self.heads, self.bars)
        notes = staff_columns(self.layers['staves'][0], self.heads, [], 20)
        self.assertEqual([[event['voice'] for event in column] for column in notes[0]], [[1, 2], [1, 2]])
        self.assertEqual(self.heads[0]['tails'], {'up': 0, 'down': 0})

    def test_keep_one_voice(self):
        for key, value in [('slim', False), ('y1', 120), ('y0', 63), ('x', 131)]:
            with self.subTest(key=key):
                self.layers['strokes'] = [dict(self.stroke, **{key: value})]
                restore_unison_stems(self.layers, self.heads, self.bars)
                self.assertEqual(len(self.heads[0]['stems']), 1)

    def test_require_a_repeat_in_the_same_bar(self):
        restore_unison_stems(self.layers, self.heads, {0: [150]})
        self.assertEqual(len(self.heads[0]['stems']), 1)
        self.heads[1]['place'] = 1
        restore_unison_stems(self.layers, self.heads, self.bars)
        self.assertEqual(len(self.heads[0]['stems']), 1)

    def test_keep_a_chord(self):
        self.heads.append(dict(quarter(99), cy=128, place=2))
        restore_unison_stems(self.layers, self.heads, self.bars)
        self.assertEqual(len(self.heads[0]['stems']), 1)


if __name__ == '__main__':
    unittest.main()
