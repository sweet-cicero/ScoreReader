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

    def test_detached_upper_stem_above_opening_ledger_line(self):
        for case in ('both', 'wrong line', 'barline', 'different height', 'no upper voice', 'two strokes'):
            with self.subTest(case=case):
                first = dict(quarter(100), cy=210, place=-6 if case != 'wrong line' else -4)
                low = dict(quarter(210), cy=210, place=-6)
                high = dict(quarter(215), cy=200, place=-5, tails={'up': 0},
                            stems=[dict(direction='up', x=225, end=142, length=58)])
                heads = [first, low] if case == 'no upper voice' else [first, low, high]
                stroke = dict(self.stroke, y0=122 if case == 'different height' else 145, y1=190)
                strokes = [stroke, dict(stroke, x=116)] if case == 'two strokes' else [stroke]
                layers = dict(self.layers, strokes=strokes)
                edges = [152] if case == 'barline' else []
                restore_unison_stems(layers, heads, {0: edges})
                if case == 'both':
                    bar, = staff_columns(layers['staves'][0], heads, [], 20)
                    self.assertEqual(sorted((n['voice'], n['length']) for n in bar[0]), [(1, 1), (2, 1)])
                    self.assertEqual(first['stems'][1]['end'], 145)
                else:
                    self.assertEqual(first['tails'], {'down': 0})

    def test_shared_accidental_after_a_breve_ison(self):
        first = dict(quarter(60, True), dot=True)
        first['stems'] = [first['stems'][1]]
        cue = dict(quarter(60), hollow=True, breve=True, place=-7, cy=220, stems=[])
        eighth = dict(quarter(130, True), tails={'up': 1, 'down': 1})
        signed = dict(quarter(200, True), sign=-1, accidental='flat-up')
        last = dict(quarter(280, True), hollow=True)
        bar, = staff_columns(self.layers['staves'][0], [first, cue, eighth, signed, last], [], 20)
        for column in bar[1:]:
            self.assertEqual(sorted(n['voice'] for n in column), [1, 2])
        self.assertEqual([n['head']['accidental'] for n in bar[2]], ['flat-up', 'flat-up'])

    def test_altered_eighth_between_shared_quarters(self):
        import cv2
        import numpy as np

        for case in ('both', 'no flag', 'no stem', 'barline', 'different pitch', 'no dot'):
            with self.subTest(case=case):
                first = dict(quarter(75, True), dot=case != 'no dot')
                last = quarter(240, True)
                if case == 'different pitch':
                    last.update(place=2, cy=130)
                eighth = dict(quarter(160), place=-1, cy=160, sign=1, tails={'up': 1},
                              stems=[dict(direction='up', x=168, end=110, length=50)])
                notes = [first, eighth, last]
                bare = self.layers['bare'] = np.zeros((240, 330), np.uint8)
                if case != 'no stem':
                    cv2.line(bare, (154, 160), (154, 200), 1, 3)
                if case != 'no flag':
                    cv2.line(bare, (154, 198), (170, 186), 1, 4)
                edges = [195] if case == 'barline' else []
                restore_unison_stems(self.layers, notes, {0: edges})
                if case == 'both':
                    bar, = staff_columns(self.layers['staves'][0], notes, [], 20)
                    self.assertEqual(sorted((n['voice'], n['length'], n['head']['sign']) for n in bar[1]),
                                     [(1, .5, 1), (2, .5, 1)])
                else:
                    self.assertEqual(eighth['tails'], {'up': 1})

    def test_wide_shared_half_before_two_unisons(self):
        head = dict(quarter(100), hollow=True, x0=85, x1=117)
        notes = [head, quarter(190, True), quarter(260, True)]
        self.stroke.update(x=123, y0=98, y1=151)
        restore_unison_stems(self.layers, notes, {0: [180]})
        self.assertEqual(head['tails'], {'down': 0})
        self.stroke['y1'] = 143
        restore_unison_stems(self.layers, notes, self.bars)
        self.assertEqual(head['tails'], {'down': 0})
        self.stroke['y1'] = 151
        restore_unison_stems(self.layers, notes, self.bars)
        bar, = staff_columns(self.layers['staves'][0], notes, [], 20)
        self.assertEqual(sorted((n['voice'], n['length']) for n in bar[0]), [(1, 2), (2, 2)])

    def test_separate_upper_beam_at_first_chord(self):
        import numpy as np

        def eighth(x, y, direction):
            stem = dict(direction=direction, x=x + (10 if direction == 'up' else -10),
                        end=y + (-50 if direction == 'up' else 50), length=50,
                        marks=[dict(beam=True)])
            return dict(quarter(x), place=(150-y)/10, cy=y, stems=[stem], tails={direction: 1})

        notes = [eighth(100, 140, 'down'), eighth(102, 160, 'down'),
                 eighth(164, 130, 'up'), eighth(165, 150, 'down')]
        notes[0]['stems'][0].update(x=99, end=169, length=29, marks=[])
        self.stroke.update(x=111, y0=90, y1=140)
        ink = self.layers['ink'] = np.zeros((240, 330), np.uint8)
        restore_unison_stems(self.layers, notes, self.bars)
        self.assertEqual(notes[0]['tails'], {'down': 1})
        for x in range(111, 175):
            y = round(90 - 10 * (x - 111) / 63)
            ink[y:y+6, x] = 255
        restore_unison_stems(self.layers, notes, {0: [145]})
        self.assertEqual(notes[0]['tails'], {'down': 1})
        restore_unison_stems(self.layers, notes, self.bars)
        self.assertEqual(notes[0]['tails'], {'up': 1})
        bar, = staff_columns(self.layers['staves'][0], notes, [], 20)
        self.assertEqual([sorted(n['voice'] for n in chord) for chord in bar], [[1, 2], [1, 2]])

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
