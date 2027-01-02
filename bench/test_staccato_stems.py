"""Check staccato dots on single choral lines."""
import copy
import unittest

import cv2
import numpy as np

from scorereader.articulations import _quarter_dots, detect, without_dot_stems
from scorereader.music import normalize_choral_voice


class StaccatoStemTest(unittest.TestCase):
    def setUp(self):
        self.staff = dict(number=2, space=20, rows=[100, 120, 140, 160, 180])
        self.row = []
        for x in (60, 140, 220, 300):
            stem = dict(direction='down', x=x-12, end=204, slim=55)
            self.row.append(dict(staff=0, cx=x, cy=140, stems=[stem], tails={'down': 0}))
        for head in self.row[1::2]:
            head['stems'].append(dict(direction='up', x=head['cx']+1, length=30, inked=12))
            head['tails']['up'] = 0

    def test_detached_dot_over_one_downstem(self):
        ink = np.zeros((240, 380), np.uint8)
        for x in (60, 140, 220, 300):
            cv2.ellipse(ink, (x, 140), (13, 10), -20, 0, 360, 1, -1)
        cv2.ellipse(ink, (140, 116), (4, 5), 0, 0, 360, 1, -1)
        self.row[1]['stems'][1]['end'] = 110
        self.row[-1]['stems'].pop()
        self.row[-1]['tails'].pop('up')

        def count(bare):
            row = without_dot_stems(copy.deepcopy(self.row), [self.staff], 1, bare)
            return len(row[1]['stems'])

        self.assertEqual(count(ink), 1)
        self.assertEqual(count(np.zeros_like(ink)), 2)
        connected = ink.copy()
        cv2.line(connected, (140, 116), (140, 140), 1, 2)
        self.assertEqual(count(connected), 2)
        # A second melody can use a real upward stem.
        self.row[2]['stems'][0]['direction'] = 'up'
        self.assertEqual(count(ink), 2)

    def test_tall_staccato_dot_on_a_three_note_melody(self):
        ink = np.zeros((240, 380), np.uint8)
        row = self.row[:3]
        for note in row:
            cv2.ellipse(ink, (note['cx'], 140), (13, 10), -20, 0, 360, 1, -1)
        cv2.ellipse(ink, (140, 120), (4, 6), 0, 0, 360, 1, -1)
        row[1]['stems'][1]['end'] = 114
        connected = ink.copy()
        cv2.line(connected, (140, 120), (140, 140), 1, 2)
        for bare in (None, connected, np.zeros_like(ink)):
            kept = without_dot_stems(copy.deepcopy(row), [self.staff], 4, bare)
            self.assertEqual(len(kept[1]['stems']), 2)
        notes = without_dot_stems(row, [self.staff], 1, ink)
        self.assertEqual([len(note['stems']) for note in notes], [1, 1, 1])
        marks = detect(dict(bare=ink), [dict(self.staff, x0=5, x1=370)], notes)
        self.assertEqual([(m['mark'], m['target_x']) for m in marks], [('staccato', 140)])

    def test_short_downstem_needs_a_separate_round_dot(self):
        ink = np.zeros((240, 380), np.uint8)
        for note in self.row:
            cv2.ellipse(ink, (note['cx'], 140), (13, 10), -20, 0, 360, 1, -1)
        cv2.ellipse(ink, (140, 120), (4, 5), 0, 0, 360, 1, -1)
        self.row[-1]['stems'].pop()
        self.row[-1]['tails'].pop('up')
        down, up = self.row[1]['stems']
        up.update(end=115, length=25)
        down.update(length=50, end=190, slim=38)

        def count(bare):
            row = without_dot_stems(copy.deepcopy(self.row), [self.staff], 1, bare)
            return len(row[1]['stems'])

        self.assertEqual(count(ink), 1)
        self.assertEqual(count(np.zeros_like(ink)), 2)
        down.update(length=42, end=182)
        self.assertEqual(count(ink), 2)
        down.update(length=50, end=190)
        ink[120:140, 140] = 1
        self.assertEqual(count(ink), 2)

    def test_keep_one_voice(self):
        fragment = dict(staff=0, cx=49, cy=172, from_handdet=True, local_ink_w=0.25, tails={'down': 0},
                        stems=[dict(direction='down', x=48, end=204, handdet_stem=True)])
        heads = without_dot_stems([fragment] + self.row, [self.staff], 6)
        self.assertEqual(heads, self.row)
        self.assertEqual([len(h['stems']) for h in heads], [1] * 4)
        self.assertTrue(all('up' not in h['tails'] for h in heads))
        notes = [dict(onset=i, length=1, voice=2, head=h, place=0) for i, h in enumerate(heads)]
        notes[0].update(voice=1, place=-1)
        normalize_choral_voice([notes], 2, 6)
        self.assertEqual([n['voice'] for n in notes], [1] * 4)

    def test_keep_unison_or_chord(self):
        for change in (dict(x=151), dict(length=62), dict(inked=55), dict(marks=[{}])):
            with self.subTest(change=change):
                row = copy.deepcopy(self.row)
                row[1]['stems'][1].update(change)
                without_dot_stems(row, [self.staff], 6)
                self.assertEqual(len(row[-1]['stems']), 2)
        row = self.row + [dict(self.row[0], cx=50)]
        self.assertEqual(without_dot_stems(row, [self.staff], 6), row)
        self.assertEqual(len(row[1]['stems']), 2)

    def test_dots_at_shared_choir_attacks(self):
        image = np.zeros((640, 600), np.uint8)
        heads = []
        staves = []
        for i in range(4):
            y = 80 + i * 140
            staves.append(dict(space=20, x0=10, x1=590, rows=[y + t for t in (-40, -20, 0, 20, 40)], system=0))
            for j, x in enumerate((100, 200, 300, 400)):
                heads.append(dict(cx=x, cy=y, staff=i, stems=[dict(direction='down', end=y + 70)]))
                if j == 1 or i == 3 or (i == 2 and j == 3):
                    continue
                if i == j == 0:
                    cv2.circle(image, (x, y - 30), 4, 1, -1)
                else:
                    cv2.rectangle(image, (x - 3, y - 32), (x + 3, y - 19), 1, -1)

        def read():
            return sorted((m['staff'], m['target_x']) for m in detect(dict(bare=image), staves, heads)
                          if m['mark'] == 'staccato')

        expected = [(i, x) for i in range(3) for x in (100, 300)]
        self.assertEqual(read(), expected)
        # The third part must confirm both attacks in the same system.
        staves[2]['system'] = 1
        self.assertEqual(read(), [(0, 100)])
        staves[2]['system'] = 0
        heads[10]['hollow'] = True
        self.assertEqual(read(), [(0, 100)])
        heads[10]['hollow'] = False
        image[:100, :150] = 0
        self.assertEqual(read(), [])

    def test_require_a_visible_dot_for_each_note(self):
        heads = without_dot_stems(self.row, [self.staff], 6)
        dots = np.array([[138, 99, 5, 12, 48], [217, 115, 6, 6, 28], [298, 115, 5, 5, 19]])
        out = [dict(mark='staccato', staff=0, target_x=60)]
        for partial in (dots[:2], np.vstack((dots, dots[1]))):
            _quarter_dots(partial, self.staff, heads, out, 0)
            self.assertEqual(len(out), 1)
        _quarter_dots(dots, self.staff, heads, out, 0)
        self.assertEqual([d['target_x'] for d in out], [60, 140, 220, 300])
