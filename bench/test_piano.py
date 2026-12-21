"""Check whole notes on small staves below a choir."""
import unittest

import cv2
import numpy as np

from scorereader import piano


class PianoTest(unittest.TestCase):
    def setUp(self):
        self.staves = [dict(system=0, space=24)] * 4
        self.ink = np.zeros((340, 300), np.uint8)
        for y in (80, 240):
            rows = list(range(y - 40, y + 41, 20))
            self.staves.append(dict(system=0, space=20, x0=0, x1=300, rows=rows))
            for row in rows:
                cv2.line(self.ink, (0, row), (299, row), 1, 2)
        self.layers = dict(ink=self.ink, staves=self.staves)
        self.clefs = ['G', 'G', 'G', 'F', 'G', 'F']

    def ring(self, x, y, line=False):
        cv2.ellipse(self.ink, (x, y), (14, 9), 0, 0, 360, 1, -1)
        cv2.ellipse(self.ink, (x, y), (5, 7), -14, 0, 360, 0, -1)
        if line:
            cv2.line(self.ink, (x - 15, y), (x + 15, y), 1, 2)

    def test_bass_clef_before_a_barline(self):
        bare = np.zeros_like(self.ink)
        cv2.ellipse(bare, (165, 220), (10, 11), 0, 180, 370, 1, 4)
        cv2.circle(bare, (156, 220), 5, 1, -1)
        cv2.line(bare, (176, 219), (172, 232), 1, 6)
        cv2.line(bare, (172, 232), (155, 249), 1, 1)
        for y in (213, 226):
            cv2.circle(bare, (186, y), 3, 1, -1)
        heads = [dict(staff=5, cx=x, cy=220, hollow=True, stems=[]) for x in (100, 156)]
        self.clefs[5] = 'G'
        args = dict(bare=bare, staves=self.staves), [(4, 5)], self.clefs, {5: [0, 200, 300]}, heads
        self.assertEqual(piano.bass_changes(*args), {5: 200})
        self.assertEqual([h['cx'] for h in heads], [100])
        bare[220:, 182:190] = 0
        self.assertEqual(piano.bass_changes(*args), {})

    def test_tie_over_a_bass_clef_change(self):
        from fractions import Fraction
        from scorereader.music import build_staff

        def event(place, **head):
            return dict(x=100, voice=1, length=Fraction(4), place=place, head=head)

        bars = [[[event(-6, sign=1, tie_start=True)]], [[event(6, tie_stop=True)]],
                [[event(2, sign=1)]]]
        result = build_staff(self.staves[5], [], [], 'G', 0, 20, bars, measure_clefs=['G', 'F', 'F'])
        self.assertEqual([(n['step'], n['alter'], n['octave']) for bar in result for n in bar],
                         [('C', 1, 4), ('C', 1, 4), ('F', 1, 3)])
        self.assertTrue(result[0][0]['tie_start'] and result[1][0]['tie_stop'])

    def test_small_piano_pair(self):
        self.assertEqual(piano.reduced_pairs(self.staves, self.clefs), [(4, 5)])
        self.assertEqual(piano.reduced_pairs(self.staves, ['G'] * 6), [])
        self.assertEqual(piano.reduced_pairs(self.staves, ['G'] * 6, include_treble=True), [(4, 5)])
        self.staves[-1]['space'] = 24
        self.assertEqual(piano.reduced_pairs(self.staves, self.clefs), [])

    def test_chord_and_single_ring(self):
        self.ring(100, 110)
        self.ring(100, 130)
        self.ring(101, 240, line=True)
        self.ring(220, 240, line=True)
        notes = piano.whole_notes(self.layers, [], [(4, 5)])
        self.assertCountEqual([(n['staff'], n['place']) for n in notes], [(4, -3), (4, -5), (5, 0)])
        self.assertEqual(piano.whole_notes(self.layers, notes, [(4, 5)]), [])

    def test_upper_whole_note_continues_into_a_chord_over_four_quarters(self):
        self.ring(42, 70)
        self.ring(254, 70)
        moving = [dict(staff=4, cx=x, place=-1, hollow=False, stems=[dict(direction='down')])
                  for x in (42, 95, 148, 201)]

        def held():
            return any(n['staff'] == 4 and abs(n['cx'] - 42) <= 1 and n['place'] == 1
                       for n in piano.whole_notes(self.layers, moving, [(4, 5)]))

        self.assertFalse(held())
        self.ring(254, 110)
        self.assertTrue(held())
        moving[2]['tails'] = {'down': 1}
        self.assertFalse(held())

    def test_second_on_a_shared_stem(self):
        for x, y in ((90, 120), (110, 110)):
            cv2.ellipse(self.ink, (x, y), (12, 6), -30, 0, 360, 1, -1)
            cv2.ellipse(self.ink, (x, y), (10, 3), -30, 0, 360, 0, -1)
        for row in self.staves[4]['rows']:
            cv2.line(self.ink, (0, row), (299, row), 1, 2)
        cv2.line(self.ink, (100, 40), (100, 120), 1, 2)
        bass = dict(staff=5, cx=94, hollow=True)

        def read(heads):
            return piano.paired_halves(self.layers, heads, [(4, 5)], {4: [50, 180]})

        self.assertEqual(read([]), [])
        notes = read([bass])
        self.assertEqual([n['place'] for n in notes], [-4, -3])
        self.assertEqual([n['stems'][0]['x'] for n in notes], [100, 100])
        self.assertEqual(read([bass] + notes), [])
        self.ink[:, 103:] = 0
        for row in self.staves[4]["rows"]:
            cv2.line(self.ink, (103, row), (299, row), 1, 2)
        self.assertEqual(read([bass]), [])


class PianoVoiceTest(unittest.TestCase):
    def chord(self, onset, voice, pitches, length=1):
        direction = 'up' if voice == 1 else 'down'
        stem = dict(direction=direction, x=40 + onset * 40, end=90)
        return [dict(voice=voice, midi=pitch, onset=onset, length=length, head=dict(stems=[dict(stem)]))
                for pitch in pitches]

    def displaced(self, x=56, whole=0.9):
        high, low = self.chord(0, 2, [69], 4)[0], self.chord(0, 1, [62], 2)[0]
        first, second = self.chord(4, 2, [67], 2)[0], self.chord(6, 2, [66], 2)[0]
        high.update(place=5, x=40, head=dict(hollow=True, stems=[]))
        low.update(place=1, x=40)
        low['head'].update(hollow=True, cy=60, x0=30, x1=50, notenet=dict(kind=[0, 1 - whole, whole]))
        low['head']['stems'][0].update(x=50, end=30)
        first.update(place=4, x=x)
        first['head']['stems'][0]['x'] = x - 6
        second.update(place=3, x=150)
        notes = [high, low, first, second]
        piano.normalize_chord_voice([notes])
        return [(n['voice'], n['onset'], n['length']) for n in notes]

    def test_entry_over_a_held_bass_requires_each_choir_attack(self):
        bar = [dict(voice=1, place=-3, onset=0, length=4, head=dict(hollow=True, stems=[]))]
        for t in (4, 5):
            n, = self.chord(t, 1, [56])
            bar.append(dict(n, x=40 * t, place=1))
        above = [dict(x=160, onset=2), dict(x=200, onset=3)]
        piano.held_bass(bar, above[:1], 20)
        self.assertEqual([n['onset'] for n in bar], [0, 4, 5])
        piano.held_bass(bar, above, 20)
        self.assertEqual([(n['voice'], n['onset']) for n in bar], [(2, 0), (1, 2), (1, 3)])

    def test_displaced_half_note_between_whole_notes(self):
        self.assertEqual(self.displaced(), [(1, 0, 4), (1, 0, 4), (2, 0, 2), (2, 2, 2)])

    def test_whole_chord_beside_a_moving_upper_voice(self):
        for shift, step, duration, move in [(17, 1, 2, True), (35, 1, 2, False), (17, 3, 2, False), (17, 1, 1, False)]:
            with self.subTest(shift=shift, step=step, duration=duration):
                first, = self.chord(0, 1, [74])
                first.update(x=40, place=step + 1)
                chord = self.chord(1, 1, [72, 67, 63], 4)
                for n, place in zip(chord, [1, -2, -4]):
                    n.update(x=40 + shift, place=place, head=dict(hollow=True, stems=[], x0=47, x1=67))
                chord[-1]['voice'] = 2
                second, = self.chord(5, 1, [72])
                second.update(x=115, place=1, slur_start=True)
                last, = self.chord(6, 1, [74], duration)
                last.update(x=155, place=2, slur_stop=True)
                notes = [first] + chord + [second, last]
                piano.normalize_chord_voice([notes])
                self.assertEqual([n['onset'] for n in notes], [0, 0, 0, 0, 1, 2] if move else [0, 1, 1, 1, 5, 6])
                self.assertEqual([n['voice'] for n in chord], [2, 2, 2] if move else [1, 1, 2])

    def test_keep_separate_stems(self):
        expected = [(2, 0, 4), (1, 0, 2), (2, 4, 2), (2, 6, 2)]
        self.assertEqual(self.displaced(x=75), expected)
        self.assertEqual(self.displaced(whole=0.2), expected)

    def test_change_of_stem_direction(self):
        first = self.chord(0, 1, [60, 67], 3)
        second = self.chord(3, 2, [64, 71])
        piano.normalize_chord_voice([first + second])
        self.assertEqual([(n['voice'], n['onset']) for n in second], [(1, 3), (1, 3)])

    def test_shared_rest(self):
        first = self.chord(0, 1, [60])
        rests = [dict(voice=v, rest=True, onset=1, length=1) for v in (1, 2)]
        second = self.chord(2, 2, [64, 71])
        piano.normalize_chord_voice([first + rests + second])
        self.assertEqual([n['voice'] for n in second], [1, 1])
        self.assertEqual([n['voice'] for n in rests], [1, 2])

    def test_bar_of_downstems(self):
        previous = self.chord(0, 1, [64, 67, 71])
        following = self.chord(0, 1, [65, 69])
        middle = self.chord(0, 2, [67, 76]) + self.chord(1, 2, [74])
        piano.normalize_chord_voice([previous, middle, following])
        self.assertEqual([n['voice'] for n in middle], [1, 1, 1])

    def test_keep_separate_voice_in_middle_bar(self):
        up = self.chord(0, 1, [64, 67])
        down = self.chord(0, 2, [67, 76])
        for before, after in ((up, []), ([], up), (down, up), (up, down)):
            middle = self.chord(0, 2, [67, 76]) + self.chord(1, 2, [74])
            piano.normalize_chord_voice([before, middle, after])
            self.assertEqual([n['voice'] for n in middle], [2, 2, 2])
        for change in (dict(onset=2), dict(tie_start=True), dict(rest=True), dict(head={})):
            middle = self.chord(0, 2, [67, 76]) + self.chord(1, 2, [74])
            middle[-1].update(change)
            piano.normalize_chord_voice([up, middle, up])
            self.assertEqual([n['voice'] for n in middle], [2, 2, 2])

    def test_keep_overlaps_and_separate_stems(self):
        first = self.chord(0, 1, [60, 67], 2)
        for onset in (1, 3):
            second = self.chord(onset, 2, [64, 71])
            piano.normalize_chord_voice([first + second])
            self.assertEqual([n['voice'] for n in second], [2, 2])
        second = self.chord(2, 2, [64, 71])
        second[1]['head']['stems'][0]['x'] += 10
        piano.normalize_chord_voice([first + second])
        self.assertEqual([n['voice'] for n in second], [2, 2])

    def test_tie_into_a_chord(self):
        start = self.chord(0, 1, [75])
        first = self.chord(0, 2, [75, 72, 67])
        last = self.chord(1, 1, [64])
        first[0]['head']['tie_stop'] = True
        piano.normalize_chord_voice([start, first + last])
        self.assertEqual(first[0]['voice'], 2)
        start[0]['head']['tie_start'] = True
        piano.normalize_chord_voice([start, first + last])
        self.assertEqual([n['voice'] for n in first], [1, 1, 1])
        self.assertTrue(first[0]['tie_stop'])
        self.assertTrue(start[0]['tie_start'])
