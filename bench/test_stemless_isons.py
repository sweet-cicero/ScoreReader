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

    def test_natural_beside_a_small_ison_on_a_ledger_line(self):
        import cv2
        import numpy as np

        from scorereader.drone import small_isons

        staves = [dict(x0=10, x1=450, space=24, rows=list(range(y, y + 97, 24))) for y in (35, 210, 385)]
        ink = np.zeros((600, 490), np.uint8)
        heads = [head(0, 190, -3), head(1, 190, -1), head(1, 181, -5, stem=False), head(2, 240, -4)]
        for staff in staves[:2]:
            y = staff['rows'][4] + 12
            cv2.ellipse(ink, (181, y), (14, 9), 0, 0, 360, 1, -1)
            cv2.ellipse(ink, (181, y), (5, 6), 0, 0, 360, 0, -1)
        y = staves[2]['rows'][4] + 24
        cv2.ellipse(ink, (213, y), (14, 9), 0, 0, 360, 1, -1)
        cv2.ellipse(ink, (213, y), (5, 6), 0, 0, 360, 0, -1)
        cv2.line(ink, (197, y), (229, y), 1, 1)
        layers = dict(bare=ink, staves=staves)
        self.assertEqual(small_isons(layers, heads, {}), (heads, {}))
        cv2.line(ink, (181, y - 22), (181, y + 6), 1, 2)
        cv2.line(ink, (191, y - 7), (191, y + 22), 1, 2)
        for dy in (-6, 6):
            cv2.line(ink, (181, y + dy), (191, y + dy - 1), 1, 3)
        melody, cues = small_isons(layers, heads, {})
        self.assertEqual(melody, [heads[0], heads[1], heads[3]])
        self.assertEqual([row[0]['place'] for row in cues.values()], [-5, -5, -6])
        note, = build_staff(staves[2], [], [], 'G', 2, 24, [[[cues[2][0]]]])[0]
        self.assertEqual((note['midi'], note['accidental']), (60, 'natural'))
        self.assertEqual(small_isons(layers, heads, {2: [226]}), (heads, {}))
        ink[staves[0]['rows'][4]:staves[1]['rows'][0]] = 0
        self.assertEqual(small_isons(layers, heads, {}), (heads, {}))

    def test_single_staff_unison_ends_on_a_small_and_a_full_whole_note(self):
        notes = [head(0, 70, -5), head(0, 110), head(0, 150, -3),
                 head(0, 184, -3, False), head(0, 218, -3, False), head(0, 340)]
        self.heads = notes
        for j in range(3):
            self.double_stem(j)
        notes[4].update(x0=201, x1=235)
        melody, cues = stemless_isons(self.staves[:1], notes, {0: [280]})
        self.assertEqual([m['x'] for m in cues[0]], [70, 184])
        self.assertTrue(cues[0][0]['unison'])
        self.assertEqual([n['cx'] for n in melody], [70, 110, 150, 218, 340])
        _, final = stemless_isons(self.staves[:1], notes[:-1], {})
        self.assertEqual([m['x'] for m in final[0]], [70, 184])
        self.assertTrue(all(len(n['stems']) == 1 for n in melody[:3]))
        for boundary in (130, 200, 370):
            self.assertEqual(stemless_isons(self.staves[:1], notes, {0: [boundary]}), (notes, {}))
        notes[4].update(x0=206, x1=230)
        self.assertEqual(stemless_isons(self.staves[:1], notes, {0: [280]}), (notes, {}))

    def test_two_small_whole_notes_below_a_single_staff(self):
        ledger = head(0, 110, -6, False)
        lower = head(0, 260, -3, False)
        lower.update(stems=[dict(x=270, direction='up')], tails={'up': 1})
        ending = dict(head(0, 410, -3, False), x0=393, x1=427)
        notes = [head(0, 70), ledger, head(0, 111, -2), head(0, 260, -1), lower, head(0, 300), ending]
        bars = {0: [200, 360]}
        melody, cues = stemless_isons(self.staves[:1], notes, bars)
        self.assertEqual([m['x'] for m in cues[0]], [110, 260])
        self.assertEqual([n['cx'] for n in melody], [70, 111, 260, 300, 410])
        self.assertEqual(stemless_isons(self.staves[:1], notes, {0: [360]}), (notes, {}))
        self.assertEqual(stemless_isons(self.staves[:1], notes[:-1], bars), (notes[:-1], {}))
        ledger['place'] = -5
        self.assertEqual(stemless_isons(self.staves[:1], notes, bars), (notes, {}))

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

    def double_stem(self, n):
        h = self.heads[n]
        h['stems'][0]['slim'] = 60
        h['stems'].append(dict(x=h['cx'] - 10, direction='down', slim=60))

    def test_ison_follows_the_unison_notes_until_the_next_cue(self):
        self.double_stem(2)
        self.double_stem(3)
        self.heads[2]['place'] = -3
        self.heads[5]['cx'] -= 10
        melody, cues = stemless_isons(self.staves, self.heads, {})
        self.assertEqual([(m['x'], m.get('unison', False)) for m in cues[0]],
                         [(70, False), (190, True), (340, False)])
        self.assertEqual(len(self.heads[2]['stems']), 2)
        self.assertTrue(all(len(h['stems']) == 1 for h in melody))
        staff = self.staves[0]
        bars = build_staff(staff, [h for h in melody if h['staff'] == 0], [], 'G', 0, 20)

        def pitch(mark):
            return build_staff(staff, [], [], 'G', 0, 20, [[[mark]]])[0][0]

        bar, = held(bars, [cues[0]], pitch, 20, {})
        self.assertEqual([(n['onset'], n['length'], n['midi']) for n in bar],
                         [(0, 1, 64), (1, 1, 65), (2, 1, 64), (3, 1, 62)])

    def test_unison_passage_can_end_on_the_next_staff(self):
        del self.heads[4:6]
        self.double_stem(3)
        melody, cues = stemless_isons(self.staves, self.heads, {})
        self.assertEqual([m['x'] for m in cues[0]], [70, 270])
        self.assertTrue(cues[0][-1]['unison'])
        self.assertEqual(len(melody), 5)

    def test_unison_passage_needs_a_return_to_a_held_note(self):
        self.double_stem(-1)
        melody, cues = stemless_isons(self.staves, self.heads, {})
        self.assertEqual(cues, {})
        self.assertEqual(melody, self.heads)

    def test_a_lower_second_can_move_right_of_the_sung_note(self):
        self.heads[5].update(cx=377, place=-3)
        melody, cues = stemless_isons(self.staves, self.heads, {})
        self.assertEqual([m['x'] for m in cues[0]], [70, 350])
        self.assertEqual(cues[0][1]['place'], -3)
        self.assertNotIn(self.heads[5], melody)

    def test_a_half_note_can_share_the_up_stem_of_the_melody(self):
        self.heads[5].update(place=-4, stems=[dict(x=360, direction='up')])
        melody, cues = stemless_isons(self.staves, self.heads, {})
        self.assertEqual([m['x'] for m in cues[0]], [70, 350])
        self.assertEqual(cues[0][1]['place'], -4)
        self.assertIn(self.heads[4], melody)
        self.assertNotIn(self.heads[5], melody)

    def test_a_half_note_before_a_pickup_does_not_add_beats(self):
        self.staves.append(self.staves[0])
        cue = head(2, 70, stem=False)
        cue['half_stemless_multi'] = True
        self.heads.extend([cue, head(2, 150)])
        melody, cues = stemless_isons(self.staves, self.heads, {})
        self.assertIn(cue, melody)
        self.assertEqual(cues[2], [])
        melody, cues = stemless_isons(self.staves, self.heads, {}, [dict(staff=2, x=50, length=1)])
        self.assertEqual([m['x'] for m in cues[2]], [50])
        self.assertNotIn(cue, melody)

    def test_keep_written_harmony_before_the_first_ison(self):
        self.heads[0]['cx'] = 245
        self.heads[1]['cx'] = 285
        self.heads = self.heads[:2] + self.heads[6:]
        first, last = head(0, 70), head(0, 194)
        upper, lower = head(0, 121, -2), head(0, 120, -4)
        lower.update(hollow=True, stems=[dict(direction='down', x=110)])
        self.heads += [first, upper, lower, last]
        self.double_stem(-4)
        self.double_stem(-1)
        melody, cues = stemless_isons(self.staves, self.heads, {0: [45, 220]})
        self.assertEqual([m['x'] for m in cues[0]], [245])
        for note in (first, upper, lower, last):
            self.assertIn(note, melody)
        self.assertEqual(len(first['stems']), 2)
        _, rejected = stemless_isons(self.staves, self.heads, {0: [45, 180, 220]})
        self.assertFalse(rejected)
        lower['hollow'] = False
        lower['place'] = -5
        _, rejected = stemless_isons(self.staves, self.heads, {0: [45, 220]})
        self.assertFalse(rejected)

    def test_a_lower_quarter_connects_a_unison_to_the_next_ison(self):
        self.double_stem(2)
        self.heads[3]['place'] = -2
        lower = head(0, 272, place=-4)
        lower['stems'] = [dict(direction='down', x=262, slim=60)]
        self.heads.append(lower)
        self.heads[5].update(place=-4, stems=[dict(x=360, direction='up')])
        melody, cues = stemless_isons(self.staves, self.heads, {})
        self.assertEqual([m['x'] for m in cues[0]], [70, 190, 272, 350])
        self.assertNotIn(lower, melody)
        self.heads[5]['place'] = -5
        _, rejected = stemless_isons(self.staves, self.heads, {})
        self.assertEqual(rejected, {})

    def test_two_final_whole_notes_share_a_beat_unless_a_bar_separates_them(self):
        left, right = head(1, 350, stem=False), head(1, 390, stem=False)
        self.heads.extend((left, right))
        melody, cues = stemless_isons(self.staves, self.heads, {})
        self.assertEqual([m['x'] for m in cues[1]], [70, 350])
        self.assertNotIn(left, melody)
        self.assertIn(right, melody)
        melody, cues = stemless_isons(self.staves, self.heads, {1: [370]})
        self.assertEqual([m['x'] for m in cues[1]], [70])
        self.assertIn(left, melody)

    def test_final_whole_notes_after_a_chord(self):
        upper = head(0, 70, place=-3)
        lower = head(0, 70, place=-5, stem=False)
        lower['stems'] = [dict(x=60, direction='down')]
        left = dict(head(0, 300, stem=False), x1=316)
        right = dict(head(0, 342, stem=False), x0=326)
        notes = [dict(h, crisp_page=True) for h in (upper, lower, head(0, 160), left, right)]

        def ending(heads, bars=()):
            measures = build_staff(self.staves[0], heads, bars, 'G', 0, 20)
            return [(n['voice'], n['onset'], n['length']) for n in measures[-1][-2:]]

        self.assertEqual(ending(notes), [(1, 2, 4), (2, 2, 4)])
        self.assertEqual(ending(notes[2:]), [(1, 1, 4), (1, 5, 4)])
        self.assertEqual(ending(notes, [220]), [(1, 0, 4), (1, 4, 4)])
        notes[-1]['place'] = -3
        self.assertEqual(ending(notes), [(1, 2, 4), (1, 6, 4)])

    def test_a_whole_note_below_a_rest_starts_with_the_rest(self):
        self.staves.append(self.staves[0])
        cue = head(2, 70, stem=False)
        self.heads.extend([cue, head(2, 175)])
        melody, cues = stemless_isons(self.staves, self.heads, {}, [dict(staff=2, x=35, length=1)])
        self.assertEqual([m['x'] for m in cues[2]], [35])
        self.assertNotIn(cue, melody)

    def test_pickup_after_a_barline_needs_a_rest_in_that_measure(self):
        self.staves.append(self.staves[0])
        cue = head(2, 220, stem=False)
        self.heads.extend([head(2, 90), cue, head(2, 275)])
        rests = [dict(staff=2, x=168, length=1)]
        melody, cues = stemless_isons(self.staves, self.heads, {2: [140]}, rests)
        self.assertEqual([m['x'] for m in cues[2]], [168])
        self.assertNotIn(cue, melody)
        for bars in ({2: [183]}, {2: [230]}, {}):
            melody, _ = stemless_isons(self.staves, self.heads, bars, rests)
            self.assertIn(cue, melody)

    def test_a_slur_across_one_unison_stem_does_not_shorten_a_quarter(self):
        self.double_stem(2)
        self.double_stem(3)
        self.heads[5]['cx'] -= 10
        note = self.heads[2]
        note.update(tails=dict(up=1, down=0), stemnet_nomark_01='up')
        for marked in (False, True):
            note['stems'][0]['marks'] = [dict(beam=True)] if marked else []
            melody, _ = stemless_isons(self.staves, self.heads, {})
            self.assertEqual(melody[1]['tails']['up'], int(marked))
            self.assertEqual(note['tails']['up'], 1)

    def test_opposing_beams_confirm_short_unison_stems(self):
        for n in (2, 3):
            self.double_stem(n)
            h = self.heads[n]
            h['tails'] = dict(up=1, down=1)
            for stem in h['stems']:
                stem.update(slim=21, marks=[dict(beam=True, witness=True)])
        self.heads[5]['cx'] -= 10
        melody, cues = stemless_isons(self.staves, self.heads, {})
        self.assertTrue(cues[0][1]['unison'])
        bars = build_staff(self.staves[0], [h for h in melody if h['staff'] == 0], [], 'G', 0, 20)
        self.assertEqual([n['onset'] for n in bars[0]], [0, 1, 1.5, 2])
        self.heads[2]['stems'][0]['marks'] = []
        _, cues = stemless_isons(self.staves, self.heads, {})
        self.assertEqual(cues, {})

    def test_both_short_stems_must_touch_a_beam(self):
        self.double_stem(3)
        self.heads[5]['cx'] -= 10
        h = self.heads[3]
        h['tails'] = dict(up=1, down=1)
        h['stems'][0]['x'] += 10
        for stem in h['stems']:
            stem.update(slim=19, marks=[dict(beam=True, witness=True)])
        _, cues = stemless_isons(self.staves, self.heads, {})
        self.assertTrue(cues[0][1]['unison'])
        h['stems'][1]['marks'] = []
        _, cues = stemless_isons(self.staves, self.heads, {})
        self.assertFalse(cues)

    def test_a_natural_before_a_unison_cue_applies_to_both_parts(self):
        self.heads[0].update(place=-6, sign=0)
        self.heads[1].update(place=-6)
        melody, cues = stemless_isons(self.staves, self.heads, {})
        staff = self.staves[0]
        bars = build_staff(staff, [h for h in melody if h['staff'] == 0], [], 'G', 2, 20)

        def pitch(mark):
            return build_staff(staff, [], [], 'G', 2, 20, [[[mark]]])[0][0]

        drone, = held(bars, [cues[0]], pitch, 20, {})
        for n in (bars[0][0], drone[0]):
            self.assertEqual((n['midi'], n['accidental']), (60, 'natural'))
        self.assertEqual(bars[0][0]['unison_cue_x'], drone[0]['x'])
        self.assertIsNone(self.heads[1].get('sign'))
        self.heads[1]['sign'] = 1
        melody, _ = stemless_isons(self.staves, self.heads, {})
        self.assertEqual(melody[0]['sign'], 1)
