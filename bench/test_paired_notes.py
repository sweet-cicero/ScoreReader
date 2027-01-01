"""Check handwritten half notes and displaced whole notes on two staves."""

import unittest

import cv2
import numpy as np

from scorereader import paired_notes


def _head(x, place, stem, hollow=True, staff=0):
    return dict(staff=staff, cx=x, cy=100 + staff * 150 - 10 * place, place=place, hollow=hollow,
                stems=[dict(direction=stem)] if stem else [], hole=0.2 if hollow else 0, tails={})


class PairedNotesTests(unittest.TestCase):
    def test_two_stems_at_the_end_of_a_phrase(self):
        notes = [_head(x, p, direction, False) for x, p, direction in
                 ((85, 1, 'up'), (85, -3, 'down'), (180, 0, 'down'), (181, -2, 'down'))]
        for h in notes[-2:]:
            h['stems'][0]['x'] = 174
        bare = np.zeros((220, 270), np.uint8)
        strokes = [dict(x=174, y0=115, y1=165, slim=True), dict(x=187, y0=55, y1=125, slim=True)]
        bare[115:165, 173:176] = 1
        bare[55:78, 186:189] = 1

        def voice(edges, traces):
            scan = dict(bare=bare, strokes=traces)
            paired_notes._closing_third(scan, notes, edges, 20)
            return notes[2]['stems'][0]['direction']

        self.assertEqual(voice([], strokes), 'down')
        bare[78:101, 186:189] = 1
        self.assertEqual(voice([190], strokes), 'down')
        self.assertEqual(voice([], strokes[1:]), 'down')
        self.assertEqual(voice([], strokes), 'up')
        self.assertEqual(notes[3]['stems'][0]['direction'], 'down')

    def test_missing_repeated_third_needs_two_flags_and_a_matching_chord(self):
        staff = self.layers['staves'][0]
        upper = [[_head(80, p, side, False) for p, side in ((0, 'up'), (-2, 'down'))]]
        chord = [_head(220, p, side, False, 1) for p, side in ((1, 'up'), (-3, 'down'))]
        for note in chord:
            note['tails'] = {note['stems'][0]['direction']: 1}

        def read(notes):
            return list(paired_notes._repeated_eighths(self.ink, staff, 0, upper, [notes]))

        for y in (100, 120):
            cv2.ellipse(self.ink, (220, y), (12, 8), -29, 0, 360, 1, -1)
        cv2.line(self.ink, (231, 51), (231, 100), 1, 3)
        cv2.line(self.ink, (231, 51), (250, 68), 1, 5)
        cv2.line(self.ink, (209, 120), (209, 148), 1, 3)
        self.assertEqual(read(chord), [])
        cv2.line(self.ink, (209, 148), (228, 133), 1, 5)
        self.assertEqual(read(chord[:1]), [])
        first, second = read(chord)
        self.assertEqual([(n['place'], n['tails']) for n in (first, second)], [(0, {'up': 1}), (-2, {'down': 1})])
        upper.append([second])
        self.assertEqual(len(read(chord)), 1)

    def setUp(self):
        self.ink = np.zeros((400, 500), np.uint8)
        staves = [dict(x0=10, x1=450, space=20, system=0, number=i,
                       rows=[y + 150 * i for y in (60, 80, 100, 120, 140)]) for i in (0, 1)]
        self.layers = dict(ink=self.ink, staves=staves, _handwritten_page=True)
        self.bars = {0: [], 1: []}
        self.top = [_head(100, -2, 'down', False), _head(200, -3, 'down'), _head(330, -2, None)]
        self.lower = [_head(80, 2, None, staff=1), _head(305, 0, None, staff=1)]
        cv2.circle(self.ink, (80, 110), 8, 1, 3)
        for x in (305, 330):
            cv2.circle(self.ink, (x, 120), 9, 1, 3)
        self.ink[119:122, :] = 1

    def test_two_lower_voices_start_before_the_upper_voices(self):
        for staff in self.layers['staves']:
            staff['thick'] = 4
        heads = []
        for x in (152, 232, 312):
            heads.extend([_head(x, -1, 'up', False), _head(x, -5, 'down', False),
                          _head(x, 4, 'up', False, 1)])
            if x > 152:
                heads.append(_head(x, 0, 'down', False, 1))
        ink = np.zeros_like(self.ink)
        for y in (150, 250):
            cv2.ellipse(ink, (72, y), (13, 10), 0, 0, 360, 1, -1)
            cv2.line(ink, (60, y), (60, y + 44), 1, 3)
            rest = np.int32([(65, y - 72), (79, y - 54), (68, y - 35), (78, y - 18)])
            cv2.polylines(ink, [rest], False, 1, 5)
        layers = dict(self.layers, ink=ink, bare=ink, grey=255 - ink * 255)
        rests = []
        self.assertEqual(paired_notes.recover(layers, heads, self.bars, rests), [])
        self.assertEqual(rests, [])
        cv2.ellipse(ink, (72, 250), (6, 3), -20, 0, 360, 0, -1)
        layers['grey'] = 255 - ink * 255
        notes = paired_notes.recover(layers, heads, self.bars, rests)
        self.assertEqual([(n['staff'], n['place'], n['hollow']) for n in notes], [(0, -5, False), (1, 0, True)])
        self.assertEqual([(r['staff'], r['kind']) for r in rests], [(0, 'quarter'), (1, 'quarter')])
        self.assertEqual(paired_notes.recover(layers, heads, self.bars, rests), [])

    def test_two_dotted_halves_after_the_last_eighth_notes(self):
        grey = np.full_like(self.ink, 255)
        strokes = []
        for i, y in enumerate((140, 240)):
            cv2.ellipse(grey, (368, y), (15, 9), -18, 0, 360, 0, 3)
            cv2.circle(grey, (400, y - 9 if not i else y), 3, 0, -1)
            start = 60 + 150 * i
            strokes.extend([dict(x=320 + i * 5, y0=start, y1=start + 78, slim=True),
                            dict(x=383, y0=y - 50, y1=y, slim=True),
                            dict(x=353, y0=y, y1=y + 48, slim=True)])
        for case in ('present', 'different pitch', 'no dot', 'no barline', 'no upstem', 'no rim'):
            with self.subTest(case=case):
                upper = dict(_head(368, -4, 'up'), tails={'up': 0})
                heads = [dict(_head(285, -2 if case == 'different pitch' else -4, 'up', False), tails={'up': 1}),
                         dict(_head(286, 1, 'up', False, 1), tails={'up': 1}), upper]
                patch = grey.copy()
                if case == 'no dot':
                    patch[230:250, 396:406] = 255
                if case == 'no rim':
                    patch[230:250, 348:388] = 255
                remove = {'no upstem': 4, 'no barline': 3}.get(case)
                layers = dict(self.layers, grey=patch, strokes=[s for i, s in enumerate(strokes) if i != remove])
                bars = {0: [130], 1: [130]}
                notes = paired_notes.recover(layers, heads, bars)
                if case == 'present':
                    self.assertEqual(bars, {0: [130, 320], 1: [130, 325]})
                    self.assertEqual([(n['place'], n['staff']) for n in notes], [(1, 1)])
                    for note in [upper, *notes]:
                        self.assertTrue(note['dot'] and note['hollow'])
                        self.assertEqual(note['tails'], {'up': 0, 'down': 0})
                else:
                    self.assertFalse(notes)
                    self.assertFalse(upper.get('dot'))
                    self.assertEqual(bars, {0: [130], 1: [130]})

    def test_dotted_unison_at_a_closing_repeat(self):
        self.layers['_handwritten_page'] = False
        grey = self.layers['grey'] = np.full_like(self.ink, 255)
        for i, staff in enumerate(self.layers['staves']):
            staff['repeat_edges'] = [(444, 'repeat_backward')]
            self.bars[i] = [346, 444]
            for y in staff['rows']:
                grey[y - 1:y + 2, :] = 0
            for y in (90, 110):
                cv2.circle(grey, (431, y + 150 * i), 3, 0, -1)
        upper = dict(_head(400, -2, 'up'), y0=128, y1=146)
        upper['stems'][0].update(x=407, end=82)
        lower = _head(390, 1, 'up', staff=1)
        lower['stems'].append(dict(direction='down'))
        other = dict(_head(382, -4, 'down'), y0=134, y1=152)
        other['stems'][0].update(x=373, end=191)
        heads = [upper, lower, other]
        cv2.ellipse(grey, (390, 140), (19, 8), -17, 0, 360, 0, 2)
        grey[82:138, 406:409] = 0
        grey[145:192, 372:375] = 0
        cv2.circle(grey, (414, 240), 3, 0, -1)
        paired_notes.recover(self.layers, heads, self.bars)
        self.assertEqual(len(heads), 3)
        cv2.circle(grey, (414, 134), 3, 0, -1)
        grey[239:244, 410:418] = 255
        paired_notes.recover(self.layers, heads, self.bars)
        self.assertEqual(len(heads), 3)
        self.assertFalse(lower.get('dot'))
        cv2.circle(grey, (414, 240), 3, 0, -1)
        paired_notes.recover(self.layers, heads, self.bars)
        self.assertEqual(heads, [upper, lower])
        self.assertEqual(upper['place'], -4)
        for h in heads:
            self.assertEqual({s['direction'] for s in h['stems']}, {'up', 'down'})
            self.assertTrue(h['dot'] and h['hollow'])

    def test_printed_dot_before_paired_triplets(self):
        self.layers['_handwritten_page'] = False
        upper = dict(_head(100, 0, 'up'), dot=True)
        lower = _head(100, 0, 'down', staff=1)
        lower['stems'].append(dict(direction='up'))
        heads = [upper, lower] + [dict(_head(x, 1, 'up', False, staff=i), triplet=True)
                                  for i in (0, 1) for x in (260, 310, 360)]
        self.ink[229:233, :] = 1
        paired_notes.recover(self.layers, heads, self.bars)
        self.assertFalse(lower.get('dot'))
        cv2.circle(self.ink, (135, 233), 5, 1, -1)
        paired_notes.recover(self.layers, heads, self.bars)
        self.assertTrue(lower['dot'])

    def test_displaced_second_and_two_whole_notes_in_unison(self):
        first, twin = paired_notes.recover(self.layers, self.top + self.lower, self.bars)
        self.assertEqual((first['cx'], first['place']), (80, -1))
        self.assertEqual((twin['cx'], twin['place']), (305, -2))
        self.assertTrue(self.top[0]['hollow'])

    def test_no_closed_head(self):
        self.ink[:, :100] = 0
        self.assertEqual(paired_notes.recover(self.layers, self.top + self.lower, self.bars), [])
        self.assertFalse(self.top[0]['hollow'])

    def test_unmatched_barlines(self):
        self.bars[0].append(250)
        self.assertEqual(paired_notes.recover(self.layers, self.top + self.lower, self.bars), [])

    def test_no_unison_without_the_second_head(self):
        self.ink[:, 290:317] = 0
        first, = paired_notes.recover(self.layers, self.top + self.lower, self.bars)
        self.assertEqual(first['place'], -1)

    def repeated_quarters(self):
        self.layers['staves'] = self.layers['staves'][:1]
        self.layers['bare'] = np.zeros_like(self.ink)
        self.layers['bare'][48:101, 210:216] = 1
        self.layers['strokes'] = [dict(x=213, y0=48, y1=103, slim=False),
                                  dict(x=191, y0=136, y1=180, slim=True)]
        row = [_head(x, p, 'down', False) for x in (80, 200) for p in (0, -4)]
        row[0]['stems'][0].update(x=93, direction='up', end=48)
        row[1]['stems'][0].update(x=71, end=180)
        row[2]['stems'][0].update(x=192, end=159)
        row[3]['stems'][0].update(x=190, end=159)
        return row

    def test_accidental_on_the_upper_note_of_a_third(self):
        for case in ('third', 'no sign', 'barline', 'no other third'):
            with self.subTest(case=case):
                row = self.repeated_quarters()
                row[1].update(place=-2, cy=120)
                row[3].update(place=-2, cy=120)
                row[2].update(sign=1, from_handdet=True)
                self.layers['strokes'][1].update(y0=120)
                if case == 'no sign':
                    row[2]['sign'] = None
                if case == 'no other third':
                    row[1]['place'] = -4
                edges = [213] if case == 'barline' else [240]
                paired_notes._opposed_quarters(self.layers, row, edges, 20, signed=True)
                self.assertEqual(row[2]['stems'][0]['direction'], 'up' if case == 'third' else 'down')
                self.assertEqual(row[3]['stems'][0]['direction'], 'down')

    def test_upper_stem_on_repeated_quarters(self):
        from scorereader.markings import scan_holds
        from scorereader.music import staff_columns

        row = self.repeated_quarters()
        self.bars[0] = [140, 234]
        paired_notes.recover(self.layers, row, self.bars)
        staff = self.layers['staves'][0]
        columns = staff_columns(staff, row, self.bars[0], 20)
        chord = columns[1][0]
        self.assertEqual(sorted((e['place'], e['voice']) for e in chord), [(-4, 2), (0, 1)])
        hold = dict(x=212, top=18, bottom=40, dome=True)
        notes = [dict(e, onset=0, fermata=True) for e in chord]
        mark, = scan_holds([staff], {0: [dict(notes=[]), dict(notes=notes)]}, [hold], {0: [hold]})
        self.assertEqual((mark['bar'], mark['onset'], mark['voice']), (1, 0, 1))

    def test_keep_shared_stem_without_two_separate_strokes(self):
        for case in ('different chord', 'long lower stem', 'barline', 'missing ink', 'two stems', 'flag'):
            with self.subTest(case=case):
                row = self.repeated_quarters()
                self.bars[0] = []
                if case == 'different chord':
                    row[0]['place'] = 1
                elif case == 'long lower stem':
                    self.layers['strokes'][1]['y0'] = 103
                elif case == 'barline':
                    self.bars[0] = [213]
                elif case == 'missing ink':
                    self.layers['bare'][:] = 0
                elif case == 'two stems':
                    self.layers['strokes'].append(dict(x=216, y0=47, y1=101, slim=True))
                else:
                    row[2]['tails'] = {'down': 1}
                paired_notes.recover(self.layers, row, self.bars)
                self.assertEqual(row[2]['stems'][0]['direction'], 'down')

    def test_half_notes_with_a_shared_downstem(self):
        high = _head(100, 0, 'down')
        low = _head(104, -2, 'down')
        high['stems'][0].update(x=95, end=164, handdet_stem=True)
        low['stems'][0].update(x=95, end=164)
        self.layers['bare'] = np.zeros_like(self.ink)
        cv2.line(self.layers['bare'], (118, 57), (118, 95), 1, 2)
        paired_notes.recover(self.layers, [high, low], self.bars)
        self.assertEqual([h['stems'][0]['direction'] for h in (high, low)], ['up', 'down'])
        self.assertEqual(high['tails'], {'up': 0})

    def test_dotted_half_notes_with_a_ledger_line(self):
        high = dict(_head(100, 0, 'down'), dot=True)
        low = dict(_head(113, -7, 'down'), dot=True)
        high['stems'][0].update(x=100, end=117, handdet_stem=True)
        low['stems'][0].update(x=94, end=220)
        cv2.line(self.ink, (120, 51), (120, 94), 1, 4)
        cv2.line(self.ink, (80, 117), (130, 117), 1, 2)
        paired_notes._half_upstems(self.ink, [high, low], self.layers['staves'])
        self.assertEqual(high['stems'][0]['direction'], 'up')
        self.assertTrue(high['dot'])

    def test_no_upper_stem_on_a_beam_or_a_single_half_note(self):
        high = _head(100, 0, 'down')
        low = _head(104, -2, 'down')
        high['stems'][0].update(x=95, end=164, handdet_stem=True)
        low['stems'][0].update(x=95, end=164)
        cv2.line(self.ink, (118, 57), (118, 95), 1, 2)
        paired_notes._half_upstems(self.ink, [high], self.layers['staves'])
        self.assertEqual(high['stems'][0]['direction'], 'down')
        cv2.line(self.ink, (52, 57), (118, 57), 1, 3)
        paired_notes._half_upstems(self.ink, [high, low], self.layers['staves'])
        self.assertEqual(high['stems'][0]['direction'], 'down')

    def test_upper_stem_stops_above_a_repeated_chord(self):
        row = [_head(x, p, side, False) for x, side in ((100, 'down'), (210, 'up')) for p in (0, -2)]
        row[3]['stems'][0]['direction'] = 'down'
        for head in row:
            head['stems'][0]['x'] = head['cx'] - 10
        cv2.line(self.ink, (111, 40), (111, 87), 1, 2)
        paired_notes._detached_upstem(self.ink, row[:2], 20)
        self.assertEqual(row[0]['stems'][0]['direction'], 'down')
        # A beam extends past the column of the chord.
        cv2.line(self.ink, (111, 40), (180, 40), 1, 2)
        paired_notes._detached_upstem(self.ink, row, 20)
        self.assertEqual(row[0]['stems'][0]['direction'], 'down')
        self.ink[37:44, 113:190] = 0
        paired_notes._detached_upstem(self.ink, row, 20)
        self.assertEqual([h['stems'][0]['direction'] for h in row], ['up', 'down', 'up', 'down'])
        self.assertEqual(row[0]['tails'], {'up': 0})

    def test_two_broken_upstems_on_a_repeated_chord(self):
        row = [_head(x, p, 'down', False) for x in (100, 200) for p in (0, -2)]
        for h in row:
            h['stems'][0]['x'] = h['cx'] - 10
        fragments = [dict(x=x, y0=45, y1=71, slim=True) for x in (110, 210)]
        for other in ([], [dict(fragments[1], slim=False)], [dict(fragments[1], y0=62)],
                      [fragments[1], fragments[1]]):
            paired_notes._broken_upstems(row, fragments[:1] + other, 20)
            self.assertTrue(all(h['stems'][0]['direction'] == 'down' for h in row))
        paired_notes._broken_upstems(row, fragments, 20)
        self.assertEqual([h['stems'][0]['direction'] for h in row], ['up', 'down', 'up', 'down'])
        self.assertEqual(row[0]['tails'], {'up': 0})

    def test_half_chord_requires_an_opening_and_aligned_notes(self):
        pair = [_head(100, 0, 'up', False), _head(105, -2, 'down', False)]
        top = [pair, [_head(210, 1, 'up')], [_head(320, 2, 'up')]]
        lower = [[_head(x, 0, 'down')] for x in (100, 210, 320)]
        paired_notes._half_chords(top, lower, 20)
        self.assertFalse(any(h['hollow'] for h in pair))
        pair[0]['hole'] = 0.04
        lower[1][0]['cx'] = 170
        paired_notes._half_chords(top, lower, 20)
        self.assertFalse(any(h['hollow'] for h in pair))
        lower[1][0]['cx'] = 210
        paired_notes._half_chords(top, lower, 20)
        self.assertTrue(all(h['hollow'] for h in pair))

    def test_wedge_across_two_quarters_between_half_chords(self):
        top = [_head(x, p, stem, False) for x in (60, 260, 360) for p, stem in ((0, 'up'), (-2, 'down'))]
        first, second = (_head(x, 0, 'up', False) for x in (160, 210))
        for head in (first, second):
            head.update(tails={'up': 1})
            head['stems'][0]['beam_only'] = True
        first['slur_start'] = True
        held = _head(160, -1, 'down')
        lower = [_head(x, 0, 'up', x < 360, staff=1) for x in (60, 160, 260, 360)]
        heads = top + [first, held, second] + lower

        def check_change(expected):
            paired_notes.recover(self.layers, heads, self.bars)
            self.assertEqual([h['hollow'] for h in top], [expected] * 4 + [False, False])
            self.assertEqual([h['tails']['up'] for h in (first, second)], [int(not expected)] * 2)
            self.assertTrue(held['hollow'])

        # A real beam stops at the second stem.
        check_change(False)
        second['stems'][0]['marks'] = [dict(right=True, far=1.5, thick=0.22)]
        lower[2]['hollow'] = False
        check_change(False)
        lower[2]['hollow'] = True
        lower[1]['cx'] += 30
        check_change(False)
        lower[1]['cx'] -= 30
        check_change(True)
        check_change(True)

    def test_ledger_note_keeps_a_connected_stem(self):
        high = _head(100, 7, 'up', staff=1)
        high['stems'][0].update(lost=True, x=110)
        high['y0'] = 170
        bottom = [[high, _head(100, -4, 'down', staff=1)], [_head(200, 0, 'down', staff=1)],
                  [_head(300, 1, 'down', staff=1)]]
        self.ink[125:170, 110] = 1
        paired_notes._lost_stem(self.ink, bottom, 20)
        self.assertTrue(high['stems'])
        self.ink[162:170, 110] = 0
        paired_notes._lost_stem(self.ink, bottom, 20)
        self.assertFalse(high['stems'])


class HeldNotesTests(unittest.TestCase):
    def setUp(self):
        self.grey = np.full((400, 420), 255, np.uint8)
        staves = [dict(space=20, system=0, rows=list(range(y, y + 81, 20))) for y in (50, 240)]
        self.layers = dict(grey=self.grey, staves=staves)
        self.heads = [_head(200, p, None, staff=1) for p in (1, -1)]
        self.holds = [dict(x=200, bottom=40, dome=True)]
        self.bars = {0: [95, 315], 1: [94, 315]}

    def oval(self, y):
        cv2.ellipse(self.grey, (200, y), (15, 10), 0, 0, 360, 30, -1)
        cv2.ellipse(self.grey, (200, y), (4, 7), -15, 0, 360, 230, -1)

    def read(self, rests=()):
        return paired_notes.held_notes(self.layers, self.heads, self.bars, self.holds, rests)

    def test_displaced_third_over_a_final_unison(self):
        for case in ('chord', 'stem', 'different pitch', 'rest', 'separate notes'):
            with self.subTest(case=case):
                self.heads = self.heads[:2] + [_head(x, p, None) for x, p in ((176, -2), (200, -4), (231, -4))]
                if case == 'stem':
                    self.heads[2]['stems'] = [dict(direction='up')]
                if case == 'different pitch':
                    self.heads[-1]['place'] = -3
                if case == 'separate notes':
                    self.heads[-1]['cx'] += 24
                self.read([dict(staff=1, x=140)] if case == 'rest' else [])
                self.assertEqual([n.get('paired_attack') for n in self.heads[2:]],
                                 [200] * 3 if case == 'chord' else [None] * 3)

    def test_tangent_ledger_line(self):
        self.oval(160)
        self.assertEqual(self.read(), [])
        self.grey[149:152, 180:221] = 0
        note, = self.read()
        self.assertEqual((note['staff'], note['place'], note['ledgers']), (0, -7, [150]))
        self.assertEqual(self.read([dict(staff=0, x=165)]), [])
        self.heads[0]['stems'] = [dict(direction='up')]
        self.assertEqual(self.read(), [])

    def test_two_rims_on_staff_lines(self):
        self.oval(110)
        self.oval(130)
        self.assertEqual([h['place'] for h in self.read()], [-2, -4])
        self.heads.append(_head(205, -4, None))
        self.assertEqual(self.read(), [])
        self.heads.pop()
        self.grey[124:136, 194:206] = 0
        self.assertEqual(self.read(), [])

    def test_last_quarter_on_a_single_staff(self):
        self.layers['staves'] = [dict(self.layers['staves'][0], x1=300)]
        self.layers['strokes'] = [dict(x=201, y0=42, y1=114, slim=True)]
        self.heads = [_head(100, -1, 'up', False)]
        bare = self.layers['bare'] = np.zeros_like(self.grey)
        cv2.line(bare, (201, 42), (201, 110), 1, 2)
        cv2.line(bare, (120, 110), (240, 110), 1, 2)
        self.assertEqual(self.read(), [])
        cv2.ellipse(bare, (187, 110), (15, 9), -23, 0, 360, 1, -1)
        note, = self.read()
        self.assertEqual((note['place'], note['stems'][0]['direction'], note['hollow']), (-2, 'up', False))
        self.layers['strokes'][0]['x'] = 195
        bare[:, :] = np.roll(bare, -15, axis=1)
        self.assertEqual(self.read(), [])

    def test_damaged_half_notes_require_the_repeated_chord_and_the_rims(self):
        staves = self.layers['staves']
        for j, staff in enumerate(staves):
            staff.update(number=j, x1=300)
        staves.extend([dict(staff, system=1, rows=[y + 400 for y in staff['rows']]) for staff in staves])
        self.layers.update(_handwritten_page=True, strokes=[
            dict(x=212, y0=20, y1=65, slim=True), dict(x=188, y0=102, y1=155, slim=True),
            dict(x=181, y0=290, y1=326, slim=True)])
        self.holds.append(dict(x=190, top=345, dome=False))
        self.bars = {0: [115], 1: [110], 2: [], 3: []}
        bass = dict(_head(195, 0, 'up', staff=1), stems=[dict(direction='up', x=207, end=218)])
        self.heads = [bass]
        for x, y in ((200, 70), (200, 100), (195, 260), (195, 280)):
            cv2.ellipse(self.grey, (x, y), (12, 9), 0, 0, 360, 0, 4)
        self.assertEqual(self.read(), [])
        self.heads.extend(_head(110, p, None, staff=i) for i, p in ((2, 2), (2, -1), (3, 2), (3, 0)))
        self.grey[57:72, :] = 255
        self.assertEqual(self.read(), [])
        self.assertEqual(bass['stems'][0]['direction'], 'up')
        cv2.ellipse(self.grey, (200, 70), (12, 9), 0, 0, 360, 0, 4)
        self.assertEqual([(h['staff'], h['place']) for h in self.read()], [(0, 2), (0, -1), (1, 2)])
        self.assertEqual(bass['stems'][0]['direction'], 'down')
