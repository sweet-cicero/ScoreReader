"""Check printed whole-note chords and sharp signs beside half notes."""

import unittest

import cv2
import numpy as np

from scorereader import scan_chords
from scorereader.music import staff_columns


def _head(x, place, stem=None, sign=None):
    stems = [dict(direction=stem, x=x + (11 if stem == 'up' else -11))] if stem else []
    return dict(staff=0, cx=x, cy=100 - 10 * place, place=place, stems=stems, sign=sign,
                hollow=True, dot=False, tails={}, x0=x - 12, x1=x + 12)


class ScanChordTest(unittest.TestCase):
    def test_final_whole_between_staff_lines_with_a_gap_in_the_rim(self):
        staff = dict(space=32, x0=12, x1=348, rows=[50, 82, 114, 146, 178], end_bar=True)
        for case in ('whole', 'gap', 'stem', 'stems only', 'solid', 'two', 'occupied', 'open end'):
            with self.subTest(case=case):
                ink = np.zeros((250, 370), np.uint8)
                for y in staff['rows']:
                    ink[y - 2:y + 3, 12:349] = 1
                ink[50:179, 144:149] = 1
                ink[50:179, 334:346] = 1
                if case == 'stems only':
                    for x in (221, 267):
                        ink[146:179, x:x + 4] = 1
                else:
                    for y in ([66, 162] if case == 'two' else [162]):
                        cv2.ellipse(ink, (244, y), (36, 18), -7, 0, 360, 1, -1)
                        if case != 'solid':
                            cv2.ellipse(ink, (244, y), (23, 11), -7, 0, 360, 0, -1)
                if case == 'gap':
                    ink[162:166, 200:228] = 0
                if case == 'stem':
                    ink[69:163, 274:278] = 1
                heads = [_head(90, 1, 'up')]
                if case == 'occupied':
                    heads.append(_head(173, 2, 'down'))
                note = scan_chords._ending_whole(ink, dict(staff, end_bar=case != 'open end'),
                                                 0, heads, [146, 339])
                if case in ('whole', 'gap'):
                    self.assertIsNotNone(note)
                    self.assertEqual((note['place'], note['hollow'], note['stems']), (-3, True, []))
                    self.assertAlmostEqual(note['cx'], 244, delta=4)
                else:
                    self.assertIsNone(note)

    def test_quarter_over_a_held_half_with_a_false_downstem(self):
        for case in ('edge', 'long stem', 'ink below', 'dot', 'offset', 'eighth', 'no lower voice'):
            with self.subTest(case=case):
                ink = np.zeros((230, 470), np.uint8)
                row = [_head(x, 0, 'up') for x in (80, 160, 240, 320)]
                for h in row:
                    h.update(hollow=False, tails={'up': 0}, y1=110)
                for x in (80, 240):
                    row.append(dict(_head(x, -2, 'down'), hollow=True, tails={'down': 0}))
                note = row[1]
                note['stems'].append(dict(direction='down', x=149, end=143 if case == 'long stem' else 111))
                note['tails']['down'] = 0
                ink[92:111, 149:152] = 1
                if case == 'ink below':
                    ink[111:165, 149:152] = 1
                elif case == 'dot':
                    row[-2]['dot'] = True
                elif case == 'offset':
                    row[-2]['cx'] += 18
                elif case == 'eighth':
                    row[0]['tails']['up'] = 1
                elif case == 'no lower voice':
                    row = row[:4]
                scan_chords._held_halves(ink, row, 20)
                expected = ['up'] if case == 'edge' else ['up', 'down']
                self.assertEqual([s['direction'] for s in note['stems']], expected)
                self.assertEqual(list(note['tails']), expected)

    def test_two_ledger_heads_with_an_independent_stem(self):
        for case in ('separate', 'no stem', 'too short', 'too far', 'same chord'):
            with self.subTest(case=case):
                row = [_head(100, 7, 'down'), _head(100, 5, 'down')]
                for head in row:
                    head.update(hole=0.3, cy=head['cy'] + 100)
                    head['stems'][0]['end'] = 245
                staff = dict(space=20, rows=[160, 180, 200, 220, 240], number=1, system=0)
                stroke = dict(x=111 if case != 'too far' else 125,
                              y0=112 if case == 'too short' else 76, y1=136)
                bare = np.zeros((300, 200), np.uint8)
                bare[75:136, 110:113] = 1
                bare[150:246, 88:91] = 1
                if case == 'same chord':
                    bare[130:150, 88:91] = 1
                layers = dict(staves=[staff], grey=255 - bare, bare=bare,
                              strokes=[] if case == 'no stem' else [stroke])
                scan_chords.recover(layers, row, {0: []})
                self.assertEqual(row[0]['stems'][0]['direction'], 'up' if case == 'separate' else 'down')
                self.assertEqual(row[1]['stems'][0]['direction'], 'down')

    def test_middle_half_note_follows_the_continuous_stem(self):
        for case in ('up', 'down', 'both', 'neither', 'quarter', 'hand'):
            with self.subTest(case=case):
                first = 'up' if case == 'down' else 'down'
                row = [_head(100, 2, 'up'), _head(100, 0, first), _head(100, -2, 'down')]
                for note, y in zip(row, (24, 180, 180)):
                    note['stems'][0].update(end=y, length=abs(y - note['cy']))
                if case == 'quarter':
                    row[1]['hollow'] = False
                bare = np.zeros((200, 220), np.uint8)
                bare[24:100 if case in ('up', 'both', 'quarter', 'hand') else 80, 111:113] = 1
                bare[100 if case in ('down', 'both') else 120:180, 88:90] = 1
                staff = dict(space=20, x0=0, x1=219, rows=[60, 80, 100, 120, 140], number=0, system=0)
                layers = dict(staves=[staff], bare=bare, grey=255 - bare, ink=bare, _handwritten_page=case == 'hand')
                scan_chords.recover(layers, row, {0: []})
                expect = 'up' if case in ('up', 'hand') else 'down' if case == 'down' else first
                self.assertEqual(row[1]['stems'][0]['direction'], expect)

    def test_two_open_heads_on_adjacent_lines(self):
        for case in ('third', 'single', 'different stems', 'filled'):
            with self.subTest(case=case):
                holes = np.zeros((200, 240), np.uint8)
                for y in ([120] if case == 'single' else [100, 120]):
                    holes[y-6:y-1, 102:109] = 1
                    holes[y+2:y+7, 92:99] = 1
                row = [_head(100, -1, 'up'), _head(100, -2, 'up')]
                for note in row:
                    note['stems'].append(dict(direction='down', x=89))
                    note.update(y0=note['cy'] - 10, y1=note['cy'] + 10)
                if case == 'different stems':
                    row[0]['stems'][0]['x'] += 10
                if case == 'filled':
                    row[1]['hollow'] = False
                staff = dict(space=20, rows=[60, 80, 100, 120, 140], number=0, system=0)
                layers = dict(staves=[staff], grey=255 - holes, open_holes=holes)
                scan_chords.recover(layers, row, {0: []})
                if case == 'third':
                    self.assertEqual([n['place'] for n in row], [0, -2])
                    self.assertEqual([[s['direction'] for s in n['stems']] for n in row], [['up'], ['down']])
                else:
                    self.assertEqual([n['place'] for n in row], [-1, -2])

    def test_paired_dots_after_the_last_half_notes_with_two_stems(self):
        for case in ('both', 'one dot', 'quarter', 'offset', 'another note'):
            with self.subTest(case=case):
                bare = np.zeros((410, 450), np.uint8)
                upper = dict(_head(310, -4), tails={'up': 0, 'down': 0})
                lower = dict(_head(312, 1), staff=1, cy=298, tails={'up': 0, 'down': 0})
                bare[130:136, 342:351] = 1
                if case != 'one dot':
                    bare[292:300, 341:345] = 1
                if case == 'quarter':
                    lower['hollow'] = False
                if case == 'offset':
                    lower['cx'] -= 30
                row = [_head(283, 0), upper] if case == 'another note' else [upper]
                scan_chords._final_dots(bare, 20, row, [lower], [252])
                self.assertEqual((upper['dot'], lower['dot']), (case == 'both', case == 'both'))

    def test_dotted_half_below_a_displaced_quarter_between_unisons(self):
        staff = dict(rows=[60, 80, 100, 120, 140], space=20, x0=0, x1=460)
        for case in ('pair', 'no dot', 'eighth', 'no final unison', 'other bar'):
            with self.subTest(case=case):
                first = _head(90, -6, 'down')
                low = _head(170, -6, 'down')
                high = _head(218, -5, 'up')
                held = _head(302, -4, 'up', -1)
                last = _head(390, -5, 'down')
                for n in (first, low, high, held, last):
                    n['tails'] = {n['stems'][0]['direction']: 0}
                for n in (first, last):
                    n['stems'] += _head(n['cx'], n['place'], 'up')['stems']
                    n['tails']['up'] = 0
                first['hollow'] = high['hollow'] = False
                low['dot'] = case != 'no dot'
                if case == 'eighth':
                    high['tails']['up'] = 1
                notes = [first, low, high, held, last]
                if case == 'no final unison':
                    notes.pop()
                if case == 'other bar':
                    notes.pop(0)
                scan_chords._offset_dotted_half(notes, 20)
                if case == 'pair':
                    bar, = staff_columns(staff, notes, [], 20)
                    self.assertEqual([len(col) for col in bar], [2, 2, 1, 2])
                    self.assertEqual({n['length'] for n in bar[1]}, {1, 3})
                else:
                    self.assertNotIn('paired_attack', low)

    def test_downstem_starts_inside_the_whole_note(self):
        for case in ('both', 'no stem', 'missing hole', 'no sign', 'wrong pitch', 'no peer'):
            with self.subTest(case=case):
                staff = dict(rows=[60, 80, 100, 120, 140], space=20, x0=0, x1=380)
                bare = np.zeros((260, 400), np.uint8)
                bare[129:151, 118:144] = 1
                bare[142:148, 124:134] = 0
                if case != 'missing hole':
                    bare[133:139, 131:141] = 0
                strokes = [dict(x=120, y0=119, y1=210, width=4, slim=True)]
                layers = dict(bare=bare, strokes=strokes if case != 'no stem' else [])
                group = [_head(119, -3), _head(290, -6 if case == 'wrong pitch' else -5, 'down',
                                              sign=None if case == 'no sign' else 0)]
                group[1]['tails'] = {'down': 0}
                peer = [dict(_head(x, 0, 'down'), tails={'down': 0}) for x in (120, 290)]
                note = scan_chords._half_touching_whole(layers, staff, group, peer if case != 'no peer' else [])
                if case != 'both':
                    self.assertIsNone(note)
                    self.assertNotIn('paired_attack', group[0])
                    continue
                self.assertEqual(note['place'], -4)
                plan = staff_columns(staff, [*group, note], [], 20)[0]
                self.assertEqual([sorted((e['voice'], e['length']) for e in c) for c in plan],
                                 [[(1, 4), (2, 2)], [(2, 2)]])

    def test_dot_touches_both_lines_before_a_signed_eighth(self):
        def read(case):
            bare = np.zeros((410, 550), np.uint8)
            notes = []
            for j in range(4):
                direction = 'up' if j % 2 == 0 else 'down'
                for i, x in enumerate((90, 235, 392)):
                    n = _head(x, 0, direction)
                    n.update(cy=60 + 88 * j, hollow=(i == 0 and j < 2) or (i == 2 and j == 3),
                             dot=i == 1 and j == 2, tails={direction: int(i == 2 and j < 3)})
                    notes.append(n)
            for y in (60, 324):
                if case != 'dot' or y == 60:
                    bare[y - 21:y + 1, 255:262] = 1
            if case != 'head':
                cv2.rectangle(bare, (384, 332), (400, 344), 1, 3)
            if case != 'sign':
                notes[-1]['sign'] = 0
            if case == 'flag':
                notes[5]['tails'] = {'down': 0}
            scan_chords._dotted_pairs(bare, 20, notes[:6], notes[6:])
            return notes

        notes = read('full')
        self.assertTrue(all(n['hollow'] for n in notes[::3]))
        self.assertTrue(all(n['dot'] for n in notes[1::3]))
        self.assertEqual(notes[-1]['tails'], {'down': 1})
        self.assertFalse(notes[-1]['hollow'])
        for case in ('dot', 'head', 'sign', 'flag'):
            self.assertFalse(read(case)[-2]['dot'], case)

    def test_two_halves_above_four_quarters(self):
        for case in ('displaced', 'dot', 'flag', 'separate beat', 'no sign'):
            with self.subTest(case=case):
                upper = [_head(x, 5, 'up') for x in (130, 271)]
                lower = [_head(x, -1, 'down') for x in (90, 165, 260, 330)]
                for n in upper:
                    n['tails'] = {'up': 0}
                for n in lower:
                    n.update(hollow=False, tails={'down': 0})
                lower[-1]['sign'] = 0
                if case == 'dot':
                    upper[0]['dot'] = True
                elif case == 'flag':
                    lower[0]['tails']['down'] = 1
                elif case == 'separate beat':
                    upper[1]['cx'] = 300
                elif case == 'no sign':
                    lower[-1]['sign'] = None
                scan_chords._halves_above_quarters(upper + lower, 20)
                if case == 'displaced':
                    staff = dict(space=20, x0=10, x1=410)
                    bar, = staff_columns(staff, upper + lower, [], 20)
                    self.assertEqual([len(col) for col in bar], [2, 1, 2, 1])
                else:
                    self.assertFalse(any('paired_attack' in h for h in upper + lower))

    def test_displaced_half_under_the_first_eighth(self):
        for case in ('beam', 'slanted', 'separate stems', 'no stem', 'no beam', 'closer to next note'):
            with self.subTest(case=case):
                staff = dict(space=20, x0=10, x1=650)
                melody = [_head(x, -1 if x == 90 else -3, 'up') for x in (90, 210, 320, 400, 480, 560)]
                for j, note in enumerate(melody):
                    note.update(hollow=False, tails={'up': int(j >= 2)})
                bass = [_head(90, -4, 'down'), _head(336, -5, 'down', 1)]
                for note in bass:
                    note.update(tails={'down': 0})
                melody[0].update(stems=bass[0]['stems'], tails={'down': 0})
                strokes = [dict(x=101, y0=55, y1=90, slim=True)]
                if case in ('slanted', 'separate stems'):
                    shift = 1 if case == 'slanted' else 8
                    melody[0]['stems'] = [dict(bass[0]['stems'][0], x=79 + shift)]
                elif case == 'no stem':
                    strokes[0]['slim'] = False
                elif case == 'no beam':
                    melody[3]['tails']['up'] = 0
                elif case == 'closer to next note':
                    bass[1]['cx'] = 391
                scan_chords._half_below_eighths(strokes, bass + melody, 20)
                if case in ('beam', 'slanted'):
                    self.assertEqual(melody[0]['tails'], {'up': 0})
                    bar, = staff_columns(staff, bass + melody, [], 20)
                    self.assertEqual([len(col) for col in bar], [2, 1, 2, 1, 1, 1])
                else:
                    self.assertNotIn('paired_attack', bass[1])

    def test_small_opening_in_a_lower_quarter_before_a_sharp(self):
        def read(**change):
            upper = [_head(75, -2, 'up'), _head(243, -1, 'up')]
            for n in upper:
                n['hole'] = .38
            lower = [_head(x, -2, 'down') for x in (75, 165, 255, 345)]
            for n in lower:
                n['hollow'] = False
            lower[-1].update(sign=1, place=-3)
            lower[2].update(hollow=True, hole=.08, net_flip=True)
            lower[2].update(change)
            scan_chords._quarter_below_half(upper + lower, 20)
            return [h['hollow'] for h in upper + lower]

        self.assertEqual(read(), [True, True, False, False, False, False])
        for change in (dict(hole=.28), dict(net_flip=False), dict(place=-4), dict(dot=True),
                       dict(cx=245), dict(tails={'down': 1})):
            self.assertTrue(read(**change)[4], change)

    def test_whole_notes_that_open_separate_examples(self):
        staves = [dict(space=20, rows=[60 + 420 * i + j * 20 for j in range(5)], end_bar=True)
                  for i in range(4)]
        ink = np.zeros((1500, 460), np.uint8)
        heads = []
        for i, staff in enumerate(staves):
            y = staff['rows'][2] + (20 if i % 2 else 30)
            for line in staff['rows']:
                ink[line - 1:line + 1] = 1
            for x in (90, 310 if i != 3 else 325):
                cv2.ellipse(ink, (x, y), (12, 10), 0, 0, 360, 1, -1)
                cv2.ellipse(ink, (x, y), (4, 8), 0, 0, 360, 0, -1)
                if y in staff['rows']:
                    ink[y - 1:y + 1] = 1
            heads.extend(dict(staff=i, cx=x) for x in (180, 410))
        bars = {i: [20, 230, 452] for i in range(4)}
        layers = dict(ink=ink, staves=staves)
        heads.append(dict(staff=0, cx=90))
        result = scan_chords.example_wholes(layers, heads, bars, [44] * 4)
        self.assertEqual([(h['staff'], h['place']) for h in result],
                         [(0, -3), (1, -2), (1, -2), (2, -3), (2, -3), (3, -2)])
        self.assertTrue(all(h['hollow'] and not h['stems'] for h in result))
        ink[529:551, 304:316] = 1
        result = scan_chords.example_wholes(layers, heads, bars, [44] * 4)
        self.assertEqual(len(result), 3)
        staves[-1]['end_bar'] = False
        self.assertFalse(scan_chords.example_wholes(layers, heads, bars, [44] * 4))

    def test_repeated_printed_triads_with_a_sharp_on_the_middle_note(self):
        for case in ('connected', 'gap above', 'joined below', 'different chord', 'mixed durations'):
            with self.subTest(case=case):
                ink = np.zeros((190, 420), np.uint8)
                heads = []
                for x in (100, 350):
                    for place, direction in ((4, 'up'), (2, 'down'), (0, 'down')):
                        note = _head(x, place, direction, 1 if place == 2 else None)
                        note.update(hollow=x == 350, tails={direction: 0})
                        note['stems'][0]['end'] = 25 if direction == 'up' else 160
                        heads.append(note)
                    cv2.line(ink, (x + 11, 25), (x + 11, 60 if case == 'gap above' else 80), 1, 3)
                    cv2.line(ink, (x - 11, 80 if case == 'joined below' else 100), (x - 11, 160), 1, 3)
                if case == 'mixed durations':
                    heads[1]['hollow'], heads[4]['hollow'] = True, False
                if case == 'different chord':
                    heads[-1]['place'] -= 1
                scan_chords._repeated_thirds(ink, 20, heads, printed=True)
                direction = 'up' if case == 'connected' else 'down'
                for i in (1, 4):
                    self.assertEqual(heads[i]['stems'][0]['direction'], direction)
                    self.assertEqual(heads[i]['tails'], {direction: 0})
                    self.assertEqual(heads[i]['sign'], 1)
                    self.assertEqual(heads[i + 1]['stems'][0]['direction'], 'down')

    def test_repeated_eighth_chords_with_opposite_stems(self):
        for case in ('joined above', 'gap above', 'joined below', 'different pitches', 'longer note'):
            with self.subTest(case=case):
                ink = np.zeros((190, 280), np.uint8)
                heads = []
                for x in (100, 210):
                    for place, direction in ((3, 'up'), (1, 'down'), (-1, 'down')):
                        note = _head(x, place, direction, 1 if place == 1 else None)
                        note.update(hollow=False, tails={direction: 1})
                        note['stems'][0]['end'] = 30 if direction == 'up' else 160
                        heads.append(note)
                if case == 'longer note':
                    heads[2]['tails']['down'] = 0
                if case == 'different pitches':
                    heads[-1]['place'] -= 1
                cv2.line(ink, (111, 30), (111, 70 if case == 'gap above' else 90), 1, 3)
                cv2.line(ink, (89, 90 if case == 'joined below' else 110), (89, 160), 1, 3)
                scan_chords._repeated_thirds(ink, 20, heads)
                direction = 'up' if case == 'joined above' else 'down'
                self.assertEqual(heads[1]['stems'][0]['direction'], direction)
                self.assertEqual(heads[1]['tails'], {direction: 1})
                self.assertEqual(heads[1]['sign'], 1)
                self.assertEqual(heads[2]['stems'][0]['direction'], 'down')

    def test_double_whole_notes_must_line_up_on_both_staves(self):
        for case in ('both', 'single', 'missing side', 'no holes', 'metered', 'two systems'):
            with self.subTest(case=case):
                ink = np.zeros((480, 600), np.uint8)
                staves = [dict(x0=10, x1=580, rows=[mid + 20 * k for k in range(-2, 3)],
                               number=i, system=i if case == 'two systems' else 0, space=20)
                          for i, mid in enumerate((120, 350))]
                strokes = [dict(x=x, y0=105, y1=155, width=3) for x in (157, 203)]
                for y in (120, 140, 300, 340):
                    if y >= 300 and case == 'single':
                        continue
                    cv2.ellipse(ink, (180, y), (17, 10), 0, 0, 360, 1, -1)
                    if case != 'no holes':
                        cv2.ellipse(ink, (180, y), (7, 8), 0, 0, 360, 0, -1)
                    for x in (157, 203):
                        if not (case == 'missing side' and x == 203 and y == 300):
                            cv2.line(ink, (x, y - 14), (x, y + 14), 1, 2)
                for s in staves:
                    for y in s['rows']:
                        ink[y - 1:y + 2] = 1
                layers = dict(staves=staves, ink=ink, strokes=strokes)
                original = _head(183, 0)
                heads = [original]
                scan_chords._paired_breves(layers, heads, {0: [270]} if case == 'metered' else {})
                if case != 'both':
                    self.assertEqual(heads, [original])
                    continue
                self.assertEqual([(h['staff'], h['place']) for h in heads], [(0, -2), (0, 0), (1, 1), (1, 5)])
                for i in (0, 1):
                    row = [h for h in heads if h['staff'] == i]
                    column, = staff_columns(staves[i], row, [], 20)[0]
                    self.assertEqual([e['length'] for e in column], [8, 8])

    def test_both_openings_must_confirm_the_reciting_chord(self):
        ink = np.zeros((200, 650), np.uint8)
        row = [_head(60, 0, 'up'), _head(60, -2, 'down'), _head(180, -2, 'up')]
        peer = [_head(182, 2), _head(530, 1, 'up')]
        ink[89:132, 163:198] = 1
        ink[93:98, 170:191] = 0

        def read(edges=()):
            return list(scan_chords._reciting_chord(ink, self.staff, 0, row, peer, edges))

        self.assertEqual(read(), [])
        ink[122:127, 170:191] = 0
        self.assertEqual(read([310]), [])
        self.assertTrue(row[-1]['stems'])
        note, = read()
        self.assertEqual((note['place'], note['stems'], row[-1]['stems']), (0, [], []))
        row.append(note)
        self.assertEqual(read(), [])

    def test_two_dark_half_notes_between_open_chords(self):
        grey = np.full((200, 320), 255, np.uint8)
        row = [_head(x, p, stem) for x in (60, 155, 250) for p, stem in ((0, 'up'), (-2, 'down'))]
        for note in row[2:4]:
            note['hollow'] = False
            cv2.ellipse(grey, (155, note['cy']), (12, 10), -25, 0, 360, 4, -1)
        layers = dict(staves=[dict(space=20)], grey=grey)
        grey[96:99, 157:161] = 86
        scan_chords.recover(layers, row, {})
        self.assertFalse(any(h['hollow'] for h in row[2:4]))
        grey[122:125, 150:153] = 84
        scan_chords.recover(layers, row, {0: [200]})
        self.assertFalse(any(h['hollow'] for h in row[2:4]))
        scan_chords.recover(layers, row, {})
        self.assertTrue(all(h['hollow'] for h in row))

    def setUp(self):
        self.ink = np.zeros((200, 320), np.uint8)
        self.staff = dict(rows=[60, 80, 100, 120, 140], x0=10, x1=300, space=20)
        self.layers = dict(staves=[self.staff], ink=self.ink, _printed_photocopy=True)
        for y in self.staff['rows']:
            self.ink[y - 1:y + 2] = 1

    def test_only_the_lower_half_note_has_a_dot(self):
        from scorereader.choir_voices import normalize

        self.staff.update(system=0)
        self.layers['staves'].append(dict(self.staff, rows=[200, 220, 240, 260, 280]))
        whole = _head(86, 1)
        middle = _head(86, -1, 'down')
        low = _head(86, -3, 'down')
        last = dict(_head(238, -4, 'down', 1), hollow=False)
        extra = dict(middle, cx=75, x0=68, x1=82)
        notes = [whole, low, middle, _head(175, -2, 'down'), last, extra, dict(_head(86, 0), staff=1)]
        edges = {0: [], 1: []}
        scan_chords.recover(self.layers, notes, edges)
        self.assertNotIn('divisi_voice', low)
        self.assertIn(extra, notes)
        cv2.circle(self.ink, (107, 130), 4, 1, -1)
        self.assertTrue(scan_chords._lower_dot(self.ink, low, 20))
        cv2.circle(self.ink, (107, 110), 4, 1, -1)
        scan_chords.recover(self.layers, notes, edges)
        self.assertNotIn('divisi_voice', low)
        cv2.circle(self.ink, (107, 110), 4, 0, -1)
        middle['dot'] = True
        scan_chords.recover(self.layers, notes, edges)
        self.assertNotIn(extra, notes)
        bar = [dict(head=h, x=h['cx'], onset=0, voice=2, length=2) for h in notes if h['staff'] == 0]
        bar[-1]['tie_start'] = True
        normalize([bar], 0, 2, [])
        self.assertTrue(all(n['voice'] == 2 for n in bar))
        bar[-1]['tie_start'] = False
        normalize([bar], 0, 2, [])
        self.assertEqual([(n['voice'], n['onset'], n['length']) for n in bar],
                         [(1, 0, 4), (2, 0, 3), (3, 0, 2), (3, 2, 2), (2, 3, 1)])
        self.assertIs(bar[-1]['head'], last)

    def test_sharp_shaft_cannot_move_the_upper_whole_to_the_lower_voice(self):
        def read(stem=98, sharp=True, width=11):
            bare = np.zeros_like(self.ink)
            bare[68:136, 76:141] = 1
            if sharp:
                bare[95:105, 89:96] = 0
            for y in (100, 120):
                bare[y - 7:y + 7, 115:115 + width] = 0
            notes = [_head(120, 0, sign=1), _head(120, -2, 'up')]
            notes[1]['stems'][0]['x'] = stem
            scan_chords.recover(dict(self.layers, bare=bare), notes, {0: []})
            return notes

        notes = read()
        self.assertFalse(notes[1]['stems'])
        self.assertEqual(notes[0]['sign'], 1)
        events = staff_columns(self.staff, notes, [], 20)[0][0]
        self.assertEqual(sorted((n['voice'], n['place'], n['length']) for n in events), [(1, 0, 4), (2, -2, 4)])
        for kwargs in (dict(sharp=False), dict(stem=131), dict(width=17)):
            self.assertTrue(read(**kwargs)[1]['stems'])

    def stack(self):
        for point in ((105, 90), (105, 110), (130, 120)):
            cv2.ellipse(self.ink, point, (10, 9), 0, 0, 360, 1, 6)
        return [_head(130, -2)]

    def sharp(self):
        # The upper staff line and the right shaft of the sharp enclose a triangular gap.
        self.ink[100:145, 60:132] = 1
        cv2.fillConvexPoly(self.ink, np.array([[88, 102], [103, 102], [91, 117]]), 0)
        cv2.fillConvexPoly(self.ink, np.array([[76, 129], [82, 126], [82, 133], [76, 136]]), 0)
        for x, y in ((110, 110), (109, 130)):
            cv2.ellipse(self.ink, (x, y), (9, 2), -28, 0, 360, 0, -1)
        return [_head(94, -1, 'down', 1), _head(110, -1, 'up'), _head(109, -3, 'down', 1)]

    def flat_chord(self, hollow):
        # A pair of flats precedes the two heads that share the lower end of the stem.
        self.ink[:] = 0
        for y in self.staff['rows']:
            self.ink[y - 1:y + 2] = 1
        self.layers['strokes'] = []
        for x, y in [(121, 140), (142, 150)]:
            self.layers['strokes'].append(dict(x=x, y0=y - 29, y1=y + 11, slim=True))
            self.ink[y - 29:y + 12, x - 1:x + 2] = 1
            cv2.ellipse(self.ink, (x + 5, y - 2), (5, 7), 16, 0, 360, 1, 2)
        for point in [(190, 150), (210, 140), (190, 120)]:
            cv2.ellipse(self.ink, point, (10, 7), -25, 0, 360, 1, 3 if hollow else -1)
        self.ink[54:151, 199:202] = 1
        high = _head(189, -2, 'up')
        high['stems'][0]['end'] = 54
        wide = dict(_head(200, -4, sign=-1), x0=180, x1=220, y0=132, y1=159)
        for note in (high, wide):
            note.update(hollow=hollow, dot=hollow)
        return [high, wide]

    def test_two_flats_before_adjacent_chord_notes(self):
        for hollow in (True, False):
            with self.subTest(hollow=hollow):
                group = self.flat_chord(hollow)
                scan_chords.recover(self.layers, group, {})
                scan_chords.recover(self.layers, group, {})
                self.assertEqual(sorted((n['place'], n['sign']) for n in group), [(-5, -1), (-4, -1), (-2, None)])
                self.assertTrue(all(n['stems'][0]['x'] == 200 and n['dot'] == hollow for n in group))
                self.assertLess(group[-1]['cx'], 200)
                self.assertGreater(group[1]['cx'], 200)

    def test_require_both_flats_and_a_shared_stem(self):
        group = self.flat_chord(True)
        self.ink[135:165, 142:159] = 1
        scan_chords.recover(self.layers, group, {})
        self.assertEqual(len(group), 2)
        other = self.flat_chord(False)
        other[0]['stems'][0]['direction'] = 'down'
        scan_chords.recover(self.layers, other, {})
        self.assertEqual(len(other), 2)

    def upper_second(self, hollow):
        bare = self.layers['bare'] = np.zeros_like(self.ink)
        for point in [(140, 90), (160, 80), (140, 110), (140, 130)]:
            cv2.ellipse(bare, point, (10, 7), -20, 0, 360, 1, 2 if hollow else -1)
        bare[20:91, 149:152] = 1
        bare[110:180, 129:132] = 1
        top = dict(_head(150, 1.5, 'up'), x0=130, x1=170, y0=72, y1=98)
        middle, low = _head(140, -1, 'up', -1), _head(140, -3, 'down')
        top['stems'][0].update(x=150, end=20)
        middle['stems'][0].update(x=150, end=20)
        low['stems'][0].update(x=130, end=180)
        for head in (top, middle, low):
            head['hollow'] = hollow
        return [top, middle, low]

    def test_flat_below_a_second_belongs_to_the_lower_chord(self):
        for hollow in (True, False):
            group = self.upper_second(hollow)
            scan_chords.recover(self.layers, group, {})
            scan_chords.recover(self.layers, group, {})
            self.assertEqual([n['place'] for n in group], [2, -1, -3, 1])
            self.assertEqual([n['sign'] for n in group], [None, -1, None, None])
            self.assertEqual([n['stems'][0]['x'] for n in group], [150, 130, 130, 150])
            self.assertEqual([n['paired_attack'] for n in group], [150] * 4)

    def test_upper_second_requires_separate_stems_and_both_rims(self):
        for missing in ('gap', 'down', 'rim', 'shared'):
            group = self.upper_second(True)
            bare = self.layers['bare']
            if missing == 'gap':
                bare[90:111, 149:152] = 1
            elif missing == 'down':
                bare[113:126, 129:132] = 0
            elif missing == 'rim':
                bare[:100, 160:] = 0
            else:
                group[1]['stems'][0]['end'] = 45
            scan_chords.recover(self.layers, group, {})
            self.assertEqual(len(group), 3)
            self.assertEqual(group[1]['stems'][0]['direction'], 'up')

    def test_lower_seconds_start_with_the_upper_voice(self):
        lo, hi = _head(90, -5, 'down', -1), _head(110, -4, 'down', -1)
        for n in (lo, hi):
            n['stems'][0].update(x=100, end=198)
        first = dict(_head(110, -2, 'up'), hollow=False)
        later = dict(_head(210, -5, 'down'), cy=145, x0=190, x1=230)
        later['stems'][0].update(x=210, end=198)
        for x, y in [(200, 150), (220, 140)]:
            cv2.ellipse(self.ink, (x, y), (9, 7), -20, 0, 360, 1, 2)
        group = [lo, hi, first, later]
        scan_chords.recover(self.layers, group, {})
        self.assertEqual([n['paired_attack'] for n in group[:3]], [100, 100, 100])
        self.assertEqual(sorted(n['place'] for n in group[3:]), [-5, -4])
        for note in group[3:]:
            self.assertEqual(note['tails'], {'down': 0})
            self.assertIsNone(note['sign'])

    def test_keep_distinct_lower_notes_without_a_shared_stem(self):
        group = [_head(90, -5, 'down', -1), _head(110, -4, 'down', -1), _head(110, -2, 'up')]
        scan_chords.recover(self.layers, group, {})
        self.assertFalse(any('paired_attack' in n for n in group))
        self.assertEqual(len(group), 3)

    def test_displaced_natural_above_a_dashed_line(self):
        heads = [_head(100, place, 'up') for place in (2, -1, -4)]
        for h in heads:
            h['stems'][0].update(end=25)
        cv2.line(self.ink, (111, 25), (111, 140), 1, 2)
        cv2.line(self.ink, (115, 148), (124, 157), 1, 2)
        for separate in (False, True):
            if separate:
                cv2.line(self.ink, (120, 100), (120, 157), 1, 2)
            inner = _head(120, 0, 'down', 0)
            inner['stems'][0].update(x=120, end=157)
            scan_chords.recover(self.layers, heads + [inner], {})
            self.assertEqual(inner['stems'][0]['direction'], 'down' if separate else 'up')
            self.assertEqual(inner['sign'], 0)

    def test_whole_note_in_the_last_measure_of_an_ending(self):
        self.layers.update(_handwritten_page=True, _printed_photocopy=False)
        self.staff['end_bar'] = True
        cv2.ellipse(self.ink, (214, 140), (15, 10), 0, 0, 360, 1, 4)
        self.ink[138:143] = 1
        self.ink[60:143, 296:300] = 1
        heads = [_head(80, 2)]
        for _ in range(2):
            scan_chords.recover(self.layers, heads, {0: [125]})
        self.assertEqual(len(heads), 2)
        self.assertEqual((heads[-1]['place'], heads[-1]['hollow'], heads[-1]['stems']), (-4, True, []))
        self.assertAlmostEqual(heads[-1]['cx'], 214, delta=1)

        for row in ([_head(178, 1)], []):
            count = len(row)
            scan_chords.recover(self.layers, row, {0: [125] if row else []})
            self.assertEqual(len(row), count)
        self.ink[78:142, 228:231] = 1
        row = []
        scan_chords.recover(self.layers, row, {0: [125]})
        self.assertEqual(row, [])

    def test_chord_with_a_break_in_the_staff_line(self):
        # A small gap through the staff line connects the openings of two whole notes.
        self.staff['system'] = 0
        peer = dict(self.staff, rows=[210, 230, 250, 270, 290])
        self.layers['staves'].append(peer)
        ink = self.ink
        for y in (90, 110):
            cv2.ellipse(ink, (160, y), (17, 10), 0, 0, 360, 1, -1)
            cv2.ellipse(ink, (160, y), (6, 9), 0, 0, 360, 0, -1)
        ink[97:104, 160] = 0
        row = [_head(80, 4), _head(80, -2), _head(240, 0, 'up')]
        partner = [dict(_head(160, place), staff=1, cy=250 - place * 10) for place in (0, -3)]
        heads = row + partner
        scan_chords.recover(self.layers, heads, {0: [], 1: []})
        self.assertEqual([(h['staff'], h['place']) for h in heads[5:]], [(0, 1), (0, -1)])
        bars = staff_columns(self.staff, [h for h in heads if h['staff'] == 0], [], 20)
        self.assertEqual([(n['voice'], n['length']) for n in bars[0][1]], [(1, 4), (2, 4)])
        scan_chords.recover(self.layers, heads, {0: [], 1: []})
        self.assertEqual(len(heads), 7)

        for other in [partner[:1], [partner[0], dict(partner[1], stems=[dict(direction='down')])]]:
            control = row + other
            scan_chords.recover(self.layers, control, {})
            self.assertEqual(len(control), len(row) + len(other))
        heads = row + partner
        scan_chords.recover(self.layers, heads, {0: [120]})
        self.assertEqual(len(heads), 5)
        ink[90, 140:160] = 0
        scan_chords.recover(self.layers, heads, {})
        self.assertEqual(len(heads), 5)

    def test_one_attack_for_three_whole_notes(self):
        heads = self.stack()
        scan_chords.recover(self.layers, heads, {0: []})
        [[column]] = staff_columns(self.staff, heads, [], 20)
        self.assertEqual(sorted((n['place'], n['length']) for n in column), [(-2, 4), (-1, 4), (1, 4)])

    def test_require_both_whole_notes_in_the_same_bar(self):
        heads = self.stack()
        scan_chords.recover(self.layers, heads, {0: [115]})
        self.assertEqual(len(heads), 1)
        self.ink[90, :110] = 0
        scan_chords.recover(self.layers, heads, {0: []})
        self.assertEqual(len(heads), 1)
        self.assertNotIn('paired_attack', heads[0])

    def test_require_the_split_opening_in_the_note_on_the_line(self):
        heads = self.stack()
        self.ink[120:125, 122:138] = 1
        scan_chords.recover(self.layers, heads, {0: []})
        self.assertEqual(len(heads), 1)

    def test_preserve_existing_chords_and_half_notes(self):
        self.stack()
        for row in ([_head(130, -2), _head(105, -1)], [_head(130, -2, 'up')]):
            original = list(row)
            scan_chords.recover(self.layers, row, {0: []})
            self.assertEqual(row, original)

    def test_one_attack_for_two_half_notes_and_a_sharp(self):
        heads = self.sharp()
        scan_chords.recover(self.layers, heads, {0: []})
        [[column]] = staff_columns(self.staff, heads, [], 20)
        self.assertEqual(sorted((n['place'], n['length']) for n in column), [(-3, 2), (-1, 2)])
        self.assertEqual([h['sign'] for h in heads], [None, 1])

    def test_keep_notes_without_evidence_of_a_sharp_gap(self):
        for x, y in ((79, 130), (94, 110), (110, 110), (109, 130)):
            heads = self.sharp()
            self.ink[y - 7:y + 8, x - 5:x + 6] = 1
            scan_chords.recover(self.layers, heads, {0: []})
            self.assertEqual(len(heads), 3)

    def test_keep_notes_across_a_barline_or_on_a_handwritten_page(self):
        heads = self.sharp()
        scan_chords.recover(self.layers, heads, {0: [100]})
        self.assertEqual(len(heads), 3)
        self.layers['_printed_photocopy'] = False
        scan_chords.recover(self.layers, heads, {0: []})
        self.assertEqual(len(heads), 3)
