"""Check engraved flags and secondary beams on paired vocal parts."""

import unittest

import cv2
import numpy as np

from scorereader import beams


def head(x, place, up, flags=0, dot=False, marks=None):
    direction = 'up' if up else 'down'
    return {
        'staff': 0,
        'cx': x,
        'cy': 140 - 10 * place,
        'place': place,
        'hollow': False,
        'dot': dot,
        'stems': [{'direction': direction, 'marks': marks or []}],
        'tails': {direction: flags},
    }


class BeamTest(unittest.TestCase):
    def test_a_held_sharp_below_a_detached_eighth_note(self):
        for case in ('displaced', 'shared stem', 'no beam', 'no sign', 'short group'):
            with self.subTest(case=case):
                ink = np.zeros((310, 520), np.uint8)
                ink[90:103, 100:208] = 1
                stroke = dict(x=100, y0=90, y1=161, slim=True)
                layers = dict(ink=ink, strokes=[stroke])
                first = head(80, -3, True, 1)
                low = head(100, -5, False)
                low.update(hollow=True, sign=1)
                low['stems'][0].update(x=78, end=264)
                rest = [head(x, -2, True, 1) for x in (190, 304, 420)]
                rest[0]['stems'][0].update(x=207, end=91)
                if case == 'shared stem':
                    first.update(stems=low['stems'], tails={'down': 0})
                if case == 'no beam':
                    ink[:, 145:196] = 0
                if case == 'no sign':
                    low.pop('sign')
                if case == 'short group':
                    rest.pop()
                beams._beam_above_half(layers, [first, low, *rest], 20)
                if case in ('displaced', 'shared stem'):
                    self.assertEqual(first['paired_attack'], low['paired_attack'])
                    self.assertEqual(first['tails'], {'up': 1})
                    self.assertEqual(first['stems'][0]['x'], 100)
                    self.assertTrue(low['hollow'])
                    self.assertEqual(low['tails'], {'down': 0})
                else:
                    self.assertNotIn('paired_attack', first)

    def test_lower_chords_need_a_band_and_an_aligned_pair_above(self):
        for case in ('aligned', 'separate stems', 'offset pair', 'missing band'):
            with self.subTest(case=case):
                ink = np.zeros((280, 220), np.uint8)
                notes = [head(x, place, False) for x in (60, 112) for place in (0, 5)]
                for note in notes:
                    note['stems'][0].update(x=note['cx'] - 9, end=200)
                if case == 'separate stems':
                    notes[0]['stems'][0]['x'] += 6
                if case != 'missing band':
                    ink[195:205, 61:93] = 1
                above = [(60, 136 if case == 'offset pair' else 112)]
                beams._detached_beams(ink, notes, 20, above)
                self.assertEqual([n['tails']['down'] for n in notes], [int(case == 'aligned')] * 4)

    def test_short_secondary_beam_after_a_dotted_eighth(self):
        for case in ('up', 'down', 'no dot', 'no witness', 'wrong side', 'thin', 'barline', 'rest'):
            with self.subTest(case=case):
                up = case != 'down'
                first = dict(right=True, witness=case != 'no witness', beam=True, far=1.5, row=62)
                main = dict(first, row=60, right=False)
                short = dict(right=case == 'wrong side', row=74 if up else 46,
                             thick=.13 if case == 'thin' else .45, far=.6)
                left = head(80, 0, up, flags=1, dot=case != 'no dot', marks=[first])
                left['dot_sure'] = True
                right = head(172, 1, up, flags=1, marks=[main, short])
                layers = dict(bare=np.zeros((240, 300), np.uint8), crisp_page=True,
                              staves=[dict(number=0, space=20, system=0)])
                rests = [dict(staff=0, x=140)] if case == 'rest' else []
                beams.restore(layers, [left, right], {0: [140] if case == 'barline' else []}, rests, None)
                self.assertEqual(next(iter(right['tails'].values())), 2 if case in ('up', 'down') else 1)

    def test_detached_beams_require_evidence_in_both_voices(self):
        for case in ('both', 'one', 'thin', 'offset', 'dot', 'bar', 'rest', 'joined', 'clear'):
            with self.subTest(case=case):
                ink = np.zeros((280, 220), np.uint8)
                notes = [head(x, place, place == 2) for x in (60, 112) for place in (0, 2)]
                for note in notes:
                    up = note['place'] == 2
                    note['stems'][0].update(x=note['cx'] + (9 if up else -9), end=60 if up else 200)
                ink[55:64, 79:111] = 1
                if case != 'one':
                    y = 182 if case == 'offset' else 195
                    ink[y:y + (2 if case == 'thin' else 10), 61:93] = 1
                if case == 'joined':
                    ink[55:64, 69:121] = 1
                notes[0]['dot'] = case == 'dot'
                layers = dict(bare=ink, staves=[dict(number=1, space=20, system=0)], _handwritten_page=case != 'clear')
                rests = [dict(staff=0, x=85 if case == 'rest' else 20)]
                beams.restore(layers, notes, {0: [85] if case == 'bar' else []}, rests, None)
                self.assertEqual([next(iter(n['tails'].values())) for n in notes], [int(case in ('both', 'clear'))] * 4)

    def test_thin_beam_between_two_upper_notes_before_a_sharp(self):
        for case in ('beam', 'gap', 'one end', 'no lower note', 'dotted note'):
            with self.subTest(case=case):
                ink = np.zeros((280, 480), np.uint8)
                notes = [head(x, 0, False) for x in (50, 140, 240, 340)]
                notes[-1]['sign'] = 1
                upper = [head(x, 5, True) for x in (50, 140, 200, 240, 340)]
                upper[1]['stems'][0].update(x=150, end=35)
                upper[2]['stems'][0].update(x=210, end=43)
                upper[2]['cy'] += 10
                cv2.line(ink, (150, 35), (210, 43), 1, 1)
                ink[:, 170:178] = 0
                if case == 'gap':
                    ink[:, 160:195] = 0
                elif case == 'one end':
                    ink[:, 150:159] = 0
                elif case == 'no lower note':
                    notes.pop(1)
                elif case == 'dotted note':
                    upper[0]['dot'] = True
                beams._broken_eighth_pair(ink, notes + upper, 20)
                expected = [0, 1, 1, 0, 0] if case == 'beam' else [0] * 5
                self.assertEqual([n['tails']['up'] for n in upper], expected)
                self.assertTrue(all(n['tails'] == {'down': 0} for n in notes))

    def test_ison_upright_that_touches_a_duration_dot(self):
        staff = dict(space=20, rows=[100, 120, 140, 160, 180])
        for case in ('dot', 'no head', 'no dot', 'no gap', 'quarter', 'no left stroke', 'other pitch'):
            with self.subTest(case=case):
                bare = np.zeros((300, 420), np.uint8)
                notes = [head(100, -1 if case == 'other pitch' else -3, True),
                         head(240, -4, True, 0 if case == 'quarter' else 1), head(337, -3, True)]
                if case != 'no head':
                    cv2.ellipse(bare, (100, 201), (17, 9), 0, 0, 360, 1, 3)
                if case != 'no left stroke':
                    bare[188:216, 67:71] = 1
                bare[184:217, 130:135] = 1
                if case != 'no dot':
                    cv2.circle(bare, (133, 173), 5, 1, -1)
                    bare[174:188, 132:133] = 1
                if case == 'no gap':
                    bare[174:188, 130:135] = 1
                beams._dot_over_ison(bare, staff, notes)
                self.assertEqual(notes[0]['dot'], case == 'dot')
                self.assertFalse(notes[1]['dot'])

    def test_two_dots_to_the_right_of_a_handwritten_third(self):
        for lower_head, downstem, expected in ((True, True, 80), (True, False, 108), (False, True, 108)):
            with self.subTest(head=lower_head, stem=downstem):
                ink = np.zeros((260, 240), np.uint8)
                high = head(80, -3, True, dot=True)
                low = head(108, -5, True, dot=True)
                low.update(from_handdet=True, x0=96, x1=120)
                for x, y in [(80, 170)] + ([(80, 190)] if lower_head else []):
                    cv2.ellipse(ink, (x, y), (14, 9), 0, 0, 360, 1, -1)
                for x, y in [(114, 170), (108, 190)]:
                    cv2.circle(ink, (x, y), 4, 1, -1)
                if downstem:
                    ink[190:216, 67:71] = 1
                beams._dotted_third(ink, high, low, head(182, -4, True, 1), 20)
                self.assertEqual(low['cx'], expected)
                self.assertEqual(low['x0'], expected - 12)
                self.assertEqual(low['tails'], {'down': 0} if expected == 80 else {'up': 0})
                self.assertTrue(low['dot'])

    def test_inner_sixteenth_under_a_dotted_quarter(self):
        staff = dict(space=20, rows=[100, 120, 140, 160, 180])
        for case in ('complete', 'no dot', 'no head', 'no secondary beam', 'broken beam', 'other stem'):
            with self.subTest(case=case):
                bare = np.zeros((300, 570), np.uint8)
                notes = [head(100, -1, False, 1), head(108, 1, True, 1), head(190, 0, False, 2),
                         head(370, -1, False, 1), head(460, -2, False), head(464, 0, True)]
                for n in notes:
                    n['stems'][0].update(x=n['cx'] - 12, end=210)
                notes[4]['sign'] = 0
                if case != 'no dot':
                    cv2.circle(bare, (130, 130), 4, 1, -1)
                if case != 'no head':
                    cv2.ellipse(bare, (280, 130), (11, 7), -29, 0, 360, 1, -1)
                if case != 'no secondary beam':
                    bare[192:196, 178:270] = 1
                bare[206:210, 88:448] = 1
                if case == 'broken beam':
                    bare[:, 389:420] = 0
                bare[130:210, 266:270] = 1
                stroke = dict(x=268, y0=130, y1=210, slim=True)
                strokes = [stroke, dict(stroke, x=298)] if case == 'other stem' else [stroke]
                extra = beams._inner_sixteenth(dict(bare=bare, strokes=strokes), staff, notes)
                if case == 'complete':
                    self.assertEqual((extra['place'], extra['tails']), (1, {'down': 2}))
                    self.assertEqual((notes[1]['dot'], notes[1]['tails'], notes[4]['tails']), (True, {'up': 0}, {'down': 1}))
                else:
                    self.assertIsNone(extra)
                    self.assertFalse(notes[1]['dot'])
                    self.assertEqual(notes[4]['tails'], {'down': 0})

    def test_unison_after_handwritten_quarter_rest(self):
        staff = dict(x0=0, space=20, rows=[100, 120, 140, 160, 180])
        for case in ('both flags', 'plain stem', 'no rest', 'bar', 'low cue', 'no sharp', 'rest present'):
            with self.subTest(case=case):
                bare = np.zeros((245, 460), np.uint8)
                a, b = head(250, -3, False, 1), head(355, -2, False, 1)
                cue = head(252, 5 if case == 'low cue' else 8, False)
                cue['hollow'] = True
                cue['stems'][0]['end'] = 102
                if case != 'no sharp':
                    a['sign'] = 1
                for note in (a, b):
                    x = note['cx'] + 12
                    cv2.line(bare, (x, 100), (x, note['cy']), 1, 5)
                    if note is a or case != 'plain stem':
                        cv2.line(bare, (x + 15, 117), (x + 15, 154), 1, 6)
                if case == 'bar':
                    bare[100:178, 142:152] = 1
                elif case != 'no rest':
                    pts = [(141, 100), (145, 100), (160, 124), (154, 142),
                           (161, 164), (150, 173), (136, 162), (140, 144), (139, 123)]
                    cv2.fillPoly(bare, [np.int32(pts)], 1)
                rests = [dict(staff=0, x=150)] if case == 'rest present' else []
                found = beams._opening_flags(bare, staff, [cue, a, b], rests)
                if case == 'both flags':
                    self.assertIs(found, cue)
                    self.assertEqual([r['length'] for r in rests], [1])
                    self.assertEqual([n['tails'] for n in (a, b)], [{'up': 1, 'down': 1}] * 2)
                else:
                    self.assertIsNone(found)
                    self.assertEqual([n['tails'] for n in (a, b)], [{'down': 1}] * 2)
                    self.assertEqual(len(rests), int(case == 'rest present'))

    def test_a_slur_below_a_natural_and_a_beam(self):
        for case in ('beam', 'no beam', 'down stem', 'wide head', 'no natural'):
            with self.subTest(case=case):
                bare = np.zeros((240, 350), np.uint8)
                first, lower = head(60, 0, False, 1), head(61, -2, False)
                tip, last = head(213, -3, True, 1), head(216, -1, True, 1)
                first['sign'] = None if case == 'no natural' else 0
                last['tails']['down'] = 1
                last['stems'].append(dict(direction='down'))
                tip.update(x0=205, x1=226 if case == 'wide head' else 220)
                cv2.line(bare, (70, 70), (70, 140), 1, 4)
                cv2.line(bare, (226, 80), (226, 150), 1, 4)
                if case != 'no beam':
                    cv2.line(bare, (70, 73), (226, 83), 1, 8)
                if case == 'down stem':
                    cv2.line(bare, (207, 150), (207, 210), 1, 4)
                fragments = list(beams._natural_beam(bare, [first, lower, tip, last], 20))
                if case == 'beam':
                    self.assertEqual(fragments, [tip])
                    self.assertEqual([h['tails'] for h in (first, last)], [{'up': 1}] * 2)
                    self.assertEqual(lower['tails'], {'down': 0})
                else:
                    self.assertFalse(fragments)

    @staticmethod
    def beamed(x, place, up, right):
        note = head(x, place, up, 1, marks=[dict(right=right, far=1.6)])
        note['stems'][0].update(x=x + (10 if up else -10), beam_only=True, thin_beam=True)
        return note

    def test_natural_touches_first_eighth(self):
        first = self.beamed(100, -2, True, True)
        first['stems'][0]['x'] = 102
        first['hollow'] = True
        second = self.beamed(160, -3, True, False)
        second['sign'] = 0
        bare = np.zeros((220, 220), np.uint8)
        row = [first, second]
        self.assertFalse(list(beams._signed_beams(bare, row, 20)))
        self.assertTrue(first['hollow'])
        cv2.ellipse(bare, (92, 160), (12, 9), 0, 0, 360, 1, -1)
        self.assertFalse(list(beams._signed_beams(bare, row, 20)))
        self.assertFalse(first['hollow'])

    def test_two_beams_end_on_one_flat(self):
        start = self.beamed(70, -3, True, True)
        start['stems'] += self.beamed(70, -3, False, True)['stems']
        upper = self.beamed(130, -3, True, False)
        upper['hollow'] = True
        lower = self.beamed(134, -4, False, False)
        lower['sign'] = -1
        row = [start, upper, lower]
        bare = np.zeros((220, 220), np.uint8)
        cv2.ellipse(bare, (131, 180), (10, 7), 0, 0, 360, 1, -1)
        self.assertFalse(list(beams._signed_beams(bare, row, 20)))
        start['tails']['down'] = 1
        self.assertEqual(list(beams._signed_beams(bare, row, 20)), [upper])
        self.assertEqual(lower['tails'], {'up': 1, 'down': 1})
        self.assertEqual(len(lower['stems']), 2)

    def test_wide_flag_can_move_a_dot_before_a_sixteenth(self):
        def read(y, place=-2, flags=2, last=1):
            bare = np.zeros((240, 550), np.uint8)
            first = head(90, place, True, 1)
            row = [first, head(220, -3, True, flags), head(360, -4, True, 1), head(480, -5, True, last)]
            cv2.circle(bare, (136, y), 3, 1, -1)
            beams._wide_dot(bare, row, 20)
            return first['dot']

        self.assertTrue(read(150))
        self.assertTrue(read(170, -3))
        self.assertFalse(read(170))
        self.assertFalse(read(150, flags=1))
        self.assertFalse(read(150, last=2))


    def test_slur_crosses_a_quarter_stem_before_a_natural(self):
        def count(thickness=3, left=132, sign=0, flags=0):
            notes = [head(90, -1, True, flags), head(160, -2, True, 1), head(230, -3, True)]
            notes[1]['stems'][0].update(x=170, end=90, stemnet=(0.04, 0.95, 0.01), beam_only=True)
            notes[2]['sign'] = sign
            bare = np.zeros_like(self.ink)
            cv2.line(bare, (170, 90), (170, 160), 1, 2)
            cv2.line(bare, (left, 90), (208, 95), 1, thickness)
            layers = dict(self.layers, bare=bare, crisp_page=True)
            beams.restore(layers, notes, {0: [32, 430]}, [], None)
            stem = notes[1]['stems'][0]
            if not notes[1]['tails']['up']:
                from fractions import Fraction
                from scorereader.grammar import event_log_likelihood

                event = dict(voice=1, length=Fraction(1), head=notes[1], stem_x=170, stemnet=stem['stemnet'])
                self.assertLess(event_log_likelihood(event, Fraction(1, 2)),
                                event_log_likelihood(event, Fraction(1)) - 3)
            self.assertEqual(stem['beam_only'], bool(notes[1]['tails']['up']))
            return notes[1]['tails']['up']

        self.assertEqual(count(), 0)
        self.assertEqual(count(thickness=9), 1)
        self.assertEqual(count(left=170), 1)
        self.assertEqual(count(sign=None), 1)
        self.assertEqual(count(flags=1), 1)

    def setUp(self):
        self.ink = np.zeros((300, 520), np.uint8)
        self.staff = {'space': 20, 'rows': [100, 120, 140, 160, 180]}
        self.layers = {'ink': self.ink, 'staves': [self.staff]}
        self.heads = [head(48, 1, True), head(48, -3, False), head(108, 3, True), head(108, -1, False)]
        self.rest = {'x': 460, 'staff': 0, 'length': 0.5}
        for x, count in ((180, 1), (274, 2), (380, 1)):
            for p in (-2, 0, 2):
                y = 140 - 10 * p
                cv2.ellipse(self.ink, (x, y), (11, 7), -29, 0, 360, 1, -1)
                if x == 180:
                    cv2.circle(self.ink, (x + 16, y - 8), 4, 1, -1)
            self.ink[60:141, x + 11 : x + 13] = 1
            self.ink[160:221, x - 11 : x - 9] = 1
            for end, stem, sign in [(60, x + 11, 1), (220, x - 11, -1)]:
                for offset in [8, 26] if count == 2 else [12]:
                    start = end + sign * offset
                    y1, y2 = sorted((start, start + sign * (8 if count == 2 else 12)))
                    self.ink[y1 : y2 + 1, stem + 3 : stem + 11] = 1
            self.heads.extend([head(x, 2, True, 1), head(x, -2, False, count)])

    def read(self, beat=4):
        beams.restore(self.layers, self.heads, {0: [10, 500]}, [self.rest], beat)
        return sorted(
            (h['place'], h['stems'][0]['direction'], next(iter(h['tails'].values())), h['dot'])
            for h in self.heads
            if h['cx'] > 130
        )

    def test_shared_rhythm_and_visible_middle_heads(self):
        result = self.read()
        self.assertEqual(
            result,
            sorted(
                (p, 'down' if p < 0 else 'up', flags, dot)
                for p in (-2, 0, 2)
                for flags, dot in [(1, True), (2, False), (1, False)]
            ),
        )
        self.assertEqual(self.read(), result)

    def test_displaced_eighth_with_opposing_stems(self):
        ink = self.ink
        ink[150:230, 155:205] = 0
        cv2.ellipse(ink, (218, 100), (11, 7), -29, 0, 360, 1, -1)
        cv2.circle(ink, (234, 92), 4, 1, -1)
        ink[100:161, 207:209] = 1
        ink[136:149, 210:218] = 1
        col = [head(218, 4, False, 1)]
        result = beams._heads(ink, self.staff, col, 0, 1, dot=True, offset=True)
        self.assertEqual(sorted(h['place'] for h in result), [0, 2, 4])
        self.assertEqual({h['paired_attack'] for h in result}, {180})
        ink[100:161, 207:209] = 0
        self.assertEqual(beams._heads(ink, self.staff, col, 0, 1, dot=True, offset=True), [])

    def test_missing_dot(self):
        self.ink[127:138, 192:201] = 0
        self.assertEqual(len(self.read()), 6)

    def test_missing_upper_flag(self):
        self.ink[86:96, 288:297] = 0
        self.assertEqual(len(self.read()), 6)

    def test_missing_stem(self):
        self.ink[127:138, 190:194] = 0
        self.assertEqual(len(self.read()), 6)

    def test_meter_and_rest(self):
        self.assertEqual(len(self.read(3)), 6)
        self.rest['length'] = 1
        self.assertEqual(len(self.read()), 6)

    def test_divided_beats_need_a_lower_stem_and_two_separate_upper_beams(self):
        bare = np.zeros_like(self.ink)
        right = [dict(beam=True, right=True)]
        left = [dict(beam=True, right=False)]
        notes = [head(50, -1, True, 1), head(50, -3, True),
                 head(110, 0, True, 1), head(164, 1, True, 2),
                 head(218, 0, True, 1, True, right), head(218, -2, False, 1, True, right),
                 head(290, -1, True, 1, marks=left), head(336, -3, False, 2, marks=left),
                 head(415, -1, True), head(415, -3, False)]
        for n in notes:
            n['stems'][0].update(x=n['cx'] + 10, end=56)
        for n in notes[-2:]:
            n.update(hollow=True)
        bare[56:65, 120:175] = 1
        bare[74:82, 120:175] = 1
        beams._divided_beats(bare, notes, 20)
        self.assertEqual(notes[2]['tails'], {'up': 1})
        bare[170:229, 38:42] = 1
        bare[65:74, 120:175] = 1
        beams._divided_beats(bare, notes, 20)
        self.assertTrue(notes[4]['dot'])
        bare[65:74, 120:175] = 0
        beams._divided_beats(bare, notes, 20)
        self.assertEqual(notes[1]['tails'], {'down': 0})
        self.assertEqual(notes[2]['tails'], {'up': 2})
        self.assertFalse(notes[4]['dot'])
        self.assertTrue(notes[5]['dot'])

    def test_curved_line_under_a_held_note_must_rise_on_both_sides(self):
        high = dict(head(50, 3, True), stems=[], tails={}, hollow=True)
        marks = [dict(right=side, beam=True, far=1.6) for side in (True, False)]
        short = head(220, -2, False, 1, marks=marks)
        short['stems'][0].update(x=210, end=215)
        row = [high, head(50, -1, False, 0, True), short, head(330, -1, False, 1), head(448, -2, False)]
        bare = np.zeros_like(self.ink)
        cv2.line(bare, (120, 211), (300, 211), 1, 5)
        beams._under_whole(bare, row, 20)
        self.assertEqual(short['tails'], {'down': 1})
        bare.fill(0)
        cv2.ellipse(bare, (210, 178), (101, 34), 0, 0, 180, 1, 5)
        row[-1]['dot'] = True
        beams._under_whole(bare, row, 20)
        self.assertEqual(short['tails'], {'down': 1})
        row[-1]['dot'] = False
        beams._under_whole(bare, row, 20)
        self.assertEqual(short['tails'], {'down': 0})
        self.assertTrue(short['crossing_slur'])

    def test_secondary_beam(self):
        thick = [{'row': 30, 'right': True, 'far': 1.5, 'thick': 0.68}]
        thin = [{'row': r, 'right': False, 'far': 1.5, 'thick': 0.25} for r in (33, 43)]
        columns = [
            [head(20, 1, True, 1, True), head(20, -4, False)],
            [head(85, p, True, 1, marks=thin) for p in (2, 4)],
            [head(144, 1, True, 1), head(144, -5, False)],
            [head(202, p, True, 1, marks=thick) for p in (1, 3)],
            [head(254, p, True, 1, marks=thin) for p in (0, 2)],
        ]
        result = beams._prefix(columns, 20)
        self.assertEqual([h['tails']['up'] for h in result if 'up' in h['tails']], [1, 2, 2, 1, 2, 2, 2, 2])
        thick[0]['thick'] = 0.3
        self.assertEqual(beams._prefix(columns, 20), [])
