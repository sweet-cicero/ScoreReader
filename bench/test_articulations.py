"""Check scan articulations against controlled shapes and common false positives."""
import unittest

import cv2
import numpy as np

from scorereader.articulations import detect, paired_breaths


class ArticulationTest(unittest.TestCase):
    def setUp(self):
        self.bare = np.zeros((300, 860), np.uint8)
        self.staff = dict(rows=[100, 120, 140, 160, 180], space=20, x0=20, x1=830)
        self.heads = []
        for x in (100, 220, 340, 460, 580, 700):
            self.heads.append(dict(cx=x, cy=130, staff=0, stems=[dict(end=200, direction='down')]))
            cv2.ellipse(self.bare, (x, 130), (12, 9), -20, 0, 360, 1, -1)
            cv2.line(self.bare, (x - 10, 130), (x - 10, 200), 1, 2)

    def read(self, scale=1):
        image = cv2.resize(self.bare, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        staff = dict(self.staff, rows=[y * scale for y in self.staff['rows']],
                     x0=20 * scale, x1=830 * scale, space=20 * scale)
        heads = [dict(h, cx=h['cx'] * scale, cy=h['cy'] * scale, stems=[dict(end=200 * scale)]) for h in self.heads]
        marks = detect({'bare': image}, [staff], heads)
        return sorted((m['target_x'] / scale, m['mark']) for m in marks)

    def draw_marks(self):
        cv2.circle(self.bare, (100, 110), 4, 1, -1)
        cv2.polylines(self.bare, [np.int32([(205, 71), (235, 81), (205, 91)])], False, 1, 2)
        cv2.rectangle(self.bare, (329, 109), (351, 111), 1, -1)
        cv2.circle(self.bare, (505, 80), 7, 1, -1)
        cv2.polylines(self.bare, [np.int32([(511, 80), (510, 89), (507, 94), (501, 98)])], False, 1, 2)
        for x in (619, 631):
            cv2.line(self.bare, (x, 119), (x + 19, 79), 1, 2)

    def test_pauses_before_the_next_beat_on_a_widely_spaced_staff(self):
        bare = np.zeros((275, 1830), np.uint8)
        staff = dict(self.staff, x1=1760)
        heads = [dict(cx=x, cy=130, staff=0, stems=[]) for x in (100, 650, 1200)]
        cv2.circle(bare, (1140, 78), 7, 1, -1)
        cv2.polylines(bare, [np.int32([(1146, 78), (1145, 87), (1142, 92), (1136, 96)])], False, 1, 2)
        for x in (1700, 1712):
            cv2.line(bare, (x, 97), (x + 19, 57), 1, 2)

        def pauses(notes, **changes):
            marks = detect({'bare': bare}, [dict(staff, **changes)], notes)
            return sorted((m['target_x'], m['mark']) for m in marks)

        self.assertEqual(pauses(heads), [(650, 'breath-mark'), (1200, 'caesura')])
        self.assertEqual(pauses(heads, barlines=[810], rest_x=[1470]), [])
        self.assertEqual(pauses(heads[1:], x1=1820), [])
        self.assertEqual(pauses([dict(heads[0], cx=550), *heads[1:]]), [(1200, 'caesura')])

    def _draw_written_accents(self, xs, y):
        for x in xs:
            shape = np.int32([(x - 4, y - 10), (x + 10, y - 4), (x - 10, y + 10)])
            cv2.polylines(self.bare, [shape], False, 1, 3)

    def test_handwritten_accents_on_consecutive_attacks(self):
        self._draw_written_accents((100, 220, 340), 70)
        self._draw_written_accents((460, 580, 700), 236)
        self.assertEqual(self.read(), [(h['cx'], 'accent') for h in self.heads])

    def test_isolated_strokes_and_gaps_between_attacks(self):
        self._draw_written_accents((100, 220, 460), 70)
        self.assertEqual(self.read(), [])

    def test_letters_with_straight_right_edges(self):
        for x in (100, 220, 340):
            cv2.polylines(self.bare, [np.int32([(x - 10, 60), (x + 10, 60), (x + 10, 80)])], False, 1, 3)
        self.assertEqual(self.read(), [])

    def test_small_accent_above_an_upstem(self):
        cv2.polylines(self.bare, [np.int32([(92, 62), (108, 70), (92, 73)])], False, 1, 3)
        self.heads[0]['stems'] = [dict(end=90, direction='up')]
        self.assertEqual([m['mark'] for m in detect({'bare': self.bare}, [self.staff], self.heads)], ['accent'])
        self.heads[0]['stems'] = [dict(end=200, direction='down')]
        self.assertEqual(detect({'bare': self.bare}, [self.staff], self.heads), [])

    def test_steep_accents_across_a_system_cut(self):
        bare = np.zeros((500, 860), np.uint8)
        first = dict(self.staff, top=0, bottom=255)
        second = dict(self.staff, top=335, bottom=500, rows=[360, 380, 400, 420, 440])
        heads = []
        for x, y, i in [(100, 64, 0), (220, 64, 0), (340, 238, 1), (460, 238, 1)]:
            cv2.polylines(bare, [np.int32([(x - 10, y), (x + 4, y + 1), (x - 10, y + 13)])], False, 1, 3)
            heads.append(dict(cx=x, cy=130 + i * 260, staff=i, stems=[dict(end=80 + i * 255, direction='up')]))
        cv2.line(bare, (350, 335), (350, 390), 1, 2)
        marks = detect({'bare': bare}, [first, second], heads)
        self.assertEqual(sorted((m['staff'], m['target_x']) for m in marks), [(0, 100), (0, 220), (1, 340)])
        # A single complete shape can be a number above the music.
        bare[:85, 205:235] = 0
        self.assertEqual(detect({'bare': bare}, [first, second], heads), [])

    def test_short_tenutos_on_two_upstems(self):
        for x, y, head in zip((100, 220), (55, 75), self.heads):
            head['stems'] = [dict(end=y + 15, direction='up')]
            cv2.rectangle(self.bare, (x - 8, y - 2), (x + 7, y + 2), 1, -1)
        layers = {'bare': self.bare}
        marks = detect(layers, [self.staff], self.heads)
        self.assertEqual(sorted((m['mark'], m['target_x']) for m in marks), [('tenuto', 100), ('tenuto', 220)])
        layers['words'] = [dict(x0=90, x1=120, top=45, bottom=65)]
        self.assertEqual(detect(layers, [self.staff], self.heads), [])
        del layers['words']
        self.heads.append(dict(cx=160, cy=130, staff=0))
        self.assertEqual(detect(layers, [self.staff], self.heads), [])

    def test_marks(self):
        self.draw_marks()
        for scale in (1, 2, 0.8):
            with self.subTest(scale=scale):
                self.assertEqual(self.read(scale), [
                    (100, 'staccato'), (220, 'accent'), (340, 'tenuto'),
                    (460, 'breath-mark'), (580, 'caesura')])

    def test_other_symbols(self):
        # A duration dot, a fermata, a single slash, and a lyric hyphen.
        cv2.circle(self.bare, (125, 130), 4, 1, -1)
        cv2.circle(self.bare, (220, 80), 5, 1, -1)
        cv2.ellipse(self.bare, (220, 85), (27, 25), 0, 180, 360, 1, 3)
        cv2.line(self.bare, (380, 119), (399, 79), 1, 2)
        cv2.putText(self.bare, 'Ho', (398, 227), cv2.FONT_HERSHEY_SIMPLEX, 1, 1, 2)
        cv2.putText(self.bare, 'ly', (476, 227), cv2.FONT_HERSHEY_SIMPLEX, 1, 1, 2)
        cv2.rectangle(self.bare, (449, 217), (471, 219), 1, -1)
        self.assertEqual(self.read(), [])

    def test_accents_touching_stems_and_slurs(self):
        cv2.polylines(self.bare, [np.int32([(205, 69), (235, 80), (205, 91)])], False, 1, 2)
        cv2.line(self.bare, (235, 80), (235, 140), 1, 2)
        cv2.polylines(self.bare, [np.int32([(445, 73), (475, 80), (445, 87)])], False, 1, 2)
        cv2.ellipse(self.bare, (497, 76), (54, 12), 0, 0, 180, 1, 2)
        self.assertEqual(self.read(), [(220, 'accent'), (460, 'accent')])

    def test_accent_on_a_slur_beside_a_separate_accent(self):
        cv2.polylines(self.bare, [np.int32([(85, 61), (115, 71), (85, 81)])], False, 1, 2)
        cv2.polylines(self.bare, [np.int32([(209, 66), (231, 75), (209, 84)])], False, 1, 3)
        cv2.line(self.bare, (125, 80), (290, 88), 1, 2)
        self.assertEqual(self.read(), [(100, 'accent'), (220, 'accent')])

    def test_wide_accent_with_heavy_strokes(self):
        cv2.polylines(self.bare, [np.int32([(201, 66), (239, 75), (201, 84)])], False, 1, 5)
        self.assertEqual(self.read(), [(220, 'accent')])

    def test_accent_with_a_heavy_upper_arm(self):
        cv2.line(self.bare, (206, 62), (235, 73), 1, 5)
        cv2.line(self.bare, (205, 82), (235, 73), 1, 1)
        self.assertEqual(self.read(), [(220, 'accent')])
        cv2.line(self.bare, (206, 62), (205, 82), 1, 3)
        self.assertEqual(self.read(), [])

    def test_shifted_accent(self):
        cv2.polylines(self.bare, [np.int32([(292, 70), (322, 80), (292, 90)])], False, 1, 2)
        self.assertEqual(self.read(), [(340, 'accent')])

    def test_no_accent_on_a_slur_or_a_hairpin(self):
        cv2.ellipse(self.bare, (225, 63), (86, 20), 0, 0, 180, 1, 2)
        cv2.polylines(self.bare, [np.int32([(475, 43), (595, 73), (475, 103)])], False, 1, 2)
        self.assertEqual(self.read(), [])

    def test_no_accent_at_the_tip_of_a_short_diminuendo(self):
        cv2.polylines(self.bare, [np.int32([(200, 70), (250, 78), (200, 87)])], False, 1, 2)
        self.assertEqual(self.read(), [])
        # A stem can also close the gap between a beam and a staff line.
        cv2.line(self.bare, (200, 70), (200, 145), 1, 3)
        self.assertEqual(self.read(), [])

    def test_handwritten_number_after_a_heading(self):
        points = np.int32([(498, 8), (503, 15), (506, 25), (506, 36), (501, 46)])
        cv2.polylines(self.bare, [points], False, 1, 3)
        self.assertEqual(self.read(), [(460, 'breath-mark')])
        cv2.putText(self.bare, 'Tone', (373, 44), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.4, 1, 2)
        self.assertEqual(self.read(), [])

        # A comma near the staff can share a row with a word.
        self.bare[35:85] = self.bare[:50].copy()
        self.bare[:35] = 0
        self.assertEqual(self.read(), [(460, 'breath-mark')])

    def test_handwritten_breaths(self):
        cv2.polylines(self.bare, [np.int32([(114, 23), (149, 86), (184, 23)])], False, 1, 2)
        cv2.polylines(self.bare, [np.int32([(497, 35), (502, 44), (505, 61), (504, 74), (500, 79)])],
                      False, 1, 3)
        for scale in (1, 2):
            with self.subTest(scale=scale):
                self.assertEqual(self.read(scale), [(100, 'breath-mark'), (460, 'breath-mark')])

        marks = detect(dict(bare=self.bare), [self.staff], self.heads)
        self.assertEqual({m['target_x']: m.get('shape') for m in marks}, {100: 'upbow', 460: None})

    def test_breath_touches_the_top_of_a_barline(self):
        self.staff['barlines'] = [180, 300, 420, 550]
        for x in self.staff['barlines']:
            cv2.line(self.bare, (x, 100), (x, 180), 1, 3)
        cv2.line(self.bare, (300, 55), (300, 100), 1, 3)
        for x in (180, 300):
            cv2.polylines(self.bare, [np.int32([(x - 14, 65), (x, 100), (x + 14, 65)])], False, 1, 2)
        # Reject a single arm and a pair of parallel stems.
        cv2.line(self.bare, (406, 65), (420, 100), 1, 2)
        for x in (536, 564):
            cv2.line(self.bare, (x, 65), (x, 100), 1, 2)
        marks = detect(dict(bare=self.bare), [self.staff], self.heads)
        self.assertEqual([(m['target_x'], m['mark'], m.get('shape')) for m in marks],
                         [(100, 'breath-mark', 'upbow'), (220, 'breath-mark', 'upbow')])

    def test_small_v_in_parentheses_after_a_note(self):
        left = [(485, 54), (478, 60), (475, 70), (481, 82)]
        right = [(524, 54), (530, 62), (531, 72), (524, 82)]
        vee = [(487, 65), (496, 78), (519, 57)]
        for case in ('left only', 'right only', 'straight lines', 'one arm', 'dash', 'both'):
            with self.subTest(case=case):
                self.bare[:100] = 0
                if case == 'straight lines':
                    for x in (476, 530):
                        cv2.line(self.bare, (x, 54), (x, 82), 1, 3)
                else:
                    if case != 'right only':
                        cv2.polylines(self.bare, [np.int32(left)], False, 1, 2)
                    if case != 'left only':
                        cv2.polylines(self.bare, [np.int32(right)], False, 1, 2)
                path = {'one arm': vee[1:], 'dash': [(487, 70), (519, 70)]}.get(case, vee)
                cv2.polylines(self.bare, [np.int32(path)], False, 1, 4)
                marks = detect(dict(bare=self.bare), [self.staff], self.heads)
                if case == 'both':
                    mark, = marks
                    self.assertEqual((mark['target_x'], mark['mark'], mark['shape']), (460, 'breath-mark', 'upbow'))
                    self.assertTrue(mark['parentheses'])
                    for scale in (0.8, 1.5):
                        self.assertEqual(self.read(scale), [(460, 'breath-mark')])
                else:
                    self.assertFalse(any(m['mark'] == 'breath-mark' for m in marks))

    def test_breath_in_parentheses(self):
        for start in (130, -50):
            cv2.ellipse(self.bare, (505, 65), (20, 20), 0, start, start + 100, 1, 2)
        cv2.circle(self.bare, (505, 59), 5, 1, -1)
        cv2.polylines(self.bare, [np.int32([(509, 59), (509, 68), (503, 76)])], False, 1, 2)
        self.assertEqual(self.read(), [(460, 'breath-mark')])
        self.bare[:, 498:513] = 0
        self.assertEqual(self.read(), [])

    def test_right_rim_of_a_hollow_note(self):
        self.heads.append(dict(cx=493, cy=88, hollow=True, staff=0))
        cv2.circle(self.bare, (505, 80), 7, 1, -1)
        cv2.polylines(self.bare, [np.int32([(511, 80), (510, 89), (507, 94), (501, 98)])], False, 1, 2)
        self.assertEqual(self.read(), [])

    def test_short_instruction_in_parentheses(self):
        stroke = [(0, 35), (5, 44), (8, 61), (7, 74), (3, 79)]
        for x, direction in [(505, 1), (427, -1)]:
            cv2.polylines(self.bare, [np.int32([(x + direction * dx, y) for dx, y in stroke])], False, 1, 3)
        cv2.rectangle(self.bare, (450, 48), (466, 67), 1, -1)
        cv2.circle(self.bare, (476, 61), 5, 1, -1)
        self.assertEqual(self.read(), [])

    def test_broken_line_beside_a_sloping_stroke(self):
        cv2.line(self.bare, (114, 23), (149, 86), 1, 3)
        cv2.line(self.bare, (184, 23), (168, 51), 1, 1)
        cv2.line(self.bare, (162, 65), (149, 86), 1, 1)
        self.assertEqual(self.read(), [])

    def test_tip_of_a_slur_above_a_beam(self):
        cv2.polylines(self.bare, [np.int32([(497, 35), (505, 43), (507, 49), (507, 58)])], False, 1, 2)
        cv2.rectangle(self.bare, (460, 67), (506, 73), 1, -1)
        self.assertEqual(self.read(), [])

    def test_no_breath_on_an_inverted_v(self):
        cv2.polylines(self.bare, [np.int32([(114, 86), (149, 23), (184, 86)])], False, 1, 2)
        self.assertEqual(self.read(), [])

    def test_slur_tip_below_the_top_line(self):
        cv2.rectangle(self.bare, (502, 98), (506, 103), 1, -1)
        cv2.rectangle(self.bare, (504, 103), (507, 108), 1, -1)
        self.assertEqual(self.read(), [])

    def test_breaths_with_broken_strokes(self):
        cv2.line(self.bare, (114, 23), (146, 83), 1, 2)
        cv2.line(self.bare, (156, 80), (184, 23), 1, 2)
        cv2.polylines(self.bare, [np.int32([(497, 35), (505, 43), (507, 49), (507, 58)])], False, 1, 2)
        cv2.line(self.bare, (506, 65), (502, 70), 1, 2)
        self.assertEqual(self.read(), [(100, 'breath-mark'), (460, 'breath-mark')])
        marks = detect(dict(bare=self.bare), [self.staff], self.heads)
        self.assertEqual({m['target_x']: m.get('shape') for m in marks}, {100: 'upbow', 460: None})

    def test_small_wedges_above_the_notes(self):
        for x in (100, 220, 340):
            cv2.fillConvexPoly(self.bare, np.int32([(x - 5, 70), (x + 5, 70), (x, 89)]), 1)
        self.assertEqual(self.read(), [])

    def test_no_breath_on_a_corner_of_a_slur(self):
        cv2.ellipse(self.bare, (500, 88), (50, 14), 0, 290, 352, 1, 4)
        self.assertEqual(self.read(), [])

    def test_short_breath_under_a_lyric_comma(self):
        self.staff['rows'] = [130, 150, 170, 190, 210]
        cv2.polylines(self.bare, [np.int32([(492, 55), (497, 63), (498, 73), (495, 81)])], False, 1, 2)
        self.assertEqual(self.read(), [])
        cv2.ellipse(self.bare, (495, 22), (3, 6), 0, 0, 360, 1, -1)
        self.assertEqual(self.read(), [(460, 'breath-mark')])

    def test_breath_before_a_barline(self):
        cv2.circle(self.bare, (505, 56), 7, 1, -1)
        cv2.polylines(self.bare, [np.int32([(511, 56), (510, 65), (507, 70), (501, 74)])], False, 1, 2)
        cv2.line(self.bare, (519, 10), (519, 180), 1, 2)
        self.assertEqual(self.read(), [(460, 'breath-mark')])

    def test_breath_near_lyric_punctuation(self):
        cv2.circle(self.bare, (505, 56), 7, 1, -1)
        cv2.polylines(self.bare, [np.int32([(511, 56), (510, 65), (507, 70), (501, 74)])], False, 1, 2)
        self.bare[175:220] = self.bare[35:80]
        lower = dict(self.staff, rows=[240, 260, 280, 300, 320])
        heads = self.heads + [dict(h, staff=1, cy=270, stems=[]) for h in self.heads]
        words = [dict(top=176, bottom=220, x0=350, x1=550)]
        layers = dict(bare=self.bare, words=words)
        marks = detect(layers, [self.staff, lower], heads)
        self.assertEqual([(m['staff'], m['mark']) for m in marks], [(0, 'breath-mark'), (1, 'breath-mark')])
        cv2.putText(self.bare, 'end', (433, 203), cv2.FONT_HERSHEY_SIMPLEX, 1, 1, 2)
        marks = detect(layers, [self.staff, lower], heads)
        self.assertEqual([(m['staff'], m['mark']) for m in marks], [(0, 'breath-mark')])

    def test_aligned_breath_ticks_on_adjacent_staves(self):
        self.bare = np.pad(self.bare, ((0, 160), (0, 0)))
        lower = dict(self.staff, rows=[300, 320, 340, 360, 380])
        heads = self.heads + [dict(h, staff=1, cy=330, stems=[]) for h in self.heads]
        points = np.int32([(147, 70), (153, 70), (153, 78), (151, 89), (149, 89), (147, 78)])
        cv2.fillConvexPoly(self.bare, points, 1)
        self.assertEqual(detect(dict(bare=self.bare), [self.staff, lower], heads), [])
        cv2.fillConvexPoly(self.bare, points + [5, 200], 1)
        marks = detect(dict(bare=self.bare), [self.staff, lower], heads)
        self.assertEqual([(m['staff'], m['mark'], m['target_x']) for m in marks],
                         [(0, 'breath-mark', 100), (1, 'breath-mark', 100)])

        # A scan can remove one pixel from each side of the lower tick.
        self.bare[276:282, [152, 158]] = 0
        self.assertEqual(detect(dict(bare=self.bare), [self.staff, lower], heads), marks)

    def test_tapered_strokes_above_noteheads(self):
        lower = dict(self.staff, rows=[240, 260, 280, 300, 320])
        heads = self.heads + [dict(h, staff=1, cy=270, stems=[]) for h in self.heads]
        points = np.int32([(217, 70), (223, 70), (223, 78), (221, 89), (219, 89), (217, 78)])
        for offset in (0, 140):
            cv2.fillConvexPoly(self.bare, points + [0, offset], 1)
        self.assertEqual(detect(dict(bare=self.bare), [self.staff, lower], heads), [])

    def test_pencil_commas_above_and_below_one_chord(self):
        grey = np.full_like(self.bare, 255)
        cv2.line(grey, (20, 100), (830, 100), 0, 2)
        cv2.line(grey, (20, 180), (830, 180), 0, 2)
        cv2.line(grey, (113, 85), (113, 140), 0, 2)
        cv2.line(grey, (87, 160), (87, 210), 0, 2)
        upper = dict(x=100, place=0, head=dict(cy=140), length=2, voice=2)
        lower = dict(x=100, place=-2, head=dict(cy=160), length=2, voice=2)
        column = [lower, upper]

        def read():
            return paired_breaths(grey, self.staff, 0, [[column]])

        points = np.int32([(154, 68), (166, 75), (171, 85), (171, 96), (168, 101)])
        cv2.polylines(grey, [points], False, 145, 3)
        self.assertEqual(read(), [])
        self.assertEqual(upper['voice'], 2)
        points = np.int32([(155, 201), (165, 208), (169, 220), (167, 228), (161, 234)])
        cv2.polylines(grey, [points], False, 135, 3)
        self.assertEqual([(m['mark'], m['target_x'], m['y'] < 100) for m in read()],
                         [('breath-mark', 100, True), ('breath-mark', 100, False)])
        self.assertEqual((upper['voice'], lower['voice']), (1, 2))
        column.append(dict(upper, voice=2))
        self.assertEqual(len(read()), 2)
        self.assertEqual(column, [upper, lower])
        upper['voice'] = 2
        grey[:, 110:118] = 255
        self.assertEqual(len(read()), 2)
        self.assertEqual(upper['voice'], 2)

    def test_pair_of_short_pencil_commas_across_outer_lines(self):
        grey = np.full_like(self.bare, 255)
        for y in self.staff['rows']:
            cv2.line(grey, (20, y), (830, y), 0, 2)
        column = [dict(x=100, place=p, head=dict(cy=y), length=1, voice=v)
                  for p, y, v in [(0, 140, 1), (-2, 160, 2)]]
        upper = np.int32([(154, 83), (160, 93), (161, 100), (157, 113)])
        lower = np.int32([(158, 170), (161, 181), (158, 190), (152, 197)])
        cv2.polylines(grey, [upper], False, 135, 4)
        self.assertEqual(paired_breaths(grey, self.staff, 0, [[column]]), [])
        cv2.polylines(grey, [lower], False, 145, 4)
        marks = paired_breaths(grey, self.staff, 0, [[column]])
        self.assertEqual([(m['target_x'], m['y'] < 100) for m in marks], [(100, True), (100, False)])
        cv2.line(grey, (157, 106), (157, 173), 0, 3)
        self.assertEqual(paired_breaths(grey, self.staff, 0, [[column]]), [])

    def test_faint_comma_keeps_its_staff_between_verses(self):
        bare = np.pad(self.bare, ((0, 230), (0, 0)))
        lower = dict(self.staff, rows=[400, 420, 440, 460, 480])
        heads = self.heads + [dict(h, staff=1, cy=430, stems=[]) for h in self.heads]
        grey = 255 - bare * 255
        points = np.int32([(146, 248), (154, 252), (158, 260), (157, 269), (149, 278)])
        for offset in (0, 80):
            cv2.polylines(grey, [points + [0, offset]], False, 208, 2)

        def read():
            marks = detect(dict(bare=bare, grey=grey), [self.staff, lower], heads)
            return [(m['staff'], m['mark'], m['target_x']) for m in marks]

        self.assertEqual(read(), [(0, 'breath-mark', 100), (1, 'breath-mark', 100)])
        grey[grey == 208] = 0
        self.assertEqual(read(), [])

    def test_pencil_breath_marks_on_two_staves(self):
        bare = np.pad(self.bare, ((0, 160), (0, 0)))
        grey = 255 - bare * 255
        lower = dict(self.staff, rows=[300, 320, 340, 360, 380])
        heads = self.heads + [dict(h, staff=1, cy=330, stems=[]) for h in self.heads]
        # The lower mark has a long curve. The upper mark touches the staff.
        points = np.int32([(140, 228), (148, 228), (157, 235), (157, 244), (147, 257)])
        cv2.polylines(grey, [points], False, 140, 3)
        cv2.circle(grey, (143, 230), 4, 140, -1)
        self.assertEqual(detect(dict(bare=bare, grey=grey), [self.staff, lower], heads), [])
        cv2.line(grey, (20, 100), (830, 100), 0, 2)
        cv2.ellipse(grey, (149, 92), (9, 11), 0, 185, 365, 140, 4)
        printed = np.where(grey == 140, 35, grey).astype(np.uint8)
        self.assertEqual(detect(dict(bare=bare, grey=printed), [self.staff, lower], heads), [])
        separate = [dict(self.staff, system=0), dict(lower, system=1)]
        self.assertEqual(detect(dict(bare=bare, grey=grey), separate, heads), [])
        marks = detect(dict(bare=bare, grey=grey), [self.staff, lower], heads)
        self.assertEqual([(m['staff'], m['mark'], m['target_x']) for m in marks],
                         [(0, 'breath-mark', 100), (1, 'breath-mark', 100)])

    def test_circled_breath_marks_need_pencil_strokes_on_both_sides(self):
        grey = 255 - self.bare * 255
        for x in (150, 390):
            points = np.int32([(x, 55), (x + 9, 61), (x + 4, 70), (x - 7, 80)])
            cv2.polylines(grey, [points], False, 140, 2)
            cv2.ellipse(grey, (x, 67), (24, 22), 0, 90, 270, 205, 2)
        self.assertEqual(detect(dict(bare=self.bare, grey=grey), [self.staff], self.heads), [])
        for x in (150, 390):
            cv2.ellipse(grey, (x, 67), (24, 22), 0, -90, 90, 205, 2)
        marks = detect(dict(bare=self.bare, grey=grey), [self.staff], self.heads)
        self.assertEqual([(m['mark'], m['target_x']) for m in marks],
                         [('breath-mark', 100), ('breath-mark', 340)])

    def test_short_stem_cannot_confirm_a_breath_tick(self):
        lower = dict(self.staff, rows=[240, 260, 280, 300, 320])
        heads = self.heads + [dict(h, staff=1, cy=248, stems=[]) for h in self.heads]
        points = np.int32([(112, 70), (118, 70), (118, 78), (116, 89), (114, 89), (112, 78)])
        for offset in (0, 140):
            cv2.fillConvexPoly(self.bare, points + [0, offset], 1)
        self.assertEqual(detect(dict(bare=self.bare), [self.staff, lower], heads), [])

    def test_handwritten_breath_mark_after_the_last_barline(self):
        bare = np.pad(self.bare, ((0, 160), (0, 0)))
        grey = 255 - bare * 255
        staves = [dict(self.staff, x1=738), dict(self.staff, x1=738, rows=[300, 320, 340, 360, 380])]
        heads = self.heads + [dict(h, staff=1, cy=330, stems=[]) for h in self.heads]
        points = np.int32([(140, 228), (148, 228), (157, 235), (157, 244), (147, 257)])
        cv2.polylines(grey, [points], False, 140, 3)
        cv2.circle(grey, (143, 230), 4, 140, -1)
        cv2.ellipse(grey, (149, 92), (9, 11), 0, 185, 365, 140, 4)
        arc = np.int32([(271, 25), (275, 32), (275, 43), (266, 55)])
        cv2.polylines(grey, [arc], False, 140, 3)
        margin = np.int32([(758, 68), (769, 66), (780, 79), (775, 94)])
        cv2.polylines(grey, [margin], False, 140, 3)
        layers = dict(bare=bare, grey=grey)
        self.assertEqual(len(detect(layers, staves, heads)), 2)
        cv2.polylines(grey, [arc + [460, 200]], False, 140, 3)
        marks = detect(layers, staves, heads)
        self.assertEqual(sorted((m['staff'], m['target_x']) for m in marks if m['mark'] == 'breath-mark'),
                         [(0, 100), (0, 220), (0, 700), (1, 100), (1, 700)])

    def test_faint_breath_marks_need_support_on_another_staff(self):
        bare = np.pad(self.bare, ((0, 160), (0, 0)))
        staves = [self.staff, dict(self.staff, rows=[300, 320, 340, 360, 380])]
        heads = self.heads + [dict(h, staff=1, cy=330, stems=[]) for h in self.heads]
        ticks = np.int32([(147, 70), (153, 70), (153, 78), (151, 89), (149, 89), (147, 78)])
        for offset in (0, 200):
            cv2.fillConvexPoly(bare, ticks + [0, offset], 1)
        grey = 255 - bare * 255
        arc = np.int32([(380, 67), (389, 70), (395, 79), (389, 89)])
        cv2.polylines(grey, [arc], False, 205, 3)
        layers = dict(bare=bare, grey=grey)
        self.assertEqual(len(detect(layers, staves, heads)), 2)
        cv2.polylines(grey, [arc + [120, 200]], False, 205, 3)
        marks = detect(layers, staves, heads)
        self.assertEqual(sorted((m['staff'], m['target_x']) for m in marks if m['mark'] == 'breath-mark'),
                         [(0, 100), (0, 340), (1, 100), (1, 460)])

    def test_breath_marks_across_a_staff_line_and_beside_the_lyrics(self):
        bare = np.pad(self.bare, ((0, 160), (0, 0)))
        staves = [self.staff, dict(self.staff, rows=[300, 320, 340, 360, 380])]
        heads = self.heads + [dict(h, staff=1, cy=330, stems=[]) for h in self.heads]
        grey = 255 - bare * 255
        layers = dict(bare=bare, grey=grey, words=[dict(x0=400, x1=800, top=213, bottom=242)])
        lower = np.int32([(783, 215), (790, 221), (787, 229), (778, 236)])
        cv2.polylines(grey, [lower], False, 85, 2)
        cv2.polylines(bare, [lower], False, 1, 2)
        self.assertEqual(detect(layers, staves, heads), [])
        upper = np.int32([(780, 172), (785, 178), (785, 186), (780, 194)])
        cv2.polylines(bare, [upper], False, 1, 3)
        cv2.polylines(grey, [upper], False, 85, 3)
        cv2.line(grey, (20, 180), (830, 180), 0, 2)
        separate = [dict(self.staff, system=0), dict(staves[1], system=1)]
        self.assertEqual(detect(layers, separate, heads), [])
        marks = detect(layers, staves, heads)
        self.assertEqual([(m['staff'], m['mark'], m['target_x']) for m in marks],
                         [(0, 'breath-mark', 700), (1, 'breath-mark', 700)])

    def test_small_breath_mark_crossing_staff_line(self):
        cv2.circle(self.bare, (620, 93), 5, 1, -1)
        cv2.polylines(self.bare, [np.int32([(624, 93), (624, 99), (621, 103), (617, 106)])], False, 1, 2)
        self.bare[99:102, :] = 0
        self.assertEqual(self.read(), [(580, 'breath-mark')])

    def test_breath_mark_after_a_long_note(self):
        self.heads = self.heads[:2]
        self.bare[:, 300:] = 0
        cv2.circle(self.bare, (620, 65), 7, 1, -1)
        cv2.polylines(self.bare, [np.int32([(626, 65), (625, 74), (622, 79), (616, 83)])], False, 1, 2)
        self.assertEqual(self.read(), [(220, 'breath-mark')])

    def test_no_breath_mark_for_semicolon(self):
        cv2.circle(self.bare, (505, 75), 7, 1, -1)
        cv2.polylines(self.bare, [np.int32([(511, 75), (510, 84), (507, 89), (501, 93)])], False, 1, 2)
        cv2.circle(self.bare, (505, 62), 5, 1, -1)
        self.assertEqual(self.read(), [])

    def test_tenutos_above_upstems(self):
        for head in self.heads:
            head['stems'] = [dict(direction='up', end=76)]
        # Three handwritten strokes have different widths. One touches the end of the stem.
        cv2.rectangle(self.bare, (95, 59), (114, 62), 1, -1)
        cv2.rectangle(self.bare, (211, 72), (232, 78), 1, -1)
        cv2.rectangle(self.bare, (328, 57), (357, 63), 1, -1)
        cv2.rectangle(self.bare, (454, 56), (469, 60), 1, -1)
        row = dict(x0=430, x1=500, top=53, bottom=71)
        layers = dict(bare=self.bare, words=[row])
        marks = detect(layers, [self.staff], self.heads)
        self.assertCountEqual([(m['mark'], m['target_x']) for m in marks],
                              [('tenuto', 100), ('tenuto', 220), ('tenuto', 340)])
        self.bare[:80, :130] = 0
        self.assertEqual(detect(layers, [self.staff], self.heads), [])

    def test_thick_tenutos_above_chords(self):
        heads = []
        for x in (100, 220, 340, 460):
            heads.append(dict(cx=x, cy=130, staff=0, stems=[dict(end=78, direction='up')]))
            heads.append(dict(cx=x, cy=160, staff=0, stems=[dict(end=210, direction='down')]))
        heads[0]['stems'][0]['end'] = 40
        for x in (100, 220, 340, 460):
            cv2.rectangle(self.bare, (x - 12, 56), (x + 12, 63), 1, -1)
        row = dict(x0=420, x1=490, top=54, bottom=70)
        marks = detect(dict(bare=self.bare, words=[row]), [self.staff], heads)
        self.assertCountEqual([(m['mark'], m['target_x']) for m in marks],
                              [('tenuto', 100), ('tenuto', 220), ('tenuto', 340)])
        self.assertFalse(detect(dict(bare=self.bare), [self.staff], heads[::2]))

    def test_sparse_hyphens_and_lyric_overline(self):
        for x in (100, 220, 340):
            cv2.rectangle(self.bare, (x - 8, 224), (x + 8, 227), 1, -1)
        cv2.rectangle(self.bare, (450, 224), (470, 227), 1, -1)
        cv2.ellipse(self.bare, (460, 242), (8, 8), 0, 0, 360, 1, 3)
        words = [dict(x0=80, x1=365, top=210, bottom=243, few=True)]
        self.assertEqual(detect(dict(bare=self.bare, words=words), [self.staff], self.heads), [])

    def test_staff_and_ledger_fragments(self):
        cv2.rectangle(self.bare, (90, 99), (110, 100), 1, -1)
        cv2.rectangle(self.bare, (204, 198), (236, 201), 1, -1)
        cv2.rectangle(self.bare, (325, 227), (355, 228), 1, -1)
        self.assertEqual(self.read(), [])

    def test_ledger_line_between_a_high_note_and_the_staff(self):
        self.bare[:, 60:140] = 0
        self.heads[0]['cy'] = 40
        cv2.ellipse(self.bare, (100, 40), (12, 9), -20, 0, 360, 1, -1)
        cv2.rectangle(self.bare, (83, 59), (117, 61), 1, -1)
        self.assertEqual(self.read(), [])

    def test_hollow_note_with_a_flat_edge_at_the_staff_line(self):
        self.heads.append(dict(cx=100, cy=90, staff=0, stems=[], hollow=True))
        cv2.ellipse(self.bare, (100, 90), (12, 9), -20, 0, 360, 1, -1)
        cv2.ellipse(self.bare, (100, 90), (6, 5), -20, 0, 360, 0, -1)
        cv2.rectangle(self.bare, (90, 98), (110, 99), 1, -1)
        self.assertEqual(self.read(), [])

    def test_whole_note_with_a_staff_line(self):
        self.bare[:, 60:140] = 0
        self.heads.append(dict(cx=100, cy=90, staff=0, stems=[]))
        cv2.ellipse(self.bare, (100, 90), (17, 10), 0, 0, 360, 1, -1)
        cv2.ellipse(self.bare, (100, 90), (4, 7), 0, 0, 360, 0, -1)
        cv2.line(self.bare, (83, 90), (117, 90), 1, 2)
        self.assertEqual(self.read(), [])

    def test_macron_above_a_narrow_letter(self):
        cv2.rectangle(self.bare, (208, 224), (231, 227), 1, -1)
        cv2.ellipse(self.bare, (220, 242), (6, 8), 0, 0, 360, 1, 3)
        self.assertEqual(self.read(), [])

    def test_cue_tenuto(self):
        self.bare[:, 60:140] = 0
        cv2.ellipse(self.bare, (100, 130), (5, 4), -20, 0, 360, 1, -1)
        cv2.rectangle(self.bare, (95, 145), (104, 145), 1, -1)
        cv2.rectangle(self.bare, (215, 145), (224, 145), 1, -1)
        self.assertEqual(self.read(), [(100, 'tenuto')])

    def test_tenuto_touching_a_slur(self):
        cv2.rectangle(self.bare, (210, 109), (230, 110), 1, -1)
        cv2.polylines(self.bare, [np.int32([(223, 111), (235, 116), (248, 118), (262, 119)])], False, 1, 1)
        self.assertEqual(self.read(), [(220, 'tenuto')])

    def test_tenuto_touching_the_other_voice(self):
        self.bare[:, 60:140] = 0
        self.heads.append(dict(cx=100, cy=90, staff=0, stems=[]))
        cv2.ellipse(self.bare, (100, 130), (12, 9), -20, 0, 360, 1, -1)
        cv2.ellipse(self.bare, (100, 90), (11, 9), -20, 0, 360, 1, -1)
        cv2.rectangle(self.bare, (90, 98), (110, 99), 1, -1)
        self.assertEqual(self.read(), [(100, 'tenuto')])

    def test_wide_tenuto_and_ledger_line(self):
        cv2.rectangle(self.bare, (202, 109), (238, 113), 1, -1)
        cv2.rectangle(self.bare, (322, 198), (358, 202), 1, -1)
        self.assertEqual(self.read(), [(220, 'tenuto')])

    def test_caesura_above_an_upward_ledger_stem(self):
        staff = dict(self.staff, rows=[180, 200, 220, 240, 260])
        first = dict(staff=0, cx=220, cy=160, stems=[dict(direction='up', x=231, end=110)])
        second = dict(staff=0, cx=300, cy=160, stems=[dict(direction='up', x=311, end=110)])
        ink = np.zeros_like(self.bare)
        for x in (280, 292):
            cv2.line(ink, (x, 102), (x + 19, 62), 1, 2)

        def read(last):
            marks = detect(dict(bare=ink), [staff], [first, last])
            return [(m['mark'], m['target_x']) for m in marks]

        self.assertEqual(read(second), [('caesura', 220)])
        self.assertEqual(read(dict(second, stems=[])), [])
        self.assertEqual(read(dict(second, cx=360)), [])
        ink.fill(0)
        cv2.line(ink, (280, 102), (299, 62), 1, 2)
        self.assertEqual(read(second), [])

    def test_caesura_above_a_false_head(self):
        self.heads.append(dict(cx=625, cy=110, staff=0, stems=[]))
        for x in (619, 631):
            cv2.line(self.bare, (x, 119), (x + 19, 79), 1, 2)
        self.assertEqual(self.read(), [(580, 'caesura')])

    def test_wide_caesura_at_the_last_barline(self):
        cv2.line(self.bare, (804, 93), (834, 54), 1, 4)
        self.assertEqual(self.read(), [])
        cv2.line(self.bare, (819, 93), (849, 54), 1, 4)
        self.assertEqual(self.read(), [(700, 'caesura')])
        self.bare = self.bare[:, :850]
        self.assertEqual(self.read(), [(700, 'caesura')])

    def test_sloped_natural_is_not_a_caesura(self):
        cv2.line(self.bare, (625, 107), (638, 79), 1, 2)
        cv2.line(self.bare, (631, 119), (645, 91), 1, 2)
        for x, y in ((632, 92), (626, 105)):
            cv2.line(self.bare, (x, y), (x + 12, y), 1, 1)
        self.assertEqual(self.read(), [])

    def test_thin_caesura_with_narrow_spacing(self):
        for x in range(600, 605):
            with self.subTest(x=x):
                self.bare[:100, 590:660] = 0
                cv2.line(self.bare, (x, 94), (x + 24, 54), 1, 2)
                self.assertEqual(self.read(), [])
                cv2.line(self.bare, (x + 10, 94), (x + 34, 54), 1, 2)
                self.assertEqual(self.read(), [(580, 'caesura')])

    def test_caesura_after_the_clef_belongs_to_the_preceding_system(self):
        from bench.audit_markings import check_exports, check_split
        from scorereader import markings

        opening = dict(self.staff, number=0, system=0)
        continuation = dict(self.staff, rows=[320, 340, 360, 380, 400], number=0, system=1)
        bare = np.zeros((500, 860), np.uint8)
        second = dict(cx=220, cy=350, staff=1, stems=[])
        heads = [self.heads[-1], second]

        def pauses(staff):
            found = detect(dict(bare=bare), [opening, staff], heads)
            return [m for m in found if m['mark'] == 'caesura']

        cv2.line(bare, (134, 315), (158, 275), 1, 2)
        self.assertEqual(pauses(continuation), [])
        cv2.line(bare, (144, 315), (168, 275), 1, 2)
        self.assertEqual(pauses(dict(continuation, number=1, system=0)), [])
        cue, = pauses(continuation)
        bars = [dict(notes=[dict(x=x, onset=0, length=2, voice=1, step='D', midi=62, alter=0, octave=4)],
                     clef='G', key=0, system=i) for i, x in enumerate((700, 220))]
        mark, = markings.attach([opening, continuation], {0: bars[:1], 1: bars[1:]}, [cue])
        self.assertEqual((mark['staff'], mark['bar'], mark['onset'], mark['placement']), (0, 0, 0, 'above'))
        self.assertEqual(check_exports([bars], {}), {})
        self.assertEqual(check_split([bars], {}), {})

    def test_caesura_angles(self):
        for x in (375, 384):
            cv2.line(self.bare, (x, 117), (x + 10, 79), 1, 2)
        for x in (610, 625):
            cv2.line(self.bare, (x, 117), (x + 30, 79), 1, 3)
        self.assertEqual(self.read(), [(340, 'caesura'), (580, 'caesura')])

    def test_lyric_dot_above_a_displaced_letter(self):
        for x in (100, 220):
            cv2.ellipse(self.bare, (x, 215), (4, 4), 0, 0, 360, 1, -1)
        cv2.line(self.bare, (105, 235), (105, 260), 1, 4)
        row = dict(x0=50, x1=500, top=233, bottom=262)
        marks = detect(dict(bare=self.bare, words=[row]), [self.staff], self.heads)
        self.assertEqual([(m['mark'], m['target_x']) for m in marks], [('staccato', 220)])

    def test_dot_beside_the_stem(self):
        cv2.circle(self.bare, (100, 159), 3, 1, -1)
        cv2.circle(self.bare, (220, 107), 3, 1, -1)
        self.assertEqual(self.read(), [(220, 'staccato')])

    def test_small_speck_above_a_half_note(self):
        for x, head in zip((100, 220), self.heads):
            head.update(cy=140, hollow=True, stems=[dict(end=84, direction='up')])
            self.bare[:, x - 20:x + 20] = 0
            cv2.ellipse(self.bare, (x, 140), (11, 8), -20, 0, 360, 1, 2)
            cv2.line(self.bare, (x + 10, 140), (x + 10, 84), 1, 2)
            y = 69 if x == 100 else 161
            cv2.rectangle(self.bare, (x - 2, y - 1), (x + 2, y + 1), 1, -1)
            cv2.rectangle(self.bare, (x - 1, y - 2), (x + 1, y + 2), 1, -1)
        marks = detect(dict(bare=self.bare), [self.staff], self.heads)
        self.assertEqual([(m['mark'], m['target_x']) for m in marks], [('staccato', 220)])

    def test_no_staccato_in_lyrics(self):
        cv2.circle(self.bare, (340, 209), 4, 1, -1)
        cv2.line(self.bare, (340, 217), (340, 237), 1, 3)
        self.assertEqual(self.read(), [])

    def test_timing_and_export(self):
        from bench.audit_markings import check_exports
        from bench.test_abc_roundtrip import _note
        from scorereader.markings import attach

        self.draw_marks()
        symbols = detect({'bare': self.bare}, [self.staff], self.heads)
        notes = [_note(i, 1, 1, 'C', 5, x=h['cx']) for i, h in enumerate(self.heads)]
        bar = dict(notes=notes, clef='G', key=0)
        records = attach([self.staff], {0: [bar]}, symbols)
        expected = ['staccato', 'accent', 'tenuto', 'breath-mark', 'caesura']
        self.assertEqual([(r['onset'], r['mark']) for r in records], list(enumerate(expected)))
        self.assertEqual(check_exports([[bar]], {}), {})

    def test_no_tenuto_on_an_unmarked_chord(self):
        for x in (100, 220, 340, 460):
            self.heads.append(dict(cx=x, cy=90, staff=0, stems=[]))
            cv2.ellipse(self.bare, (x, 90), (12, 9), -20, 0, 360, 1, -1)
        self.assertEqual(self.read(), [])

    def test_slur_fragment_at_a_staff_line(self):
        for h in self.heads:
            h.update(cy=180, stems=[dict(end=117)])
        self.bare[:] = 0
        cv2.ellipse(self.bare, (100, 102), (3, 3), 0, 0, 360, 1, -1)
        cv2.ellipse(self.bare, (220, 110), (3, 3), 0, 0, 360, 1, -1)
        marks = detect({'bare': self.bare}, [self.staff], self.heads)
        self.assertEqual([(m['mark'], m['target_x']) for m in marks], [('staccato', 220)])

    def test_separate_lyrics_from_sparse_rows_of_marks(self):
        cv2.rectangle(self.bare, (209, 70), (231, 72), 1, -1)
        cv2.circle(self.bare, (505, 65), 7, 1, -1)
        cv2.polylines(self.bare, [np.int32([(511, 65), (510, 74), (507, 79), (501, 83)])], False, 1, 2)
        row = dict(x0=60, x1=580, top=55, bottom=86)
        self.heads[1]['stems'] = [dict(end=60, direction='up')]
        for few, expected in [(True, ['breath-mark', 'tenuto']), (False, [])]:
            layers = dict(bare=self.bare, words=[dict(row, few=few)])
            marks = detect(layers, [self.staff], self.heads)
            self.assertCountEqual([m['mark'] for m in marks], expected)

    def test_dot_beside_a_stroke(self):
        for x in (100, 220, 340):
            cv2.circle(self.bare, (x, 110), 3, 1, -1)
        cv2.line(self.bare, (110, 102), (110, 116), 1, 2)
        cv2.line(self.bare, (220, 81), (220, 101), 1, 3)
        self.assertEqual(self.read(), [(340, 'staccato')])

    def test_dot_inside_a_low_inverted_fermata(self):
        cv2.ellipse(self.bare, (340, 215), (3, 3), 0, 0, 360, 1, -1)
        cv2.ellipse(self.bare, (340, 224), (10, 8), 0, 0, 180, 1, 2)
        self.assertEqual(self.read(), [])

    def test_dot_on_the_end_of_a_broken_stem(self):
        for x, y, head in zip((100, 220, 340), (173, 175, 205), self.heads):
            self.bare[:, x - 30:x + 30] = 0
            head['stems'] = [dict(direction='down', x=x - 6, end=154 if x == 100 else 185)]
            cv2.ellipse(self.bare, (x, 130), (10, 8), -20, 0, 360, 1, -1)
            cv2.rectangle(self.bare, (x - 2, y - 1), (x + 2, y + 1), 1, -1)
            cv2.rectangle(self.bare, (x - 1, y - 2), (x + 1, y + 2), 1, -1)
        marks = detect({'bare': self.bare}, [self.staff], self.heads)
        self.assertEqual([(m['mark'], m['target_x']) for m in marks], [('staccato', 340)])

    def test_slur_tip_on_a_staff_line(self):
        for x, y, head in zip((100, 220), (104, 110), self.heads):
            self.bare[:, x - 30:x + 30] = 0
            head.update(cy=160, stems=[dict(direction='up', x=x + 10, end=120)])
            cv2.ellipse(self.bare, (x, y), (3, 4), 0, 0, 360, 1, -1)
        marks = detect({'bare': self.bare}, [self.staff], self.heads)
        self.assertEqual([(m['mark'], m['target_x']) for m in marks], [('staccato', 220)])

    def test_dot_above_a_short_upstem(self):
        for x, tip, y, head in zip((100, 220, 340), (84, 84, 63), (76, 70, 55), self.heads):
            self.bare[:, x - 30:x + 30] = 0
            head['stems'] = [dict(direction='up', x=x + 10, end=tip)]
            cv2.ellipse(self.bare, (x, 130), (10, 8), -20, 0, 360, 1, -1)
            cv2.line(self.bare, (x + 10, tip), (x + 10, 130), 1, 2)
            cv2.ellipse(self.bare, (x, y), (3, 3), 0, 0, 360, 1, -1)
        marks = detect({'bare': self.bare}, [self.staff], self.heads)
        self.assertCountEqual([(m['mark'], m['target_x']) for m in marks],
                              [('staccato', 220), ('staccato', 340)])

    def test_no_staccato_inside_a_small_inverted_fermata(self):
        cv2.circle(self.bare, (340, 207), 4, 1, -1)
        cv2.ellipse(self.bare, (340, 207), (12, 11), 0, 0, 180, 1, 2)
        self.assertEqual(self.read(), [])

    def test_no_tenuto_at_the_peak_of_a_slur(self):
        cv2.rectangle(self.bare, (202, 109), (238, 110), 1, -1)
        self.assertEqual(self.read(), [])

    def test_no_staccato_in_a_notehead(self):
        self.heads.append(dict(cx=460, cy=110, staff=0, stems=[]))
        cv2.circle(self.bare, (460, 110), 4, 1, -1)
        self.assertEqual(self.read(), [])

    def test_breath_mark_between_separate_strokes(self):
        cv2.circle(self.bare, (505, 65), 7, 1, -1)
        cv2.polylines(self.bare, [np.int32([(511, 65), (510, 74), (507, 79), (501, 83)])], False, 1, 2)
        cv2.line(self.bare, (497, 44), (513, 44), 1, 1)
        cv2.line(self.bare, (477, 59), (477, 75), 1, 2)
        cv2.line(self.bare, (533, 59), (533, 75), 1, 2)
        self.assertEqual(self.read(), [(460, 'breath-mark')])

    def test_no_breath_mark_inside_a_tall_fermata(self):
        cv2.circle(self.bare, (505, 65), 7, 1, -1)
        cv2.polylines(self.bare, [np.int32([(511, 65), (510, 74), (507, 79), (501, 83)])], False, 1, 2)
        cv2.ellipse(self.bare, (505, 75), (26, 40), 0, 180, 360, 1, 2)
        self.assertEqual(self.read(), [])

    def test_staccato_dot_touches_the_top_of_a_high_note(self):
        for y in (100, 90, 80):
            with self.subTest(y=y):
                head = dict(staff=0, cx=220, cy=y, stems=[dict(direction='down', x=208, end=y + 70)])
                ink = np.zeros_like(self.bare)
                cv2.ellipse(ink, (220, y), (12, 12), 0, 0, 360, 1, -1)
                ink[y:y + 70, 207:210] = 1
                self.assertEqual(detect(dict(bare=ink), [self.staff], [head]), [])
                cv2.ellipse(ink, (220, y - 17), (4, 5), 0, 0, 360, 1, -1)
                mark, = detect(dict(bare=ink), [self.staff], [head])
                self.assertEqual((mark['mark'], mark['target_x']), ('staccato', 220))
                row = dict(x0=210, x1=240, top=y - 24, bottom=y - 10)
                self.assertEqual(detect(dict(bare=ink, words=[row]), [self.staff], [head]), [])
                # A uniform stroke above a note has no separate dot.
                ink[y - 22:y - 7, 216:225] = 1
                self.assertEqual(detect(dict(bare=ink), [self.staff], [head]), [])

    def test_articulations_above_a_short_ledger_stem(self):
        for name in ('staccato', 'tenuto'):
            with self.subTest(mark=name):
                head = dict(staff=0, cx=220, cy=80, stems=[dict(direction='up', x=231, end=30)])
                ink = np.zeros_like(self.bare)
                if name == 'staccato':
                    cv2.circle(ink, (231, 23), 4, 1, -1)
                else:
                    ink[22:24, 206:234] = 1
                self.assertEqual(detect(dict(bare=ink), [self.staff], [head]), [])
                ink[30:80, 230:233] = 1
                mark, = detect(dict(bare=ink), [self.staff], [head])
                self.assertEqual((mark['mark'], mark['target_x']), (name, 220))
                # A short broken stroke can leave an ink spot near the tip.
                ink[41:48, 230:233] = 0
                self.assertEqual(detect(dict(bare=ink), [self.staff], [head]), [])

    def test_single_dot_over_an_upstem(self):
        # The stem search can include a separate dot in the length of the stem.
        for tip in (72, 85):
            with self.subTest(tip=tip):
                head = dict(staff=0, cx=220, cy=155, stems=[dict(direction='up', x=231, end=tip)])
                ink = np.zeros_like(self.bare)
                cv2.circle(ink, (231, 76), 4, 1, -1)
                cv2.rectangle(ink, (230, 85), (232, 155), 1, -1)
                mark, = detect(dict(bare=ink), [self.staff], [head])
                self.assertEqual((mark['mark'], mark['target_x']), ('staccato', 220))
                row = dict(x0=207, x1=280, top=64, bottom=81)
                self.assertEqual(detect(dict(bare=ink, words=[row]), [self.staff], [head]), [])

    def test_separate_dot_needs_a_visible_stem(self):
        head = dict(staff=0, cx=220, cy=155, stems=[dict(direction='up', x=231, end=72)])
        for offset in (0, 8):
            ink = np.zeros_like(self.bare)
            cv2.circle(ink, (231, 76), 4, 1, -1)
            if offset:
                cv2.rectangle(ink, (230 + offset, 85), (232 + offset, 155), 1, -1)
            self.assertEqual(detect(dict(bare=ink), [self.staff], [head]), [])

    def test_wide_tenuto_above_a_separate_upstem(self):
        for width, height in ((28, 2), (36, 4)):
            with self.subTest(width=width):
                head = dict(staff=0, cx=220, cy=165, stems=[dict(direction='up', x=231, end=95)])
                ink = np.zeros_like(self.bare)
                x = 220 - width // 2
                ink[85:85 + height, x:x + width] = 1
                self.assertEqual(detect(dict(bare=ink), [self.staff], [head]), [])
                cv2.rectangle(ink, (230, 95), (232, 165), 1, -1)
                mark, = detect(dict(bare=ink), [self.staff], [head])
                self.assertEqual((mark['mark'], mark['target_x']), ('tenuto', 220))

    def test_mark_above_a_low_quarter_note(self):
        for y, cy, tip in ((200, 110, 130), (190, 110, 106), (180, 90, 110)):
            with self.subTest(y=y):
                head = dict(staff=0, cx=220, cy=y, stems=[dict(direction='up', x=231, end=tip)])
                ink = np.zeros_like(self.bare)
                cv2.circle(ink, (231, cy), 4, 1, -1)
                ink[y - 70:y, 230:233] = 1
                mark, = detect(dict(bare=ink), [self.staff], [head])
                self.assertEqual((mark['mark'], mark['target_x']), ('staccato', 220))
                ink[:y - 70] = 0
                ink[cy - 1:cy + 1, 206:234] = 1
                if cy < self.staff['rows'][0]:
                    mark, = detect(dict(bare=ink), [self.staff], [head])
                    self.assertEqual((mark['mark'], mark['target_x']), ('tenuto', 220))

    def test_tenuto_over_the_top_two_lines_and_the_first_ledger(self):
        for y, cy in ((120, 90), (100, 83), (80, 63)):
            with self.subTest(y=y):
                head = dict(staff=0, cx=220, cy=y, stems=[dict(direction='down', x=209, end=y + 70)])
                ink = np.zeros_like(self.bare)
                ink[cy - 1:cy + 1, 206:234] = 1
                mark, = detect(dict(bare=ink), [self.staff], [head])
                self.assertEqual((mark['mark'], mark['target_x']), ('tenuto', 220))
                ledger = np.roll(ink, y - 20 - cy, axis=0)
                self.assertEqual(detect(dict(bare=ledger), [self.staff], [head]), [])

    def test_wide_tenuto_inside_the_staff(self):
        for cy, y in ((150, 130), (160, 130), (200, 170)):
            for w, h in ((28, 2), (37, 5)):
                with self.subTest(note=cy, width=w):
                    head = dict(staff=0, cx=220, cy=cy, stems=[dict(direction='down', x=209, end=cy + 50)])
                    ink = np.zeros_like(self.bare)
                    left = 220 - w // 2
                    ink[y - h // 2:y - h // 2 + h, left:left + w] = 1
                    if h == 5:
                        # The ends of a handwritten stroke can taper.
                        ink[y - 2, left:left + 24] = 0
                        ink[y + 2, left + 13:left + w] = 0
                    mark, = detect(dict(bare=ink), [self.staff], [head])
                    self.assertEqual((mark['mark'], mark['target_x']), ('tenuto', 220))

    def test_thin_horizontal_fragments_near_a_low_note(self):
        head = dict(staff=0, cx=220, cy=190, stems=[dict(direction='down', x=209, end=240)])
        ink = np.zeros_like(self.bare)
        ink[169:171, 206:234] = 1
        for dx, dy in ((0, -10), (8, 0)):
            self.assertEqual(detect(dict(bare=np.roll(ink, (dy, dx), (0, 1))), [self.staff], [head]), [])
        for heads in ([dict(head, stems=[])], [dict(head, cy=140)], [head, dict(head, cy=155)]):
            self.assertEqual(detect(dict(bare=ink), [self.staff], heads), [])

    def test_tenuto_above_a_note_in_the_top_space(self):
        head = dict(staff=0, cx=220, cy=110, stems=[dict(direction='down', x=209, end=180)])
        for width, height in ((28, 2), (36, 5)):
            with self.subTest(width=width):
                ink = np.zeros_like(self.bare)
                x = 220 - width // 2
                y = 90 - height // 2
                ink[y:y + height, x:x + width] = 1
                mark, = detect(dict(bare=ink), [self.staff], [head])
                self.assertEqual((mark['mark'], mark['target_x']), ('tenuto', 220))
                for other in (dict(head, cx=225), dict(head, stems=[]), dict(head, cy=130)):
                    self.assertEqual(detect(dict(bare=ink), [self.staff], [other]), [])
                chord = [head, dict(head, cy=82)]
                self.assertEqual(detect(dict(bare=ink), [self.staff], chord), [])
                ledger = np.roll(ink, -10, axis=0)
                self.assertEqual(detect(dict(bare=ledger), [self.staff], [head]), [])

    def test_repeated_staccato_dots_beyond_the_stems(self):
        for x in (90, 210, 330):
            cv2.ellipse(self.bare, (x, 232), (3, 3), 0, 0, 360, 1, -1)
        cv2.ellipse(self.bare, (690, 232), (3, 3), 0, 0, 360, 1, -1)
        layer = dict(bare=self.bare, words=[dict(x0=260, x1=740, top=220, bottom=260)])
        marks = detect(layer, [self.staff], self.heads)
        self.assertCountEqual([(m['mark'], m['target_x']) for m in marks],
                              [('staccato', 100), ('staccato', 220), ('staccato', 340)])

    def test_no_marks_without_heads(self):
        self.assertEqual(detect({}, [self.staff], []), [])


if __name__ == '__main__':
    unittest.main()
