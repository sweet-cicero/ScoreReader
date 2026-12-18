"""Check that the clean image retains marks near system boundaries."""
import unittest

import numpy as np

from scorereader.page import _join_mark, _join_word, _split_at_stems, clean_page


def _staff(image, top, right=720, left=60):
    lines = []
    for y in range(top, top + 81, 20):
        image[y:y + 2, left:right] = 0
        lines.append([(left, y), (right, y)])
    return dict(left=left, right=right, space=20, lines=lines)


class MarkingMarginsTest(unittest.TestCase):
    def setUp(self):
        self.grey = np.full((600, 800), 255, np.uint8)

    def test_preserve_both_section_numbers_before_the_first_staff(self):
        staff = _staff(self.grey, 300)
        for top in (70, 175):
            self.grey[top:top + 90, 50:140] = 0
            self.grey[top + 2:top + 88, 52:138] = 255
            self.grey[top + 25:top + 60, 170:480:15] = 0
        _, (place,) = clean_page(self.grey, [staff], [[0]])
        self.assertGreater(place['lines'][0][0] - place['top'], 230)

    def test_metronome_above_a_blank_band(self):
        staff = _staff(self.grey, 300)
        self.grey[135:190, 108:110] = 0
        self.grey[176:190, 90:110] = 0
        _, (without_equals,) = clean_page(self.grey, [staff], [[0]])
        self.assertLess(without_equals['lines'][0][0] - without_equals['top'], 110)
        self.grey[174:176, 120:140] = 0
        self.grey[180:182, 120:140] = 0
        result, (place,) = clean_page(self.grey, [staff], [[0]])
        col = place['x'][0][0] + 30
        row = round(place['lines'][0][0])
        np.testing.assert_array_equal(result[row - 165:row - 110, col:col + 50], self.grey[135:190, 90:140])

    def test_tempo_word_left_of_an_indented_staff(self):
        staff = _staff(self.grey, 400, left=250)
        self.grey[160:215, 318:320] = 0
        self.grey[201:215, 300:320] = 0
        self.grey[199:201, 330:350] = 0
        self.grey[205:207, 330:350] = 0
        self.grey[180:205, 110:242:12] = 0
        self.grey[370:400, 110:135] = 0
        result, (place,) = clean_page(self.grey, [staff], [[0]])
        col = place['x'][0][0] - 140
        row = round(place['lines'][0][0])
        np.testing.assert_array_equal(result[row - 240:row - 185, col:col + 240], self.grey[160:215, 110:350])
        self.assertTrue(result[row - 30:row, col:col + 25].all())

    def test_faint_equals_sign_above_the_first_staff(self):
        staff = _staff(self.grey, 300)
        self.grey[135:190, 108:110] = 0
        self.grey[176:190, 90:110] = 0
        self.grey[174:176, 120:140] = 160
        self.grey[180:182, 120:140] = 160
        result, (place,) = clean_page(self.grey, [staff], [[0]])
        col = place['x'][0][0] + 30
        row = round(place['lines'][0][0])
        np.testing.assert_array_equal(result[row - 165:row - 110, col:col + 50], self.grey[135:190, 90:140])

    def test_pencil_direction_above_the_title(self):
        staff = _staff(self.grey, 420)
        self.grey[220:370, 530:538] = 0
        self.grey[155:175, 190:205] = 0
        for y in range(50):
            x = 184 - y // 3
            self.grey[166 + y, x:x + 3] = 0
        _, (plain,) = clean_page(self.grey, [staff], [[0]])
        self.assertLess(plain['lines'][0][0] - plain['top'], 200)
        self.grey[159:178, 110:158:21] = 0
        self.grey[159:178, 111:159:21] = 0
        self.grey[159:178, 112:160:21] = 0
        result, (place,) = clean_page(self.grey, [staff], [[0]])
        row = round(place['lines'][0][0])
        col = place['x'][0][0] + 50
        np.testing.assert_array_equal(result[row - 265:row - 204, col:col + 95], self.grey[155:216, 110:205])

    def test_mark_above_the_next_staff(self):
        staves = [_staff(self.grey, 80), _staff(self.grey, 300)]
        # A mark above the second staff crosses every row in the lower half of the gap.
        self.grey[216:292, 360:368] = 0
        result, (first, second) = clean_page(self.grey, staves, [[0], [1]])
        col = second['x'][0][0] + 300
        row = round(second['lines'][0][0])
        self.assertFalse(result[row - 84:row - 8, col:col + 8].any())
        self.assertTrue(result[round(first['lines'][0][-1]) + 2:first['bottom'], col:col + 8].all())

    def test_word_on_the_cut_between_curved_staves(self):
        upper = np.full((100, 180), 255, np.uint8)
        lower = np.full((120, 160), 255, np.uint8)
        upper[50:80, 130:155] = 0
        for x in range(30, 110, 16):
            upper[79:95, x:x + 13] = 0
        upper[88:95, 110:116] = 0
        original = upper.copy()
        _, moved = _join_word(upper, lower, -10, 100, 28, 20)
        self.assertEqual(moved, 0)
        lower[:3] = upper[92:95, 10:170]
        result, moved = _join_word(upper, lower, -10, 100, 28, 20)
        self.assertGreater(moved, 0)
        np.testing.assert_array_equal(result[1:moved + 3, 20:106], original[79:95, 30:116])
        self.assertTrue(upper[:, 30:116].all())
        np.testing.assert_array_equal(upper[:, 130:155], original[:, 130:155])

    def test_faint_line_between_pencil_strokes(self):
        staves = [_staff(self.grey, 80), _staff(self.grey, 300)]
        self.grey[158:206, 395:398] = 0
        self.grey[221:270, 360:363] = 210
        self.grey[220:234, 360:385] = 0
        self.grey[252:256, 360:382] = 0
        result, (first, second) = clean_page(self.grey, staves, [[0], [1]])
        col = second['x'][0][0] + 300
        row = round(second['lines'][0][0])
        np.testing.assert_array_equal(result[row - 80:row - 30, col:col + 25], self.grey[220:270, 360:385])
        self.assertTrue(result[second['top']:row, col + 35:col + 38].all())
        self.assertTrue(result[round(first['lines'][0][-1]) + 2:first['bottom'], col:col + 25].all())

    def test_dot_above_a_direction(self):
        staves = [_staff(self.grey, 80), _staff(self.grey, 300)]
        self.grey[220:225, 360:364] = 0
        self.grey[230:292, 360:372] = 0
        result, (first, second) = clean_page(self.grey, staves, [[0], [1]])
        col = second['x'][0][0] + 300
        row = round(second['lines'][0][0])
        self.assertFalse(result[row - 80:row - 75, col:col + 4].any())
        self.assertTrue(result[round(first['lines'][0][-1]) + 2:first['bottom'], col:col + 4].all())

    def test_keep_lyrics_under_the_first_staff(self):
        staves = [_staff(self.grey, 80), _staff(self.grey, 300)]
        self.grey[185:220, 360:368] = 0
        self.grey[220:225, 360:364] = 0
        self.grey[230:292, 360:372] = 0
        result, (first, second) = clean_page(self.grey, staves, [[0], [1]])
        col = first['x'][0][0] + 300
        row = round(first['lines'][0][-1])
        self.assertFalse(result[row + 25:row + 60, col:col + 8].any())
        self.assertGreaterEqual(first['bottom'], row + 65)
        self.assertLess(second['lines'][0][0] - second['top'], 80)

    def test_high_direction_and_thin_stem(self):
        staves = [_staff(self.grey, 80), _staff(self.grey, 300)]
        self.grey[211:225, 360:364] = 0
        self.grey[230:292, 360:372] = 0
        result, (_, second) = clean_page(self.grey, staves, [[0], [1]])
        col = second['x'][0][0] + 300
        row = round(second['lines'][0][0])
        self.assertFalse(result[row - 89:row - 75, col:col + 4].any())
        # A stem between the sampled columns must stay with the first staff.
        self.grey[158:215, 301] = 0
        result, (first, _) = clean_page(self.grey, staves, [[0], [1]])
        row = round(first['lines'][0][-1])
        self.assertFalse(result[row:row + 55, first['x'][0][0] + 241].any())

    def test_direction_beside_a_short_cue(self):
        staves = [_staff(self.grey, 80, 220), _staff(self.grey, 200)]
        self.grey[168:178, 500:575] = 0
        result, (_, second) = clean_page(self.grey, staves, [[0], [1]])
        col = second['x'][0][0]
        row = round(second['lines'][0][0])
        self.assertFalse(result[row - 32:row - 22, col + 440:col + 515].any())
        # The wider margin must not copy the lower lines of the cue onto the next staff.
        self.assertTrue(result[second['top']:row, col:col + 160].all())

    def test_move_the_mark_but_keep_the_stem_with_the_upper_staff(self):
        previous = np.full((180, 240), 255, np.uint8)
        strip = np.full_like(previous, 255)
        previous[70:112, 50:52] = 0
        previous[128:, 130:170] = 0
        strip[:20, 130:170] = 0
        result, moved = _split_at_stems(previous, strip, 130, 30, 20)
        self.assertEqual(len(result), len(strip) + moved)
        self.assertFalse(previous[70:112, 50:52].any())
        self.assertTrue(previous[:, 130:170].all())
        self.assertTrue(result[:, 50:52].all())
        self.assertFalse(result[moved - 46:moved + 20, 130:170].any())

    def test_join_handwritten_letter_across_different_margins(self):
        previous = np.full((160, 240), 255, np.uint8)
        strip = np.full_like(previous, 255)
        previous[80:, 50:54] = 0
        previous[110:, 134:138] = 0
        previous[110:114, 134:158] = 0
        previous[143:147, 125:146] = 0
        strip[:21, 150:154] = 0
        # A different horizontal position indicates a separate stroke.
        _, moved = _join_mark(previous, strip, 0, 120, 80, 20)
        self.assertEqual(moved, 0)
        result, moved = _join_mark(previous, strip, 16, 120, 80, 20)
        self.assertGreater(moved, 0)
        self.assertFalse(result[moved - 44:moved + 21, 150:154].any())
        self.assertFalse(previous[80:, 50:54].any())
        self.assertTrue(previous[:, 125:158].all())

    def test_direction_across_the_right_edge_of_the_previous_strip(self):
        staves = [_staff(self.grey, 80, 500), _staff(self.grey, 240, 500), _staff(self.grey, 400)]
        for x in range(510, 610, 21):
            self.grey[343:371, x:x + 15] = 0
        result, (first, second) = clean_page(self.grey, staves, [[0, 1], [2]])
        col = second['x'][0][0] + 450
        row = round(second['lines'][0][0])
        np.testing.assert_array_equal(result[row - 57:row - 29, col:col + 110], self.grey[343:371, 510:620])
        self.assertTrue(result[first['top']:first['bottom'], col:col + 110].all())

    def test_curved_breath_mark_beyond_the_barline(self):
        staves = [_staff(self.grey, 160, 600), _staff(self.grey, 380, 620)]
        # The lower staff shifts the cut through the curve. A note below the curve belongs to the margin.
        for x in (648, 668):
            with self.subTest(x=x):
                image = self.grey.copy()
                for dy in range(40):
                    col = x + round(23 * np.sin(dy * np.pi / 50))
                    image[124 + dy, col:col + (8 if dy < 10 else 4)] = 72
                image[176:206, 666:672] = 72
                result, (place,) = clean_page(image, staves, [[0, 1]])
                row = round(place['lines'][0][0])
                end = place['x'][0][1]
                np.testing.assert_array_equal(result[row - 36:row + 4, end + 48:end + 100],
                                              image[124:164, 648:700])
                self.assertTrue((result[row + 16:row + 46, end + 66:end + 72] == 255).all())

    def test_straight_stroke_above_the_staff_does_not_extend_the_margin(self):
        staff = _staff(self.grey, 200, 600)
        for dy in range(40):
            col = 650 + dy // 2
            self.grey[160 + dy, col:col + 6] = 75
        result, (place,) = clean_page(self.grey, [staff], [[0]])
        self.assertTrue((result[:, place['x'][0][1] + 50:] == 255).all())

    def test_hairpin_beyond_the_barline(self):
        staff = _staff(self.grey, 200, 600)
        for x in range(500, 700):
            opening = (x - 500) // 12
            self.grey[155 - opening:157 - opening, x] = 0
            self.grey[155 + opening:157 + opening, x] = 0
        result, (place,) = clean_page(self.grey, [staff], [[0]])
        col = place['x'][0][1]
        row = round(place['lines'][0][0])
        np.testing.assert_array_equal(result[row - 65:row - 25, col:col + 100], self.grey[135:175, 600:700])

    def test_repeat_direction_between_the_staves_after_the_barline(self):
        staves = [_staff(self.grey, 100, 460), _staff(self.grey, 340, 460)]
        for x in range(476, 742, 22):
            self.grey[230:257, x:x + 14] = 0
        result, (place,) = clean_page(self.grey, staves, [[0, 1]])
        col = place['x'][0][1]
        row = round(place['lines'][0][0])
        np.testing.assert_array_equal(result[row + 130:row + 157, col:col + 300], self.grey[230:257, 460:760])

    def test_repeat_direction_below_one_short_staff(self):
        staff = _staff(self.grey, 100, 460)
        for x in range(402, 730, 22):
            self.grey[288:312, x:x + 14] = 0
        result, (place,) = clean_page(self.grey, [staff], [[0]])
        col = place['x'][0][1]
        row = round(place['lines'][0][0])
        np.testing.assert_array_equal(result[row + 188:row + 212, col:col + 280], self.grey[288:312, 460:740])

    def test_punctuation_below_the_final_staff(self):
        staves = [_staff(self.grey, 100, 280), _staff(self.grey, 340, 280)]
        for x in range(265, 660, 22):
            self.grey[450:477, x:x + 14] = 0
        for x in (665, 678, 691):
            self.grey[473:477, x:x + 4] = 0
        self.grey[450:460, 706:710] = 0
        result, (place,) = clean_page(self.grey, staves, [[0, 1]])
        col = place['x'][1][1]
        row = round(place['lines'][1][-1])
        np.testing.assert_array_equal(result[row + 30:row + 57, col:col + 440], self.grey[450:477, 280:720])

    def test_scattered_margin_marks_do_not_extend_the_strip(self):
        staves = [_staff(self.grey, 100, 460), _staff(self.grey, 340, 460)]
        for index, x in enumerate(range(472, 632, 20)):
            y = 196 + 15 * index
            self.grey[y:y + 12, x:x + 10] = 0
        result, (place,) = clean_page(self.grey, staves, [[0, 1]])
        col = place['x'][0][1]
        self.assertTrue(result[:, col + 50:].all())

    def test_period_after_a_bold_word_below_one_staff(self):
        staff = _staff(self.grey, 150, 400)
        self.grey[278:304, 394:439] = 0
        self.grey[296:304, 447:455] = 0
        self.grey[296:304, 475:483] = 0
        result, (place,) = clean_page(self.grey, [staff], [[0]])
        col = place['x'][0][1]
        row = round(place['lines'][0][-1])
        self.assertFalse(result[row + 66:row + 74, col + 47:col + 55].any())
        self.assertTrue(result[:, col + 75:].all())

    def test_mark_after_the_final_barline(self):
        staff = _staff(self.grey, 200)
        self.grey[185:225, 746:751] = 0
        self.grey[202:206, 737:758] = 0
        result, (place,) = clean_page(self.grey, [staff], [[0]])
        col = place['x'][0][1]
        row = round(place['lines'][0][0])
        self.assertFalse(result[row - 15:row + 25, col + 26:col + 31].any())
        self.assertFalse(result[row + 2:row + 6, col + 17:col + 38].any())


if __name__ == '__main__':
    unittest.main()
