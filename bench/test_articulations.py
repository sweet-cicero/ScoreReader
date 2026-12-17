"""Check scan articulations against controlled shapes and common false positives."""
import unittest

import cv2
import numpy as np

from scorereader.articulations import detect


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

    def test_shifted_accent(self):
        cv2.polylines(self.bare, [np.int32([(292, 70), (322, 80), (292, 90)])], False, 1, 2)
        self.assertEqual(self.read(), [(340, 'accent')])

    def test_no_accent_on_a_slur_or_a_hairpin(self):
        cv2.ellipse(self.bare, (225, 63), (86, 20), 0, 0, 180, 1, 2)
        cv2.polylines(self.bare, [np.int32([(475, 43), (595, 73), (475, 103)])], False, 1, 2)
        self.assertEqual(self.read(), [])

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

    def test_caesura_above_a_false_head(self):
        self.heads.append(dict(cx=625, cy=110, staff=0, stems=[]))
        for x in (619, 631):
            cv2.line(self.bare, (x, 119), (x + 19, 79), 1, 2)
        self.assertEqual(self.read(), [(580, 'caesura')])

    def test_caesura_angles(self):
        for x in (375, 384):
            cv2.line(self.bare, (x, 117), (x + 10, 79), 1, 2)
        for x in (610, 625):
            cv2.line(self.bare, (x, 117), (x + 30, 79), 1, 3)
        self.assertEqual(self.read(), [(340, 'caesura'), (580, 'caesura')])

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

    def test_no_marks_without_heads(self):
        self.assertEqual(detect({}, [self.staff], []), [])


if __name__ == '__main__':
    unittest.main()
