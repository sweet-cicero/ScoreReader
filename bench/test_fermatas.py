"""Check printed and hand-drawn fermatas on scanned staves."""
import unittest

import cv2
import numpy as np

from scorereader.fermatas import fermatas


class FermataTest(unittest.TestCase):
    def test_a_melody_and_a_drone_end_together_under_one_dome(self):
        from scorereader.markings import scan_holds

        staff = dict(system=0, rows=[80, 100, 120, 140, 160])
        hold = dict(x=212, top=40, bottom=67, dome=True)
        for onset in (1, 2):
            melody = dict(x=199, voice=1, length=2, onset=onset)
            drone = dict(x=213, voice=2, length=4, onset=0, fermata=True)
            bars = {0: [dict(notes=[melody, drone])]}
            mark, = scan_holds([staff], bars, [hold], {0: [hold]})
            self.assertEqual((mark['voice'], mark['onset']), (1, 2) if onset == 2 else (2, 0))

    def test_dot_touches_the_arch_above_and_below_a_staff(self):
        ink = np.zeros((255, 420), np.uint8)
        staff = dict(x0=5, x1=410, rows=[80, 100, 120, 140, 160])
        for x in (100, 230):
            cv2.ellipse(ink, (x, 78), (18, 19), 0, 180, 360, 1, 5)
        cv2.line(ink, (100, 61), (100, 72), 1, 5)
        ink[161:201] = ink[40:80][::-1]
        layers = dict(bare=ink, space=20, staves=[staff])
        holds = fermatas(layers)
        self.assertEqual(sorted((round(h['x']), h['dome']) for h in holds), [(100, False), (100, True)])
        for mark in holds:
            left, top, right, bottom = mark['dot']
            self.assertTrue(left < 100 < right and mark['top'] < top < bottom < mark['bottom'])

    def test_separate_dot_and_two_short_arms(self):
        ink = np.zeros((300, 220), np.uint8)
        staff = dict(x0=0, x1=210, rows=[98, 124, 150, 176, 202])
        cv2.ellipse(ink, (100, 66), (16, 15), 0, 180, 245, 1, 5)
        cv2.ellipse(ink, (100, 66), (16, 15), 0, 295, 360, 1, 5)
        layers = dict(staves=[staff], bare=ink, space=26)
        self.assertEqual(fermatas(layers), [])
        cv2.circle(ink, (100, 61), 4, 1, -1)
        ink[215:260] = ink[40:85][::-1]
        holds = fermatas(layers)
        self.assertEqual([(h['dome'], h['dot']) for h in holds],
                         [(True, [96, 57, 104, 65]), (False, [96, 234, 104, 242])])
        ink[:, 109:] = 0
        self.assertEqual(fermatas(layers), [])

    def test_dot_touches_one_arm_of_a_broken_arch(self):
        ink = np.zeros((310, 220), np.uint8)
        staff = dict(x0=0, x1=210, rows=[135, 161, 187, 213, 239])
        cv2.ellipse(ink, (100, 97), (17, 14), 0, 180, 243, 1, 4)
        cv2.ellipse(ink, (100, 97), (17, 14), 0, 289, 360, 1, 4)
        cv2.circle(ink, (97, 91), 5, 1, -1)
        cv2.line(ink, (94, 91), (89, 91), 1, 4)
        layers = dict(staves=[staff], bare=ink, space=26)
        hold, = fermatas(layers)
        self.assertTrue(hold['dome'])
        self.assertAlmostEqual(hold['x'], 100, delta=1)
        ink[:, 104:] = 0
        self.assertFalse(fermatas(layers))

    def test_staff_line_through_a_fermata_requires_parallel_holds(self):
        ink = np.zeros((570, 350), np.uint8)
        staves = [dict(system=0, x0=10, x1=340, rows=list(range(y, y + 81, 20))) for y in (90, 260, 410)]
        cv2.ellipse(ink, (200, 90), (16, 14), 0, 180, 360, 1, 4)
        ink[88:92, 182:219] = 1
        cv2.circle(ink, (200, 92), 4, 1, -1)
        layers = dict(bare=ink, space=20, staves=staves)
        self.assertFalse(fermatas(layers))
        for y in (249, 399):
            cv2.ellipse(ink, (200, y), (18, 18), 0, 180, 360, 1, 3)
            cv2.circle(ink, (200, y - 5), 4, 1, -1)
        self.assertEqual(len(fermatas(layers)), 3)

    def test_handwritten_cup_with_one_short_arm(self):
        ink = np.zeros((264, 410), np.uint8)
        staff = dict(x0=0, x1=410, rows=[45, 65, 85, 105, 125])
        cv2.ellipse(ink, (120, 150), (18, 17), 0, 0, 180, 1, 5)
        ink[:156, :110] = 0
        cv2.circle(ink, (120, 150), 4, 1, -1)
        layers = dict(space=20, bare=ink, staves=[staff])
        self.assertEqual([h['dome'] for h in fermatas(layers)], [False])
        cv2.circle(ink, (120, 150), 4, 0, -1)
        self.assertEqual(fermatas(layers), [])

    def test_separate_a_note_and_cup_from_a_gray_highlight(self):
        from scorereader.layers import read_layers

        grey = np.full((500, 450), 255, np.uint8)
        grey[25:448, 289:322] = 40
        lines = [list(range(y, y + 81, 20)) for y in (80, 300)]
        for staff in lines:
            for y in staff:
                grey[y-2:y+3, 20:430] = 0
        cv2.ellipse(grey, (305, 330), (13, 9), 0, 0, 360, 0, 5)
        cv2.ellipse(grey, (305, 403), (20, 16), 0, 0, 180, 0, 4)
        cv2.circle(grey, (305, 402), 4, 0, -1)
        places = [dict(top=0, bottom=500, lines=lines, x=[(20, 430)] * 2)]
        ink = read_layers(grey, places)['ink']
        self.assertEqual(ink[330, 305], 0)
        self.assertEqual(ink[330, 292], 1)
        self.assertEqual(ink[402, 305], 1)
        self.assertEqual(ink[411, 305], 0)
        self.assertEqual(ink[419, 305], 1)
        # A black barline must keep its full width.
        grey[:, 289:322] = 0
        self.assertEqual(read_layers(grey, places)['ink'][330, 305], 1)

    def test_tall_pencil_dome_on_a_hand_copy(self):
        grey = np.full((290, 430), 255, np.uint8)
        staff = dict(x0=0, x1=410, rows=[130, 150, 170, 190, 210])
        cv2.ellipse(grey, (90, 100), (23, 20), 0, 180, 360, 0, 4)
        cv2.ellipse(grey, (90, 98), (3, 6), 0, 0, 360, 0, -1)
        cv2.ellipse(grey, (300, 116), (12, 30), 0, 180, 360, 185, 2)
        cv2.ellipse(grey, (300, 102), (3, 5), 0, 0, 360, 0, -1)
        layers = dict(space=20, staves=[staff], bare=grey < 128, grey=grey)
        self.assertEqual(len(fermatas(layers)), 2)
        cv2.ellipse(grey, (300, 102), (3, 5), 0, 0, 360, 255, -1)
        self.assertEqual(len(fermatas(layers)), 1)

    def test_dark_stripe_hides_a_cup_in_the_staff_mask(self):
        grey = np.full((290, 430), 255, np.uint8)
        staff = dict(x0=0, x1=410, rows=[130, 150, 170, 190, 210])
        cv2.ellipse(grey, (90, 100), (23, 20), 0, 180, 360, 0, 4)
        cv2.circle(grey, (90, 98), 4, 0, -1)
        grey[115:270, 279:321] = 34
        cv2.ellipse(grey, (300, 230), (19, 17), 0, 0, 180, 0, 4)
        cv2.circle(grey, (300, 231), 4, 0, -1)
        bare = grey < 128
        bare[215:, 258:343] = False
        layers = dict(space=20, staves=[staff], bare=bare, grey=grey)
        self.assertEqual([h['dome'] for h in fermatas(layers)], [True, False])
        cv2.circle(grey, (300, 231), 4, 34, -1)
        self.assertEqual([h['dome'] for h in fermatas(layers)], [True])

    def test_rounding_at_the_width_of_a_fermata_dot(self):
        ink = np.zeros((200, 220), np.uint8)
        cv2.ellipse(ink, (110, 86), (19, 36), 0, 180, 360, 1, 5)
        staff = dict(x0=5, x1=210, rows=[96, 116, 136, 156, 176])
        layers = dict(bare=ink, space=20, staves=[staff])
        cv2.ellipse(ink, (110, 81), (5, 3), 0, 0, 360, 1, -1)
        hold, = fermatas(layers)
        self.assertEqual(hold['dot'], [105, 78, 115, 84])
        cv2.ellipse(ink, (110, 81), (7, 3), 0, 0, 360, 1, -1)
        self.assertEqual(fermatas(layers), [])

    def test_narrow_handwritten_dome_above_staff(self):
        ink = np.zeros((250, 410), np.uint8)
        cv2.ellipse(ink, (210, 100), (12, 20), 0, 180, 360, 1, 4)
        cv2.circle(ink, (210, 95), 4, 1, -1)
        staff = dict(x0=5, x1=405, rows=[110, 130, 150, 170, 190])
        layers = dict(bare=ink, space=20, staves=[staff])
        self.assertEqual(len(fermatas(layers)), 1)
        staff['rows'] = [145, 165, 185, 205, 225]
        self.assertEqual(fermatas(layers), [])

    def test_parallel_dome_over_a_broken_cup(self):
        ink = np.zeros((365, 250), np.uint8)
        staves = [dict(x0=5, x1=245, system=0, rows=list(range(y, y + 81, 20))) for y in (70, 220)]
        cv2.ellipse(ink, (120, 56), (22, 20), 0, 180, 360, 1, 4)
        cv2.circle(ink, (120, 54), 4, 1, -1)
        cv2.circle(ink, (120, 332), 4, 1, -1)
        for x in (103, 137):
            cv2.rectangle(ink, (x - 2, 329), (x + 2, 340), 1, -1)
        layers = dict(bare=ink, space=20, staves=staves)
        self.assertEqual([h['dome'] for h in fermatas(layers)], [True, False])
        ink[329:341, 135:140] = 0
        self.assertEqual([h['dome'] for h in fermatas(layers)], [True])

    def test_second_ending_line_touches_a_single_dome(self):
        staff = dict(x0=10, x1=410, rows=[100, 120, 140, 160, 180])
        ink = np.zeros((230, 420), np.uint8)
        cv2.line(ink, (100, 72), (300, 72), 1, 3)
        cv2.ellipse(ink, (200, 86), (15, 12), 0, 180, 360, 1, 3)
        layers = dict(space=20, bare=ink, staves=[staff])
        self.assertEqual(fermatas(layers), [])
        cv2.circle(ink, (200, 85), 4, 1, -1)
        hold, = fermatas(layers)
        self.assertTrue(hold['dome'])
        self.assertAlmostEqual(hold['x'], 200, delta=1)
        self.assertGreater(hold['top'], 72)

    def test_broken_dome_has_an_aligned_cup(self):
        staves = [dict(x0=10, x1=410, rows=[y + 20 * i for i in range(5)], top=10, bottom=370)
                  for y in (85, 240)]
        ink = np.zeros((390, 420), np.uint8)
        cv2.ellipse(ink, (180, 70), (13, 12), 0, 180, 360, 1, 4)
        ink[:68, 176:184] = 0
        cv2.circle(ink, (180, 70), 4, 1, -1)
        layers = dict(space=20, bare=ink, staves=staves)
        self.assertEqual(fermatas(layers), [])
        cv2.ellipse(ink, (169, 340), (23, 17), 0, 0, 180, 1, 4)
        cv2.circle(ink, (169, 341), 4, 1, -1)
        self.assertEqual(sorted(h['dome'] for h in fermatas(layers)), [False, True])
        ink[:82, 184:210] = 0
        self.assertEqual([h['dome'] for h in fermatas(layers)], [False])

    def test_dome_touches_a_horizontal_line(self):
        ink = np.zeros((250, 415), np.uint8)
        staff = dict(x0=10, x1=400, rows=[110, 130, 150, 170, 190])
        for x in (90, 305):
            cv2.ellipse(ink, (x, 78), (24, 21), 0, 180, 360, 1, 5)
            cv2.circle(ink, (x, 75), 4, 1, -1)
        cv2.line(ink, (235, 57), (400, 57), 1, 5)
        layers = dict(bare=ink, space=20, staves=[staff])
        self.assertEqual(len(fermatas(layers)), 2)
        cv2.circle(ink, (305, 75), 4, 0, -1)
        self.assertEqual(len(fermatas(layers)), 1)

    def test_handwritten_hold_in_the_first_staff_space(self):
        ink = np.zeros((250, 410), np.uint8)
        staff = dict(x0=5, x1=405, rows=[110, 130, 150, 170, 190])
        for y in (129, 169):
            cv2.ellipse(ink, (110, y), (13, 11), 0, 180, 360, 1, 3)
            cv2.ellipse(ink, (110, y - 3), (2, 4), 0, 0, 360, 1, -1)
        hold, = fermatas(dict(bare=ink, space=20, staves=[staff]))
        self.assertTrue(hold['dome'])
        self.assertLess(hold['bottom'], 135)

    def test_notehead_inside_staff_does_not_form_a_cup(self):
        ink = np.zeros((250, 410), np.uint8)
        cv2.ellipse(ink, (90, 77), (24, 21), 0, 180, 360, 1, 4)
        cv2.circle(ink, (90, 75), 4, 1, -1)
        cv2.ellipse(ink, (300, 178), (14, 11), 0, 0, 180, 1, 4)
        cv2.circle(ink, (300, 175), 3, 1, -1)
        staff = dict(x0=5, x1=405, rows=[110, 130, 150, 170, 190])
        layers = dict(bare=ink, space=20, staves=[staff])
        self.assertEqual([h['dome'] for h in fermatas(layers)], [True])

    def test_handwritten_dome_just_before_a_system_cut(self):
        ink = np.zeros((360, 280), np.uint8)
        cv2.ellipse(ink, (100, 139), (29, 22), 0, 180, 360, 1, 4)
        cv2.ellipse(ink, (100, 143), (5, 8), 0, 0, 360, 1, -1)
        staves = [dict(x0=10, x1=260, top=0, bottom=156, rows=[20, 40, 60, 80, 100]),
                  dict(x0=10, x1=260, top=230, bottom=350, rows=[250, 270, 290, 310, 330])]
        layers = dict(bare=ink, space=20, staves=staves)
        self.assertEqual(len(fermatas(layers)), 1)
        staves.pop()
        self.assertEqual(fermatas(layers), [])

    def test_overlap_stops_one_pixel_before_a_system_cut(self):
        ink = np.zeros((360, 280), np.uint8)
        cv2.ellipse(ink, (100, 152), (26, 20), 0, 180, 360, 1, 4)
        ink[230:236] = ink[150:156]
        cv2.circle(ink, (100, 240), 4, 1, -1)
        staves = [dict(x0=10, x1=260, top=0, bottom=156, rows=[20, 40, 60, 80, 100]),
                  dict(x0=10, x1=260, top=230, bottom=350, rows=[250, 270, 290, 310, 330])]
        layers = dict(bare=ink, space=20, staves=staves)
        self.assertEqual(len(fermatas(layers)), 1)
        # The dot at the cut cannot serve as a template for a complete fermata.
        ink[230:246, 160:240] = ink[230:246, 60:140]
        self.assertEqual(len(fermatas(layers)), 1)
        ink[230:236, 113:] = 0
        self.assertEqual(fermatas(layers), [])

    def test_dome_crossed_by_a_slur_on_a_parallel_staff(self):
        ink = np.zeros((340, 360), np.uint8)
        staves = [dict(x0=0, x1=360, rows=list(range(top, top + 81, 20))) for top in (76, 236)]
        for y in (60, 220):
            cv2.ellipse(ink, (180, y), (24, 21), 0, 180, 360, 1, 5)
            cv2.circle(ink, (180, y - 3), 4, 1, -1)
        cv2.line(ink, (45, 161), (165, 207), 1, 2)
        layers = dict(space=20, staves=staves, bare=ink)
        self.assertEqual(len(fermatas(layers)), 2)
        cv2.circle(ink, (180, 217), 4, 0, -1)
        self.assertEqual(len(fermatas(layers)), 1)

    def test_short_arc_without_another_fermata_on_the_page(self):
        staff = dict(x0=0, x1=350, rows=[100, 120, 140, 160, 180])
        for dome in (True, False):
            with self.subTest(dome=dome):
                ink = np.zeros((260, 350), np.uint8)
                cv2.ellipse(ink, (100, 82), (15, 11), 0, 180, 360, 1, 3)
                cv2.circle(ink, (100, 82), 3, 1, -1)
                if not dome:
                    ink = ink[::-1].copy()
                    staff = dict(staff, rows=[79, 99, 119, 139, 159])
                hold, = fermatas(dict(space=20, bare=ink, staves=[staff]))
                self.assertEqual(hold['dome'], dome)
                self.assertAlmostEqual(hold['x'], 100, delta=1)

    def test_small_speck_beyond_a_shallow_slur(self):
        staff = dict(x0=0, x1=350, rows=[100, 120, 140, 160, 180])
        ink = np.zeros((260, 350), np.uint8)
        cv2.ellipse(ink, (100, 70), (22, 12), 0, 180, 360, 1, 3)
        ink[76:80, 97:101] = 1
        self.assertEqual(fermatas(dict(space=20, bare=ink, staves=[staff])), [])

    def test_shallow_dome_on_a_hand_copy(self):
        ink = np.zeros((230, 360), np.uint8)
        staff = dict(x0=0, x1=360, rows=[100, 120, 140, 160, 180])
        for x, h in [(75, 20), (240, 11)]:
            cv2.ellipse(ink, (x, 73), (19, h), 0, 180, 360, 1, 3)
            cv2.circle(ink, (x, 76), 3, 1, -1)
        layers = dict(space=20, staves=[staff], bare=ink)
        self.assertEqual(len(fermatas(layers)), 2)
        cv2.circle(ink, (240, 76), 3, 0, -1)
        cv2.circle(ink, (253, 76), 3, 1, -1)
        self.assertEqual(len(fermatas(layers)), 1)

    def test_highlight_across_a_dome(self):
        grey = np.full((240, 360), 255, np.uint8)
        staff = dict(x0=0, x1=360, rows=[110, 130, 150, 170, 190])
        grey[24:112, 210:259] = 100
        for x in (80, 235):
            cv2.ellipse(grey, (x, 78), (20, 17), 0, 180, 360, 0, 4)
            cv2.circle(grey, (x, 78), 4, 0, -1)

        def read():
            return fermatas(dict(space=20, staves=[staff], bare=grey < 128, grey=grey))

        self.assertEqual(len(read()), 2)
        cv2.circle(grey, (235, 78), 4, 100, -1)
        self.assertEqual(len(read()), 1)

    def test_faint_dome_above_an_inverted_fermata(self):
        grey = np.full((265, 360), 255, np.uint8)
        staff = dict(x0=0, x1=360, rows=[105, 125, 145, 165, 185])
        cv2.ellipse(grey, (80, 68), (20, 22), 0, 180, 360, 156, 4)
        cv2.circle(grey, (80, 68), 4, 0, -1)
        cv2.ellipse(grey, (80, 208), (24, 20), 0, 0, 180, 0, 4)
        cv2.circle(grey, (80, 208), 4, 0, -1)

        def read():
            return fermatas(dict(space=20, staves=[staff], bare=grey < 128, grey=grey))

        self.assertEqual(len(read()), 2)
        cv2.circle(grey, (80, 68), 4, 255, -1)
        self.assertEqual(len(read()), 1)

    def test_single_pencil_dome_needs_a_centered_dot(self):
        grey = np.full((210, 240), 255, np.uint8)
        staff = dict(x0=0, x1=240, rows=[100, 120, 140, 160, 180])
        cv2.ellipse(grey, (80, 80), (21, 29), 0, 180, 360, 198, 2)
        cv2.circle(grey, (90, 72), 4, 0, -1)

        def read():
            return fermatas(dict(space=20, staves=[staff], bare=grey < 128, grey=grey))

        self.assertEqual(read(), [])
        cv2.circle(grey, (90, 72), 4, 255, -1)
        cv2.circle(grey, (80, 72), 4, 0, -1)
        hold, = read()
        self.assertTrue(hold['dome'])
        self.assertAlmostEqual(hold['x'], 80, delta=1)
        grey[:60, :] = 255
        self.assertEqual(read(), [])

    def test_pencil_dome_with_a_break_across_the_top(self):
        grey = np.full((210, 240), 255, np.uint8)
        staff = dict(x0=0, x1=240, rows=[100, 120, 140, 160, 180])
        cv2.ellipse(grey, (80, 69), (25, 19), 0, 180, 360, 224, 2)
        grey[:62, 78:83] = 255
        cv2.circle(grey, (80, 73), 6, 60, -1)

        def read():
            return fermatas(dict(space=20, staves=[staff], bare=grey < 128, grey=grey))

        hold, = read()
        self.assertAlmostEqual(hold['x'], 80, delta=1)
        grey[:62, 72:89] = 255
        self.assertEqual(read(), [])

    def test_dot_with_a_thin_extension_across_the_top_line(self):
        ink = np.zeros((180, 200), np.uint8)
        cv2.ellipse(ink, (100, 66), (26, 20), 0, 180, 360, 1, 4)
        cv2.ellipse(ink, (100, 66), (3, 4), 0, 0, 360, 1, -1)
        ink[68:80, 99:102] = 1
        staff = dict(x0=0, x1=200, rows=[77, 97, 117, 137, 157])
        layers = dict(space=20, bare=ink, staves=[staff])
        hold, = fermatas(layers)
        self.assertAlmostEqual(hold['x'], 100, delta=1)
        ink[62:80, 97:104] = 1
        self.assertEqual(fermatas(layers), [])

    def test_tall_dot_under_hand_drawn_dome(self):
        ink = np.zeros((180, 200), np.uint8)
        cv2.ellipse(ink, (100, 70), (28, 31), 0, 180, 360, 1, 4)
        cv2.ellipse(ink, (100, 66), (4, 8), 0, 0, 360, 1, -1)
        staff = dict(x0=0, x1=200, rows=[84, 104, 124, 144, 164])
        layers = dict(space=20, bare=ink, staves=[staff])
        hold, = fermatas(layers)
        self.assertTrue(hold['dome'])
        self.assertAlmostEqual(hold['x'], 100, delta=1)
        self.assertEqual(fermatas(dict(layers, staves=[])), [])
        staff['rows'] = [30, 50, 70, 90, 110]
        self.assertEqual(fermatas(layers), [])

    def test_arc_without_a_centered_dot(self):
        ink = np.zeros((180, 200), np.uint8)
        cv2.ellipse(ink, (100, 70), (28, 31), 0, 180, 360, 1, 4)
        staff = dict(x0=0, x1=200, rows=[84, 104, 124, 144, 164])
        layers = dict(space=20, bare=ink, staves=[staff])
        self.assertEqual(fermatas(layers), [])
        cv2.ellipse(ink, (115, 66), (4, 8), 0, 0, 360, 1, -1)
        self.assertEqual(fermatas(layers), [])

    def test_displaced_whole_notes_in_unison_share_an_inverted_hold(self):
        from scorereader.markings import scan_holds

        staff = dict(system=0, rows=[80, 100, 120, 140, 160])
        hold = dict(x=100, top=168, bottom=184, dome=False)
        for pitch in (55, 57):
            top = dict(x=100, voice=1, midi=57, length=4, onset=0, fermata=True)
            low = dict(x=129, voice=2, midi=pitch, length=4, onset=0)
            bars = {0: [dict(notes=[top, low])]}
            mark, = scan_holds([staff], bars, [hold], {0: [hold]})
            self.assertEqual(mark['voice'], 2 if pitch == 57 else 1)
            self.assertEqual(bool(low.get('fermata_inverted')), pitch == 57)

    def test_one_sign_in_the_score_and_one_hold_in_each_part(self):
        from bench.audit_markings import check_exports, check_split
        from bench.test_abc_roundtrip import _note
        from scorereader.abc_export import to_abc
        from scorereader.markings import scan_holds, separate_shared_holds, update_notes
        from scorereader.music import explode_voices, musicxml

        staff = dict(system=0, rows=[80, 100, 120, 140, 160])
        dome = dict(x=100, top=50, bottom=65, dome=True)
        cup = dict(x=100, top=168, bottom=184, dome=False)
        for holds in ([cup], [dome], [dome, cup]):
            with self.subTest(holds=holds):
                notes = [_note(0, 4, 1, 'G', 3, x=100, fermata=True),
                         _note(0, 4, 2, 'G', 3, x=110, fermata=True)]
                bars = {0: [dict(key=0, clef='F', notes=notes)]}
                marks = scan_holds([staff], bars, holds, {0: holds})
                separate_shared_holds(bars, marks)
                parts = [bars[0]]
                report = [{}, {}]
                update_notes(list(zip(notes, report)))
                self.assertEqual(sum(bool(n.get('shared_fermata')) for n in report), 2 - len(holds))
                self.assertEqual(check_exports(parts, {}), {})
                self.assertEqual(check_split(parts, {}), {})
                split, _ = explode_voices(parts)
                self.assertEqual(len(split), 2)
                self.assertTrue(all(part[0]['notes'][0].get('fermata') for part in split))
                for score, count in [(parts, len(holds)), (split, 2)]:
                    xml = musicxml(score)
                    abc = to_abc(score)
                    self.assertEqual(xml.count('<fermata'), count)
                    self.assertEqual(abc.count('fermata!'), count)
                    self.assertEqual(xml.count('<fermata type="inverted"'), int(cup in holds))
                    self.assertEqual(abc.count('!invertedfermata!'), int(cup in holds))

    def test_release_after_adjacent_heads(self):
        from scorereader.markings import scan_holds, update_notes

        staff = dict(system=0, rows=[100, 110, 120, 130, 140])
        notes = [dict(voice=1, x=51, onset=0, length=1, fermata=True),
                 dict(voice=1, x=82, onset=1, length=1),
                 dict(voice=2, x=60, onset=0, length=2, fermata=True)]
        report = dict(fermata=True)
        hold = dict(x=60, top=150, bottom=165, dome=False)
        marks = scan_holds([staff], {0: [dict(notes=notes)]}, [hold], {0: [hold]})
        self.assertEqual([(m['voice'], m['onset']) for m in marks], [(2, 0)])
        self.assertEqual([n.get('fermata') for n in notes], [False, True, True])
        update_notes([(notes[0], report)])
        self.assertFalse(report['fermata'])

    def test_shared_final_chord(self):
        from scorereader.markings import scan_holds

        staves = [dict(system=0, rows=[top + j * 10 for j in range(5)]) for top in (100, 230)]
        notes = [dict(voice=1, x=51, onset=2, length=2), dict(voice=2, x=60, onset=2, length=2, fermata=True)]
        bass = dict(voice=1, x=56, onset=2, length=2)
        bars = {0: [dict(notes=notes)], 1: [dict(notes=[bass])]}
        hold = dict(x=60, top=73, bottom=90, dome=True)
        marks = scan_holds(staves, bars, [hold], {0: [hold]})
        self.assertTrue(all(n['fermata'] for n in [*notes, bass]))
        self.assertEqual([(m['staff'], m['voice']) for m in marks], [(0, 1)])

    def test_unique_hold_before_a_rest(self):
        from scorereader.markings import scan_holds

        staves = [dict(system=0, rows=[top + j * 10 for j in range(5)]) for top in (100, 230)]
        note = dict(voice=1, x=60, onset=2, length=2, fermata=True)
        bass = dict(voice=1, x=60, onset=2, length=2)
        rest = dict(voice=1, x=120, onset=4, length=1)
        bars = {0: [dict(notes=[note])], 1: [dict(notes=[bass], rests=[rest])]}
        hold = dict(x=60, top=73, bottom=90, dome=True)
        scan_holds(staves, bars, [hold], {0: [hold]})
        self.assertNotIn('fermata', bass)

    def test_ledger_fragment_inside_a_final_chord(self):
        from scorereader.symbols import ledger_fragment

        up = dict(direction='up', x=108)
        down = dict(direction='down', x=89)
        inner = dict(staff=0, cx=100, place=-4, y0=60, y1=80, hole=0.3, stems=[up])
        outer = dict(staff=0, cx=101, place=-7, y0=90, y1=110, hole=0.6, stems=[down])
        line = dict(staff=0, cx=100, place=-6, y0=85, y1=94, x0=90, x1=110,
                    hole=0, hollow=True, stems=[up])
        self.assertTrue(ledger_fragment(line, [inner, line, outer], 20))
        self.assertFalse(ledger_fragment(line, [line, outer], 20))
        self.assertFalse(ledger_fragment(line, [inner, line], 20))
        for change in (dict(hole=0.25), dict(cx=118), dict(y1=104), dict(place=-5)):
            self.assertFalse(ledger_fragment(dict(line, **change), [inner, outer], 20))
