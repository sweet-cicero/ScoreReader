"""Check diatonic and soft chromatic sections in image scores."""

import unittest

import cv2
import numpy as np

from scorereader import byz_scan


class VouSectionTest(unittest.TestCase):
    rows = [dict(y0=y - 20, yc=y, lyr_y1=y + 60) for y in (100, 200, 420, 520, 740)]

    @staticmethod
    def notes(row, pitches, scale='diatonic_ni'):
        seq = []
        for dia in pitches:
            step, alt, octave, midi = byz_scan._dia_to_pitch(dia, byz_scan.SCALES[scale][1])
            seq.append(dict(row=row, dia=dia, scale=scale, step=step, alter=alt, octave=octave,
                            midi=midi, bar_before=False, length=1))
        return seq

    def test_vou_root_checks_the_shape_and_both_dots(self):
        diatonic = np.full((120, 32), 255, np.uint8)
        cv2.ellipse(diatonic, (16, 36), (5, 11), 0, 0, 360, 0, 2)
        cv2.line(diatonic, (0, 61), (31, 86), 0, 3)
        cv2.line(diatonic, (26, 61), (5, 86), 0, 3)
        chromatic = np.full((120, 48), 255, np.uint8)
        cv2.ellipse(chromatic, (24, 36), (5, 11), 0, 0, 360, 0, 2)
        chromatic[50:69, :3] = 0
        chromatic[66:69, :] = 0
        chromatic[52:56, 18:22] = 0
        for factor in (1, 2):
            def root(page):
                image = cv2.resize(page, None, fx=factor, fy=factor, interpolation=cv2.INTER_NEAREST)
                return byz_scan._vou_root(image, dict(yc=36 * factor), 0, image.shape[1])

            self.assertEqual(root(diatonic), 'diatonic_ni')
            solid = diatonic.copy()
            solid[60:88, :] = 0
            self.assertIsNone(root(solid))
            self.assertIsNone(root(chromatic))
            both = chromatic.copy()
            both[52:56, 28:32] = 0
            self.assertEqual(root(both), 'soft_chromatic')

    def test_change_after_heading_preserves_first_section(self):
        notes = self.notes(0, [33, 34, 33], 'soft_chromatic') + self.notes(2, [35, 34, 33], 'soft_chromatic')
        roots = {0: 'soft_chromatic', 1: 'soft_chromatic', 2: 'diatonic_ni', 3: 'diatonic_ni'}
        heading = [dict(top=300, bottom=325, text='Mode 4')]
        state = byz_scan._vou_sections(notes, roots, self.rows, heading, 100, 'Tone 2', 'soft_chromatic', 32)
        self.assertEqual(state, ('Tone 4', 'diatonic_ni', 30))
        self.assertEqual([n['midi'] for n in notes], [68, 71, 68, 72, 70, 69])
        self.assertEqual([n['alter'] for n in notes], [-1, 0, -1, 0, -1, 0])
        self.assertTrue(all(n['length'] == 1 for n in notes))

    def test_unheaded_page_needs_two_cadences_and_a_falling_step(self):
        roots = {0: 'diatonic_ni', 1: 'diatonic_ni'}
        for mode, signs, alter in [('Byzantine (Di)', roots, -1), ('Tone 4', roots, -1),
                                    ('Tone 8', roots, 0), ('Tone 4', {0: 'diatonic_ni'}, 0)]:
            notes = self.notes(0, [33, 34, 35, 34, 33, 34, 33, 34, 33])
            notes[-1]['bar_before'] = True
            byz_scan._vou_sections(notes, signs, self.rows, [], 100, mode, 'diatonic_ni', 30)
            self.assertEqual([n['alter'] for n in notes], [0, 0, 0, alter, 0, alter, 0, 0, 0])

    def test_new_chromatic_section_ends_the_diatonic_rule(self):
        notes = self.notes(0, [33, 34, 33]) + self.notes(4, [33, 34, 33])
        roots = {0: 'diatonic_ni', 1: 'diatonic_ni', 4: 'soft_chromatic'}
        heading = [dict(top=610, bottom=630, text='Responses')]
        state = byz_scan._vou_sections(notes, roots, self.rows, heading, 100, 'Tone 4', 'diatonic_ni', 30)
        self.assertEqual(state[1], 'soft_chromatic')
        self.assertEqual([n['midi'] for n in notes], [69, 70, 69, 68, 71, 68])

    def test_other_modes_and_explicit_accidentals_keep_their_reading(self):
        roots = {0: 'diatonic_ni', 1: 'diatonic_ni', 2: 'diatonic_ni', 3: 'diatonic_ni'}
        for text in ('Mode 4 from Di', 'Tone 1', 'Tone 4 soft chromatic'):
            notes = self.notes(0, [33, 34, 33]) + self.notes(2, [33, 34, 33])
            notes[1]['_explicit_pitch_mod'] = True
            heading = [dict(top=300, bottom=325, text=text)]
            byz_scan._vou_sections(notes, roots, self.rows, heading, 100, 'Tone 4', 'diatonic_ni', 30)
            self.assertTrue(all(n['alter'] == 0 for n in notes))
