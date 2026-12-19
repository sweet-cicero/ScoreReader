"""Check repeats with wings and dots at the staff edges."""
import unittest
from xml.etree import ElementTree

import cv2
import numpy as np

from bench.audit_markings import check_exports, check_split
from scorereader.abc_export import to_abc
from scorereader.music import musicxml
from scorereader.repeats import _single_staff_hits, read_repeats


class PartialSystemTest(unittest.TestCase):
    def test_bass_entry_after_a_repeated_solo(self):
        from scorereader.hymn import align_systems

        solo = dict(notes=[], rests=[dict(voice=1, onset=0, length=3)], clef='G', key=1, repeat_backward=True)
        soprano = dict(notes=[], clef='G', key=1, repeat_forward=True, pad_length=4)
        bass = dict(soprano, clef='F')
        parts = [[solo, soprano], [bass]]
        align_systems(parts, {0: [(0, 0, 1)], 1: [(0, 1, 1), (1, 0, 1)]}, {0: 'G', 1: 'F'})
        self.assertIs(parts[1][1], bass)
        self.assertEqual(parts[1][0], dict(notes=[], clef='F', key=1, repeat_backward=True, pad_length=3))
        self.assertEqual(check_exports(parts, {}), {})
        self.assertEqual(check_split(parts, {}), {})

    def test_silent_alto_does_not_take_the_bass_notes_or_dynamics(self):
        from scorereader.hymn import align_systems

        first = dict(notes=[], clef='G', key=0)
        bass = dict(notes=[], clef='F', key=0)
        last = dict(bass, pad_length=4, dynamics=[dict(mark='mf', placement='below', voice=1, onset=0)])
        parts = [[first, first], [first], [bass, last]]
        ranges = {0: [(0, 0, 1), (1, 0, 1), (2, 0, 1)], 1: [(0, 1, 1), (2, 1, 1)]}
        align_systems(parts, ranges, {0: 'G', 1: 'G', 2: 'F'})
        self.assertNotIn('dynamics', parts[1][1])
        self.assertEqual(parts[1][1]['clef'], 'G')
        self.assertEqual(parts[1][1]['pad_length'], 4)
        self.assertIs(parts[2][1], last)


class IsonRepeatTest(unittest.TestCase):
    def test_repeat_signs_in_both_parts_with_a_single_caption(self):
        from scorereader.drone import copy_navigation

        note = dict(x=90, midi=60, step='C', alter=0, octave=4, onset=0, length=4, voice=1)
        bars = [dict(notes=[note], clef='G', key=0) for _ in range(2)]
        ison = [dict(b) for b in bars]
        bars[0]['repeat_forward'] = bars[1]['repeat_backward'] = True
        bars[1]['markings'] = [dict(mark='repeat', text='3x', placement='above', onset=4, voice=1)]
        copy_navigation(bars, ison)
        self.assertNotIn('markings', ison[1])
        parts = [bars, ison]
        xml = musicxml(parts, names={1: 'Ison'})
        repeats = ElementTree.fromstring(xml).iter('repeat')
        self.assertEqual([(m.get('direction'), m.get('times')) for m in repeats],
                         [('forward', None), ('backward', '3')] * 2)
        abc = to_abc(parts)
        self.assertEqual((abc.count('|:'), abc.count(':|'), abc.count('3x')), (2, 2, 1))
        self.assertEqual(check_exports(parts, {1: 'Ison'}, xml), {})
        self.assertEqual(check_split(parts, {1: 'Ison'}), {})

    def test_share_endings_only_between_aligned_parts(self):
        from scorereader.drone import copy_navigation

        bars = [dict(ending_start='1', ending_stop=True, ending_num='1'), dict(ending_start='2')]
        ison = [{}]
        copy_navigation(bars, ison)
        self.assertEqual(ison, [{}])
        ison.append({})
        copy_navigation(bars, ison)
        self.assertEqual(ison, bars)


class WingedRepeatTest(unittest.TestCase):
    def setUp(self):
        self.grey = np.full((560, 700), 255, np.uint8)
        self.staves = []
        for i, top in enumerate((60, 220, 380)):
            rows = [top + 20 * j for j in range(5)]
            for row in rows:
                cv2.line(self.grey, (90, row), (610, row), 0, 2)
            self.staves.append(dict(rows=rows, x0=90, x1=610, space=20, system=i))
        self.layers = dict(grey=self.grey, staves=self.staves, ink=np.zeros_like(self.grey), space=20)
        self.bars = {i: [230, 460] for i in range(3)}

    def draw(self, index, left, wings=True):
        x = 90 if left else 610
        dx = 1 if left else -1
        top = self.staves[index]['rows'][0]
        bottom = top + 80
        cv2.rectangle(self.grey, (x - dx * 22, top), (x, bottom), 15, -1)
        for y in (top + 30, top + 50):
            cv2.circle(self.grey, (x + dx * 11, y), 4, 15, -1)
        if wings:
            for y, dy in ((top, -1), (bottom, 1)):
                cv2.line(self.grey, (x, y), (x + dx * 24, y + dy * 25), 15, 7)

    def test_recover_the_pair_before_blot_removal(self):
        self.draw(0, True)
        self.assertEqual(read_repeats(self.layers, self.bars), {})
        self.draw(2, False)
        result = read_repeats(self.layers, self.bars)
        self.assertEqual(result, {0: {0: {'forward': True, 'backward': False}},
                                  2: {2: {'forward': False, 'backward': True}}})
        bars = [dict(clef='G', key=0, system=i // 3,
                     notes=[dict(onset=0, length=4, voice=1, step='C', alter=0, octave=4, midi=60)])
                for i in range(9)]
        for system, repeats in result.items():
            for k, pair in repeats.items():
                for flag, present in pair.items():
                    bars[3 * system + k]['repeat_' + flag] = present
        bars[0]['markings'] = [dict(mark='repeat', text=t, voice=1, placement='above', onset=0)
                               for t in ('SING THREE TIMES', '3X')]
        xml = musicxml([bars])
        repeats = ElementTree.fromstring(xml).iter('repeat')
        self.assertEqual([(r.get('direction'), r.get('times')) for r in repeats],
                         [('forward', None), ('backward', '3')])
        abc = to_abc([bars])
        self.assertEqual((abc.count('|:'), abc.count(':|')), (1, 1))
        self.assertEqual(check_exports([bars], {}, xml), {})
        self.assertEqual(check_split([bars], {}), {})

    def test_ordinary_bars_and_damaged_pairs(self):
        self.draw(0, True, wings=False)
        self.draw(2, False)
        self.assertEqual(read_repeats(self.layers, self.bars), {})
        self.draw(0, True)
        self.grey[425:436, 594:605] = 255
        self.assertEqual(read_repeats(self.layers, self.bars), {})


class SpaceDotTest(unittest.TestCase):
    def setUp(self):
        self.grey = np.full((360, 610), 255, np.uint8)
        self.staves = []
        for top in (45, 210):
            staff = dict(rows=list(range(top, top + 81, 20)), x0=50, x1=550, space=20, system=0)
            self.staves.append(staff)
            for y in staff['rows']:
                cv2.line(self.grey, (50, y), (550, y), 0, 4)
        self.layers = dict(grey=self.grey, ink=np.zeros_like(self.grey), staves=self.staves)

    def test_repeat_before_the_clef(self):
        self.staves[1]['system'] = 1
        for x in (50, 64):
            cv2.line(self.grey, (x, 45), (x, 125), 0, 4)
        for y in (75, 95):
            cv2.circle(self.grey, (76, y), 5, 0, -1)
        self.assertEqual(read_repeats(self.layers, {0: [50], 1: []}), {0: {0: dict(forward=True, backward=False)}})
        cv2.line(self.grey, (76, 75), (76, 95), 0, 5)
        self.assertEqual(read_repeats(self.layers, {0: [50], 1: []}), {})

    def test_matching_dots_before_a_single_barline(self):
        bars = {0: [260], 1: [260]}
        for top in (45, 210):
            cv2.line(self.grey, (260, top), (260, top + 80), 0, 3)
        for top in (45, 210):
            for y in (top + 30, top + 50):
                cv2.circle(self.grey, (247, y), 5, 0, -1)
            if top == 45:
                self.assertFalse(read_repeats(self.layers, bars))
        result = read_repeats(self.layers, bars)
        self.assertEqual(result, {i: {0: dict(forward=False, backward=True)} for i in (0, 1)})


class SingleStaffRepeatTest(unittest.TestCase):
    def test_solid_repeat_bar_before_an_empty_staff_segment(self):
        grey = np.full((200, 850), 255, np.uint8)
        staff = dict(x0=30, x1=800, rows=[40, 60, 80, 100, 120], space=20, system=0)
        for y in staff['rows']:
            cv2.line(grey, (30, y), (800, y), 0, 3)
        grey[40:121, 430:460] = 0
        grey[40:121, 252:258] = 0
        cv2.circle(grey, (410, 70), 6, 0, -1)
        notes = [dict(staff=0, cx=x) for x in (210, 445)]
        notes.append(dict(staff=0, cx=350, hollow=True, stems=[], place=-4))
        layers = dict(grey=grey, heads=notes, staves=[staff], ink=np.zeros_like(grey), space=20)
        bars = {0: []}
        self.assertFalse(read_repeats(layers, bars))
        self.assertEqual(len(notes), 3)
        cv2.circle(grey, (410, 90), 6, 0, -1)
        grey[40:121, 625:630] = 0
        self.assertFalse(read_repeats(layers, bars))
        grey[40:121, 625:630] = 255
        self.assertEqual(read_repeats(layers, bars), {0: {1: dict(forward=False, backward=True)}})
        self.assertEqual([h['cx'] for h in notes], [210, 350])
        self.assertEqual(bars, {0: [254.5]})

    def test_whole_note_before_a_closing_repeat_on_a_ledger_line(self):
        grey = np.full((240, 900), 255, np.uint8)
        staff = dict(x0=30, x1=850, rows=[40, 60, 80, 100, 120])
        for x in (280, 520):
            cv2.line(grey, (x, 40), (x, 120), 0, 3)
        hits = [dict(x=650, direction='backward')]
        whole = dict(cx=580, cy=140, hollow=True, place=-6, half_stemless=True, stems=[dict(end=149)])
        notes = [dict(cx=x) for x in (210, 355, 450, 760)] + [whole]
        edges = []
        list(_single_staff_hits(hits, staff, notes, edges, 20, grey))
        self.assertEqual(edges, [280, 520, 650])
        self.assertFalse(whole.get('half_stemless'))
        self.assertFalse(whole['stems'])
        cv2.line(grey, (595, 140), (595, 75), 0, 4)
        whole['half_stemless'] = True
        edges = []
        list(_single_staff_hits(hits, staff, notes, edges, 20, grey))
        self.assertEqual(edges, [650])
        self.assertTrue(whole['half_stemless'])

    def test_bar_between_phrases(self):
        staff = dict(x0=90, x1=850)
        hits = [dict(x=410, direction='forward'), dict(x=690, direction='backward')]
        edges = [265, 580]
        notes = [dict(cx=x) for x in (310, 390, 510, 625, 790)]
        self.assertEqual(list(_single_staff_hits(hits, staff, notes, edges, 15)), hits)
        self.assertEqual(edges, [265, 410, 580, 690])
        self.assertEqual(list(_single_staff_hits(hits, staff, notes, edges, 15)), hits)
        self.assertEqual(edges, [265, 410, 580, 690])

    def test_chord_dots_near_a_stem_or_a_barline(self):
        staff = dict(x0=90, x1=850)
        hits = [dict(x=410, direction='forward'), dict(x=850, direction='backward')]
        notes = [dict(cx=x, dot=True) for x in (403, 406, 810, 814)]
        self.assertEqual(list(_single_staff_hits(hits, staff, notes, [850], 15)), [])
        self.assertEqual(list(_single_staff_hits(hits, staff, notes[1:3], [850], 15)), hits)


class PairedDotTest(unittest.TestCase):
    def test_same_dots_on_the_thick_side_of_both_barlines(self):
        ink = np.zeros((330, 500), np.uint8)
        staves = []
        for top in (45, 190):
            staves.append(dict(rows=list(range(top, top + 81, 20)), x0=50, x1=450, space=20, system=0))
            ink[top:top+81, 200:203] = 1
            ink[top:top+81, 210:217] = 1
        bars = {0: [208], 1: [208]}
        for top in (45, 190):
            cv2.circle(ink, (230, top + 30), 4, 1, -1)
            cv2.circle(ink, (230, top + 50), 4, 1, -1)
            if top == 45:
                self.assertEqual(read_repeats(dict(ink=ink, staves=staves), bars), {})
        result = read_repeats(dict(ink=ink, staves=staves), bars)
        for i, staff in enumerate(staves):
            self.assertEqual(result[i], {1: dict(forward=True, backward=False)})
            self.assertEqual(staff['repeat_edges'], [(208, 'repeat_forward')])
