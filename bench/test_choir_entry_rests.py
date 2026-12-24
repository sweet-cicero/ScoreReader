"""Check the rests before choir entries in vector scores and scans."""
import unittest
from fractions import Fraction

from bench.audit_markings import check_exports, check_split
from scorereader import vector


class ChoirEntryRestTest(unittest.TestCase):
    def test_a_whole_rest_can_cover_a_seven_beat_phrase(self):
        def check(offset, end):
            notes = [dict(x=160 + i * 30, onset=Fraction(i), length=1, voice=1) for i in range(3)]
            other = [dict(n, onset=n['onset'] + offset) for n in notes]
            other[-1]['x'] = end
            peer = dict(notes=[dict(x=70, onset=0), *other])
            bar = dict(notes=notes)
            vector._phrase_rest(bar, 7, {90: 4}, [], 5, [peer])
            return [n['onset'] for n in notes], [r['length'] for r in bar.get('rests', [])]

        self.assertEqual(check(7, 220), ([7, 8, 9], [7]))
        self.assertEqual(check(6, 220), ([0, 1, 2], []))
        self.assertEqual(check(7, 226), ([0, 1, 2], []))

    def test_two_handwritten_rests_before_three_eighths(self):
        import cv2
        import numpy as np

        from scorereader import reader, rests

        for case in ('both', 'no second pair', 'one symbol', 'same height', 'other meter', 'short neighbor'):
            with self.subTest(case=case):
                bare = np.zeros((400, 460), np.uint8)
                staves = []
                plans = {}
                for i, top in enumerate((40, 240)):
                    staves.append(dict(rows=list(range(top, top + 81, 20)), space=20, x0=0, x1=440, system=0))
                    opening = [[dict(x=68, voice=1, length=2 if case == 'short neighbor' else 3)]]
                    entry = [[dict(x=x, voice=v, length=Fraction(1, 2), head={}) for v in (1, 2)]
                             for x in (212, 257, 310)]
                    plans[i] = [opening, entry, [[dict(x=390, voice=1, length=3)]]]
                    if i and case == 'no second pair':
                        continue
                    for x, height in [(132, 29), (168, 29 if case == 'same height' else 21)]:
                        if x == 168 and case == 'one symbol':
                            continue
                        y = top + 25
                        cv2.polylines(bare, [np.int32([(x, y), (x + 14, y + 5), (x, y + height - 4),
                                                       (x + 12, y + height)])], False, 1, 4)
                layers = dict(bare=bare, staves=staves, _handwritten_page=True)
                bars = {0: [100, 355], 1: [100, 355]}
                found = []
                rests.paired_entry_rests(layers, plans, bars, found, 4 if case == 'other meter' else None)
                if case != 'both':
                    self.assertFalse(found)
                    continue
                self.assertEqual([r['kind'] for r in found], ['quarter', 'eighth'] * 2)
                for i, staff in enumerate(staves):
                    local = [r for r in found if r['staff'] == i]
                    plan, extra = reader._insert_shared_rests(staff, plans[i], bars[i], local, 20)
                    self.assertFalse(extra)
                    for voice in (1, 2):
                        self.assertEqual([n['length'] for col in plan[1] for n in col if n['voice'] == voice],
                                         [1, 0.5, 0.5, 0.5, 0.5])

    def test_alternate_ending_over_a_dotted_rest_and_a_whole_rest(self):
        staves = [dict(x0=30, x1=280, lines=[top + i * 6 for i in range(5)], gap=6)
                  for top in (80, 170)]
        lines = [dict(x=30, top=80, bottom=194)]
        signs = [dict(kind='rest 2', x=80, y=92, wide=6, size=24),
                 dict(kind='dot', x=89, y=89, wide=3, size=24),
                 dict(kind='rest 4', x=155, y=80, wide=6, size=24),
                 dict(kind='rest 1', x=80, y=182, wide=6, size=24)]
        for x, y, up in [(230, 107, False), (80, 164, True), (130, 176, False),
                         (180, 164, True), (180, 170, False), (230, 167, True), (230, 173, False)]:
            signs.append(dict(kind='head half' if x == 80 else 'head black', x=x, y=y, wide=6, size=24))
            lines.append(dict(x=x + 6, top=y - 21, bottom=y) if up else dict(x=x, top=y, bottom=y + 21))
        words = [dict(text=t, x0=x, x1=x + 40, top=55, bottom=67) for x, t in [(83, 'Alternate'), (127, 'Ending')]]
        result = vector._read(staves, signs, [], lines, [], words, '')
        upper, lower = (part[0] for part in result['parts'])
        self.assertEqual([(n['voice'], n['onset']) for n in upper['notes']], [(2, 3)])
        self.assertEqual(sorted((r['voice'], r['length']) for r in upper['rests']), [(1, 4), (2, 3)])
        self.assertEqual([n['onset'] for n in lower['notes']], [0, 1, 2, 2, 3, 3])
        self.assertEqual([(m['text'], m['onset'], m['voice']) for m in result['markings']],
                         [('Alternate Ending', 0, 1)])
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_dotted_rest_needs_a_matching_measure(self):
        bar = dict(notes=[dict(x=230, voice=2, onset=0, length=1)])
        for rest, edges, starts in [((150, 2), [], [80]), ((150, 1), [180], [80]), ((150, 1), [], [130])]:
            self.assertFalse(vector._dotted_entry(bar, 4, 3, {80: 0}, [rest], edges, 6, starts))
        self.assertEqual(bar['notes'][0]['onset'], 0)

    def test_single_staff_after_a_choir_system(self):
        staves = [dict(x0=30, x1=380, lines=[top + i * 6 for i in range(5)], gap=6)
                  for top in (80, 170, 260)]
        lines = [dict(x=30, top=80, bottom=194)]
        signs = [dict(kind='rest 1/2', x=80, y=272, wide=6, size=24)]
        for y in (92, 182, 272):
            signs.append(dict(kind='head black', x=110, y=y, wide=6, size=24))
            lines.append(dict(x=116, top=y - 21, bottom=y))
        result = vector._read(staves, signs, [], lines, [], [], '')
        solo = result['parts'][0][-1]
        self.assertEqual(solo['rests'][0]['length'], Fraction(1, 2))
        self.assertEqual(solo['notes'][0]['onset'], Fraction(1, 2))
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})

    def test_shared_quarter_rest_before_both_parts_enter(self):
        def read(central=True, silence=4, first=100, edge=30):
            notes = [dict(x=x, voice=v, onset=Fraction(i), length=Fraction(1))
                     for i, x in enumerate([first, 130, 160]) for v in (1, 2)]
            notes.append(dict(notes[3]))
            active = dict(notes=notes)
            silent = dict(notes=[], rests=[dict(x=120, onset=0, length=silence, voice=1)])
            parts = [(dict(index=i, gap=6), bar, [edge, 200]) for i, bar in enumerate([active, silent])]
            rests = {0: {70: Fraction(1)}}
            vector._paired_pauses(parts, rests if central else {}, rests)
            return active

        bar = read()
        self.assertEqual([n['onset'] for n in bar['notes']], [1, 1, 2, 2, 3, 3, 2])
        self.assertEqual(bar['rests'], [dict(x=70, voice=1, length=1, onset=0)])
        for options in (dict(central=False), dict(silence=2), dict(first=70), dict(edge=90)):
            bar = read(**options)
            self.assertNotIn('rests', bar)
            self.assertEqual(bar['notes'][0]['onset'], 0)

    def test_opening_eighth_rest_opposite_a_silent_measure(self):
        staves = [dict(x0=30, x1=380, lines=[top + i * 6 for i in range(5)], gap=6)
                  for top in (80, 170)]
        lines = [dict(x=x, top=80, bottom=194) for x in (30, 230)]
        signs = [dict(kind='rest 2', x=80, y=92, wide=6, size=24),
                 dict(kind='rest 1/2', x=80, y=182, wide=6, size=24)]
        for x in (110, 140, 170):
            signs.append(dict(kind='head black', x=x, y=182, wide=6, size=24))
            signs.append(dict(kind='flag up 1', x=x + 6, y=161, wide=6, size=24))
            lines.append(dict(x=x + 6, top=161, bottom=182))
        for y in (92, 182):
            signs.append(dict(kind='head half', x=270, y=y, wide=6, size=24))
            lines.append(dict(x=276, top=y - 21, bottom=y))
        result = vector._read(staves, signs, [], lines, [], [], '')
        lower = result['parts'][1][0]
        self.assertEqual([n['onset'] for n in lower['notes']], [Fraction(1, 2), 1, Fraction(3, 2)])
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_upper_entry_before_the_last_bass_note(self):
        held = dict(length=3, voice=2, head=dict(stems=[dict(direction='down')]))
        bar = [[held], [dict(length=1, voice=1)], [dict(length=2, voice=1)], [dict(length=1, voice=2)]]
        self.assertTrue(vector._entry_under_chord(bar, 1, 1))
        bar[-1][0]['length'] = 2
        self.assertFalse(vector._entry_under_chord(bar, 1, 1))

    def test_separate_rest_sequences_must_end_together(self):
        bar = [[dict(x=80, length=1, voice=v) for v in (1, 2)]]
        rests = {(120, 2): {1}, (120, 1): {2}, (160, 2): {2}}
        vector._closing_rests(bar, rests, [], 6)
        self.assertEqual(len(bar), 1)
        rests[200, 1] = {1}
        vector._closing_rests(bar, rests, [], 6)
        self.assertEqual([[e['length'] for e in col] for col in bar], [[1, 1], [1, 2], [2], [1]])
        self.assertEqual([col[0]['x'] for col in bar], [80, 120, 160, 200])

    def test_alternating_rests_need_matching_attacks_on_both_staves(self):
        upper = dict(notes=[dict(x=x, onset=i, length=1, voice=1) for i, x in enumerate((110, 140, 170))])
        lower = dict(notes=[dict(x=80, onset=0, length=2, voice=1)])
        parts = [(dict(index=i, gap=6), bar, []) for i, bar in enumerate((upper, lower))]
        printed = {0: {80: 1}, 1: {170: 2}}
        vector._paired_pauses(parts, printed, printed)
        self.assertNotIn('rests', upper)
        printed[1] = {140: 2}
        vector._paired_pauses(parts, printed, printed)
        self.assertEqual([n['onset'] for n in upper['notes']], [1, 2, 3])
        self.assertEqual([r['onset'] for r in upper['rests']], [0])
        self.assertEqual([r['onset'] for r in lower['rests']], [2])

    def test_mezzo_forte_after_the_last_rest_and_before_the_barline(self):
        staves = [dict(x0=30, x1=380, lines=[top + i * 6 for i in range(5)], gap=6)
                  for top in (80, 170)]
        lines = [dict(x=x, top=80, bottom=194) for x in (30, 226)]
        signs = [dict(kind='rest 1', x=198, y=92, wide=6, size=24),
                 dict(kind='dynamic mf', x=212, y=69, wide=8, size=24)]
        for y in (92, 182):
            for x in (98, 136, 170, 198, 232):
                if x == 198 and y == 92:
                    continue
                signs.append(dict(kind='head black', x=x, y=y, wide=6, size=24))
                lines.append(dict(x=x + 6, top=y - 21, bottom=y))
        result = vector._read(staves, signs, [], lines, [], [], '')
        self.assertEqual([r['onset'] for r in result['parts'][0][0]['rests']], [3])
        self.assertEqual([(m['bar'], m['onset']) for m in result['dynamics']], [(1, 0)])
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_final_rest_before_a_new_entry_needs_a_matching_beat(self):
        bar = dict(notes=[dict(x=100, onset=0, length=2, voice=1),
                          dict(x=150, onset=2, length=1, voice=1)])
        peer = dict(notes=[dict(x=180, onset=2)])
        self.assertFalse(vector._entry_rests(bar, 1, {180: 1}, [30], 6, [peer]))
        peer['notes'][0]['onset'] = 3
        self.assertFalse(vector._entry_rests(bar, 1, {180: 1}, [30, 170], 6, [peer]))
        self.assertTrue(vector._entry_rests(bar, 1, {180: 1}, [30], 6, [peer]))
        self.assertEqual([(r['onset'], r['length']) for r in bar['rests']], [(3, 1)])
        self.assertEqual([n['onset'] for n in bar['notes']], [0, 2])

    def test_shorter_rest_before_the_last_chord(self):
        upper = dict(notes=[dict(x=80, onset=0, length=2, voice=1),
                            dict(x=200, onset=2, length=1, voice=1)])
        lower = dict(notes=[dict(x=80, onset=0, length=2, voice=1)])
        parts = [(dict(index=i, gap=6), bar, []) for i, bar in enumerate((upper, lower))]
        pauses = {0: {150: 1}, 1: {151: 2}}
        vector._paired_pauses(parts, pauses, pauses)
        self.assertEqual(upper['rests'][0]['length'], 1)
        self.assertEqual(lower['rests'][0]['length'], 2)
        self.assertEqual(upper['notes'][1]['onset'], 3)

    def test_offset_eighth_rest_needs_matching_entries(self):
        upper, lower = [dict(notes=[dict(x=x, onset=t, length=1, voice=1)
                                    for t, x in enumerate((80, 200))]) for _ in range(2)]
        parts = [(dict(index=i, gap=6), bar, []) for i, bar in enumerate((upper, lower))]
        printed = {0: {150: Fraction(1, 2)}, 1: {151: Fraction(1, 2)}}
        centered = {1: printed[1]}
        lower['notes'][1]['x'] = 220
        vector._paired_pauses(parts, centered, printed)
        self.assertNotIn('rests', upper)
        self.assertNotIn('rests', lower)
        lower['notes'][1]['x'] = 200
        vector._paired_pauses(parts, centered, printed)
        for bar in (upper, lower):
            self.assertEqual(bar['notes'][1]['onset'], Fraction(3, 2))

    def test_half_and_quarter_rests_before_fortissimo(self):
        staves = [dict(x0=30, x1=380, lines=[top + i * 6 for i in range(5)], gap=6)
                  for top in (80, 170)]
        lines = [dict(x=30, top=80, bottom=194)]
        signs = [
            dict(kind='rest 2', x=80, y=92, wide=6, size=24),
            dict(kind='rest 1', x=180, y=92, wide=6, size=24),
            dict(kind='dynamic ff', x=230, y=66, wide=6, size=24),
        ]
        for x, y in [(230, 92), (80, 182), (130, 182), (180, 182), (230, 182)]:
            signs.append(dict(kind='head black', x=x, y=y, wide=6, size=24))
            lines.append(dict(x=x + 6, top=y - 21, bottom=y))
        result = vector._read(staves, signs, [], lines, [], [], '')
        bar = result['parts'][0][0]
        self.assertNotIn('pad_to', bar)
        self.assertEqual([(r['onset'], r['length']) for r in bar['rests']], [(0, 2), (2, 1)])
        self.assertEqual([n['onset'] for n in bar['notes']], [3])
        self.assertEqual([(m['mark'], m['onset']) for m in result['dynamics']], [('ff', 3)])
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_each_rest_and_the_first_note_need_confirmation(self):
        for x in (80, 180, 230):
            bar = dict(notes=[dict(x=230, voice=1, onset=0, length=1)])
            peer = dict(notes=[dict(x=p, onset=t) for p, t in [(80, 0), (180, 2), (230, 3)] if p != x])
            self.assertFalse(vector._entry_rests(bar, Fraction(3), {80: 2, 180: 1}, [30], 6, [peer]))
            self.assertEqual(bar['notes'][0]['onset'], 0)
            self.assertNotIn('rests', bar)

    def test_two_voices_enter_after_a_sustained_note_in_another_part(self):
        bar = dict(notes=[dict(x=200, onset=0, length=1, voice=v) for v in (1, 2)])
        peer = dict(notes=[dict(x=80, onset=0, length=2), dict(x=200, onset=3, length=1)])
        rests = {80: 2, 160: 1}
        self.assertFalse(vector._entry_rests(bar, 3, rests, [], 6, [peer]))
        peer['notes'][0]['length'] = 3
        self.assertTrue(vector._entry_rests(bar, 3, rests, [], 6, [peer]))
        self.assertEqual([n['onset'] for n in bar['notes']], [3, 3])
        self.assertEqual([(r['onset'], r['length']) for r in bar['rests']], [(0, 2), (2, 1)])

    def test_internal_rest_requires_the_next_entry_at_the_correct_beat(self):
        bar = dict(notes=[dict(x=x, onset=t, length=1, voice=1) for t, x in enumerate((80, 160, 200))])
        peer = dict(notes=[dict(x=120, onset=1), dict(x=160, onset=1)])
        self.assertFalse(vector._entry_rests(bar, 1, {120: 1}, [], 6, [peer]))
        peer['notes'][1]['onset'] = 2
        self.assertTrue(vector._entry_rests(bar, 1, {120: 1}, [], 6, [peer]))
        self.assertEqual([n['onset'] for n in bar['notes']], [0, 2, 3])

    def test_shorter_rest_after_an_existing_rest(self):
        bar = dict(notes=[dict(x=80, onset=0, length=1, voice=1), dict(x=230, onset=2, length=1, voice=1)],
                   rests=[dict(x=130, onset=1, length=1, voice=1)])
        peers = [dict(rests=[dict(x=x, onset=2, length=2)]) for x in (179, 181)]
        self.assertTrue(vector._entry_rests(bar, 1, {130: 1, 180: 1}, [], 6, peers))
        self.assertEqual([r['onset'] for r in bar['rests']], [1, 2])
        self.assertEqual(bar['notes'][1]['onset'], 3)

    def test_quarter_rest_before_last_note_during_two_half_rests(self):
        bar = dict(notes=[dict(x=x, voice=1, onset=t, length=1) for t, x in enumerate((80, 130, 230))])
        peers = [dict(rests=[dict(x=x, onset=2, length=2)]) for x in (179, 181)]
        self.assertFalse(vector._entry_rests(bar, Fraction(1), {180: 1}, [30], 6, peers[:1]))
        self.assertEqual(bar['notes'][-1]['onset'], 2)
        self.assertTrue(vector._entry_rests(bar, Fraction(1), {180: 1}, [30], 6, peers))
        self.assertEqual([(r['onset'], r['length']) for r in bar['rests']], [(2, 1)])
        self.assertEqual([n['onset'] for n in bar['notes']], [0, 1, 3])
