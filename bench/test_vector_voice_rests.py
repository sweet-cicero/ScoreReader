"""Check the timing of separate voices with printed rests."""
import unittest
from fractions import Fraction

from bench.audit_markings import check_exports, check_split
from scorereader import vector


class VectorVoiceRestTest(unittest.TestCase):
    def test_rest_after_shorter_note_before_a_crescendo(self):
        for upper, lower in ((1, 2), (2, 1)):
            with self.subTest(moving=upper):
                def note(x, length, voice):
                    return dict(x=x, length=length, voice=voice, head={})

                bar = [[note(80, 1, lower), note(80, Fraction(1, 2), upper)],
                       [note(130, Fraction(3, 4), upper)], [note(160, Fraction(1, 4), upper)],
                       [note(185, Fraction(1, 2), upper)], [note(210, Fraction(1, 2), upper)]]
                offsets = {(130, 1): {lower}, (185, 1): {lower}}
                for rests, center in ((offsets, {105: 1}), ({(130, 1): {lower}}, {105: Fraction(1, 2)}),
                                      ({(130, 1): {lower}, (185, 2): {lower}}, {105: Fraction(1, 2)})):
                    vector._split_pauses(bar, rests, center, 6)
                    self.assertEqual([len(col) for col in bar], [2, 1, 1, 1, 1])
                vector._add_voice_rests([bar], [60, 230], 0, 6, {0: offsets}, centered={105: Fraction(1, 2)})
                self.assertEqual([(n['x'], n['voice']) for c in bar for n in c if n.get('rest')],
                                 [(105, upper), (130, lower), (185, lower)])
                for voice in (upper, lower):
                    self.assertEqual(sum(n['length'] for c in bar for n in c if n['voice'] == voice), 3)

    def test_quarter_rest_below_a_breve(self):
        held = dict(x=80, voice=1, head=dict(hollow=True, whole=True, breve=True), length=4)
        bar = [[held], *[[dict(x=100 + i * 20, length=1, voice=2)] for i in range(7)]]
        self.assertFalse(vector._offset_entry(bar[:-1], 78, 1, 2, 6))
        self.assertEqual(held['length'], 4)
        vector._add_voice_rests([bar], [], 0, 6, {0: {(78, 1): {2}}})
        self.assertEqual(held['length'], 8)
        self.assertEqual([(e['voice'], e['length']) for e in bar[0]], [(1, 8), (2, 1)])
        self.assertTrue(bar[0][1]['rest'])

    def test_eighth_rest_separates_displaced_notes(self):
        held = dict(x=80, voice=2, head=dict(hollow=True, stems=[dict(direction='down')]), length=2)
        entry = dict(x=90, voice=1, length=1)
        bar = [[held, entry], [dict(x=120, voice=1, length=Fraction(1, 2))]]
        vector._add_voice_rests([bar], [], 0, 6, {0: {(74, Fraction(1, 2)): {1}}})
        self.assertEqual(bar[1], [entry])
        self.assertEqual(bar[0][1]['length'], Fraction(1, 2))
        self.assertTrue(bar[0][1]['rest'])

    def test_two_rest_lengths_after_a_chord(self):
        bar = [[dict(x=80, length=2, voice=v) for v in (1, 2)],
               [dict(x=180, length=1, voice=2)]]
        vector._split_pauses(bar, {(150, 1): {2}}, {152: 1}, 6)
        self.assertEqual(len(bar), 2)
        vector._split_pauses(bar, {(150, 1): {2}}, {152: 2}, 6)
        self.assertEqual([(e['voice'], e['length']) for e in bar[1] if e['rest']], [(2, 1), (1, 2)])

    def test_offset_rests_before_two_eighth_notes(self):
        bar = [[dict(x=80, length=2, voice=v) for v in (1, 2)],
               [dict(x=180, length=Fraction(1, 2), voice=1)],
               [dict(x=210, length=Fraction(1, 2), voice=1)]]
        vector._split_pauses(bar, {(150, 1): {1}, (145, 2): {2}}, {}, 6)
        self.assertEqual([(e['voice'], e['length']) for e in bar[1] if e['rest']], [(1, 1), (2, 2)])

    def test_rest_in_one_voice_during_a_short_note_and_rest(self):
        bar = [[dict(x=80, length=Fraction(1, 2), voice=2)],
               [dict(x=120, length=1, voice=v) for v in (1, 2)]]
        vector._split_pauses(bar, {(81, 1): {1}}, {100: 1}, 6)
        self.assertEqual(len(bar), 2)
        vector._split_pauses(bar, {(81, 1): {1}}, {100: Fraction(1, 2)}, 6)
        self.assertEqual([(e['voice'], e['length']) for col in bar for e in col if e.get('rest')],
                         [(1, 1), (2, Fraction(1, 2))])

    def test_lower_quarter_rest_under_a_whole_rest(self):
        staves = [dict(x0=30, x1=380, lines=[top + i * 6 for i in range(5)], gap=6)
                  for top in (80, 170)]
        lines = [dict(x=30, top=80, bottom=194)]
        signs = [dict(kind='rest 1', x=80, y=200, wide=6, size=24),
                 dict(kind='rest 4', x=160, y=164, wide=6, size=24),
                 dict(kind='dynamic f', x=230, y=151, wide=6, size=24)]
        for y in (92, 182):
            for x in (80, 130, 180, 230):
                if x == 80 and y == 182:
                    continue
                signs.append(dict(kind='head black', x=x, y=y, wide=6, size=24))
                lines.append(dict(x=x + 6, top=y - 21, bottom=y))
        result = vector._read(staves, signs, [], lines, [], [], '')
        bass = result['parts'][1][0]
        self.assertEqual([n['onset'] for n in bass['notes']], [1, 2, 3])
        self.assertEqual([r['length'] for r in bass['rests']], [1])
        self.assertEqual([m['onset'] for m in result['dynamics']], [3])
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_silent_treble_bar_before_choir_entry(self):
        staves = [dict(x0=30, x1=380, lines=[top + i * 6 for i in range(5)], gap=6)
                  for top in (80, 170)]
        lines = [dict(x=x, top=80, bottom=194) for x in (30, 170, 173)]
        signs = [
            dict(kind='head half', x=80, y=182, wide=6, size=24),
            dict(kind='rest 1', x=190, y=92, wide=6, size=24),
            dict(kind='head black', x=190, y=182, wide=6, size=24),
            dict(kind='dynamic f', x=240, y=66, wide=6, size=24),
        ]
        lines.append(dict(x=86, top=161, bottom=182))
        lines.append(dict(x=196, top=161, bottom=182))
        for x in (240, 280, 320):
            for y in (92, 182):
                signs.append(dict(kind='head black', x=x, y=y, wide=6, size=24))
                lines.append(dict(x=x + 6, top=y - 21, bottom=y))
        result = vector._read(staves, signs, [], lines, [], [], '')
        treble, bass = result['parts']
        self.assertEqual(treble[0]['pad_length'], 2)
        self.assertEqual([n['onset'] for n in treble[1]['notes']], [1, 2, 3])
        self.assertEqual([n['onset'] for n in bass[1]['notes']], [0, 1, 2, 3])
        self.assertEqual([(m['bar'], m['onset']) for m in result['dynamics']], [(1, 1)])
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_shared_rest_with_horizontal_offset(self):
        staves = [dict(index=i, system=0, gap=5) for i in range(2)]
        rests = {0: {100: 1}, 1: {103: 1}}
        self.assertEqual(vector._shared_rests(staves, rests), rests)

    def test_tempo_over_opening_rest(self):
        staves = [dict(x0=30, x1=380, lines=[top + i * 6 for i in range(5)], gap=6)
                  for top in (80, 170)]
        lines = [dict(x=x, top=80, bottom=194) for x in (30, 170)]
        lines.append(dict(x=86, top=161, bottom=182))
        signs = [
            dict(kind='rest 1', x=80, y=92, wide=6, size=24),
            dict(kind='head black', x=80, y=182, wide=6, size=24),
            dict(kind='head whole', x=210, y=92, wide=6, size=24),
            dict(kind='head whole', x=210, y=182, wide=6, size=24),
        ]
        tempo = dict(mark='moderato', x=80, y=65)
        result = vector._read(staves, signs, [], lines, [], [], '', other_marks=[tempo])
        self.assertEqual(result['parts'][0][0]['rests'][0]['length'], 1)
        self.assertEqual([(m['bar'], m['onset']) for m in result['markings']], [(0, 0)])
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_silent_opening_needs_shared_barlines_and_aligned_notes(self):
        staves = [dict(index=i, x0=30, gap=6) for i in range(2)]
        bars = {0: [30, 120, 220, 223], 1: [30, 120, 220, 223]}
        heads = [dict(staff=1, cx=x) for x in (70, 90, 170, 260)]
        self.assertEqual(vector._silent_opening(staves[0], staves, bars, heads, 260), [120, 220])
        self.assertEqual(vector._silent_opening(staves[0], staves, bars, heads, 280), [])
        bars[1] = [30, 220, 223]
        self.assertEqual(vector._silent_opening(staves[0], staves, bars, heads, 260), [])

    def test_centered_rest_before_lower_voices(self):
        staves = [dict(x0=30, x1=380, lines=[top + i * 6 for i in range(5)], gap=6)
                  for top in (80, 170)]
        signs = [
            dict(kind='head whole', x=80, y=92, wide=8, size=24),
            dict(kind='rest 1', x=80, y=182, wide=6, size=24),
            dict(kind='dynamic f', x=130, y=158, wide=6, size=24),
        ]
        lines = [dict(x=30, top=80, bottom=194)]
        for x in (130, 180, 230):
            for y in (176, 188):
                signs.append(dict(kind='head black', x=x, y=y, wide=6, size=24))
            lines.append(dict(x=x + 6, top=155, bottom=176))
            lines.append(dict(x=x, top=188, bottom=209))
        result = vector._read(staves, signs, [], lines, [], [], '')
        bar = result['parts'][1][0]
        self.assertNotIn('pad_to', bar)
        self.assertEqual([(r['onset'], r['length']) for r in bar['rests']], [(0, 1)])
        for voice in (1, 2):
            self.assertEqual([n['onset'] for n in bar['notes'] if n['voice'] == voice], [1, 2, 3])
            self.assertEqual([n['onset'] for n in result['notes'] if n['staff'] == 1 and n['voice'] == voice],
                             [1, 2, 3])
        self.assertEqual([(m['staff'], m['onset']) for m in result['dynamics']], [(1, 1)])
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_quarter_rest_above_a_sustained_bass_note(self):
        staves = [dict(x0=30, x1=320, lines=[top + i * 6 for i in range(5)], gap=6)
                  for top in (80, 190)]
        lines = [dict(x=30, top=80, bottom=214)]
        signs = []

        def sign(kind, x, y):
            signs.append(dict(kind=kind, x=x - 3, y=y, wide=6, size=24))

        sign('clef G', 40, 98)
        sign('clef F', 40, 196)
        sign('rest 1', 80, 92)
        sign('rest 1', 88, 187)
        sign('head half', 80, 205)
        lines.append(dict(x=77, top=205, bottom=226))
        for x in (130, 180, 230):
            for y in (92, 196):
                sign('head black', x, y)
                lines.append(dict(x=x + 3, top=y - 21, bottom=y))
            for y in ([98] if x == 130 else [98, 205]):
                sign('head black', x, y)
                lines.append(dict(x=x - 3, top=y, bottom=y + 21))
        sign('dynamic mp', 74, 173)
        for y in (64, 165):
            sign('dynamic p', 124, y)
        wedges = [dict(mark='crescendo', x=180, x2=230, y=y) for y in (64, 165)]
        result = vector._read(staves, signs, [], lines, [], [], '', wedges=wedges)
        for part in result['parts']:
            self.assertEqual([(r['voice'], r['onset'], r['length']) for r in part[0]['rests']], [(1, 0, 1)])
            self.assertEqual([n['onset'] for n in part[0]['notes'] if n['voice'] == 1], [1, 2, 3])
        levels = sorted((m['staff'], m['voice'], m['mark'], m['onset'], m.get('end_onset'))
                        for m in result['dynamics'])
        self.assertEqual(levels, [(0, 1, 'crescendo', 2, 3), (0, 1, 'p', 1, None),
                                  (1, 1, 'crescendo', 2, 3), (1, 1, 'p', 1, None), (1, 2, 'mp', 0, None)])
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_displaced_rest_needs_matching_rhythm_and_staff(self):
        bar = [[dict(x=80, voice=2, length=2)], [dict(x=130, voice=1, length=1)],
               [dict(x=180, voice=1, length=1), dict(x=180, voice=2, length=1)]]
        for rests in ([], [{80: 2}], [{90: 1}]):
            self.assertFalse(vector._delayed_entry(bar, 88, 1, 1, 6, rests))
        bar[1][0]['length'] = 2
        self.assertFalse(vector._delayed_entry(bar, 88, 1, 1, 6, [{80: 1}]))

    def test_half_rest_above_a_whole_note(self):
        staves = [dict(x0=30, x1=320, lines=[top + i * 6 for i in range(5)], gap=6)
                  for top in (80, 190)]
        lines = [dict(x=30, top=80, bottom=214)]
        signs = [
            dict(kind='rest 2', x=80, y=92, wide=6, size=24),
            dict(kind='rest 2', x=80, y=178, wide=6, size=24),
            dict(kind='head whole', x=80, y=187, wide=8, size=24),
        ]
        for x in (130, 180):
            for y in (92, 181):
                signs.append(dict(kind='head black', x=x, y=y, wide=6, size=24))
                lines.append(dict(x=x + 6, top=y - 21, bottom=y))
        result = vector._read(staves, signs, [], lines, [], [], '')
        for part in result['parts']:
            self.assertEqual([(r['voice'], r['length']) for r in part[0]['rests']], [(1, 2)])
            self.assertEqual([n['onset'] for n in part[0]['notes'] if n['voice'] == 1], [2, 3])
        self.assertEqual(result['parts'][1][0]['notes'][0]['voice'], 2)
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_offset_rest_and_entry_must_fit_the_sustained_chord(self):
        chord = [dict(voice=1, length=2, head=dict(stems=[dict(direction='up')])) for _ in range(2)]
        bar = [chord, [dict(voice=2, length=1)]]
        self.assertTrue(vector._entry_under_chord(bar, 1, 2))
        self.assertFalse(vector._entry_under_chord(bar, 1, 1))
        self.assertFalse(vector._entry_under_chord(bar, 2, 2))
        bar[1][0]['voice'] = 1
        self.assertFalse(vector._entry_under_chord(bar, 1, 2))

    def test_unconfirmed_leading_rest(self):
        for rest, starts in [({80: 2}, [80]), ({80: 1}, [100]), ({50: 1}, [50]), ({118: 1}, [118])]:
            bar = dict(notes=[dict(x=120, voice=1, onset=0, length=3)])
            self.assertFalse(vector._leading_rest(bar, Fraction(1), rest, [60], 6, starts))
            self.assertEqual(bar['notes'][0]['onset'], 0)
            self.assertNotIn('rests', bar)

    def test_shared_whole_rest_before_two_quarters(self):
        staves = [dict(x0=30, x1=380, lines=[top + i * 6 for i in range(5)], gap=6)
                  for top in (80, 170, 260)]
        lines = [dict(x=30, top=80, bottom=284)]
        signs = []
        for y in (92, 182, 272):
            signs.append(dict(kind='rest 4', x=100, y=y, wide=6, size=24))
            if y == 272:
                continue
            signs.append(dict(kind='dynamic p', x=150, y=y + 26, wide=6, size=24))
            for x in (180, 240):
                signs.append(dict(kind='head black', x=x, y=y, wide=6, size=24))
                lines.append(dict(x=x, top=y, bottom=y + 21))
        result = vector._read(staves, signs, [], lines, [], [], '')
        for part in result['parts'][:2]:
            self.assertEqual([(r['onset'], r['length']) for r in part[0]['rests']], [(0, 4)])
            self.assertEqual([n['onset'] for n in part[0]['notes']], [4, 5])
        self.assertEqual(result['parts'][2][0]['rests'][0]['length'], 6)
        self.assertEqual([(m['staff'], m['onset']) for m in result['dynamics']], [(0, 4), (1, 4)])
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_whole_rest_must_precede_the_first_note_in_its_bar(self):
        edges = [60, 180]
        self.assertTrue(vector._whole_entry(80, [50, 120], [40, 80, 100], edges, 6))
        for heads, rests in [([70, 120], [80]), ([120], [70, 80]), ([83], [80]), ([190], [80])]:
            self.assertFalse(vector._whole_entry(80, heads, rests, edges, 6))

    def test_whole_rest_before_choir_entry(self):
        staves = [dict(x0=30, x1=380, lines=[top + i * 6 for i in range(5)], gap=6)
                  for top in (80, 170)]
        signs = [
            dict(kind='rest 4', x=100, y=92, wide=6, size=24),
            dict(kind='head black', x=240, y=92, wide=6, size=24),
            dict(kind='dynamic f', x=240, y=68, wide=6, size=24),
            dict(kind='head half', x=85, y=182, wide=6, size=24),
            dict(kind='head whole', x=240, y=182, wide=6, size=24),
        ]
        lines = [dict(x=x, top=80, bottom=194) for x in (30, 190, 193)]
        lines.append(dict(x=240, top=92, bottom=113))
        lines.append(dict(x=91, top=161, bottom=182))
        result = vector._read(staves, signs, [], lines, [], [], '')
        self.assertEqual([len(part) for part in result['parts']], [2, 2])
        self.assertEqual(result['parts'][0][0]['rests'][0]['length'], 2)
        self.assertEqual(result['parts'][0][1]['notes'][0]['voice'], 1)
        self.assertEqual([(m['mark'], m['bar'], m['onset']) for m in result['dynamics']], [('f', 1, 0)])
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_one_whole_rest_for_each_silent_bar(self):
        rests = vector._measure_rests([70, 170, 170, 270], [dict(cx=50)], [100, 200])
        self.assertEqual([r['x'] for r in rests], [170, 270])

    def test_half_rests_at_both_ends_of_the_system(self):
        staves = [dict(x0=30, x1=380, lines=[top + i * 6 for i in range(5)], gap=6)
                  for top in (80, 170)]
        lines = [dict(x=x, top=80, bottom=194) for x in (30, 135, 220, 310)]
        signs = [dict(kind='rest 2', x=80, y=182, wide=6, size=24),
                 dict(kind='rest 4', x=180, y=176, wide=6, size=24),
                 dict(kind='rest 2', x=240, y=182, wide=6, size=24),
                 dict(kind='rest 1', x=280, y=92, wide=6, size=24),
                 dict(kind='rest 2', x=330, y=92, wide=6, size=24),
                 dict(kind='dynamic f', x=280, y=158, wide=6, size=24)]
        for x, y, kind in [(80, 92, 'half'), (150, 92, 'half'), (195, 92, 'half'),
                           (240, 92, 'half'), (280, 182, 'black'), (330, 182, 'half')]:
            signs.append(dict(kind='head ' + kind, x=x, y=y, wide=6, size=24))
            lines.append(dict(x=x, top=y, bottom=y + 21))
        result = vector._read(staves, signs, [], lines, [], [], '')
        upper, lower = result['parts']
        self.assertEqual([len(upper), len(lower)], [4, 4])
        self.assertEqual([bar['rests'][0]['length'] for bar in lower[:3]], [2, 4, 2])
        self.assertEqual(upper[-1]['rests'][0]['length'], 2)
        self.assertEqual([(m['bar'], m['onset']) for m in result['dynamics']], [(2, 2)])
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_dotted_half_rest_between_two_sung_bars(self):
        staves = [dict(x0=30, x1=380, lines=[top + i * 6 for i in range(5)], gap=6)
                  for top in (80, 170)]
        lines = [dict(x=x, top=80, bottom=194) for x in (30, 140, 240)]
        signs = [dict(kind='rest 2', x=160, y=92, wide=6, size=24),
                 dict(kind='dot', x=169, y=89, wide=2, size=24),
                 dict(kind='dynamic f', x=270, y=68, wide=6, size=24)]
        for y in (92, 182):
            for x in (80, 160, 270):
                if x == 160 and y == 92:
                    continue
                signs.append(dict(kind='head half', x=x, y=y, wide=6, size=24))
                signs.append(dict(kind='dot', x=x + 9, y=y - 3, wide=2, size=24))
                lines.append(dict(x=x, top=y, bottom=y + 21))
        result = vector._read(staves, signs, [], lines, [], [], '')
        self.assertEqual([len(part) for part in result['parts']], [3, 3])
        self.assertEqual(result['parts'][0][1]['rests'][0]['length'], 3)
        self.assertEqual([(m['bar'], m['onset']) for m in result['dynamics']], [(2, 0)])
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_quarter_rest_under_whole_note(self):
        staves = [dict(x0=30, x1=380, lines=[top + i * 6 for i in range(5)], gap=6)
                  for top in (80, 170)]
        signs = []
        lines = [dict(x=30, top=80, bottom=194)]

        def sign(kind, x, y):
            signs.append(dict(kind=kind, x=x - 3, y=y, wide=6, size=24))

        sign('clef G', 40, 98)
        sign('clef F', 40, 176)
        sign('head whole', 80, 89)
        for y in (110.001, 164, 200.001):
            sign('rest 1', 80, y)
            sign('rest 2', 320, y)
        for x in (130, 180, 230, 280):
            kind = 'head half' if x == 280 else 'head black'
            for y in (98, 188):
                sign(kind, x, y)
                lines.append(dict(x=x - 3, top=y, bottom=y + 21))
            sign(kind, x, 176)
            lines.append(dict(x=x + 3, top=155, bottom=176))
        for x in (280, 320):
            sign('head half', x, 89)
            lines.append(dict(x=x + 3, top=68, bottom=89))

        wedges = [dict(mark='crescendo', x=280, x2=315, y=y) for y in (65, 210)]
        result = vector._read(staves, signs, [], lines, [], [], '', wedges=wedges)
        self.assertEqual([(d['staff'], d['onset'], d['end_onset']) for d in result['dynamics']],
                         [(0, 4, 6), (1, 4, 6)])
        for part in result['parts']:
            self.assertEqual([n['onset'] for n in part[0]['notes'] if n['voice'] == 2], [1, 2, 3, 4])
        self.assertEqual([r['onset'] for r in result['parts'][0][0]['rests']], [0, 6])
        self.assertEqual([r['onset'] for r in result['parts'][1][0]['rests']], [0, 0, 6, 6])
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_conflicting_rest_and_adjacent_bars(self):
        offsets = {0: {(60, Fraction(1)): {2}, (110, Fraction(1)): {1, 2}, (160, Fraction(1)): {2}},
                   1: {(60, Fraction(1)): {1, 2}, (160, Fraction(2)): {1, 2}}}
        plan = [[[dict(x=60, voice=2, head={})]], [[dict(x=160, voice=1, head={})]]]
        vector._add_voice_rests(plan, [100], 0, 6, offsets)
        self.assertEqual([len(bar) for bar in plan], [1, 2])
        self.assertEqual([e['x'] for col in plan[1] for e in col], [110, 110, 160])
        self.assertEqual(len(plan[0][0]), 1)

    def test_matching_lower_rests_on_two_staves(self):
        offsets = {i: {(60, Fraction(1)): {2}} for i in (0, 1)}
        plan = [[[dict(x=60, voice=1, head={})]]]
        vector._add_voice_rests(plan, [], 0, 6, offsets)
        self.assertEqual([(e['voice'], e.get('rest', False)) for e in plan[0][0]], [(1, False), (2, True)])


if __name__ == '__main__':
    unittest.main()
