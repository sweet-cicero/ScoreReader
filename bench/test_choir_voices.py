"""Check solo choir melodies and shared stems in a piano reduction."""

from copy import deepcopy
from fractions import Fraction
import unittest

from scorereader.choir_voices import ison_melody, normalize


def note(onset, voice=2, length=1, direction='down', **flags):
    stem = dict(x=100, end=46, direction=direction, marks=[dict(beam=True)] if length < 1 else [])
    return dict(onset=onset, voice=voice, length=length, head=dict(stems=[stem]), **flags)


def test_melody_ends_its_slur_on_a_downstem_above_the_lower_voice():
    for case in ('slur', 'no dot', 'no slur', 'large leap', 'tie'):
        held = note(0, length=2, place=-4)
        held['head'].update(hollow=True, dot_near=case != 'no dot')
        last = note(3, place=7 if case == 'large leap' else 0, slur_stop=case != 'no slur')
        bar = [note(0, 1, place=1, slur_start=True), held, note(1, 1, place=2),
               note(2, 1, place=1, tie_stop=case == 'tie'), note(3, place=-5), last,
               note(4, 1, place=-1, direction='up'), note(4, place=-5)]
        normalize([bar], 0, 1, [])
        assert last['voice'] == (1 if case == 'slur' else 2)
        assert held['length'] == (3 if case == 'slur' else 2)
        assert bool(held['head'].get('dot')) == (case == 'slur')


def rest(onset, voice, length):
    return dict(onset=onset, voice=voice, length=length, rest=True)


class ChoirVoiceTest(unittest.TestCase):
    def test_single_line_descends_through_the_staff_in_the_last_bar(self):
        upper = [note(0, 1, 3, 'up', place=-3)]
        middle = [note(j, 1, place=p) for j, p in enumerate((3, 3, 2))]
        end = [note(0, 2, 2, place=1), note(2, 2, place=-1)]
        for change in (dict(place=-5), dict(tie_stop=True), dict(onset=1), dict(rest=True),
                       dict(length=2), dict(head=dict(stems=[]))):
            last = deepcopy(end)
            last[-1].update(change)
            normalize([upper, middle, last], 3, 4, [])
            self.assertEqual([n['voice'] for n in last], [2, 2], change)
        for first, pairs in ((upper, [(2, 3)]), (upper + [note(0, 2, 3)], [])):
            normalize([first, middle, end], 3, 4, pairs)
            self.assertEqual([n['voice'] for n in end], [2, 2])
        normalize([upper, middle, end], 3, 4, [])
        self.assertEqual([n['voice'] for n in end], [1, 1])

    def test_melody_before_the_ison_joins(self):
        bar = [note(0, 1), note(1, 2, 0.5), note(1.5, 1, 0.5), note(2, 2),
               note(3, 1, 2, 'up'), note(3, 2, 2)]
        bar[-2]['head']['stems'].extend(bar[-1]['head']['stems'])
        bar[-1]['head'] = bar[-2]['head']
        for i, change in [(1, dict(rest=True)), (1, dict(tie_stop=True)), (2, dict(onset=1)),
                          (3, dict(length=2)), (4, dict(length=1)), (5, dict(head=deepcopy(bar[5]['head'])))]:
            other = deepcopy(bar)
            other[i].update(change)
            ison_melody(other)
            self.assertEqual(other[1]['voice'], 2)
        ison_melody(bar)
        self.assertEqual([n['voice'] for n in bar], [1, 1, 1, 1, 1, 2])

    def test_dotted_half_below_shared_quarters(self):
        bar = []
        for i, onset in enumerate((0, 3, 4, 5)):
            a = note(onset, 1, 1, 'up', midi=69 + i)
            b = note(onset, 2, 1 if i else 3, 'down', midi=57 if not i else 69 + i)
            a['head'].update(tails={'up': 0})
            b['head'].update(tails={'down': 0}, hollow=not i, dot_sure=not i)
            if i in (1, 2):
                a['head']['tails']['down'] = 0
                b['head'] = a['head']
            bar.extend([a, b])
        for k, change in ((1, dict(midi=72)), (5, dict(head=deepcopy(bar[5]['head']))), (7, dict(tie_start=True))):
            copy = deepcopy(bar)
            copy[k].update(change)
            normalize([copy], 0, 2, [])
            self.assertEqual(copy[-1]['onset'], 5)
        shorter = deepcopy(bar[:4] + bar[-2:])
        shorter[1].update(length=2)
        shorter[1]['head']['dot_sure'] = False
        for n, onset in zip(shorter, (0, 0, 2, 2, 3, 3)):
            n['onset'] = onset
        normalize([shorter], 0, 2, [])
        self.assertEqual([n['onset'] for n in shorter], [0, 0, 1, 1, 2, 2])
        normalize([bar], 0, 2, [])
        self.assertEqual([n['onset'] for n in bar], [0, 0, 1, 1, 2, 2, 3, 3])
        self.assertEqual([n['voice'] for n in bar], [1, 2, 1, 3, 1, 3, 1, 2])
        self.assertEqual(bar[1]['length'], 3)

    def setUp(self):
        eighth = Fraction(1, 2)
        self.line = [note(i * eighth, 1, eighth, 'up') for i in range(4)]
        self.entry = [rest(0, 2, eighth)] + [note(i * eighth, 2, eighth) for i in range(1, 4)]
        self.chord = [note(2, length=2), note(2, length=2)]

    def test_beamed_piano_entry_after_an_eighth_rest(self):
        bass = [note(t, length=2, x=x) for t, x in [(0, 20), (Fraction(7, 2), 182)] for _ in range(2)]
        line = [note(2 + Fraction(i, 2), 1, Fraction(1, 2), 'up', x=60 + i * 40) for i in range(7)]
        notes = sorted(bass + line, key=lambda n: n['onset'])
        for index, change in [(2, dict(x=27)), (5, dict(x=210)), (3, dict(tie_stop=True)),
                              (3, dict(rest=True)), (4, dict(length=1))]:
            bar = deepcopy(notes)
            bar[index].update(change)
            before = deepcopy(bar)
            normalize([bar], 8, 10, [(8, 9)])
            self.assertEqual(bar, before)
        normalize([notes], 8, 10, [(8, 9)])
        self.assertEqual([n['onset'] for n in bass], [0, 0, 2, 2])
        self.assertEqual([n['onset'] for n in line], [Fraction(i, 2) for i in range(1, 8)])

    def test_piano_entry_during_a_half_note(self):
        notes = [note(0, length=2, x=20), note(2, 1, 1, 'up', x=60)]
        for onset, x in [(3, 100), (4, 141)]:
            notes.extend([note(onset, x=x), note(onset, 1, 1, 'up', x=x + 1)])
        for index, change in [(1, dict(x=85)), (2, dict(x=89)), (0, dict(rest=True)),
                              (2, dict(length=2)), (4, dict(tie_stop=True)), (5, dict(voice=2))]:
            bar = deepcopy(notes)
            bar[index].update(change)
            before = deepcopy(bar)
            normalize([bar], 7, 8, [(6, 7)])
            self.assertEqual(bar, before)
        normalize([notes], 7, 8, [(6, 7)])
        self.assertEqual([n['onset'] for n in notes], [0, 1, 2, 2, 3, 3])

    def test_one_piano_chord_before_two_matching_chords(self):
        pickup = [note(0, length=2, place=p) for p in (3, 5)]
        following = [note(onset, length=2, place=p) for onset in (0, 2) for p in (2, 5)]
        pickup[0]['head']['tie_stop'] = True
        normalize([pickup, following], 9, 10, [(8, 9)])
        self.assertEqual([n['voice'] for n in pickup], [2, 2])
        self.assertTrue(all(n['voice'] == 1 for n in following))
        pickup[0]['head']['tie_stop'] = False
        normalize([pickup, following], 9, 10, [(8, 9)])
        self.assertEqual([n['voice'] for n in pickup], [1, 1])

    def test_two_whole_notes_tied_to_a_shared_stem_before_the_voices_divide(self):
        starts, chord = [], []
        for voice, pitch in [(1, 60), (2, 48)]:
            first = note(0, voice, 4, midi=pitch)
            first['head'].update(stems=[], tie_start=True)
            last = note(0, 2, 2, midi=pitch)
            last['head'].update(tie_stop=True)
            starts.append(first)
            chord.append(last)
        line = chord + [note(2, 1, 2, 'up'), note(2), note(3)]
        for changes in ('pitch', 'second tie', 'separate voices'):
            a, b = deepcopy([starts, line])
            if changes == 'pitch':
                a[1]['midi'] += 1
            elif changes == 'second tie':
                b[0]['head']['tie_stop'] = False
            else:
                b[2]['voice'] = 2
            normalize([a, b], 9, 10, [(8, 9)])
            self.assertFalse(a[0].get('tie_start'))
        normalize([starts, line], 9, 10, [(8, 9)])
        self.assertTrue(all(n['tie_start'] for n in starts))
        self.assertTrue(all(n['tie_stop'] for n in chord))
        self.assertEqual([n['voice'] for n in chord], [1, 2])

    def test_shared_stem_after_a_tied_whole_chord(self):
        previous, continuation = [], []
        for pitch, voice in [(62, 2), (66, 1), (69, 1)]:
            whole = note(0, voice, 4, midi=pitch, tie_start=True)
            whole['head']['stems'].clear()
            previous.append(whole)
            continuation.append(note(0, voice, 2, 'up', midi=pitch, tie_stop=True))
        for changes in [dict(tie_stop=False), dict(midi=60), dict(head=note(0)['head']), dict(length=1)]:
            bars = deepcopy([previous, continuation])
            bars[1][0].update(changes)
            normalize(bars, 6, 8, [(6, 7)])
            self.assertEqual(bars[0][0]['voice'], 2)
        normalize([previous, continuation], 6, 8, [(6, 7)])
        self.assertTrue(all(n['voice'] == 1 for n in previous + continuation))

    def test_missing_stem_before_a_shared_chord(self):
        bar = [note(0), note(1, length=2), note(3, 1), note(4), note(5, 1, direction='up'),
               note(5, 1, direction='up')]
        bar[2]['head']['stems'].clear()
        for index, change in [(1, dict(length=3)), (2, dict(tie_start=True)), (0, dict(rest=True)),
                              (3, dict(onset=3)), (4, dict(voice=2)), (5, dict(length=2)),
                              (5, dict(head=note(5)['head'])), (2, dict(head=note(3)['head']))]:
            with self.subTest(index=index, change=change):
                second = deepcopy(bar)
                second[index].update(change)
                before = deepcopy(second)
                normalize([second], 1, 3, [])
                self.assertEqual(second, before)
        normalize([bar], 1, 3, [])
        self.assertEqual([n['voice'] for n in bar], [1] * len(bar))

    def test_keep_the_rest_with_the_solo_line(self):
        normalize([self.line, self.entry], 6, 10, [(8, 9)])
        self.assertEqual([n['voice'] for n in self.entry], [1] * 4)

    def test_keep_a_page_tie(self):
        end = note(2, length=2, tie_start=True)
        end['head']['tie_out'] = True
        normalize([self.line, self.entry + [end]], 0, 10, [(8, 9)])
        self.assertEqual(end['voice'], 1)
        self.assertTrue(end['tie_start'] and end['head']['tie_out'])

    def test_protect_local_ties_and_divided_voices(self):
        for extra in ([note(2, tie_start=True)], [note(2, tie_stop=True)], [note(0, 1)], [rest(0, 1, 2)]):
            bar = self.entry + extra
            before = deepcopy(bar)
            normalize([self.line, bar], 2, 10, [(8, 9)])
            self.assertEqual(bar, before)

    def test_require_a_beamed_neighbor_and_a_piano_reduction(self):
        for prev, width, pairs in (([note(0, 1)], 10, [(8, 9)]), (self.line, 10, []), (self.line, 6, [(4, 5)])):
            normalize([prev, self.entry], 2, width, pairs)
            self.assertEqual([n['voice'] for n in self.entry], [2] * 4)

    def test_two_steps_above_a_tied_bass(self):
        for pitch, voices in [(5, [2, 1, 1]), (2, [2, 2, 2])]:
            prev = [note(0, 1, 4, place=3, slur_start=True), note(0, 2, 4, place=0, midi=50, tie_start=True)]
            bar = [note(0, 2, 2, place=0, midi=50, tie_stop=True), note(0, 2, 2, place=4),
                   note(2, 2, 2, place=pitch, slur_stop=True)]
            normalize([prev, bar], 7, 8, [(6, 7)])
            self.assertEqual([n['voice'] for n in bar], voices)

    def test_one_piano_rhythm_with_downstems(self):
        for index in [6, 7]:
            bar = [note(0, length=2, place=4), note(0, length=2, place=-3),
                   note(2, length=2, place=5), note(2, length=2, place=-2)]
            bar[1]['head']['stems'][0].update(x=101, end=48)
            line = [note(0, length=2, place=4), note(2, length=2, place=5)]
            normalize([bar, line], index, 8, [(6, 7)])
            self.assertEqual([n['voice'] for n in bar + line], [1] * 6)

    def test_rejected_tie_before_another_measure(self):
        for final, confirmed, voice in [(False, False, 1), (False, True, 2), (True, False, 2)]:
            bar = [note(0, length=2, place=2), note(2, length=2, place=3, tie_start=confirmed)]
            bar[1]['head'].update(tie_start=True, tie_out=True)
            normalize([bar] if final else [bar, [rest(0, 1, 4)]], 6, 8, [(6, 7)])
            self.assertEqual([n['voice'] for n in bar], [voice, voice])

    def test_separate_piano_stems_and_ties(self):
        for change in [dict(voice=1), dict(tie_start=True), dict(length=1), dict(rest=True),
                       dict(head=dict(stems=[dict(direction='down', x=112, end=46)]))]:
            bar = [note(0, length=2, place=4), note(0, length=2, place=-3), note(2, length=2, place=5)]
            bar[1].update(change)
            before = deepcopy(bar)
            normalize([bar], 6, 8, [(6, 7)])
            self.assertEqual(bar, before)

    def test_shared_chord_after_full_measure_rest(self):
        bar = [rest(0, 2, 2)] + self.chord
        normalize([[rest(0, 1, 4)], bar], 6, 8, [(6, 7)])
        self.assertEqual([n['voice'] for n in bar], [1, 1, 1])

    def test_keep_the_tied_chord_and_move_only_the_new_attack(self):
        for last in (self.chord, [note(2, 2, 2, 'up')]):
            first = [note(0, 2, 2, tie_stop=True), note(0, 2, 2, tie_stop=True)]
            before = deepcopy(first)
            normalize([[note(0, tie_start=True)], first + last], 8, 10, [(8, 9)])
            self.assertEqual(first, before)
            self.assertTrue(all(n['voice'] == 1 for n in last))

    def test_shared_chord_after_two_voices_end(self):
        first = [note(0, 1, 2, 'up', tie_stop=True), note(0, 2, 2, slur_stop=True)]
        before = deepcopy(first)
        normalize([self.line, first + self.chord], 8, 10, [(8, 9)])
        self.assertEqual(first, before)
        self.assertEqual([n['voice'] for n in self.chord], [1, 1])

    def test_step_from_the_upper_pitch_of_a_tied_chord(self):
        for pitch, voice in [(2, 1), (0, 2), (1, 2)]:
            bar = [note(0, 1, 2, place=3, tie_stop=True), note(0, 2, 2, place=-1, tie_stop=True),
                   note(2, 2, 2, place=pitch)]
            normalize([self.line, bar], 7, 8, [(6, 7)])
            self.assertEqual([n['voice'] for n in bar], [1, 2, voice])

    def test_lower_piano_staff_after_an_opening_tie(self):
        first = [note(0, tie_stop=True), note(0), note(1)]
        normalize([self.line, first + self.chord], 9, 10, [(8, 9)])
        self.assertEqual([n['voice'] for n in first + self.chord], [2, 2, 2, 1, 1])

    def test_opening_chord_before_upstems(self):
        bar = [note(0), note(0), note(1, 1), note(2, 1, 2, 'up'), note(2, 1, 2, 'up')]
        normalize([self.line, bar], 8, 10, [(8, 9)])
        self.assertEqual([n['voice'] for n in bar], [1] * 5)

    def test_protect_separate_stems_overlaps_and_ties(self):
        for change in (dict(head=dict(stems=[])), dict(length=3), dict(tie_start=True),
                       dict(slur_start=True), dict(voice=1), dict(rest=True)):
            bar = [rest(0, 2, 2)] + deepcopy(self.chord)
            bar[-1].update(change)
            before = deepcopy(bar)
            normalize([[rest(0, 1, 4)], bar], 8, 10, [(8, 9)])
            self.assertEqual(bar, before)
        for extra in (note(0, 1, 3), note(2, 2, 2, 'up'), note(2, 1, 2)):
            bar = sorted([note(0, 2, 2, tie_stop=True), note(0, 2, 2)] + self.chord + [extra],
                         key=lambda n: n['onset'])
            before = deepcopy(bar)
            normalize([self.line, bar], 8, 10, [(8, 9)])
            self.assertEqual(bar, before)
