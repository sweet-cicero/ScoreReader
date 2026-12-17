"""Check a single melody between divided choral passages."""
from copy import deepcopy
import unittest

from scorereader.music import normalize_choral_voice


class ChoralPassageTest(unittest.TestCase):
    def note(self, midi, voice, onset, length):
        stems = [] if length == 4 else [dict(direction='down' if voice == 2 else 'up')]
        return dict(midi=midi, voice=voice, onset=onset, length=length, place=1, head=dict(stems=stems))

    def setUp(self):
        self.notes = [self.note(72, 2, 0, 2), self.note(72, 2, 2, 2)]
        self.rests = [dict(voice=v, onset=3, length=1, rest=True) for v in (1, 2)]
        self.unison = [self.note(72, v, 0, 1) for v in (1, 2)]
        self.chord = [self.note(76, 1, 0, 4), self.note(72, 2, 0, 4)]

    def test_rest_to_unison(self):
        normalize_choral_voice([self.rests, self.notes, self.unison], 2, 6)
        self.assertEqual([n['voice'] for n in self.notes], [1, 1])
        self.assertEqual([n['voice'] for n in self.unison], [1, 2])

    def test_independent_voices(self):
        for change in (dict(midi=69), dict(onset=1), dict(tie_stop=True), dict(place=-1),
                       dict(rest=True), dict(head=dict(stems=[]))):
            with self.subTest(change=change):
                notes = deepcopy(self.notes)
                notes[-1].update(change)
                normalize_choral_voice([self.rests, notes, self.unison], 2, 6)
                self.assertEqual([n['voice'] for n in notes], [2, 2])

    def test_melody_between_whole_chords(self):
        bars = [self.chord, self.notes, [self.note(74, 2, 0, 2), self.note(76, 2, 2, 2)], deepcopy(self.chord)]
        normalize_choral_voice(bars, 0, 6)
        self.assertEqual([[n['voice'] for n in bar] for bar in bars], [[1, 2], [1, 1], [1, 1], [1, 2]])

    def test_protect_piano_and_ties(self):
        bars = [self.chord, self.notes, deepcopy(self.chord)]
        normalize_choral_voice(bars, 4, 6)
        self.assertEqual([n['voice'] for n in self.notes], [2, 2])
        self.chord[0]['tie_start'] = True
        normalize_choral_voice(bars, 2, 6)
        self.assertEqual([n['voice'] for n in self.notes], [2, 2])


class OpeningOctaveTest(unittest.TestCase):
    def octave(self, low, voice, onset=0):
        direction = 'up' if voice == 1 else 'down'
        notes = []
        for midi in (low, low + 12):
            head = dict(staff_ref=dict(space=20), stems=[dict(direction=direction, x=50, end=112)])
            notes.append(dict(midi=midi, voice=voice, onset=onset, length=1, head=head))
        return notes

    def setUp(self):
        self.start = self.octave(46, 2)
        self.stop = self.octave(46, 2)
        self.after = self.octave(41, 1, 1)
        for a, b in zip(self.start, self.stop):
            a['tie_start'] = b['tie_stop'] = True

    def test_keep_tied_chords_together(self):
        self.stop[0]['head']['stems'][0]['x'] += 3
        normalize_choral_voice([self.start, self.stop + self.after], 3, 4)
        self.assertEqual([n['voice'] for n in self.start + self.stop], [1] * 4)
        self.assertTrue(all(n['tie_start'] for n in self.start))
        self.assertTrue(all(n['tie_stop'] for n in self.stop))

    def test_keep_independent_notes(self):
        for change in (dict(midi=44), dict(tie_stop=False), dict(onset=1), dict(voice=1),
                       dict(head=dict(stems=[dict(direction='down', x=59, end=112)]))):
            with self.subTest(change=change):
                stop = deepcopy(self.stop)
                stop[0].update(change)
                normalize_choral_voice([self.start, stop + self.after], 3, 4)
                self.assertEqual([n['voice'] for n in self.start], [2, 2])
