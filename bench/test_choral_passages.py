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
