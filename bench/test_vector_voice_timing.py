"""Check the durations and voices of simultaneous printed notes."""
import unittest
from fractions import Fraction

from scorereader.music import build_staff
from scorereader.vector_voices import align


def _note(x, place, voice, length=1, **head):
    stem = None if head.get('whole') else x + (5 if voice == 1 else -5)
    return dict(x=x, place=place, voice=voice, length=Fraction(length), stem_x=stem, head=head)


def _chord(x, length=1):
    return [_note(x, 3, 1, length), _note(x, -3, 2, length)]


def _read(bar):
    align([bar], 10)
    return build_staff({}, [], [], 'G', 0, 10, [bar])[0]


class VectorVoiceTiming(unittest.TestCase):
    def test_a_divided_unison_keeps_the_whole_note_and_both_halves(self):
        for voice in (1, 2):
            with self.subTest(voice=voice):
                side = 1 if voice == 2 else -1
                start = [_note(60, 3 * side, 3 - voice, 2), _note(63, 0, voice, 4, whole=True)]
                bar = [_chord(20), start, [_note(80, 0, voice, 2)], _chord(130, 2), _chord(170)]
                notes = _read(bar)
                self.assertEqual([(n['onset'], n['length']) for n in notes if n['voice'] == 3], [(1, 4)])
                for moving in (1, 2):
                    self.assertEqual([n['onset'] for n in notes if n['voice'] == moving], [0, 1, 3, 5])

    def test_accidental_after_the_unison_keeps_its_beat_in_both_exports(self):
        import io
        from bench.test_abc_roundtrip import musicxml_to_parts, parse_abc
        from scorereader.abc_export import to_abc
        from scorereader.music import explode_voices, musicxml

        start = [_note(60, 3, 1, 2), _note(63, 0, 2, 4, whole=True)]
        last = [_note(130, 2, 1, 2, sign=1), _note(130, -4, 2, 2)]
        lower = _read([start, [_note(80, 0, 2, 2)], last])
        parts = [[dict(clef='G', key=0, notes=_read([_chord(60, 2), _chord(130, 2)]))],
                 [dict(clef='F', key=0, notes=lower)]]
        for split in (False, True):
            with self.subTest(split=split):
                score = explode_voices(parts)[0] if split else parts
                written = musicxml_to_parts(io.StringIO(musicxml(score)))[0]
                abc = parse_abc(to_abc(score), strict_meter=False)['voices']
                xml_notes = [(n['onset'], n['length'], n['alter']) for p in written for n in p[0]['notes']]
                abc_notes = [(e['onset'], e['length'], n['alter']) for v in abc.values()
                             for e in v['bars'][0]['events'] for n in e['notes']]
                for notes in (xml_notes, abc_notes):
                    self.assertEqual(notes.count((0, 4, 0)), 1)
                    self.assertEqual(notes.count((2, 2, 1)), 1)
                    self.assertEqual(len(notes), 9)

    def test_a_whole_note_needs_a_second_head_at_the_same_pitch(self):
        for x, place in ((80, -1), (115, 0)):
            start = [_note(60, 3, 1, 2), _note(63, 0, 2, 4, whole=True)]
            bar = [start, [_note(x, place, 2, 2)], _chord(150, 2)]
            self.assertFalse(any(n['voice'] == 3 for n in _read(bar)))

    def test_upper_quarter_moves_during_lower_half_note(self):
        for duration in (1, 2):
            with self.subTest(duration=duration):
                chord = [_note(20, 3, 1), _note(20, -2, 2, duration)]
                bar = [chord, [_note(50, 2, 1), _note(67, -1, 2)],
                       [_note(67, 1, 1), _note(84, -2, 2)], [_note(84, 0, 1)]]
                events = _read(bar)
                if duration == 2:
                    self.assertEqual([n['onset'] for n in events], [0, 0, 1, 2, 2, 3, 3])
                else:
                    self.assertEqual([len(col) for col in bar], [2, 2, 2, 1])

    def test_lower_whole_under_dotted_whole(self):
        for length in (2, 3):
            with self.subTest(length=length):
                first = [_note(20, 4, 1, 6, whole=True, dot=True), _note(20, 0, 2, length)]
                lower = _note(55, -3, 1, 4, whole=True)
                events = _read([first, [lower], _chord(110)])
                self.assertEqual(lower['voice'], 2 if length == 2 else 1)
                self.assertEqual(events[-1]['onset'], 6 if length == 2 else 10)

    def test_dot_on_lower_chord(self):
        for length in (1, 3):
            with self.subTest(length=length):
                high = _note(20, 4, 1, 6, whole=True, dot=True)
                first = [high, _note(21, 2, 2, 1.5, dot=True), _note(21, 0, 2, 1.5, dot=True)]
                bar = [first, [_note(40, 1, 2, 0.5)], [_note(56, 2, 2)], [_note(75, 0, 2, length)], _chord(95)]
                events = _read(bar)
                self.assertEqual(bool(high['head'].get('dot')), length == 3)
                self.assertEqual(events[-1]['onset'], 3 + length)

    def test_two_adjacent_upper_eighths_on_one_beat(self):
        for pitch in (1, -1):
            with self.subTest(pitch=pitch):
                chord = [_note(80, 2, 1, 0.5), _note(92, -3, 2, 0.5)]
                events = _read([chord, [_note(92, pitch, 1, 0.5)], _chord(135, 0.5), _chord(170)])
                self.assertEqual(events[-1]['onset'], 1 if pitch == 1 else 1.5)

    def test_lower_quarter_starts_with_dotted_eighth(self):
        first = [_note(15, 4, 1, 1.5), _note(15, 0, 2, 2)]
        close = [_note(65, 4, 1, 0.5), _note(82, -2, 2)]
        events = _read([first, close, [_note(82, 3, 1, 0.75)], [_note(105, 2, 1, 0.25)], _chord(130)])
        self.assertEqual([n['onset'] for n in events if n['x'] == 82], [2, 2])
        self.assertEqual(events[-1]['onset'], 3)

    def test_downstem_line_between_chords(self):
        for tied in (True, False):
            with self.subTest(tied=tied):
                run = [_note(40 + i * 20, i % 2, 2) for i in range(6)]
                for note in run[::2]:
                    note['voice'] = 1
                run[0]['head']['tie_stop'] = tied
                first = [_note(20, p, 2) for p in (-3, 4)]
                last = [_note(160, p, 2) for p in (-2, 5)]
                align([[first, *[[n] for n in run], last]], 10)
                self.assertEqual([n['voice'] for n in run], [1, 2] * 3 if tied else [1] * 6)
                self.assertEqual([n['voice'] for n in first + last], [2] * 4)
