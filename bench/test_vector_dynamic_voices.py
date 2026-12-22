"""Test the staff and voice of a printed dynamic."""
import unittest

from scorereader.dynamics import attach


def _staff(top, number=0, system=0, **kwargs):
    return dict(x0=10, x1=490, gap=10, lines=[top + n * 10 for n in range(5)],
                number=number, system=system, **kwargs)


def _note(x, onset, length, voice=1, **kwargs):
    return dict(x=x, onset=onset, length=length, voice=voice, **kwargs)


class VoiceTests(unittest.TestCase):
    def test_wedge_on_the_moving_part_across_the_barline(self):
        for voice, x in ((1, 149), (2, 149), (None, 149), (2, 157)):
            with self.subTest(lyric=voice, x=x):
                notes = [_note(70, 0, 4), *[_note(82 + j * 33, j, 1, 2) for j in range(4)]]
                if voice:
                    notes[voice - 1]['lyric'] = 'Sing'
                following = [_note(235 + j * 39, j, 1, part) for j in range(4) for part in (1, 2)]
                bars = {0: [dict(notes=notes), dict(notes=following)]}
                mark = dict(mark='diminuendo', x=x, x2=351, y=70)
                event, = attach([_staff(100, barlines=[10, 211, 490])], bars, [mark])
                self.assertEqual((event['bar'], event['onset'], event['end_bar'], event['end_onset']), (0, 2, 1, 3))
                self.assertEqual(event['voice'], 2 if voice == 2 and x == 149 else 1)
                for bar in bars[0]:
                    self.assertEqual([m['voice'] for m in bar['dynamics']], [event['voice']])

    def test_lyric_under_a_whole_note(self):
        notes = [_note(80, 0, 4), _note(80, 0, 2, 2), _note(160, 2, 1, 2), _note(200, 3, 1, 2)]
        for text, voice in (('rep', 2), ('', 1)):
            notes[2]['lyric'] = text
            for mark in (dict(mark='cresc.'), dict(mark='diminuendo', x2=200)):
                level, = attach([_staff(100)], {0: [dict(notes=notes)]}, [dict(mark, x=160, y=70)])
                self.assertEqual((level['voice'], level['onset']), (voice, 2))

    def test_wedge_over_the_end_of_a_shared_syllable(self):
        mark = dict(mark='diminuendo', x=118, x2=175, y=70)
        for lyric, voice in (('', 1), ('be', 2)):
            notes = [_note(80, 0, 1, lyric='Might'), _note(80, 0, 0.5, 2), _note(124, 0.5, 0.5, 2, lyric=lyric),
                     _note(165, 1, 1, lyric='y,'), _note(165, 1, 1, 2)]
            event, = attach([_staff(100)], {0: [dict(notes=notes)]}, [mark])
            self.assertEqual((event['voice'], event['onset'], event['end_onset']), (voice, 0.5, 1))

    def test_separate_upper_and_lower_wedges(self):
        notes = [_note(x, t, length, v) for x, t, length in ((80, 0, 1.5), (140, 1.5, 0.5),
                                                              (185, 2, 2)) for v in (1, 2)]
        marks = [dict(mark='diminuendo', x=80, x2=185, y=70), dict(mark='diminuendo', x=140, x2=185, y=165)]
        bars = [dict(notes=notes)]
        result = attach([_staff(100)], {0: bars}, marks)
        self.assertEqual([(m['voice'], m['onset']) for m in result], [(1, 0), (2, 1.5)])
        self.assertEqual(sorted(m['voice'] for m in bars[0]['dynamics']), [1, 1, 2, 2])

    def test_opposite_wedges_during_a_sustained_lower_note(self):
        for length, voice in ((3, 2), (1, 1)):
            with self.subTest(lower_duration=length):
                notes = [_note(80, 0, length, 2), _note(80, 0, 1), _note(130, 1, 1),
                         _note(180, 2, 1), _note(230, 3, 1), _note(230, 3, 1, 2)]
                marks = [dict(mark='diminuendo', x=130, x2=230, y=70),
                         dict(mark='crescendo', x=130, x2=230, y=160)]
                bars = [dict(notes=notes)]
                result = attach([_staff(100)], {0: bars}, marks)
                self.assertEqual([(m['voice'], m['onset']) for m in result], [(1, 1), (voice, 1)])
                rise = [d for d in bars[0]['dynamics'] if d['mark'].startswith('crescendo')]
                self.assertEqual([(d['voice'], d['onset']) for d in rise], [(voice, 1), (voice, 3)])

    def test_shared_fall_on_a_tied_chord(self):
        staves = [_staff(100), _staff(250, 1)]
        bars = {}
        for i in (0, 1):
            notes = [_note(80, 0, 4, tie_stop=True), _note(80, 0, 3, 2), _note(180, 3, 1, 2)]
            bars[i] = [dict(notes=notes)]
        marks = [dict(mark='diminuendo', x=80, x2=190, y=70), dict(mark='diminuendo', x=80, x2=176, y=310)]
        result = attach(staves, bars, marks)
        self.assertEqual([(m['voice'], m['end_onset']) for m in result], [(1, 3), (1, 3)])

    def test_bass_entry_while_the_upper_part_rests(self):
        staves = [_staff(100), _staff(235, 1)]
        upper = dict(notes=[_note(80, 0, 1, rest=True), _note(140, 1, 1)])
        lower = dict(notes=[_note(80, 0, 2, 2), _note(200, 2, 1, 2)])
        opening = dict(notes=[_note(20, 0, 1), _note(20, 0, 1, 2)])
        bars = {0: [opening.copy(), upper], 1: [opening.copy(), lower]}
        result, = attach(staves, bars, [dict(mark='p', x=85, y=160)])
        self.assertEqual((result['staff'], result['placement'], result['voice'], result['onset']), (1, 'above', 2, 0))

    def test_wedge_over_a_singing_part(self):
        staves = [_staff(100, rest_x=[120, 195]), _staff(256, 1)]
        upper = dict(notes=[_note(50, 0, 1), _note(265, 1, 1)])
        lower = dict(notes=[_note(110, 0, 1.5), _note(158, 1.5, 0.5), _note(210, 2, 1)])
        result, = attach(staves, {0: [upper], 1: [lower]}, [dict(mark='crescendo', x=102, x2=210, y=166)])
        self.assertEqual((result['staff'], result['placement'], result['end_onset']), (1, 'above', 2))

    def test_new_syllable_after_a_sustained_upper_note(self):
        before = [_note(80, 0, 4, lyric='ty'), _note(80, 0, 2, 2), _note(140, 2, 2, 2)]
        after = [_note(230, 0, 2, lyric='for'), _note(230, 0, 2, 2)]
        staves = [_staff(100, barlines=[10, 190, 490])]
        bars = {0: [dict(notes=before), dict(notes=after)]}
        result, = attach(staves, bars, [dict(mark='mp', x=166, y=165)])
        self.assertEqual((result['bar'], result['voice'], result['onset']), (1, 1, 0))
