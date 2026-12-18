"""Check repeat barlines and the duration of the adjacent note."""
import io
import unittest
from xml.etree import ElementTree

from bench.test_abc_roundtrip import (
    assert_abc_markings, assert_marking_roundtrip, assert_roundtrip, musicxml_to_parts, parse_abc,
)
from scorereader import vector_repeats
from scorereader.abc_export import to_abc
from scorereader.music import musicxml


def _pair(x, kind='dot'):
    return [dict(kind=kind, x=x, y=y, wide=4) for y in (46, 56)]


class RepeatBarlinesTest(unittest.TestCase):
    def setUp(self):
        self.staves = [dict(index=0, gap=10, middle=50)]

    def test_both_sides_of_a_shared_repeat(self):
        signs = _pair(92) + _pair(120, 'repeat dot')
        edges = vector_repeats.edges(self.staves, {0: [116, 100, 108]}, signs)
        self.assertEqual(edges[0], {(100, 'repeat_backward'), (116, 'repeat_forward')})
        self.assertTrue(all(s['kind'] == 'repeat dot' for s in signs))
        bars = [dict(notes=[dict(x=x, midi=60, onset=0, length=4, step='C', alter=0, octave=4, voice=1)],
                     clef='G', key=0, system=0) for x in (50, 150)]
        vector_repeats.attach(bars, edges[0])
        second = [dict(notes=[], pad_length=4, clef='F', key=0, system=0) for _ in bars]
        for pair in zip(bars, second):
            vector_repeats.share(pair)
        parts = [bars, second]
        restored = musicxml_to_parts(io.StringIO(musicxml(parts, names={})))[0]
        for first, last in restored:
            self.assertTrue(first['repeat_backward'])
            self.assertTrue(last['repeat_forward'])
        assert_roundtrip(parts, parse_abc(to_abc(parts, names={})))

    def test_augmentation_dots(self):
        for lines, dots in [([100], _pair(92)), ([100, 108], _pair(92)[:1]),
                            ([100, 108], _pair(69)), ([100, 108], [_pair(92)[0], _pair(94)[1]])]:
            self.assertFalse(vector_repeats.edges(self.staves, {0: lines}, dots)[0])
            self.assertTrue(all(s['kind'] == 'dot' for s in dots))

    def test_musicxml_count_on_all_parts(self):
        for label, at_start, count in [('3x', False, '3'), ('(x5)', False, '5'), ('Sing 3 times', True, '3'),
                                       ('Thrice', False, '3'), ('4 times:', False, '4'),
                                       ('(3 Times).', False, '3'), ('(Repeat three times)', False, '3'),
                                       ('SING THREE TIMES', True, '3'), ('Sing first part 3 times', True, '3'),
                                       ('3 times (Final time more majestic)', True, '3'),
                                       ('Sing Twice', True, '2'), ('[twice]', False, '2'),
                                       ('Sung four times', True, '4'), ('(twice)', False, '2'),
                                       ('Repeat two more times', False, None), ('First and second times', True, None),
                                       ('3 times on the feast', True, None)]:
            parts = [[dict(notes=[], clef=clef, key=0, pad_length=4, repeat_forward=True),
                      dict(notes=[], clef=clef, key=0, pad_length=4, repeat_backward=True)] for clef in ('G', 'F')]
            parts[0][0 if at_start else 1]['markings'] = [
                dict(mark='repeat', text=label, placement='above', onset=0 if at_start else 4, voice=1)]
            root = ElementTree.fromstring(musicxml(parts))
            self.assertEqual([e.get('times') for e in root.iter('repeat')], [None, count, None, count])
            self.assertEqual(root.findtext('.//words'), label)

    def test_conflicting_counts_stay_in_the_score_without_a_playback_count(self):
        bars = [dict(notes=[], clef='G', key=0, pad_length=4, repeat_forward=True, repeat_backward=True)]
        bars[0]['markings'] = [dict(mark='repeat', text=t, placement='above', onset=o, voice=1)
                               for t, o in [('Sing three times', 0), ('Twice', 4)]]
        root = ElementTree.fromstring(musicxml([bars]))
        self.assertEqual([n.text for n in root.iter('words')], ['Sing three times', 'Twice'])
        self.assertEqual([n.get('times') for n in root.iter('repeat')], [None, None])

    def test_printed_repeat_above_and_below_the_closing_barline(self):
        from bench.audit_markings import check_exports
        from scorereader import expression, markings

        staff = dict(x0=25, x1=600, rows=[100, 110, 120, 130, 140])
        for label, x, y, side in [('Thrice', 285, 82, 'above'), ('3 times:', 545, 161, 'below')]:
            words = [dict(x0=x + 25 * i, x1=x + 25 * i + 22, top=y - 7, bottom=y + 7, text=text)
                     for i, text in enumerate(label.split())]
            notes = [dict(x=215, onset=0, length=4, midi=60, step='C', alter=0, octave=4, voice=1)]
            bars = [dict(notes=notes, key=0, clef='G', repeat_backward=True)]
            if side == 'above':
                # The next attack is closer to the count than the preceding whole note.
                bars.append(dict(notes=[dict(notes[0], x=320)], key=0, clef='G'))
            count, = markings.attach([staff], {0: bars}, expression.vector(words, [staff]))
            self.assertEqual((count['text'], count['bar'], count['onset'], count['placement']), (label, 0, 4, side))
            self.assertEqual(check_exports([bars], {}), {})

    def test_musicxml_count_does_not_extend_to_the_next_repeat(self):
        bars = [dict(notes=[], clef='G', key=0, repeat_backward=True, pad_length=4) for _ in range(3)]
        bars[0]['markings'] = [dict(mark='repeat', text='3x', placement='above', onset=4, voice=1)]
        bars[2]['markings'] = bars[0]['markings']
        bars[2]['ending_stop'] = True
        root = ElementTree.fromstring(musicxml([bars]))
        self.assertEqual([e.get('times') for e in root.iter('repeat')], ['3', None, None])

    def test_reject_missing_repeat_barlines(self):
        note = dict(x=80, midi=60, onset=0, length=4, step='C', alter=0, octave=4, voice=1)
        parts = [[dict(notes=[note], clef='G', key=0, system=0, repeat_forward=True, repeat_backward=True)]]
        for direction, token in [('forward', '|:'), ('backward', ':|')]:
            damaged = musicxml(parts).replace(f'<repeat direction="{direction}"/>', '')
            with self.assertRaises(AssertionError):
                assert_marking_roundtrip(parts, musicxml_to_parts(io.StringIO(damaged))[0])
            with self.assertRaises(AssertionError):
                assert_abc_markings(parts, parse_abc(to_abc(parts).replace(token, '|')))
