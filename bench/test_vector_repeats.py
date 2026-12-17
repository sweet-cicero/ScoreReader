"""Check repeat barlines and the duration of the adjacent note."""
import io
import unittest

from bench.test_abc_roundtrip import assert_roundtrip, musicxml_to_parts, parse_abc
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
