"""Check alternating rests on two staves when one voice rests for the full bar."""
import unittest

from bench.audit_markings import check_exports, check_split
from scorereader import vector


def _score(whole_y=164, bass_x=80, closing_x=150):
    staves = [dict(x0=30, x1=280, lines=[top + i * 6 for i in range(5)], gap=6)
              for top in (80, 170)]
    lines = [dict(x=30, top=80, bottom=194)]
    signs = [
        dict(kind='head half', x=80, y=89, wide=6, size=24),
        dict(kind='head half', x=80, y=101, wide=6, size=24),
        dict(kind='rest 2', x=closing_x, y=89, wide=6, size=24),
        dict(kind='rest 2', x=bass_x, y=200, wide=6, size=24),
        dict(kind='dynamic mf', x=210, y=154, wide=9, size=24),
    ]
    lines.extend([dict(x=86, top=68, bottom=89), dict(x=80, top=101, bottom=122)])
    if whole_y is not None:
        signs.append(dict(kind='rest 4', x=145, y=whole_y, wide=6, size=24))
    for x in (148, 190):
        signs.append(dict(kind='head black', x=x, y=176, wide=6, size=24))
        lines.append(dict(x=x, top=176, bottom=197))
    return vector._read(staves, signs, [], lines, [], [], '')


class PairedRestTest(unittest.TestCase):
    def test_bass_enters_when_the_upper_chord_ends(self):
        result = _score()
        upper, lower = [part[0] for part in result['parts']]
        self.assertEqual([(n['voice'], n['onset']) for n in lower['notes']], [(2, 2), (2, 3)])
        self.assertEqual([(r['voice'], r['onset'], r['length']) for r in lower['rests']], [(2, 0, 2)])
        self.assertEqual([(r['onset'], r['length']) for r in upper['rests']], [(2, 2)])
        self.assertEqual([(m['mark'], m['voice'], m['onset']) for m in result['dynamics']], [('mf', 2, 3)])
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_offset_rest_needs_a_silent_voice_and_two_aligned_attacks(self):
        for options in (dict(whole_y=None), dict(whole_y=200), dict(bass_x=95), dict(closing_x=165)):
            with self.subTest(**options):
                upper, lower = [part[0] for part in _score(**options)['parts']]
                self.assertFalse(upper.get('rests'))
                self.assertFalse(lower.get('rests'))
                self.assertEqual([n['onset'] for n in lower['notes']], [0, 1])

    def test_offset_opening_rest_requires_one_active_voice(self):
        upper = dict(notes=[dict(x=150, onset=0, length=2, voice=v) for v in (1, 2)])
        lower = dict(notes=[dict(x=80, onset=0, length=2, voice=1)])
        parts = [(dict(index=i, gap=6), bar, []) for i, bar in enumerate((upper, lower))]
        printed = {0: {80: 2}, 1: {150: 2}}
        vector._paired_pauses(parts, {1: printed[1]}, printed, {0: printed[0]})
        self.assertFalse(upper.get('rests'))
        self.assertFalse(lower.get('rests'))
        upper['notes'].pop()
        vector._paired_pauses(parts, {1: printed[1]}, printed, {0: printed[0]})
        self.assertEqual(upper['notes'][0]['onset'], 2)
        self.assertEqual(lower['rests'][0]['onset'], 2)
