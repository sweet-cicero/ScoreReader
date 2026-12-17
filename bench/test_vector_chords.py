"""Check displaced whole notes in digital scores."""
import unittest

from bench.audit_markings import check_exports
from bench.test_vector_accidentals import _page, _sign


class VectorChordTest(unittest.TestCase):
    def setUp(self):
        self.halves = [_sign('head half', 100, 117.5), _sign('head half', 140, 117.5)]
        self.stems = [dict(x=x, top=117.5, bottom=135) for x in (100, 140)]

    def notes(self, signs):
        result = _page(self.halves + signs, self.stems)
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        return sorted((n['voice'], n['onset'], n['length'], n['place'], n['alter']) for n in result['notes'])

    def test_whole_note_to_the_right_of_a_sharp_half_note(self):
        notes = self.notes([_sign('head whole', 106, 112.5, 8), _sign('sharp', 94, 117.5, 4),
                            _sign('natural', 134, 117.5, 4)])
        self.assertEqual(notes, [(1, 0, 4, -1, 0), (2, 0, 2, -3, 1), (2, 2, 2, -3, 0)])

    def test_unison_with_the_top_note_of_a_lower_chord(self):
        self.stems[0]['top'] = 100
        notes = self.notes([_sign('head whole', 91.5, 100, 8), _sign('head half', 100, 100)])
        self.assertEqual(notes, [(1, 0, 4, 4, 0), (2, 0, 2, -3, 0), (2, 0, 2, 4, 0), (2, 2, 2, -3, 0)])

    def test_separate_whole_note_between_two_half_notes(self):
        notes = self.notes([_sign('head whole', 120, 112.5, 8)])
        self.assertEqual([onset for _, onset, *_ in notes], [0, 2, 6])

    def test_barline_between_close_heads(self):
        notes = self.notes([_sign('head whole', 106, 112.5, 8), _sign('bar', 104, 120, 1)])
        self.assertEqual([onset for _, onset, *_ in notes], [0, 0, 4])


if __name__ == '__main__':
    unittest.main()
