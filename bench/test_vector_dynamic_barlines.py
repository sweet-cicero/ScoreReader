"""Check printed dynamics near barlines and repeats."""
import unittest

from bench.test_vector_tips import _bar, _rise, _staves
from scorereader.dynamics import attach


class VectorDynamicBarlineTest(unittest.TestCase):
    def setUp(self):
        self.staves = _staves(1)
        self.staff = self.staves[0]
        self.staff['barlines'] = [160, 300]

    def event(self, mark, *bars):
        result, = attach(self.staves, {0: list(bars)}, [mark])
        return result

    def test_level_before_a_forward_repeat(self):
        bars = [_bar((65, 0, 4, 1)), _bar((205, 0, 3, 1))]
        level = dict(mark='mf', x=130, y=76)
        self.assertEqual(self.event(level, *bars)['bar'], 0)
        self.staff['repeat_edges'] = [(164, 'repeat_forward')]
        self.assertEqual(self.event(level, *bars)['bar'], 1)

    def test_level_inside_a_sustained_chord_before_a_double_barline(self):
        self.staff['barlines'] = [160, 165, 300]
        bars = [_bar((50, 0, 3, 1)), _bar((190, 0, 1, 1), (230, 1, 1, 1))]
        self.assertEqual(self.event(dict(mark='p', x=121, y=76), *bars)['bar'], 0)
        self.assertEqual(self.event(dict(mark='mp', x=161, y=76), *bars)['bar'], 1)

    def test_instruction_that_starts_on_the_first_downbeat(self):
        bars = [_bar((45, 0, 2, 1), (100, 2, 2, 1)), _bar((180, 0, 3, 1))]
        word = dict(mark='cresc.', text='poco a poco cresc.', x=148, y=76, box=[44, 70, 169, 82])
        self.assertEqual(self.event(word, *bars)['bar'], 0)
        word.update(text='cresc.', box=[127, 70, 169, 82])
        self.assertEqual(self.event(word, *bars)['bar'], 1)

    def test_hairpin_from_the_pickup_to_the_downbeat(self):
        result = self.event(_rise(0, 146, 208), _bar((140, 0, 1, 1)), _bar((195, 0, 3, 1)))
        self.assertEqual((result['bar'], result['end_bar'], result['end_onset']), (0, 1, 0))

    def test_hairpin_over_the_final_sustained_note(self):
        bars = [_bar((50, 0, 2, 1), (117, 2, 1, 1)), _bar((180, 0, 3, 1))]
        result = self.event(_rise(0, 139, 270), *bars)
        self.assertEqual((result['bar'], result['onset'], result['end_bar'], result['end_onset']), (1, 0, 1, 3))
        result = self.event(_rise(0, 139, 181), *bars)
        self.assertEqual((result['bar'], result['onset'], result['end_bar'], result['end_onset']), (0, 2, 1, 0))


if __name__ == '__main__':
    unittest.main()
