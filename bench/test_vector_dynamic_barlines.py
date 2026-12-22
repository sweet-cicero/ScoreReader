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

    def test_diminuendo_over_a_held_chord_before_a_new_section(self):
        fall = dict(mark='diminuendo', staff=0, x=54, x2=119, y=76)
        level = dict(mark='p', x=185, y=76)
        for edges, target in [([160, 165], (0, 3)), ([160], (1, 0)), ([160, 161], (1, 0))]:
            self.staff['barlines'] = edges + [300]
            bars = [_bar((50, 0, 3, 1), (50, 0, 3, 2)), _bar((190, 0, 1, 1), (240, 1, 2, 1))]
            wedge, piano = attach(self.staves, {0: bars}, [fall, level])
            self.assertEqual((wedge['end_bar'], wedge['end_onset']), target)
            self.assertEqual((piano['bar'], piano['onset']), (1, 0))
            stop, = [m for m in bars[target[0]]['dynamics'] if m['mark'] == 'diminuendo-stop']
            self.assertEqual(stop['onset'], target[1])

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

    def test_hairpin_stops_before_a_repeat_or_ending(self):
        for field in ('ending_start', 'repeat_backward', 'repeat_forward', 'ending_stop', None):
            with self.subTest(field=field):
                bars = [_bar((50, 0, 2, 1), (110, 2, 1, 1)), _bar((180, 0, 4, 1))]
                if field:
                    side = int(field in ('repeat_forward', 'ending_start'))
                    bars[side][field] = '1' if field == 'ending_start' else True
                event = self.event(_rise(0, 95, 178), *bars)
                self.assertEqual((event['end_bar'], event['end_onset']), (1, 0))
                stops = [(i, d['onset']) for i, b in enumerate(bars) for d in b.get('dynamics', ())
                         if d['mark'] == 'crescendo-stop']
                self.assertEqual(stops, [(0, 3)] if field else [(1, 0)])

    def test_hairpin_over_the_final_sustained_note(self):
        bars = [_bar((50, 0, 2, 1), (117, 2, 1, 1)), _bar((180, 0, 3, 1))]
        result = self.event(_rise(0, 139, 270), *bars)
        self.assertEqual((result['bar'], result['onset'], result['end_bar'], result['end_onset']), (1, 0, 1, 3))
        result = self.event(_rise(0, 139, 181), *bars)
        self.assertEqual((result['bar'], result['onset'], result['end_bar'], result['end_onset']), (0, 2, 1, 0))


if __name__ == '__main__':
    unittest.main()
