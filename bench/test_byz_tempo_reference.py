"""Check independent labels for Byzantine tempo signs."""
import unittest

from bench.byz_tempo_reference import tempo_marks
from bench.compare_markings import compare


def _sign(gid=89, font='EZ Special-I', **options):
    return dict(font=font, chars=[(0xfffd, gid, (10, 36), (10, 20, 22, 36))], **options)


def _number(text='150', top=17):
    return dict(font='EZOmega', chars=[
        (ord(c), 0, (x, top + 10), (x, top, x + 5, top + 10))
        for c, x in zip(text, range(26, 26 + len(text) * 5, 5))])


def _neumes(top, count=4, left=0):
    return dict(font='ABCDEF+EZPsaltica', chars=[
        (0xf033, 11, (x, top + 10), (x, top, x + 9, top + 10))
        for x in range(left, left + 10 * count, 10)])


class ByzantineTempoReferenceTest(unittest.TestCase):
    def test_neanes_type3_uses_the_glyph_id_and_baseline(self):
        char = (0xe124, 136, (10, 36), (10, 24, 22, 40))
        span = dict(font='Type3 (48 0 R)', chars=[char])
        sign, = tempo_marks([span])
        self.assertEqual((sign['mark'], sign['text'], sign['y']), ('agogi-mesi', '𝂞', 28))
        self.assertEqual(tempo_marks([dict(span, font='Times'), _sign(136), _sign(136, 'Type3 (1 0 R)')]), [])

    def test_regular_font_suffix_on_sign_and_melody(self):
        neumes = dict(_neumes(20, left=25), font='ABCDEF+EZ-Psaltica-Regular')
        sign = _sign(46, font='ABCDEF+EZ-Special-I-Regular')
        mark, = tempo_marks([sign, neumes])
        self.assertEqual((mark['mark'], mark['onset']), ('agogi-gorgoteri', 0))
        self.assertEqual(tempo_marks([_sign(46, font='EZ-Special-II-Regular')]), [])

    def test_glyphs_without_digits(self):
        for gid, text in zip((47, 92, 45, 89, 44, 46), '𝂚𝂛𝂜𝂝𝂟𝂠'):
            mark, = tempo_marks([_sign(gid)])
            self.assertEqual((mark['text'], mark['x'], mark['y']), (text, 16, 28))

    def test_separate_number_and_overprint(self):
        marks = tempo_marks([_number(), _sign(), _sign(), _number()])
        expected = [dict(mark='metronome', text='♩ = 150', x=25.5, y=22)]
        self.assertEqual(compare(expected, marks), ([], []))

    def test_opening_tempo_above_first_melody(self):
        mark, = tempo_marks([_neumes(60), _sign(), _number()])
        self.assertEqual((mark['staff'], mark['bar'], mark['voice'], mark['onset'], mark['placement']),
                         (0, 0, 1, 0, 'above'))

    def test_opening_sign_next_to_a_martyria(self):
        pitch = dict(font='EZPsaltica', chars=[(0xf076, 77, (24, 35), (24, 25, 34, 35))])
        mark, = tempo_marks([_sign(), pitch, _neumes(60)])
        self.assertEqual((mark['mark'], mark['onset']), ('agogi-metria', 0))

    def test_sign_before_the_first_neume(self):
        mark, = tempo_marks([_sign(), _neumes(20, left=25)])
        self.assertEqual(mark['onset'], 0)

    def test_uncertain_opening_keeps_only_the_position_and_text(self):
        for music in ([], [_neumes(10), _neumes(60)], [_neumes(20)], [_neumes(60, 1)] * 4):
            mark, = tempo_marks([_sign(), _number(), *music])
            self.assertNotIn('onset', mark)
        mark, = tempo_marks([_sign(), _neumes(20)])
        self.assertNotIn('onset', mark)

    def test_number_on_another_line_and_year(self):
        for number in (_number(top=38), _number('2024')):
            mark, = tempo_marks([_sign(44), number])
            self.assertEqual(mark['mark'], 'agogi-gorgi')

    def test_unknown_subset_needs_a_number(self):
        sign = _sign(font='ABCDEF+X1234ABCD')
        self.assertEqual(tempo_marks([sign]), [])
        mark, = tempo_marks([sign, _number('92')])
        self.assertEqual((mark['mark'], mark['text']), ('metronome', '♩ = 92'))

    def test_invisible_or_unrelated_print(self):
        spans = [_sign(type=3), _sign(opacity=0), _sign(font='Times'), _sign(88), _number()]
        self.assertEqual(tempo_marks(spans), [])


if __name__ == '__main__':
    unittest.main()
