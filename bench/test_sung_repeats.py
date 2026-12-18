"""Check sung repeat counts between systems and below titles."""
import unittest

from scorereader import expression, markings


def _words(text, left, top):
    return [dict(text=token, x0=left + i * 20, x1=left + i * 20 + 18, top=top, bottom=top + 10)
            for i, token in enumerate(text.split())]


def _staff(x, top):
    return dict(x0=x, x1=550, lines=[top + i * 6 for i in range(5)])


def _bar(first):
    return dict(notes=[dict(x=first + 22 * i, onset=i, length=1) for i in range(2)])


class SungRepeatTest(unittest.TestCase):
    def test_forward_repeat_below_the_count(self):
        staves = [_staff(130, 100), dict(_staff(90, 170), repeat_edges=[(135, 'repeat_forward')])]
        words = _words('Sing three times', 90, 137)
        signs = expression.vector(words, staves)
        count, = markings.attach(staves, {0: [_bar(190)], 1: [_bar(150)]}, signs)
        self.assertEqual((count['staff'], count['placement'], count['onset']), (1, 'above', 0))

    def test_count_below_a_title(self):
        staves = [_staff(100, 170)]
        text = '(Sung three times on the Feast)'
        words = _words(text, 155, 144)
        signs = expression.vector(words, staves)
        count, = markings.attach(staves, {0: [_bar(140)]}, signs)
        self.assertEqual((count['text'], count['onset']), (text, 0))

    def test_count_beside_an_ison_above_a_later_section(self):
        staves = [_staff(90, 80), _staff(90, 180)]
        words = _words('D (sung three times)', 125, 163)
        signs = expression.vector(words, staves)
        count, = markings.attach(staves, {0: [_bar(134)], 1: [_bar(134)]}, signs)
        self.assertEqual((count['text'], count['staff'], count['onset']), ('(sung three times)', 1, 0))
        self.assertEqual(expression.without_markings(words, signs), words[:1])
        prose = _words('verse D (sung three times)', 105, 163)
        self.assertFalse(expression.vector(prose, staves))

    def test_count_at_an_interior_repeat(self):
        staves = [dict(_staff(100, 170), repeat_edges=[(194, 'repeat_forward')])]
        words = _words('(Sung three times)', 155, 144)
        signs = expression.vector(words, staves)
        count, = markings.attach(staves, {0: [_bar(140), _bar(205)]}, signs)
        self.assertEqual((count['bar'], count['onset']), (1, 0))

    def test_count_far_above_the_repeat(self):
        staves = [_staff(90, 100), dict(_staff(90, 240), repeat_edges=[(135, 'repeat_forward')])]
        sign, = expression.vector(_words('Sing three times', 90, 137), staves)
        self.assertEqual(sign['staff'], 0)
