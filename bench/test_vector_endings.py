"""Check numbered endings on vector scores."""
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scorereader import vector, vector_endings


def _path(*points, curved=False):
    xs, ys = zip(*points)
    return dict(x0=min(xs), x1=max(xs), top=min(ys), bottom=max(ys), pts=points, linewidth=0.35,
                path=[('m', points[0]), *[('c' if curved else 'l', p) for p in points[1:]]], stroke=True, fill=False)


def _word(text, left, y=88):
    return dict(text=text, x0=left, x1=left + 4 * len(text), top=y - 4, bottom=y + 4)


def _read(paths, words, rows=(100,), choir=False, rest=False):
    lines, signs = [], []
    for top in rows:
        lines.extend(_path((20, y), (300, y)) for y in range(top, top + 21, 5))
        lines.extend(_path((x, top), (x, top + 20)) for x in (100, 200, 300))
        signs.append(dict(kind='clef G', x=24, y=top + 15, size=20, wide=10))
        notes = (48, 220) if rest else (48, 120, 155, 220)
        signs.extend(dict(kind='head whole', x=x, y=top + 10, size=20, wide=7) for x in notes)
        if rest:
            signs.append(dict(kind='rest 4', x=145, y=top + 5, size=20, wide=7))
    if choir:
        lines.append(_path((20, rows[0]), (20, rows[-1] + 20)))
    lines.extend(p for p in paths if len(p['pts']) == 2)
    curves = [p for p in paths if len(p['pts']) > 2]
    page = SimpleNamespace(chars=[], lines=lines, curves=curves, rects=[], width=330, height=400)
    with (patch('pdfplumber.open', return_value=nullcontext(SimpleNamespace(pages=[page]))),
          patch.object(vector, '_signs', return_value=(signs, [], set())),
          patch.object(vector, 'extract_decoded_pdf_words', return_value=(words, []))):
        return vector.read_pdf_page('score.pdf', 1)


def _edges(part):
    return [(i, bar.get('ending_start'), bar.get('ending_num'), bar.get('ending_stop'))
            for i, bar in enumerate(part) if any(key.startswith('ending_') for key in bar)]


class VectorEndingsTest(unittest.TestCase):
    def test_split_bracket_over_two_measures_and_both_parts(self):
        paths = [_path((100, 95), (100, 80), (200, 80)), _path((300, 95), (300, 80), (200.4, 80))]
        words = [_word('1,', 105), _word('2,', 115), _word('3', 125)]
        parts = _read(paths, words, (100, 170), choir=True)['parts']
        self.assertEqual(len(parts), 2)
        for part in parts:
            self.assertEqual(_edges(part), [(1, '1,2,3', None, None), (2, None, '1,2,3', True)])

    def test_number_before_a_short_right_hook(self):
        paths = [_path((120, 88), (300, 88), (300, 90.5))]
        for text in ('1-3.', '1–3.'):
            with self.subTest(text=text):
                part, = _read(paths, [_word(text, 101)])['parts']
                self.assertEqual(_edges(part), [(1, '1,2,3', None, None), (2, None, '1,2,3', True)])

    def test_adjacent_endings_with_a_shared_hook(self):
        paths = [_path((100, 95), (100, 80), (200, 80), (200, 95)), _path((200, 95), (200, 80), (300, 80))]
        words = [_word('1.,', 106), _word('2.', 120), _word('3.', 206)]
        part, = _read(paths, words)['parts']
        self.assertEqual(_edges(part), [(1, '1,2', '1,2', True), (2, '3', '3', True)])
        self.assertFalse(any(bar.get('repeat_backward') for bar in part))

    def test_first_ending_and_final_heading(self):
        words = [_word('First', 106), _word('ending', 128), _word('Final', 207), _word('ending', 229)]
        paths = [_path((100, 95), (100, 80)), _path((100, 80), (199, 80)), _path((201, 95), (201, 80), (300, 80))]
        score = _read(paths, words)
        self.assertEqual(_edges(score['parts'][0]), [(1, '1', '1', True)])
        self.assertEqual([(m['text'], m['bar'], m['onset']) for m in score['markings'] if m['mark'] == 'repeat'],
                         [('Final ending', 2, 0)])

    def test_paired_endings_on_different_systems(self):
        paths = [_path((100, 95), (100, 80), (300, 80)), _path((40, 195), (40, 180), (200, 180))]
        part, = _read(paths, [_word('1.', 106), _word('2.', 48, 188)], (100, 200))['parts']
        self.assertEqual(_edges(part), [(1, '1', None, None), (2, None, '1', True),
                                        (3, '2', None, None), (4, None, '2', True)])

    def test_one_ending_across_a_system_break(self):
        paths = [_path((200, 95), (200, 80), (300, 80)), _path((40, 180), (200, 180), (200, 195))]
        part, = _read(paths, [_word('2.', 205)], (100, 200))['parts']
        self.assertEqual(_edges(part), [(2, '2', None, None), (4, None, '2', True)])

    def test_broken_line_with_chord_letters(self):
        paths = [_path((100, 95), (100, 80), (188, 80)), _path((205, 80), (300, 80), (300, 95))]
        parts = _read(paths, [_word('1.', 106), _word('C', 209)])['parts']
        for part in parts:
            self.assertEqual(_edges(part), [(1, '1', None, None), (2, None, '1', True)])
        parts = _read(paths, [_word('1.', 106), _word('Final', 209)])['parts']
        for part in parts:
            self.assertEqual(_edges(part), [(1, '1', '1', True)])

    def test_closing_hook_confirms_a_short_line_on_the_previous_system(self):
        paths = [_path((100, 95), (100, 80), (253, 80)), _path((40, 180), (200, 180), (200, 195))]
        words = [_word('3.', 106), _word('.', 42, 180), _word('G', 49, 188)]
        parts = _read(paths, words, (100, 200))['parts']
        for part in parts:
            self.assertEqual(_edges(part), [(1, '3', None, None), (4, None, '3', True)])
        parts = _read(paths, words + [_word('Final', 55, 188)], (100, 200))['parts']
        for part in parts:
            self.assertEqual(_edges(part), [(1, '3', None, None), (2, None, '3', True)])

    def test_ending_starts_with_a_whole_rest(self):
        paths = [_path((100, 95), (100, 80), (300, 80))]
        part, = _read(paths, [_word('1,', 105), _word('3', 115)], rest=True)['parts']
        self.assertFalse(part[1]['notes'])
        self.assertEqual(_edges(part), [(1, '1,3', None, None), (2, None, '1,3', True)])

    def test_thin_rectangles_form_a_split_bracket(self):
        def box(x0, top, x1, bottom):
            return dict(x0=x0, x1=x1, top=top, bottom=bottom, fill=True)

        boxes = [box(100, 80, 101, 94), box(100, 80, 160, 81), box(160, 80, 200, 81), box(199, 80, 200, 94)]
        page = SimpleNamespace(lines=[], curves=[], rects=boxes)
        line, = vector_endings.brackets(page)
        self.assertEqual((line.x0, line.x1, line.left, line.right), (100, 200, 14, 14))
        boxes.append(box(100, 94, 200, 95))
        self.assertEqual(vector_endings.brackets(page), [])

    def test_ordinals_near_the_right_hook(self):
        paths = [_path((100, 80), (300, 80), (300, 95))]
        words = [_word('1st', 210), _word('and', 224), _word('2nd', 238), _word('Ending', 252)]
        part, = _read(paths, words)['parts']
        self.assertEqual(_edges(part), [(1, '1,2', None, None), (2, None, '1,2', True)])
        self.assertEqual(_edges(_read(paths, words[:-1])['parts'][0]), [])

    def test_numbered_passes_on_a_tall_bracket(self):
        paths = [_path((100, 97), (100, 64), (313, 64))]
        part, = _read(paths, [_word('1.', 105, 72), _word('2.', 115, 72)])['parts']
        self.assertEqual(_edges(part), [(1, '1,2', None, None), (2, None, '1,2', True)])

    def test_centered_tuplet_and_ambiguous_digits(self):
        path = _path((200, 95), (200, 80), (240, 80), (240, 95))
        for words in ([_word('3', 218)], [_word('1', 204), _word('2', 211)]):
            self.assertEqual(_edges(_read([path], words)['parts'][0]), [])

    def test_text_without_an_ending_number(self):
        path = _path((100, 95), (100, 80), (200, 80))
        for text in ('Final ending', 'Prior to final ending', 'Hard chromatic', '0', '3-1', '1,', '1 2', 'Verse 1'):
            with self.subTest(text=text):
                self.assertEqual(_edges(_read([path], [_word(text, 105)])['parts'][0]), [])

    def test_text_without_a_bracket_and_other_lines(self):
        for paths in ([], [_path((100, 80), (200, 80))], [_path((100, 95), (100, 80), (200, 80), curved=True)],
                      [_path((100, 95), (100, 80), (200, 80), (200, 95), (100, 95))],
                      [_path((100, 80), (140, 80), (140, 95))]):
            with self.subTest(paths=paths):
                self.assertEqual(_edges(_read(paths, [_word('1.', 105)])['parts'][0]), [])

    def test_staff_line_on_the_previous_system(self):
        score = _read([_path((20, 120), (20, 134))], [_word('1.', 28, 128)], (100, 145))
        self.assertEqual(_edges(score['parts'][0]), [])


if __name__ == '__main__':
    unittest.main()
