"""Check the printed marks across page boundaries."""
from unittest import TestCase
from unittest.mock import patch

from bench.audit_markings import _checked_join
from scorereader.hymn import join_pages


def _pages():
    bar = dict(clef='G', key=0, notes=[])
    chord = dict(bar, clef='F', repeat_backward=True,
                 dynamics=[dict(mark='mf', onset=2, voice=2)],
                 notes=[dict(step='F', octave=3, alter=1, accidental='sharp', onset=2, length=1, midi=54)])
    return [dict(parts=[[bar, bar], [dict(bar, clef='F')]]), dict(parts=[[chord]])]


class JoinedMarks(TestCase):
    def test_padding_keeps_the_bass_marks(self):
        parts, _ = _checked_join(_pages())
        self.assertTrue(parts[0][2]['repeat_backward'])
        self.assertEqual(parts[1][2]['dynamics'][0]['mark'], 'mf')

    def test_join_cannot_change_the_source_in_place(self):
        for field in ('dynamics', 'notes'):
            def changed(pages):
                parts, names = join_pages(pages)
                parts[1][2][field][0]['onset'] = 0
                return parts, names

            with self.subTest(field=field), patch('bench.audit_markings.join_pages', changed):
                with self.assertRaisesRegex(ValueError, 'bars 2 through 2'):
                    _checked_join(_pages())

    def test_ending_spans_cover_the_empty_part(self):
        pages = _pages()
        pages[1]['parts'][0][0].update(ending_start='1,2', ending_num='1,2', ending_stop=True)
        parts, _ = _checked_join(pages)
        self.assertTrue(parts[0][2]['ending_stop'])
        self.assertEqual(parts[0][2]['ending_start'], '1,2')

    def test_shorter_part_gets_the_end_of_a_bracket(self):
        pages = _pages()
        pages[0]['parts'][0][1] = dict(clef='G', key=0, notes=[], ending_num='3', ending_stop=True)
        parts, _ = _checked_join(pages)
        self.assertEqual(parts[1][1]['ending_num'], '3')

    def test_ending_and_repeat_copies_must_match_the_printed_bars(self):
        for part in (0, 1):
            for field in ('ending_start', 'ending_stop', 'repeat_backward'):
                pages = _pages()
                pages[1]['parts'][0][0].update(ending_start='2', ending_num='2', ending_stop=True)

                def changed(source):
                    parts, names = join_pages(source)
                    del parts[part][2][field]
                    return parts, names

                with self.subTest(field=field, part=part), patch('bench.audit_markings.join_pages', changed):
                    with self.assertRaisesRegex(ValueError, 'bars 2 through 2'):
                        _checked_join(pages)

    def test_join_must_keep_a_repeat_in_the_printed_part(self):
        def changed(source):
            parts, names = join_pages(source)
            del parts[1][2]['repeat_backward']
            return parts, names

        with patch('bench.audit_markings.join_pages', changed):
            with self.assertRaisesRegex(ValueError, 'bars 2 through 2'):
                _checked_join(_pages())
