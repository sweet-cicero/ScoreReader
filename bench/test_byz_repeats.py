"""Check repeat directions on Byzantine melody rows."""
import unittest
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from bench.audit_markings import check_exports
from scorereader import byz_repeats, byzantine


def _word(text, x, y):
    return dict(text=text, x0=x, x1=x + 20, top=y - 10, bottom=y)


class ByzantineRepeatTest(unittest.TestCase):
    @staticmethod
    def _neanes(codes):
        items = [dict(font='Neanes', code=code, size=16, x0=x, cx=x + 8, x1=x + 16)
                 for x, code in codes]
        rows = [dict(y=50, items=items)]
        return byzantine._attach_modifiers_and_emit(rows, 'Neanes', 32, 'diatonic_di')[0]

    def test_ezomega_spacing_is_not_a_syllable(self):
        from scorereader.scripts import normalize_lyric

        font = 'ABCDEF+EZOmega'
        words = [dict(_word(text, x, 83), fontname=font)
                 for text, x in [('ƒƒ-', 50), ('ƒa-', 75), ('ƒƒmen', 105)]]
        events = [dict(row=0, x0=x, cx=x + 10) for x in (60, 104)]
        byzantine._attach_lyrics(events, [dict(y=50)], words)
        self.assertEqual([e.get('lyric') for e in events], ['a', 'men'])
        self.assertEqual(normalize_lyric('ƒƒ', 'EZOmega'), '')
        self.assertEqual(normalize_lyric('ƒaƒ', font), 'a')
        self.assertEqual(normalize_lyric('aÌ', font), 'a_')
        self.assertEqual(normalize_lyric('ƒofƒƒthe', font), 'of the')
        self.assertEqual(normalize_lyric('ƒtwoƒ-ƒpart', font), 'two-part')
        self.assertEqual(normalize_lyric('Ì', 'Times'), 'Ì')
        for name in ('', 'Times', 'Music', 'OtherEZOmega'):
            self.assertEqual(normalize_lyric('ƒ', name), 'ƒ')

    def test_blank_character_in_ezomega(self):
        from scorereader.scripts import normalize_lyric

        self.assertEqual(normalize_lyric('\x83a\x83\x83men\x83', 'ABC+EZOmega'), 'a men')
        self.assertEqual(normalize_lyric('a\x83-\x83men', 'EZOmega'), 'a-men')
        self.assertEqual(normalize_lyric('a\x83b', 'Times'), 'a\x83b')

    def test_punctuation_on_a_lyric_extender(self):
        for x, y in [(63, 83), (13, 143)]:
            words = [dict(_word('Sing___', 20, 83), fontname='EZOmega'),
                     dict(_word('___,', x, y), fontname='EZOmega'),
                     dict(_word('now', 85, 143), fontname='EZOmega')]
            events = [dict(row=j, x0=u, cx=u + 10) for j, u in ((0, 20), (0, 63), (1, 13), (1, 85))]
            byzantine._attach_lyrics(events, [dict(y=50), dict(y=110)], words)
            self.assertEqual([e.get('lyric') for e in events], ['Sing,', None, None, 'now'])
            self.assertEqual(events[0]['lyrics_all'], [(1, 'Sing,', 'single')])

    def test_spacing_before_a_hyphen_keeps_the_initial_on_its_note(self):
        font = 'ABCDEF+EZOmega'
        initial = dict(text='A', fontname='XYZ+ATHONITE', x0=20, x1=65, top=31, bottom=90)
        words = [initial, dict(_word('ƒƒ-', 73, 83), fontname=font),
                 dict(_word('gain', 108, 83), fontname=font)]
        notes = [dict(row=0, x0=x, cx=x + 10) for x in (74, 106)]
        byzantine._attach_lyrics(notes, [dict(y=50)], words)
        self.assertEqual(notes[0].get('lyrics_all'), [(1, 'A', 'begin')])
        self.assertEqual(notes[1].get('lyric'), 'gain')
        words[1]['text'] = 'ƒƒÌ'
        notes = [dict(row=0, x0=x, cx=x + 10) for x in (74, 106)]
        byzantine._attach_lyrics(notes, [dict(y=50)], words[1:])
        self.assertNotIn('lyric', notes[0])
        self.assertEqual(notes[1].get('lyric'), 'gain')

    def test_lyric_extender_precedes_the_next_heading(self):
        font = 'ABCDEF+EZOmega'
        words = [dict(_word(t, x, y), fontname=font) for t, x, y in
                 [('___Ì', 76, 71), ('a', 113, 71), ('line', 150, 71),
                  ('A', 103, 113), ('new', 126, 113), ('verse', 156, 113)]]
        notes = [dict(row=0, x0=x, cx=x + 10) for x in (74, 111, 151)]
        byzantine._attach_lyrics(notes, [dict(y=65)], words)
        self.assertEqual([e.get('lyric') for e in notes], [None, 'a', 'line'])

    def test_apostrophos_on_petasti_descends_one_step(self):
        events = self._neanes([(20, 0xE060), (50, 0xE021)])
        self.assertEqual([(e['dia'], e['length']) for e in events], [(31, 1), (30, 1)])

    def test_held_petasti_before_a_running_elaphron_and_repeat(self):
        # The sixth resurrection prokeimenon ends with six beats on “come to save us.”
        events = self._neanes([(20, 0xE060), (24, 0xE0D1), (50, 0xE025),
                               (90, 0xE042), (120, 0xE021), (123, 0xE0D0)])
        self.assertEqual([e['dia'] for e in events], [31, 30, 29, 31, 30])
        self.assertEqual([e['length'] for e in events], [Fraction(3, 2), Fraction(1, 2), 1, 1, 2])
        parts, names, notes = byzantine._build_bars_and_ison(events, 0, {})
        repeat = dict(mark='repeat', staff=0, text='(Twice)', placement='below')
        result, = byz_repeats.attach(parts, notes, [repeat])
        self.assertEqual((result['bar'], result['onset']), (0, 6))
        self.assertEqual(check_exports(parts, names), {})

    @staticmethod
    def _row_break(family, count, with_martyria):
        font, note, martyria = (('Neanes', 0xE000, 0xE13C) if family == 'Neanes'
                                else ('EZPsaltica', 0x30, 0x6D))

        def row(y, codes):
            return dict(y=y, items=[dict(font=font, code=code, size=16, x0=x * 24, cx=x * 24 + 8, x1=x * 24 + 16)
                                    for x, code in enumerate(codes, 1)])

        start = [martyria] if with_martyria else []
        rows = [row(50, [note] * count), row(100, start + [note, note])]
        events, *_ = byzantine._attach_modifiers_and_emit(rows, family, 32, 'diatonic_di')
        parts, names, notes = byzantine._build_bars_and_ison(events, 0, {})
        repeat = dict(mark='repeat', staff=1, text='(Twice)', placement='below')
        result, = byz_repeats.attach(parts, notes, [repeat])
        return result['bar'], result['onset'], check_exports(parts, names)

    def test_martyria_at_start_of_row_starts_a_bar(self):
        for family in ('EZ', 'Neanes'):
            with self.subTest(family=family):
                self.assertEqual(self._row_break(family, 3, True), (1, 2, {}))

    def test_row_break_without_martyria_keeps_the_bar(self):
        self.assertEqual(self._row_break('EZ', 3, False), (0, 5, {}))

    def test_martyria_after_one_beat_keeps_the_bar(self):
        self.assertEqual(self._row_break('Neanes', 1, True), (0, 3, {}))

    def test_missing_font_descent(self):
        for baseline, expected_y in [(300, 77.5), (302, 75)]:
            char = dict(fontname='Serif', text='T', top=70, y0=300, upright=True,
                        matrix=(1, 0, 0, 1, 0, baseline))
            page = SimpleNamespace(chars=[char], annots=[])
            lyric = dict(_word('Lord.', 10, 80), fontname='Roman')
            words = [lyric, dict(_word('(Twice)', 80, 80), fontname='Serif')]
            words.extend(byz_repeats.annotations(page, words))
            lyrics, marks = byz_repeats.read(words, [dict(y=65)], [dict(row=0)])
            self.assertEqual(lyrics, [lyric])
            mark, = marks
            self.assertEqual(mark['y'], expected_y)
            self.assertEqual(mark['box'], [80, expected_y - 5, 100, expected_y + 5])
            self.assertEqual((words[1]['top'], words[1]['bottom']), (70, 80))

    def test_type3_descent_with_inverted_font_coordinates(self):
        font = dict(Subtype=SimpleNamespace(name='Type3'), FontBBox=[0, 20, 920, -750],
                    FontMatrix=[0.001, 0, 0, -0.001, 0, 0],
                    FontDescriptor=dict(FontName=SimpleNamespace(name='Italic')))
        char = dict(fontname='Italic', text='F', top=70, y0=300, upright=True,
                    matrix=(1, 0, 0, 1, 0, 300))
        page = SimpleNamespace(chars=[char], annots=[], page_obj=SimpleNamespace(resources={'Font': {'F': font}}))
        words = [dict(_word('Final:', 10, 80), fontname='Italic')]
        byz_repeats.annotations(page, words)
        _, marks = byz_repeats.read(words, [dict(y=110)], [dict(row=0)])
        self.assertAlmostEqual(marks[0]['y'], 75.2)

    def test_parenthesized_repeat_in_a_scan(self):
        grey = np.full((130, 1900), 255, np.uint8)
        cv2.ellipse(grey, (95, 75), (11, 17), 0, 90, 270, 0, 2)
        cv2.ellipse(grey, (210, 75), (11, 17), 0, -90, 90, 0, 2)
        with patch('scorereader.ocr._line', return_value=[('(Twice)', 9, 147, 96)]):
            lyric = _word('Lord.', 40, 82)
            words = byz_repeats.scan(grey, [lyric, _word('(Twice)-', 120, 82)])
            self.assertEqual([w['text'] for w in words], ['Lord.', '(Twice)'])
            lyrics, marks = byz_repeats.read(words, [dict(y=60)], [dict(row=0)])
            self.assertEqual(lyrics, [lyric])
            self.assertEqual([m['text'] for m in marks], ['(Twice)'])
        with patch('scorereader.ocr._line', return_value=[('(repeat Stichera B)', 8, 125, 95)]):
            words = byz_repeats.scan(grey, [])
            _, marks = byz_repeats.read(words, [dict(y=60)], [dict(row=0)])
            self.assertEqual([m['text'] for m in marks], ['(repeat Stichera B)'])
        with patch('scorereader.ocr._line', return_value=[('(Mode 2)', 8, 130, 95)]):
            self.assertEqual(byz_repeats.scan(grey, []), [])

    def test_printed_count_and_separate_lyric_reader_count(self):
        rows = [dict(y=80), dict(y=150)]
        events = [dict(row=0), dict(row=1)]
        cue = _word('(Twice)', 130, 92)
        syllable = _word('word', 40, 92)
        lyrics = [syllable, _word('(7Twice)', 130, 92), _word('(Thrice)', 130, 162)]
        kept, found = byz_repeats.read_scan([cue], lyrics, rows, events)
        self.assertEqual(kept, [syllable])
        self.assertEqual([(m['text'], m['staff']) for m in found], [('(Twice)', 0), ('(Thrice)', 1)])

    def test_unconfirmed_words_keep_their_lyrics(self):
        words = [_word('morning', 130, 92)]
        lyrics = [_word('each', 60, 92)]
        kept, found = byz_repeats.read_scan(words, lyrics, [dict(y=80)], [dict(row=0)])
        self.assertEqual(kept, lyrics + words)
        self.assertEqual(found, [])

    def test_repeat_in_widely_spaced_parentheses(self):
        grey = np.full((140, 2400), 255, np.uint8)
        cv2.ellipse(grey, (90, 65), (11, 16), 0, 90, 270, 0, 2)
        cv2.ellipse(grey, (513, 65), (11, 16), 0, -90, 90, 0, 2)
        text = '(repeat Troparion G)'
        with patch('scorereader.ocr._line', return_value=[(text, 5, 438, 93)]):
            words = byz_repeats.scan(grey, [])
        self.assertEqual([w['text'] for w in words], [text])
        with patch('scorereader.ocr._line', return_value=[('(Mode 1)', 5, 438, 90)]):
            self.assertEqual(byz_repeats.scan(grey, []), [])

    def test_same_row_and_next_row_share_a_measure(self):
        rows = [dict(y=50), dict(y=100)]
        words = [_word('God', 15, 66), _word('(', 147, 66), _word('Repeat', 168, 66), _word(')', 189, 66)]
        events = [dict(row=0), dict(row=1)]
        lyrics, directions = byz_repeats.read(words, rows, events)
        self.assertEqual(lyrics, words[:1])
        notes = [dict(x=42, onset=Fraction(i, 2), length=Fraction(1, 2), step='G', voice=1, alter=0,
                      octave=4, midi=67) for i in range(2)]
        parts = [[dict(notes=notes, key=0, clef='G')]]
        flat = [dict(staff=0, bar=0), dict(ison=True), dict(staff=1, bar=0)]
        mark, = byz_repeats.attach(parts, flat, directions)
        self.assertEqual((mark['text'], mark['onset'], mark['staff']), ('(Repeat)', 0.5, 0))
        self.assertEqual(check_exports(parts, {}), {})

    def test_verse_and_prose(self):
        rows = [dict(y=50), dict(y=200), dict(y=500)]
        events = [dict(row=0), dict(row=2)]
        words = [_word('We', 10, 70), _word('repeat', 33, 70), _word('the', 58, 70)]
        labels = [_word(t, i * 23, 410) for i, t in enumerate(('[Repeat', 'two', 'more', 'times]'))]
        lyrics, marks = byz_repeats.read(words + labels, rows, events)
        self.assertEqual(lyrics, words)
        self.assertEqual([(m['text'], m['staff']) for m in marks], [('[Repeat two more times]', 0)])

    def test_count_after_the_last_lyric(self):
        rows = [dict(y=50), dict(y=100)]
        events = [dict(row=0), dict(row=1)]
        words = [_word('life.', 55, 75), _word('(Thrice)', 85, 75), _word('thrice', 55, 125)]
        lyrics, marks = byz_repeats.read(words, rows, events)
        self.assertEqual(lyrics, [words[0], words[2]])
        self.assertEqual([(m['text'], m['staff']) for m in marks], [('(Thrice)', 0)])
        response = [_word('mercy.', 55, 200), _word('(Thrice)', 78, 200)]
        self.assertEqual(byz_repeats.read(response, rows, events), (response, []))

    def test_repeat_after_the_last_syllable_on_the_melody_row(self):
        rows = [dict(top=30, y=50), dict(top=80, y=100)]
        events = [dict(row=0), dict(row=1)]
        for text in ('(Repeat the previous Sticheron)', '(Repeat the one above)', '(x2)'):
            words = [_word('Lord.', 45, 102), *[_word(t, 68 + 23 * i, 102) for i, t in enumerate(text.split())]]
            lyrics, marks = byz_repeats.read(words, rows, events)
            self.assertEqual(lyrics, words[:1])
            self.assertEqual([(m['text'], m['staff']) for m in marks], [(text, 1)])

    def test_sung_counts_in_a_heading_and_on_two_lines(self):
        rows = [dict(y=100, top=80), dict(y=160, top=140)]
        events = [dict(row=0), dict(row=1)]
        words = [_word(t, 20 + 23 * i, 50) for i, t in enumerate('(sung 3 times on the Feast)'.split())]
        words.extend([_word('Sung', 220, 155), _word('3', 217, 168), _word('times', 240, 168)])
        lyrics, marks = byz_repeats.read(words, rows, events)
        self.assertEqual(lyrics, [])
        self.assertEqual([(m['text'], m['staff'], m.get('_event')) for m in marks],
                         [('(sung 3 times on the Feast)', 0, 0), ('Sung 3 times', 1, None)])

    def test_count_beside_the_neumes(self):
        rows = [dict(y=50, top=30), dict(y=100, top=80)]
        events = [dict(row=0), dict(row=1)]
        words = [_word('((TTwwiiccee))', 100, 42), _word('(', 90, 91), _word('Twice', 113, 91),
                 _word(')', 136, 91), _word('(Next', 159, 91)]
        lyrics, marks = byz_repeats.read(words, rows, events)
        self.assertEqual(lyrics, words[-1:])
        self.assertEqual([(m['text'], m['staff']) for m in marks], [('(Twice)', 0), ('(Twice)', 1)])
        lyrics, marks = byz_repeats.read([_word('(thrice)', 125, 84)], rows, events)
        self.assertEqual(lyrics, [])
        self.assertEqual([(m['text'], m['staff']) for m in marks], [('(thrice)', 1)])

    def test_count_with_verse_instruction(self):
        text = '(Twice without a verse in between)'
        words = [_word(t, i * 25, 70) for i, t in enumerate(text.split())]
        lyrics, marks = byz_repeats.read(words, [dict(y=50)], [dict(row=0)])
        self.assertEqual(lyrics, [])
        self.assertEqual(marks[0]['text'], text)

    def test_wrapped_instruction_after_a_verse(self):
        rows = [dict(y=60), dict(y=160)]
        events = [dict(row=0), dict(row=1)]
        for first, second in [('[Repeat four times for a', 'total of forty.]'),
                              ('(Repeat the Kathisma', 'above).'),
                              ('(At this point the prokeimenon of the feast day is',
                               'chanted three times with its verse after the second time.)'),
                              ('Repeat, but instead of “by the intercessions of the Forerunner...” we end with',
                               '“through the intercessions of (the Patron Saint of the Parish), have mercy on us.”'),
                              ('Repeat, but end with “through the intercessions,”', 'have mercy on us.')]:
            words = [_word('Amen.', 20, 87)]
            words.extend(_word(t, 45 + i * 22, 87) for i, t in enumerate(first.split()))
            words.extend(_word(t, 45 + i * 22, 99) for i, t in enumerate(second.split()))
            lyrics, marks = byz_repeats.read(words, rows, events)
            self.assertEqual(lyrics, words[:1])
            self.assertEqual([(m['staff'], m['text']) for m in marks], [(0, first + ' ' + second)])
            note = dict(x=42, onset=0, length=1, step='G', voice=1, alter=0, octave=4, midi=67)
            parts = [[dict(notes=[note], key=0, clef='G')]]
            byz_repeats.attach(parts, [dict(staff=0, bar=0)], marks)
            self.assertEqual(check_exports(parts, {}), {})

    def test_refrain_with_a_new_ending_after_the_verses(self):
        rows = [dict(y=80), dict(y=195), dict(y=224)]
        events = [dict(row=0), dict(row=0), dict(row=2)]
        text = '[Repeat the hymn with the refrain but the following ending]'
        words = [_word(t, 22 * i, 173) for i, t in enumerate(text.split())]
        lyrics, marks = byz_repeats.read(words, rows, events)
        self.assertEqual(lyrics, [])
        mark, = marks
        self.assertEqual((mark['text'], mark['staff'], mark['placement'], mark['_event']), (text, 2, 'above', 2))
        _, (previous,) = byz_repeats.read(words, rows, events[:2])
        self.assertEqual((previous['staff'], previous['placement']), (0, 'below'))
        self.assertNotIn('_event', previous)

    def test_role_assignment_and_page_heading(self):
        rows = [dict(y=100, top=80), dict(y=230, top=210)]
        events = [dict(row=0), dict(row=0), dict(row=1)]
        heading = 'Repeat twice, then the third time with the final ending:'
        words = [_word(t, 22 * i, 45) for i, t in enumerate(heading.split())]
        assignment = '[once by the priest, and twice by the choir]'
        words.extend(_word(t, 22 * i, 160) for i, t in enumerate(('[ ' + assignment[1:-1] + ' ]').split()))
        lyrics, marks = byz_repeats.read(words, rows, events)
        self.assertEqual(lyrics, [])
        self.assertEqual([(m['staff'], m['_event'], m['text']) for m in marks],
                         [(0, 0, heading), (1, 2, assignment)])

    def test_written_count_in_italics_stays_near_the_neumes(self):
        for bottom, expected in ((101, ['Seven times']), (180, [])):
            words = [dict(_word(t, i * 22, bottom), fontname='Times-Italic') for i, t in enumerate(['Seven', 'times'])]
            lyrics, marks = byz_repeats.read(words, [dict(y=100, top=81)], [dict(row=0)])
            self.assertEqual([m['text'] for m in marks], expected)
            self.assertEqual(lyrics, [] if expected else words)

    def test_condition_and_count_near_the_notes(self):
        for text in ('(three times)', '[twice]', '(Then, repeat the above.)', 'Then repeat the above.',
                     '(Sung twice)', '(repeat if necessary)', '(Repeat this Refrain after each verse of the priest.)',
                     '[Repeat Thou hast shown forth... with the refrain]',
                     '(On the Sunday before Theophany, the above is repeated.)'):
            words = [_word(t, 22 * i, 98) for i, t in enumerate(text.split())]
            lyrics, marks = byz_repeats.read(words, [dict(y=100, top=80)], [dict(row=0)])
            self.assertEqual(lyrics, [])
            self.assertEqual([(m['staff'], m['text']) for m in marks], [(0, text)])
        for text in ('(three times)', 'Let us repeat the above', 'twice by the choir'):
            words = [_word(t, 22 * i, 190) for i, t in enumerate(text.split())]
            self.assertEqual(byz_repeats.read(words, [dict(y=100)], [dict(row=0)]), (words, []))

    def test_ending_heading_before_the_first_neume(self):
        rows = [dict(y=60), dict(y=135)]
        events = [dict(row=0), dict(row=0), dict(row=1)]
        for text in ('Final ending:', '* Finale:', 'For the ending:', 'Alternate ending:', 'Final time:',
                     'At the third time, end with the following:', 'The third time, end with the following:',
                     'Alternate Melody (for the third time):', 'Alternate first ending:'):
            with self.subTest(text=text):
                words = [_word(t, 22 * i, 94) for i, t in enumerate(text.split())]
                lyrics, marks = byz_repeats.read(words, rows, events)
                self.assertEqual(lyrics, [])
                mark, = marks
                self.assertEqual((mark['text'], mark['_event'], mark['staff'], mark['placement']),
                                 (text, 2, 1, 'above'))
                self.assertEqual(byz_repeats.read(words, rows, events[:2]), (words, []))

    def test_alternate_label_with_repeated_layers(self):
        line = [_word('Alternate', 50, 105), _word('melody:', 74, 105)]
        overprint = [_word(''.join(c * 2 for c in text), x + 0.25, 105.25)
                     for text, x in [('Alternate', 50), ('melody:', 74)]]
        lyrics, marks = byz_repeats.read(line + overprint + [w.copy() for w in line],
                                        [dict(y=150)], [dict(row=0)])
        self.assertEqual(lyrics, [])
        self.assertEqual([m['text'] for m in marks], ['Alternate melody:'])

    def test_spoken_call_before_a_melody(self):
        rows = [dict(y=50), dict(y=118)]
        events = [dict(row=0, x0=18), dict(row=0, x0=52), dict(row=1, x0=78)]
        text = 'Deacon: With strength!'
        words = [_word(t, 22 * i, 86) for i, t in enumerate(text.split())]
        lyrics, marks = byz_repeats.read(words, rows, events)
        cue, = marks
        self.assertEqual(lyrics, [])
        self.assertEqual((cue['mark'], cue['text'], cue['_event'], cue['placement']),
                         ('performance-note', text, 2, 'above'))
        self.assertFalse(byz_repeats.read(words[1:], rows, events)[1])

    def test_alternate_melody_and_inline_text(self):
        rows = [dict(y=50), dict(y=118)]
        events = [dict(row=0, x0=18), dict(row=0, x0=52), dict(row=1, x0=78)]
        for text in ('Alternate Melody:', 'Alternate popularized version:', '*Alternate text:'):
            words = [_word(t, 22 * i, 85) for i, t in enumerate(text.split())]
            lyrics, marks = byz_repeats.read(words, rows, events)
            mark, = marks
            self.assertEqual(lyrics, [])
            self.assertEqual((mark['mark'], mark['text'], mark['_event'], mark['placement']),
                             ('section-choice', text, 2, 'above'))
        cue = [_word('Alternative', 5, 135), _word('version:', 31, 135)]
        lyric = _word('sing', 80, 135)
        lyrics, marks = byz_repeats.read(cue + [lyric], rows, events)
        mark, = marks
        self.assertEqual(lyrics, [lyric])
        self.assertEqual((mark['text'], mark['_event'], mark['placement']), ('Alternative version:', 2, 'below'))
        self.assertEqual(byz_repeats.read([_word('Alternate', 15, 73), _word('lyrics', 37, 73)],
                                          rows, events)[1], [])

    def test_instruction_after_a_refrain(self):
        from scorereader import expression

        words = [_word('sing', 5, 65)]
        words += [_word(w, 50 + 22 * j, 65) for j, w in enumerate(['[', 'Alternate', 'the', 'two', '"short', 'verses"'])]
        words += [_word(w, 50 + 22 * j, 77) for j, w in enumerate(['refrains', 'throughout', 'the', 'litany]'])]
        lyrics, marks = byz_repeats.read(words, [dict(y=50), dict(y=100)], [dict(row=0), dict(row=1)])
        self.assertEqual(lyrics, words[:1])
        mark, = marks
        self.assertEqual(mark['staff'], 0)
        self.assertNotIn('_event', mark)
        self.assertEqual(mark['text'], '[Alternate the two "short verses" refrains throughout the litany]')
        self.assertEqual(expression.normalize(mark['text'], direction=True), 'performance-note')

    def test_inline_final_cue_and_prose(self):
        rows = [dict(y=60), dict(y=135)]
        events = [dict(row=0), dict(row=0), dict(row=1)]
        lyric = _word('Alleluia', 70, 78)
        lyrics, marks = byz_repeats.read([_word('Final:', 20, 78), lyric], rows, events)
        self.assertEqual(lyrics, [lyric])
        self.assertEqual([(m['staff'], m['_event'], m['placement']) for m in marks], [(0, 0, 'below')])
        for text in ('For the ending: use the refrain', 'The final ending', 'Final Litany'):
            words = [_word(t, 22 * i, 94) for i, t in enumerate(text.split())]
            self.assertEqual(byz_repeats.read(words, rows, events), (words, []))

    def test_third_time_heading_after_a_verse(self):
        rows = [dict(y=50), dict(y=100), dict(y=180, top=160)]
        events = [dict(row=0), dict(row=1), dict(row=1), dict(row=2)]
        for time in ('Time:', 'time:'):
            words = [_word('Third', 20, 135), _word(time, 44, 135)]
            lyrics, marks = byz_repeats.read(words, rows, events)
            self.assertEqual(lyrics, [])
            mark, = marks
            self.assertEqual((mark['staff'], mark['_event'], mark['placement'], mark['text']),
                             (2, 3, 'above', 'Third ' + time))
            note = dict(x=24, onset=0, length=1, step='A', alter=0, octave=4, midi=69, voice=1)
            parts = [[dict(notes=[dict(note, onset=i) for i in range(4)], key=0, clef='G')]]
            placed, = byz_repeats.attach(parts, [dict(staff=e['row'], bar=0) for e in events], marks)
            self.assertEqual(placed['onset'], 3)
            self.assertEqual(check_exports(parts, {}), {})

    def test_third_time_in_prose_or_after_the_last_row(self):
        heading = [_word('Third', 20, 105), _word('Time:', 44, 105)]
        rows, events = [dict(y=50), dict(y=150)], [dict(row=0), dict(row=1)]
        for words in ([_word('The', 0, 105), *heading], [*heading, _word('reader', 68, 105)]):
            self.assertEqual(byz_repeats.read(words, rows, events), (words, []))
        self.assertEqual(byz_repeats.read(heading, rows, events[:1]), (heading, []))

    def test_third_ending_beside_the_first_neume(self):
        words = [_word('3rd', 20, 112), _word('Time:', 44, 112)]
        events = [dict(row=0), dict(row=0), dict(row=1), dict(row=1)]
        lyrics, marks = byz_repeats.read(words, [dict(y=50), dict(y=100, top=80)], events)
        self.assertEqual(lyrics, [])
        self.assertEqual([(m['staff'], m['_event'], m['text']) for m in marks], [(1, 2, '3rd Time:')])

    def test_quoted_title_in_an_annotation(self):
        data = dict(Subtype=SimpleNamespace(name='FreeText'), F=4)
        item = dict(contents='Glory to the Father.\rAnd Repeat:  "For in Thee..."',
                    x0=40, x1=240, top=100, bottom=124, data=data)
        words = byz_repeats.annotations(SimpleNamespace(annots=[item]))
        lyrics, marks = byz_repeats.read(words, [dict(y=75)], [dict(row=0)])
        self.assertEqual(lyrics, [])
        self.assertEqual([m['text'] for m in marks], ['And Repeat:  "For in Thee..."'])

    def test_repeat_with_straight_quotes_in_printed_words(self):
        for tokens, expected in [
            (['(repeat', '"Sing', 'now"', 'above)'], '(repeat "Sing now" above)'),
            (['(', 'Repeat', 'Troparion', 'E', 'on', 'previous', 'page', ':', '"O', 'Lord', '"', ')'],
             '(Repeat Troparion E on previous page: "O Lord")'),
        ]:
            words = [_word(t, 22 * i, 88) for i, t in enumerate(tokens)]
            lyrics, marks = byz_repeats.read(words, [dict(y=70)], [dict(row=0)])
            self.assertEqual(lyrics, [])
            self.assertEqual([m['text'] for m in marks], [expected])
            note = dict(x=24, onset=0, length=1, step='A', alter=0, octave=4, midi=69, voice=1)
            parts = [[dict(notes=[note], key=0, clef='G')]]
            byz_repeats.attach(parts, [dict(staff=0, bar=0)], marks)
            self.assertEqual(check_exports(parts, {}), {})

    def test_repeat_in_a_shorter_annotation_line(self):
        from pdfminer.pdftypes import PDFStream
        from pdfminer.psparser import LIT

        font = dict(Type=LIT('Font'), Subtype=LIT('Type1'), BaseFont=LIT('Courier'))
        resources = {'Font': {'F0': font}}
        stream = PDFStream(dict(Resources=resources),
                           b'BT /F0 10 Tf 1 0 0 1 0 12 Tm (Glory to the Father.) Tj 1 0 0 1 0 2 Tm (Twice) Tj ET')
        data = dict(Subtype=SimpleNamespace(name='FreeText'), F=4, AP={'N': stream})
        item = dict(contents='Glory to the Father.\rTwice', x0=40, x1=160, top=100, bottom=124, data=data)
        word, = byz_repeats.annotations(SimpleNamespace(annots=[item]))
        # Courier has a width of six points per character at this size.
        self.assertEqual((word['x0'], word['x1']), (40, 70))

    def test_ending_annotation_replaces_only_the_ocr_words_inside_it(self):
        label = '(With final ending.)'
        item = dict(contents=label, data=dict(Subtype=SimpleNamespace(name='FreeText')),
                    x0=45, x1=180, top=112, bottom=124)
        cues = byz_repeats.text_annotations(SimpleNamespace(annots=[item]))
        lyric = _word('word.', 5, 120)
        words = byz_repeats.merge_annotations([lyric, _word('ending', 100, 122)], cues)
        self.assertEqual([w['text'] for w in words], ['word.', label])
        lyrics, marks = byz_repeats.read(words, [dict(y=100)], [dict(row=0)])
        self.assertEqual(lyrics, [lyric])
        self.assertEqual([(m['text'], m['staff'], m['placement']) for m in marks], [(label, 0, 'below')])

    def test_page_turn_after_a_final_rest(self):
        text = '(Continue with the Prokeimenon on the next page.)'
        data = dict(Subtype=SimpleNamespace(name='FreeText'), F=4)
        cue = dict(contents=text, x0=40, x1=280, top=160, bottom=172, data=data)
        words = byz_repeats.annotations(SimpleNamespace(annots=[cue]))
        lyrics, marks = byz_repeats.read(words, [dict(y=90)], [dict(row=0)])
        self.assertEqual(lyrics, [])
        mark, = marks
        self.assertEqual((mark['mark'], mark['text'], mark['placement']), ('proceed', text, 'below'))
        bar = dict(notes=[dict(onset=0, length=2)], rests=[dict(onset=2, length=1)])
        result, = byz_repeats.attach([[bar]], [dict(staff=0, bar=0)], marks, rest_rows=[0])
        self.assertEqual((result['staff'], result['bar'], result['onset']), (0, 0, 3))

    def test_destination_before_the_next_section(self):
        text = '(Continue with the following stichoi (verses) \r\rand troparia of the First Canon of the 3rd Ode)'
        data = dict(Subtype=SimpleNamespace(name='FreeText'), F=4)
        cue = dict(contents=text, x0=140, x1=405, top=180, bottom=216, data=data)
        words = byz_repeats.annotations(SimpleNamespace(annots=[cue]))
        events = [dict(row=i) for i in range(3)]
        rows = [dict(y=y) for y in (80, 155, 250)]
        lyrics, marks = byz_repeats.read(words, rows, events)
        self.assertEqual(lyrics, [])
        mark, = marks
        self.assertEqual((mark['mark'], mark['text']), ('proceed', ' '.join(text.split())))
        self.assertEqual((mark['staff'], mark['placement'], mark['y']), (1, 'below', 186))
        parts = [[dict(notes=[dict(onset=t, length=2) for t in (0, 2, 4)])]]
        result, = byz_repeats.attach(parts, [dict(staff=i, bar=0) for i in range(3)], marks)
        self.assertEqual(result['onset'], 4)
        self.assertEqual(byz_repeats.read(words, [dict(y=235)], [dict(row=0)])[1], [])
        cue['contents'] = '(Continue on the next page.)'
        words = byz_repeats.annotations(SimpleNamespace(annots=[cue]))
        self.assertEqual(byz_repeats.read(words, rows, events)[1], [])

    def test_page_turn_below_the_last_melody_row(self):
        text = '(Continue on the next page)'
        words = [_word(w, 115 + i * 25, 135) for i, w in enumerate(text.split())]
        lyrics, marks = byz_repeats.read(words, [dict(y=80)], [dict(row=0)])
        self.assertEqual((lyrics, [m['text'] for m in marks]), ([], [text]))
        for row in (100, 150):
            staves = [dict(y=60), dict(y=row)]
            _, marks = byz_repeats.read(words, staves, [dict(row=0), dict(row=1)])
            self.assertEqual([m['staff'] for m in marks], [1] if row == 100 else [])
        self.assertEqual(byz_repeats.read(words[:-1], [dict(y=80)], [dict(row=0)])[1], [])

    def test_visible_pdf_annotation(self):
        text = '(Repeat the Refrain after each verse, both on the next page.)'
        word = _word(text, 35, 85)
        data = dict(Subtype=SimpleNamespace(name='FreeText'), F=4)
        annotation = dict(word, contents=text, data=data)
        page = SimpleNamespace(annots=[annotation, dict(annotation, data=dict(data, F=32)),
                                      dict(annotation, contents='Lyric'), dict(annotation, data={})])
        words = byz_repeats.annotations(page)
        self.assertEqual(words, [word])
        lyrics, marks = byz_repeats.read(words, [dict(y=52)], [dict(row=0)])
        self.assertEqual(lyrics, [])
        self.assertEqual(marks[0]['text'], text)

    def test_repeat_after_a_verse_in_the_same_annotation(self):
        data = dict(Subtype=SimpleNamespace(name='FreeText'), F=4)
        text = ('Verse 2. Praise Him.\r\r(Repeat the preceding sticheron, "We sing..." '
                '\rand then continue with the following.)')
        item = dict(contents=text, x0=40, x1=240, top=100, bottom=148, data=data)
        words = byz_repeats.annotations(SimpleNamespace(annots=[item]))
        lyrics, marks = byz_repeats.read(words, [dict(y=65), dict(y=180)], [dict(row=0), dict(row=1)])
        self.assertEqual(lyrics, [])
        mark, = marks
        self.assertEqual((mark['staff'], mark['x'], mark['y']), (0, 138.5, 130))
        self.assertEqual(mark['text'], '(Repeat the preceding sticheron, "We sing..." '
                                       'and then continue with the following.)')


if __name__ == '__main__':
    unittest.main()
