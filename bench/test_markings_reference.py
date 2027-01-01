"""Check independent PDF labels without loading the reader or a PDF library."""
import unittest
from unittest.mock import Mock

from bench.markings_reference import _glyph, _page, _visible_spans


def _run(font, text, x=0, y=80, width=5, size=20):
    chars = []
    for ch in text:
        chars.append((ord(ch), 0, (x, y), (x, y - size, x + width, y)))
        x += width
    return dict(font=font, size=size, chars=chars)


class ReferenceTest(unittest.TestCase):
    def test_music_font_references(self):
        note = _run('Maestro', 'œ', x=120, y=105)
        top = _run('Maestro', '*', x=115, y=80, width=8.64)
        next_sign = _run('Maestro', '*', x=125, y=79.7, width=8.64)
        bottom = _run('Wingdings', '\uf0e8', x=135, y=145, width=21.34)
        marks = _page([note, next_sign, top, top, bottom])['marks']
        self.assertCountEqual([(m['mark'], m['text']) for m in marks],
                              [('performance-note', '❉❉'), ('proceed', '➔')])
        self.assertFalse(_page([top, bottom])['marks'])

    def test_wave_between_tempo_digits_and_above_a_note(self):
        wave = _run('Maestro', '\uf07e', x=18, y=70, width=5.72)
        note = _run('Maestro', 'œ', x=18, y=92)
        mark, = _page([wave, note])['marks']
        self.assertEqual(mark['mark'], 'single-wave')
        for digit in ('7', '\uf037', '\ue087'):
            mark = _run('Maestro', digit, x=26, y=70)
            self.assertFalse(any(m['mark'] == 'single-wave' for m in _page([mark, wave, note])['marks']))
        numbers = [_run('Maestro', 'º', x=12, y=70), _run('Maestro', '∞', x=25, y=70)]
        self.assertFalse(_page([wave, note, *numbers])['marks'])

    def test_separate_fermata_font(self):
        clef = _run('Petrucci', '&', x=5, y=100)
        note = _run('Petrucci', 'œ', x=30, y=95)
        top = _run('CIDFont+F2', '\uf055', x=26, y=70, width=13.24)
        bottom = _run('CIDFont+F2', '\uf075', x=26, y=120, width=13.28)
        holds = _page([clef, note, top, bottom])['marks']
        self.assertEqual([m['mark'] for m in holds], ['fermata', 'fermata'])
        self.assertLess(holds[0]['y'], 70)
        self.assertGreater(holds[1]['y'], 120)
        wrong = _run('CIDFont+F2', '\uf075', x=26, y=120, width=13.24)
        self.assertFalse(_page([clef, note, wrong])['marks'])

    def test_abbreviated_tempo_change(self):
        heading = _run('Academico-Bold', 'Sl. Slower', x=14, y=40, size=11)
        mark, = _page([heading])['marks']
        self.assertEqual((mark['mark'], mark['x']), ('slightly-slower', 39))

    def test_stroked_carets(self):
        from bench.markings_reference import _printed_carets

        page = Mock()
        strokes = [('l', (x + dx, 70), (42 + dx, 65)) for x in (39.5, 44.5) for dx in (0, .12)]
        page.get_cdrawings.return_value = [dict(type='s', items=strokes)]
        head = dict(x=40, y=85, size=20)
        mark, = _printed_carets(page, [head])
        self.assertEqual((mark['mark'], mark['x'], mark['y']), ('strong-accent', 42, 67.5))
        self.assertEqual(list(_printed_carets(page, [dict(head, x=52)])), [])
        page.get_cdrawings.return_value = [dict(type='f', items=strokes)]
        self.assertEqual(list(_printed_carets(page, [head])), [])

    def test_comma_after_a_sung_note(self):
        clef = _run('FinaleMaestro', '\ue050', x=2, y=100)
        note = _run('FinaleMaestro', '\ue0a4', x=30, y=100)
        comma = _run('FinaleMaestro', '\ue096', x=45, y=82, width=3.3)
        mark, = _page([clef, note, comma])['marks']
        self.assertEqual((mark['mark'], mark['y']), ('breath-mark', 82.11))
        self.assertEqual(_page([clef, comma])['marks'], [])
        digit = _run('FinaleMaestro', '\ue083', x=49, y=82)
        self.assertEqual(_page([clef, note, comma, digit])['marks'], [])
        meter = _run('FinaleMaestro', '\ue096', x=45, y=93, width=3.3)
        self.assertEqual(_page([clef, note, meter])['marks'], [])
        self.assertIsNone(_glyph('FinaleMaestro', 0xE096, .31))
        self.assertIsNone(_glyph('Leland', 0xE096, .165))

    def test_breath_shape_and_width(self):
        signs = [_run('Maestro', '≤', x=x, width=4.82) for x in (1.04, 1.06, 1.08)]
        mark, = _page(signs)['marks']
        self.assertEqual((mark['mark'], mark['shape'], mark['placement']), ('breath-mark', 'upbow', 'above'))
        self.assertEqual(_page([_run('Maestro', '≤', width=7)])['marks'], [])
        self.assertEqual(_page([_run('Times', '≤', width=4.82)])['marks'], [])

    def test_italian_changes_and_initials(self):
        words = [_run('Times-Italic', t, x=20, y=y, size=10) for y, t in
                 [(30, 'Tempo Io ('), (51, 'poco allarg.'), (73, 'in tempo')]]
        marks = _page(words)['marks']
        self.assertEqual([m['mark'] for m in marks], ['tempo-primo', 'allargando', 'in-tempo'])
        tail = _run('Times-BoldItalic', 'TTOS', x=40, size=10)
        self.assertEqual(_page([tail])['marks'], [])
        first = _run('Times-BoldItalic', 'A', x=35, size=12)
        star = _run('Times-Italic', '*', x=62, size=10)
        item, = _page([first, tail, star])['marks']
        self.assertEqual((item['mark'], item['x']), ('at-the-tempo-of-speech', 51))

    def test_conducting_instructions(self):
        staff = _run('Maestro', '%', y=110)
        for text, name in [('(beat halves)', 'beat-halves'), ('(in a brisk 4)', 'in-a-brisk-4'),
                           ('crisp, with life', 'crisp-with-life'), ("Don't hurry!", 'dont-hurry')]:
            word = _run('Times-Bold', text, x=60, size=12)
            item, = _page([word, staff])['marks']
            self.assertEqual(item['mark'], name)

    def test_italian_modifier_next_to_a_dynamic_letter(self):
        word = _run('Times-BoldItalic', 'più', x=30, size=12)
        level = _run('Petrucci', 'f', x=word['chars'][-1][3][2], size=22)
        self.assertEqual([m['mark'] for m in _page([word, level])['marks']], ['piu'])
        self.assertEqual(_page([word])['marks'], [])

    def test_written_repeat_count(self):
        for text in ('*Three times', '(three times)', 'Three times'):
            cue, = _page([_run('Times-Italic', text, x=40, size=12)])['marks']
            self.assertEqual((cue['mark'], cue['text']), ('repeat', text))
        self.assertEqual(_page([_run('Times', 'three times', x=40, size=12)])['marks'], [])

    def test_continuation_title_in_italics(self):
        first = _run('Times', 'Continue to ', x=20, size=10)
        title = _run('Times-Italic', '"Next hymn..."', x=80, size=10)
        item, = _page([first, title])['marks']
        self.assertEqual((item['text'], item['x']), ('Continue to "Next hymn..."', 85))
        title = _run('Times-Italic', '"Next hymn..."', x=80, y=100, size=10)
        self.assertEqual(_page([first, title])['marks'], [])

    def test_singing_instruction_phrases(self):
        for line in ('Sing the fourth time', 'Sung after each verse', '(Sung after each Psalm verse)',
                     'Sung before and after the Gospel reading.', 'Sing before and after the reading of the Gospel',
                     'Repeat as needed alternating with verses below', 'Repeat four times for a total of forty'):
            with self.subTest(line=line):
                cue, = _page([_run('Times', line, x=40, size=12)])['marks']
                self.assertEqual((cue['mark'], cue['text']), ('repeat', line))

    def test_refrain_choice_on_one_or_two_lines(self):
        phrase = 'Proceed to one of the two refrains on the following page.'
        first = _run('Times', phrase.removesuffix(' following page.'), x=305, y=124, size=10)
        last = _run('Times', 'following page.', x=316, y=136, size=10)
        combined = dict(first, chars=first['chars'] + last['chars'])
        for spans in ([first, last], [combined], [_run('Times', phrase, x=305, y=124, size=10)]):
            cue, = _page(spans)['marks']
            self.assertEqual((cue['mark'], cue['text']), ('proceed', phrase))
        self.assertFalse(_page([first])['marks'])
        self.assertFalse(_page([first, _run('Times', 'following page.', x=14, y=136, size=10)])['marks'])

    def test_final_refrain_and_next_hymn(self):
        for text, mark in [('Sing Alleluia only at very end.', 'repeat'),
                           ('Continue to "Next hymn ..."', 'proceed'),
                           ('(Continue with "Next hymn," etc.)', 'proceed'),
                           ('Proceed immediately with Evlogitaria', 'proceed'),
                           ('Proceed to “The next verse...” in Tone 6.', 'proceed')]:
            with self.subTest(text=text):
                cue, = _page([_run('Times-Italic', text, x=40, size=12)])['marks']
                self.assertEqual((cue['mark'], cue['text']), (mark, text))

    def test_tempo_and_expression_phrases(self):
        staff = _run('Maestro', '%', y=110)
        for text, mark in [('Alla Marcia', 'alla-marcia'), ('Andant', 'andante'),
                           ('gentle, then build', 'gentle-then-build'), ('sustained', 'sustained'),
                           ('moving', 'moving'), ('Raggiante', 'raggiante'),
                           ('With dignity', 'with-dignity'), ('With animation', 'with-animation'),
                           ('With Majesty', 'with-majesty')]:
            with self.subTest(text=text):
                word = _run('Times-Italic', text, x=70, size=12)
                item, = _page([word, staff])['marks']
                self.assertEqual(item['mark'], mark)

    def test_printed_tenuto_and_expressions(self):
        for text, name in [('ten.', 'tenuto-text'), ('no breath', 'no-breath'),
                           ('strongly', 'strongly'), ('cascading', 'cascading'), ('agitato', 'agitato')]:
            word = _run('Times-Italic', text, x=90, size=10)
            item, = _page([word])['marks']
            self.assertEqual(item['mark'], name)
        self.assertEqual(_page([_run('Times-Italic', 'writ', x=40, size=10),
                                _run('Times-Italic', 'ten.', x=90, size=10)])['marks'], [])

    def test_english_direction_at_the_first_note(self):
        staff = _run('Maestro', '%', y=110)
        for text, name in [('Evenly', 'evenly'), ('With joyful dignity', 'with-joyful-dignity'),
                           ('Recitative', 'recitative'), ('(Spoken rhythm)', 'spoken-rhythm'), ('With spirit!', 'with-spirit')]:
            cue = _run('Times-Italic', text, x=70, size=12)
            item, = _page([staff, cue])['marks']
            self.assertEqual(item['mark'], name)

    def test_numbered_intonation_needs_the_number(self):
        staff = _run('Maestro', '%', y=110)
        title = _run('Times', 'Intonation: #7', x=70, size=12)
        self.assertEqual(_page([staff, title])['marks'], [])

    def test_ensemble_above_a_staff_and_a_split_font_run(self):
        staff = _run('Maestro', '%', y=110)
        for text, expected in [('4.MALE TRIO', '4. MALE TRIO'), ('#2 - Clergy', '#2 - Clergy')]:
            label = _run('Times-Bold', text, x=48, size=12)
            cue, = _page([staff, label])['marks']
            self.assertEqual(cue['text'], expected)
        trio = [_run('Times-Italic', text, x=x, size=12) for text, x in [('Tri', 40), ('o', 55)]]
        self.assertEqual(_page([staff, *trio])['marks'][0]['text'], 'Trio')
        self.assertFalse(_page([staff, *trio[:-1]])['marks'])
        words = [_run('Times-Bold', text, x=x, size=12) for text, x in [('The', 30), ('Choir', 55)]]
        self.assertFalse(_page([staff, *words])['marks'])

    def test_singer_cues_and_part_names(self):
        staff = _run('Maestro', '%', y=110)
        for label in ('solo', 'tutti', '(echo)'):
            cue = _run('Times-Italic', label, x=80, size=10)
            self.assertEqual([m['mark'] for m in _page([cue, staff])['marks']], [label.strip('()')])
            self.assertEqual(_page([cue])['marks'], [])
        words = [_run('Times-Italic', 'Soprano ', x=40, size=10), _run('Times-Italic', 'solo', x=80, size=10)]
        self.assertEqual(_page([staff, *words])['marks'], [])
        self.assertEqual(_page([staff, _run('Times-Italic', 'Sing the solo', size=10)])['marks'], [])

    def test_optional_singer_cues(self):
        staff = _run('Maestro', '%', y=110)
        for text, mark in [('(solo)', 'solo'), ('tutti', 'tutti'), ('(Tutti)', 'tutti'), ('( tutti )', 'tutti'),
                           ('(stagger breathing)', 'stagger-breathing'),
                           ('(optional solo)', 'solo'), ('Chanter (solo)', 'solo'),
                           ('(may be sung as a solo)', 'solo'),
                           ('(Optional; if the Alto part is sung as a solo, may be hummed.)', 'may-be-hummed')]:
            cue = _run('Times-Roman', text, x=20, size=10)
            item, = _page([staff, cue])['marks']
            self.assertEqual((item['mark'], item['x'], item['text']), (mark, 20 + 2.5 * len(text), text))

    def test_singer_cues_on_both_sides_of_a_bass_staff(self):
        clef = _run('Maestro', '>', x=40, y=100, width=14)
        solo = _run('Times-Italic', 'Chanter', x=70, y=80, size=10)
        tutti = _run('Times-Italic', '(tutti)', x=290, y=132, size=10)
        self.assertEqual(_page([clef, solo])['marks'], [])
        self.assertEqual([m['mark'] for m in _page([clef, solo, tutti])['marks']], ['chanter', 'tutti'])

    def test_parenthesized_tempo_change(self):
        staff = _run('Maestro', '%', y=110)
        word = _run('Times-Italic', '(broaden)', x=80, size=10)
        mark, = _page([staff, word])['marks']
        self.assertEqual(mark['mark'], 'broaden')

    def test_opening_expressions(self):
        for text in ('Chant-like', 'Chant-like;'):
            mark, = _page([_run('Times-Bold', text)])['marks']
            self.assertEqual(mark['mark'], 'chant-like')
        for text in ('Freely and boldly', 'with expression', 'Meditatively - moderate tempo'):
            mark, = _page([_run('Times-Bold', text)])['marks']
            self.assertEqual(mark['mark'], text.lower().replace(' - ', ' ').replace(' ', '-'))

    def test_tempo_word_in_separate_letters(self):
        letters = [_run('BookAntiqua', c, x=5 * i, size=10) for i, c in enumerate('Faster')]
        staff = _run('Maestro', '%', y=110)
        self.assertEqual(_page([staff, *letters])['marks'], [dict(mark='faster', x=15, y=76.7, size=10)])
        letters[2]['opacity'] = 0
        self.assertEqual(_page([staff, *letters])['marks'], [])

    def test_quoted_order_of_multiple_passes(self):
        initial = _run('Times', 'Sing twice, then “One” and repeat again; then “Two”', x=20, size=10)
        first = _run('Times-Italic', 'Sing twice, then "A", and sing a third time; then "B",', x=70, y=200, size=10)
        last = _run('Times-Italic', 'and continue with "Last section"', x=85, y=212, size=10)
        labels = _page([initial, first, last])['marks']
        self.assertEqual([(m['mark'], m['text']) for m in labels], [
            ('repeat', 'Sing twice, then “One” and repeat again; then “Two”'),
            ('repeat', 'Sing twice, then "A", and sing a third time; then "B", and continue with "Last section"')])
        self.assertEqual(_page([first, dict(last, type=3)])['marks'], [])
        self.assertEqual(_page([first, dict(last, font='Small')])['marks'], [])
        self.assertEqual(_page([first])['marks'], [])

    def test_quoted_title_after_the_verses(self):
        text = '(Then continue with "Next hymn . . . ."'
        cue, = _page([_run('Times-Italic', text, size=10)])['marks']
        self.assertEqual((cue['mark'], cue['text']), ('proceed', text))
        self.assertEqual(_page([_run('Times-Italic', text[:-1], size=10)])['marks'], [])

    def test_singer_on_the_last_pass(self):
        heading = _run('Helvetica-Oblique', 'THIRD TIME (Clergy):', x=20, size=11)
        lyric = _run('Helvetica', ' Some words', x=124, size=11)
        mark, = _page([heading, lyric])['marks']
        self.assertEqual((mark['mark'], mark['text']), ('repeat', 'THIRD TIME (Clergy):'))
        self.assertEqual(_page([_run('Times', 'THIRD TIME (Title):')])['marks'], [])

    def test_complete_return_and_destination(self):
        for text in ('Repeat the first Idiomelon on page 6, then continue with the following.',
                     'Repeat the previous Sticheron, and then continue with the following:',
                     'Now repeat Prosomia 4, and then continue with the "Next part"'):
            cue, = _page([_run('Times-Italic', text, x=27, y=73, size=11)])['marks']
            self.assertEqual((cue['mark'], cue['text']), ('repeat', text))
        self.assertEqual(_page([_run('Times', 'Repeat the first hymn on page 1, then continue with')])['marks'], [])

    def test_ending_with_a_pass_number(self):
        label = '(For the ending-third time)'
        cue, = _page([_run('Times-Italic', label, x=50, y=80, size=10)])['marks']
        self.assertEqual((cue['mark'], cue['text']), ('repeat', label))
        self.assertEqual(_page([_run('Times', 'For the ending-third time in a row')])['marks'], [])

    def test_spaced_parenthesis_and_liturgical_headings(self):
        texts = ['( Sing twice)', 'Prokeimenon, Sing twice', 'Refrain:  Sing Twice',
                 'After the prokeimenon, sing twice', 'Sing twice as fast']
        marks = _page([_run('Times', text, y=40 * i) for i, text in enumerate(texts)])['marks']
        self.assertEqual([m['text'] for m in marks], ['( Sing twice)', 'Sing twice', 'Sing Twice'])

    def test_sung_count_in_words(self):
        row = _page([_run('Times', 'Troparion - Tone 4: Sing three times'),
                     _run('Times', 'SING TWO TIMES (Quickly)', y=160),
                     _run('Times', 'We sing three times', y=220)])
        self.assertEqual([m['mark'] for m in row['marks']], ['repeat', 'repeat', 'quickly'])

    def test_short_sung_counts_and_numbered_passes(self):
        headings = ['Sing twice', 'Verse 11 Sing thrice', 'Refrain - Sing Twice', '(Sing twice)',
                    'Sung twice', '1st and 2nd times', 'First and second times']
        prose = ['The choir will sing twice', 'Sing twice as fast', 'We sing thrice']
        marks = _page([_run('Times', text, y=40 * i)
                       for i, text in enumerate(headings + prose, 1)])['marks']
        self.assertEqual([m['text'] for m in marks], ['Sing twice', 'Sing thrice', 'Sing Twice',
                                                       '(Sing twice)', *headings[4:]])
        self.assertEqual({m['mark'] for m in marks}, {'repeat'})
        self.assertEqual([m['x'] for m in marks[:3]], [25, 72.5, 75])

    def test_separate_pass_instructions_for_choir_and_clergy(self):
        words = _run('Times', 'Choir:   First and third time')
        words['chars'].extend(_run('Times', 'Clergy: Second and fourth time', y=105)['chars'])
        row = _page([words, _run('Times', 'Read the second and fourth time', y=146)])
        self.assertEqual([(m['mark'], m.get('text')) for m in row['marks']], [
            ('repeat', 'Choir: First and third time'), ('repeat', 'Clergy: Second and fourth time')])
        self.assertEqual([m['y'] for m in row['marks']], [73.4, 98.4])

    def test_ending_titles_at_the_start_of_a_staff(self):
        clef = _run('Maestro', '&', x=50, y=115)
        words = [_run('Times', 'ﬁ', x=45, y=83, size=10), _run('Times', 'nal ', x=50, y=83, size=10),
                 _run('Times', 'refrain:', x=70, y=83, size=10)]
        mark, = _page([clef, *words])['marks']
        self.assertEqual((mark['mark'], mark['text']), ('repeat', 'final refrain:'))
        self.assertEqual(_page(words)['marks'], [])
        self.assertEqual(_page([clef, _run('Times', '3rd Ending', x=285, y=80)])['marks'], [])
        self.assertEqual(_page([clef, _run('Times', 'Sing the 3rd Ending', x=48, y=80)])['marks'], [])
        lines = _run('Times', 'Alternate', x=9, y=108, size=10, width=3)
        lines['chars'] += _run('Times', 'first ending', x=6, y=119, size=10, width=3)['chars']
        mark, = _page([clef, lines])['marks']
        self.assertEqual(mark['text'], 'Alternate first ending')

    def test_named_endings_need_a_bracket(self):
        page = Mock()
        line = ('l', (50, 80), (175, 80))
        hook = ('l', (50, 87), (50, 80))
        page.get_cdrawings.return_value = [dict(type='s', items=[line, hook])]
        for text in ('Final', 'Original Ending', 'Alternate Ending'):
            row = _page([_run('Times', text, x=54, y=86, size=10)], page)
            mark, = row['marks']
            self.assertEqual((mark['mark'], mark['text']), ('repeat', text))
        self.assertEqual(_page([_run('Times', 'Final', x=80, y=86, size=10)], page)['marks'], [])
        page.get_cdrawings.return_value = [dict(type='s', items=[line])]
        self.assertEqual(_page([_run('Times', 'Final', x=54, y=86, size=10)], page)['marks'], [])

    def test_repeat_instructions(self):
        row = _page([_run('Times-Bold', 'repeat the final Hymn,'),
                     _run('Arial-Italic', '(Repeat as necessary)', y=160),
                     _run('Times', 'Repeat the words in your heart'),
                     _run('Times', 'rit:', y=240)])
        self.assertEqual([m['mark'] for m in row['marks']], ['repeat', 'repeat'])

    def test_standalone_repeats(self):
        words = ['(repeat)', 'REPEAT:', 'Repeat as needed', '[Repeat two more times]',
                 'Repeat after each of the following verses:', 'Repeat first verse and Refrain']
        row = _page([_run('Times', word, y=30 * i) for i, word in enumerate(words)]
                    + [_run('Times', 'Some verses repeat.', y=360)])
        self.assertEqual([m['mark'] for m in row['marks']], ['repeat'] * len(words))

    def test_numeric_repeat_factors(self):
        labels = ['2x', '3X', '(x3)', 'x5', '× 4']
        row = _page([_run('BookAntiqua', text, y=40 * i) for i, text in enumerate(labels)]
                    + [_run('Times', 'Expel from him ... in his heart. (3x)', y=240),
                       _run('Times', 'Lord, have mercy 3x at the end.', y=260),
                       _run('Times', '3x5', y=280), _run('Times', '(2x', y=300)])
        self.assertEqual(row['marks'], [dict(mark='repeat', x=len(text) * 2.5, y=40 * i - 6.6, size=20)
                                        for i, text in enumerate(labels)])

    def test_count_in_a_spoken_response_in_one_print_operation(self):
        words = _run('Times', 'Reader: Holy God, Holy Mighty, Holy Immortal, have mercy on us.')
        words['chars'] += _run('Times', '(3x)', y=104)['chars']
        words['chars'] += _run('Times', 'Glory to the Father', y=128)['chars']
        self.assertEqual(_page([words])['marks'], [])
        rotated = dict(words, dir=(0, 1), chars=[(code, gid, (y, x), (b, a, d, c))
                                                for code, gid, (x, y), (a, b, c, d) in words['chars']])
        self.assertEqual(_page([rotated])['marks'], [])

    def test_spoken_count_in_a_separate_italic_font(self):
        line = 'Lord, have mercy. ('
        x = len(line) * 5
        spans = [_run('Times', line), _run('Times-Italic', '3x', x=x), _run('Times', ')', x=x + 10)]
        self.assertEqual(_page(spans)['marks'], [])
        spans[0] = _run('Times', '(', x=x - 5)
        self.assertEqual(_page(spans)['marks'][0]['mark'], 'repeat')

    def test_repeat_with_ordinal_and_quotation(self):
        words = 'Repeat First Sticheron: "I have been entrusted . . . "'
        self.assertEqual(_page([_run('Times-Italic', words)])['marks'],
                         [dict(mark='repeat', x=len(words) * 2.5, y=73.4, size=20)])

    def test_repeat_in_separate_print_operations(self):
        row = _page([_run('BookAntiqua', '3'), _run('BookAntiqua', 'x', x=5),
                     _run('Optima-Bold', '3', y=120), _run('Optima-Bold', ' ', x=5, y=120),
                     _run('Optima-Bold', 'times', x=10, y=120)])
        self.assertEqual(row['marks'], [dict(mark='repeat', x=17.5, y=113.4, size=20),
                                        dict(mark='repeat', x=5, y=73.4, size=20)])

    def test_type3_repeat_on_two_lines(self):
        spans = [_run('Type3 (5 0 R)', 'Sung', x=8), _run('Type3 (7 0 R)', '3', y=110),
                 _run('Type3 (5 0 R)', ' times', x=5, y=110)]
        self.assertEqual(_page(spans)['marks'], [dict(mark='repeat', x=17.5, y=88.4, size=20)])
        spans[1]['opacity'] = 0
        self.assertEqual(_page(spans)['marks'], [])

    def test_repeat_after_a_heading(self):
        row = _page([_run('Times', 'Tone 1, Sing 3 times'), _run('Arial', 'Verse 11Sing 3 times', y=120),
                     _run('Times', 'Read the verse 3 times', y=160),
                     _run('Times-Italic', 'Twice', y=200), _run('Times-Italic', 'Third time', y=240)])
        self.assertEqual([m['x'] for m in row['marks']], [70, 70, 12.5, 25])

    def test_repeat_instruction_with_font_changes(self):
        row = _page([_run('Times-Bold', 'Repeat the above'), _run('Times-Italic', 'after', x=85),
                     _run('Times-Bold', 'each verse:', x=115), _run('Times-Bold', 'Text', x=260),
                     _run('Times', 'Title', x=170, y=155)])
        self.assertEqual(row['marks'], [dict(mark='repeat', x=85, y=73.4, size=20)])

    def test_repeat_after_each_verse_beside_a_lyric(self):
        cue = '(Repeat after each verse)'
        row = _page([_run('Times', 'es.', x=35), _run('Helvetica-Oblique', cue, x=70),
                     _run('Times', 'The choir can repeat after each verse.', y=140)])
        self.assertEqual(row['marks'], [dict(mark='repeat', x=70 + len(cue) * 2.5, y=73.4, size=20)])

    def test_repeat_cues_and_inline_words(self):
        row = _page([_run('Times', 'alone. '), _run('Times-BoldItalic', '(repeat)', x=35),
                     _run('Times-Bold', 'us', y=100), _run('Times-Bold', 'repeat', x=22, y=100),
                     _run('Times', 'Clergy repeat: “We magnify”', y=140),
                     _run('Helvetica', 'REPEAT: “We magnify...”', y=180)])
        self.assertEqual([m['y'] for m in row['marks']], [133.4, 173.4])

    def test_repeat_quotation_on_two_lines(self):
        row = _page([_run('Helvetica', 'REPEAT: “With the '), _run('Helvetica', 'angels...”', y=105)])
        self.assertEqual(row['marks'], [dict(mark='repeat', x=42.5, y=73.4, size=20)])

    def test_repeat_quotation_in_a_sentence(self):
        cue = 'repeat Prosomion 3, “Then the incorporeal one,”'
        row = _page([_run('Times-Italic', 'Now ' + cue + ' and then continue with the “Glory.”')])
        self.assertEqual(row['marks'], [dict(mark='repeat', x=20 + len(cue) * 2.5, y=73.4, size=20)])
        cue = '(Repeat the preceding sticheron, “We celebrate Pentecost,”'
        row = _page([_run('Times-Italic', cue + ' and then continue with the following.)')])
        self.assertEqual(row['marks'], [dict(mark='repeat', x=len(cue) * 2.5, y=73.4, size=20)])

    def test_repeat_reference_to_another_page(self):
        cue = '(repeat “All things are filled” above)'
        row = _page([_run('Times', 'Then repeat “Today the living temple,” on page 67.'),
                     _run('Times-Italic', cue, y=180)])
        self.assertEqual(row['marks'], [dict(mark='repeat', x=len(cue) * 2.5, y=173.4, size=20)])

    def test_quoted_repeat_of_the_stichera_above(self):
        for cue in ('Repeat the above sticheron, "We sing . . ."', '(Repeat the above stichera: “We sing...”'):
            row = _page([_run('Times-Italic', cue + ' and then continue with the following.)')])
            self.assertEqual(row['marks'], [dict(mark='repeat', x=len(cue) * 2.5, y=73.4, size=20)])

    def test_numbered_repeat_without_a_quotation(self):
        prefix = 'After singing Verse 6,  '
        command = 'repeat Prosomion 5.'
        row = _page([_run('Times-Italic', prefix + command + ' '),
                     _run('Times', 'The choir can repeat Idiomelon 2.', y=130)])
        x = 5 * len(prefix) + 2.5 * len(command)
        self.assertEqual(row['marks'], [dict(mark='repeat', x=x, y=73.4, size=20)])

    def test_tempo_with_a_definition_in_a_footnote(self):
        row = _page([_run('Times-Bold', 'Largo*', y=40),
                     _run('Times', '*Largo: a slow and dignified tempo', y=300),
                     _run('Times', 'Largo', y=420)])
        self.assertEqual(row['marks'], [dict(mark='largo', x=15, y=33.4, size=20),
                                        dict(mark='largo', x=12.5, y=413.4, size=20)])

    def test_ritardando_in_a_definition(self):
        row = _page([_run('Times', 'means ('), _run('Times-Italic', 'ritardando', x=35),
                     _run('Times', ', slow down)', x=85), _run('Times', 'ritardando', y=160),
                     _run('Times-Italic', 'poco ritardando', y=210)])
        self.assertEqual([m['y'] for m in row['marks']], [153.4, 203.4])

    def test_repeat_counts_above_and_below_neumes(self):
        row = _page([_run('EZOmega', '(twice)', y=50), _run('EZPsaltica', 'a', y=80),
                     _run('EZOmega', '(thrice)', y=135), _run('EZOmega', '(twice)', y=168)])
        self.assertEqual([m['y'] for m in row['marks']], [43.4, 128.4])

    def test_ending_before_chant(self):
        def neume(x, y):
            row = _run('EZPsaltica', '0', x=x, y=y)
            code, _, point, box = row['chars'][0]
            row['chars'][0] = code, 76, point, box
            return row

        title = _run('EZOmega', 'For the ending:           ')
        finale = _run('EZOmega', ' *Finale:  ', x=-5, y=200)
        row = _page([title, neume(90, 100), finale, neume(0, 268)])
        self.assertEqual(row['marks'], [
            dict(mark='repeat', text='For the ending:', x=37.5, y=73.4, size=20),
            dict(mark='repeat', text='*Finale:', x=20, y=193.4, size=20),
        ])
        for spans in ([title], [title, neume(10, 100)], [finale, neume(20, 150)],
                      [title, neume(90, 220)], [_run('EZOmega', 'For the ending: sing'), neume(120, 100)]):
            self.assertEqual(_page(spans)['marks'], [])

    def test_byzantine_repeat_instructions(self):
        cue = '(Repeat the preceding sticheron: "We sing . . ."'
        row = _page([_run('Arial-ItalicMT', cue + '  '), _run('EZOmega', '(Repeat the one above)', y=120),
                     _run('EZOmega', 'We repeat the words.', y=160)])
        self.assertEqual(row['marks'], [dict(mark='repeat', x=2.5 * len(cue), y=73.4, size=20),
                                        dict(mark='repeat', x=55, y=113.4, size=20)])

    def test_repeat_counts(self):
        row = _page([_run('Helvetica', 'TWICE'), _run('Times', 'Twice:', y=120),
                     _run('EZ-Psaltica-Regular', 'a', y=132), _run('EZOmega', '(Thrice)', y=160),
                     _run('Times', 'twice as fast', y=200), _run('EZOmega', '(Thrice)', y=390),
                     _run('Geneva', 'THE', y=240), _run('Geneva', 'THRICE', x=23, y=240),
                     _run('Geneva', 'THRICE', y=360), _run('Geneva', '-', x=50, y=360),
                     _run('Type3 (1)', '(', y=280), _run('Type3 (2)', 'Twice', x=5, y=280),
                     _run('Type3 (1)', ')', x=30, y=280), _run('Times', 'twice', y=320)])
        self.assertEqual([m['y'] for m in row['marks']], [73.4, 113.4, 153.4, 273.4])

    def test_inline_ritard(self):
        row = _page([_run('Times-Bold', 'rit.'), _run('Times-Italic', '(repeat and ritard)', x=30),
                     _run('Arial', 'Do the ', y=170), _run('Arial-Bold', 'ritard', x=35, y=170)])
        self.assertEqual([m['mark'] for m in row['marks']], ['ritardando'])

    def test_repeat_after_a_line_break(self):
        row = _page([_run('Times', 'Read the words at the end.'),
                     _run('Times', '(thrice)', y=104), _run('Times-Italic', 'Repeat “The refrain”', y=130),
                     _run('EZPsaltica', 'a', y=180), _run('EZOmega', '(Twice)', y=216)])
        self.assertEqual([m['y'] for m in row['marks']], [123.4, 209.4])

    def test_printed_ison_position(self):
        row = _page([_run('Edwin-Bold', 'C#', x=110, size=10), _run('Times-Bold', 'Above'),
                     _run('Times', 'Ab', x=65), _run('TimesNewRoman,Bold', 'F♮', y=90)])
        self.assertEqual([(m['mark'], m['x'], m['ison']) for m in row['marks']],
                         [('sharp', 115, True), ('natural', 5, True)])

    def test_pitches_in_prose_and_lyrics(self):
        row = _page([_run('Times-Bold', 'Use F# here.'), _run('Times-Bold', 'Abíbus'),
                     _run('Times-Bold', 'Ab', y=100), _run('Times-Bold', '-', x=14, y=100),
                     _run('Times-Bold', 'Un.F#', y=150), _run('Times-Bold', 'Bb', y=220)])
        self.assertEqual([(m['mark'], m['x']) for m in row['marks']], [('sharp', 20), ('flat', 5)])

    def test_small_ison_sign(self):
        row = _page([_run('Optima-Bold', 'B', size=11), _run('Optima-Bold', 'b', x=5, size=9),
                     _run('Optima-Bold', 'A', size=11), _run('Optima-Bold', '#', x=28, size=9)])
        self.assertEqual(row['marks'], [dict(mark='flat', x=5, y=76.37, size=11, ison=True)])

    def test_subsets_with_anonymous_names(self):
        row = _page([_run('TT1', 'a', width=10.7), _run('TT1', 'e', x=42),
                     _run('TT1', 'k', x=48, width=4.88), _run('font012', '&', width=14.18, y=155),
                     _run('font012', 'b', x=35, y=155), _run('font012', 'œ', x=42, width=6.38, y=155),
                     _run('font012', 'U', y=210, size=12)])
        self.assertCountEqual([m['mark'] for m in row['marks']], ['natural', 'flat'])

    def test_large_text_commas(self):
        row = _page([_run('TimesNewRoman,Bold', ',', size=19), _run('TimesNewRomanPS-BoldMT', ',', y=170),
                     _run('TimesNewRoman,Bold', 'Lord,', y=225), _run('TimesNewRoman,Bold', ',', size=12)])
        self.assertEqual([(m['mark'], m['y']) for m in row['marks']], [('breath-mark', 80), ('breath-mark', 170)])

    def test_rotated_prose_commas(self):
        span = _run('TimesNewRoman,BoldItalic', 'Alaska,', size=16)
        span['dir'] = (0, 1)
        span['chars'] = [(code, gid, (y, x), box) for code, gid, (x, y), box in span['chars']]
        self.assertEqual(_page([span])['marks'], [])

    def test_arrow_accidentals(self):
        row = _page([_run('EngraverFontExtras', 'j', x=14, y=81.4), _run('Petrucci', 'œ', x=21),
                     _run('EngraverFontExtras', 'L', x=45), _run('Petrucci', 'a', x=45),
                     _run('Petrucci', 'œ', x=56)])
        self.assertEqual([(m['mark'], m['target_x']) for m in row['marks']],
                         [('flat-up', 23.5), ('sharp-down', 58.5)])

    def test_repeated_arrow_signature(self):
        clefs = [_run('Maestro', '&', x=10, y=y, width=14) for y in (60, 130, 200)]
        arrows = [_run('EngraverFontExtras', 'j', x=26, y=y) for y in (60, 130, 200)]
        head = _run('Maestro', 'œ', x=34, y=60)
        row = _page(clefs + arrows + [head])
        self.assertEqual(row['marks'], [])
        self.assertEqual(len(row['key_accidentals']), 3)
        self.assertEqual(_page(clefs + [arrows[0], head])['marks'][0]['target_x'], 36.5)

    def test_melody_and_ison_in_separate_runs(self):
        row = _page([_run('Maestro', '˙', x=42), _run('Maestro', 'n', x=26),
                     _run('Times', 'Amen'), _run('Maestro', '˙', x=33)])
        self.assertEqual(row['marks'][0]['target_x'], 44.5)

    def test_overprinted_instructions_and_split_lyrics(self):
        word = _run('Academico-Bold', 'poco rit')
        row = _page([word, dict(word), _run('Academico-Bold', 'poco rit', y=170),
                     _run('OttawaBold', 'SPI-', x=120), _run('OttawaBold', 'RIT,', x=150),
                     _run('Times', 'Legato sempre', y=260), _run('Times', 'Largo*', y=320)])
        self.assertEqual([m['mark'] for m in row['marks']], ['ritardando', 'ritardando', 'legato', 'largo'])
        self.assertEqual(row['marks'][-1]['x'], 15)

    def test_legacy_collisions(self):
        self.assertEqual(_glyph('Maestro', ord('>'), 0.39), 'accent')
        self.assertEqual(_glyph('Maestro', ord('>'), 0.72), 'bass')
        self.assertEqual(_glyph('Maestro', ord('%'), 0.57), 'segno')
        self.assertEqual(_glyph('Petrucci', ord('"'), 0.72), 'bass')
        self.assertEqual(_glyph('Petrucci', ord('"'), 0.45), 'caesura')
        self.assertEqual(_glyph('Petrucci', ord(','), 0.19), 'breath-mark')
        self.assertEqual(_glyph('Petrucci', ord(','), 0.68), 'fermata')
        self.assertIsNone(_glyph('Petrucci', ord(','), 0.33))
        self.assertIsNone(_glyph('Anastasia', ord('-'), 0.30))
        self.assertIsNone(_glyph('Maestro', ord('.'), 0.15))

    def test_glyph_positions(self):
        row = _page([_run('Maestro', 'Uu>', width=8), _run('Leland', '\ue4ce')])
        self.assertEqual([m['y'] for m in row['marks']], [76.4, 83.6, 77.0, 77.2])

    def test_tremblement(self):
        row = _page([_run('Bravura', '\ue589', x=10, width=12)])
        self.assertEqual(row['marks'], [dict(mark='tremblement', x=16, y=78.4, size=20)])

    def test_subset_codes(self):
        self.assertEqual(_glyph('Petrucci', ord('&'), 0.68), 'treble')
        self.assertEqual(_glyph('Petrucci', ord('&'), 0.29), 'head')
        self.assertEqual(_glyph('Petrucci', ord('&'), 0.24), 'sharp')
        self.assertEqual(_glyph('Petrucci', ord('&'), 0.20), 'natural')
        symbols = [_run('CIDFont+F3', '\uf023\uf0cf', x=56, width=5.8)]
        self.assertEqual(_page(symbols)['coverage'], 'unsupported')
        symbols.append(_run('CIDFont+F3', '\uf026', width=13.6))
        self.assertEqual(_page(symbols)['marks'][0]['mark'], 'sharp')
        symbols = [_run('CIDFont+F1', '\ue050\ue0a4\ue4ce')]
        self.assertEqual(_page(symbols)['marks'][0]['mark'], 'breath-mark')
        self.assertEqual(_glyph('Maestro', 0xFFFD, 0.214), 'breath-mark')
        self.assertEqual(_glyph('Maestro', 0xFFFD, 0.390), 'accent')
        self.assertIsNone(_glyph('Maestro', 0xFFFD, 0.210))

    def test_marcato_has_its_own_shape(self):
        self.assertEqual(_glyph('Bravura', 0xE4AC, 0.3), 'strong-accent')
        self.assertEqual(_glyph('Leland', 0xE4AD, 0.3), 'strong-accent')
        self.assertEqual(_glyph('Aloisen', 0xC2, 0.265), 'strong-accent')
        self.assertIsNone(_glyph('Aloisen', 0xC2, 0.300))
        self.assertIsNone(_glyph('Times', 0xC2, 0.265))

    def test_unmapped_glyphs(self):
        for name, widths in [('TT01', [709, 319, 328, 236]), ('Emmentaler-23', [641, 329, 346, 274]),
                             ('Emmentaler-26', [671, 329, 346, 275])]:
            spans = [_run(name, '\ufffd', x=x, width=w / 50) for x, w in zip((0, 45, 85, 78), widths)]
            self.assertEqual(_page(spans[1:])['marks'], [])
            self.assertEqual(_page(spans)['marks'][0]['mark'], 'sharp')

    def test_compact_courtesy_flat(self):
        for char in ('{', '\uf07b'):
            spans = [_run('Maestro', char, x=12, y=81.1, width=7.28), _run('Maestro', 'œ', x=22)]
            sign, = _page(spans)['marks']
            self.assertEqual((sign['mark'], sign['target_y']), ('flat', 80))
        self.assertIsNone(_glyph('Maestro', ord('{'), 0.126))
        self.assertIsNone(_glyph('Anastasia', ord('{'), 0.364))

    def test_courtesy_symbols_in_maestro_subsets(self):
        self.assertEqual(_glyph('Maestro', 0x201C, 0.384), 'natural')
        self.assertEqual(_glyph('Maestro', 0x39C, 0.435), 'natural')
        self.assertEqual(_glyph('Maestro', 0xF8E5, 0.480), 'sharp')
        self.assertIsNone(_glyph('Maestro', 0x201C, 0.258))
        self.assertIsNone(_glyph('Leland', 0xF5D5, 0.432))
        self.assertEqual([_glyph('FinaleMaestro', code, w) for code, w in
                          [(0xF5D5, 0.432), (0xF5D6, 0.432), (0xF5D7, 0.484)]], ['flat', 'natural', 'sharp'])

    def test_small_flat_above_the_next_note(self):
        spans = [_run('Maestro', 'œ', x=11), _run('Maestro', 'i', x=19, y=65, width=3.12),
                 _run('Maestro', 'œ', x=23, y=77.5)]
        sign, = _page(spans)['marks']
        self.assertEqual((sign['mark'], sign['target_x'], sign['placement']), ('flat', 25.5, 'above'))
        self.assertTrue(sign['editorial'])
        self.assertIsNone(_glyph('Maestro', ord('i'), 0.300))

    def test_parenthesized_sharp(self):
        spans = [_run('Maestro', '[', x=12, y=81.1), _run('Maestro', 'œ', x=22)]
        self.assertEqual(_page(spans)['marks'][0]['target_y'], 80)

    def test_smaller_accidental(self):
        spans = [_run('Maestro', 'n', x=12, y=78.6, size=18), _run('Maestro', 'œ', x=21),
                 _run('Maestro', 'n', x=34, y=77.5, size=18), _run('Maestro', 'œ', x=44)]
        self.assertEqual([m['target_x'] for m in _page(spans)['marks']], [23.5])

    def test_music_subsets_with_distinct_clef_widths(self):
        for clef, head, width in [(0.676, 'œ', 0.291), (0.708, '˙', 0.328)]:
            row = _page([_run('TT1', '&', width=clef * 20), _run('TT1', '#', x=56),
                         _run('TT1', head, x=63, width=width * 20)])
            self.assertEqual(row['marks'][0]['mark'], 'sharp')
        self.assertEqual(_glyph('Anastasia', 0xFFFD, 0.224), 'sharp')
        self.assertEqual(_glyph('Anastasia', 0xFFFD, 0.658), 'fermata')
        self.assertEqual(_glyph('MaestroSubset', 0xFFFD, 0.662), 'fermata')

    def test_staccato_and_duration_dots(self):
        heads = [_run('Maestro', 'œ', x=x) for x in (50, 75, 100)]
        rhythm = [_run('Maestro', '.', x=x) for x in (58, 83, 108)]
        self.assertEqual(_page(heads + rhythm)['marks'], [])
        dots = [_run('Maestro', '.', x=x, y=59) for x in (50, 75, 100)]
        marks = _page(heads + rhythm + dots + dots)['marks']
        self.assertEqual([m['mark'] for m in marks], ['staccato'] * 3)

    def test_metronome_range(self):
        span = _run('Petrucci', '\uf037\uf032\uf02d\uf037\uf036')
        self.assertEqual(_page([span])['marks'], [])
        row = _page([_run('Times', 'Allegro'), _run('Maestro', 'q=72-76', x=45)])
        self.assertEqual([m['mark'] for m in row['marks']], ['allegro', 'metronome'])
        self.assertEqual(row['marks'][1]['text'], '♩ = 72-76')

    def test_english_words_next_to_metronome(self):
        row = _page([_run('Times', 'Gently ﬂowing (in 2)'), _run('Maestro', 'q=65', x=112),
                     _run('Times', 'Gently/Slower', y=180), _run('Times', '♩=54', x=80, y=180),
                     _run('Times', 'Gently', y=280), _run('Times', 'Slowly', x=400)])
        self.assertEqual([m['mark'] for m in row['marks']],
                         ['gently-flowing', 'gently-slower', 'metronome', 'metronome'])

    def test_suggested_tempo(self):
        row = _page([_run('Times-Bold', 'Not too fast (suggested tempo '), _run('Maestro', 'q=63', x=150)])
        self.assertEqual([(m['mark'], m['x']) for m in row['marks']], [('not-too-fast', 30), ('metronome', 160)])

    def test_english_staff_headings(self):
        row = _page([_run('Times', 'Verse 2 - Fast', y=60), _run('Maestro', '&', width=14),
                     _run('Times', 'slowly', x=132, y=60), _run('Times', 'Tone 1 - Slow', x=180, y=60),
                     _run('Times', 'the', x=40, y=98), _run('Times', 'Fast', x=60, y=98),
                     _run('Times', 'Maestoso & slowly', y=180), _run('Maestro', 'œ', x=50, y=210)])
        self.assertEqual([m['mark'] for m in row['marks']], ['fast', 'slowly', 'slow', 'maestoso-slowly'])
        self.assertEqual(row['marks'][0]['x'], 60)

    def test_repeat_instructions_with_counts(self):
        row = _page([_run('Times', '3 times (Final time more majestic)'),
                     _run('Times', 'Repeat 4 times, quickly, when singing 40 LHMs.', y=160)])
        self.assertEqual([m['mark'] for m in row['marks']], ['repeat', 'repeat'])

    def test_tempo_positions_in_headings(self):
        row = _page([_run('Times', '3 Fast', y=60), _run('Maestro', '&', width=14),
                     _run('Times', '2.Very fast', y=120), _run('Maestro', '&', y=140, width=14),
                     _run('Times', 'Glory, Slow, Tone 8', y=180), _run('Maestro', '&', y=200, width=14),
                     _run('Times', '; Gently flowing', y=240), _run('Times', 'Tone 6Quickly', y=300),
                     _run('Maestro', '&', y=320, width=14)])
        self.assertEqual([(m['mark'], m['x']) for m in row['marks']],
                         [('fast', 20), ('very-fast', 32.5), ('slow', 45),
                          ('gently-flowing', 45), ('quickly', 47.5)])

    def test_split_tempo_and_lyrics(self):
        row = _page([_run('Times', 'With'), _run('Times', '\xa0', x=20), _run('Times', 'Motion', x=25),
                     _run('Times', 'slowly', y=120), _run('Times-Italic', 'Preserve', y=120, x=34),
                     _run('Maestro', '&', width=14, y=140), _run('Times-Bold', 'majestic', y=180),
                     _run('Times-Bold', 'and', y=180, x=68), _run('Maestro', '&', width=14, y=200)])
        self.assertEqual(row['marks'], [dict(mark='with-motion', x=27.5, y=73.4, size=20)])

    def test_punctuation_in_tempo_and_lyrics(self):
        row = _page([_run('Times-Bold', 'Slowly; '), _run('Maestro', 'q »', x=43),
                     _run('Times-Bold', 'ca. 48', x=63), _run('Times', 'Fast;', y=180),
                     _run('Maestro', '&', width=14, y=200), _run('Times', 'joyfully', y=240),
                     _run('Times', '‐', x=16, y=240), _run('Maestro', '&', width=14, y=260)])
        self.assertEqual([m['mark'] for m in row['marks']], ['slowly', 'metronome'])

    def test_sonata_replacement_glyphs(self):
        row = _page([_run('Sonata', '♯', x=20, width=4), _run('Sonata', '\ufffd', x=26, width=6),
                     _run('Sonata', '\ufffd', x=40, width=8.34), _run('Sonata', '\ufffd', x=65, width=3.64)])
        self.assertEqual([m['mark'] for m in row['marks']], ['accent', 'breath-mark', 'sharp'])
        self.assertEqual(row['marks'][-1]['target_x'], 29)

    def test_duplicate_and_invisible_glyphs(self):
        s = _run('Leland', '\ue4a0\ue4a2\ue4a4\ue4ce\ue4d1\ue566\ue567\ue56d\ue047\ue048')
        row = _page([s, s, dict(_run('Maestro', 'U'), type=3), dict(_run('Maestro', 'u'), opacity=0)])
        self.assertEqual(row['coverage'], 'partial')
        self.assertEqual([m['mark'] for m in row['marks']],
                         ['accent', 'staccato', 'tenuto', 'breath-mark', 'caesura', 'trill-mark', 'turn',
                          'mordent', 'segno', 'coda'])
        self.assertEqual(_page([])['coverage'], 'unsupported')
        self.assertEqual(_page([_run('Unknown', 'nU,b#')])['coverage'], 'unsupported')

    def test_accidentals(self):
        row = _page([
            _run('Maestro', '&', x=10, width=14), _run('Maestro', 'b', x=30, y=75),
            _run('Maestro', 'œ', x=60), _run('Maestro', 'nœ', x=90), _run('Maestro', '#', x=130, y=70),
        ])
        self.assertEqual([m['mark'] for m in row['key_accidentals']], ['flat'])
        self.assertEqual([m['mark'] for m in row['unclear_accidentals']], ['sharp'])
        self.assertEqual(row['marks'], [dict(mark='natural', x=92.5, y=80, size=20, target_x=97.5, target_y=80)])

    def test_editorial_sharp_over_a_chord_uses_the_named_pitch(self):
        row = _page([_run('Petrucci', '&', x=20, y=85, width=14),
                     _run('Petrucci', '#', x=70, y=60, size=15, width=3.54),
                     _run('Petrucci', 'œ', x=70, y=80), _run('Petrucci', 'œ', x=70, y=85),
                     _run('Times', 'The use of a G', x=20, y=141.25, size=10),
                     _run('Bach', '!', x=90, y=140, size=10, width=3.36),
                     _run('Times', ' in the places marked with ', x=94, y=141.25, size=10),
                     _run('Bach', '!', x=229, y=140, size=10, width=3.36),
                     _run('Times', ' is optional.', x=233, y=141.25, size=10)])
        mark, = row['marks']
        self.assertEqual((mark['mark'], mark['target_y'], mark['placement']), ('sharp', 85, 'above'))
        self.assertEqual(len(row['non_note_accidentals']), 2)

    def test_bach_sharp_in_a_chord_and_in_text(self):
        row = _page([_run('Bach', '!', x=21, y=60, size=15, width=5.04),
                     _run('Petrucci', 'œ', x=20, y=80), _run('Petrucci', 'œ', x=20, y=85),
                     _run('Times', 'G', x=40, y=110, size=10), _run('Bach', '!', x=45, y=108.75, size=10, width=3.36)])
        note, = row['marks']
        self.assertEqual((note['mark'], note['placement'], note['target_y']), ('sharp', 'above', 80))
        self.assertTrue(note['editorial'])
        self.assertEqual(row['non_note_accidentals'][0]['context'], 'prose')
        self.assertEqual(row['key_accidentals'] + row['unclear_accidentals'], [])
        self.assertIsNone(_glyph('Bach', ord('!'), .22))

    def test_editorial_signs_on_outer_chord_notes(self):
        row = _page([_run('Petrucci', '#', x=20, y=50, width=4),
                     _run('Petrucci', 'œ', x=20, y=75), _run('Petrucci', 'œ', x=20, y=80),
                     _run('Maestro', '[', x=80, y=96, width=8), _run('Maestro', 'œ', x=80, y=80),
                     _run('Maestro', 'œ', x=80, y=85)])
        self.assertEqual([(m['placement'], m['target_y'], m['editorial']) for m in row['marks']],
                         [('above', 75, True), ('below', 85, True)])

    def test_diamond_and_parenthesis(self):
        row = _page([_run('Maestro', 'n', x=20, width=4), _run('Maestro', 'O', x=24, width=6),
                     _run('Petrucci', '(', x=60, width=4.82), _run('Petrucci', 'œ', x=66)])
        self.assertEqual([m['target_x'] for m in row['marks']], [27])
        self.assertEqual(row['unclear_accidentals'], [])

    def test_ison_letter_before_music_glyph(self):
        row = _page([_run('Times', 'B', x=20, y=82, width=8, size=12),
                     _run('Maestro', 'b', x=28, width=2.5, size=12),
                     _run('Petrucci', '#', x=100)])
        self.assertEqual(row['marks'], [dict(mark='flat', x=25.25, y=78.04, size=12, ison=True)])
        self.assertEqual([m['mark'] for m in row['unclear_accidentals']], ['sharp'])

    def test_pitch_options_above_a_clef(self):
        row = _page([_run('Times', 'Sing either A', x=0, y=30, size=10),
                     _run('Petrucci', 'n', x=65, y=25, size=10, width=2),
                     _run('Times', 'or A', x=70, y=30, size=10),
                     _run('Petrucci', 'b', x=90, y=25, size=10, width=2),
                     _run('Petrucci', '&', x=0, y=100, width=14)])
        cue, = row['marks']
        self.assertEqual((cue['mark'], cue['text'], cue['onset']), ('pitch-options', 'Sing either A♮ or A♭', 0))
        self.assertEqual([s['context'] for s in row['non_note_accidentals']], ['pitch-options'] * 2)
        self.assertEqual(row['unclear_accidentals'], [])

    def test_small_sharps_in_text_and_the_margin(self):
        row = _page([_run('Arial', 'Heading', x=0, y=20, size=10),
                     _run('Maestro', '#', x=35, y=17, size=10, width=2),
                     _run('Petrucci', 'œ', x=40, y=80),
                     _run('Maestro', '#', x=95, y=120, size=10, width=2),
                     _run('Maestro', '#', x=55, y=85, size=10, width=2)])
        self.assertEqual([s['context'] for s in row['non_note_accidentals']], ['prose', 'margin'])
        self.assertEqual([s['x'] for s in row['unclear_accidentals']], [56])

    def test_cancellation_and_bar_line(self):
        page = Mock()
        page.rect.contains.return_value = True
        page.get_cdrawings.return_value = [dict(items=[('l', (10, 70), (10, 90))])]
        row = _page([_run('Leland', '\ue261', x=13), _run('Petrucci', 'n', x=80),
                     _run('Petrucci', 'n', x=86, y=87.5), _run('Petrucci', 'b', x=92, y=90)], page)
        self.assertEqual(len(row['key_accidentals']), 4)
        self.assertEqual(row['unclear_accidentals'], [])

    def test_first_note_after_clef(self):
        row = _page([_run('Maestro', '&', x=10, width=14), _run('Maestro', 'b', x=31, y=77.5),
                     _run('Maestro', 'œ', x=38, y=77.5)])
        self.assertEqual(row['marks'][0]['target_x'], 40.5)
        self.assertEqual(row['key_accidentals'], [])
        self.assertEqual(row['unclear_accidentals'], [])

    def test_first_chord_after_clef(self):
        row = _page([_run('Maestro', '&', x=10, width=14), _run('Maestro', '#', x=34, y=82.5),
                     _run('Maestro', 'œ', x=43, y=82.5), _run('Maestro', '˙', x=43, y=90)])
        self.assertEqual(row['marks'][0]['target_x'], 45.5)

    def test_separate_voices_at_one_pitch(self):
        runs = []
        for head_x, sign_x, sign in [(48, 26, 'n'), (40, 32, '#')]:
            run = _run('Maestro', '˙', x=head_x, width=6)
            run['chars'].extend(_run('Maestro', sign, x=sign_x)['chars'])
            runs.append(run)
        row = _page(runs)
        self.assertEqual([(m['mark'], m['target_x']) for m in row['marks']],
                         [('natural', 51), ('sharp', 43)])

    def test_ison_sign_in_a_run_of_diamonds(self):
        melody = _run('Maestro', 'œ', x=40, width=6)
        ison = _run('Maestro', 'O', x=46, width=6)
        ison['chars'].extend(_run('Maestro', '#', x=33)['chars'])
        ison['chars'].extend(_run('Maestro', 'OO', x=75, y=77.5, width=6)['chars'])
        row = _page([melody, ison])
        self.assertEqual([(m['mark'], m['target_x']) for m in row['marks']], [('sharp', 49)])

    def test_cancel_old_key_before_two_flats(self):
        run = _run('Petrucci', 'n', x=20, y=80)
        run['chars'].extend(_run('Petrucci', 'b', x=26, y=90)['chars'])
        run['chars'].extend(_run('Petrucci', 'b', x=32, y=82.5)['chars'])
        row = _page([run, _run('Petrucci', 'œ', x=48, y=82.5)])
        self.assertEqual(row['marks'], [])
        self.assertEqual([m['mark'] for m in row['key_accidentals']], ['natural', 'flat', 'flat'])

    def test_lyric_macron(self):
        row = _page([_run('Maestro', '-', y=72), _run('Times', 'e', y=80, size=12),
                     _run('Petrucci', '-', x=20, y=68), _run('Times', 'e', x=20, y=80, size=12)])
        self.assertEqual([m['x'] for m in row['marks']], [22.5])

    def test_clipped_system(self):
        page = Mock()
        page.read_contents.return_value = b'q 0 0 100 90 re W n'
        page.get_images.return_value = []
        page.get_texttrace.return_value = [dict(_run('Maestro', 'U', x=2), seqno=0),
                                           dict(_run('Maestro', 'U', x=2, y=180), seqno=1)]
        span = dict(chars=[dict(origin=(2, 80))])
        page.get_text.return_value = dict(blocks=[dict(lines=[dict(spans=[span])])])
        self.assertEqual(len(_page(_visible_spans(page))['marks']), 1)

    def test_later_image_covers_text(self):
        page = Mock()
        page.read_contents.return_value = b''
        page.get_images.return_value = [1]
        page.get_texttrace.return_value = [
            dict(_run('Times', 'Allegro'), seqno=0),
            dict(_run('Leland', '\ue4a0\ue4a2', x=32), seqno=1),
            dict(_run('Maestro', 'U'), seqno=3),
        ]
        page.get_bboxlog.return_value = [
            ('fill-text', (0, 60, 35, 80)), ('fill-text', (32, 60, 42, 80)),
            ('fill-image', (0, 40, 36, 85)), ('fill-text', (0, 60, 5, 80)),
        ]
        row = _page(_visible_spans(page))
        self.assertEqual([m['mark'] for m in row['marks']], ['staccato', 'fermata'])

    def test_text(self):
        row = _page([_run('Times-Italic', 'Spi-rit.'), _run('Times', 'a fine day'),
                     _run('Times-Bold', 'D.S. al Fine'), _run('Times', 'Allegro'),
                     _run('Times-Italic', 'poco rit.'), _run('Times-Italic', 'a tempo')])
        self.assertEqual([m['mark'] for m in row['marks']],
                         ['dal-segno-al-fine', 'allegro', 'ritardando', 'a-tempo'])

    def test_end_after_a_numbered_verse(self):
        for y in (100, 128, 220):
            run = _run('Arial', 'End here after' + (' ' if y == 100 else ''), y=100)
            run['chars'] += _run('Arial', 'Verse 7', x=75 if y == 100 else 0, y=y)['chars']
            entries = _page([run])['marks']
            if y == 220:
                self.assertEqual(entries, [])
            else:
                entry, = entries
                self.assertEqual((entry['mark'], entry['text']), ('fine', 'End here after Verse 7'))

    def test_directions_on_multiple_staves(self):
        run = _run('Times', 'D.C. al Fine', y=100)
        run['chars'].extend(_run('Times', 'D.C. al Fine', y=155)['chars'])
        row = _page([run, _run('CIDFont+F3', 'poco rit.'), _run('Times-Italic', 'più mosso'),
                     _run('Times', 'RIT'), _run('Times-Bold', 'Presto')])
        self.assertEqual([m['mark'] for m in row['marks']],
                         ['da-capo-al-fine', 'da-capo-al-fine', 'ritardando', 'piu-mosso', 'presto'])
        self.assertEqual(row['marks'][2]['x'], 22.5)

    def test_modifier_in_two_pdf_runs(self):
        row = _page([_run('Times-Italic', 'p'), _run('Times-Italic', 'oco rit.', x=5),
                     _run('Times-Italic', ' rit.', x=125), _run('Times-Italic', 'molto', x=100, size=18)])
        self.assertEqual([m['x'] for m in row['marks']], [22.5, 125])

    def test_coda_with_caption(self):
        row = _page([_run('Times', 'Coda', x=31, y=79, size=12),
                     _run('Maestro', 'ﬁ', x=10, width=9.64), _run('Times', 'Coda', x=82, size=12)])
        symbol, standalone = row['marks']
        self.assertEqual(symbol['mark'], 'coda')
        self.assertEqual(symbol['x'], 14.82)
        self.assertEqual(symbol['caption']['x'], 41)
        self.assertEqual(standalone['x'], 92)


if __name__ == '__main__':
    unittest.main()
