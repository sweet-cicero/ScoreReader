"""Check navigation instructions near sung entries and phrase boundaries."""
import unittest
from fractions import Fraction

from scorereader import byzantine, byz_repeats, expression, markings, vector, vector_repeats


def _staff(y=100, system=0):
    return dict(lines=[y + i * 10 for i in range(5)], x0=20, x1=500, system=system)


def _note(x, onset=0, length=1, voice=1):
    return dict(x=x, onset=Fraction(onset), length=Fraction(length), voice=voice)


def _words(text, x, y, width=30):
    return [dict(text=t, x0=x + i * width, x1=x + (i + 1) * width - 2, top=y - 7, bottom=y + 7)
            for i, t in enumerate(text.split())]


class NavigationPositionTest(unittest.TestCase):
    def test_count_above_a_slurred_syllable(self):
        staff = dict(rows=[100, 110, 120, 130, 140], x0=20, x1=500)
        notes = [_note(75), _note(140, 1, 2), _note(185, 3, 2), _note(230, 5, 4),
                 dict(_note(140, 1, 2, 2), slur_start=True), dict(_note(185, 3, 2, 2), slur_stop=True)]
        for edges, expected in [([], 1), ([(174, 'repeat_backward')], 3)]:
            staff['repeat_edges'] = edges
            signs = expression.vector(_words('(twice)', 122, 78, 71), [staff])
            event, = markings.attach([staff], {0: [dict(notes=notes)]}, signs)
            self.assertEqual((event['voice'], event['onset']), (1, expected))

    def test_count_above_first_sung_note(self):
        for opening in ([], [dict(notes=[], rests=[_note(60, length=4)])]):
            bars = opening + [dict(notes=[_note(140), _note(166, 1)])]
            signs = expression.vector(_words('(Twice)', 125, 70), [_staff()])
            event, = markings.attach([_staff()], {0: bars}, signs)
            self.assertEqual((event['bar'], event['onset']), (len(opening), 0))

    def test_coda_between_notes_before_a_matching_final_ending(self):
        staves = [dict(rows=[y + 10 * k for k in range(5)], system=i, number=0, x0=20, x1=500)
                  for i, y in enumerate((100, 240))]
        signs = [dict(mark='coda', x=x, y=y) for x, y in ((150, 80), (42, 220))]
        for pitches, onset in [([64, 65, 67], 1), ([64, 65, 69], 0)]:
            bars = {0: [dict(notes=[dict(_note(120 + 64 * i, i), midi=m)
                                    for i, m in enumerate([67, 64, 65, 67])])],
                    1: [dict(notes=[dict(_note(80 + 64 * i, i), midi=m) for i, m in enumerate(pitches)])]}
            first, ending = markings.attach(staves, bars, signs)
            self.assertEqual((first['x'], first['onset'], ending['onset']), (150, onset, 0))

    def test_shared_jump(self):
        bars = [dict(notes=[_note(410, voice=2), _note(415)])]
        event, = markings.attach([_staff()], {0: bars}, [dict(mark='da-capo-al-fine', x=420, y=165)])
        self.assertEqual((event['voice'], event['placement']), (1, 'below'))

    def test_instruction_over_a_second_ending(self):
        bars = [dict(notes=[_note(75), _note(180, 1)]), dict(notes=[_note(225, length=4)])]
        signs = expression.vector(_words('Repeat as needed', 180, 70), [_staff()])
        event, = markings.attach([_staff()], {0: bars}, signs)
        self.assertEqual((event['bar'], event['onset']), (1, 0))

    def test_instruction_over_an_entry(self):
        bars = [dict(notes=[_note(75), _note(100, 1)])]
        signs = expression.vector(_words('Repeat as needed', 60, 70), [_staff()])
        event, = markings.attach([_staff()], {0: bars}, signs)
        self.assertEqual((event['bar'], event['onset']), (0, 0))

    def test_ending_description_beside_a_coda_caption(self):
        bars = [dict(notes=[_note(95), _note(150, 1)])]
        coda = dict(mark='coda', text='Coda', staff=0, x=75, y=66, box=[55, 60, 95, 72])
        label = dict(mark='repeat', text='(Final ending)', staff=0, x=155, y=67,
                     box=[123, 60, 187, 74], target_x=133)
        for caption, onset in [(coda, 0), (dict(coda, y=48), 1)]:
            events = markings.attach([_staff()], {0: bars}, [caption, label])
            self.assertEqual(events[-1]['onset'], onset)
            self.assertEqual(events[-1]['text'], '(Final ending)')

    def test_capitals_between_staves(self):
        staves = [_staff(), _staff(240)]
        sign, = expression.vector(_words('TWICE', 490, 191), staves)
        self.assertEqual((sign['staff'], sign['target_x']), (0, 500))

    def test_quoted_refrain_between_systems(self):
        staves = [_staff(), _staff(200, 1)]
        sign, = expression.vector(_words('REPEAT: “We magnify...”', 380, 171), staves)
        self.assertEqual((sign['staff'], sign['target_x']), (0, 500))

    def test_second_title_at_the_end_of_the_bar(self):
        bars = [dict(notes=[_note(104, length=3)], rests=[_note(193, 3)]), dict(notes=[_note(275)])]
        signs = expression.vector(_words('Repeat “Save us,” then “Both now”', 60, 70), [_staff()])
        event, = markings.attach([_staff()], {0: bars}, signs)
        self.assertEqual((event['bar'], event['onset']), (0, 4))

    def test_margin_instructions_across_two_or_three_lines(self):
        staff = _staff()
        staff['x0'] = 120
        for lines, x, target in [
                (['Alternate', 'ending:'], 45, 120),
                (['Repeat,', 'except last time move on'], 485, 500),
                (['Repeat twice, then', 'the third time with', 'the 3rd ending:'], 520, 500)]:
            with self.subTest(lines=lines):
                words = [w for i, line in enumerate(lines) for w in _words(line, x, 103 + i * 17)]
                sign, = expression.vector(words, [staff])
                self.assertEqual((sign['text'], sign['target_x']), (' '.join(lines), target))
                self.assertEqual(expression.without_markings(words, [sign]), [])
                if target == 500:
                    self.assertEqual(sign['y'], 103)

    def test_next_page_footnote_follows_the_release(self):
        for text in ('*Alternate ending on next page', '[ *ALTERNATIVE ENDING NEXT PAGE ]'):
            staves = [_staff(), _staff(230, 1)]
            signs = expression.vector(_words(text, 260, 182), staves)
            event, = markings.attach(staves, {0: [dict(notes=[_note(180, 3)])]}, signs)
            self.assertEqual((event['staff'], event['onset'], event['placement']), (0, 4, 'below'))
            self.assertEqual(event['text'], text.strip('[] '))

    def test_printed_directions_for_alternate_endings(self):
        for text in ('Final ending:', '(if repeated)', '(Last time only)', 'Original Ending',
                     'Final refrain ending:', 'Alternate Ending', '1st Ending Monday', '2nd Ending',
                     'For the ending:', 'At the third time, end with the following:', 'Optional Third Ending',
                     'Third and final time', 'THIRD TIME: Clergy', 'Choir: First and third time',
                     'Prior to final ending', 'Clergy: Second and fourth time', 'Final Cadence',
                     'Alternate ending by A. Singer:', 'Alternative ending 1 (Author):', 'Second and final time',
                     'Alternative ending - Sticheron 2', 'Third Ending', 'Final & Third Ending:',
                     'First time endings:', '(Final response)', 'For the final ending:', '(*Final ending)'):
            with self.subTest(text=text):
                staves = [_staff(), _staff(200, 1)]
                signs = expression.vector(_words(text, 58, 171), staves)
                event, = markings.attach(staves, {1: [dict(notes=[_note(70), _note(230, 1)])]}, signs)
                self.assertEqual((event['text'], event['mark'], event['staff'], event['onset']),
                                 (text, 'repeat', 1, 0))

    def test_printer_splits_reference_star_and_parenthesis(self):
        words = _words('* ) ALTERNATIVE ENDING:', 48, 70, width=10)
        sign, = expression.vector(words, [_staff()])
        self.assertEqual((sign['text'], sign['box'][0]), ('*)ALTERNATIVE ENDING:', 48))

    def test_pass_number_above_the_first_quarter_note(self):
        words = _words('2. (Optional ending)', 65, 65)
        signs = expression.vector(words, [_staff()])
        bars = [dict(notes=[_note(70), _note(104, 1)])]
        event, = markings.attach([_staff()], {0: bars}, signs)
        self.assertEqual((event['text'], event['onset']), ('(Optional ending)', 0))

    def test_separate_reference_star_in_an_ending(self):
        words = _words('* Final ending:', 56, 70)
        words[0]['x1'] = words[1]['x0'] - 4
        sign, = expression.vector(words, [_staff()])
        self.assertEqual((sign['text'], sign['box'][0]), ('* Final ending:', 56))

    def test_ending_descriptions_in_lyrics_and_prose(self):
        for text, y in [('the final time we sing', 70), ('the final ending', 70), ('final time', 165),
                        ('Final Litany', 70), ('Notes || Typical Ending', 66), ('An alternate ending is available', 70)]:
            with self.subTest(text=text):
                self.assertEqual(expression.vector(_words(text, 58, y), [_staff()]), [])

    def test_lowercase_fine_after_a_shared_final_barline(self):
        staves = [_staff(), _staff(220)]
        word = dict(_words('fine', 520, 180)[0], fontname='Times-Italic')
        sign, = expression.vector([word], staves)
        self.assertEqual((sign['staff'], sign['target_x']), (0, 500))
        event, = markings.attach(staves, {0: [dict(notes=[_note(410, length=2)])]}, [sign])
        self.assertEqual((event['mark'], event['placement'], event['onset']), ('fine', 'below', 2))
        self.assertEqual(expression.vector([dict(word, x0=420, x1=448)], staves), [])
        self.assertEqual(expression.vector([word], [_staff(), _staff(220, 1)]), [])
        self.assertEqual(expression.vector([word, *_words('linen', 555, 180)], staves), [])

    def test_end_after_a_numbered_verse(self):
        from scorereader.abc_export import _marking_abc
        from scorereader.music import _direction_xml

        bars = [dict(notes=[_note(320), _note(377, 1), _note(425, 2)])]
        for text, words in [('End here after Verse 5', _words('End here after', 355, 62, 20)
                             + _words('Verse 5', 355, 78, 20)),
                            ('End here after verse 2.', _words('End here after verse 2.', 330, 70, 20))]:
            sign, = expression.vector(words, [_staff()])
            self.assertEqual(expression.without_markings(words, [sign]), [])
            event, = markings.attach([_staff()], {0: bars}, [sign])
            self.assertEqual((event['mark'], event['onset'], event['text']), ('fine', 1, text))
            self.assertEqual(_marking_abc(event), f'"^{text}"')
            self.assertIn(f'<words>{text}</words>', _direction_xml(event, Fraction(0), 4))

    def test_end_instruction_needs_a_close_number_above_the_staff(self):
        first = _words('End here after', 310, 62)
        for line in [[], _words('Verse 3', 60, 78), _words('Verse 3', 310, 110),
                     _words('Verse 0', 310, 78), _words('Verse 3 again', 310, 78)]:
            self.assertEqual(expression.vector(first + line, [_staff()]), [])
        for y in (60, 170):
            words = _words('End here after Verse 2', 310, y)
            self.assertEqual(expression.vector(words, [_staff(110 if y == 170 else 220)]), [])

    def test_fine_above_a_closing_repeat(self):
        staves = [_staff(), dict(_staff(220, 1), repeat_edges=[(465, 'repeat_backward')])]
        sign, = expression.vector(_words('Fine', 450, 179), staves)
        self.assertEqual(sign['staff'], 1)

    def test_dashed_barline(self):
        staff = dict(_staff(), gap=10, index=0, top=100, bottom=140)
        strokes = [dict(top=y, bottom=y + 8, x=160) for y in (100, 115, 130)]
        self.assertEqual(vector._short_barlines([staff], strokes, []), {0: 0})
        bars = [dict(notes=[_note(100)]), dict(notes=[_note(185)])]
        vector_repeats.attach(bars, set(), staff['short_styles'])
        self.assertEqual(bars[0]['bar_style'], 'dashed')
        self.assertNotIn('bar_style', bars[1])
        strokes[1]['x'] += 4
        self.assertEqual(vector._short_barlines([staff], strokes, []), {})
        self.assertEqual(staff['short_styles'], {})

    def test_repeat_precedes_tick_style_on_a_rest(self):
        bars = [dict(notes=[], rests=[_note(100)]), dict(notes=[_note(210)])]
        vector_repeats.attach(bars, {(175, 'repeat_backward')}, {175: 'tick', 290: 'tick'})
        self.assertNotIn('bar_style', bars[0])
        self.assertTrue(bars[0]['repeat_backward'])
        self.assertEqual(bars[1]['bar_style'], 'tick')

    def test_octave_ison_after_a_unison(self):
        unison = dict(x=100, place=-2, stem_x=105, head=dict(lyric='Lord'))
        octaves = [dict(x=118, place=p, stem_x=None, head=dict(breve=True, hollow=True)) for p in (-9, -2)]
        bar = [[unison], octaves]
        marks, = vector._drones([bar], [], 10)
        self.assertEqual(bar, [[unison]])
        self.assertEqual([(m['x'], m['place']) for m in marks], [(100, -9)])

    def test_neanes_count(self):
        row = dict(y=100, top=80, size=20, items=[dict(font='Neanes')])
        for y, side in [(91, 'above'), (97, 'below')]:
            _, signs = byz_repeats.read(_words('(Twice)', 200, y), [row], [dict(row=0)])
            self.assertEqual(signs[0]['placement'], side)

    def test_held_cadence_with_hapli(self):
        signs = [('!', 100), (':', 118), ('}', 118), ('!', 125), ('S', 143), ('0', 150), ('a', 168), ('v', 188)]
        items = []
        for i, (code, x) in enumerate(signs):
            width = 18 if code in '!0v' else 0
            items.append(dict(x0=x, x1=x + width, cx=x + width / 2, top=140, bottom=160,
                              size=20, font='EZPsaltica', code=ord(code), text='', _ord=i))
        rows = byzantine._cluster_rows(items)
        notes, _ = byzantine._attach_modifiers_and_emit(rows, 'EZ', 31, 'diatonic_di')
        self.assertEqual([n['length'] for n in notes], [Fraction(3, 2), Fraction(1, 2), 2])
