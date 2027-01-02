"""Check tempo, expression, and navigation instructions."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scorereader import dynamics, expression, markings
from scorereader.markings import DIRECTIONS


def _word(text, x, y=76, width=20):
    return dict(text=text, x0=x, x1=x + width, top=y - 7, bottom=y + 7)


_STAVES = [dict(x0=20, x1=500, lines=[100, 110, 120, 130, 140])]


class ExpressionTest(unittest.TestCase):
    def test_pitch_option_starts_at_the_first_note_of_the_next_staff(self):
        first = dict(_STAVES[0], system=0)
        second = dict(first, lines=[252, 262, 272, 282, 292], system=1)
        title = 'Tone 3 (May be pitched in A minor,'
        option = 'up a third)'
        text = title + ' ' + option
        words = [_word(title, 24, 210, 187), _word(option, 24, 226, 70), _word('Editor', 418, 226)]
        cue, = expression.vector(words, [first, second])
        self.assertEqual((cue['staff'], cue['target_x'], cue['text']), (1, 20, text))
        self.assertEqual(expression.normalize(text, direction=True), 'pitch-cue')
        self.assertEqual(expression.without_markings(words, [cue]), words[-1:])
        self.assertFalse(expression.vector(words[:1], [first, second]))
        self.assertFalse(expression.vector([_word('Tone 3 (see page 4)', 23)], [first]))

    def test_pitch_option_uses_the_first_sung_chord_after_a_rest(self):
        staff = dict(_STAVES[0], system=0, number=0, rows=_STAVES[0]['lines'])
        del staff['lines']
        cue = expression.tone_pitch('Tone 4 (May be transposed up a 4th)', [20, 65, 240, 80], [staff])
        notes = [dict(x=105, onset=1, length=2, voice=1, midi=65), dict(x=104, onset=1, length=2, voice=2, midi=62)]
        bar = dict(notes=notes, rests=[dict(onset=0, length=1, voice=1, x=72)], key=0, clef='G', system=0)
        mark, = markings.attach([staff], {0: [bar]}, [cue])
        self.assertEqual((mark['voice'], mark['onset']), (1, 1))

    def test_accidental_legend_between_the_page_number_and_credit(self):
        legend = '(Notes or Accidentals in parentheses indicate other options)'
        words = [_word('3', 2, 590, 6), _word(legend, 48, 590, 306), _word('Credit', 415, 590)]
        staff = dict(_STAVES[0], system=0, number=0)
        cues = expression.vector(words, [staff])
        bar = dict(notes=[dict(x=50, onset=0, length=1, voice=1, midi=62)], key=0, clef='G', system=0)
        mark, = markings.attach([staff], {0: [bar]}, cues)
        self.assertEqual((mark['text'], mark['onset']), (legend, 1))

    def test_editorial_notes_retain_their_prefix_and_share_the_last_release(self):
        from bench.audit_markings import check_exports, check_split

        first = 'PERFORMANCE NOTE: The first line may be pitched a step lower.'
        second = 'NOTE: May be sung a half-step higher.'
        words = [_word('PERFORMANCE', 20, 188, 86), _word('NOTE:', 108, 188, 34),
                 _word(first[18:], 145, 188, 228), _word(second, 20, 216, 223), _word('Page 1', 420, 216)]
        staff = dict(_STAVES[0], system=0, number=0)
        cues = expression.vector(words, [staff])
        self.assertEqual([c['text'] for c in cues], [first, second])
        self.assertEqual(expression.without_markings(words, cues), words[-1:])
        notes = [dict(x=70, onset=0, length=2, voice=1, step='D', alter=0, octave=4, midi=62)]
        bar = dict(notes=notes, key=0, clef='G', system=0)
        attached = markings.attach([staff], {0: [bar]}, cues)
        self.assertEqual([(c['onset'], c['placement']) for c in attached], [(2, 'below'), (2, 'below')])
        self.assertEqual(check_exports([[bar]], {}), {})
        self.assertEqual(check_split([[bar]], {}), {})
        heading, = expression.vector(words[:2], [staff])
        self.assertEqual((heading['mark'], heading['text']), ('performance-note', 'PERFORMANCE NOTE'))
        self.assertFalse(heading.get('after_note'))
        self.assertFalse(expression.vector([_word('NOTE: First edition.', 27, 199)], [staff]))

    def test_ellipsis_in_a_windows_font_is_not_a_line_break(self):
        from types import SimpleNamespace
        from scorereader import vector

        chars = [dict(text=c, x0=353 + i * 5, x1=358 + i * 5, top=169, bottom=179, doctop=169,
                      fontname='Times', size=10, upright=True) for i, c in enumerate('[Next…]')]
        maps = {'Times': ({133: chr(133)}, 'cp1252', False)}
        with patch.object(vector, '_text_font_char_maps', return_value=maps):
            words, _ = vector.extract_decoded_pdf_words(SimpleNamespace(chars=chars))
        cue, = expression.vector(words, _STAVES)
        self.assertEqual(cue['text'], '[Next…]')

    def test_catchword_preserves_alternatives_but_omits_the_underline(self):
        words = [_word('[Send', 335, 175, 43), _word('us', 385, 171, 18), _word('me', 386, 185, 18),
                 _word('p', 411, 175, 9), _word('eace…', 420, 175, 50), _word(']', 470, 175, 4),
                 _word('___', 418, 177, 20)]
        cue, = expression.vector(words, _STAVES)
        self.assertEqual(cue['text'], '[Send us/me peace…]')
        self.assertEqual(expression.without_markings(words, [cue]), [])

    def test_pronunciation_note_and_page_cue_share_the_last_release(self):
        note = '* Pronounced: SO - la'
        cue = '[Next line…]'
        words = [_word('*', 28, 167, 7), _word('Pronounced:', 39, 167, 75),
                 _word('SO', 119, 167, 18), _word('-', 141, 167, 5),
                 _word('la', 151, 167, 12), _word(cue, 385, 167, 100)]
        marks = expression.vector(words, _STAVES)
        self.assertCountEqual([(m['mark'], m['text']) for m in marks],
                              [('performance-note', note), ('proceed', cue)])
        for m in marks:
            self.assertEqual((m['staff'], m['target_x'], m['placement']), (0, 500, 'below'))
            self.assertTrue(m['after_note'])
            self.assertEqual(expression.normalize(m['text'], direction=True), m['mark'])
        self.assertFalse(expression.without_markings(words, marks))

    def test_font_change_can_split_a_pronunciation_note(self):
        words = [_word('*', 27, 174, 6), _word('Pronounced:', 33, 174, 75),
                 _word('“', 112, 174, 5), _word('AX', 117, 174, 18), _word('-', 138, 174, 6),
                 _word('is”', 144, 174, 13), _word('[Continue…]', 374, 167, 106)]
        note, = [m for m in expression.vector(words, _STAVES) if m['mark'] == 'performance-note']
        self.assertEqual(note['text'], '*Pronounced: “AX -is”')

    def test_page_note_and_cue_use_the_same_voice_after_a_late_attack(self):
        words = [_word('* Pronounced: SO - la', 28, 167, 150), _word('[Next line…]', 385, 167, 100)]
        symbols = expression.vector(words, _STAVES)
        staff = dict(_STAVES[0], gap=10, system=0, number=0)
        notes = [dict(x=90, onset=0, length=2, voice=1), dict(x=90, onset=0, length=1, voice=2),
                 dict(x=395, onset=1, length=1, voice=2)]
        marks = markings.attach([staff], {0: [dict(notes=notes, key=0, clef='F')]}, symbols)
        self.assertCountEqual([(m['mark'], m['onset'], m['voice']) for m in marks],
                              [('proceed', 2, 1), ('performance-note', 2, 1)])

    def test_pronunciation_in_a_narrow_column_beside_the_last_staff(self):
        staff = dict(_STAVES[0], x1=298)
        words = [_word('sung', 90, 100), _word('* Pronounced:', 321, 100, 88),
                 _word('AH - la,', 341, 116, 69), _word('OH - la.', 341, 132, 61)]
        note, = expression.vector(words, [staff])
        self.assertEqual(note['text'], '* Pronounced: AH - la, OH - la.')
        self.assertEqual(note['target_x'], 298)
        self.assertEqual(expression.without_markings(words, [note]), words[:1])
        bar = dict(notes=[dict(x=77, onset=0, length=2, voice=1)])
        event, = markings.attach([dict(staff, gap=10)], {0: [bar]}, [note])
        self.assertEqual((event['onset'], event['placement']), (2, 'below'))
        self.assertEqual(event['y'], note['y'])


    def test_pronunciation_footnote_outside_the_printed_page(self):
        hidden = _word('* Pronounced: SO - la', 34, 575, 176)
        printed = _word('* Pronounced: DO - re', 34, 190, 176)
        self.assertFalse(expression.vector([hidden], _STAVES, page_size=(550, 500)))
        note, = expression.vector([hidden, printed], _STAVES, page_size=(550, 500))
        self.assertEqual(note['text'], printed['text'])

    def test_footnote_ends_with_the_words_quarter_note(self):
        first = _word('* Pronounced as one syllable, from the first to', 25, 165, 289)
        tail = _word('the last quarter', 26, 180, 80)
        note, = expression.vector([first, tail, _word('note', 112, 180), _word('only.', 138, 180)], _STAVES)
        self.assertTrue(note['text'].endswith('the last quarter note only.'))

    def test_usage_and_pronunciation_notes_occupy_separate_columns(self):
        words = [_word('* Pronounced:', 25, 165, 80), _word('PR', 111, 165, 17),
                 dict(_word('¢', 128, 165, 5), fontname='XYZABC+MerriamWebsterItalic'),
                 _word('NOTE:', 313, 165, 40), _word('This setting is used to sing', 357, 165, 132),
                 _word('songs only.', 329, 182, 94)]
        marks = expression.vector(words, _STAVES)
        self.assertEqual([m['text'] for m in marks],
                         ['* Pronounced: PRǐ', 'NOTE: This setting is used to sing songs only.'])
        self.assertTrue(all(m['mark'] == 'performance-note' for m in marks))
        self.assertFalse(expression.vector([_word('pronounced', 22, 168, 83)], _STAVES))

    def test_footer_keeps_two_notes_separate_from_a_credit(self):
        note = '* This melody is always sung at a slow pace.'
        second = '** Optional: Both voices sing the melody.'
        credit = _word('* Copyright 2002', 27, 215, 125)
        words = [_word(note, 27, 166, 240), _word(second, 23, 184, 250),
                 _word('[Start again…]', 375, 171, 107), credit]
        marks = expression.vector(words, _STAVES)
        self.assertEqual([m['text'] for m in marks if m['mark'] == 'performance-note'], [note, second])
        self.assertEqual(expression.without_markings(words, marks), [credit])
        self.assertFalse(expression.vector([_word(note, 22, 78, 230)], _STAVES))
        self.assertIsNone(expression.normalize(note))

    def test_printed_punctuation_and_underline_in_a_footer(self):
        label = '[“The next word’s s_o_n_g.]'
        raw = label.encode('cp1252').decode('latin1')
        cue, = expression.vector([_word(raw, 280, 173, 208)], _STAVES)
        self.assertEqual(cue['text'], '[“The next word’s song.]')

    def test_ligature_with_an_incorrect_pdf_character_map(self):
        import struct
        from types import SimpleNamespace
        from scorereader import vector

        tables = {
            b'head': bytes(52), b'maxp': bytes(4) + struct.pack('>H', 2),
            b'loca': struct.pack('>3H', 0, 0, 2), b'glyf': b'font',
            b'cmap': (struct.pack('>HHHHIHHH', 0, 1, 1, 0, 12, 0, 262, 0)
                      + bytes(36) + bytes([1]) + bytes(219)),
        }
        offset = 12 + 16 * len(tables)
        data = bytearray(struct.pack('>IH6x', 0, len(tables)))
        for tag, table in tables.items():
            data.extend(struct.pack('>4s4xII', tag, offset, len(table)))
            offset += len(table)
        data.extend(b''.join(tables.values()))
        stream = SimpleNamespace(get_data=lambda: bytes(data))
        tu = SimpleNamespace(get_data=lambda: b'1 beginbfrange <24><24><0024> endbfrange')
        font = dict(FontDescriptor=dict(FontFile2=stream), ToUnicode=tu)
        name = 'ABCDEF+PalatinoLinotype-Bold'
        chars = [dict(text=c, x0=355 + i * 5, x1=360 + i * 5, top=169, bottom=179, doctop=169,
                      fontname=name, size=10, upright=True) for i, c in enumerate('le$er')]
        page = SimpleNamespace(chars=chars)
        self.assertNotIn(36, vector._ttf_text_glyph_map(font, fname=name))
        with patch.object(vector, '_TEXT_LIGATURES', {'795ea3efa43d0872b63bf0067be9': 'tt'}):
            mapping = vector._ttf_text_glyph_map(font, fname=name)
        self.assertEqual(mapping[36], 'tt')
        with patch.object(vector, '_text_font_char_maps', return_value={name: (mapping, None, True)}):
            words, _ = vector.extract_decoded_pdf_words(page)
        self.assertEqual(words[0]['text'], 'letter')

    def test_catchword_without_an_ellipsis_must_end_near_the_right_margin(self):
        for text in ('[new words]', '[new words,', '[first phrase . . .]', '[passage . . .}', '[ with joy. ]'):
            mark, = expression.vector([_word(text, 355, 185, 129)], _STAVES)
            self.assertEqual((mark['text'], mark['mark']), (text, 'proceed'))
            self.assertEqual(expression.normalize(text, direction=True), 'proceed')
        for label in ('[some text]', '[Refrain]', '[Ps. 1:2]', '[Verse 2]', '[7]', '[incomplete'):
            self.assertFalse(expression.vector([_word(label, 360, 185, 122)], _STAVES))
        for x, y in [(292, 184), (350, 518)]:
            self.assertFalse(expression.vector([_word('[new words]', x, y, 110)], _STAVES))
        for text, mark in [('[rit.]', 'ritardando'), ('[a tempo]', 'a-tempo'), ('[Repeat this line…]', 'repeat')]:
            self.assertEqual(expression.normalize(text, direction=True), mark)

    def test_printed_bracket_does_not_hide_an_abc_barline(self):
        from bench.test_abc_roundtrip import _split_bar_chunks

        for cue in ('[new phrase...', '[ending...}', '[a | b]', '[e.g. :||: ]'):
            text = f'"_{cue}"'
            bar = f'C {text}'
            self.assertEqual(_split_bar_chunks(bar + ' |]'), (False, [(bar, '|]')]))
        with self.assertRaisesRegex(AssertionError, 'Missing closing barline'):
            _split_bar_chunks('C "_[missing..."')
        with self.assertRaisesRegex(AssertionError, 'Disallowed'):
            _split_bar_chunks('C :||: D |]')
        with self.assertRaisesRegex(AssertionError, 'Unclosed'):
            _split_bar_chunks('C "_[missing... |]')

    def test_catchword_at_the_bottom_right_uses_the_final_release(self):
        from bench.audit_markings import check_exports, check_split

        staff = dict(_STAVES[0], system=0, number=0)
        page = _word('3', 243, 178)
        words = [page, _word('[', 363, 178, 7), _word('Next', 375, 178, 33), _word('line…]', 414, 178, 49)]
        cue, = expression.vector(words, [staff])
        self.assertEqual((cue['text'], cue['mark']), ('[ Next line…]', 'proceed'))
        self.assertEqual(expression.without_markings(words, [cue]), [page])
        notes = [dict(x=82, onset=0, length=1, voice=1, step='D', alter=0, octave=4, midi=62)]
        rests = [dict(x=418, onset=1, length=2, voice=1)]
        bar = dict(notes=notes, rests=rests, key=0, clef='G', system=0)
        mark, = markings.attach([staff], {0: [bar]}, [cue])
        self.assertEqual((mark['onset'], mark['placement']), (3, 'below'))
        self.assertEqual(check_exports([[bar]], {}), {})
        self.assertEqual(check_split([[bar]], {}), {})

    def test_catchword_needs_footer_position_and_visible_words(self):
        text = '[Next line...]'
        self.assertFalse(expression.vector([_word(text, 24, 178, 103)], _STAVES))
        self.assertFalse(expression.vector([_word(text, 384, 118, 103)], _STAVES))
        self.assertFalse(expression.vector([_word('[Verse 2]', 384, 178, 82)], _STAVES))
        self.assertFalse(expression.vector([_word('[...]', 384, 178, 51)], _STAVES))
        other = dict(_STAVES[0], lines=[220, 230, 240, 250, 260])
        self.assertFalse(expression.vector([_word(text, 384, 178, 103)], [*_STAVES, other]))
        for cue in (text, '[Next line...}', '[Next line ...', '[ “Next line…” ]', '[Next line… ____ ]'):
            mark, = expression.vector([_word(cue, 365, 192, 127)], _STAVES)
            self.assertEqual(mark['text'], cue)
            self.assertEqual(expression.normalize(cue, direction=True), 'proceed')
            self.assertIsNone(expression.normalize(cue))

    def test_refrain_footnote_and_ending_heading_have_separate_targets(self):
        first = dict(_STAVES[0], system=0, number=0)
        second = dict(first, x0=180, lines=[244, 254, 264, 274, 284], system=1)
        words = [_word('The above may be sung as a refrain', 20, 185, 195),
                 _word('to verses of Psalm 5 [6:1', 20, 201, 123), _word('‐', 146, 201, 6),
                 _word('3].', 154, 201, 14), _word('At the end we sing:', 20, 217, 108)]
        cues = expression.vector(words, [first, second])
        self.assertEqual([c['text'] for c in cues],
                         ['The above may be sung as a refrain to verses of Psalm 5 [6:1‐3].', 'At the end we sing:'])
        note = dict(x=250, onset=0, length=2, voice=1, midi=62)
        bar = dict(notes=[note], key=0, clef='G', system=0)
        marks = markings.attach([first, second], {0: [bar], 1: [dict(bar, system=1)]}, cues)
        self.assertEqual([(m['staff'], m['onset'], m['placement']) for m in marks],
                         [(0, 2, 'below'), (1, 0, 'above')])
        self.assertFalse(expression.vector(words[-1:], [first]))

    def test_ending_on_the_next_page_and_a_choice_of_versions(self):
        entry = "(Other versions may be sung at the director's discretion.)"
        turn = 'At the end we sing the triple response, on the following page.'
        words = [_word(entry, 24, 69, 320), _word('At the end we sing the triple', 65, 228, 160),
                 _word('response', 228, 228, 47), _word(', on the following page.', 276, 228, 135)]
        first, last = expression.vector(words, _STAVES)
        self.assertEqual((first['mark'], first['text'], first['target_x']), ('performance-note', entry, 20))
        self.assertEqual((last['mark'], last['text'], last['target_x']), ('proceed', turn, 500))
        self.assertEqual(expression.normalize(turn, direction=True), 'proceed')
        self.assertIsNone(expression.normalize('At the end of the day.', direction=True))

    def test_alternate_version_after_a_double_barline(self):
        staff = dict(_STAVES[0], system=0, number=0)
        words = [_word('NOTE: The first part', 288, 42, 123), _word('Title', 28, 51),
                 _word('may be sung instead of this', 309, 60, 166), _word('longer version.', 309, 78, 91)]
        cue, = expression.vector(words, [staff])
        self.assertEqual(cue['text'], 'NOTE: The first part may be sung instead of this longer version.')
        bars = [dict(notes=[dict(x=x, onset=0, length=4, voice=1, midi=62)], system=0, key=0, clef='G')
                for x in (85, 260, 357)]
        mark, = markings.attach([staff], {0: bars}, [cue])
        self.assertEqual((mark['bar'], mark['onset']), (2, 0))

    def test_refrain_beside_the_lyrics_of_a_short_system(self):
        first = dict(_STAVES[0], system=0, number=0, x1=302)
        lower = dict(first, number=1, lines=[230, 240, 250, 260, 270])
        text = 'May be sung as a refrain to verses of Psalm 40.'
        words = [_word('word', 246, 187), _word(text, 320, 187, 219)]
        note, = expression.vector(words, [first, lower])
        self.assertEqual((note['staff'], note['text'], note['after_note']), (0, text, True))
        self.assertEqual(expression.without_markings(words, [note]), words[:1])

    def test_optional_accidentals_apply_to_the_previous_system(self):
        first = 'Accidentals in parentheses are optional.'
        second = 'They are cancelled within the same bar.'
        staves = [dict(_STAVES[0], system=0), dict(_STAVES[0], lines=[280, 290, 300, 310, 320], system=1)]
        words = [_word(first, 155, 190, 278), _word(second, 155, 206, 256)]
        cue, = expression.vector(words, staves)
        self.assertEqual((cue['text'], cue['staff'], cue['after_note']), (first + ' ' + second, 0, True))

    def test_tempo_instruction_applies_only_after_a_numbered_verse(self):
        from bench.audit_markings import check_exports, check_split

        first = '(NOTE: The choir responds "Sing" after each of the following verses'
        second = 'of Psalm 90 is chanted by the Priest. Following verse 4, do the ritard at the end of the Refrain.)'
        words = [_word(first, 23, 50, 340), _word(second, 27, 66, 400), _word('Verse 1', 35, 104, 48)]
        st = dict(_STAVES[0], lines=[306, 316, 326, 336, 346], system=0, number=0)
        note, = expression.vector(words, [st])
        self.assertEqual((note['mark'], note['text']), ('performance-note', first + ' ' + second))
        self.assertEqual(expression.without_markings(words, [note]), words[2:])
        self.assertEqual(expression.normalize(note['text'], direction=True), 'performance-note')
        notes = [dict(x=70, onset=0, length=1, voice=1, step='D', alter=0, octave=4, midi=62)]
        bar = dict(notes=notes, key=0, clef='G', system=0)
        cue, = markings.attach([st], {0: [bar]}, [note])
        self.assertEqual((cue['onset'], cue['staff'], cue['placement']), (0, 0, 'above'))
        self.assertEqual(check_exports([[bar]], {}), {})
        self.assertEqual(check_split([[bar]], {}), {})

    def test_response_after_spoken_verses_belongs_to_the_next_system(self):
        first = dict(_STAVES[0], system=0)
        second = dict(first, lines=[452, 462, 472, 482, 492], system=1)
        text = ('After each of the following stichoi, which can be read or chanted, '
                'sing the Refrain of the Troparion below:')
        words = [_word(text, 27, 185, 412), _word('Verse', 28, 210), _word('Refrain', 31, 430, 54)]
        a, b = expression.vector(words, [first, second])
        self.assertEqual([(m['mark'], m['staff']) for m in (a, b)], [('performance-note', 1), ('refrain', 1)])
        self.assertEqual(expression.vector(words[:2], [first]), [])
        self.assertEqual(expression.vector(words[:2], [first, dict(second, number=1)]), [])
        self.assertEqual(expression.vector([_word('After singing', 27, 75, 90)], [first]), [])

    def test_numbered_refrain_at_a_new_system(self):
        from bench.audit_markings import check_exports, check_split

        first = dict(_STAVES[0], system=0, number=0)
        second = dict(first, system=1, lines=[240, 250, 260, 270, 280])
        words = [_word('Refrain', 22, 212, 44), _word('3', 69, 212, 10)]
        cue, = expression.vector(words, [first, second])
        self.assertEqual((cue['text'], cue['staff'], cue['target_x']), ('Refrain 3', 1, 20))
        self.assertEqual(expression.normalize(cue['text'], direction=True), 'refrain')
        notes = [dict(x=76, onset=1, length=1, voice=1, step='C', alter=0, octave=4, midi=60)]
        rests = [dict(x=42, onset=0, length=1, voice=1)]
        bars = [dict(notes=notes, rests=rests, system=1, key=0, clef='G')]
        result, = markings.attach([first, second], {0: [], 1: bars}, [cue])
        self.assertEqual((result['bar'], result['onset'], result['placement']), (0, 0, 'above'))
        self.assertEqual(check_exports([bars], {}), {})
        self.assertEqual(check_split([bars], {}), {})

    def test_refrain_in_the_margin_of_an_indented_system(self):
        staff = dict(_STAVES[0], x0=70, system=0, number=0)
        cue, = expression.vector([_word('Refrain:', 10, width=40)], [staff])
        bar = dict(notes=[dict(x=111, onset=0, length=1, voice=1)], system=0)
        result, = markings.attach([staff], {0: [bar]}, [cue])
        self.assertEqual((result['staff'], result['onset'], result['x']), (0, 0, 30))

    def test_system_number_before_a_refrain_heading(self):
        cue, = expression.vector([_word('2', 22, width=8), _word('Refrain', 38, width=44)], _STAVES)
        self.assertEqual(cue['text'], 'Refrain')

    def test_refrain_heading_keeps_the_verse_range_and_the_tone(self):
        for phrase in ('Refrain on verses from Psalm 20:', 'Refrain (Odes 2-6)',
                       'Refrain - Tone 4', 'Alternate Refrain:', 'Ode 7, Refrain 2',
                       'Refrain 3: Before the Katavasia of the 6th Ode.'):
            with self.subTest(phrase=phrase):
                row = [_word(t, 28 + i * 30, width=26) for i, t in enumerate(phrase.split())]
                row.append(_word('Editor', 432))
                cue, = expression.vector(row, _STAVES)
                self.assertEqual(cue['text'], phrase)
                self.assertEqual(expression.normalize(phrase, direction=True), 'refrain')
                self.assertEqual(expression.without_markings(row, [cue]), row[-1:])

    def test_refrain_heading_above_a_metronome_mark(self):
        row = [_word('Traditional', 28, width=70), _word('Refrain', 102, width=38)]
        tempo = dict(mark='metronome', box=[116, 73, 156, 95], y=85, target_x=28)
        words = expression.without_markings(row, [tempo])
        self.assertEqual(words, row)
        cue, = expression.vector(words, _STAVES)
        self.assertEqual(cue['text'], 'Traditional Refrain')

    def test_refrain_heading_and_repeat_have_separate_boxes(self):
        row = [_word(t, 28 + i * 40, width=36) for i, t in enumerate(('Refrain', '-', 'Sing', 'twice'))]
        heading, repeat = expression.vector(row, _STAVES)
        self.assertEqual((heading['text'], repeat['text']), ('Refrain', 'Sing twice'))
        self.assertLess(heading['box'][2], repeat['box'][0])
        for text in ('Traditional Refrain in English', 'Refrain - Tone 30', 'Refrain to avoid'):
            words = [_word(t, 28 + i * 30, width=26) for i, t in enumerate(text.split())]
            self.assertEqual(expression.vector(words, _STAVES), [])

    def test_refrain_in_the_text_is_not_a_heading(self):
        title = _word('Refrain', 30, 73, 44)
        for words in ([dict(title, text='refrain')], [title, _word('from', 79)],
                      [_word('No', 5), title], [_word('Refrain:', 350)], [_word('Refrain:', 22, 166)]):
            self.assertEqual(expression.vector(words, _STAVES), [])
        self.assertEqual(expression.vector([title], [dict(_STAVES[0], number=1)]), [])
        self.assertEqual(expression.vector([title], [dict(x0=20, x1=500, rows=_STAVES[0]['lines'])]), [])

    def test_doxology_directions_include_the_following_instructions(self):
        from bench.audit_markings import check_exports, check_split

        first = 'Now sing the Great Doxology in Tone 2.'
        lines = [first, 'Then sing the hymn on page 12,', 'and repeat the refrain.']
        words = [_word(row, 74, y, 295) for row, y in zip(lines, (310, 338, 352))]
        credit = _word('Music edition, 2019', 76, 367, 180)
        cue, = expression.vector(words + [credit], _STAVES)
        self.assertEqual((cue['mark'], cue['text']), ('proceed', ' '.join(lines)))
        self.assertEqual(expression.normalize(cue['text'], direction=True), 'proceed')
        self.assertEqual(expression.without_markings(words + [credit], [cue]), [credit])
        note = dict(step='E', octave=4, alter=0, midi=64, onset=0, length=3, voice=1, x=125)
        pause = dict(onset=3, length=1, voice=1, x=230)
        bars = [dict(notes=[note], rests=[pause], key=0, clef='G', system=0)]
        mark, = markings.attach(_STAVES, {0: bars}, [cue])
        self.assertEqual((mark['onset'], mark['placement']), (4, 'below'))
        self.assertEqual(check_exports([bars], {}), {})
        self.assertEqual(check_split([bars], {}), {})

    def test_opening_doxology_precedes_the_first_staff(self):
        lines = ['Now sing the Great Doxology in Tone 4', 'from the service book, on page 16.']
        words = [_word(t, 93, 30 + i * 14, 240) for i, t in enumerate(lines)]
        cue, = expression.vector(words, _STAVES)
        self.assertEqual((cue['text'], cue['staff'], cue['target_x']), (' '.join(lines), 0, 20))
        self.assertFalse(cue.get('after_note'))
        self.assertFalse(expression.vector([_word('Now sing the Great Doxology in Tone 9.', 83, 210)], _STAVES))
        self.assertFalse(expression.vector([_word('Now sing the Great Doxology in Tone 5,', 83, 210)], _STAVES))

    def test_destination_arrows_after_the_last_release(self):
        from bench.audit_markings import check_exports, check_split

        for text in ('To page ---» 17', 'To pg. 29 --»', 'To the Refrain -->>', 'To Verse →',
                     'To "Final Verse" --» pg. 12', 'Continue with "Sunrise ..." --»'):
            with self.subTest(text=text):
                y = 675 if text.startswith('Continue') else 210
                words = [_word(t, 211 + 31 * j, y) for j, t in enumerate(text.split())]
                cue, = expression.vector(words, _STAVES)
                self.assertEqual((cue['mark'], cue['text'], cue['target_x']), ('proceed', text, 500))
                short = [dict(_STAVES[0], x1=175)]
                credit = _word('Publisher', 31, y, 60)
                footer, = expression.vector([credit] + words, short)
                self.assertEqual((footer['text'], footer['target_x']), (text, 175))
                self.assertEqual(expression.without_markings([credit] + words, [footer]), [credit])
                self.assertEqual(expression.normalize(text, direction=True), 'proceed')
                note = dict(step='D', octave=4, alter=0, midi=62, onset=0, length=2, voice=1, x=185)
                bars = [dict(notes=[note], key=0, clef='G', system=0)]
                mark, = markings.attach(_STAVES, {0: bars}, [cue])
                self.assertEqual((mark['onset'], mark['placement']), (2, 'below'))
                self.assertEqual(check_exports([bars], {}), {})
                self.assertEqual(check_split([bars], {}), {})
                above = expression.vector([dict(w, top=54, bottom=68) for w in words], _STAVES)
                if text.startswith('Continue'):
                    self.assertEqual([cue['text'] for cue in above], [text])
                    self.assertFalse(above[0].get('after_note'))
                else:
                    self.assertFalse(above)
        for invalid in ('To all the people', 'To page ---»', 'To --»', 'To the end --', 'To page 4 --» see index'):
            words = [_word(t, 190 + i * 29, 210) for i, t in enumerate(invalid.split())]
            self.assertFalse(expression.vector(words, _STAVES))

    def test_next_verse_after_a_sung_section(self):
        from bench.audit_markings import check_exports, check_split

        group = [dict(_STAVES[0], x1=278, system=0)]
        for beside in (False, True):
            with self.subTest(beside=beside):
                first = 'Now sing the first sticheron for the'
                last = 'saint, then "Dawn ..."' if beside else 'saint, then Verse 7.'
                text = first + ' ' + last.strip()
                lines = [first, last] if beside else [text]
                x, y = (297, 114) if beside else (37, 194)
                words = [_word(w, x + 22 * j, y + 16 * i) for i, line in enumerate(lines)
                         for j, w in enumerate(line.split())]
                cue, = expression.vector(words, group)
                self.assertEqual((cue['mark'], cue['text'], cue['target_x']), ('proceed', text, 278))
                self.assertEqual(expression.normalize(text, direction=True), 'proceed')
                note = dict(step='D', octave=4, alter=0, midi=62, onset=0, length=2, voice=1, x=185)
                bars = [dict(notes=[note], key=0, clef='G', system=0)]
                mark, = markings.attach(group, {0: bars}, [cue])
                self.assertEqual((mark['onset'], mark['placement']), (2, 'above' if beside else 'below'))
                self.assertEqual(check_exports([bars], {}), {})
                self.assertEqual(check_split([bars], {}), {})
                for bad in (words[:-1], words[1:], [dict(w, top=w['top'] - 110, bottom=w['bottom'] - 110)
                                                    for w in words]):
                    self.assertFalse(expression.vector(bad, group))

    def test_repeat_conditions_over_the_start_of_a_verse(self):
        from bench.audit_markings import check_exports, check_split

        group = [dict(_STAVES[0], number=0, system=0)]
        for text in ('(Sung only when the hymn above is to be sung again.)',
                     '(Sung only when the Exapostilarion is repeated.)',
                     '(This verse is chanted before each of the following troparia, as we prostrate once.)'):
            with self.subTest(text=text):
                words = [_word(t, 96 + j * 24, 76) for j, t in enumerate(text.split())]
                chord = _word('G', 46)
                item, = expression.vector([chord] + words, group)
                self.assertEqual((item['mark'], item['text'], item['target_x']), ('repeat', text, 20))
                self.assertEqual(expression.normalize(text, direction=True), 'repeat')
                self.assertEqual(expression.without_markings([chord] + words, [item]), [chord])
                notes = [dict(step='D', octave=4, alter=0, midi=62, onset=i, length=1,
                              voice=1, x=x) for i, x in enumerate((58, 209))]
                bars = [dict(notes=notes, key=0, clef='G', system=0)]
                mark, = markings.attach(group, {0: bars}, [item])
                self.assertEqual((mark['onset'], mark['placement']), (0, 'above'))
                self.assertEqual(check_exports([bars], {}), {})
                self.assertEqual(check_split([bars], {}), {})
                for bad in (words[:-1], words[1:], [_word('The', 47)] + words,
                            [dict(w, top=180, bottom=194) for w in words]):
                    self.assertFalse(expression.vector(bad, group))
                self.assertFalse(expression.vector(words, [dict(group[0], number=1)]))

    def test_alternate_melody_labels(self):
        from bench.audit_markings import check_exports, check_split

        for text in ('Alternate melody:', '(Alternate version)', '(variations)', 'Alternative voicing*',
                     'Alternate melody-for the third time', 'Alternate Melodies', 'Alternate Troparion - Tone 3',
                     '*ALTERNATIVE VOICING (Melody in alto)', 'Alternate melody by A. Smith (translation)'):
            with self.subTest(text=text):
                cue, = expression.vector([_word(text, 161, 53, 160)], _STAVES)
                self.assertEqual((cue['mark'], cue['text'], cue['target_x']), ('section-choice', text, 20))
                self.assertEqual(expression.normalize(text, direction=True), 'section-choice')
        bars = [dict(notes=[dict(x=x, voice=1, onset=0, length=1, step='D', octave=4, midi=62, alter=0)],
                     key=0, clef='G') for x in (120, 330)]
        words = [_word('Alternate', 283, 76, 46)]
        cue, = expression.vector(words, _STAVES)
        placed, = markings.attach(_STAVES, {0: bars}, [cue])
        self.assertEqual((placed['staff'], placed['bar'], placed['onset']), (0, 1, 0))
        self.assertEqual(check_exports([bars], {}), {})
        self.assertEqual(check_split([bars], {}), {})
        self.assertFalse(expression.vector([_word('Alternate', 45), _word('verses', 70)], _STAVES))
        self.assertEqual(expression.normalize('Alternate Ending', direction=True), 'repeat')

    def test_alternate_version_beside_a_staff(self):
        staff = dict(_STAVES[0], x0=109)
        words = [_word('Alternate', 24, 104, 62), _word('Version:', 24, 119, 54)]
        cue, = expression.vector(words, [staff])
        self.assertEqual((cue['text'], cue['staff'], cue['target_x']), ('Alternate Version:', 0, 109))
        self.assertLess(cue['target_y'], staff['lines'][2])
        self.assertEqual(list(expression._version_headings([words[:1]], [staff])), [])
        self.assertFalse(expression.without_markings(words, [cue]))

    def test_printed_performance_advice(self):
        from bench.audit_markings import check_exports, check_split

        options = ['(When two or more priests are serving.', 'If there are many priests, sing slowly.)']
        footnote = '(By the law of attraction, the G in these places is only slightly sharped.)'
        words = [_word('12', 23, 76), _word(options[0], 68, 57, 222), _word(options[1], 68, 76, 230),
                 _word(footnote, 45, 190, 379)]
        cues = expression.vector(words, _STAVES)
        self.assertEqual(expression.without_markings(words, cues), words[:1])
        bar = dict(notes=[dict(x=163, onset=0, length=3, voice=1, step='G', octave=4, midi=67, alter=0)],
                   key=0, clef='G')
        marks = markings.attach(_STAVES, {0: [bar]}, cues)
        self.assertEqual([(m['text'], m['placement'], m['onset']) for m in marks],
                         [(' '.join(options), 'above', 0), (footnote, 'below', 3)])
        self.assertEqual(check_exports([[bar]], {}), {})
        self.assertEqual(check_split([[bar]], {}), {})
        self.assertFalse(expression.vector([words[1]], _STAVES))
        self.assertFalse(expression.vector([_word('* alternate words', 95, 76)], _STAVES))

    def test_moving_ison_advice(self):
        first = 'The easiest way to sing this is to hold a steady ison on a D throughout.'
        last = 'Alternatively, the indicated moving ison can be sung in addition to the low D as a 2'
        words = [_word(first, 33, 188, 390), _word(last, 33, 204, 411),
                 _word('nd', 445, 203, 7), _word('drone.', 454, 204, 31)]
        cue, = expression.vector(words, _STAVES)
        self.assertEqual(cue['text'], first + ' ' + last + 'nd drone.')
        self.assertTrue(cue['after_note'])
        self.assertFalse(expression.vector(words[:1], _STAVES))

    def test_performance_note_below_the_numbered_sections(self):
        from bench.audit_markings import check_exports, check_split

        headings = ['1. “Sky…” alone.', '2. “Sea…” alone.', '3. “Sky…” and “Sea…” together.']
        staves = [dict(x0=20, x1=500, lines=list(range(y, y + 41, 10)), system=i)
                  for i, y in enumerate((100, 230, 360))]
        rows = [_word(t, 20, y, 255) for t, y in zip(headings, (75, 205, 325))]
        text = 'Note: “Sky…” and/or “Sea…” is sung in the tone and melody that follows.'
        words = [_word(t, 20 + 30 * j, 765, 28) for j, t in enumerate(text.split())]
        self.assertFalse(expression.vector(words, staves))
        cues = expression.vector(rows + words, staves)
        self.assertEqual(len(cues), 4)
        self.assertEqual((cues[-1]['mark'], cues[-1]['text']), ('performance-note', text))
        self.assertEqual(expression.normalize(text, direction=True), 'performance-note')
        self.assertFalse(expression.without_markings(rows + words, cues))
        bars = [dict(notes=[dict(x=177, onset=0, length=4, voice=v, step='C', octave=5 - v,
                                 midi=72 - 12 * v, alter=0) for v in (1, 2)], clef='G', key=0, system=i)
                for i in range(3)]
        marks = markings.attach(staves, {i: [bar] for i, bar in enumerate(bars)}, cues)
        last, = [m for m in marks if m['mark'] == 'performance-note']
        self.assertEqual((last['staff'], last['voice'], last['onset'], last['placement']), (2, 1, 4, 'below'))
        self.assertEqual(check_exports([bars], {}), {})
        self.assertEqual(check_split([bars], {}), {})

    def test_numbered_section_choices(self):
        from bench.audit_markings import check_exports, check_split

        def line(text, x, y):
            return [_word(t, x + i * 31, y, 27) for i, t in enumerate(text.split())]

        staves = [dict(x0=20, x1=500, lines=list(range(y, y + 41, 10)), system=i)
                  for i, y in enumerate((100, 230, 360))]
        for closing in (False, True):
            with self.subTest(closing=closing):
                texts = ['1. “Sky…” alone.', '2. “Sea…” alone.', '3. “Sky…” and “Sea…” together']
                texts[2] += ': Sing #1 followed by #2.' if closing else '.'
                rows = [line(t, 20, y) for t, y in zip(texts, (75, 205, 325))]
                words = sum(rows, []) + [_word('Composer', 410, 75)]
                group = staves[:2] if closing else staves
                cues = expression.vector(words, group)
                self.assertEqual([c['text'] for c in cues], texts)
                kinds = ['section-choice', 'section-choice', 'repeat' if closing else 'section-choice']
                self.assertEqual([c['mark'] for c in cues], kinds)
                self.assertEqual([expression.normalize(t, direction=True) for t in texts], kinds)
                self.assertEqual(expression.without_markings(words, cues), words[-1:])
                bars = [dict(notes=[dict(step='D', octave=4, alter=0, midi=62, onset=0, length=2,
                                         voice=1, x=84)], key=0, clef='G', system=i) for i in range(len(group))]
                marks = markings.attach(group, {i: [b] for i, b in enumerate(bars)}, cues)
                self.assertEqual([(m['staff'], m['onset'], m['placement']) for m in marks],
                                 [(0, 0, 'above'), (1, 0, 'above'), (1, 2, 'below') if closing else (2, 0, 'above')])
                self.assertEqual(check_exports([bars], {}), {})
                self.assertEqual(check_split([bars], {}), {})
                for bad in (words[1:], rows[0] + rows[2], rows[0] + rows[1] + rows[2][:-1],
                            rows[0] + line('2. A lyric alone.', 20, 205) + rows[2]):
                    self.assertFalse(expression.vector(bad, group))

        pair = line('1. "Sky..."', 20, 80) + line('2. "Sea..."', 380, 80)
        third = line('3. "Sky..." & "Sea..." together.', 20, 209)
        self.assertFalse(expression.vector(pair, staves))
        cues = expression.vector(pair + third, staves)
        self.assertEqual([c['staff'] for c in cues], [0, 0, 1])
        self.assertTrue(380 < cues[1]['target_x'] < 450)
        split = line('1 . "Sky..." alone .', -15, 80)
        found = expression.vector(split + pair[2:] + third, staves)
        self.assertEqual((found[0]['text'], found[0]['target_x']), ('1. "Sky..." alone.', 20))


    def test_return_to_a_numbered_section_on_the_previous_page(self):
        from bench.audit_markings import check_exports, check_split

        staves = [dict(_STAVES[0], x1=277), dict(_STAVES[0], lines=list(range(240, 281, 10)))]
        line = [_word(t, 300 + i * 26, 114) for i, t in enumerate('(Repeat Troparion B on previous page :'.split())]
        title = [_word(t, 310 + i * 19, 130, 16) for i, t in enumerate('"Open sky . . . .)'.split())]
        instruction = 'Now repeat Stichera 3 on the previous page, and then sing Verse 5 below.'
        command = [_word(t, 70 + i * 24, 187) for i, t in enumerate(instruction.split())]
        for words, text, side in ((line + title, '(Repeat Troparion B on previous page: "Open sky . . . .)', 'above'),
                                  (command, instruction, 'below')):
            with self.subTest(text=text):
                cue, = expression.vector(words, staves)
                self.assertEqual((cue['mark'], cue['text'], cue['staff'], cue['target_x']), ('repeat', text, 0, 277))
                self.assertEqual(cue['y'], (cue['box'][1] + cue['box'][3]) / 2)
                self.assertEqual(expression.normalize(text, direction=True), 'repeat')
                note = dict(step='D', octave=4, alter=0, midi=62, onset=0, length=2, voice=1, x=158)
                bars = [dict(notes=[note], key=0, clef='G', system=0)]
                mark, = markings.attach(staves, {0: bars}, [cue])
                self.assertEqual((mark['placement'], mark['onset']), (side, 2))
                self.assertEqual(check_exports([bars], {}), {})
                self.assertEqual(check_split([bars], {}), {})
        for incomplete in (line, line + title[:-1], command[:-1], line + [_word('See the index.', 314, 130)],
                           [dict(w, x0=w['x0'] - 185, x1=w['x1'] - 185) for w in line + title]):
            self.assertFalse(expression.vector(incomplete, staves))

    def test_page_choices_by_day_at_the_final_release(self):
        from bench.audit_markings import check_exports, check_split
        from scorereader import byz_repeats

        first = 'On Saturdays, continue with Slow Stichera on page 21'
        second = 'or with Brief Stichera on page 38.'
        last = 'On other days continue on following page.'
        for lines in ((first, second, last), ('On Sundays, continue with verses on page 8.', last)):
            words = [_word(t, 40 + j * 32, 201 + 17 * i, 28)
                     for i, line in enumerate(lines) for j, t in enumerate(line.split())]
            text = ' '.join(lines)
            with self.subTest(lines=lines):
                self.assertEqual(expression.normalize(text, direction=True), 'proceed')
                cue, = expression.vector(words, _STAVES)
                self.assertEqual((cue['text'], cue['target_x']), (text, 500))
                note = dict(step='C', octave=4, alter=0, midi=60, onset=0, length=2, voice=1, x=74)
                for layout in ('staff', 'chant'):
                    bars = [dict(notes=[note], key=0, clef='G', system=0)]
                    if layout == 'staff':
                        mark, = markings.attach(_STAVES, {0: bars}, [cue])
                    else:
                        lyrics, directions = byz_repeats.read(words, [dict(y=130)], [dict(row=0)])
                        self.assertEqual(lyrics, [])
                        mark, = byz_repeats.attach([bars], [dict(staff=0, bar=0)], directions)
                    self.assertEqual((mark['text'], mark['placement'], mark['onset']), (text, 'below', 2))
                    self.assertEqual(check_exports([bars], {}), {})
                    self.assertEqual(check_split([bars], {}), {})
                margin = [dict(w, top=w['top'] - 90, bottom=w['bottom'] - 90,
                               x0=w['x0'] + 500, x1=w['x1'] + 500) for w in words]
                side, = expression.vector(margin, _STAVES)
                _, (chant,) = byz_repeats.read(margin, [dict(y=130)], [dict(row=0, x1=460)])
                self.assertEqual((chant['text'], chant['placement']), (text, 'below'))
                self.assertEqual((side['text'], side['target_x']), (text, 500))
                for bad in (words[1:], words[:-1], [dict(w, top=w['top'] - 90, bottom=w['bottom'] - 90)
                                                    for w in words]):
                    self.assertFalse(expression.vector(bad, _STAVES))

    def test_page_destination_after_a_final_rest(self):
        from bench.audit_markings import check_exports, check_split

        for text in ('Now turn to Page 48 and sing the Great Doxology in Tone 3',
                     '(Pause at this point for the Entrance. Then continue on the next page.)'):
            with self.subTest(text=text):
                words = [_word(t, 50 + 29 * i, 209, width=27) for i, t in enumerate(text.split())]
                cue, = expression.vector(words, _STAVES)
                self.assertEqual((cue['text'], cue['mark'], cue['target_x']), (text, 'proceed', 500))
                self.assertEqual(expression.normalize(text, direction=True), 'proceed')
                note = dict(step='C', octave=4, alter=0, midi=60, onset=0, length=2, voice=1, x=74)
                rest = dict(rest=True, onset=2, length=1, voice=1, x=391)
                bars = [dict(notes=[note], rests=[rest], key=0, clef='G', system=0)]
                mark, = markings.attach(_STAVES, {0: bars}, [cue])
                self.assertEqual((mark['placement'], mark['onset']), ('below', 3))
                self.assertEqual(check_exports([bars], {}), {})
                self.assertEqual(check_split([bars], {}), {})
                self.assertFalse(expression.vector(words[:-1], _STAVES))
                self.assertFalse(expression.vector([_word(text, 50, 77)], _STAVES))
        for text in ('Now turn to Page 10 and sing the Great Doxology in Tone 13',
                     '(Pause at this point for the Entrance.)', 'Now turn to Page 32 in this book'):
            self.assertFalse(expression.vector([_word(text, 50, 209)], _STAVES))

    def test_no_breath_above_adjacent_parts(self):
        from bench.audit_markings import check_exports, check_split

        staves = [dict(x0=20, x1=500, number=i, system=0, lines=list(range(y, y + 41, 10)))
                  for i, y in enumerate((100, 220))]
        upper = _word('N.B.', 150, 80, 36)
        lower = _word('N.B.', 151, 210, 36)
        cues = expression.vector([lower, upper], staves)
        self.assertEqual([(m['staff'], m['mark'], m['text']) for m in cues],
                         [(0, 'no-breath', 'N.B.'), (1, 'no-breath', 'N.B.')])
        self.assertIsNone(expression.normalize('N.B.'))
        self.assertEqual(expression.normalize('N.B.', direction=True), 'no-breath')
        note = dict(step='C', octave=4, alter=0, midi=60, onset=0, length=2, voice=1)
        bars = {i: [dict(notes=[dict(note, x=x)], key=0, clef='G', system=0) for x in (137, 184)]
                for i in (0, 1)}
        marks = markings.attach(staves, bars, cues)
        self.assertEqual([(m['staff'], m['bar'], m['onset'], m['placement']) for m in marks],
                         [(0, 1, 0, 'above'), (1, 1, 0, 'above')])
        self.assertEqual(check_exports(list(bars.values()), {}), {})
        self.assertEqual(check_split(list(bars.values()), {}), {})
        for words in ([upper], [upper, lower, _word('Use', 195, 210)],
                      [upper, _word('N.B.', 270, 210)], [upper, _word('N.B.', 150, 180)],
                      [upper, _word('N.B.', 150, 241)]):
            self.assertFalse(expression.vector(words, staves))
        staves[1]['system'] = 1
        self.assertFalse(expression.vector([upper, lower], staves))

    def test_return_to_previous_page_above_the_last_staff(self):
        from bench.audit_markings import check_exports, check_split

        staves = [dict(x0=20, x1=500, number=i, system=0, rows=list(range(y, y + 41, 10)))
                  for i, y in enumerate((100, 225))]
        words = [_word(t, x, 207, w) for t, x, w in [('go', 331, 18), ('to', 354, 15),
                                                     ('previous', 374, 68), ('page', 447, 42)]]
        for line in (words, words + [_word('|', 498, 207, 2)],
                     [_word('Go to the previous page.', 326, 207, 163)]):
            with self.subTest(line=line):
                item, = expression.vector(line, staves)
                text = 'Go to the previous page.' if len(line) == 1 else 'go to previous page'
                self.assertEqual((item['mark'], item['text'], item['staff'], item['target_x']),
                                 ('proceed', text, 1, 500))
                self.assertEqual(expression.normalize(text, direction=True), 'proceed')
                note = dict(step='C', octave=3, alter=0, midi=48, onset=0, length=2, voice=1, x=392)
                bars = [dict(notes=[note], key=0, clef='F', system=0)]
                mark, = markings.attach(staves, {1: bars}, [item])
                self.assertEqual((mark['onset'], mark['placement']), (2, 'above'))
                self.assertEqual(check_exports([bars], {}), {})
                self.assertEqual(check_split([bars], {}), {})
        for line in (words[:-1], words + [_word('now', 492, 207)],
                     [dict(w, top=135, bottom=150) for w in words],
                     [dict(w, x0=w['x0'] - 180, x1=w['x1'] - 180) for w in words],
                     [_word('Notation on previous page', 326, 207, 164)]):
            self.assertEqual(expression.vector(line, staves), [])

    def test_optional_ison_beside_the_clef(self):
        staff = [dict(x0=120, x1=520, number=i, system=0, lines=list(range(y, y + 41, 10)))
                 for i, y in enumerate((100, 210))]
        name = _word('Ison', 54, 221, width=27)
        note = _word('(optional)', 31, 244, width=73)
        cue, = expression.vector([name, note], staff)
        self.assertEqual((cue['mark'], cue['staff'], cue['target_x']), ('optional', 1, 120))
        self.assertTrue(cue['before_staff'])
        self.assertEqual(dynamics._staff(staff, cue), (1, 'below', 10))
        for group in ([note], [dict(name, text='Verse'), note], [dict(name, top=150, bottom=164), note],
                      [dict(name, x0=130, x1=158), note], [name, dict(note, x0=138, x1=202)]):
            self.assertFalse(expression.vector(group, staff))

    def test_optional_note_below_a_lower_staff(self):
        from scorereader.music import direction_text

        for key in ('lines', 'rows'):
            staff = [dict(x0=20, x1=510, number=i, system=0, **{key: list(range(y, y + 41, 10))})
                     for i, y in enumerate((100, 200))]
            word = _word('(optional)', 370, 263, width=96)
            cue, = expression.vector([word], staff)
            self.assertEqual((cue['mark'], cue['staff'], cue['x']), ('optional', 1, 418))
            self.assertEqual(direction_text(cue), '(optional)')
            self.assertEqual(expression.normalize('(optional)', direction=True), 'optional')
            self.assertIsNone(expression.normalize('(optional)'))
            for other in (dict(word, text='optional'), dict(word, text='(option)'), dict(word, x0=490, x1=586),
                          _word('(optional)', 366, 213), _word('(optional)', 375, 350),
                          _word('(optional)', 300, 165, width=88)):
                with self.subTest(heading=other):
                    self.assertFalse(expression.vector([other], staff))
            self.assertFalse(expression.vector([word, _word('part', 469, 263)], staff))
            self.assertFalse(expression.vector([word], staff[:1]))

    def test_page_turn_after_a_sung_cue(self):
        from scorereader.music import direction_text

        for text in ('After singing "Refrain", continue to next page',
                     'After chanting “The last verse” continue on the next page.'):
            words = [_word(t, 40 + 34 * i, y=190) for i, t in enumerate(text.split())]
            cue, = expression.vector(words, _STAVES)
            self.assertEqual((cue['mark'], direction_text(cue), cue['target_x']), ('proceed', text, 500))
            self.assertTrue(cue['page_turn'])
            self.assertEqual(expression.vector([_word(text, 50, 72)], _STAVES), [])
        for bad in ('After singing, continue to next page', 'After singing "Refrain", continue to sing.',
                    'After singing "Refrain, continue on the next page.', 'After the meeting, continue to next page'):
            self.assertIsNone(expression.normalize(bad, direction=True))

    def test_comma_between_the_cue_and_the_destination(self):
        from scorereader.scan_counts import restore_cue_comma

        staff = dict(x0=10, x1=500, rows=[30, 40, 50, 60, 70])
        for kind in ('comma', 'dot', 'no ink', 'dash', 'unquoted'):
            with self.subTest(kind=kind):
                ink = np.zeros((160, 520), np.uint8)
                text = 'After singing “Response" continue to next page'
                words = [_word(t, 34 + 48 * i, 128) for i, t in enumerate(text.split())]
                if kind == 'unquoted':
                    words[2]['text'] = 'Response'
                if kind in ('comma', 'unquoted'):
                    ink[131:135, 154:157] = 1
                    ink[135:137, 153:155] = 1
                if kind == 'dot':
                    ink[132:135, 155:158] = 1
                if kind == 'dash':
                    ink[127:129, 154:164] = 1
                restore_cue_comma(ink, words, staff)
                self.assertEqual(words[2]['text'].endswith(','), kind == 'comma')
                if kind == 'comma':
                    for index in (1, -1):
                        words[index]['bottom'] += 7
                    cue, = expression.vector(words, [staff])
                    self.assertEqual(cue['text'], 'After singing "Response", continue to next page')
                    self.assertEqual(cue['box'], [34, 121, 342, 142])
    def test_printed_tempos_and_expressions(self):
        for text, mark in [('Alla Marcia', 'alla-marcia'), ('Andant', 'andante'),
                           ('gentle, then build', 'gentle-then-build'), ('sustained', 'sustained'),
                           ('moving', 'moving'), ('Raggiante', 'raggiante'),
                           ('With dignity', 'with-dignity'), ('With animation', 'with-animation'),
                           ('With Majesty', 'with-majesty')]:
            with self.subTest(text=text):
                words = [_word(t, 80 + 24 * i) for i, t in enumerate(text.split())]
                item, = expression.vector(words, _STAVES)
                self.assertEqual((item['mark'], item['text'], item['staff']), (mark, text, 0))

    def test_lyrics_are_not_instructions_to_change_tempo(self):
        for word in ('moving', 'sustained'):
            self.assertEqual(expression.vector([_word('ever', 82), _word(word, 105)], _STAVES), [])
            self.assertEqual(expression.vector([_word(word, 82), _word('-', 240)], _STAVES), [])

    def test_agitato_before_a_measure_number(self):
        words = [_word('agitato', 211, width=42), _word('15', 254, width=12)]
        item, = expression.vector(words, _STAVES)
        self.assertEqual((item['mark'], item['text'], item['staff']), ('agitato', 'agitato', 0))
        self.assertEqual(expression.normalize('Agitato'), 'agitato')
        self.assertIsNone(expression.normalize('The term agitato means agitated.'))

    def test_expression_touches_a_measure_number_on_another_baseline(self):
        from types import SimpleNamespace
        from scorereader import vector

        def read(text, drop):
            chars = []
            for i, c in enumerate(text):
                y = 76 + (drop if c.isdigit() else 0)
                chars.append(dict(text=c, x0=62 + i * 5, x1=67 + i * 5, top=y, bottom=y + 10, doctop=y,
                                  fontname='Times-Italic', size=10, upright=True))
            words, _ = vector.extract_decoded_pdf_words(SimpleNamespace(chars=chars))
            return expression.vector(words, _STAVES)

        for word in ('agitato', 'dolce'):
            item, = read(word + '17', 1)
            self.assertEqual((item['mark'], item['text']), (word, word))
            self.assertEqual(item['box'][2], 62 + 5 * len(word))
        self.assertEqual(read('dolce17', 0), [])
        self.assertEqual(read('verses17', 1), [])

    def test_abbreviated_change_to_a_slower_tempo(self):
        words = [_word('Sl.', 30), _word('Slower', 54, width=46)]
        mark, = expression.vector(words, _STAVES)
        self.assertEqual((mark['mark'], mark['text']), ('slightly-slower', 'Sl. Slower'))
        self.assertIsNone(expression.normalize('Sl.'))
        self.assertIsNone(expression.normalize('Sing Sl. Slower next time'))

    def test_slow_after_the_last_syllable_before_a_faster_verse(self):
        staves = [dict(_STAVES[0], system=0), dict(_STAVES[0], system=1, lines=[270, 280, 290, 300, 310])]
        words = [_word('Slow', 331, 199), _word('Fast', 60, 245), _word('Slow', 410, 245)]
        marks = expression.vector(words, staves)
        self.assertEqual([m['staff'] for m in marks], [0, 1, 1])
        self.assertEqual(marks[0]['target_x'], 341)
        self.assertEqual(expression.vector(words[:2], staves)[0]['staff'], 1)
        staves[1]['system'] = 0
        self.assertEqual(expression.vector(words, staves)[0]['staff'], 1)

    def test_numbered_levels_after_a_repeat_count(self):
        from fractions import Fraction
        from xml.etree import ElementTree
        from bench.audit_markings import check_exports, check_split
        from bench.compare_markings import compare
        from scorereader.abc_export import to_abc
        from scorereader.music import musicxml

        words = [_word(text, x, width=6) for x, text in zip(
            (25, 54, 81, 110, 133, 141, 170, 178, 210),
            ('(Sing', 'three', 'times,', '1', ',', '2', ',', '3', ')'))]
        levels = [dict(mark=m, x=x, y=76) for m, x in zip(('p', 'mp', 'mf'), (124, 157, 197))]
        labels = expression.vector(words, _STAVES)
        dynamics.link_repeats(levels, labels)
        note = dict(onset=Fraction(0), length=Fraction(4), step='C', octave=4, alter=0, midi=60, voice=1)
        bars = {0: [dict(clef='G', key=0, notes=[dict(note, x=x)]) for x in (60, 130, 190)]}
        records = dynamics.attach(_STAVES, bars, levels)
        markings.attach(_STAVES, bars, labels)
        self.assertEqual([(r['bar'], r['pass_number']) for r in records], [(0, 1), (0, 2), (0, 3)])
        wrong = dict(records[0], pass_number=2)
        self.assertEqual(compare([wrong], records)[0], [wrong])
        parts = [bars[0]]
        xml = musicxml(parts)
        root = ElementTree.fromstring(xml)
        self.assertEqual([s.get('time-only') for s in root.findall('.//direction/sound')], list('112233'))
        from bench.test_abc_roundtrip import assert_abc_markings, parse_abc

        abc = to_abc(parts)
        self.assertIn('"^1st time:"!p!"^2nd time:"!mp!"^3rd time:"!mf!', abc)
        self.assertEqual(check_exports(parts, {}, xml), {})
        # Swapping levels keeps the set of marks and their onsets unchanged.
        swapped = abc.replace('!p!"^2nd time:"!mp!', '!mp!"^2nd time:"!p!')
        with self.assertRaisesRegex(AssertionError, 'repeat levels'):
            assert_abc_markings(parts, parse_abc(swapped, strict_meter=False))
        wrong_pass = xml.replace('time-only="1"', 'time-only="3"')
        self.assertIn('musicxml', check_exports(parts, {}, wrong_pass))
        self.assertEqual(check_split(parts, {}), {})
        words[4]['x0'] = 116
        self.assertFalse(expression._refrain_passes(words, _STAVES))

    def test_numbered_refrain_levels(self):
        from fractions import Fraction
        from xml.etree import ElementTree
        from bench.audit_markings import check_exports, check_split
        from scorereader.abc_export import to_abc
        from scorereader.music import musicxml

        staves = [dict(x0=10, x1=500, number=0, lines=[y + n * 10 for n in range(5)]) for y in (20, 130)]
        words = [_word(text, x, 90) for x, text in zip(
            (20, 60, 85, 140, 165, 220, 245, 285), ('REFRAIN', '(1st', 'time:', '2nd', 'time:', '3rd', 'time:', ')'))]
        labels = expression.vector(words, staves)
        levels = [dict(mark=mark, x=x, y=91) for mark, x in zip(('pp', 'mf', 'pp'), (111, 191, 271))]
        dynamics.link_repeats(levels, labels)
        note = dict(x=56, onset=Fraction(0), length=Fraction(4), step='G', octave=4, alter=0, midi=67, voice=1)
        bars = {1: [dict(clef='G', key=0, notes=[note])]}
        records = dynamics.attach(staves, bars, levels)
        markings.attach(staves, bars, labels)
        self.assertEqual([(r['staff'], r['onset'], r['pass_number']) for r in records], [(1, 0, n) for n in (1, 2, 3)])
        parts = [bars[1]]
        xml = musicxml(parts)
        root = ElementTree.fromstring(xml)
        self.assertEqual([s.get('time-only') for s in root.findall('.//direction/sound')], list('112233'))
        self.assertEqual([s[0].tag for s in root.findall('.//dynamics')], ['pp', 'mf', 'pp'])
        self.assertIn('"^1st time:"!pp!"^2nd time:"!mf!"^3rd time:"!pp!', to_abc(parts))
        self.assertEqual(check_exports(parts, {}, xml), {})
        self.assertEqual(check_split(parts, {}), {})
        self.assertFalse(expression._refrain_passes(words[1:], staves))

    def test_ending_labels_above_the_first_note_of_each_ending(self):
        from fractions import Fraction
        from bench.audit_markings import check_exports, check_split
        from scorereader.abc_export import to_abc
        from scorereader.music import musicxml

        for name, left, beat in [('Intermediate', 160, 2), ('Final', 40, 0)]:
            with self.subTest(name=name):
                words = [_word(name, left, width=80), _word('Ending', left + 85, width=45)]
                labels = expression.vector(words, _STAVES)
                notes = [dict(onset=Fraction(i), length=Fraction(1), step='C', octave=4,
                              alter=0, midi=60, voice=1, x=x) for i, x in enumerate((60, 120, 180, 240))]
                bars = {0: [dict(clef='G', key=0, notes=notes)]}
                records = markings.attach(_STAVES, bars, labels)
                text = name + ' Ending'
                self.assertEqual([(m['mark'], m['text'], m['onset']) for m in records], [('repeat', text, beat)])
                parts = [bars[0]]
                xml = musicxml(parts)
                self.assertIn(text, xml)
                self.assertNotIn('<repeat ', xml)
                self.assertIn(f'"^{text}"C', to_abc(parts))
                self.assertEqual(check_exports(parts, {}, xml), {})
                self.assertEqual(check_split(parts, {}), {})
                self.assertFalse(expression.vector([_word('the', left - 25)] + words, _STAVES))
                self.assertFalse(expression.vector([dict(w, top=160, bottom=174) for w in words], _STAVES))

    def test_final_ending_at_the_first_eighth_after_a_repeat(self):
        from fractions import Fraction
        from bench.audit_markings import check_exports, check_split

        words = [_word('Final', 260, width=40), _word('ending', 305, width=56)]
        for edge, kind, expected in [(200, 'repeat_backward', 0), (200, 'repeat_forward', 1),
                                     (100, 'repeat_backward', 1), (380, 'repeat_backward', 1)]:
            with self.subTest(edge=edge, kind=kind):
                staves = [dict(_STAVES[0], repeat_edges=[(edge, kind)])]
                labels = expression.vector(words, staves)
                notes = [dict(onset=Fraction(i, 2), length=Fraction(1, 2), step='G', octave=4,
                              alter=0, midi=67, voice=1, x=x) for i, x in enumerate((230, 250, 270))]
                before = dict(clef='G', key=0, notes=[dict(notes[0], x=185)], repeat_backward=True)
                bars = {0: [before, dict(clef='G', key=0, notes=notes)]}
                event, = markings.attach(staves, bars, labels)
                self.assertEqual((event['bar'], event['onset']), (1, expected))
                self.assertEqual(check_exports([bars[0]], {}), {})
                self.assertEqual(check_split([bars[0]], {}), {})

    def test_semicolon_stays_on_the_same_line_in_an_abc_annotation(self):
        from unicodedata import normalize
        from bench.audit_markings import check_exports, check_split
        from bench.test_abc_roundtrip import assert_abc_markings, parse_abc
        from scorereader.abc_export import to_abc

        note = dict(step='C', octave=4, alter=0, midi=60, voice=1, onset=0, length=4)
        for text, mark in [('Quietly; rhythmically', 'quietly-rhythmically'), ('Slowly;', 'slowly'),
                           ('(Repeat "Have mercy; O Lord" on previous page)', 'repeat')]:
            item = dict(mark=mark, text=text, voice=1, onset=0)
            parts = [[dict(clef='G', key=0, notes=[note], markings=[item])]]
            abc = to_abc(parts)
            self.assertNotIn(';', abc)
            self.assertIn('\u037e', abc)
            self.assertEqual(check_exports(parts, {}), {})
            self.assertEqual(check_split(parts, {}), {})
            assert_abc_markings(parts, parse_abc(normalize('NFC', abc)))
            with self.assertRaises(AssertionError):
                assert_abc_markings(parts, parse_abc(abc.replace('\u037e', ',')))

    def test_quoted_repeat_in_both_exports(self):
        from fractions import Fraction
        from bench.audit_markings import check_exports, check_split
        from bench.test_abc_roundtrip import assert_abc_markings, parse_abc
        from scorereader.abc_export import to_abc

        note = dict(step='C', octave=4, alter=0, midi=60, voice=1, onset=Fraction(0), length=Fraction(4))
        item = dict(mark='repeat', text='(repeat "All things are filled" above)', voice=1, onset=Fraction(0))
        parts = [[dict(clef='G', key=0, notes=[note], markings=[item])]]
        abc = to_abc(parts)
        self.assertIn('[r:"quotes 8 30"]"^(repeat “All things are filled” above)"', abc)
        self.assertEqual(check_exports(parts, {}), {})
        self.assertEqual(check_split(parts, {}), {})
        with self.assertRaisesRegex(AssertionError, 'quote position'):
            parse_abc(abc.replace('quotes 8', 'quotes 9'))
        with self.assertRaisesRegex(AssertionError, 'directions'):
            assert_abc_markings(parts, parse_abc(abc.replace('[r:"quotes 8 30"]', '')))

    def test_people_in_the_lyrics_is_not_a_response_cue(self):
        for word in ['People', 'People:', 'people']:
            self.assertEqual(expression.vector([_word(word, 25)], _STAVES), [])

    def test_normalize(self):
        for mark, text in DIRECTIONS.items():
            self.assertEqual(expression.normalize(text), mark)
        for text, mark in [('rit.', 'ritardando'), ('(a tempo)', 'a-tempo'),
                           ('Modᵗᵒ', 'moderato'), ('Allᵒ', 'allegro'), ('Broader', 'broader'), ('Not too slow!', 'not-too-slow'),
                           ('poco rall.', 'rallentando'), ('D. S. al Fine.', 'dal-segno-al-fine'),
                           ('D.C. al Coda', 'da-capo-al-coda'), ('accel.', 'accelerando')]:
            self.assertEqual(expression.normalize(text), mark)
        for text in ('grave', 'a fine', 'spi-rit.', 'Andante |', 'D.C.\nFine', '"dolce"', 'dolce%', 'rit.%'):
            self.assertIsNone(expression.normalize(text))

    def test_split_instructions(self):
        words = [_word('Fine', 340), _word('al', 314), _word('S.', 290), _word('D.', 260),
                 _word('Andante', 40, width=65), _word('a', 150), _word('tempo', 176)]
        found = expression.vector(words, _STAVES)
        self.assertEqual([x['mark'] for x in found], ['andante', 'a-tempo', 'dal-segno-al-fine'])
        self.assertEqual(found[-1]['text'], 'D. S. al Fine')
        self.assertEqual(expression.without_markings(words, found), [])

    def test_tempo_modifier_and_return_at_the_opening_dynamic(self):
        from bench.audit_markings import check_exports, check_split

        staff = dict(x0=20, x1=500, rows=[100, 110, 120, 130, 140])
        words = [_word('Allegro', 121, width=64), _word('moderato', 190, width=78)]
        fast, modifier = expression.vector(words, [staff])
        self.assertEqual(modifier['target_x'], fast['target_x'])
        words[1]['x0'] += 20
        separate = expression.vector(words, [staff])
        self.assertNotEqual(separate[0]['target_x'], separate[1]['target_x'])
        resume, = expression.vector([_word('a', 140, width=9), _word('tempo', 154, width=50)], [staff])
        level = dict(x=90, y=88, mark='mf')
        original = resume['target_x']
        expression._tempo_targets([dict(staff, barlines=[118])], [resume], [level])
        self.assertEqual(resume['target_x'], original)
        expression._tempo_targets([staff], [fast, modifier, resume], [level])
        self.assertEqual([d['target_x'] for d in (fast, modifier, resume)], [90, 90, 90])
        notes = [dict(x=x, onset=i, length=1, voice=1, midi=60, step='C', alter=0, octave=4)
                 for i, x in enumerate((100, 180))]
        for directions in ([fast, modifier], [resume]):
            bars = [dict(notes=notes, key=0, clef='G', system=0)]
            result = markings.attach([staff], {0: bars}, directions)
            self.assertEqual([(m['voice'], m['onset']) for m in result], [(1, 0)] * len(directions))
            self.assertEqual(check_exports([bars], {}), {})
            self.assertEqual(check_split([bars], {}), {})

    def test_symbol_subset_uses_its_printed_glyph_at_code_32(self):
        from types import SimpleNamespace
        from scorereader import vector

        for raw, glyph, expected in [('Refrain ', ':', 'Refrain:'), ('gi e', 'v', 'give')]:
            chars = [dict(fontname='ABCDEF+Text', size=10, text=c, x0=30 + 4 * i, x1=34 + 4 * i,
                          top=75, bottom=85, upright=True, doctop=75) for i, c in enumerate(raw)]
            maps = {'ABCDEF+Text': ({32: glyph, 0xf020: glyph}, None, False)}
            with patch.object(vector, '_text_font_char_maps', return_value=maps):
                words, _ = vector.extract_decoded_pdf_words(SimpleNamespace(chars=chars))
            self.assertEqual([w['text'] for w in words], [expected])

    def test_use_the_true_width_of_a_colon_at_code_32(self):
        import struct
        from types import SimpleNamespace
        from scorereader import vector

        def read_width(metrics):
            # The symbol table maps U+F020 to glyph 1. The Unicode table identifies it as a colon.
            tables = {
                b'maxp': bytes(4) + struct.pack('>H', 2),
                b'head': bytes(18) + struct.pack('>H', 1000),
                b'hhea': bytes(34) + struct.pack('>H', 2),
                b'hmtx': metrics,
                b'cmap': (struct.pack('>HHHHIHHI', 0, 2, 3, 0, 20, 3, 1, 32)
                          + struct.pack('>6H', 6, 12, 0, 0xf020, 1, 1)
                          + struct.pack('>6H', 6, 12, 0, 58, 1, 1)),
            }
            offset = 12 + 16 * len(tables)
            data = bytearray(struct.pack('>IH6x', 0, len(tables)))
            for tag, table in tables.items():
                data.extend(struct.pack('>4s4xII', tag, offset, len(table)))
                offset += len(table)
            data.extend(b''.join(tables.values()))
            stream = SimpleNamespace(get_data=lambda: bytes(data))
            name = 'ABCDEF+Text'
            font = dict(BaseFont=name, Subtype='TrueType', FontDescriptor=dict(FontFile2=stream))
            obj = SimpleNamespace(resources=dict(Font={'R1': font}))
            chars = [dict(text=c, x0=35 + 4 * i, x1=39 + 4 * i, top=75, bottom=85, upright=True,
                          fontname=name, size=10, doctop=75) for i, c in enumerate('Refrain ')]
            chars[-1]['x1'] = 71
            words, _ = vector.extract_decoded_pdf_words(SimpleNamespace(page_obj=obj, chars=chars))
            self.assertEqual(words[0]['text'], 'Refrain:')
            self.assertEqual(chars[-1]['x1'], 71)
            return words[0]['x1']

        self.assertEqual(read_width(struct.pack('>4H', 800, 0, 250, 0)), 65.5)
        self.assertEqual(read_width(bytes(4)), 71)

    def test_keep_a_space_that_the_pdf_already_decoded(self):
        from types import SimpleNamespace
        from scorereader import vector

        chars = [dict(fontname='ABCDEF+Text', size=10, text=c, x0=30 + 4 * i, x1=34 + 4 * i,
                      top=75, bottom=85, upright=True, doctop=75) for i, c in enumerate('Very Slowly')]
        for cmap, codec, unicode_map in [({32: ':', 0xf020: ':'}, None, True),
                                        ({32: ':', 0xf020: ':'}, 'cp1252', False),
                                        ({32: ':'}, None, False), ({32: ':', 0xf020: '.'}, None, False)]:
            maps = {'ABCDEF+Text': (cmap, codec, unicode_map)}
            with patch.object(vector, '_text_font_char_maps', return_value=maps):
                words, _ = vector.extract_decoded_pdf_words(SimpleNamespace(chars=chars))
            self.assertEqual([w['text'] for w in words], ['Very', 'Slowly'])

    def test_subset_font_keeps_the_word_separator(self):
        from types import SimpleNamespace
        from scorereader import vector

        chars = [dict(fontname='ABCDEF+Arial', size=10, text=c, x0=30 + 4 * i, x1=34 + 4 * i,
                      top=75, bottom=85, upright=True, doctop=75) for i, c in enumerate('Very Slowly')]
        maps = {'ABCDEF+Arial': ({32: 'b'}, 'cp1252', False)}
        with patch.object(vector, '_text_font_char_maps', return_value=maps):
            words, _ = vector.extract_decoded_pdf_words(SimpleNamespace(chars=chars))
        tempo, = expression.vector(words, _STAVES)
        self.assertEqual(tempo['text'], 'Very Slowly')

    def test_subset_font_keeps_the_decoded_digit(self):
        from types import SimpleNamespace
        from scorereader import vector

        font = dict(BaseFont='ABCDEF+Arial', Subtype='TrueType',
                    Encoding=dict(BaseEncoding='WinAnsiEncoding', Differences=[50, 'three', 'F']))
        page = SimpleNamespace(page_obj=SimpleNamespace(resources=dict(Font=dict(F1=font))))
        table, _, _ = vector._text_font_char_maps(page, set())['ABCDEF+Arial']
        self.assertEqual(table.get(ord('3'), '3'), '3')

    def test_subset_font_keeps_a_decoded_hyphen_and_comma(self):
        from types import SimpleNamespace
        from scorereader import vector

        font = dict(BaseFont='ABCDEF+Arial', Subtype='TrueType',
                    Encoding=dict(BaseEncoding='WinAnsiEncoding', Differences=[12, 'comma', 'hyphen', 44, 'R', 'D']))
        chars = [dict(fontname='ABCDEF+Arial', size=10, text=c, x0=30 + 4 * i, x1=34 + 4 * i,
                      top=75, bottom=85, upright=True, doctop=75) for i, c in enumerate('Might-y,')]
        page = SimpleNamespace(chars=chars, page_obj=SimpleNamespace(resources=dict(Font=dict(F1=font))))
        words, _ = vector.extract_decoded_pdf_words(page)
        self.assertEqual([w['text'] for w in words], ['Might-y,'])

    def test_protect_lyrics_and_titles(self):
        lyrics = [_word('spi', 35, 176), _word('-', 65, 176), _word('rit.', 90, 176),
                  _word('a', 170, 176), _word('fine', 200, 176), _word('linen', 230, 176)]
        title = [_word('Allegro', 100, -50)]
        words = lyrics + title + [_word('Fine', 200), _word('rit.', 90)]
        marks = expression.vector(words, _STAVES)
        self.assertEqual([x['mark'] for x in marks], ['ritardando', 'fine'])
        self.assertEqual(expression.without_markings(words, marks), lyrics + title)
        syllables = [dict(band=(0, i), x0=200, x1=220) for i in range(2)]
        self.assertEqual(expression.without_markings(syllables, marks, [words[-2], lyrics[4]]), syllables[1:])

    def test_pitch_letters_and_navigation(self):
        self.assertEqual(expression.vector([_word('D', 20), _word('C', 45)], _STAVES), [])
        for text in ('D.C.', 'D. C.', 'DC', 'Da capo'):
            self.assertEqual(expression.normalize(text), 'da-capo')
        self.assertEqual(expression.normalize('D C al Fine'), 'da-capo-al-fine')

    def test_melisma_before_rit(self):
        words = [_word('SPI', 20), _word('RIT', 130)]
        self.assertEqual(expression.vector(words, _STAVES), [])
        words[1]['fontname'] = 'Times-Italic'
        self.assertEqual(expression.vector(words, _STAVES)[0]['mark'], 'ritardando')

    def test_rit_after_system_break(self):
        words = [_word('Spi-', 470, 8), _word('rit:', 38), _word('Al-', 420)]
        self.assertEqual(expression.vector(words, _STAVES), [])
        self.assertEqual(expression.vector([_word('RIT:', 40)], _STAVES), [])
        tempo, = expression.vector([dict(_word('rit.', 38), ink_y=73)], _STAVES)
        self.assertEqual((tempo['mark'], tempo['y']), ('ritardando', 73))

    def test_rit_after_separate_hyphens(self):
        for hyphens in ([_word('-', 120, width=5)], [_word('‐', 90, width=5), _word('–', 140, width=5)]):
            words = [_word('Spi', 55), *hyphens, _word('rit,*', 236), _word('we', 274)]
            self.assertEqual(expression.vector(words, _STAVES), [])
            words[-2]['fontname'] = 'Times-Italic'
            self.assertEqual(expression.vector(words, _STAVES)[0]['mark'], 'ritardando')

    def test_opening_tempo(self):
        for label, x, y in [('Andante', 20, -450), ('Allegro', -40, 20), ('Allegretto;', 20, 20)]:
            mark, = expression.vector([_word(label, x, y, 70)], _STAVES)
            self.assertEqual(mark['mark'], label.rstrip(';').lower())
            self.assertTrue(mark['opening'])
            self.assertEqual(mark['target_x'], _STAVES[0]['x0'])
            self.assertEqual(mark['x'], x + 35)

    def test_separate_a_dotted_cue_from_a_stem(self):
        ink = np.zeros((180, 350), np.uint8)
        staff = dict(x0=20, x1=320, rows=[90, 110, 130, 150, 170])
        for left, top, width, height in [(100, 29, 23, 34), (128, 41, 9, 22), (142, 41, 18, 22),
                                         (132, 31, 5, 5), (162, 57, 6, 6), (171, 66, 2, 42)]:
            ink[top:top+height, left:left+width] = 1
        words = []
        with patch('scorereader.ocr._line', return_value=[('div.', 9, 75, 93)]) as read:
            expression._cue_abbreviations(ink, [staff], words)
            expression._cue_abbreviations(ink, [staff], words)
            self.assertEqual([w['text'] for w in words], ['div.'])
            read.assert_called_once()
        with patch('scorereader.ocr._line', return_value=[('divine', 9, 75, 98)]) as read:
            words.clear()
            expression._cue_abbreviations(ink, [staff], words)
            self.assertFalse(words)
            ink[57:63, 162:168] = 0
            expression._cue_abbreviations(ink, [staff], words)
            read.assert_called_once()

    def test_divided_choir_and_unison_after_a_dynamic(self):
        ink = np.zeros((200, 500), np.uint8)
        staff = dict(x0=20, x1=490, rows=[100, 110, 120, 130, 140])
        words = [_word('tutti', 120, width=35), _word('div.', 165, width=28), _word('unis.', 320, width=35)]
        marks = expression.vector(words, [staff])
        levels = [dict(mark='p', x=105, y=76), dict(mark='f', x=300, y=76)]
        expression._singer_cues(ink, [staff], marks, levels)
        self.assertEqual([(m['mark'], m['target_x']) for m in marks],
                         [('tutti', 105), ('divisi', 105), ('unison', 330)])
        notes = [dict(x=x, voice=v, onset=t, length=2) for x, v, t in [(106, 2, 0), (108, 1, 0), (335, 1, 2)]]
        commands = markings.attach([staff], {0: [dict(notes=notes)]}, marks)
        self.assertEqual([(m['voice'], m['onset']) for m in commands if m['mark'] != 'tutti'], [(1, 0), (1, 2)])

    def test_singer_cues(self):
        from bench.audit_markings import check_exports

        for text, name in [('Solo', 'solo'), ('tutti', 'tutti'), ('(echo)', 'echo'),
                           ('Full Choir', 'tutti'), ('(Unison)', 'unison'), ('unis.', 'unison'),
                           ('div.', 'divisi'), ('Divisi', 'divisi'), ('(Unis.)', 'unison'),
                           ('Unison, ISON = G', 'unison'), ('Unison Ison=G', 'unison'),
                           ('(optional solo)', 'solo'), ('(may be sung as a solo)', 'solo'),
                           ('Chanter (solo)', 'solo'), ('( tutti )', 'tutti'),
                           ('(stagger breathing)', 'stagger-breathing'),
                           ('(Optional; if the Alto part is sung as a solo, may be hummed.)', 'may-be-hummed')]:
            words = [_word(t, 123 + i * 25) for i, t in enumerate(text.split())]
            mark, = expression.vector(words, _STAVES)
            self.assertEqual(expression.without_markings(words, [mark]), [])
            notes = [dict(x=155, onset=1, voice=1, length=1, step='A', alter=0, octave=4, midi=69)]
            rests = [dict(x=130, onset=0, voice=1, length=1, rest=True)]
            bars = [dict(notes=notes, rests=rests, clef='G', key=0)]
            event, = markings.attach(_STAVES, {0: bars}, [mark])
            self.assertEqual((event['mark'], event['text'], event['onset']), (name, text, 1))
            self.assertEqual(check_exports([bars], {}), {})

    def test_singer_cue_excludes_a_role_heading_and_a_lyric(self):
        self.assertEqual(expression.vector([_word('Full', 60), _word('Choir:', 85)], _STAVES), [])
        self.assertEqual(expression.vector([_word('in', 135), _word('unison', 160)], _STAVES), [])
        self.assertEqual(expression.vector([_word('unison', 160, 165)], _STAVES), [])
        for word in ('unis.', 'div.', 'divisi'):
            self.assertEqual(expression.vector([_word(word, 160, 165)], _STAVES), [])
        for word in ('div', 'divide', 'divine', 'undivided', 'unis'):
            self.assertIsNone(expression.normalize(word))

    def test_full_choir_after_a_tied_solo_note(self):
        tied = dict(x=120, voice=1, onset=0, length=1, tie_stop=True)
        entry = dict(x=160, voice=1, onset=1, length=1)
        mark, = expression.vector([_word('(tutti)', 110)], _STAVES)
        result, = markings.attach(_STAVES, {0: [dict(notes=[tied, entry])]}, [mark])
        self.assertEqual(result['onset'], 1)

    def test_small_solo_cue_before_a_lyric(self):
        cue = dict(_word('(solo)', 150, width=25), top=71, bottom=81)
        lyric = _word('Christ', 179, width=30)
        mark, = expression.vector([cue, lyric], _STAVES)
        self.assertEqual((mark['text'], mark['target_x']), ('(solo)', 194))
        self.assertEqual(expression.without_markings([cue, lyric], [mark]), [lyric])
        # The cue can start over the last note of the previous measure.
        bars = [dict(notes=[dict(x=x, voice=1, onset=0, length=1)]) for x in (145, 194)]
        event, = markings.attach(_STAVES, {0: bars}, [mark])
        self.assertEqual((event['bar'], event['onset']), (1, 0))
        self.assertEqual(expression.vector([_word('Tenor', 125), cue, lyric], _STAVES), [])
        self.assertEqual(expression.vector([dict(cue, text='solo'), lyric], _STAVES), [])

    def test_singer_cues_exclude_part_names_and_lyrics(self):
        for line in ('Soprano solo', 'Solo violin', 'T. solo', 'The solo ends', 'echo', 'Solo:', 'a solo)'):
            words = [_word(t, 30 + 25 * i) for i, t in enumerate(line.split())]
            self.assertEqual(expression.vector(words, _STAVES), [])
        words = [_word('solo', 20, 180), _word('tutti', 40, 0), _word('solo', -10, 76)]
        self.assertEqual(expression.vector(words, _STAVES), [])

    def test_singer_cues_above_and_below_a_staff(self):
        chanter = dict(_word('Chanter', 70), fontname='Times-Italic')
        self.assertEqual(expression.vector([chanter], _STAVES), [])
        marks = expression.vector([chanter, _word('(tutti)', 300, 163, 60)], _STAVES)
        self.assertEqual([(m['mark'], m['target_x']) for m in marks], [('chanter', 80), ('tutti', 330)])
        solo, = expression.vector([_word('(solo)', 120, width=55)], _STAVES)
        self.assertEqual(solo['target_x'], 147.5)

    def test_cue_after_a_barline(self):
        ink = np.zeros((140, 300), np.uint8)
        staves = [dict(rows=[90, 100, 110, 120, 130], x0=20, x1=280, barlines=[120])]
        marks = expression.vector([_word('tutti', 130, 70, 40)], staves)
        expression._singer_cues(ink, staves, marks, [dict(mark='p', x=100, y=70)])
        self.assertEqual(marks[0]['target_x'], 140)

    def test_cue_with_a_dynamic_on_another_staff(self):
        ink = np.zeros((260, 310), np.uint8)
        staves = [dict(rows=[y + j * 10 for j in range(5)], x0=20, x1=280) for y in (85, 205)]
        for y in (65, 185):
            cv2.putText(ink, 'solo', (100, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1, 1)
        marks = expression.vector([dict(text='solo', x0=99, x1=144, top=48, bottom=67)], staves)
        expression._singer_cues(ink, staves, marks, [dict(mark='mf', x=160, y=178)])
        self.assertEqual([m['staff'] for m in marks], [0, 1])
        self.assertEqual(marks[1]['target_x'], 160)

    def test_italian_tempo_qualifiers(self):
        for phrase, mark in [('Vivace e leggiero possibile', 'vivace'), ('[Maestoso e jubiloso.', 'maestoso'),
                             ('Thoughtfully', 'thoughtfully')]:
            words = [_word(t, 25 + i * 23) for i, t in enumerate(phrase.split())]
            if phrase.startswith('['):
                words.append(_word('92-100]', 120))
            found, = expression.vector(words, _STAVES)
            self.assertEqual((found['mark'], found['text']), (mark, phrase.lstrip('[')))

    def test_tempo_with_translation(self):
        words = [_word('Maestoso', 280, 54, 60), _word('(broad', 260, 72, 40),
                 _word('&', 305, 72, 10), _word('majestic)', 320, 72, 40)]
        mark, = expression.vector(words, _STAVES)
        self.assertEqual(mark['text'], 'Maestoso (broad & majestic)')
        self.assertEqual((mark['mark'], mark['target_x'], mark['x'], mark['y']), ('maestoso', 290, 310, 54))
        self.assertEqual(expression.without_markings(words, [mark]), [])
        words[-1] = _word('majestic)', 440, 72, 50)
        self.assertEqual(expression.vector(words, _STAVES)[0]['text'], 'Maestoso')

    def test_fractional_tempo_change(self):
        for mark in ('slower', 'faster'):
            text = mark.title() + ' by 1/2'
            words = [_word(w, 60 + 24 * i) for i, w in enumerate(text.split())]
            tempo, = expression.vector(words, _STAVES)
            self.assertEqual((tempo['mark'], tempo['text']), (mark, text))
        self.assertIsNone(expression.normalize('Slower by 1/0'))

    def test_english_tempo(self):
        for text, kind in [('Gently/Slower', 'gently-slower'), ('Not fast.', 'not-fast'),
                           ('Calmly, but not too slowly', 'calmly-but-not-too-slowly'),
                           ('Majestically (beat quarters)', 'majestically'),
                           ('Majestic, with marked rhythm', 'majestic'),
                           ('Calmly flowing', 'calmly-flowing'), ('Chant-like', 'chant-like'),
                           ('With more movement', 'with-more-movement'),
                           ('with expression', 'with-expression'), ('Freely and boldly', 'freely-and-boldly'),
                           ('Serene and spacious', 'serene-and-spacious'),
                           ('Gently flowing (in 2)', 'gently-flowing'), ('A little faster.', 'a-little-faster')]:
            words = [_word(t, 25 + i * 25) for i, t in enumerate(text.split())]
            tempo, = expression.vector(words, _STAVES)
            self.assertEqual((tempo['mark'], tempo['text'], tempo['target_x']), (kind, text, 20))
        words = [_word('gently', 50), _word('flowing', 75), _word('waters', 100)]
        self.assertEqual(expression.vector(words, _STAVES), [])
        tempo, = expression.vector([_word('[Slowly.', 50)], _STAVES)
        self.assertEqual(tempo['text'], 'Slowly.')

    def test_verse_tempo_and_lyrics(self):
        words = [_word(t, 25 + i * 25) for i, t in enumerate(('Verse', '2', '-', 'Fast'))]
        words.extend([_word('Slow', 330), _word('Fast', 90, 180), _word('stead', 210), _word('fast', 234)])
        marks = expression.vector(words, _STAVES)
        self.assertEqual([m['mark'] for m in marks], ['fast', 'slow'])
        for text in ('Jubilantly - twice as fast', 'Meditatively - moderate tempo', 'Slowly (in 4)', 'Slowly, solemnly, with great reverence',
                     'Not too fast; smoothly!', 'Quicker, in unison', 'Very gently!',
                     'May be sung slightly faster', '(Sung slowly to cover the procession)',
                     'Very slowly, continuously flowing', 'Not too fast (beat quarters)'):
            words = [_word(t, 25 + i * 25) for i, t in enumerate(text.split())]
            mark, = expression.vector(words, _STAVES)
            self.assertEqual(mark['text'], text)

    def test_scanned_verse_tempo_starts_on_the_first_note(self):
        staves = [dict(x0=20, x1=500, rows=[100, 110, 120, 130, 140])]
        for title in ('Verse 2 -', 'Verse 3', 'Stichos 1', 'Stichos'):
            words = [_word(t, 75 + i * 25) for i, t in enumerate(title.split())]
            words.extend([_word('Fast', 150), _word('Slow', 330)])
            start, change = expression.vector(words, staves)
            self.assertEqual((start['mark'], start['target_x'], start['x']), ('fast', 20, 160))
            self.assertEqual((change['mark'], change['target_x']), ('slow', 340))
        later, = expression.vector([_word('Verse', 210), _word('1', 235), _word('Fast', 260)], staves)
        self.assertEqual(later['target_x'], 270)
        distant, = expression.vector([_word('Verse', 50), _word('1', 75), _word('Slow', 330)], staves)
        self.assertEqual(distant['target_x'], 340)

    def test_scanned_tempo_after_a_tone_heading(self):
        staves = [dict(x0=20, x1=500, rows=[100, 110, 120, 130, 140])]
        for title in ('Tone 1 -', 'Glory, Both now Tone 6', 'Idiomelon 4 - Tone 2 -'):
            words = [_word(t, 75 + i * 25) for i, t in enumerate(title.split())]
            x = 75 + 25 * len(words)
            change, = expression.vector(words + [_word('Slow', x)], staves)
            self.assertEqual((change['mark'], change['target_x'], change['x']), ('slow', 20, x + 10))
        remote, = expression.vector([_word('Tone', 45), _word('6', 70), _word('Slow', 350)], staves)
        self.assertEqual(remote['target_x'], 360)

    def test_tempo_after_tone_and_before_metronome(self):
        words = [_word(t, 25 + i * 25) for i, t in enumerate(('Tone', '6', '-', 'Slow'))]
        mark, = expression.vector(words, _STAVES)
        self.assertEqual(mark['text'], 'Slow')
        words = [_word(t, 25 + i * 25) for i, t in enumerate('Broad and majestic no faster than 60'.split())]
        mark, = expression.vector(words, _STAVES)
        self.assertEqual(mark['text'], 'Broad and majestic')
        mark, = expression.vector([_word('Glory-Slow', 30, width=50)], _STAVES)
        self.assertEqual((mark['text'], mark['x']), ('Slow', 70))
        words = [_word(t, 20 + 25 * i) for i, t in enumerate('Sweetly, not too fast (Soprano solo)'.split())]
        mark, = expression.vector(words, _STAVES)
        self.assertEqual(mark['text'], 'Sweetly, not too fast')

    def test_tempo_qualifiers(self):
        for text, kind in [('Quickly, with no ritard', 'quickly-with-no-ritard'),
                           ('Allegretto; gently and not too fast', 'allegretto-gently-and-not-too-fast'),
                           ('(Joyous!)', 'joyous'), ('Joyfully (in one)', 'joyfully'),
                           ('Brisk, rhythmic!', 'brisk-rhythmic'), ('Simply, joyously', 'simply-joyously'),
                           ('Maestoso & slowly', 'maestoso-slowly'),
                           ('[Quietly, but with intensity.]', 'quietly-but-with-intensity'),
                           ('3 times (Final time more majestic)', 'repeat'),
                           ('Repeat 4 times, quickly, when singing 40 responses.', 'repeat')]:
            words = [_word(t, 25 + i * 25) for i, t in enumerate(text.split())]
            mark, = expression.vector(words, _STAVES)
            self.assertEqual((mark['mark'], mark['text']), (kind, text))
        words = [_word(t, x) for t, x in zip(('Not', 'too', 'fast', '(beat', 'quarters)'), (20, 45, 70, 110, 135))]
        mark, = expression.vector(words, _STAVES)
        self.assertEqual(mark['text'], 'Not too fast (beat quarters)')
        text = '( May be sung somewhat faster )'
        words = [_word(t, 20 + i * 25) for i, t in enumerate(text.split())]
        mark, = expression.vector(words, _STAVES)
        self.assertEqual(mark['text'], text)

    def test_lyric_above_the_next_staff(self):
        words = [_word('fast', 50), _word('-', 111), _word('ing.', 170)]
        self.assertEqual(expression.vector(words, _STAVES), [])
        words = [_word(t, 20 + i * 25) for i, t in enumerate(('Glory,', 'Slow,', 'Tone', '8'))]
        mark, = expression.vector(words, _STAVES)
        self.assertEqual(mark['mark'], 'slow')
        words = [_word(t, x) for t, x in zip(('we', 'sing', 'today', 'with', 'joy'), (0, 75, 150, 225, 250))]
        self.assertEqual(expression.vector(words, _STAVES), [])
        mark, = expression.vector([_word('Un.', 75), _word('quicker', 100)], _STAVES)
        self.assertEqual(mark['mark'], 'quicker')

    def test_section_header_above_the_printed_tempo(self):
        for y, count in ((20, 1), (70, 2)):
            header = [dict(_word(t, 80 + 25 * i, y), fontname='Times,Bold')
                      for i, t in enumerate(('Glory', '&', 'Now', '-', 'Slow'))]
            marks = expression.vector([*header, _word('Slow', 40, 90)], _STAVES)
            self.assertEqual(len(marks), count)
            self.assertEqual(marks[-1]['x'], 50)

    def test_tempo_and_credit_on_the_same_baseline(self):
        words = [_word('Joyfully.', 50, width=52), _word('88', 120),
                 _word('Adapted', 320), _word('by', 345), _word('the', 370), _word('choir', 395)]
        self.assertEqual(expression.vector(words, _STAVES), [])
        beat = dict(mark='metronome', target_x=50, y=76, box=[106, 69, 140, 83])
        remaining = expression.without_markings(words, [beat])
        tempo, = expression.vector(remaining, _STAVES)
        self.assertEqual(tempo['text'], 'Joyfully.')
        self.assertEqual(expression.without_markings(remaining, [tempo]), words[2:])

    def test_tempo_beside_a_name_in_a_credit(self):
        words = [_word('Joyfully', 25, width=45), _word('Rev.', 380), _word('John', 406), _word('Smith', 432)]
        tempo, = expression.vector(words, _STAVES)
        self.assertEqual((tempo['text'], tempo['target_x']), ('Joyfully', _STAVES[0]['x0']))
        self.assertEqual(expression.without_markings(words, [tempo]), words[1:])
        words[0] = _word('Slow', 130)
        words[1] = _word('by', 380)
        tempo, = expression.vector(words, _STAVES)
        self.assertEqual((tempo['text'], tempo['x']), ('Slow', 140))
        words[1:] = [_word('sing', 380), _word('to', 406), _word('God', 432)]
        self.assertEqual(expression.vector(words, _STAVES), [])

    def test_tempo_before_a_quoted_incipit(self):
        words = [_word('Slow', 35), _word('"Have', 90), _word('mercy', 115),
                 _word('on', 140), _word('me..."', 165)]
        tempo, = expression.vector(words, _STAVES)
        self.assertEqual((tempo['mark'], tempo['x']), ('slow', 45))
        self.assertEqual(expression.without_markings(words, [tempo]), words[1:])
        words[1]['text'] = 'Have'
        self.assertEqual(expression.vector(words, _STAVES), [])

    def test_repeat_with_dynamic_beyond_the_barline(self):
        words = [_word('Repeat', 525, width=45), _word('the', 574), _word('last', 598), _word('verse,', 622)]
        marks = expression.vector(words, _STAVES)
        self.assertEqual(expression.without_markings(words, marks), [])
        levels = [dict(mark='mf', x=654, y=76)]
        dynamics.link_repeats(levels, marks)
        bars = {0: [dict(notes=[dict(x=420, voice=1, onset=0, length=4),
                                dict(x=460, voice=2, onset=1, length=2)])]}
        repeat, = markings.attach(_STAVES, bars, marks)
        level, = dynamics.attach(_STAVES, bars, levels)
        self.assertEqual(repeat['text'], 'Repeat the last verse,')
        for item in (repeat, level):
            self.assertEqual((item['onset'], item['voice'], item['placement']), (4, 1, 'above'))
        self.assertEqual(expression.vector([_word('repeat', 100)], _STAVES), [])
        self.assertEqual(expression.vector([_word('we', 502), *words], _STAVES), [])

    def test_repeat_above_a_section(self):
        words = [_word('repeat', 125), _word('as', 150), _word('needed', 175)]
        mark, = expression.vector(words, _STAVES)
        bars = {0: [dict(notes=[dict(x=136, onset=0, length=2), dict(x=270, onset=2, length=2)])]}
        repeat, = markings.attach(_STAVES, bars, [mark])
        self.assertEqual((repeat['bar'], repeat['onset']), (0, 0))

    def test_repeat_of_the_preceding_system(self):
        staves = _STAVES + [dict(x0=20, x1=500, lines=[240, 250, 260, 270, 280])]
        words = [_word('Repeat', 55, 210), _word('the', 80, 210), _word('hymn', 105, 210),
                 _word('above:', 130, 210), _word('Alleluia', 155, 210), _word('.', 180, 210)]
        mark, = expression.vector(words, staves)
        self.assertEqual(mark['text'], 'Repeat the hymn above: Alleluia.')
        self.assertEqual((mark['staff'], mark['target_x']), (0, 500))

    def test_repeat_of_an_earlier_sticheron_between_two_verses(self):
        staves = _STAVES + [dict(x0=20, x1=500, lines=[500, 510, 520, 530, 540])]
        for ordinal in ('first', 'second', 'third', 'fourth'):
            text = f'(Repeat {ordinal} Sticheron: "Thy grace hath risen, O Lord . . . ")'
            words = [_word(t, 25 + i * 25, 360) for i, t in enumerate(text.split())]
            mark, = expression.vector(words, staves)
            self.assertEqual(mark['text'], f'(Repeat {ordinal} Sticheron: “Thy grace hath risen, O Lord...”)')
            self.assertEqual((mark['staff'], mark['target_x']), (0, 500))

    def test_quoted_repeat_below_a_block_of_verses(self):
        staves = _STAVES + [dict(x0=20, x1=500, lines=[230, 240, 250, 260, 270])]
        for adjective in ('previous', 'preceding'):
            text = f'(Repeat the {adjective} sticheron, “We sing,” and then continue with the following.)'
            words = [_word(t, 45 + i * 25, 490) for i, t in enumerate(text.split())]
            mark, = expression.vector(words, staves)
            self.assertEqual((mark['text'], mark['staff'], mark['target_x']), (text, 1, 500))
            self.assertEqual(dynamics._staff(staves, mark), (1, 'below', 10))

    def test_centered_repeat_and_inline_repeat(self):
        staves = _STAVES + [dict(x0=20, x1=500, lines=[280, 290, 300, 310, 320])]
        for x, y, staff, target in [(210, 220, 0, 500), (210, 260, 1, 220), (40, 220, 1, 50)]:
            words = [_word(t, x + i * 25, y) for i, t in enumerate(('Repeat', '"Sing', 'now"'))]
            mark, = expression.vector(words, staves)
            self.assertEqual((mark['staff'], mark['target_x']), (staff, target))

    def test_sung_count_before_and_after_the_section(self):
        staves = [dict(_STAVES[0], repeat_edges=[(140, 'repeat_forward'), (370, 'repeat_backward')])]
        bars = [dict(notes=[dict(x=x, onset=0, length=2)]) for x in (130, 170, 350, 380)]
        words = [_word(t, 130 + i * 25) for i, t in enumerate('Sing 3 times'.split())]
        words += [_word('3', 340), _word('times', 365)]
        records = markings.attach(staves, {0: bars}, expression.vector(words, staves))
        self.assertEqual([(r['text'], r['bar'], r['onset']) for r in records],
                         [('Sing 3 times', 1, 0), ('3 times', 2, 2)])
        for text in ('Sung 3 times', '(sung 3 times)', 'Sing first part 3 times'):
            words = [_word(t, 20 + 25 * i) for i, t in enumerate(('Tone 1, ' + text).split())]
            mark, = expression.vector(words, staves)
            self.assertEqual(mark['text'], text)
        prose = [_word(t, 20 + 25 * i) for i, t in enumerate('We sing 3 times'.split())]
        self.assertEqual(expression.vector(prose, staves), [])
        credit = [_word(t, 20 + 25 * i) for i, t in enumerate('Troparion - sing 3 times'.split())]
        credit.append(_word('Traditional', 405))
        self.assertEqual(expression.vector(credit, staves)[0]['text'], 'sing 3 times')
        number = dict(_word('128', 43), fontname='Times-Italic')
        self.assertEqual(expression.vector([number, *credit[2:-1]], staves)[0]['text'], 'sing 3 times')

    def test_tempo_after_a_sung_count(self):
        words = [_word(t, 20 + i * 25) for i, t in enumerate('SING THREE TIMES (Quickly)'.split())]
        count, tempo = expression.vector(words, _STAVES)
        self.assertEqual((count['mark'], count['text']), ('repeat', 'SING THREE TIMES'))
        self.assertEqual((tempo['mark'], tempo['text']), ('quickly', '(Quickly)'))
        self.assertEqual(tempo['target_x'], count['target_x'])
        self.assertEqual(expression.without_markings(words, [count, tempo]), [])
        words = [_word(t, 20 + i * 25) for i, t in enumerate('Tone 4: Sing three times'.split())]
        count, = expression.vector(words, _STAVES)
        self.assertEqual(count['target_x'], 20)
        self.assertIsNone(expression.normalize('three times'))

    def test_count_under_a_heading_beside_a_short_system(self):
        staves = [dict(x0=20, x1=280, system=0, number=0, lines=[100, 110, 120, 130, 140]),
                  dict(x0=20, x1=280, system=0, number=1, lines=[230, 240, 250, 260, 270]),
                  dict(x0=20, x1=540, system=1, number=0, lines=[330, 340, 350, 360, 370])]
        count = [_word('(three', 310, 200, 40), _word('times)', 354, 200, 40)]
        heading = [_word('Next', 310, 182, 35), _word('Hymn', 350, 182, 40)]
        lyrics = [_word('end.', 185, 191)]
        cue, = expression.vector(heading + lyrics + count, staves)
        self.assertEqual((cue['text'], cue['staff'], cue['target_x']), ('(three times)', 2, 20))
        notes = [dict(x=95, onset=0, voice=1, length=2)]
        result, = markings.attach(staves, {2: [dict(notes=notes)]}, [cue])
        self.assertEqual((result['placement'], result['onset']), ('above', 0))
        previous, = expression.vector(count, staves)
        self.assertEqual((previous['staff'], previous['target_x']), (1, 280))
        heading[-1]['text'] = 'page'
        self.assertEqual(expression.vector(heading + count, staves), [previous])

    def test_labels_for_the_first_and_final_passes_in_the_left_margin(self):
        first = [_word('first', 25, 112), _word('three', 50, 112), _word('times', 39, 128)]
        final = [_word('final', 25, 256), _word('time', 50, 256)]
        staves = [dict(x0=80, x1=500, lines=[y + j * 10 for j in range(5)]) for y in (100, 236)]
        marks = expression.vector(first + final, staves)
        self.assertEqual([(m['staff'], m['text'], m['target_x']) for m in marks],
                         [(0, 'first three times', 80), (1, 'final time', 80)])
        self.assertEqual(expression.without_markings(first + final, marks), [])
        for mark in marks:
            self.assertEqual(expression.normalize(mark['text'], direction=True), 'repeat')
        self.assertIsNone(expression.normalize('first three times'))
        self.assertEqual(expression.normalize('final time'), 'repeat')
        self.assertEqual(expression.vector(first[:2], staves), [])
        self.assertEqual(expression.vector([_word('final', 125, 256), _word('time', 150, 256)], staves), [])
        self.assertEqual(expression.vector(final + [_word('only', 72, 256)], staves), [])

    def test_two_line_counts_beside_a_final_bar(self):
        for lines in [('(Repeat the', 'previous hymn)'), ('(Twice, without a', 'verse in between.)'),
                      ('Sing', 'twice'), ('(Repeat the same', 'idiomelon,"Title.")')]:
            words = [_word(token, 510 + index * 24, 112 + row * 16)
                     for row, line in enumerate(lines) for index, token in enumerate(line.split())]
            count, = expression.vector(words, _STAVES)
            self.assertEqual((count['text'], count['staff'], count['target_x']), (' '.join(lines), 0, 500))
            self.assertTrue(count['after_note'])
            self.assertEqual(expression.normalize(count['text'], direction=True), 'repeat')
            self.assertEqual(expression.without_markings(words, [count]), [])
            inside = [dict(w, x0=w['x0'] - 250, x1=w['x1'] - 250) for w in words]
            self.assertEqual(expression.vector(inside, _STAVES), [])

    def test_count_in_italics_at_a_repeat_or_after_the_last_chord(self):
        staff = dict(_STAVES[0], repeat_edges=[(90, 'repeat_forward'), (495, 'repeat_backward')])
        opening = dict(_word('twice', 108), fontname='Serif-Italic')
        end = dict(_word('TWICE.', 469, 159, 34), fontname='Sans-Oblique')
        before, after = expression.vector([opening, end], [staff])
        self.assertEqual((before['target_x'], before['before_note']), (90, True))
        self.assertEqual((after['target_x'], after['after_note']), (500, True))
        for item in (before, after):
            self.assertEqual(expression.normalize(item['text'], direction=True), 'repeat')
        self.assertIsNone(expression.normalize('twice'))
        self.assertEqual(expression.vector([opening], _STAVES), [])
        self.assertEqual(expression.vector([dict(end, x0=302, x1=336)], [staff]), [])
        self.assertEqual(expression.vector([opening, _word('today', 135)], [staff]), [])

    def test_conditions_on_a_repeat_heading(self):
        heading = 'Three times (within the service)'
        cue = '* Repeat v. 4 while the choir enters'
        last = '(Last time, for “the response”, if only the short form is sung)'
        for text, x, target in [(heading, 47, 20), (cue, 41, 20), (last, 259, 230)]:
            words = [_word(t, x + i * 12, width=10) for i, t in enumerate(text.split())]
            staff = dict(_STAVES[0], repeat_edges=[(230, 'repeat_backward')])
            count, = expression.vector(words, [staff])
            self.assertEqual((count['mark'], count['target_x'], count['text']), ('repeat', target, text))
            self.assertEqual(expression.normalize(count['text'], direction=True), 'repeat')
            self.assertEqual(expression.without_markings(words, [count]), [])
            if text == last:
                self.assertEqual(expression.vector(words, _STAVES), [])
                self.assertEqual(expression.vector([_word('5', 24)] + words, [staff]), [count])
            low = [dict(w, top=156, bottom=170) for w in words]
            self.assertEqual(expression.vector(low, [staff]), [])

    def test_destination_at_the_end_of_numbered_verses(self):
        verse = [_word(t, 39 + 29 * j, 502) for j, t in enumerate(['V.', '4:', 'Words'])]
        # A page can close the quoted title without closing the parenthesis.
        for text in ['(Then continue with "Next hymn . . . ."', '(Then continue with “Next hymn ...”)']:
            line = [_word(t, 74 + 30 * j, 519) for j, t in enumerate(text.split())]
            cue, = expression.vector(verse + line, _STAVES)
            self.assertEqual(dynamics._staff(_STAVES, cue), (0, 'below', 10))
            self.assertIsNone(dynamics._staff(_STAVES, dict(cue, y=600)))
            self.assertEqual((cue['mark'], cue['text'], cue['target_x']), ('proceed', text, 500))
            self.assertEqual(expression.normalize(text, direction=True), 'proceed')
            self.assertEqual(expression.without_markings(verse + line, [cue]), verse)
            self.assertFalse(expression.vector(line, _STAVES))
            self.assertFalse(expression.vector(verse + line[:-1], _STAVES))
        self.assertIsNone(expression.normalize('(Then continue with "Start', direction=True))

    def test_singer_for_a_third_pass_after_a_repeat_bar(self):
        staff = dict(_STAVES[0], repeat_edges=[(495, 'repeat_backward')])
        count = _word('(TWICE)', 428, 165, 60)
        heading = [_word(t, 20 + 41 * i, 214, 38) for i, t in enumerate(['THIRD', 'TIME', '(Clergy):'])]
        lyrics = [_word('Some', 158, 214), _word('words', 180, 214)]
        words = [count] + heading + lyrics
        first, last = expression.vector(words, [staff])
        self.assertEqual([first['text'], last['text']], ['(TWICE)', 'THIRD TIME (Clergy):'])
        self.assertEqual((last['mark'], last['staff'], last['target_x']), ('repeat', 0, 500))
        self.assertEqual(expression.without_markings(words, [first, last]), lyrics)
        self.assertEqual(expression.normalize(last['text'], direction=True), 'repeat')
        self.assertFalse(expression.vector(heading + lyrics, _STAVES))
        self.assertIsNone(expression.normalize('THIRD TIME (Title):', direction=True))

    def test_repeat_then_continue_after_the_previous_staff(self):
        staves = [_STAVES[0], dict(_STAVES[0], lines=[320, 330, 340, 350, 360])]
        for text in ('Repeat the first Idiomelon on page 6, then continue with the following.',
                     'Repeat the previous Sticheron, and then continue with the Glory/Both now.',
                     'Now repeat Prosomia 4, and then continue with the "Next part"'):
            words = [_word(t, 100 + 23 * j, 261) for j, t in enumerate(text.split())]
            cue, = expression.vector(words, staves)
            self.assertEqual((cue['mark'], cue['text']), ('repeat', text))
            self.assertEqual((cue['staff'], cue['target_x']), (0, 500))
            self.assertTrue(cue['after_note'])
            self.assertEqual(expression.normalize(text, direction=True), 'repeat')
            self.assertEqual(expression.without_markings(words, [cue]), [])
            self.assertFalse(expression.vector(words, staves[1:]))
            short, = expression.vector(words, [dict(staves[0], x1=166)])
            self.assertEqual(short['target_x'], 166)
            self.assertFalse(expression.vector(words, [dict(staves[0], x1=86)]))
        self.assertIsNone(expression.normalize('Repeat the previous hymn, and then continue with the', direction=True))

    def test_pass_number_after_the_ending_title(self):
        for number in ['first', 'second', 'third']:
            words = [_word(t, 134 + 33 * i, width=30) for i, t in
                     enumerate(['(For', 'the', 'ending-' + number, 'time)'])]
            unison = _word('Un.', 105)
            mark, = expression.vector([unison] + words, _STAVES)
            self.assertEqual((mark['mark'], mark['text']), ('repeat', f'(For the ending-{number} time)'))
            self.assertEqual((mark['staff'], mark['target_x']), (0, 20))
            self.assertTrue(expression.ending_label(mark['text']))
            self.assertEqual(expression.without_markings([unison] + words, [mark]), [unison])
        self.assertIsNone(expression.normalize('(For the ending-another time)'))

    def test_count_after_a_heading_or_loose_parenthesis(self):
        staff = dict(_STAVES[0], repeat_edges=[(64, 'repeat_forward'), (243, 'repeat_forward')])
        song = [_word('Sing', 139), _word('twice', 163)]
        heading = _word('Prokeimenon,', 57, width=76)
        count, = expression.vector([heading] + song, [staff])
        self.assertEqual((count['text'], count['target_x']), ('Sing twice', 64))
        self.assertEqual(expression.without_markings([heading] + song, [count]), [heading])
        self.assertFalse(expression.vector([dict(heading, text='We')] + song, [staff]))
        separate = [_word('(', 254, width=4), _word('Sing', 262), _word('twice)', 286)]
        middle, = expression.vector(separate, [staff])
        self.assertEqual((middle['text'], middle['target_x']), ('( Sing twice)', 243))
        self.assertTrue(middle['before_note'])
        self.assertFalse(expression.vector(separate[:-1], [staff]))

    def test_sing_twice_then_repeat_after_a_quoted_title(self):
        staff = dict(_STAVES[0], repeat_edges=[(60, 'repeat_forward'), (497, 'repeat_backward')])
        heading = 'Sing twice, then "First" and repeat again; then "Second"'
        words = [_word(w, 65 + i * 23) for i, w in enumerate(heading.split())]
        credit = _word('Traditional', 448)
        cue, = expression.vector(words + [credit], [staff])
        self.assertEqual((cue['mark'], cue['text'], cue['target_x']), ('repeat', heading, 60))
        self.assertEqual(expression.without_markings(words + [credit], [cue]), [credit])
        self.assertEqual(expression.normalize(heading, direction=True), 'repeat')
        self.assertFalse(expression.vector(words, _STAVES))
        self.assertFalse(expression.vector(words[:-1], [staff]))

    def test_sung_sequence_ends_at_the_repeat_before_the_next_staff(self):
        staves = [dict(_STAVES[0], repeat_edges=[(497, 'repeat_backward')]),
                  dict(_STAVES[0], lines=[250, 260, 270, 280, 290])]
        first = 'Sing twice, then “First”, and sing a third time; then “Second”,'
        tail = 'and continue with “Next title ...”'
        words = [_word(w, 80 + i * 24, y) for line, y in [(first, 192), (tail, 208)]
                 for i, w in enumerate(line.split())]
        cue, = expression.vector(words, staves)
        self.assertEqual((cue['mark'], cue['text']), ('repeat', first + ' ' + tail))
        self.assertEqual((cue['staff'], cue['target_x']), (0, 500))
        self.assertEqual(expression.normalize(cue['text'], direction=True), 'repeat')
        self.assertEqual(expression.without_markings(words, [cue]), [])
        self.assertFalse(expression.vector(words[:len(first.split())], staves))
        self.assertIsNone(expression.normalize(first + ' and continue with', direction=True))

    def test_repeat_a_named_section_before_the_following_system(self):
        staves = [_STAVES[0], dict(_STAVES[0], lines=[232, 242, 252, 262, 272])]
        for text in ['Repeat Prosomion 2: "Title..."', '(Repeat Sticheron Three: "Title . . . ")']:
            row = [_word(t, 118 + 30 * j, 186) for j, t in enumerate(text.split())]
            cue, = expression.vector(row, staves)
            self.assertEqual((cue['staff'], cue['target_x'], cue['text']), (0, 500, text))
            self.assertTrue(cue['after_note'])
            self.assertEqual(expression.normalize(text, direction=True), 'repeat')
            self.assertEqual(expression.without_markings(row, [cue]), [])
            self.assertFalse(expression.vector(row, staves[1:]))

    def test_closing_title_and_two_line_instruction(self):
        title = [_word('Repeat', 32, 236), _word('"Title..."', 59, 236)]
        first = '(Repeat the hymn after chanting each of the following verses,'
        last = 'and conclude with the response below.)'
        rows = [_word(t, x + i * 23, y) for line, x, y in [(first, 63, 210), (last, 91, 226)]
                for i, t in enumerate(line.split())]
        for words, text in [(title, 'Repeat "Title..."'), (rows, first + ' ' + last)]:
            cue, = expression.vector(words, _STAVES)
            self.assertEqual((cue['staff'], cue['target_x'], cue['text']), (0, 500, text))
            self.assertTrue(cue['after_note'])
            self.assertEqual(expression.normalize(text, direction=True), 'repeat')
            self.assertEqual(expression.without_markings(words, [cue]), [])

    def test_written_repeat_count_at_a_margin_or_repeat_bar(self):
        for text, x, target in [('*Three times', -15, 20), ('(three times)', 510, 500),
                                ('Three times', 202, 195), ('Three times', 390, 500)]:
            with self.subTest(text=text):
                staff = dict(_STAVES[0], repeat_edges=[(195, 'repeat_forward'), (485, 'repeat_backward')])
                words = [dict(_word(t, x + 24 * i), fontname='Times-Italic') for i, t in enumerate(text.split())]
                count, = expression.vector(words, [staff])
                self.assertEqual((count['mark'], count['text'], count['target_x']), ('repeat', text, target))
        self.assertIsNone(expression.normalize('three times'))
        self.assertEqual(expression.normalize('Three times', direction=True), 'repeat')
        self.assertEqual(expression.vector([_word('three', 40), _word('times', 65)], _STAVES), [])
        line = [dict(_word(t, 40 + 22 * i), fontname='Times-Italic')
                for i, t in enumerate('After three times the choir enters'.split())]
        self.assertEqual(expression.vector(line, _STAVES), [])

    def test_sung_count_after_a_segno_or_a_heading(self):
        words = [_word(t, 195 + 25 * i) for i, t in enumerate('Sing 3 times'.split())]
        staff = dict(_STAVES[0], repeat_edges=[(115, 'repeat_forward')])
        bars = [dict(notes=[dict(x=105, onset=0, length=2)]),
                dict(notes=[dict(x=140, onset=0, length=1), dict(x=200, onset=1, length=2)])]
        mark, = markings.attach([staff], {0: bars}, expression.vector(words, [staff]))
        self.assertEqual((mark['bar'], mark['onset']), (1, 0))
        count, = expression.vector([_word('Troparion', 30), _word('-', 165), *words], _STAVES)
        self.assertEqual(count['target_x'], 20)

    def test_counts_outside_the_staff_and_above_two_endings(self):
        words = [dict(_word(t, x), fontname='Times-Italic') for t, x in
                 [('Twice', 130), ('Third', 240), ('time', 265)]]
        self.assertEqual(expression.vector(words[:1], _STAVES), [])
        self.assertEqual([m['text'] for m in expression.vector(words, _STAVES)], ['Twice', 'Third time'])
        mark, = expression.vector([_word('(x3)', -15, 122)], _STAVES)
        self.assertEqual(mark['target_x'], 20)

    def test_third_pass_above_a_new_staff(self):
        from bench.audit_markings import check_exports

        staves = [dict(_STAVES[0]), dict(_STAVES[0], lines=[220, 230, 240, 250, 260])]
        for text in ('Third time', 'Third Time', 'Third time:', 'Third Time:', '(Third Time:', '(Third time)',
                     'Sing Third Time', 'Sing the Third TIme', '3rd time only', 'Third time with final ending'):
            words = [_word(t, 90 + 25 * i, 176) for i, t in enumerate(text.split())]
            mark, = expression.vector(words, staves)
            self.assertEqual((mark['text'], mark['staff'], mark['target_x']), (text, 1, 20))
            self.assertEqual(expression.without_markings(words, [mark]), [])
            note = dict(x=60, midi=60, onset=0, length=1, voice=1, step='C', alter=0, octave=4)
            bars = [dict(notes=[note, dict(note, x=100, onset=1)], key=0, clef='G')]
            event, = markings.attach(staves, {1: bars}, [mark])
            self.assertEqual((event['bar'], event['onset'], event['placement']), (0, 0, 'above'))
            self.assertEqual(check_exports([bars], {}), {})

    def test_third_pass_over_a_later_measure(self):
        words = [_word('Third', 270), _word('time', 295)]
        mark, = expression.vector(words, _STAVES)
        self.assertEqual(mark['target_x'], 280)
        bars = [dict(notes=[dict(x=212, onset=0, length=2)]),
                dict(notes=[dict(x=312, onset=1, length=1)], rests=[dict(x=275, onset=0, length=1)])]
        event, = markings.attach(_STAVES, {0: bars}, [mark])
        self.assertEqual((event['bar'], event['onset']), (1, 0))

    def test_third_pass_in_prose_and_lyrics(self):
        for text in ('A third time', 'third time we sing', 'Third time: read the text', 'Third mode'):
            words = [_word(t, 40 + 24 * i) for i, t in enumerate(text.split())]
            self.assertEqual(expression.vector(words, _STAVES), [])
        self.assertEqual(expression.vector([_word('Third', 50, 165), _word('time', 74, 165)], _STAVES), [])

    def test_sung_count_over_the_last_whole_note(self):
        from bench.audit_markings import check_exports

        note = dict(x=437, midi=60, onset=0, length=4, voice=1, step='C', alter=0, octave=4)
        for left, onset in [(410, 0), (492, 4)]:
            words = [_word('Sung', left, width=30), _word('twice', left + 35, width=40)]
            bars = [dict(notes=[note.copy()], rests=[], key=0, clef='G')]
            direction, = expression.vector(words, _STAVES)
            repeat, = markings.attach(_STAVES, {0: bars}, [direction])
            self.assertEqual((repeat['text'], repeat['onset']), ('Sung twice', onset))
            self.assertEqual(check_exports([bars], {}), {})

    def test_numeric_repeat_at_the_last_barline(self):
        from bench.audit_markings import check_exports
        for text in ('2x', '3X', '(x3)', '×4', '2 ×', 'x 5'):
            with self.subTest(text=text):
                words = [_word(t, 440 + 13 * i, width=10) for i, t in enumerate(text.split())]
                mark, = expression.vector(words, _STAVES)
                note = dict(x=400, midi=60, onset=0, length=4, voice=1, step='C', alter=0, octave=4)
                bars = [dict(notes=[note], rests=[], key=0, clef='G')]
                repeat, = markings.attach(_STAVES, {0: bars}, [mark])
                self.assertEqual((repeat['text'], repeat['onset']), (text, 4))
                self.assertEqual(check_exports([bars], {}), {})

    def test_numeric_repeat_inside_the_system(self):
        bars = [dict(notes=[dict(x=120, onset=1, length=3)]), dict(notes=[dict(x=185, onset=0, length=1)])]
        marks = expression.vector([_word('x5', 160)], _STAVES)
        repeat, = markings.attach(_STAVES, {0: bars}, marks)
        self.assertEqual((repeat['bar'], repeat['onset']), (0, 4))
        staves = [dict(_STAVES[0], repeat_edges=[(161, 'repeat_backward'), (176, 'repeat_forward')])]
        mark, = expression.vector([_word('3x', 160)], staves)
        self.assertEqual((mark['target_x'], mark['after_note']), (161, True))
        for text in ('3', 'x', 'x0', '0x', '2x4', '3x)', '(x5', 'heart. (3x)', 'mercy 3x at the end'):
            words = [_word(t, 80 + 25 * i) for i, t in enumerate(text.split())]
            self.assertEqual(expression.vector(words, _STAVES), [], text)

    def test_repeat_count_at_a_barline(self):
        for text in ('TWICE', 'TWICE:', '(twice)', '(Thrice)'):
            words = [_word('God.', 460), _word(text, 485)]
            mark, = expression.vector(words, _STAVES)
            self.assertEqual((mark['text'], mark['target_x']), (text, 500))
        self.assertEqual(expression.vector([_word('twice', 470)], _STAVES), [])
        self.assertEqual(expression.vector([_word('THRICE', 120), _word('-', 158)], _STAVES), [])
        self.assertEqual(expression.vector([_word('Thrice', 120), _word('holy', 145)], _STAVES), [])
        words = [_word('A', 440), _word('(Twice)', 465)]
        mark, = expression.vector(words, _STAVES)
        self.assertEqual(expression.without_markings(words, [mark]), words[:1])
        words = [_word(t, 425 + i * 25) for i, t in enumerate(('(', 'Twice', ')'))]
        mark, = expression.vector(words, _STAVES)
        self.assertEqual(mark['text'], '(Twice)')
        words = [_word('Twice:', 160), _word('Third', 185), _word('time:', 210)]
        mark, = expression.vector(words, _STAVES)
        bars = {0: [dict(notes=[dict(x=140, onset=1, length=2)]), dict(notes=[dict(x=185, onset=0, length=1)])]}
        count, = markings.attach(_STAVES, bars, [mark])
        self.assertEqual((count['text'], count['bar'], count['onset']), ('Twice:', 0, 3))
        words = [_word('(twice)', 40), _word('F', 65), _word('C', 160)]
        count, = markings.attach(_STAVES, bars, expression.vector(words, _STAVES))
        self.assertEqual((count['bar'], count['onset']), (0, 1))

    def test_attacca_at_the_end_of_a_movement(self):
        from bench.audit_markings import check_exports

        for numeral in ('II', '11', 'IV'):
            words = [_word(t, 425 + i * 25) for i, t in enumerate(('attacca', 'Mvt.', numeral))]
            mark, = expression.vector(words, _STAVES)
            notes = [dict(x=125, onset=0, voice=1, length=2, step='G', alter=0, octave=4, midi=67),
                     dict(x=445, onset=2, voice=1, length=2, step='A', alter=0, octave=4, midi=69)]
            bars = {0: [dict(notes=notes, key=0, clef='G')]}
            event, = markings.attach(_STAVES, bars, [mark])
            self.assertEqual((event['text'], event['onset']), ('attacca Mvt. ' + numeral, 4))
            self.assertEqual(check_exports([bars[0]], {}), {})

    def test_roman_numeral_serifs(self):
        ink = np.zeros((34, 34), np.uint8)
        for x in (4, 20):
            ink[2:32, x + 4:x + 8] = 1
            ink[30:32, x:x + 12] = 1
        number = _word('11', 0, width=34)
        number.update(top=0, bottom=34)
        expression._movement_number(ink, number)
        self.assertEqual(number['text'], '11')
        ink[2:4] = ink[30:32]
        expression._movement_number(ink, number)
        self.assertEqual(number['text'], 'II')

    def test_counted_repeat(self):
        words = [_word(t, 350 + i * 25) for i, t in enumerate(('(', 'Repeat', '3', 'times', ')'))]
        mark, = expression.vector(words, _STAVES)
        self.assertEqual(mark['text'], '(Repeat 3 times)')
        self.assertEqual(expression.without_markings(words, [mark]), [])
        self.assertEqual(expression.normalize('Repeat two more times'), 'repeat')
        self.assertEqual(expression.normalize('[Repeat the hymn with the refrain but the following ending]'), 'repeat')
        short, = expression.vector([_word('(Repeat)', 440)], _STAVES)
        self.assertEqual(short['target_x'], 500)

    def test_repeat_after_a_verse_before_the_alternate_ending(self):
        staves = _STAVES + [dict(x0=20, x1=400, lines=[300, 310, 320, 330, 340])]
        words = [_word(t, 270 + i * 25, 247) for i, t in enumerate(('now', '...', '(and', 'repeat)'))]
        mark, = expression.vector(words, staves)
        self.assertEqual((mark['text'], mark['staff'], mark['target_x']), ('(and repeat)', 0, 500))
        self.assertEqual(expression.without_markings(words, [mark]), words[:2])
        bars = {0: [dict(notes=[dict(x=385, onset=4, voice=1, length=3)])]}
        event, = markings.attach(staves, bars, [mark])
        self.assertEqual((event['mark'], event['placement'], event['onset']), ('repeat', 'below', 7))
        self.assertEqual(expression.vector(words[-2:], staves[1:]), [])

    def test_numbered_repeat_between_verses(self):
        label = dict(mark='repeat', staff=0, x=160, y=420, target_x=500, text='Repeat verse 1')
        self.assertIsNone(dynamics._staff(_STAVES, label))
        self.assertEqual(dynamics._staff(_STAVES, dict(label, section_repeat=True)), (0, 'below', 10))
        for y, target in [(420, 500), (-180, 20)]:
            words = [_word(w, 20 + 25 * i, y) for i, w in enumerate(('(repeat', 'verse', '1,', 'ʺLordʺ', ')'))]
            mark, = expression.vector(words, _STAVES)
            self.assertEqual((mark['text'], mark['target_x']), ('(repeat verse 1, “Lord”)', target))

    def test_bracketed_return_after_a_verse(self):
        staves = [*_STAVES, dict(x0=20, x1=500, lines=[310, 320, 330, 340, 350])]
        for end in ('...', '…'):
            label = f'[Repeat opening words{end}]'
            words = [_word(w, 60 + i * 22, 243) for i, w in enumerate(label.split())]
            mark, = expression.vector(words, staves)
            self.assertEqual((mark['text'], mark['staff'], mark['target_x']), (label, 0, 500))
        self.assertIsNone(expression.normalize('[Repeat these words..]'))
        self.assertIsNone(expression.normalize('[Repeat these words...'))

    def test_bracketed_repeat_and_prefix(self):
        for tokens, label in [
            (('[', 'Repeat', ']'), '[Repeat]'),
            (('Clergy', 'repeat:', '“We', 'sing”'), 'Clergy repeat: “We sing”'),
            (('After', 'the', 'reading,', 'repeat', '\x93Glory\x94'), 'After the reading, repeat “Glory”'),
        ]:
            words = [_word(w, 500 + i * 25, 170) for i, w in enumerate(tokens)]
            mark, = expression.vector(words, _STAVES)
            self.assertEqual(mark['text'], label)
            self.assertEqual(expression.without_markings(words, [mark]), [])

    def test_repeat_after_verses(self):
        line = 'Repeat after each of the following verses:'
        words = [_word(t, 20 + i * 25, 270) for i, t in enumerate(line.split())]
        mark, = expression.vector(words, _STAVES)
        self.assertEqual((mark['text'], mark['target_x']), (line, 500))
        self.assertEqual(expression.normalize('Repeat after the next two petitions'), 'repeat')

    def test_two_commands_after_the_final_verse(self):
        from bench.audit_markings import check_exports, check_split

        lines = ['REPEAT THE TROPARION.', 'READ OR INTONE "BOTH NOW" REPEAT TROPARION.']
        words = [_word(t, 45 + i * 25, 195 + j * 20) for j, row in enumerate(lines)
                 for i, t in enumerate(row.split())]
        note = dict(x=110, onset=0, voice=1, length=2, step='G', alter=0, octave=4, midi=67)
        bars = [dict(notes=[note], key=0, clef='G')]
        marks = expression.vector(words, _STAVES)
        found = markings.attach(_STAVES, {0: bars}, marks)
        self.assertEqual([(m['text'], m['onset']) for m in found],
                         [('REPEAT THE TROPARION.', 2), ('REPEAT TROPARION.', 2)])
        self.assertEqual(check_exports([bars], {}), {})
        self.assertEqual(check_split([bars], {}), {})
        self.assertEqual(expression.vector(words[-4:], _STAVES), [])

    def test_refrain_choice_beside_a_short_staff(self):
        from bench.audit_markings import check_exports

        text = 'Proceed to one of the two refrains on the following page.'
        words = [_word(t, 550 + i * 24, 120) for i, t in enumerate(text.split())]
        wrapped = [*words[:-2], _word('following', 566, 137), _word('page.', 591, 137)]
        for line in (words, wrapped):
            cue, = expression.vector(line, _STAVES)
            self.assertEqual((cue['mark'], cue['text'], cue['target_x']), ('proceed', text, 500))
            self.assertEqual(expression.without_markings(line, [cue]), [])
            note = dict(step='C', octave=4, alter=0, midi=60, onset=0, length=4, voice=1, x=380)
            bars = [dict(notes=[note], key=0, clef='G')]
            item, = markings.attach(_STAVES, {0: bars}, [cue])
            self.assertEqual((item['text'], item['onset']), (text, 4))
            self.assertEqual(check_exports([bars], {}), {})
        self.assertEqual(expression.vector(wrapped[:-1], _STAVES), [])
        self.assertEqual(expression.vector([dict(w, top=205, bottom=219) for w in words], _STAVES), [])
        self.assertEqual(expression.vector([dict(w, x0=w['x0'] - 110, x1=w['x1'] - 110) for w in words], _STAVES), [])

    def test_two_line_repeat_instruction(self):
        words = [_word('(Repeat', 510, 120), _word('the', 535, 120), _word('refrain,', 560, 120),
                 _word('then', 510, 136), _word('continue', 535, 136), _word('below)', 560, 136)]
        mark, = expression.vector(words, _STAVES)
        self.assertEqual(mark['text'], '(Repeat the refrain, then continue below)')
        self.assertEqual(expression.without_markings(words, [mark]), [])

    def test_repeat_lookup_with_straight_quotes(self):
        from scorereader.music import direction_text

        for text in ('And Repeat:  "O Lord..."', '(Repeat Troparion A on previous page: "O Lord...")',
                     '(repeat "Sing now" above)'):
            self.assertEqual(expression.normalize(text), 'repeat')
            self.assertEqual(direction_text(dict(mark='repeat', text=text)), text)
        for text in ('Repeat "Sing now', 'Repeat the hymn "x|y"', 'They repeat "Sing now".'):
            self.assertIsNone(expression.normalize(text))

    def test_separate_quotation_marks(self):
        for title in [('"', 'O', 'Lord..."'), ('“', 'O', 'Lord...', '”')]:
            words = [_word(t, 45 + i * 25) for i, t in enumerate(('Repeat', *title))]
            mark, = expression.vector(words, _STAVES)
            self.assertEqual(mark['text'], 'Repeat “O Lord...”')

    def test_continue_to_a_named_hymn(self):
        text = 'Continue to "Next hymn ..."'
        words = [_word(t, 370 + i * 25) for i, t in enumerate(text.split())]
        cue, = expression.vector(words, _STAVES)
        self.assertEqual((cue['mark'], cue['text'], cue['target_x']), ('proceed', text, 500))
        self.assertIsNone(expression.normalize('Continue to sing the hymn.'))

    def test_continue_with_a_title_or_an_immediate_entry(self):
        for text, y in [('(Continue with "Next hymn," etc.)', 168),
                        ('Proceed immediately with Evlogitaria', 72),
                        ('Proceed to “The next hymn...” in Tone 8.', 168),
                        ('Proceed to "The next verse" in Tone 4', 168)]:
            with self.subTest(text=text):
                words = [_word(t, 500 - (len(text.split()) - i) * 24, y) for i, t in enumerate(text.split())]
                cue, = expression.vector(words, _STAVES)
                self.assertEqual((cue['mark'], cue['text'], cue['target_x']), ('proceed', text, 500))
        self.assertIsNone(expression.normalize('Proceed immediately with the meeting'))
        self.assertIsNone(expression.normalize('Proceed to another hymn in Tone 1.'))
        self.assertIsNone(expression.normalize('Proceed to “The next hymn” in Tone 9.'))

    def test_singing_instructions_at_a_verse_or_ending(self):
        for line in ('Sing the fourth time', 'Sung after each verse', '(Sung after each Psalm verse)',
                     'Sung before and after the Gospel reading.', 'Sing before and after the reading of the Gospel',
                     'Repeat as needed alternating with verses below', 'Repeat four times for a total of forty'):
            with self.subTest(line=line):
                words = [_word(t, 45 + i * 24) for i, t in enumerate(line.split())]
                cue, = expression.vector(words, _STAVES)
                self.assertEqual((cue['mark'], cue['text']), ('repeat', line))
        self.assertIsNone(expression.normalize('They sing before and after the Gospel reading.'))
        self.assertIsNone(expression.normalize('Sung after each'))
        self.assertIsNone(expression.normalize('(Sung after each verse'))

    def test_final_refrain_begins_at_the_sung_passage(self):
        text = 'Sing Alleluia only at very end.'
        words = [_word(t, 40 + i * 25) for i, t in enumerate(text.split())]
        cue, = expression.vector(words, _STAVES)
        self.assertEqual((cue['mark'], cue['text'], cue['staff']), ('repeat', text, 0))
        self.assertLess(cue['target_x'], 65)
        self.assertIsNone(expression.normalize('Sing Alleluia'))

    def test_repeat_title_with_separate_ellipsis(self):
        for prefix, title, expected in [
            ('After singing Verse 6,', '"Come let us ..."', '“Come let us...”'),
            ('Now', '"O Lord . . . ,"', '“O Lord...,”'),
            ('Now', '"O Lord...",', '“O Lord...”,'),
            ('After Verse 2,', '"O wonder! . . ."', '“O wonder!...”'),
            ('Now', '"Today ... rejoice."', '“Today... rejoice.”'),
        ]:
            line = f'{prefix} repeat Prosomion 1, {title}'
            words = [_word(t, 40 + i * 25, 250) for i, t in enumerate(line.split())]
            mark, = expression.vector(words, _STAVES)
            self.assertEqual(mark['text'], f'{prefix} repeat Prosomion 1, {expected}')
            self.assertEqual(mark['target_x'], 500)
            self.assertEqual(mark['x'], (words[len(prefix.split())]['x0'] + words[-1]['x1']) / 2)
            self.assertEqual(expression.without_markings(words, [mark]), [])
        words = [_word(t, 30 + i * 25, 180) for i, t in enumerate(('(repeat', '"Sing', 'now"', 'above)'))]
        mark, = expression.vector(words, _STAVES)
        self.assertEqual(mark['text'], '(repeat “Sing now” above)')

    def test_repeat_with_quoted_title(self):
        from bench.audit_markings import check_exports

        words = [_word('Repeat', 510, 119), _word('the', 535, 119), _word('refrain:', 560, 119),
                 _word('"We', 510, 135), _word('rejoice."', 535, 135)]
        mark, = expression.vector(words, _STAVES)
        self.assertEqual(mark['text'], 'Repeat the refrain: “We rejoice.”')
        self.assertEqual(expression.without_markings(words, [mark]), [])
        self.assertIsNone(expression.normalize('Repeat the hymn “x|y”'))
        note = dict(x=430, onset=0, voice=1, length=1, step='G', alter=0, octave=4, midi=67)
        bars = [dict(notes=[note], key=0, clef='G')]
        markings.attach(_STAVES, {0: bars}, [mark])
        self.assertEqual(check_exports([bars], {}), {})

    def test_repeat_after_each_verse(self):
        for tail in ('after each verse):', 'after each of the next 5 verses.)'):
            text = '(Repeat “Sing now...” ' + tail
            words = [_word(t, 20 + i * 25, 170) for i, t in enumerate(text.split())]
            mark, = expression.vector(words, _STAVES)
            self.assertEqual(mark['text'], text)
            self.assertEqual(mark['x'], (words[0]['x0'] + words[2]['x1']) / 2)
            self.assertEqual(expression.normalize(mark['text']), 'repeat')
            self.assertEqual(expression.without_markings(words, [mark]), [])
        text = 'Repeat "Sing now," then "Have mercy..." as below.'
        words = [_word(t, 20 + i * 25, 170) for i, t in enumerate(text.split())]
        mark, = expression.vector(words, _STAVES)
        self.assertEqual(mark['text'], 'Repeat “Sing now,” then “Have mercy...” as below.')
        self.assertEqual(expression.normalize(mark['text']), 'repeat')
        text = '(Repeat the preceding sticheron, “We sing,” and then continue with the following.)'
        words = [_word(t, 20 + i * 25, 170) for i, t in enumerate(text.split())]
        mark, = expression.vector(words, _STAVES)
        self.assertEqual(mark['text'], text)

    def test_wrapped_title_beside_repeat(self):
        words = [_word('Repeat:', 510, 120), _word('“The', 535, 120), _word('last', 560, 120),
                 _word('verse', 530, 134), _word('again…”', 555, 134)]
        mark, = expression.vector(words, _STAVES)
        self.assertEqual(mark['text'], 'Repeat: “The last verse again…”')
        self.assertEqual(mark['x'], 545)
        self.assertEqual(expression.without_markings(words, [mark]), [])
        self.assertEqual(expression.vector(words[:3], _STAVES), [])
        lyric = _word('sing', 380, 127)
        mark, = expression.vector([*words, lyric], _STAVES)
        self.assertEqual(expression.without_markings([*words, lyric], [mark]), [lyric])


class ScanTest(unittest.TestCase):
    def test_no_ocr(self):
        with patch('scorereader.ocr.program', return_value=None):
            self.assertEqual(expression.scan({}, _STAVES), [])

    def test_handwritten_diminuendo(self):
        ink = np.zeros((182, 500), np.uint8)
        staves = [dict(x0=10, x1=490, rows=[90, 110, 130, 150, 170])]
        for x in (65, 280):
            cv2.ellipse(ink, (x, 54), (10, 8), -20, 0, 360, 1, 4)
            cv2.line(ink, (x + 14, 24), (x + 9, 62), 1, 4)
            cv2.line(ink, (x + 24, 47), (x + 24, 62), 1, 4)
            cv2.circle(ink, (x + 24, 27), 3, 1, -1)
            path = [(x + 35, 47), (x + 36, 62), (x + 47, 47), (x + 56, 62), (x + 68, 47), (x + 77, 62)]
            cv2.polylines(ink, [np.int32(path)], False, 1, 4)
        # The second group of letters is part of a lyric word.
        cv2.putText(ink, 'wed', (188, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.14, 1, 3)
        marks = []
        with patch('scorereader.ocr.program', return_value=None):
            expression.scan(dict(ink=ink, space=20), staves, marks)
        self.assertEqual([m['mark'] for m in marks], ['dim.'])
        self.assertEqual(marks[0]['text'], 'dim')
        self.assertAlmostEqual(marks[0]['x'], 99, delta=2)
        existing = [dict(x=95, y=49, mark='dim.')]
        with patch('scorereader.ocr.program', return_value=None):
            expression.scan(dict(ink=ink, space=20), staves, existing)
        self.assertEqual(existing, [dict(x=95, y=49, mark='dim.', text='dim')])

    def test_instruction_above_a_lyric(self):
        ink = np.zeros((210, 320), np.uint8)
        staves = [dict(x0=10, x1=310, rows=[125, 145, 165, 185, 205])]
        cv2.putText(ink, 'cresc.', (35, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, 1, 2)
        cv2.putText(ink, 'mine', (95, 86), cv2.FONT_HERSHEY_SIMPLEX, 1, 1, 2)
        changes = []
        with (patch('scorereader.ocr.program', return_value='ocr'),
              patch.object(expression, '_scan_words', return_value=[]),
              patch('scorereader.ocr._line', return_value=[('Cresc.', 12, 120, 80)])):
            expression.scan(dict(ink=ink, space=20), staves, changes)
        change, = changes
        self.assertEqual(change['text'], 'cresc.')
        self.assertAlmostEqual(change['y'], 53, delta=2)

    def test_lyric_with_a_closed_e(self):
        # The last syllable of soldier ends in two letters that can resemble a broken m.
        ink = np.zeros((210, 320), np.uint8)
        staves = [dict(x0=10, x1=310, rows=[125, 145, 165, 185, 205])]
        cv2.ellipse(ink, (50, 58), (10, 12), 0, 0, 360, 1, 3)
        cv2.line(ink, (60, 30), (60, 70), 1, 3)
        cv2.line(ink, (72, 46), (72, 70), 1, 3)
        cv2.circle(ink, (72, 35), 3, 1, -1)
        cv2.putText(ink, 'er.', (76, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 1, 3)
        self.assertEqual(list(expression._dim_words(ink, 20, staves)), [])

    def test_undotted_navigation_in_ocr(self):
        ink = np.zeros((50, 240), np.uint8)
        boxes = [(0, 0, 180, 40)]
        with patch('subprocess.run') as run:
            tokens = ['ds', 'dC', 'DC', 'D.S.']
            rows = [f'5\t1\t1\t1\t1\t1\t16\t16\t100\t36\t75\t{token}' for token in tokens]
            run.return_value.stdout = '\n'.join(rows).encode()
            words = expression._scan_words(ink, boxes, 'ocr')
        self.assertEqual([w['text'] for w in words], ['DC', 'D.S.'])

    def test_repeat_title_after_a_clipped_colon(self):
        ink = np.zeros((220, 600), np.uint8)
        staves = [dict(x0=10, x1=440, rows=[120, 140, 160, 180, 200])]
        command = [('Repeat:', 14, 86, 93)]
        title = [('“We', 14, 44, 84), ('sing...”', 50, 100, 87)]
        for below in (False, True):
            x, y = (399, 83) if below else (463, 58)
            words = [_word('Repeat.', 385, 58, 70), _word('“We', x, y, 26), _word('sing.', x + 31, y, 38)]
            results = [command, title] if below else [command + title]
            with patch('scorereader.ocr._line', side_effect=results):
                marks = expression.vector(words, staves)
                expression._repeat_titles(ink, words, staves, marks)
            mark, = marks
            self.assertEqual(mark['text'], 'Repeat: “We sing...”')
            self.assertEqual(mark['target_x'], 440)
            self.assertEqual(mark['y'], 58)

    def test_wrapped_title_in_a_scan(self):
        ink = np.zeros((220, 600), np.uint8)
        staves = [dict(x0=10, x1=440, rows=[120, 140, 160, 180, 200])]
        words = [_word('Repeat.', 370, 58, 48), _word('“We', 422, 58), _word('sing.', 388, 81, 38)]
        results = [[('Repeat:', 14, 62, 90), ('“We', 66, 86, 86)], [('sing...”', 14, 62, 85)]]
        marks = expression.vector(words, staves)
        with patch('scorereader.ocr._line', side_effect=results):
            expression._repeat_titles(ink, words, staves, marks)
        mark, = marks
        self.assertEqual(mark['text'], 'Repeat: “We sing...”')
        self.assertEqual((mark['x'], mark['y'], mark['target_x']), (406, 58, 440))
        self.assertEqual(mark['box'][3], 88)

    def test_slow_text_recognition_has_more_time_on_retry(self):
        import subprocess

        ink = np.zeros((180, 200), np.uint8)
        boxes = [(20, y, 120, 30) for y in (10, 50, 90, 130)]
        timeout = subprocess.TimeoutExpired('ocr', 12)
        row = b'5\t1\t1\t1\t1\t1\t16\t16\t144\t36\t75\tcresc.\n'
        success = subprocess.CompletedProcess('ocr', 0, stdout=row)
        for count, starts in ((1, [10]), (4, [10, 90])):
            with self.subTest(crops=count), patch('subprocess.run', side_effect=[timeout] + [success] * len(starts)) as run:
                words = expression._scan_words(ink, boxes[:count], 'ocr')
                self.assertEqual([w['top'] for w in words], starts)
                first, *retries = run.call_args_list
                for retry in retries:
                    self.assertGreater(retry.kwargs['timeout'], first.kwargs['timeout'])

    def test_batch_timeout(self):
        import subprocess

        ink = np.zeros((180, 200), np.uint8)
        boxes = [(20, y, 120, 30) for y in (10, 50, 90, 130)]
        timeout = subprocess.TimeoutExpired('ocr', 12)
        row = b'5\t1\t1\t1\t1\t1\t16\t16\t144\t36\t75\tcresc.\n'
        success = subprocess.CompletedProcess('ocr', 0, stdout=row)
        with patch('subprocess.run', side_effect=[timeout, timeout, success]) as run:
            word, = expression._scan_words(ink, boxes, 'ocr')
        self.assertEqual(run.call_count, 3)
        self.assertEqual((word['text'], word['top']), ('cresc.', 90))
        with patch('subprocess.run', side_effect=[timeout, success]):
            word, = expression._scan_words(ink, boxes[:1], 'ocr')
        self.assertEqual((word['text'], word['top']), ('cresc.', 10))
        with patch('subprocess.run', side_effect=timeout) as run:
            self.assertEqual(expression._scan_words(ink, boxes[:1], 'ocr'), [])
        self.assertEqual(run.call_count, 2)

    def test_rit_at_the_cut_between_two_systems(self):
        staves = [dict(rows=[10, 20, 30, 40, 50], x0=0, x1=290, top=0, bottom=90),
                  dict(rows=[135, 145, 155, 165, 175], x0=0, x1=290, top=120, bottom=230)]
        mark, = expression.vector([_word('Rit.', 50, 83)], staves)
        self.assertEqual((mark['staff'], mark['y']), (1, 83))
        earlier, = expression.vector([_word('Rit.', 50, 77)], staves)
        self.assertEqual(earlier['staff'], 0)

    def test_shared_rit_and_a_separate_staccato(self):
        staves = [dict(x0=10, x1=220, rows=[80, 90, 100, 110, 120])]
        notes = [dict(x=x, voice=v, onset=0, length=1) for x, v in ((110, 1), (109, 2))]
        bars = [dict(notes=notes)]
        rit = dict(mark='ritardando', text='rit.', x=109, y=57, box=[96, 50, 122, 64])
        dots = [dict(mark='staccato', x=109, y=y) for y in (49, 71)]
        marks = markings.attach(staves, {0: bars}, [*dots, rit])
        self.assertEqual([(m['mark'], m['y']) for m in marks], [('staccato', 71), ('ritardando', 57)])
        self.assertEqual(marks[-1]['voice'], 1)

    def test_tempo_letters_above_a_note_on_the_top_line(self):
        ink = np.zeros((210, 300), np.uint8)
        staves = [dict(x0=20, x1=270, rows=[100, 120, 140, 160, 180])]
        for x in (60, 78, 96, 114, 132, 150):
            ink[48:72, x:x + 7] = 1
        ink[72:83, 132:139] = 1
        ink[87:125, 124:143] = 1
        self.assertIn((60, 48, 97, 35), expression._crops(ink, 20, staves))
        ink[83:87, 132:139] = 1
        self.assertNotIn((60, 48, 97, 35), expression._crops(ink, 20, staves))

    def test_rit_and_a_stem_in_one_crop(self):
        ink = np.zeros((180, 220), np.uint8)
        staves = [dict(x0=20, x1=200, rows=[80, 100, 120, 140, 160])]
        for x, w, h in [(100, 12, 19), (117, 8, 19), (130, 10, 25), (141, 5, 5)]:
            ink[62 - h:62, x:x + w] = 1
        ink[66:122, 133:137] = 1
        stacked = []
        expression._crops(ink, 20, staves, stacked)
        self.assertEqual(stacked, [(100, 37, 46, 25)])
        with patch('scorereader.ocr._line', return_value=[('rit.', 12, 78, 86)]) as read:
            words = []
            expression._read_stacked(ink, stacked, words)
            self.assertEqual(read.call_args.args[0].shape, (60, 90))
            self.assertEqual(words[0]['text'], 'rit.')

    def test_sung_count_on_a_gray_highlight(self):
        grey = np.full((210, 580), 255, np.uint8)
        staves = [dict(x0=20, x1=570, rows=[90, 110, 130, 150, 170])]
        words = [('SING', 16, 85, 90), ('THREE', 102, 179, 86), ('TIMES', 200, 295, 88),
                 ('(Quickly)', 320, 457, 72)]
        with patch('scorereader.ocr._line', return_value=words) as read:
            self.assertEqual(list(expression._highlighted_counts(grey, staves, 20)), [])
            read.assert_not_called()
            grey[49:84, 45:517] = 130
            cv2.putText(grey, 'SING THREE TIMES (Quickly)', (50, 76), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
            count, tempo = expression._highlighted_counts(grey, staves, 20)
            self.assertEqual((count['text'], tempo['text']), ('SING THREE TIMES', '(Quickly)'))
            self.assertEqual(count['target_x'], tempo['target_x'])
            read.return_value = [('Sing', 5, 85, 70), ('praise', 90, 185, 80)]
            self.assertEqual(list(expression._highlighted_counts(grey, staves, 20)), [])

    def test_bold_count_above_a_staff_line_fragment(self):
        ink = np.zeros((210, 580), np.uint8)
        staves = [dict(x0=20, x1=570, rows=[90, 110, 130, 150, 170])]
        ink[86:90, 40:400] = 1
        ink[88:132, 40:48] = 1
        for x in (75, 165, 255):
            for left in (x, x + 23, x + 46):
                ink[63:82, left:left + 15] = 1
                ink[64:77, left + 4:left + 11] = 0
        self.assertEqual(expression._crops(ink, 20, staves), [(x, 63, 61, 19) for x in (75, 165, 255)])

    def test_tempo_in_brackets_on_a_staff_line(self):
        ink = np.zeros((210, 580), np.uint8)
        staves = [dict(x0=20, x1=570, rows=[90, 110, 130, 150, 170])]
        cv2.line(ink, (60, 38), (34, 69), 1, 2)
        cv2.line(ink, (34, 69), (55, 90), 1, 2)
        cv2.putText(ink, 'rit', (69, 89), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 1, 2)
        with patch('scorereader.ocr._line', return_value=[('rit', 12, 70, 87)]) as read:
            self.assertEqual(list(expression._bracketed_changes(ink, 255 - ink * 255, staves, 20)), [])
            read.assert_not_called()
            cv2.line(ink, (134, 38), (160, 69), 1, 2)
            cv2.line(ink, (160, 69), (139, 90), 1, 2)
            word, = expression._bracketed_changes(ink, 255 - ink * 255, staves, 20)
            self.assertEqual(expression.vector([word], staves)[0]['mark'], 'ritardando')
            for result in [('it', 12, 70, 87), ('rit', 12, 70, 10)]:
                read.return_value = [result]
                self.assertEqual(list(expression._bracketed_changes(ink, 255 - ink * 255, staves, 20)), [])

    def test_short_rit_above_a_stem(self):
        crop = np.zeros((60, 96), np.uint8)
        cv2.putText(crop, 'Rit', (0, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 1, 4)
        cv2.line(crop, (92, 51), (92, 59), 1, 3)
        with patch('scorereader.ocr._line', return_value=[('Rit,', 12, 108, 25)]) as read:
            self.assertEqual(expression._short_rit(crop, 'Rt'), 'Rt')
            read.assert_not_called()
            cv2.circle(crop, (84, 37), 4, 1, -1)
            self.assertEqual(expression._short_rit(crop, 'Rt'), 'Rit.')
            read.return_value = [('Rt', 12, 108, 50)]
            self.assertEqual(expression._short_rit(crop, 'Rt'), 'Rt')

    def test_italic_rit_under_a_slur(self):
        crop = np.zeros((40, 72), np.uint8)
        cv2.putText(crop, 'it', (21, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, 1, 2)
        with patch('scorereader.ocr._line', return_value=[('rit.', 10, 85, 58)]) as read:
            self.assertEqual(expression._italic_rit(crop, 'it'), 'it')
            read.assert_not_called()
            cv2.line(crop, (0, 25), (71, 30), 1, 2)
            self.assertEqual(expression._italic_rit(crop, 'it'), 'rit.')
            read.return_value = [('it', 10, 85, 80)]
            self.assertEqual(expression._italic_rit(crop, 'it'), 'it')

    def test_lyric_tempo(self):
        rit = _word('rit', 250)
        self.assertTrue(expression._lyric_tempo(rit, [_word('Spi', 40), rit]))
        self.assertFalse(expression._lyric_tempo(rit, [_word('Spi', 40, 50), rit]))
        self.assertTrue(expression._lyric_tempo(_word('RIT,', 40), []))
        fast = _word('fast', 140)
        row = [_word('for', 45), fast, _word('ver', 190)]
        self.assertTrue(expression._lyric_tempo(fast, row))
        self.assertFalse(expression._lyric_tempo(fast, row + [_word('too', 114)]))

    def test_hyphen_before_rit(self):
        ink = np.zeros((140, 230), np.uint8)
        staves = [dict(x0=10, x1=220, rows=[80, 90, 100, 110, 120])]
        layers = dict(ink=ink, space=10)
        cv2.putText(ink, 'RIT', (90, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, 1, 2)
        with (patch('scorereader.ocr.program', return_value='ocr'),
              patch.object(expression, '_scan_words', return_value=[_word('RIT', 90, 40, 40)])):
            self.assertEqual(expression.scan(layers, staves)[0]['mark'], 'ritardando')
            for x in (76, 60):
                ink[41:43, x:x + 6] = 1
                self.assertEqual(expression.scan(layers, staves), [])
                ink[41:43, x:x + 6] = 0

    def test_phrase_after_a_beat(self):
        ink = np.zeros((140, 400), np.uint8)
        staves = [dict(x0=10, x1=390, rows=[80, 90, 100, 110, 120])]
        cv2.putText(ink, 'tempo', (90, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, 1, 2)
        words = [_word('Calmly', 105, 40, 50), _word('flowing', 165, 40, 60), _word('Fast', 330, 40)]
        beat = dict(mark='metronome', text='♩ = 72', staff=0, target_x=50, box=[50, 33, 90, 47], y=40)
        with (patch('scorereader.ocr.program', return_value='ocr'),
              patch.object(expression, '_scan_words', return_value=words),
              patch('scorereader.metronome.scan', return_value=[beat])):
            phrase, separate, _ = expression.scan(dict(ink=ink, space=10), staves)
        self.assertEqual((phrase['text'], phrase['target_x']), ('Calmly flowing', 50))
        self.assertEqual(separate['target_x'], 340)

    def test_dash_in_tempo_instruction(self):
        ink = np.zeros((140, 230), np.uint8)
        staves = [dict(x0=10, x1=220, rows=[80, 90, 100, 110, 120])]
        cv2.putText(ink, 'tempo', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, 1, 2)
        words = [_word(t, x, 40, w) for t, x, w in [('Jubilantly', 12, 88), ('twice', 114, 40),
                                                  ('as', 160, 14), ('fast', 180, 30)]]
        with (patch('scorereader.ocr.program', return_value='ocr'),
              patch.object(expression, '_scan_words', return_value=words)):
            ink[41:43, 104:110] = 1
            mark, = expression.scan(dict(ink=ink, space=10), staves)
            self.assertEqual(mark['text'], 'Jubilantly - twice as fast')

    def test_crescendo_retry_requires_confirmation(self):
        ink = np.zeros((50, 240), np.uint8)
        with patch('subprocess.run') as run:
            run.return_value.stdout = b'cresc.\n'
            self.assertEqual(expression._retry_change(ink, (0, 0, 180, 40), 'ocr', 'crest'), 'cresc.')
            self.assertEqual(expression._retry_change(ink, (0, 0, 180, 40), 'ocr', 'decrease'), 'decrease')
            run.return_value.stdout = b'cresc\n'
            self.assertEqual(expression._retry_change(ink, (0, 0, 180, 40), 'ocr', 'crest'), 'crest')
            cv2.circle(ink, (230, 30), 4, 1, -1)
            self.assertEqual(expression._retry_change(ink, (0, 0, 180, 40), 'ocr', 'crest'), 'cresc.')

    def test_period_beyond_ocr_box(self):
        ink = np.zeros((100, 240), np.uint8)
        cv2.putText(ink, 'cresc', (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, 1, 2)
        self.assertFalse(expression._period(ink, 112, 39, 24))
        cv2.circle(ink, (118, 58), 3, 1, -1)
        self.assertTrue(expression._period(ink, 112, 39, 24))
        self.assertFalse(expression._period(ink, 112, 54, 24))

    def test_opening_tempo_left_of_an_indented_staff(self):
        from scorereader import ocr
        from scorereader.page import clean_page
        from scorereader.staves import ink_mask

        if not ocr.available() or 'eng' not in ocr._discover_ocr_packs()[0]:
            self.skipTest('Install Tesseract with English data for the scan test.')
        grey = np.full((560, 800), 255, np.uint8)
        lines = [[(250, y), (720, y)] for y in range(400, 481, 20)]
        for start, end in lines:
            cv2.line(grey, start, end, 0, 2)
        # The tempo starts seven staff spaces before the first barline.
        cv2.putText(grey, 'Allegro', (110, 205), cv2.FONT_HERSHEY_SIMPLEX, 1.25, 0, 2)
        cv2.ellipse(grey, (310, 199), (8, 6), -25, 0, 360, 0, -1)
        grey[160:200, 316:318] = 0
        grey[188:191, 335:353] = 0
        grey[196:199, 335:353] = 0
        cv2.putText(grey, '76', (359, 205), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 2)

        staff = dict(left=250, right=720, space=20, lines=lines)
        clean, (place,) = clean_page(grey, [staff], [[0]])
        left, right = place['x'][0]
        staves = [dict(x0=left, x1=right, rows=place['lines'][0])]
        marks = expression.scan(dict(ink=ink_mask(clean), space=20), staves)
        self.assertCountEqual([m['text'] for m in marks], ['Allegro', '♩ = 76'])
        for mark in marks:
            self.assertEqual((mark['staff'], mark['target_x']), (0, left))

    def test_printed_instructions(self):
        from scorereader import ocr

        if not ocr.available() or 'eng' not in ocr._discover_ocr_packs()[0]:
            self.skipTest('Install Tesseract with English data for the scan test.')
        labels = ['Allegro', 'Andante', 'Moderato', 'rit.', 'accel.', 'a tempo', 'Dolce', 'espressivo',
                  'cantabile', 'D.C. al Fine', 'D.S. al Coda', 'Fine', 'Segno', 'To Coda', 'Largo', 'Andantino']
        staves = [dict(rows=[y + 20 * i for i in range(5)], x0=20, x1=1580) for y in range(135, 1050, 250)]
        ink = np.zeros((1100, 1600), dtype=np.uint8)
        for i, text in enumerate(labels):
            pos = 40 + 380 * (i % 4), 75 + 250 * (i // 4)
            cv2.putText(ink, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 1, 1, 2)
        for i, text in enumerate(['cresc.', 'dim.', 'decresc.', 'mf']):
            cv2.putText(ink, text, (40 + 380 * i, 1040), cv2.FONT_HERSHEY_SIMPLEX, 1, 1, 2)
        # A dotted extension after rit. and a repeat bracket must not join the letters.
        for x in range(1240, 1560, 9):
            cv2.circle(ink, (x, 75), 2, 1, -1)
        cv2.line(ink, (390, 540), (645, 540), 1, 2)
        cv2.line(ink, (645, 540), (645, 600), 1, 2)
        for staff in staves:
            for row in staff['rows']:
                cv2.line(ink, (20, row), (1580, row), 1, 2)
        dynamics = []
        marks = expression.scan({'ink': ink, 'space': 20}, staves, dynamics)
        self.assertCountEqual([m['mark'] for m in dynamics], ['cresc.', 'dim.', 'decresc.'])
        self.assertEqual([m['mark'] for m in marks], [expression.normalize(text) for text in labels])

        ink.fill(0)
        cv2.putText(ink, 'Repeat the hymn,', (520, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, 1, 2)
        short = dict(rows=[100, 120, 140, 160, 180], x0=20, x1=500)
        repeat, = expression.scan({'ink': ink, 'space': 20}, [short])
        self.assertEqual((repeat['mark'], repeat['target_x']), ('repeat', 500))


if __name__ == '__main__':
    unittest.main()


class PrintedTempoTest(unittest.TestCase):
    def test_brackets_and_tempo_instructions(self):
        from scorereader.music import direction_text

        for text, name in (('[poco rit.]', 'ritardando'), ('[a tempo]', 'a-tempo'),
                           ('[rit.]', 'ritardando'), ('Tempo 1', 'tempo-primo'),
                           ('Moderately.', 'moderately'), ('Quietly; rhythmically', 'quietly-rhythmically'),
                           ('Slowly with devotion.', 'slowly-with-devotion'), ('Not quickly', 'not-quickly'),
                           ('Slowly if one priest and no deacon', 'slowly'), ('senza rit', 'senza-ritardando')):
            with self.subTest(text=text):
                self.assertEqual(expression.normalize(text), name)
                self.assertEqual(direction_text(dict(mark=name, text=text)), text)
        for text in ('[rit. and continue]', '[[rit.]]', '[poco]', '[repeat after'):
            self.assertIsNone(expression.normalize(text))
