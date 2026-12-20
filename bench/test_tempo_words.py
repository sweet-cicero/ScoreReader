"""Check printed tempo words and their qualifiers."""
import unittest
from fractions import Fraction

from scorereader import expression, markings
from bench.audit_markings import check_exports, check_split


def _word(text, x, top=70, width=20):
    return dict(text=text, x0=x, x1=x + width, top=top, bottom=top + 12)


_STAFF = dict(x0=20, x1=400, lines=[100, 110, 120, 130, 140])


def _export(symbols):
    note = dict(onset=Fraction(0), length=Fraction(4), step='C', octave=4, alter=0, midi=60, voice=1, x=70)
    bars = {0: [dict(clef='G', key=0, notes=[note])]}
    records = markings.attach([_STAFF], bars, symbols)
    assert len(records) == len(symbols)
    assert all(m['onset'] == 0 for m in records)
    parts = [bars[0]]
    assert not check_exports(parts, {})
    assert not check_split(parts, {})
    return parts


class TempoWordsTest(unittest.TestCase):
    def test_changes_and_return_to_tempo(self):
        for text, mark in [('in tempo', 'in-tempo'), ('Tempo 1', 'tempo-primo'), ('Tempo Io', 'tempo-primo'),
                           ('con motto', 'con-moto'), ('poco allarg.', 'allargando'), ('ATTOS*', 'at-the-tempo-of-speech'),
                           ('Steady, march-like tempo.', 'steady-march-like-tempo'),
                           ('allargando molto al fine!', 'allargando')]:
            with self.subTest(text=text):
                words = [_word(t, 48 + j * 26) for j, t in enumerate(text.split())]
                item, = expression.vector(words, [_STAFF])
                self.assertEqual((item['mark'], item['text']), (mark, text))
                _export([item])
        self.assertEqual(expression.vector([_word('tempo', 40), _word('-', 80), _word('ral', 150)], [_STAFF]), [])

    def test_joint_change_in_tempo_and_volume(self):
        from scorereader.vector_dynamics import text_marks

        words = [_word(t, 40 + j * 26) for j, t in enumerate('poco cresc. e poco allarg.'.split())]
        changes, rest = text_marks(words)
        cue, = expression.vector(rest, [_STAFF], changes)
        self.assertEqual(cue['text'], 'e poco allarg.')
        self.assertEqual(cue['target_x'], changes[0]['x'])
        _export([cue])

    def test_optional_singing_part(self):
        words = [_word('Tenor', 48, 51), _word('(Ad', 44, 68), _word('lib)', 68, 68)]
        item, = expression.vector(words, [_STAFF])
        self.assertEqual(item['text'], 'Tenor (Ad lib)')
        _export([item])

    def test_expression_with_a_qualifier(self):
        for text, name in [('dynamic & joyful', 'dynamic-joyful'), ('dynamic, with life', 'dynamic-with-life'),
                           ('crisp, with life', 'crisp-with-life'), ('still slower', 'still-slower'),
                           ('(in a brisk 4)', 'in-a-brisk-4'), ("Don't hurry!", 'dont-hurry')]:
            words = [_word(t, 35 + j * 30) for j, t in enumerate(text.split())]
            item, = expression.vector(words, [_STAFF])
            self.assertEqual((item['mark'], item['text']), (name, text))
            _export([item])

    def test_beat_instruction_after_numbered_dynamics(self):
        words = [_word(t, 25 + j * 28) for j, t in enumerate('(Sing three times, 1 , 2 , 3 ) (beat halves)'.split())]
        marks = expression.vector(words, [_STAFF])
        self.assertEqual([m.get('pass_number') for m in marks], [1, 2, 3, None])
        self.assertEqual((marks[-1]['text'], marks[-1]['target_x']), ('(beat halves)', _STAFF['x0']))
        _export(marks)

    def test_left_aligned_qualifier_on_the_next_line(self):
        first = 'With vigor; rhythm strongly marked'
        second = '(but not too fast!)'
        words = [_word(t, 40 + j * 26, top) for row, top in [(first, 47), (second, 64)]
                 for j, t in enumerate(row.split())]
        item, = expression.vector(words, [_STAFF])
        self.assertEqual(item['text'], first + ' ' + second)
        _export([item])

    def test_printed_tenuto_and_breathing_instructions(self):
        for text, mark in [('ten.', 'tenuto-text'), ('tenuto', 'tenuto-text'),
                           ('no breath', 'no-breath'), ('strongly', 'strongly')]:
            with self.subTest(text=text):
                words = [_word(t, 60 + 24 * j) for j, t in enumerate(text.split())]
                item, = expression.vector(words, [_STAFF])
                self.assertEqual((item['mark'], item['text']), (mark, text))
                parts = _export([item])
                self.assertEqual(parts[0][0]['markings'][0]['text'], text)
        for words in [[_word('ten', 80)], [_word('writ', 25), _word('ten.', 80)], [_word('ten.', 70, top=166)]]:
            self.assertEqual(expression.vector(words, [_STAFF]), [])

    def test_cascading_selects_the_descending_voice(self):
        cue, = expression.vector([_word('cascading', 85, width=72)], [_STAFF])
        for voice in (1, 2):
            notes = [dict(onset=0, x=95, length=4, voice=3 - voice, midi=74)]
            notes.extend(dict(onset=j, x=106 + 18 * j, length=1, voice=voice, midi=72 - j) for j in range(4))
            item, = markings.attach([_STAFF], {0: [dict(notes=notes)]}, [cue])
            self.assertEqual((item['mark'], item['onset'], item['voice']), ('cascading', 0, voice))

    def test_breathing_instruction_starts_at_the_first_note(self):
        words = [_word('no', 108), _word('breath', 134, width=60)]
        cue, = expression.vector(words, [_STAFF])
        notes = [dict(onset=j, x=98 + 26 * j, length=1) for j in range(3)]
        item, = markings.attach([_STAFF], {0: [dict(notes=notes)]}, [cue])
        self.assertEqual((item['mark'], item['onset']), ('no-breath', 0))

    def test_english_opening_and_spoken_rhythm(self):
        for text, mark in [('Evenly', 'evenly'), ('Evenly with forward motion', 'evenly-with-forward-motion'),
                           ('Recitative', 'recitative'), ('(Spoken rhythm)', 'spoken-rhythm'), ('With spirit!', 'with-spirit'),
                           ('Sing softly as though spoken', 'sing-softly-as-though-spoken'),
                           ('Not too slow, with motion', 'not-too-slow-with-motion')]:
            with self.subTest(text=text):
                words = [_word(t, 40 + 24 * j) for j, t in enumerate(text.split())]
                item, = expression.vector(words, [_STAFF])
                self.assertEqual((item['mark'], item['text']), (mark, text))
                _export([item])

    def test_ensemble_entries_use_the_upper_voice(self):
        for text, name in [('Choir', 'choir'), ('2. CLERGY', 'clergy'), ('4. FEMALE TRIO', 'trio'),
                           ('7. CHOIR TO END', 'choir'), ('Women’s Trio:', 'trio'), ('#8 - Choir', 'choir')]:
            with self.subTest(text=text):
                words = [_word(t, 46 + 24 * j) for j, t in enumerate(text.split())]
                cue, = expression.vector(words, [_STAFF])
                self.assertEqual((cue['text'], cue['mark']), (text, name))
                notes = [dict(onset=0, x=x, voice=v, length=1) for v, x in ((1, 78), (2, 76))]
                mark, = markings.attach([_STAFF], {0: [dict(notes=notes)]}, [cue])
                self.assertEqual(mark['voice'], 1)
                _export([cue])

    def test_centered_choir_heading_and_mid_staff_entry(self):
        heading, = expression.vector([_word('First', 145, 5), _word('Choir:', 169, 5)], [_STAFF])
        entry, = expression.vector([_word('Choir', 280)], [_STAFF])
        self.assertEqual(heading['target_x'], _STAFF['x0'])
        notes = [dict(onset=j, x=x, voice=1, length=1) for j, x in enumerate([66, 230, 280])]
        marks = markings.attach([_STAFF], {0: [dict(notes=notes)]}, [heading, entry])
        self.assertEqual([m['onset'] for m in marks], [0, 2])

    def test_ensemble_names_in_credits_and_lyrics(self):
        for line in ['The Choir of the Saints', 'For Male Choir', 'Choir:', 'Choir Director', 'choir', 'A Trio of']:
            words = [_word(t, 40 + 24 * j) for j, t in enumerate(line.split())]
            self.assertFalse(expression.vector(words, [_STAFF]), line)
        self.assertFalse(expression.vector([_word('Trio', 80, 162)], [_STAFF]))
        self.assertFalse(expression.vector([dict(_word('Choir', 50), fontname='Times-Roman')], [_STAFF]))

    def test_tempo_after_beat_equation(self):
        beat = dict(mark='metronome', text='♩ = 72', x=65, y=76, staff=0, box=[35, 70, 95, 82])
        tempo, = expression.vector([_word('Simply', 124, width=60)], [_STAFF])
        for edges, onset in [([], 0), ([104], 2)]:
            staff = dict(_STAFF, barlines=edges)
            notes = [dict(onset=j, length=2, x=65 + 35 * j, voice=1) for j in (0, 2)]
            records = markings.attach([staff], {0: [dict(notes=notes)]}, [tempo, beat])
            self.assertEqual(next(m['onset'] for m in records if m['mark'] == 'simply'), onset)

    def test_number_is_part_of_the_intonation_label(self):
        words = [_word('Intonation:', 50, width=70), _word('#12', 124)]
        self.assertFalse(any(m['text'] == 'Intonation' for m in expression.vector(words, [_STAFF])))

    def test_tranquil_in_a_lyric(self):
        words = [_word(t, 40 + 55 * j) for j, t in enumerate(('toward', 'thy', 'tranquil', 'haven'))]
        self.assertEqual(expression.vector(words, [_STAFF]), [])

    def test_qualifier_keeps_the_main_word_position(self):
        for text, mark, x in (('Legato sempre', 'legato', 50), ('Più lento.', 'lento', 73),
                              ('Andante, ma con giubilo', 'andante', 50), ('Andante con moto,', 'andante', 50)):
            with self.subTest(text=text):
                words = [_word(w, 40 + i * 23) for i, w in enumerate(text.split())]
                symbol, = expression.vector(words, [_STAFF])
                self.assertEqual((symbol['text'], symbol['mark'], symbol['x']), (text, mark, x))
                self.assertEqual(symbol['box'][2], words[-1]['x1'])
                _export([symbol])

    def test_separate_period(self):
        words = [_word('Not', 40), _word('too', 63), _word('slowly', 86), _word('.', 106, width=3)]
        symbol, = expression.vector(words, [_STAFF])
        self.assertEqual(symbol['text'], 'Not too slowly.')
        _export([symbol])
        words[-1] = _word('.', 126, width=3)
        symbol, = expression.vector(words, [_STAFF])
        self.assertEqual(symbol['text'], 'Not too slowly')

    def test_footnote_does_not_repeat_the_heading(self):
        words = [_word('Largo*', 40), _word('*Largo:', 42, 162), _word('slow', 67, 162),
                 _word('tempo', 92, 162)]
        symbol, = expression.vector(words, [_STAFF])
        self.assertEqual((symbol['text'], symbol['staff']), ('Largo*', 0))
        _export([symbol])

    def test_pulse_equation_has_no_numeric_playback_rate(self):
        from scorereader import metronome
        from scorereader.abc_export import to_abc
        from scorereader.music import musicxml

        def glyph(text, x):
            return dict(text=text, x0=x, x1=x + 6, top=70, bottom=82, size=12, fontname='Text')

        for unit in ('♩', '𝅗𝅥'):
            with self.subTest(unit=unit):
                chars = [glyph(unit, 40), glyph('=', 50)]
                chars.extend(glyph(c, 60 + 6 * i) for i, c in enumerate('pulse'))
                symbol, = metronome.vector(chars, set(), [_STAFF])
                self.assertEqual(symbol['text'], unit + ' = pulse')
                parts = _export([symbol])
                xml = musicxml(parts)
                self.assertIn('<per-minute>pulse</per-minute>', xml)
                self.assertNotIn('<sound tempo=', xml)
                self.assertIn('"^' + symbol['text'] + '"', to_abc(parts))
                self.assertEqual(metronome.vector(chars + [glyph('s', 90)], set(), [_STAFF]), [])

    def test_last_pass_over_the_tempo(self):
        words = [_word('Last', 32, 57), _word('time', 56, 57), _word('Quickly', 40)]
        marks = expression.vector(words, [_STAFF])
        self.assertEqual([(m['mark'], m['text']) for m in marks], [('repeat', 'Last time'), ('quickly', 'Quickly')])
        self.assertEqual(marks[0]['target_x'], marks[1]['target_x'])
        _export(marks)
        self.assertEqual(expression.vector(words[:2], [_STAFF]), [])

    def test_last_pass_inside_the_staff(self):
        words = [_word('Last', 172, 57), _word('time', 196, 57)]
        heading, = expression.vector(words, [_STAFF])
        self.assertEqual(heading['text'], 'Last time')
        repeat, tempo = expression.vector(words + [_word('Quickly', 180)], [_STAFF])
        self.assertEqual([repeat['text'], tempo['text']], ['Last time', 'Quickly'])
        self.assertEqual(repeat['target_x'], tempo['target_x'])
        _export([repeat, tempo])

    def test_suggested_tempo_belongs_to_the_beat(self):
        words = [_word('Not', 40), _word('too', 64), _word('fast', 88), _word('(suggested', 112),
                 _word('tempo', 136)]
        beat = dict(mark='metronome', text='♩ = ca. 63', x=182, y=76, staff=0,
                    box=[160, 70, 204, 82], target_x=40)
        heading = expression.without_markings(words, [beat])
        marks = expression.vector(heading, [_STAFF])
        self.assertEqual([m['text'] for m in marks], ['Not too fast', 'suggested tempo'])
        self.assertEqual(marks[1]['target_x'], beat['target_x'])
        _export(marks + [beat])
        self.assertEqual(expression.vector(words[3:], [_STAFF]), [])
