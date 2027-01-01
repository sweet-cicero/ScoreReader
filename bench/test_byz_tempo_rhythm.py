"""Check tempo changes after compound neumes and page breaks."""

from fractions import Fraction
import unittest

from bench.audit_markings import check_exports, check_split
from scorereader import byz_repeats, byzantine


def _events(family, glyphs):
    items = []
    x = 0
    for glyph in glyphs:
        if isinstance(glyph, tuple):
            font, code, width = glyph
        else:
            font, code, width = ('Neanes' if family == 'Neanes' else 'EZPsaltica'), glyph, 20
        left = x if width else x - 4
        items.append(dict(font=font, code=code, size=20, x0=left, x1=left + width, cx=left + width / 2))
        x += width
    rows = [dict(y=100, items=items)]
    return byzantine._attach_modifiers_and_emit(rows, family, 32, 'diatonic_di', init_ison=29)[0]


class TempoRhythmTest(unittest.TestCase):
    def _check(self, events, lengths, bar=0, onset=None):
        self.assertEqual([e['length'] for e in events], lengths)
        parts, names, notes = byzantine._build_bars_and_ison(events, 0, {})
        tempo = dict(mark='agogi-metria', text='𝂝', staff=0, placement='above')
        mark, = byz_repeats.attach(parts, notes, [tempo])
        self.assertEqual((mark['bar'], mark['onset']), (bar, sum(lengths) if onset is None else onset))
        self.assertEqual(check_exports(parts, names), {})
        self.assertEqual(check_split(parts, names), {})

    def test_descending_hyporrhoe_before_an_alternate_ending(self):
        notes = _events('EZ', [0x31, ('EZPsaltica', 0x6B, 0), 0x2D, 0x21, 0x6F, ('EZOxeia', 0x47, 0)])
        half = Fraction(1, 2)
        self._check(notes, [5 * half, half, 1, half, half, 2])
        self.assertEqual(byzantine.EZ_GID_MAPS['EZOxeia', 212][75], 0x47)

    def test_hyporrhoe_keeps_the_extension_on_its_final_note(self):
        notes = _events('EZ', [0x31, 0x2D, ('EZPsaltica', 0x61, 0)])
        self._check(notes, [Fraction(1, 2), Fraction(1, 2), 2])

    def test_full_width_tempo_sign_leaves_previous_notes_unchanged(self):
        for code in (0x53, 0x61):
            with self.subTest(code=code):
                self._check(_events('EZ', [0x30, 0x30, ('EZSpecialI', code, 15)]), [1, 1])

    def test_narrow_signs_change_the_note_duration(self):
        self._check(_events('EZ', [0x30, 0x30, ('EZSpecialI', 0x53, 0)]), [Fraction(1, 2)] * 2)
        self._check(_events('EZ', [0x30, 0x30, ('EZSpecialI', 0x61, 0)]), [1, 2])

    def test_oligon_and_kentemata_need_a_separate_gorgon(self):
        self._check(_events('EZ', [0xD7, ('EZPsaltica', 0x27, 0)]), [1, 1])
        self._check(_events('EZ', [0xD7, ('EZPsaltica', 0xF8, 0)]), [Fraction(1, 2)] * 2)

    def test_ison_and_apostrophos_keep_both_notes(self):
        notes = _events('EZ', [0x30, ('EZSpecialI', 0x50, 25)])
        self.assertEqual([n['dia'] for n in notes], [32, 32, 31])
        self._check(notes, [1, 1, 1])

    def test_page_starts_with_second_half_of_a_gorgon(self):
        notes = _events('Neanes', [0xE001, ('Neanes', 0xE0F0, 0), 0xE021, 0xE210,
                                   0xE000, ('Neanes', 0xE0D0, 0), 0xE13C, 0xE021])
        self._check(notes, [Fraction(1, 2), 1, 2, 1], bar=1, onset=1)

    def test_digorgon_on_yporroi_and_lower_kentemata(self):
        for code in (0xE023, 0xE082):
            with self.subTest(code=code):
                notes = _events('Neanes', [0xE040, code, ('Neanes', 0xE0F4, 0)])
                self._check(notes, [Fraction(1, 3)] * 3)

    def test_digorgon_keeps_the_extra_beat_of_a_klasma(self):
        notes = _events('Neanes', [0xE001, ('Neanes', 0xE0D0, 0), 0xE023, ('Neanes', 0xE0F4, 0)])
        self._check(notes, [Fraction(4, 3), Fraction(1, 3), Fraction(1, 3)])

    def test_ez_digorgon_on_a_hyporrhoe(self):
        notes = _events('EZ', [0x31, ('EZSpecialI', 0x47, 8), ('EZSpecialI', 0x67, 0), 0x30])
        self._check(notes, [Fraction(1, 3)] * 3 + [1])

    def test_hapli_on_the_last_note_of_a_compound(self):
        half = Fraction(1, 2)
        for code in (0xE023, 0xE082, 0xF009, 0xE025):
            gorgon = [] if code == 0xE025 else [('Neanes', 0xE0F0, 0)]
            for hold, beats in (([], 1), ([('Neanes', 0xE0D0, 0)], 2)):
                with self.subTest(code=code, beats=beats):
                    notes = _events('Neanes', [0xE001, *hold, code, *gorgon, ('Neanes', 0xE0D2, 0)])
                    self._check(notes, [beats - half, half, 2])

    def test_single_note_keeps_a_dotted_gorgon(self):
        notes = _events('Neanes', [0xE001, 0xE021, ('Neanes', 0xE0F0, 0), ('Neanes', 0xE0D2, 0)])
        self._check(notes, [Fraction(1, 2), Fraction(3, 2)])

    def test_dotted_digorgon_does_not_start_a_bar(self):
        notes = _events('EZ', [0x30, 0x31, ('EZSpecialI', 0x47, 8), ('EZSpecialI', 0x2E, 0), 0x30])
        self._check(notes, [1, Fraction(1, 2), Fraction(1, 4), Fraction(1, 4), 1])

    def test_full_width_martyria_starts_a_bar(self):
        notes = _events('EZ', [0x30, 0x31, ('EZSpecialI', 0x2E, 8), 0x30])
        self._check(notes, [1, 1, 1], bar=1, onset=1)
