"""Check recognition and both exports against the MusicXML that Verovio engraves.

Run python -m bench.engraved_markings with Verovio, rsvg-convert, and English Tesseract.
The tests use generated scores. Keep their results separate from the hymn counts.
"""
from __future__ import annotations

import io
import unittest
from xml.etree import ElementTree

from bench import drawn_check
from bench.audit_markings import page_marks
from bench.check_accidental_exports import _abc_signs, _xml_signs
from bench.test_abc_roundtrip import (
    assert_abc_markings, assert_marking_roundtrip, musicxml_to_parts, parse_abc,
)
from scorereader.abc_export import to_abc

_GROUPS = {
    'control': {},
    'levels': {0: 'p', 2: 'mf', 4: 'ff', 6: 'sfz'},
    'wedges': {0: 'crescendo', 2: 'stop', 3: 'diminuendo', 6: 'stop'},
    'articulations': {0: 'staccato', 2: 'accent', 4: 'tenuto'},
    'pauses': {0: 'fermata', 2: 'breath-mark', 4: 'caesura'},
    'accidentals': {1: 'sharp', 3: 'natural', 5: 'flat'},
    'ornaments': {0: 'segno', 1: 'trill-mark', 2: 'mordent', 3: 'inverted-mordent',
                  4: 'turn', 5: 'inverted-turn', 6: 'coda'},
}
_WORDS = ('Allegro', 'Andante', 'Moderato', 'ritardando', 'accelerando', 'a tempo',
          'Dolce', 'espressivo', 'cantabile', 'D.C.', 'D.S.', 'Fine', 'crescendo', 'diminuendo')
_ALTER = {'sharp': 1, 'natural': 0, 'flat': -1}


def _score(group: str, marks: dict[int, str]) -> str:
    notes = []
    alter = 0
    for beat in range(7):
        mark = marks.get(beat)
        direction = notation = accidental = ''
        if mark:
            if group == 'levels':
                direction = f'<dynamics><{mark}/></dynamics>'
            elif group == 'wedges':
                direction = f'<wedge type="{mark}"/>'
            elif group == 'words':
                direction = f'<words font-style="italic">{mark}</words>'
            elif mark in ('segno', 'coda'):
                direction = f'<{mark}/>'
            elif mark in _ALTER:
                alter = _ALTER[mark]
                accidental = f'<accidental>{mark}</accidental>'
            elif mark == 'fermata':
                notation = '<fermata type="upright"/>'
            else:
                kind = 'ornaments' if group == 'ornaments' else 'articulations'
                notation = f'<{kind}><{mark} placement="above"/></{kind}>'
        if direction:
            side = 'below' if group in ('levels', 'wedges') else 'above'
            notes.append(f'<direction placement="{side}"><direction-type>{direction}</direction-type></direction>')
        if notation:
            notation = f'<notations>{notation}</notations>'
        notes.append(f'<note><pitch><step>C</step><alter>{alter}</alter><octave>5</octave></pitch>'
                     f'<duration>1</duration><type>quarter</type>{accidental}<stem>down</stem>{notation}</note>')
    return ('<score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Voice</part-name>'
            '</score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>1</divisions>'
            '<time><beats>7</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef>'
            f'</attributes>{"".join(notes)}</measure></part></score-partwise>')


class EngravedMarkingsTest(unittest.TestCase):
    def check(self, font, group, marks):
        import verovio
        from tools.verovio_synth import _render_svg_to_grey

        score = _score(group, marks)
        source = musicxml_to_parts(io.StringIO(score))[0]
        toolkit = verovio.toolkit()
        toolkit.setOptions(dict(font=font, adjustPageHeight=True, adjustPageWidth=True, breaks='none',
                                header='none', footer='none', spacingLinear=0.5, spacingNonLinear=0.5,
                                pageMarginTop=150))
        self.assertTrue(toolkit.loadData(score))
        grey = _render_svg_to_grey(toolkit.renderToSVG(1), 1200)
        staves = drawn_check.find_staves(grey)
        systems = drawn_check.find_systems(grey, staves)
        page = drawn_check.read_page(*drawn_check.clean_page(grey, staves, systems))
        self.assertEqual(len(page_marks(page)), sum(m != 'stop' for m in marks.values()))
        self.assertEqual(page['opening_meter'], (7, 4, None))
        fields = ('step', 'octave', 'alter', 'voice', 'onset', 'length')
        expected = [tuple(n[k] for k in fields) for n in source[0][0]['notes']]
        self.assertEqual([tuple(n[k] for k in fields) for n in page['notes']], expected)
        assert_marking_roundtrip(source, page['parts'])

        xml = page['musicxml']
        time = ElementTree.fromstring(xml).find('.//time')
        self.assertIsNotNone(time)
        self.assertEqual((time.findtext('beats'), time.findtext('beat-type')), ('7', '4'))
        assert_marking_roundtrip(source, musicxml_to_parts(io.StringIO(xml))[0])
        abc = to_abc(page['parts'], names=page['names'])
        self.assertIn('M:7/4', abc.splitlines())
        parsed = parse_abc(abc, strict_meter=True, strict_note_durs=True)
        assert_abc_markings(source, parsed)

        # A single ABC voice has no numeric suffix. Compare the explicit signs at each onset.
        signs = _xml_signs(score)
        self.assertEqual(_xml_signs(xml), signs)
        self.assertEqual(_abc_signs(parsed), {(p, b, None, t): v for (p, b, _, t), v in signs.items()})

    def test_symbols(self):
        from tools.verovio_synth import SMUFL_FONTS

        for font in SMUFL_FONTS:
            for group, marks in _GROUPS.items():
                with self.subTest(font=font, group=group):
                    self.check(font, group, marks)

    def test_words(self):
        from tools.verovio_synth import SMUFL_FONTS

        for font in SMUFL_FONTS:
            for word in _WORDS:
                with self.subTest(font=font, word=word):
                    self.check(font, 'words', {0: word})
            for word in ('crescendo', 'diminuendo'):
                with self.subTest(font=font, word=word, onset=3):
                    self.check(font, 'words', {3: word})


if __name__ == '__main__':
    unittest.main()
