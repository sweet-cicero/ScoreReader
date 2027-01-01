"""Check recognition and both exports against the MusicXML that Verovio engraves.

Run python -m bench.engraved_markings with Verovio, rsvg-convert, and English Tesseract.
The tests use generated scores. Keep their results separate from the hymn counts.
"""
from __future__ import annotations

import io
import unittest
from xml.etree import ElementTree

import numpy as np

from bench import drawn_check
from bench.audit_markings import page_marks
from bench.check_accidental_exports import _abc_signs, _xml_signs
from bench.test_abc_roundtrip import (
    assert_abc_markings, assert_marking_roundtrip, assert_roundtrip, musicxml_to_parts, parse_abc,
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


def _score(group: str, marks: dict[int, str], *, pitch: str = 'C5', stem: str = 'down') -> str:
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
        notes.append(f'<note><pitch><step>{pitch[0]}</step><alter>{alter}</alter><octave>{pitch[1]}</octave></pitch>'
                     f'<duration>1</duration><type>quarter</type>{accidental}<stem>{stem}</stem>{notation}</note>')
    return ('<score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Voice</part-name>'
            '</score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>1</divisions>'
            '<time><beats>7</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef>'
            f'</attributes>{"".join(notes)}</measure></part></score-partwise>')


def _response(beats, level, onset, *, fifths: int | None = None):
    """Write a short exercise with the same rhythm on two staves."""
    score = ElementTree.fromstring(_score('levels', {onset: level}))
    score.find('part-list/score-part/part-name').text = ''
    parts = score.find('part-list')
    parts.insert(0, ElementTree.fromstring(
        '<part-group type="start" number="1"><group-symbol>bracket</group-symbol>'
        '<group-barline>yes</group-barline></part-group>'))
    parts.append(ElementTree.fromstring('<score-part id="P2"><part-name/></score-part>'))
    parts.append(ElementTree.fromstring('<part-group type="stop" number="1"/>'))
    upper = score.find('part/measure')
    upper.find('attributes/time/beats').text = str(beats)
    for note in upper.findall('note')[beats:]:
        upper.remove(note)
    if fifths is not None:
        key = ElementTree.fromstring(f'<key><fifths>{fifths}</fifths></key>')
        upper.find('attributes').insert(1, key)
        # Each exercise repeats C. The second sharp raises C. The sixth flat lowers it.
        alter = 1 if fifths >= 2 else -1 if fifths <= -6 else 0
        for note in upper.findall('note'):
            note.find('pitch/alter').text = str(alter)
    upper.append(ElementTree.fromstring('<barline location="right"><bar-style>light-heavy</bar-style></barline>'))
    lower = ElementTree.fromstring(ElementTree.tostring(upper))
    lower.remove(lower.find('direction'))
    lower.find('attributes/clef/sign').text = 'F'
    lower.find('attributes/clef/line').text = '4'
    for note in lower.findall('note'):
        note.find('pitch/octave').text = '3'
        note.find('stem').text = 'up'
    ElementTree.SubElement(score, 'part', id='P2').append(lower)
    return ElementTree.tostring(score, encoding='unicode')


SHORT_RESPONSES = ((1, 'p', 0), (2, 'mf', 0), (3, 'sfz', 0), (3, 'sfz', 1), (4, 'sfz', 1), (4, 'ff', 3))


def render(score: str, font: str, *, short: bool = False) -> np.ndarray:
    """Use the same images for the reader tests and the standalone package."""
    import verovio
    from tools.verovio_synth import _render_svg_to_grey

    toolkit = verovio.toolkit()
    options = dict(font=font, adjustPageHeight=True, adjustPageWidth=True, breaks='none',
                   header='none', footer='none', spacingLinear=0.25 if short else 0.5,
                   spacingNonLinear=0.5, pageMarginTop=150)
    if short:
        options['svgViewBox'] = True
    toolkit.setOptions(options)
    if not toolkit.loadData(score):
        raise ValueError('Verovio could not read the test score.')
    svg = toolkit.renderToSVG(1)
    if not short:
        return _render_svg_to_grey(svg, 1200)
    # Render at 20 pixels per staff space. Keep the margins of a full page.
    width = float(ElementTree.fromstring(svg).get('viewBox').split()[2])
    image = _render_svg_to_grey(svg, round(width * 20 / 18))
    return np.pad(image, ((100, 150), (80, 2550 - 80 - image.shape[1])), constant_values=255)


class EngravedMarkingsTest(unittest.TestCase):
    def check(self, font, group, marks, *, pitch='C5', stem='down'):
        score = _score(group, marks, pitch=pitch, stem=stem)
        source = musicxml_to_parts(io.StringIO(score))[0]
        grey = render(score, font)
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

    def test_marks_near_the_top_line(self):
        from tools.verovio_synth import SMUFL_FONTS

        # The top line can separate a note or a long stem from the symbol above it.
        for font in SMUFL_FONTS:
            for pitch, stem, group in (('G4', 'up', 'articulations'), ('E5', 'down', 'articulations'),
                                       ('E5', 'down', 'ornaments')):
                with self.subTest(font=font, pitch=pitch, group=group):
                    self.check(font, group, _GROUPS[group], pitch=pitch, stem=stem)

    def test_sforzando_without_lyrics(self):
        from tools.verovio_synth import SMUFL_FONTS

        score = _response(4, 'sfz', 0)
        source = musicxml_to_parts(io.StringIO(score))[0]
        for font in SMUFL_FONTS:
            with self.subTest(font=font):
                grey = render(score, font, short=True)
                staves = drawn_check.find_staves(grey)
                systems = drawn_check.find_systems(grey, staves)
                page = drawn_check.read_page(*drawn_check.clean_page(grey, staves, systems))
                self.assertEqual(len(page['notes']), 8)
                self.assertEqual(page['words'], [])
                assert_marking_roundtrip(source, page['parts'])

    def test_short_responses(self):
        from tools.verovio_synth import SMUFL_FONTS

        for font in SMUFL_FONTS:
            for beats, level, onset in SHORT_RESPONSES:
                with self.subTest(font=font, beats=beats, level=level, onset=onset):
                    score = _response(beats, level, onset)
                    source = musicxml_to_parts(io.StringIO(score))[0]
                    grey = render(score, font, short=True)
                    staves = drawn_check.find_staves(grey)
                    self.assertEqual(len(staves), 2)
                    systems = drawn_check.find_systems(grey, staves)
                    self.assertEqual(systems, [[0, 1]])
                    page = drawn_check.read_page(*drawn_check.clean_page(grey, staves, systems))
                    self.assertEqual(len(page['notes']), 2 * beats)
                    self.assertEqual(len(page_marks(page)), 1)
                    self.assertEqual(page['opening_meter'], (beats, 4, None))
                    assert_marking_roundtrip(source, page['parts'])
                    xml = musicxml_to_parts(io.StringIO(page['musicxml']))[0]
                    assert_marking_roundtrip(source, xml)
                    abc = to_abc(page['parts'], names=page['names'])
                    parsed = parse_abc(abc, strict_meter=True, strict_note_durs=True)
                    assert_roundtrip(source, parsed)
                    assert_abc_markings(source, parsed)

    def test_key_signatures(self):
        from tools.verovio_synth import SMUFL_FONTS

        fields = ('step', 'octave', 'alter', 'voice', 'onset', 'length')

        def notes(parts):
            return [[tuple(note[k] for k in fields) for bar in part for note in bar['notes']]
                    for part in parts]

        for fifths in range(-7, 8):
            score = _response(4, 'mf', 1, fifths=fifths)
            source = musicxml_to_parts(io.StringIO(score))[0]
            for font in SMUFL_FONTS:
                with self.subTest(font=font, fifths=fifths):
                    grey = render(score, font, short=True)
                    staves = drawn_check.find_staves(grey)
                    systems = drawn_check.find_systems(grey, staves)
                    page = drawn_check.read_page(*drawn_check.clean_page(grey, staves, systems))
                    self.assertEqual(page['staff_keys'], [fifths, fifths])
                    self.assertEqual(len(page['notes']), 8)
                    xml = musicxml_to_parts(io.StringIO(page['musicxml']))[0]
                    for parts in (page['parts'], xml):
                        self.assertEqual([p[0]['key'] for p in parts], [fifths, fifths])
                        self.assertEqual(notes(parts), notes(source))
                        assert_marking_roundtrip(source, parts)
                    abc = to_abc(page['parts'], names=page['names'])
                    parsed = parse_abc(abc, strict_meter=True, strict_note_durs=True)
                    assert_roundtrip(source, parsed)
                    assert_abc_markings(source, parsed)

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
