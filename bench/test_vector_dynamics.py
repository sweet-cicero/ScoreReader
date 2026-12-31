"""Check the dynamic marks that the PDF reader passes to the score."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scorereader import vector, vector_dynamics


def test_music_fonts() -> None:
    chars = []
    for font, codes in [
        ('Maestro', 'œœpPfFπ∏ƒÏß'), ('Petrucci', ['\uf070', '\uf0c4', 'π\uf0b9']),
        ('Anastasia', 'ßp'), ('NWC2STDA', 'fp'), ('Aloisen', '•\uf090'),
        ('Bravura', '\ue52c\ue52d\ue539\ue53a'), ('Leland', '\ue53e\ue53f'),
    ]:
        for text in codes:
            x = 20 * len(chars)
            chars.append(dict(fontname=font, text=text, matrix=(1, 0, 0, 1, 0, 0), y0=0, bottom=60,
                              x0=x, x1=x + 8, size=20))
    signs, _, _ = vector._signs(SimpleNamespace(chars=chars))
    marks = vector_dynamics.glyphs(signs)
    assert [m['mark'] for m in marks] == [
        'p', 'mp', 'f', 'mf', 'pp', 'ppp', 'ff', 'fff', 'sfz', 'p', 'ff', 'pp', 'p', 'f', 'p',
        'mp', 'mf', 'sfz', 'sfzp', 'crescendo', 'diminuendo',
    ]
    assert marks[-1]['x2'] - marks[-1]['x'] == 8


def test_toccata_crescendo() -> None:
    char = dict(fontname='ABCDEF+Toccata', text='c', matrix=(1, 0, 0, 1, 0, 0),
                y0=0, bottom=80, x0=20, x1=39.38, size=20)
    controls = [dict(char, x1=28), dict(char, fontname='Times'), dict(char, text='C'),
                dict(char, fontname='ToccataText'), dict(char, size=0)]
    signs, plain, _ = vector._signs(SimpleNamespace(chars=[char, *controls]))
    assert plain == controls
    mark, = vector_dynamics.glyphs(signs)
    assert (mark['mark'], mark['text']) == ('cresc.', 'cresc.')
    assert abs(mark['x'] - 29.69) < .01 and 77 < mark['y'] < 80
    assert 'x2' not in mark


def test_maestro_omicron() -> None:
    chars = [dict(fontname='ABCDEF+Maestro', text='\u039f', matrix=(1, 0, 0, 1, 0, 0),
                  y0=0, bottom=60, x0=x, x1=x + width, size=20) for x, width in [(0, 17.18), (30, 6)]]
    signs, _, _ = vector._signs(SimpleNamespace(chars=chars))
    assert [(m['mark'], m['x']) for m in vector_dynamics.glyphs(signs)] == [('mp', 8.59)]


def test_separate_letters() -> None:
    signs = [dict(kind='dynamic ' + ch, x=x, y=y, wide=8, size=20)
             for x, y, ch in [(30, 55, 'm'), (30, 125, 's'), (38, 55, 'p'), (38, 125, 'f'), (46, 125, 'z')]]
    assert [(m['mark'], m['x']) for m in vector_dynamics.glyphs(signs)] == [('mp', 38), ('sfz', 42)]


def test_performance_text() -> None:
    words = [dict(x0=i * 20, x1=i * 20 + 15, top=60, bottom=72, text=t)
             for i, t in enumerate(['F', 'the', 'dim', 'light', 'cresc.', 'decrescendo', 'dim.', '(mf)'])]
    marks, lyrics = vector_dynamics.text_marks(words)
    assert [m['mark'] for m in marks] == ['cresc.', 'decresc.', 'dim.', 'mf']
    assert [w['text'] for w in lyrics] == ['F', 'the', 'dim', 'light']
    spaced = [dict(x0=x, x1=x + 15, top=60, bottom=72, text=t)
              for x, t in [(20, 'and'), (80, 'dim'), (140, 'the'), (200, 'eyes')]]
    assert vector_dynamics.text_marks(spaced) == ([], spaced)
    spaced[1]['fontname'] = 'Times-Italic'
    assert vector_dynamics.text_marks(spaced)[0][0]['mark'] == 'dim.'
    syllables = [dict(x0=x, x1=x + 22, top=60, bottom=72, text=t)
                 for x, t in [(95, 'Cres'), (137, 'cens,'), (179, 'and')]]
    assert vector_dynamics.text_marks(syllables) == ([], syllables)
    syllables[0]['text'] = 'Cres.'
    assert vector_dynamics.text_marks(syllables)[0][0]['mark'] == 'cresc.'


def test_hairpin_paths() -> None:
    lines = [dict(pts=[(10, 90 + i), (70, y + i)]) for y in (86, 94) for i in (0, 0.1, 0.2)]
    lines.extend([dict(pts=[(10, 120), (70, 115)]), dict(pts=[(10, 122), (70, 117)])])
    lines.extend([dict(pts=[(90, 140), (160, 143)]), dict(pts=[(90, 149), (160, 146)])])
    lines.extend([dict(pts=[(180, 80), (189, 77)]), dict(pts=[(180, 80.6), (188.4, 82)])])
    curves = [
        dict(pts=[(30, 22), (80, 26), (30, 30)], linewidth=3.2, stroke=True),
        dict(pts=[(20, 50), (60, 46), (60, 47), (30, 50.5), (60, 54), (60, 55), (20, 51)], fill=True),
        dict(pts=[(10, 120), (50, 125), (10, 130)], path=[('c',)]),
    ]
    marks = vector_dynamics.hairpins(SimpleNamespace(lines=lines, curves=curves))
    assert [(m['mark'], m['x'], m['x2']) for m in marks] == [
        ('crescendo', 10, 70), ('crescendo', 20, 60), ('diminuendo', 30, 80), ('diminuendo', 90, 160),
    ]


def test_skewed_hairpins() -> None:
    # Rotation shifts the open ends horizontally. One arm can be steeper than the other.
    lines = [dict(pts=[(20, 22), (156, 31)]), dict(pts=[(21, 45.5), (156, 31)]),
             dict(pts=[(30, 86), (150, 91)]), dict(pts=[(31.8, 96), (150, 91)]),
             dict(pts=[(45, 150), (165, 146)]), dict(pts=[(45, 150), (166.9, 156)])]
    marks = vector_dynamics.hairpins(SimpleNamespace(lines=lines, curves=[]))
    assert [m['mark'] for m in marks] == ['diminuendo', 'diminuendo', 'crescendo']
    assert (marks[0]['x'], marks[0]['x2']) == (20.5, 156)
    assert marks[2]['x2'] == 165.95


if __name__ == '__main__':
    test_music_fonts()
    test_toccata_crescendo()
    test_separate_letters()
    test_performance_text()
    test_hairpin_paths()
    test_skewed_hairpins()
    print('All vector dynamics tests passed.')
