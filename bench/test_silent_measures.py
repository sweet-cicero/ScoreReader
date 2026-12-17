"""Check a treble entry after two blank measures."""
import io
from xml.etree import ElementTree as ET

from bench.test_abc_roundtrip import musicxml_to_parts, parse_abc
from scorereader import music, vector
from scorereader.abc_export import to_abc


def test_two_silent_measures_before_choir_entry():
    staves = [dict(x0=30, x1=550, lines=[top + i * 6 for i in range(5)], gap=6)
              for top in (80, 170)]
    lines = [dict(x=x, top=80, bottom=194) for x in (30, 140, 240, 340, 440, 540)]
    signs = [dict(kind='head whole', x=x, y=y, wide=6, size=24)
             for x in (80, 180, 280, 380, 480) for y in (92, 182) if y == 182 or x >= 280]
    signs.extend(dict(kind='dynamic ' + level, x=x, y=66, wide=6, size=24)
                 for level, x in [('f', 280), ('ff', 480)])
    result = vector._read(staves, signs, [], lines, [], [], '')
    assert [len(part) for part in result['parts']] == [5, 5]
    assert [m['pad_length'] for m in result['parts'][0][:2]] == [4, 4]
    assert [(m['mark'], m['bar'], m['onset']) for m in result['dynamics']] == [('f', 2, 0), ('ff', 4, 0)]
    for parts, names in [(result['parts'], result['names']), music.explode_voices(result['parts'], result['names'])]:
        xml = music.musicxml(parts, names=names)
        root = ET.fromstring(xml)
        measures = root.find('part').findall('measure')
        divisions = int(measures[0].findtext('attributes/divisions'))
        for measure in measures[:2]:
            assert measure.find('note/pitch') is None
            assert sum(int(tag.text) for tag in measure.findall('*/duration')) == 4 * divisions
        restored = musicxml_to_parts(io.StringIO(xml))[0][0]
        abc = parse_abc(to_abc(parts, names=names), strict_meter=False)['voices']['P1']['bars']
        assert all(b['duration'] == 4 and not b['pitched_events'] for b in abc[:2])
        for bars in (abc, restored):
            assert [(i, m['mark']) for i, bar in enumerate(bars) for m in bar.get('dynamics', [])] == [
                (2, 'f'), (4, 'ff')]
