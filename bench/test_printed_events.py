"""Check that the engraving test reports changes to a written note in each export."""
from copy import deepcopy
from xml.etree import ElementTree as ET

import pytest

from bench.printed_events import compare_exports
from bench.test_abc_roundtrip import build_synthetic_fixtures, parse_abc
from scorereader.abc_export import to_abc
from scorereader.music import musicxml


def _fixture():
    _, parts, _, _, _ = build_synthetic_fixtures()[0]
    return musicxml(parts), parse_abc(to_abc(parts))


def test_chords_and_ties_match_the_printed_notes():
    xml, abc = _fixture()
    stats = compare_exports(xml, xml, abc)
    assert stats['expected'] == len(ET.fromstring(xml).findall('.//note/pitch'))
    assert stats['expected'] == stats['xml'] == stats['abc']
    assert stats['extra_xml'] == stats['extra_abc'] == 0


@pytest.mark.parametrize('change', ['voice', 'duration', 'natural', 'pitch', 'grace'])
def test_report_a_change_in_one_format(change):
    xml, abc = _fixture()
    tree = ET.fromstring(xml)
    note = tree.find('.//note')
    if change == 'voice':
        note.find('voice').text = '2'
    elif change == 'duration':
        note.find('duration').text = str(int(note.findtext('duration')) + 1)
    elif change == 'natural':
        ET.SubElement(note, 'accidental').text = 'natural'
    elif change == 'grace':
        extra = deepcopy(note)
        ET.SubElement(extra, 'grace')
        tree.find('.//measure').append(extra)
    else:
        note.find('pitch/step').text = 'A'
    stats = compare_exports(xml, ET.tostring(tree, encoding='unicode'), abc)
    assert stats['abc'] == stats['expected']
    assert stats['extra_xml'] > 0


def test_report_an_extra_natural_in_abc():
    xml, abc = _fixture()
    event = next(iter(abc['voices'].values()))['bars'][0]['events'][0]
    event['notes'][0]['accidental'] = 'natural'
    stats = compare_exports(xml, xml, abc)
    assert stats['xml'] == stats['expected']
    assert stats['abc'] == stats['expected'] - 1
    assert stats['extra_abc'] == 1
