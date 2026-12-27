"""Keep each printed natural in a change of key."""
from copy import deepcopy
import io
from xml.etree import ElementTree as ET

import pytest

from bench.test_abc_roundtrip import (
    assert_marking_roundtrip, assert_abc_markings, build_synthetic_fixtures, musicxml_to_parts, parse_abc,
)
from scorereader.abc_export import to_abc
from scorereader.music import _key_xml, explode_voices, musicxml


def _sample():
    _, parts, *_ = build_synthetic_fixtures()[0]
    parts[0][0]['key_cancel'] = [('B', 4), ('E', 5)]
    return parts


def test_keep_naturals_at_the_start_of_a_key_in_every_voice():
    parts = _sample()
    for group in [parts, explode_voices(deepcopy(parts))[0]]:
        xml = musicxml(group)
        root = ET.fromstring(xml)
        assert len(root.findall('.//key/cancel')) == len(group)
        for part in root.findall('part'):
            assert part.findtext('measure/attributes/key/cancel') == '-2'
            assert [el.text for el in part.findall('.//key-octave[@cancel="yes"]')] == ['4', '5']
        abc = to_abc(group)
        voices = 2 if group is parts else len(group)
        assert abc.count('"^Key B4♮"') == abc.count('"^Key E5♮"') == voices
        parsed = parse_abc(abc)
        restored = musicxml_to_parts(io.StringIO(xml))[0]
        assert_abc_markings(group, parsed)
        assert_marking_roundtrip(group, restored)
        assert all('key_cancel' not in part[1] for part in restored)
        with pytest.raises(AssertionError):
            assert_marking_roundtrip(group, musicxml_to_parts(io.StringIO(xml.replace('>4</key-octave>',
                                                                                     '>5</key-octave>')))[0])
        with pytest.raises(AssertionError):
            assert_abc_markings(group, parse_abc(abc.replace('"^Key E5♮"', '', 1)))


def test_cancel_only_the_second_flat():
    node = ET.fromstring(_key_xml(dict(key=-1, key_cancel=[('E', 5)])))
    assert node.findtext('cancel') == '-2'
    assert node.findtext('fifths') == '-1'
    assert node.find('key-octave').get('number') == '2'


def test_reject_an_invalid_order_of_naturals():
    with pytest.raises(ValueError):
        _key_xml(dict(key=0, key_cancel=[('A', 4), ('C', 5)]))
    parts = _sample()
    parts[0][0]['key_cancel'] = [('A', 4), ('C', 5)]
    with pytest.raises(ValueError):
        to_abc(parts)


@pytest.mark.parametrize('signature,text', [
    (dict(key=-2, key_cancel=[('F', 5)]), 'F5♮ B♭ E♭'),
    (dict(key=0, key_cancel=[('F', 5)]), 'F5♮'),
    (dict(key=2), 'F♯ C♯'),
])
def test_courtesy_key_follows_the_last_event_without_changing_its_pitch(signature, text):
    parts = _sample()
    parts[0][0]['courtesy_key'] = signature
    for group in [parts, explode_voices(deepcopy(parts))[0]]:
        xml = musicxml(group)
        for part in ET.fromstring(xml).findall('part'):
            first, second = part.findall('measure')
            assert first.findtext('attributes/key/fifths') == '1'
            assert first[-1].findtext('key/fifths') == str(signature['key'])
            assert second.findtext('attributes/key/fifths') == '1'
        restored = musicxml_to_parts(io.StringIO(xml))[0]
        assert_marking_roundtrip(group, restored)
        for part in restored:
            assert [b['key'] for b in part] == [1, 1]
            assert part[0]['courtesy_key'] == signature
            assert 'courtesy_key' not in part[1]
        abc = to_abc(group)
        label = f'"^Next key {text}"'
        assert abc.count(label + ' |') == (2 if group is parts else len(group))
        assert_abc_markings(group, parse_abc(abc))
        with pytest.raises(AssertionError):
            assert_abc_markings(group, parse_abc(abc.replace(label, '', 1)))
        broken = ET.fromstring(xml)
        bar = broken.find('part/measure')
        bar.remove(bar[-1])
        with pytest.raises(AssertionError):
            assert_marking_roundtrip(group, musicxml_to_parts(io.StringIO(ET.tostring(broken, encoding='unicode')))[0])


def test_keep_a_repeated_signature_in_the_same_system():
    parts = _sample()
    parts[0][1]['key_repeat'] = True
    for group in [parts, explode_voices(deepcopy(parts))[0]]:
        xml = musicxml(group)
        root = ET.fromstring(xml)
        for part in root.findall('part'):
            assert part.findall('measure')[1].findtext('attributes/key/fifths') == '1'
        assert_marking_roundtrip(group, musicxml_to_parts(io.StringIO(xml))[0])
        attributes = root.find('part').findall('measure')[1].find('attributes')
        attributes.remove(attributes.find('key'))
        with pytest.raises(AssertionError):
            assert_marking_roundtrip(group, musicxml_to_parts(io.StringIO(ET.tostring(root, encoding='unicode')))[0])
        abc = to_abc(group)
        assert abc.count('[K:G]') == (2 if group is parts else len(group))
        assert_abc_markings(group, parse_abc(abc))
        with pytest.raises(AssertionError):
            assert_abc_markings(group, parse_abc(abc.replace('[K:G]', '', 1)))
