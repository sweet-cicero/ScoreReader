"""Compare both exports with the written events in the Verovio fixtures.

Keep ties separate, count every chord tone, and retain printed accidentals.
These comparisons use the staff and voice numbers in the engraving inputs.
"""
from collections import Counter
from fractions import Fraction
import re
from xml.etree import ElementTree as ET

from bench.check_accidental_exports import _abc_notes


def _xml_notes(text: str, *, reference: bool = False) -> Counter:
    events = Counter()
    for part, source in enumerate(ET.fromstring(text).findall('part'), 1):
        divisions, key = 1, 0
        for bar, measure in enumerate(source.findall('measure')):
            cursor = onset = Fraction()
            for item in measure:
                if item.tag == 'attributes':
                    divisions = int(item.findtext('divisions', divisions))
                    key = int(item.findtext('key/fifths', key))
                    continue
                length = Fraction(int(item.findtext('duration', '0')), divisions)
                if item.tag in ('backup', 'forward'):
                    cursor += -length if item.tag == 'backup' else length
                if item.tag != 'note':
                    continue
                if item.find('grace') is not None:
                    onset, length = cursor, Fraction()
                elif item.find('chord') is None:
                    onset = cursor
                    cursor += length
                pitch = item.find('pitch')
                if pitch is None:
                    continue
                staff = int(item.findtext('staff', '1'))
                voice = int(item.findtext('voice', '1'))
                # The fixture uses voices 5 and 6 on staff 2. Each exported staff has its own part.
                if reference and staff == 2 and voice in (5, 6):
                    voice -= 4
                ties = {t.get('type') for t in item.findall('tie')}
                events[(part + staff - 1, bar, voice, onset, length, pitch.findtext('step'),
                        int(pitch.findtext('octave')), Fraction(pitch.findtext('alter', '0')),
                        'start' in ties, 'stop' in ties, item.findtext('accidental'), key)] += 1
    return events


def _abc_events(parsed: dict) -> Counter:
    events = Counter()
    for name, source in parsed['voices'].items():
        match = re.fullmatch(r'P(\d+)(?:V(\d+))?', name)
        if not match:
            raise ValueError(f'Unknown ABC voice {name!r}.')
        part, voice = int(match[1]), int(match[2] or 1)
        for bar, data in enumerate(source['bars']):
            for event in data['events']:
                for onset, grace, note in _abc_notes(event):
                    events[(part, bar, voice, onset, 0 if grace else event['length'], note['step'],
                            note['octave'], note['alter'], bool(note.get('tie_start')), bool(note.get('tie_stop')),
                            note.get('accidental'), data['key'])] += 1
    return events


def compare_exports(reference: str, xml: str, parsed: dict) -> dict:
    """Count exact matches, omissions, and extra notes in each format."""
    expected = _xml_notes(reference, reference=True)
    result = {'expected': sum(expected.values())}
    for name, actual in [('xml', _xml_notes(xml)), ('abc', _abc_events(parsed))]:
        result[name] = sum((expected & actual).values())
        result['extra_' + name] = sum((actual - expected).values())
        if actual != expected:
            result[name + '_differences'] = {
                'missing': [str(key) for key in (expected - actual).elements()],
                'extra': [str(key) for key in (actual - expected).elements()],
            }
    return result
