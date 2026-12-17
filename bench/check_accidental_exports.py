"""Check PDF pitch labels at the events that MusicXML and ABC export.

The PDF labels supply the sign, pitch, alteration and target coordinates.
The reader supplies only a route from the page coordinates to each exported event.
This check does not independently establish the time or voice of that event.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
import re
from xml.etree import ElementTree


def _xml_signs(text):
    """Read explicit accidentals and pitch alterations on the same XML note."""
    signs = defaultdict(Counter)
    for i, part in enumerate(ElementTree.fromstring(text).findall('part')):
        divisions = 1
        for j, measure in enumerate(part.findall('measure')):
            cursor = onset = Fraction(0)
            for el in measure:
                if el.tag == 'attributes':
                    divisions = int(el.findtext('divisions') or divisions)
                elif el.tag in ('forward', 'backup'):
                    cursor += Fraction(int(el.findtext('duration')), divisions) * (-1 if el.tag == 'backup' else 1)
                elif el.tag == 'note' and el.find('grace') is None:
                    if el.find('chord') is None:
                        onset = cursor
                        cursor += Fraction(int(el.findtext('duration')), divisions)
                    mark = el.findtext('accidental')
                    if mark:
                        route = (i, j, int(el.findtext('voice') or '1'), onset)
                        pitch = (mark, el.findtext('pitch/step'), int(el.findtext('pitch/octave')),
                                 Fraction(el.findtext('pitch/alter') or '0'))
                        signs[route][pitch] += 1
    return signs


def _abc_signs(parsed):
    """Read explicit prefixes on ABC notes. A single voice can omit the voice number."""
    signs = defaultdict(Counter)
    voices = parsed['voices']
    for name, voice in voices.items():
        match = re.fullmatch(r'P(\d+)(?:V(\d+))?', name)
        if not match:
            raise ValueError(f'Unknown ABC voice {name!r}.')
        part, number = int(match[1]) - 1, int(match[2]) if match[2] else None
        for j, bar in enumerate(voice['bars']):
            for event in bar['events']:
                for note in event['notes']:
                    if 'accidental' in note:
                        pitch = note['accidental'], note['step'], note['octave'], note['alter']
                        signs[part, j, number, event['onset']][pitch] += 1
    return signs


def _routes(page):
    """Index the reader's proposed note locations without using the decoded pitch."""
    systems = defaultdict(dict)
    for staff in page['vec_staves']:
        systems[staff['system']][staff['number']] = staff['lines']
    for i, part in enumerate(page['parts']):
        for j, bar in enumerate(part):
            staves = systems[bar.get('system')]
            # An ison can use a separate part on the same printed staff.
            lines = next(iter(staves.values())) if len(staves) == 1 else staves.get(i)
            if not lines:
                continue
            for note in bar['notes']:
                if not note.get('accidental') or 'place' not in note or 'x' not in note:
                    continue
                y = lines[2] - note['place'] * (lines[-1] - lines[0]) / 8
                yield note['x'], y, (i, j, note['voice'], note['onset'])


def compare(labels: list, page: dict, parsed_abc: dict) -> tuple[Counter, list]:
    """Consume each explicit sign once in each export, including notes in a chord."""
    xml_signs, abc_signs = _xml_signs(page['musicxml']), _abc_signs(parsed_abc)
    counts = Counter(labels=len(labels))
    errors = []
    locations = list(_routes(page))
    for label in labels:
        x, y, size = label['target_x'], label['target_y'], label['size']
        # Adjacent line and space pitches differ by one eighth of the staff height.
        near = [(abs(left - x) + abs(top - y), k, key) for k, (left, top, key) in enumerate(locations)
                if abs(left - x) <= 0.2 * size and abs(top - y) < 0.0625 * size]
        if not near:
            counts['unrouted'] += 1
            errors.append(dict(label=label, error='No marked note at the printed position.'))
            continue
        _, index, route = min(near)
        locations.pop(index)
        expected = label['mark'], label['step'], label['octave'], label['alter']
        part, bar, voice, onset = route
        abc_route = (part, bar, None, onset)
        actual = {'xml': xml_signs[route], 'abc': abc_signs[abc_route if abc_route in abc_signs else route]}
        failed = {}
        for name, pitches in actual.items():
            if pitches[expected]:
                counts[name] += 1
                pitches[expected] -= 1
            else:
                failed[name] = [list(map(str, pitch)) for pitch in pitches.elements()]
        if failed:
            errors.append(dict(label=label, route=[part, bar, voice, str(onset)], observed=failed))
        else:
            counts['both'] += 1
    return counts, errors
