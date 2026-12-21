"""Check PDF pitch labels at the events that MusicXML and ABC export.

The PDF labels supply the sign, pitch, alteration and target coordinates.
The reader links the page coordinates to each exported event.
Use labels with a staff, bar, voice, and onset to check the event assignment.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
import re
from xml.etree import ElementTree


def _grace_route(route, order):
    """Keep each grace note separate from its main note and the other grace notes."""
    order[route] += 1
    return (*route, order[route])


def _editorial(item):
    return 'editorial', item['mark'], item['placement'], bool(item.get('parentheses'))


def _prefix(mark, parentheses):
    return ('parenthesized', mark) if parentheses else mark


def _xml_signs(text):
    """Read explicit accidentals and pitch alterations on the same XML note."""
    signs = defaultdict(Counter)
    order = Counter()
    for i, part in enumerate(ElementTree.fromstring(text).findall('part')):
        divisions = 1
        for j, measure in enumerate(part.findall('measure')):
            cursor = onset = Fraction(0)
            for el in measure:
                if el.tag == 'attributes':
                    divisions = int(el.findtext('divisions') or divisions)
                elif el.tag in ('forward', 'backup'):
                    cursor += Fraction(int(el.findtext('duration')), divisions) * (-1 if el.tag == 'backup' else 1)
                elif el.tag == 'note':
                    voice = int(el.findtext('voice') or '1')
                    if el.find('grace') is not None:
                        route = _grace_route((i, j, voice, cursor), order)
                    else:
                        if el.find('chord') is None:
                            onset = cursor
                            cursor += Fraction(int(el.findtext('duration')), divisions)
                        route = (i, j, voice, onset)
                    kinds = [_prefix(item.text, item.get('parentheses') == 'yes') for item in el.findall('accidental')]
                    for item in el.findall('notations/accidental-mark'):
                        kinds.append(_editorial(dict(mark=item.text, placement=item.get('placement'),
                                                     parentheses=item.get('parentheses') == 'yes')))
                    for kind in kinds:
                        pitch = (kind, el.findtext('pitch/step'), int(el.findtext('pitch/octave')),
                                 Fraction(el.findtext('pitch/alter') or '0'))
                        signs[route][pitch] += 1
    return signs


def _abc_notes(event):
    for note in event.get('graces', ()):
        yield event['onset'], True, note
    for note in event['notes']:
        yield event['onset'], False, note
    for note in event.get('after_graces', ()):
        yield event['onset'] + event['length'], True, note


def _abc_signs(parsed):
    """Read explicit prefixes on ABC notes. A single voice can omit the voice number."""
    signs = defaultdict(Counter)
    order = Counter()
    voices = parsed['voices']
    for name, voice in voices.items():
        match = re.fullmatch(r'P(\d+)(?:V(\d+))?', name)
        if not match:
            raise ValueError(f'Unknown ABC voice {name!r}.')
        part, number = int(match[1]) - 1, int(match[2]) if match[2] else None
        for j, bar in enumerate(voice['bars']):
            for event in bar['events']:
                for onset, grace, note in _abc_notes(event):
                    route = (part, j, number, onset)
                    if grace:
                        route = _grace_route(route, order)
                    kinds = [_prefix(note['accidental'], note.get('parentheses'))] if 'accidental' in note else []
                    kinds.extend(_editorial(item) for item in note.get('accidental_marks', ()))
                    for kind in kinds:
                        pitch = kind, note['step'], note['octave'], note['alter']
                        signs[route][pitch] += 1
    return signs


def _shared_cue(page, note, route, y, source_position):
    """Find the printed cue that shares one accidental with a displaced melody note."""
    if source_position is None or 'unison_cue_x' not in note or len(route) != 4:
        return None
    part, bar, _, beat = route
    x = note['unison_cue_x']
    matches = []
    for i, name in page.get('names', {}).items():
        if name != 'Ison' or i == part or bar >= len(page['parts'][i]):
            continue
        for cue in page['parts'][i][bar]['notes']:
            if (cue.get('x') == x and cue.get('place') == note['place'] and cue['onset'] == beat
                    and cue.get('accidental') == note['accidental']):
                matches.append((i, bar, cue.get('voice', 1), beat))
    if len(matches) == 1:
        return source_position(dict(x=x, y=y))['x'], matches[0]


def _routes(page, source_position=None, *, include_event=False):
    """Index the reader's proposed note locations without using the decoded pitch."""
    order = Counter()
    systems = defaultdict(dict)
    for staff in page.get('vec_staves', ()):
        systems[staff['system']][staff['number']] = staff['lines']
    # The page note identifies the original sign position or the staff in the scan.
    original = {id(note): item for note, item in zip(page.get('part_notes', ()), page.get('notes', ()), strict=True)}
    for i, part in enumerate(page['parts']):
        for j, bar in enumerate(part):
            staves = systems[bar.get('system')]
            # An ison can use a separate part on the same printed staff.
            vector_rows = next(iter(staves.values())) if len(staves) == 1 else staves.get(i)
            graces = sorted(bar.get('graces', ()), key=lambda g: (g['onset'], g.get('x', 0)))
            for grace, heads in ((False, bar['notes']), (True, graces)):
                for note in heads:
                    route = (i, j, note.get('voice', 1), note['onset'])
                    if grace:
                        route = _grace_route(route, order)
                    items = note.get('accidental_marks', ())
                    if not (note.get('accidental') or items) or 'place' not in note or 'x' not in note:
                        continue
                    source = note if grace else original.get(id(note), {})
                    lines = vector_rows
                    if source_position is not None:
                        index = source.get('staff')
                        if index is None:
                            continue
                        lines = page['layers']['staves'][index]['rows']
                    if lines is None:
                        continue
                    y = lines[2] - note['place'] * (lines[-1] - lines[0]) / 8
                    cue = 'ison_x' in note and 'ison_y' in note
                    if cue:
                        location = note['ison_x'], note['ison_y'], route, None, None
                    elif source_position is not None:
                        point = source_position(dict(x=note['x'], y=y))
                        location = point['x'], point['y'], route, None, None
                    else:
                        location = note['x'], y, route, source.get('accidental_x'), source.get('accidental_y')
                    # Each printed sign needs its own location even when two signs share a note.
                    signs = [(location, False)] if note.get('accidental') else []
                    for item in items:
                        signs.append(((*location[:3], item.get('x'), item.get('y')), True))
                    for point, editorial in signs:
                        if include_event:
                            event = dict(staff=source.get('staff'), bar=source.get('bar'), voice=route[2],
                                         onset=float(route[3]), grace=grace, ison=cue, editorial=editorial)
                            if not editorial and 'unison_cue_x' in note:
                                event['shared_cue'] = _shared_cue(page, note, route, y, source_position)
                            yield point, event
                        else:
                            yield point


def compare(labels: list, page: dict, parsed_abc: dict, *, source_position=None) -> tuple[Counter, list]:
    """Consume each explicit sign once in each export, including notes in a chord."""
    xml_signs, abc_signs = _xml_signs(page['musicxml']), _abc_signs(parsed_abc)
    counts = Counter(labels=len(labels))
    errors = []
    locations = list(_routes(page, source_position, include_event=True))
    for label in labels:
        x, y, size = label['target_x'], label['target_y'], label['size']
        # Adjacent line and space pitches differ by one eighth of the staff height.
        near = []
        for k, ((left, top, key, sign_x, sign_y), event) in enumerate(locations):
            dx, dy = abs(left - x), abs(top - y)
            # A label can identify either printed head. Both parts must export the sign.
            if 'shared_cue' in event:
                if event['shared_cue'] is None:
                    continue
                dx = min(dx, abs(event['shared_cue'][0] - x))
            # Ison references use the text baseline. The reader uses the center of the text box.
            if any(bool(label.get(field)) != event[field] for field in ('ison', 'editorial')):
                continue
            if dx > 0.2 * size or dy >= (0.20 if event['ison'] else 0.0625) * size:
                continue
            if any(label[field] != value for field, value in event.items() if field in label):
                continue
            # Two voices can share a notehead. Use the sign position to separate them.
            distance = float('inf')
            if sign_x is not None and sign_y is not None and 'x' in label and 'y' in label:
                distance = abs(sign_x - label['x']) + abs(sign_y - label['y'])
            near.append((dx + dy, distance, k, key))
        if not near:
            counts['unrouted'] += 1
            errors.append(dict(label=label, error='No marked note matches the position and supplied event fields.'))
            continue
        _, _, index, route = min(near)
        _, event = locations.pop(index)
        kind = (_editorial(label) if label.get('editorial')
                else _prefix(label['mark'], label.get('parentheses')))
        expected = kind, label['step'], label['octave'], label['alter']
        part, bar, voice, onset, *grace_order = route
        if grace_order:
            counts['graces'] += 1
        routes = [route]
        if 'shared_cue' in event:
            routes.append(event['shared_cue'][1])
        failed = {}
        for name, signs in (('xml', xml_signs), ('abc', abc_signs)):
            for key in routes:
                abc_route = (*key[:2], None, *key[3:])
                pitches = signs[abc_route if name == 'abc' and abc_route in signs else key]
                target = expected
                if not pitches[target] and 'parentheses' not in label and not label.get('editorial'):
                    # A pitch-only reference may omit the shape of the sign.
                    target = (_prefix(label['mark'], True), *expected[1:])
                if pitches[target]:
                    pitches[target] -= 1
                else:
                    failed[name] = [list(map(str, pitch)) for pitch in pitches.elements()]
            if name not in failed:
                counts[name] += 1
        if failed:
            errors.append(dict(label=label, route=[part, bar, voice, str(onset), *grace_order], observed=failed))
        else:
            counts['both'] += 1
    return counts, errors
