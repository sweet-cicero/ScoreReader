"""Compare each printed key signature with the reader and both exports."""
from collections import Counter
import io

from bench.check_mark_exports import _staff_routes
from bench.test_abc_roundtrip import musicxml_to_parts


def _voices(index, part):
    ids = {int(note.get('voice', 1)) for bar in part for note in (*bar['notes'], *bar.get('rests', ()))}
    prefix = f'P{index + 1}'
    return [prefix] if len(ids) <= 1 else [f'{prefix}V{v}' for v in sorted(ids)]


def _key(bar, stage, *, exported=False):
    if stage == 'courtesy':
        bar = bar.get('courtesy_key', {})
    if stage == 'change' and exported and not bar.get('key_field'):
        return None
    return bar.get('key'), bar.get('key_accidentals', {}), [list(pt) for pt in bar.get('key_cancel', ())]


def _measure(part, staff, start, x, stage):
    """Use the printed positions of notes and rests. Do not use the recognized key."""
    if stage == 'opening':
        return start
    bars = [i for i, bar in enumerate(part) if i >= start and bar.get('system') == staff['system']]
    if stage == 'courtesy':
        return bars[-1] if bars else None
    if stage == 'change':
        for i in bars:
            positions = [event['x'] for event in (*part[i]['notes'], *part[i].get('rests', ())) if 'x' in event]
            if positions and max(positions) > x:
                return i if i > start and min(positions) > x else None
    return None


def compare(labels: list, page: dict, parsed_abc: dict) -> tuple[Counter, list]:
    """Use the clef position to select a staff. Never use the expected key to select a measure."""
    counts = Counter(labels=len(labels), signs=sum(len(label['signs']) for label in labels))
    routes = _staff_routes(page)
    xml = musicxml_to_parts(io.StringIO(page['musicxml']))[0]
    voices = parsed_abc.get('voices', {})
    staves = {s['index']: s for s in page.get('vec_staves', [])}
    seen = set()
    errors = []
    for label in labels:
        x, y = label['x'], label['center']
        candidates = [s['index'] for s in staves.values() if s['x0'] <= x <= s['x1']
                      and abs(y - s['lines'][2]) <= 0.5 * s['gap']
                      and abs(label['height'] - 4 * s['gap']) <= s['gap']]
        if len(candidates) != 1 or len(routes.get(candidates[0], ())) != 1:
            errors.append(dict(label=label, error='Cannot identify one staff and measure.'))
            continue
        staff = candidates[0]
        p, start = next(iter(routes[staff]))
        part = page['parts'][p]
        stage = label.get('stage', 'opening')
        bar = _measure(part, staves[staff], start, x, stage)
        position = (staff, bar, stage)
        if position in seen or bar is None or not 0 <= bar < len(part):
            errors.append(dict(label=label, error='Duplicate staff or missing measure.'))
            continue
        seen.add(position)
        names = _voices(p, part)
        actual = [_key(voices[name]['bars'][bar], stage, exported=True)
                  if name in voices and bar < len(voices[name]['bars']) else None for name in names]
        exported = _key(xml[p][bar], stage, exported=True) if p < len(xml) and bar < len(xml[p]) else None
        expected = label['fifths'], label.get('key_accidentals', {}), label.get('key_cancel', [])
        source = _key(part[bar], stage)
        read = page['keys'][staff] if stage == 'opening' else source[0]
        declared = stage != 'change' or part[bar - 1]['key'] != source[0] or part[bar].get('key_repeat', False)
        matched = dict(read=declared and read == expected[0] and source == expected, xml=exported == expected,
                       abc=all(key == expected for key in actual))
        counts.update(matched)
        if all(matched.values()):
            counts.update(both=1, matched_signs=len(label['signs']))
        else:
            errors.append(dict(label=label, staff=staff, part=p, measure=bar, read=read, source=source, xml=exported,
                               abc=dict(zip(names, actual))))
    return counts, errors
