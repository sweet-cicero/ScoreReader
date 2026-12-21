"""Compare complete PDF marking references with the events in both exported scores.

Use the page notes to map a staff and local bar to a part and measure.
Read the actual directions and note symbols only from MusicXML and ABC.
Use check_accidental_exports for pitch references.
For a hairpin at a barline, an optional end_boundary gives the preceding bar and its duration in quarters.
Count an equivalent release separately. Keep the exact comparison strict.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import io
from math import isclose
import re

from bench.compare_markings import DYNAMICS, _has_assignment
from bench.test_abc_roundtrip import _grace_events, musicxml_to_parts
from scorereader.dynamics import HAIRPINS
from scorereader.markings import DIRECTIONS


def _staff_routes(page):
    """Use notes with known staff and bar numbers. Do not infer a route from the mark under test."""
    if page.get('byzantine'):
        # The melody uses the first part. The bar numbers already count from the top of the page.
        return {staff: {(0, 0)} for staff in range(page['staves'])}
    sources = {id(n): item for n, item in zip(page.get('part_notes', ()), page.get('notes', ()), strict=True)}
    routes = defaultdict(set)
    for i, part in enumerate(page['parts']):
        for j, bar in enumerate(part):
            for note in (*bar['notes'], *bar.get('graces', ())):
                source = sources.get(id(note), note)
                if 'staff' in source and 'bar' in source and not source.get('ison'):
                    routes[source['staff']].add((i, j - source['bar']))
    # A silent choir can have a tempo or entrance instruction before its first sung note.
    staves = page.get('vec_staves') or page.get('layers', {}).get('staves', ())
    for k, staff in enumerate(staves):
        if routes[k] or staff.get('number') is None:
            continue
        i, system = staff['number'], staff['system']
        peers = [s for s in staves if s['system'] == system]
        if len(peers) != len(page['parts']) or i >= len(peers):
            continue
        part = page['parts'][i]
        first = next((j for j, bar in enumerate(part) if bar.get('system') == system), None)
        if first is None and system == 0 and part and 'system' not in part[0]:
            first = 0
        if first is not None:
            routes[k].add((i, first))
    return routes


def _note_marks(note, onset, grace=False):
    if note.get('fermata'):
        yield dict(mark='fermata', onset=onset, grace=grace, fermata_inverted=bool(note.get('fermata_inverted')))
    for group in ('articulations', 'ornaments'):
        for mark in note.get(group, ()):
            item = dict(mark=mark, onset=onset, placement=note.get('mark_placement', {}).get(mark))
            if mark == 'breath-mark-upbow':
                item.update(mark='breath-mark', shape='upbow')
            yield item


def _index(bars, voice=None):
    """Index one XML part or one ABC voice by measure, voice, and symbol."""
    result = defaultdict(list)
    for j, bar in enumerate(bars):
        for item in (*bar.get('markings', ()), *bar.get('dynamics', ())):
            result[j, voice or item['voice'], item['mark']].append(item)
        if voice is None:
            for group in ('notes', 'rests', 'graces'):
                for note in bar.get(group, ()):
                    for item in _note_marks(note, note['onset'], group == 'graces'):
                        result[j, note['voice'], item['mark']].append(item)
        else:
            for event in _grace_events(bar['events']):
                for item in _note_marks(event, event['onset']):
                    result[j, voice, item['mark']].append(item)
                for grace in event['graces']:
                    for item in _note_marks(grace, event['onset'], True):
                        result[j, voice, item['mark']].append(item)
    return result


def _matches(item, label, onset, xml):
    if not isclose(float(item['onset']), onset, rel_tol=0, abs_tol=1e-6):
        return False
    mark = label['mark']
    if mark == 'fermata':
        return all(key not in label or label[key] == item[key] for key in ('fermata_inverted', 'grace'))
    # ABC decorations and inline tempo fields have no side. Text annotations have a side.
    if (xml or item.get('placement')) and item.get('placement') != label['placement']:
        return False
    if 'shape' in label and item.get('shape') != label['shape']:
        return False
    if 'text' in label:
        text = label['text'] + (' ' + label['suffix'] if label.get('suffix') else '')
        if item.get('text', DIRECTIONS.get(mark)) != text:
            return False
    if 'pass_number' in label:
        number = item.get('pass_number')
        if not xml and mark == 'repeat':
            ordinal = re.match(r'(\d+)(?:(?:st|nd|rd|th)\b|:)', item.get('text', ''), re.I)
            number = int(ordinal[1]) if ordinal else None
        if number != label['pass_number']:
            return False
    return True


def _other_end(label, offset, bars):
    """Check both bar addresses of a printed release. Keep a stop before an ending or repeat."""
    boundary = label.get('end_boundary')
    if not boundary or label['mark'] not in HAIRPINS:
        return None
    bar, duration = boundary['bar'], boundary['quarters']
    j = offset + bar
    if not 0 <= j < len(bars) - 1 or bar < label['bar'] or duration <= 0:
        return None
    prior, following = bars[j:j + 2]
    if 'duration' in prior:
        actual = prior['duration']
    else:
        notes = [*prior['notes'], *prior.get('rests', ())]
        actual = max((n['onset'] + n['length'] for n in notes), default=0)
    if not isclose(float(actual), duration, rel_tol=0, abs_tol=1e-6):
        return None
    repeat = (prior.get('repeat_backward') or prior.get('ending_stop')
              or following.get('repeat_forward') or following.get('ending_start'))
    end = label['end_bar'], label['end_onset']
    if end == (bar + 1, 0):
        return 'repeat_release' if repeat else 'boundary', dict(label, end_bar=bar, end_onset=duration)
    if not repeat and end == (bar, duration):
        return 'boundary', dict(label, end_bar=bar + 1, end_onset=0)
    return None


def _consume(index, label, offset, xml):
    """Use each start, modifier, and stop at most once in this export."""
    bar = offset + label['bar']
    mark, voice = label['mark'], label['voice']
    starts = index[bar, voice, mark]
    for start in starts:
        if not _matches(start, label, label['onset'], xml):
            continue
        used = [(starts, start)]
        if mark in HAIRPINS:
            stops = index[offset + label['end_bar'], voice, mark + '-stop']
            stop = next((s for s in stops if s.get('number') == start.get('number')
                         and _matches(s, label, label['end_onset'], xml)), None)
            if not stop:
                continue
            used.append((stops, stop))
            if 'modifier' in label:
                modifiers = index[bar, voice, 'poco']
                expected = dict(label, mark='poco', text=label['modifier'])
                modifier = next((m for m in modifiers if _matches(m, expected, label['onset'], xml)), None)
                if not modifier:
                    continue
                used.append((modifiers, modifier))
        for items, item in used:
            items.remove(item)
        return True
    return False


def compare(labels: list, page: dict, parsed_abc: dict) -> tuple[Counter, list]:
    """Count complete events separately from labels that only identify a printed position."""
    routes = _staff_routes(page)
    restored = musicxml_to_parts(io.StringIO(page['musicxml']))[0]
    xml = [_index(part) for part in restored]
    abc, voices = {}, {}
    for i, part in enumerate(page['parts']):
        ids = {int(n.get('voice', 1)) for bar in part for n in (*bar['notes'], *bar.get('rests', ()))} or {1}
        for voice in ids:
            vid = f'P{i + 1}' if len(ids) == 1 else f'P{i + 1}V{voice}'
            voices[i, voice] = parsed_abc['voices'][vid]['bars']
            abc[i, voice] = _index(voices[i, voice], voice)

    counts = Counter()
    errors = []

    def count(key, label):
        counts[key] += 1
        if label['mark'] in DYNAMICS:
            counts['dynamic_' + key] += 1

    for label in labels:
        count('labels', label)
        if not _has_assignment(label):
            count('incomplete', label)
            continue
        count('timed', label)
        candidates = routes.get(label['staff'], ())
        if len(candidates) != 1:
            count('unrouted', label)
            errors.append(dict(label=label, error='The staff has no unique part and measure offset.'))
            continue
        part, offset = next(iter(candidates))
        missing, alternatives = [], {}
        route = part, label['voice']
        for name, index, bars in (('xml', xml[part], restored[part]), ('abc', abc.get(route), voices.get(route))):
            if index is not None and _consume(index, label, offset, name == 'xml'):
                count(name, label)
                continue
            missing.append(name)
            other = _other_end(label, offset, bars) if index is not None else None
            if other and _consume(index, other[1], offset, name == 'xml'):
                alternatives[name] = other[0]
        if missing:
            error = dict(label=label, part=part, measure=offset + label['bar'], missing=missing)
            if alternatives:
                error['alternatives'] = alternatives
                if len(alternatives) == len(missing) and len(set(alternatives.values())) == 1:
                    count(next(iter(alternatives.values())), label)
            errors.append(error)
        else:
            count('both', label)
    return counts, errors
