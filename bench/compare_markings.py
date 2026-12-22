"""Compare independent page labels with the marks from bench.audit_markings.

Partial references can show missed marks. Only complete references can establish false positives.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from scorereader.dynamics import HAIRPINS, LEVELS, WORDS
from scorereader.markings import ACCIDENTAL_ALTERS

DYNAMICS = HAIRPINS | LEVELS | WORDS
EVENT_FIELDS = ('staff', 'bar', 'voice', 'placement', 'onset', 'end_bar', 'end_onset')


def _distance(ref: dict, mark: dict, scan: bool) -> float:
    if ref['mark'] != mark['mark']:
        return float('inf')
    # The reader reports the center of the notehead for a printed accidental.
    x, y = ref['x'], ref['y']
    if ref['mark'] in ACCIDENTAL_ALTERS:
        # The scan tolerance can include two notes of a chord. Check the printed pitch when available.
        for field in ('step', 'octave', 'alter'):
            if field in ref and field in mark and ref[field] != mark[field]:
                return float('inf')
        # A note can have both a prefix and an editorial sign of the same pitch.
        if 'grace' in ref and ref['grace'] != mark.get('grace', False):
            return float('inf')
        if ref.get('editorial', False) != mark.get('editorial', False):
            return float('inf')
        x, y = ref.get('target_x', x), ref.get('target_y', y)
    if ref['mark'] == 'fermata' and 'rest' in ref and ref['rest'] != mark.get('rest', False):
        return float('inf')
    if 'fermata_inverted' in ref and ref['fermata_inverted'] != mark.get('fermata_inverted', False):
        return float('inf')
    delta = max(abs(x - mark['x']), abs(y - mark['y']))
    if 'x2' in ref:
        if 'x2' not in mark:
            return float('inf')
        delta = max(delta, abs(ref['x2'] - mark['x2']))
    size = ref.get('size', 16)
    tolerance = max(2, size * (0.5 if scan else 0.20))
    for field in (*EVENT_FIELDS, 'ison', 'text', 'suffix', 'modifier', 'parentheses', 'pass_number', 'shape'):
        if field in ref and ref[field] != mark.get(field):
            return float('inf')
    return delta / tolerance


def _has_assignment(mark: dict) -> bool:
    """A printed position alone cannot verify the musical event in the export."""
    fields = ['staff', 'bar', 'voice', 'onset']
    if mark['mark'] not in ACCIDENTAL_ALTERS or mark.get('editorial'):
        fields.append('placement')
    if mark.get('editorial'):
        fields.append('parentheses')
    if mark['mark'] == 'metronome':
        fields.append('text')
    if mark['mark'] in HAIRPINS:
        fields.extend(('x2', 'end_bar', 'end_onset'))
    return all(mark.get(key) is not None for key in fields)


def compare(expected: list[dict], actual: list[dict], scan: bool = False) -> tuple[list, list]:
    """Find a one-to-one match. Reassign an earlier match when two marks share a candidate."""
    choices = []
    for ref in expected:
        distances = sorted((_distance(ref, mark, scan), j) for j, mark in enumerate(actual))
        choices.append([j for distance, j in distances if distance <= 1])
    used = {}

    def assign(i: int, seen: set) -> bool:
        for j in choices[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in used or assign(used[j], seen):
                used[j] = i
                return True
        return False

    misses = [ref for i, ref in enumerate(expected) if not assign(i, set())]
    extras = [m for j, m in enumerate(actual) if j not in used]
    return misses, extras


def evaluate(reference: Path, reports: list[Path], scope: str, output) -> Counter:
    pages = {}
    counts = Counter()
    run = 0
    for report in reports:
        with report.open() as stream:
            for line in stream:
                run += 1
                hymn = json.loads(line)
                if not hymn['pages']:
                    counts['empty_reports'] += 1
                    print(json.dumps(dict(pdf=hymn['pdf'], pages=[], hymn_errors=hymn['errors'])), file=output)
                for page in hymn['pages']:
                    key = (hymn['pdf'], page['page'])
                    if key not in pages or page['mode'] != 'needs-fallback':
                        pages[key] = (page, hymn['errors'], run)
    # Separate page tests cannot verify the export of the joined parts.
    groups = defaultdict(set)
    for (pdf, _), (page, _, run) in pages.items():
        if page['mode'] in ('vector', 'scan', 'byzantine'):
            group = 'byzantine' if page['mode'] == 'byzantine' else 'western'
            groups[pdf, group].add(run)
    for (pdf, group), runs in groups.items():
        if len(runs) > 1:
            counts['unverified_joins'] += 1
            print(json.dumps(dict(pdf=pdf, unverified_join=group)), file=output)
    seen = set()
    with reference.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = (row['pdf'], row['page'])
            if key in seen:
                raise ValueError(f'Duplicate reference for {key[0]} page {key[1]}.')
            seen.add(key)
            page, errors, _ = pages.pop(key, ({}, {}, None))
            coverage = row['coverage']
            if coverage not in ('complete', 'partial', 'unsupported', 'error'):
                raise ValueError(f'Unknown reference coverage {coverage!r}.')
            counts[coverage] += 1
            ready = page.get('mode') in ('vector', 'scan', 'byzantine')
            if not ready:
                counts['unread'] += 1
            if page.get('errors') or errors:
                counts['export_or_read_errors'] += 1
            actual = [m for m in page.get('marks', ()) if (m['mark'] in DYNAMICS) == (scope == 'dynamics')]
            expected = row['marks']
            incomplete = sum(not _has_assignment(mark) for mark in expected)
            counts['without_assignment'] += incomplete
            scan = page.get('mode') == 'scan'
            # Give a verified event priority over a less specific label at the same position.
            ordered = sorted(expected, key=_has_assignment, reverse=True) if incomplete else expected
            misses, extras = compare(ordered, actual, scan)
            counts['assigned_matches'] += len(expected) - incomplete - sum(map(_has_assignment, misses))
            # Measure detection separately. Keep both hairpin coordinates and the text of a tempo mark.
            if misses and any(any(k in m for k in EVENT_FIELDS) for m in expected):
                positions = [{k: v for k, v in m.items() if k not in EVENT_FIELDS} for m in expected]
                missing_positions, _ = compare(positions, actual, scan)
            else:
                missing_positions = misses
            counts['located'] += len(expected) - len(missing_positions)
            counts['expected'] += len(expected)
            counts['matched'] += len(expected) - len(misses)
            counts['missed'] += len(misses)
            counts['extra' if coverage == 'complete' else 'unverified'] += len(extras)
            if ready and not misses and not extras and coverage == 'complete' and not page['errors'] and not errors:
                counts['matched_pages'] += 1
                if not incomplete:
                    counts['exact_pages'] += 1
            if misses or extras or page.get('errors') or errors or not ready or (coverage == 'complete' and incomplete):
                print(json.dumps(dict(pdf=key[0], page=key[1], coverage=coverage, mode=page.get('mode'),
                                      missed=misses, unmatched=extras, without_assignment=incomplete,
                                      errors=page.get('errors'), hymn_errors=errors)),
                      file=output)
    counts['without_reference'] = len(pages)
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('reports', type=Path, nargs='+')
    parser.add_argument('--scope', choices=['dynamics', 'other'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with args.out.open('x') as output:
        counts = evaluate(args.reference, args.reports, args.scope, output)
    print(json.dumps(counts, indent=2))
    complete = counts['complete']
    return int(not complete or counts['exact_pages'] != complete or any(
        counts[k] for k in ('error', 'unsupported', 'partial', 'without_reference', 'unread',
                            'export_or_read_errors', 'empty_reports', 'unverified_joins')
    ))


if __name__ == '__main__':
    raise SystemExit(main())
