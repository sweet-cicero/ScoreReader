"""Collect event geometry for a local experiment with printed directions on development scans."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from bench import reserved_pages
from bench.compare_markings import _distance, _has_assignment
from scorereader import cli, dynamics, headnet
from scorereader.markings import ACCIDENTAL_ALTERS


def development_pages(cases: list[dict]) -> dict[tuple[Path, int], int]:
    """Keep each hymn, its files and all copies in one group. Exclude each group that contains a kit score."""
    reserved = reserved_pages.index()
    for case in cases:
        if reserved.get(Path(case['pdf']).resolve(), frozenset()).intersection(case['pages']):
            raise ValueError('The development set contains a reserved page.')
    parent = {}

    def root(key):
        while parent.setdefault(key, key) != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    documents = {}
    for case in cases:
        path = Path(case['pdf']).resolve()
        if path not in documents:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
            documents[path] = digest.digest()
        a, b = sorted((root(('file', documents[path])), root(('hymn', case['base_id']))))
        parent[b] = a
    excluded = {root(('hymn', c['base_id'])) for c in cases if c['in_kit']}
    groups = sorted({root(('file', key)) for key in documents.values()} - excluded)
    numbers = {group: i for i, group in enumerate(groups)}
    return {(Path(c['pdf']).resolve(), p): numbers[group] for c in cases
            if (group := root(('hymn', c['base_id']))) in numbers for p in c['pages']}


def matches(labels: list[dict], detections: list[dict]) -> dict[int, int]:
    """Match only unique, mutual nearest neighbors. Do not use the rule or reference event to resolve a tie."""
    candidates = defaultdict(list)
    reverse = defaultdict(list)
    for i, label in enumerate(labels):
        position = {k: label[k] for k in ('mark', 'x', 'y', 'x2', 'size') if k in label}
        for j, detection in enumerate(detections):
            distance = _distance(position, detection, True)
            if distance <= 1:
                candidates[i].append((distance, j))
                reverse[j].append((distance, i))

    def best(pairs):
        ordered = sorted(pairs)
        if len(ordered) == 1 or ordered[0][0] < ordered[1][0]:
            return ordered[0][1]
        return None

    return {i: j for i in candidates if (j := best(candidates[i])) is not None and best(reverse[j]) == i}


def geometry(staves, bars):
    """Keep staff lines and event positions. Omit pitches, words and page images."""
    result = []
    for staff, line in enumerate(staves):
        rows = line['rows']
        events = [[int(p.bar), int(p.voice), float(p.onset), float(p.length), float(p.x), bool(p.rest)]
                  for p in dynamics._anchors(bars.get(staff, ()))]
        result.append(dict(center=float(rows[2]), space=float(rows[4] - rows[0]) / 4,
                           left=float(line['x0']), right=float(line['x1']), system=int(line['system']),
                           events=events))
    return result


def examples(labels, ready, size, result):
    from bench.audit_markings import _source_position

    marks = list(result.get('dynamics', ())) + list(result.get('markings', ())) if result else []
    found = matches(labels, [_source_position(m, ready, size) for m in marks])
    rows = []
    for i, label in enumerate(labels):
        m = marks[found[i]] if i in found else None
        item = {'mark': label['mark']}
        if not _has_assignment(label):
            item['status'] = 'incomplete'
        elif m is None:
            item['status'] = 'unmatched'
        else:
            fields = ('staff', 'bar', 'voice', 'onset', 'placement', 'end_bar', 'end_onset')
            item.update(status='matched', symbol={k: float(m[k]) for k in ('x', 'y', 'x2') if k in m},
                        target={k: label[k] for k in fields if k in label},
                        rule={k: m[k] for k in fields if k in m})
        rows.append(item)
    return rows


def collect(path: Path, pages: list[int], labels: dict[int, list], group: int) -> list[dict]:
    """Use the hymn reader to carry keys, clefs and ties. Capture geometry before the direction rules run."""
    sizes = cli._pdf_page_sizes(path, min(pages), max(pages))
    read, attach = cli.read_one, dynamics.attach
    sig = inspect.signature(read)
    records = {}

    def capture(*args, **kwargs):
        inputs = sig.bind(*args, **kwargs).arguments
        page = inputs['page']
        if page not in labels:
            return read(*args, **kwargs)
        record = records[page] = dict(group=group, staves=[])

        def remember(staves, bars, marks):
            record['staves'] = geometry(staves, bars)
            return attach(staves, bars, marks)

        with patch.object(dynamics, 'attach', remember):
            response = read(*args, **kwargs)
        ready = inputs['looked'][1]
        record['labels'] = examples(labels[page], ready, sizes[page], response[2])
        return response

    with tempfile.TemporaryDirectory() as folder, patch.object(cli, 'read_one', capture):
        status, _ = cli.read_hymn([path], Path(folder), pages=','.join(map(str, pages)),
                                  drawing='off', notation='western')
    if status:
        raise RuntimeError(f'The hymn reader returned {status} for {path}.')
    for page, truth in labels.items():
        if page not in records:
            records[page] = dict(group=group, staves=[], labels=examples(truth, None, None, None))
    return [records[p] for p in sorted(records)]


def inputs(reference: Path):
    from bench.test_abc_e2e import _load_dev_manifests

    cases = [c for split in _load_dev_manifests().values() for c in split]
    eligible = development_pages(cases)
    selected = {}
    with reference.open(encoding='utf-8') as stream:
        for line in stream:
            page = json.loads(line)
            key = (Path(page['pdf']).resolve(), page['page'])
            if key not in eligible:
                continue
            if key in selected:
                raise ValueError('The reference contains a duplicate development page.')
            marks = [m for m in page['marks'] if m['mark'] not in ACCIDENTAL_ALTERS]
            if marks:
                selected[key] = marks
    for case in cases:
        path = Path(case['pdf']).resolve()
        labels = {p: selected.pop((path, p)) for p in case['pages'] if (path, p) in selected}
        if labels:
            yield path, case['pages'], labels, eligible[path, next(iter(labels))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if headnet.weights() is not None:
        parser.error('Set SCOREREADER_HEADNET=off to exclude the shipped note models.')
    jobs = list(inputs(args.references))
    if not jobs:
        parser.error('No direction labels match the eligible development scans.')
    counts = Counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as output:
        for i, job in enumerate(jobs, 1):
            for record in collect(*job):
                counts.update(m['status'] for m in record['labels'])
                print(json.dumps(record, allow_nan=False), file=output, flush=True)
            print(f'{i}/{len(jobs)} {dict(counts)}', flush=True)


if __name__ == '__main__':
    main()
