"""Read every requested page and check score markings after both exports.

Run with python -m bench.audit_markings out/oca-music out/antiochian-music --out out/marks.jsonl
The standard export checks compare each output with the reader.
Use --mark-reference to check dynamics, directions, and note symbols against independent page labels.
Use --pitch-reference to check printed pitches and local accidentals against independent PDF labels.
Use --key-reference to check key signatures, changes, and courtesy signatures against the printed signs.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import multiprocessing as mp
import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from functools import partial
from itertools import chain
from pathlib import Path

os.environ.setdefault('SCOREREADER_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import cv2
import numpy as np

from bench import reserved_pages
from bench.check_accidental_exports import compare as compare_pitches
from bench.check_mark_exports import compare as compare_marks
from bench.check_key_exports import compare as compare_keys
from bench.test_abc_roundtrip import (
    _parts_strict_flags, _xml_marks, assert_abc_markings, assert_marking_roundtrip, musicxml_to_parts, parse_abc,
)
from scorereader import cli
from scorereader.abc_export import to_abc
from scorereader.hymn import join_pages
from scorereader.markings import ACCIDENTAL_ALTERS
from scorereader.music import explode_voices, musicxml
from scorereader.page import MARGIN_X
from scorereader.reader import read_page
from scorereader.staves import line_y


def check_exports(parts: list, names: dict, xml: str | None = None, *, parsed_abc: dict | None = None) -> dict:
    """Check the exact printed marks, including time, part, and voice."""
    failures = {}
    try:
        restored = musicxml_to_parts(io.StringIO(xml if xml is not None else musicxml(parts, names=names)))[0]
        assert_marking_roundtrip(parts, restored)
    except Exception as exc:
        failures['musicxml'] = repr(exc)
    try:
        abc = to_abc(parts, names=names)
        strict_meter, _ = _parts_strict_flags(parts)
        parsed = parse_abc(abc, strict_meter=strict_meter, strict_note_durs=True)
        if parsed_abc is not None:
            parsed_abc.update(parsed)
        assert_abc_markings(parts, parsed)
    except Exception as exc:
        failures['abc'] = repr(exc)
    return failures


def _page_profiles(parts: list) -> list[Counter]:
    """Keep every printed mark in part and bar order."""
    return [Counter({(i, key): count for i, bar in enumerate(part) for key, count in _xml_marks(bar).items()})
            for part in parts]


def _join_profiles(parts: list, width: int) -> tuple[int, list[Counter], Counter]:
    """Predict the barlines for silent parts from the printed parts before the join."""
    length = max(map(len, parts), default=0)
    profiles = _page_profiles(parts)
    padding = Counter()
    if len(parts) < width or any(len(part) < length for part in parts):
        for i in range(length):
            present = [part[i] for part in parts if i < len(part)]
            for repeat in ('repeat_forward', 'repeat_backward'):
                if all(bar.get(repeat) for bar in present):
                    padding[i, ('barline', repeat)] = 1
        for marks in profiles:
            for key, count in marks.items():
                if key[1][0] == 'ending':
                    padding[key] = count
        for part, marks in zip(parts, profiles):
            marks.update({key: count for key, count in padding.items() if key[0] >= len(part)})
    return length, profiles, padding


def _same_profiles(source: list[Counter], actual: list[Counter], padding: Counter) -> bool:
    """Allow only the expected silent parts between the original parts."""
    if len(source) == len(actual):
        return source == actual
    pos = 0
    for marks in actual:
        if pos < len(source) and marks == source[pos]:
            pos += 1
        elif marks != padding:
            return False
    return pos == len(source)


def _checked_join(pages: list) -> tuple:
    """Check for lost marks before the export can hide a change in the joined parts."""
    width = max(len(page['parts']) for page in pages)
    expected = [_join_profiles(page['parts'], width) for page in pages]
    parts, names = join_pages(pages)
    total = sum(length for length, _, _ in expected)
    if len(parts) != width or any(len(part) != total for part in parts):
        raise ValueError(f'The joined score must have {width} parts and {total} bars per part.')
    offset = 0
    for length, source, padding in expected:
        actual = _page_profiles([part[offset:offset + length] for part in parts])
        if not _same_profiles(source, actual, padding):
            raise ValueError(f'The join changed marks in bars {offset} through {offset + length - 1}.')
        offset += length
    return parts, names


def _directions(parts: list) -> Counter:
    # A split can change the part and voice. Each direction must keep its bar and onset.
    return Counter((index, group, item['mark'], item['onset'], item.get('text'), item.get('placement'),
                    item.get('number', 1), item.get('pass_number'), bool(item.get('parentheses')))
                   for part in parts for index, bar in enumerate(part)
                   for group in ('dynamics', 'markings') for item in bar.get(group, ()))


def _note_marks(parts: list) -> Counter:
    """Track note and rest marks across changes to the part and voice numbers."""
    result = Counter()
    for part in parts:
        for index, bar in enumerate(part):
            holds = set()
            for field in ('notes', 'rests', 'graces'):
                for n in bar.get(field, ()):
                    rest = field == 'rests' or n.get('rest')
                    pitch = 'rest' if rest else (n.get('step'), n.get('octave'), n.get('alter', 0), field == 'graces')
                    key = index, n['onset'], pitch
                    if n.get('fermata') or n.get('shared_fermata'):
                        # Splitting a chord can copy the hold onto each part.
                        target = pitch if rest or field == 'graces' else 'note'
                        holds.add((n['onset'], target, n.get('voice', 1), bool(n.get('fermata_inverted'))))
                    for group in ('articulations', 'ornaments'):
                        for mark in n.get(group, ()):
                            result[key, mark, n.get('mark_placement', {}).get(mark)] += 1
                            if mark in n.get('mark_parentheses', ()):
                                result[key, mark, 'parentheses'] += 1
                    if n.get('accidental'):
                        result[key, n['accidental'], bool(n.get('parentheses'))] += 1
                    for item in n.get('accidental_marks', ()):
                        result[key, 'editorial', item['mark'], item['placement'], bool(item.get('parentheses'))] += 1
            for onset, target, _, inverted in holds:
                result[(index, onset, target), 'fermata', inverted] += 1
    return result


def check_split(parts: list, names: dict) -> dict:
    """Check the directions before and after the split. Check both exports of the split parts."""
    try:
        expected = _directions(parts)
        notes = _note_marks(parts)
        split, labels = explode_voices(parts, names)
        actual = _directions(split)
        failures = {f'split_{key}': value for key, value in check_exports(split, labels).items()}
        restored = _note_marks(split)
        added = restored - notes
        for key in list(added):
            # A single hold on a chord applies to all parts that sing the chord.
            if key[1] == 'fermata' and key[0][2] == 'note' and key in notes:
                del added[key]
        if notes - restored or added:
            failures['split_notes'] = f'Missing {notes - restored!r}. Added {added!r}.'
        if expected != actual:
            failures['split'] = f'Missing {expected - actual!r}. Added {actual - expected!r}.'
        return failures
    except Exception as exc:
        return {'split': repr(exc)}


def _source_position(mark: dict, ready: dict, size: tuple) -> dict:
    """Reverse the system shift and staff flattening before comparison with the printed page."""
    x, y = mark['x'], mark['y']
    strip = min(ready['places'], key=lambda p: max(p['top'] - y, y - p['bottom'], 0))
    dx = strip['left'] - MARGIN_X
    orig = []
    for i in strip['staves']:
        staff = ready['staves'][i]
        column = max(staff['left'], min(x + dx, staff['right']))
        orig.extend(line_y(points, column) for points in staff['lines'])
    rows = np.ravel(strip['lines'])
    dy = np.interp(y, rows, np.sort(orig) - rows)
    h, w = ready['grey'].shape
    out = dict(mark, x=(x + dx) * size[0] / w, y=float(y + dy) * size[1] / h)
    if 'x2' in mark:
        out['x2'] = (mark['x2'] + dx) * size[0] / w
    out.pop('box', None)
    return out


def page_marks(result: dict) -> list[dict]:
    """Count each printed sign once, even when two voices share a notehead."""
    marks = list(result.get('dynamics', ())) + list(result.get('markings', ()))
    seen = set()
    staves = result.get('vec_staves') or (result.get('layers') or {}).get('staves', ())
    graces = (g for part in result.get('parts', ()) for bar in part for g in bar.get('graces', ()))
    notes = ((n, False) for n in result.get('notes', ()))
    for note, grace in chain(notes, ((g, True) for g in graces)):
        if note.get('staff') is None or not staves:
            continue
        staff = staves[note['staff']]
        rows = staff.get('rows', staff.get('lines'))
        pitch = {k: note[k] for k in ('step', 'octave', 'alter') if k in note}
        for item in note.get('accidental_marks', ()):
            y = rows[2] - note['place'] * (rows[4] - rows[0]) / 8
            marks.append(dict(pitch, mark=item['mark'], x=note['x'], y=y, staff=note['staff'], bar=note['bar'],
                              voice=note['voice'], onset=float(note['onset']), editorial=True,
                              placement=item['placement'], parentheses=bool(item.get('parentheses'))))
        kind = note.get('accidental')
        if not kind:
            continue
        key = (kind, note['staff'], note['x'], note.get('place'))
        # Two voices can share a notehead with either one printed sign or two separate signs.
        cue = note.get('ison') and 'ison_x' in note and 'ison_y' in note
        if cue:
            key = (kind, note['staff'], note['ison_x'], note['ison_y'])
        elif 'accidental_x' in note:
            key = (kind, note['staff'], note['accidental_x'], note['accidental_y'])
        if key in seen:
            continue
        seen.add(key)
        y = rows[2] - note.get('place', 0) * (rows[4] - rows[0]) / 8
        mark = dict(pitch, mark=kind, x=note['x'], y=y, staff=note['staff'], bar=note['bar'],
                    voice=note['voice'], onset=float(note['onset']))
        if grace:
            mark['grace'] = True
        if note.get('parentheses'):
            mark['parentheses'] = True
        if cue:
            # A printed ison letter can generate a sustained note below the staff.
            mark.update(ison=True, x=float(note['ison_x']), y=float(note['ison_y']))
        marks.append(mark)
    return marks


def _audit(job: tuple, *, split_voices: bool = False) -> dict:
    path, pages, mode, *reference = job
    pitch_pages = reference[0] if reference else {}
    mark_pages = reference[1] if len(reference) > 1 else {}
    key_pages = reference[2] if len(reference) > 2 else {}
    report = {'pdf': str(path), 'pages': [], 'errors': {}}
    if split_voices:
        report['split_voices'] = True
    groups = defaultdict(list)
    try:
        numbers = pages or cli.page_numbers(path, None)
        sizes = cli._pdf_page_sizes(path, min(numbers), max(numbers)) if path.suffix.lower() == '.pdf' else {}
    except Exception as exc:
        report['errors']['open'] = repr(exc)
        return report
    byz_state = None
    for number in numbers:
        row = {'page': number, 'mode': 'unread', 'marks': [], 'errors': {}}
        report['pages'].append(row)
        try:
            ready = None
            result = None if mode == 'scan' else cli.drawn(path, number, None)
            if result is None and mode == 'vector':
                row['mode'] = 'needs-fallback'
                continue
            if result is None and mode == 'auto':
                result = cli.drawn_byzantine(path, number, None, state_before=byz_state)
                if result is None and cli._is_digital_prose_page(path, number):
                    row['mode'] = 'prose'
                    continue
            if result is None:
                ready = cli.prepare(path, number, page_sizes=sizes)
                if ready is None:
                    raise OSError('Cannot render the page.')
                if not ready['staves'] and mode == 'auto':
                    result = cli.scanned_byzantine(path, number, None, grey=ready['grey'], state_before=byz_state)
                if result is None and not ready['staves']:
                    row['mode'] = 'no-staff'
                    continue
                if result is None:
                    result = read_page(ready['clean'], ready['places'])
                    cli.attach_pdf_lyrics(path, number, ready, result, page_idx=number - 1)
            if result.get('byzantine'):
                byz_state = result.get('byzantine_state') or byz_state
            row['mode'] = 'byzantine' if result.get('byzantine') else ('scan' if ready else 'vector')
            row['notes'] = len(result['notes'])
            marks = page_marks(result)
            source_position = None
            if row['mode'] == 'scan':
                size = sizes.get(number, ready['grey'].shape[::-1])
                source_position = partial(_source_position, ready=ready, size=size)
                marks = [source_position(mark) for mark in marks]
            row['marks'] = marks
            labels = pitch_pages.get(number) if row['mode'] in ('vector', 'scan') else None
            mark_labels = mark_pages.get(number)
            key_labels = key_pages.get(number)
            parsed_abc = {} if labels or mark_labels or key_labels else None
            row['errors'] = check_exports(result['parts'], result.get('names', {}), result['musicxml'],
                                          parsed_abc=parsed_abc)
            if row['mode'] == 'scan':
                # Verify the visible signs before the split creates one hold per singer.
                printed = Counter(bool(m.get('fermata_inverted')) for m in marks if m['mark'] == 'fermata')
                exported = Counter(f.get('type') == 'inverted'
                                   for f in ET.fromstring(result['musicxml']).iter('fermata'))
                if printed != exported:
                    row['errors']['fermatas'] = f'Printed {printed}. Exported {exported}.'
            if labels:
                row['pitch_check'] = dict(labels=len(labels))
                try:
                    row['pitch_check'], failures = compare_pitches(labels, result, parsed_abc,
                                                                  source_position=source_position)
                    if failures:
                        row['errors']['pitch_reference'] = failures
                except Exception as exc:
                    row['errors']['pitch_reference'] = repr(exc)
            if key_labels and row['mode'] == 'vector':
                row['key_check'] = dict(labels=len(key_labels))
                try:
                    row['key_check'], failures = compare_keys(key_labels, result, parsed_abc)
                    if failures:
                        row['errors']['key_reference'] = failures
                except Exception as exc:
                    row['errors']['key_reference'] = repr(exc)
            if mark_labels:
                row['mark_check'] = dict(labels=len(mark_labels))
                try:
                    row['mark_check'], failures = compare_marks(mark_labels, result, parsed_abc)
                    if failures:
                        row['errors']['mark_reference'] = failures
                except Exception as exc:
                    row['errors']['mark_reference'] = repr(exc)
            if split_voices:
                row['errors'].update(check_split(result['parts'], result.get('names', {})))
            if not any(result['parts']):
                row['mode'] = 'no-events'
                continue
            group = 'byzantine' if result.get('byzantine') else 'western'
            groups[group].append({k: result[k] for k in ('parts', 'names', 'key') if k in result})
        except Exception as exc:
            row['errors']['read'] = repr(exc)
        finally:
            # A classification error can hide every printed sign on a page.
            if pitch_pages.get(number) and 'pitch_check' not in row:
                count = len(pitch_pages[number])
                row['pitch_check'] = dict(labels=count, skipped=count)
                row['errors']['pitch_reference'] = f"Cannot check the printed pitches in mode {row['mode']}."
            if key_pages.get(number) and 'key_check' not in row:
                count = len(key_pages[number])
                row['key_check'] = dict(labels=count, skipped=count)
                row['errors']['key_reference'] = f"Cannot check key signatures in mode {row['mode']}."
            if mark_pages.get(number) and 'mark_check' not in row:
                count = len(mark_pages[number])
                row['mark_check'] = dict(labels=count, skipped=count)
                row['errors']['mark_reference'] = f"Cannot check the printed marks in mode {row['mode']}."
    for group, results in groups.items():
        if len(results) < 2:
            continue
        try:
            parts, names = _checked_join(results)
            failures = check_exports(parts, names)
            if split_voices:
                failures.update(check_split(parts, names))
            if failures:
                report['errors'][group] = failures
        except Exception as exc:
            report['errors'][group] = repr(exc)
    return report


def _jobs(inputs: list[Path], mode: str, *, images: bool = False) -> list:
    scores: dict[Path, set[int] | None] = {}
    extensions = cli._BATCH_SCORE_EXTS if images else ('.pdf',)
    for source in inputs:
        if source.is_file() and source.suffix == '.jsonl':
            for line in source.read_text().splitlines():
                item = json.loads(line)
                # A page list must never restrict a request for the entire score.
                pages = scores.setdefault(Path(item['pdf']), set())
                if pages is not None:
                    pages.add(int(item['page']))
        elif source.is_dir():
            for path in source.rglob('*'):
                if (path.suffix.lower() in extensions and not path.name.lower().endswith(cli._BATCH_SKIP_SUFFIXES)
                        and path.is_file()):
                    scores[path] = None
        elif source.is_file():
            scores[source] = None
        else:
            raise FileNotFoundError(source)
    protected = reserved_pages.index()
    jobs = []
    skipped = 0
    for path, requested in scores.items():
        excluded = protected.get(path.resolve()) if protected else None
        if excluded:
            numbers = requested if requested is not None else set(cli.page_numbers(path, None))
            skipped += len(numbers & excluded)
            requested = numbers - excluded
            # An empty list means all pages to _audit. Omit a fully reserved score instead.
            if not requested:
                continue
        jobs.append((path, sorted(requested or ()), mode))
    reserved_pages.omit(skipped)
    return sorted(jobs, key=lambda j: -j[0].stat().st_size)


def _reference_jobs(jobs: list, path: Path, kind: str) -> list:
    """Send only the labels for the current score to each worker."""
    scores = {job[0].resolve(): {} for job in jobs}
    with path.open(encoding='utf-8') as src:
        for line in src:
            row = json.loads(line)
            pages = scores.get(Path(row['pdf']).resolve())
            if pages is None:
                continue
            if row['page'] in pages:
                raise ValueError(f"Duplicate {kind} reference for {row['pdf']} page {row['page']}.")
            if kind in ('pitch', 'key'):
                pages[row['page']] = row['labels']
            else:
                pages[row['page']] = [m for m in row['marks'] if m['mark'] not in ACCIDENTAL_ALTERS]
    return [(*job, scores[job[0].resolve()]) for job in jobs]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mode', choices=['auto', 'vector', 'scan'], default='auto')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--images', action='store_true', help='Include score images in input directories.')
    parser.add_argument('--split-voices', action='store_true', help='Also check the exports of the split voices.')
    parser.add_argument('--mark-reference', type=Path,
                        help='Check dynamics, directions, and note symbols against page labels. Exclude accidentals.')
    parser.add_argument('--pitch-reference', type=Path,
                        help='Check vector and scan exports against PDF labels from bench.accidental_reference.')
    parser.add_argument('--key-reference', type=Path,
                        help='Check vector key signatures against PDF labels from bench.key_reference.')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Enable Python assertions for the export checks.')
    jobs = _jobs(args.sources, args.mode, images=args.images)
    if not jobs:
        parser.error('No input scores found.')
    references = [('pitch', args.pitch_reference), ('mark', args.mark_reference), ('key', args.key_reference)]
    for kind, path in references:
        jobs = _reference_jobs(jobs, path, kind) if path else [(*job, {}) for job in jobs]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    logging.getLogger('pdfminer').setLevel(logging.ERROR)
    cv2.setNumThreads(1)
    counts = Counter()
    with args.out.open('x', encoding='utf-8') as output, mp.Pool(args.jobs, maxtasksperchild=100) as pool:
        audit = partial(_audit, split_voices=args.split_voices)
        for i, report in enumerate(pool.imap_unordered(audit, jobs), 1):
            print(json.dumps(report, ensure_ascii=False), file=output, flush=True)
            counts['hymn_errors'] += bool(report['errors'])
            for page in report['pages']:
                counts[page['mode']] += 1
                counts['page_errors'] += bool(page['errors'])
                counts['marks'] += len(page['marks'])
                for kind in ('pitch', 'mark', 'key'):
                    for key, value in page.get(kind + '_check', {}).items():
                        counts[f'{kind}_{key}'] += value
            if not i % 100 or i == len(jobs):
                print(f'{i}/{len(jobs)} scores. {dict(counts)}', flush=True)
    return int(bool(counts['hymn_errors'] or counts['page_errors'] or counts['needs-fallback']
                    or counts['no-staff'] or counts['no-events']
                    or (args.mark_reference and not counts['mark_timed'])
                    or (args.key_reference and not counts['key_labels'])
                    or (args.pitch_reference and not counts['pitch_labels'])))


if __name__ == '__main__':
    sys.exit(main())
