"""The proofreading report: one HTML file that shows what was read, where it deserves a second look, and plays it.

`write_review()` writes <name>.review.html next to the other outputs of `read`, `hymn` and `folder` (--review). The
file holds everything it needs: its styles, its scripts, the pictures of the pages (base64), the notes to play and the
MusicXML/ABC to download, so it opens in any browser on a computer with no network. It reads what the reader gave and
changes nothing of it: it is made after every other output file was written.

What it shows:
  - each page as it was read (the clean page of a scan, or a picture of a PDF page made with pdftoppm) with every
    note placed on it, and callouts on the measures, notes and syllables that deserve human eyes:
      * a measure whose notes do not add up to its time signature (the pickup bar and a final bar that
        completes it are allowed),
      * a note that the reader was unsure of (its own confidence), a note far above or below the staff, a
        length that the bar check changed, a tie that carries over from the page before,
      * a syllable that Tesseract was unsure of, or a sung note with no syllable between notes that have one;
  - a list of these items, a map of all measures, and a player: a small choir synthesizer in WebAudio with a
    solo and mute switch for each part and voice, a tempo slider, and the words of every verse as they are sung.

Nothing here reaches the network: the file has no link to any other file or site.
"""
from __future__ import annotations

import base64
import html
import json
import struct
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

LOW_SURE = 65.0          # Tesseract confidence (0..100) under which a syllable is shown for a second look
VERY_LOW_SURE = 45.0     # ... and under which it is an amber item
NOTE_WARN = 0.80         # reader confidence (0..1) under which a note is an amber item
NOTE_INFO = 0.90         # ... and under which it is a blue item (the reader's confidences sit high: most notes > 0.94)
FAR_LEDGER = 9           # |place| (staff steps from the middle line) from which a note is far outside the staff
PREVIEW_DPI = 150        # the picture of a PDF page that was read from its drawing
DEFAULT_TEMPO = 84


# ---------------------------------------------------------------------------------------------------------------
# Small helpers

def _frac(value) -> Fraction:
    if isinstance(value, Fraction):
        return value
    try:
        return Fraction(value).limit_denominator(960)
    except (TypeError, ValueError):
        return Fraction(0)


def _b64url(data: bytes) -> str:
    """Base64 in the URL alphabet: the page holds no '//' at all (the script turns it back before use)."""
    return base64.urlsafe_b64encode(data).decode('ascii').rstrip('=')


def _png_size(data: bytes) -> tuple[int, int] | None:
    if len(data) >= 24 and data[:8] == b'\x89PNG\r\n\x1a\n':
        width, height = struct.unpack('>II', data[16:24])
        return int(width), int(height)
    return None


def _meter_len(meter) -> Fraction | None:
    if not meter:
        return None
    try:
        beats, beat_type = int(meter[0]), int(meter[1])
    except (TypeError, ValueError, IndexError):
        return None
    if beats <= 0 or beat_type <= 0:
        return None
    return Fraction(beats * 4, beat_type)


def _beat_unit(meter) -> Fraction:
    try:
        beat_type = int(meter[1])
        beats = int(meter[0])
    except (TypeError, ValueError, IndexError):
        return Fraction(1)
    if beat_type == 8 and beats in (6, 9, 12):
        return Fraction(3, 2)
    return Fraction(4, max(1, beat_type))


def _pitched(note: dict) -> bool:
    return not note.get('rest') and note.get('midi') is not None and int(note.get('voice', 1)) >= 1


def _lyric_entries(note: dict) -> list[tuple[int, str, str]]:
    out: list[tuple[int, str, str]] = []
    for item in note.get('lyrics') or ():
        try:
            verse, text = int(item[0]), str(item[1])
            syl = str(item[2]) if len(item) > 2 and item[2] else 'single'
        except (TypeError, ValueError, IndexError):
            continue
        if text.strip():
            out.append((verse, text, syl))
    if not out and note.get('lyric'):
        out.append((1, str(note['lyric']), str(note.get('syllabic') or 'single')))
    return out


def _pitch_name(note: dict) -> str:
    step = str(note.get('step') or '?')
    alter = int(note.get('alter') or 0)
    sign = {-2: '\u266d\u266d', -1: '\u266d', 0: '', 1: '\u266f', 2: '\u266f\u266f'}.get(alter, '')
    octave = note.get('octave')
    return f'{step}{sign}{octave if octave is not None else ""}'


# ---------------------------------------------------------------------------------------------------------------
# The time line of the whole score

def _bar_items(bar: dict) -> list[dict]:
    items = [n for n in (bar.get('notes') or ()) if isinstance(n, dict) and 'onset' in n and 'length' in n]
    items += [r for r in (bar.get('rests') or ()) if isinstance(r, dict) and 'onset' in r and 'length' in r]
    return items


def _bar_end(bar: dict, voice: int | None = None) -> Fraction:
    ends = [_frac(it['onset']) + _frac(it['length']) for it in _bar_items(bar)
            if voice is None or int(it.get('voice', 1)) == voice]
    return max(ends, default=Fraction(0))


def bar_meters(parts: list[list[dict]]) -> list:
    """The time signature in force at each bar of the score (None where no part shows one)."""
    count = max((len(part) for part in parts), default=0)
    per_part = []
    for part in parts:
        cur, own = None, []
        for bar in part:
            if bar.get('time') is not None:
                cur = bar['time']
            own.append(cur)
        per_part.append(own)
    out = []
    for number in range(count):
        out.append(next((own[number] for own in per_part if number < len(own) and own[number] is not None), None))
    return out


def timeline(parts: list[list[dict]]) -> list[dict]:
    """One entry per bar of the score: {'t': its start in quarter notes, 'len', 'unit' (the beat), 'meter'}."""
    meters = bar_meters(parts)
    count = len(meters)
    lengths: list[Fraction] = []
    for number in range(count):
        ends = []
        for part in parts:
            if number < len(part):
                end = _bar_end(part[number])
                if end <= 0 and part[number].get('pad_length'):
                    end = _frac(part[number]['pad_length'])
                ends.append(end)
        lengths.append(max(ends, default=Fraction(0)))
    filled = sorted(length for length in lengths if length > 0)
    fallback = filled[len(filled) // 2] if filled else Fraction(4)
    out, start = [], Fraction(0)
    for number in range(count):
        length = lengths[number]
        if length <= 0:
            length = _meter_len(meters[number]) or fallback
        out.append({'t': start, 'len': length, 'unit': _beat_unit(meters[number]) if meters[number] else Fraction(1),
                    'meter': meters[number]})
        start += length
    return out


# ---------------------------------------------------------------------------------------------------------------
# The tracks that the player plays

def _voices(part: list[dict]) -> list[int]:
    return sorted({int(n.get('voice', 1)) for bar in part for n in (bar.get('notes') or ()) if _pitched(n)})


def _part_clef(part: list[dict]) -> str | None:
    return next((bar.get('clef') for bar in part if bar.get('clef')), None)


def track_labels(parts: list[list[dict]], names: dict | None, byzantine: bool = False) -> list[tuple[int, int, str]]:
    """(part, voice, label) for every voice of every part that sings."""
    names = {int(k): v for k, v in (names or {}).items()}
    voices = [_voices(part) for part in parts]
    satb = None
    singing = [i for i in range(len(parts)) if names.get(i) != 'Ison']
    if (len(singing) == 2 and not any(names.get(i) for i in singing)
            and all(voices[i] == [1, 2] for i in singing)
            and (_part_clef(parts[singing[0]]) or 'G')[:1] == 'G' and (_part_clef(parts[singing[1]]) or 'F')[:1] in ('F', 'G')):
        satb = {(singing[0], 1): 'Soprano', (singing[0], 2): 'Alto', (singing[1], 1): 'Tenor', (singing[1], 2): 'Bass'}
    out = []
    for number, part in enumerate(parts):
        many = len(voices[number]) > 1
        for voice in voices[number]:
            if satb and (number, voice) in satb:
                label = satb[(number, voice)]
            elif names.get(number):
                label = names[number] + (f' \u00b7 Voice {voice}' if many else '')
            elif byzantine:
                label = 'Melody' + (f' \u00b7 Voice {voice}' if many else '')
            else:
                label = f'Staff {number + 1}' + (f' \u00b7 Voice {voice}' if many else '')
            out.append((number, voice, label))
    return out


def build_tracks(parts: list[list[dict]], names: dict | None, bars: list[dict],
                 byzantine: bool = False) -> list[dict]:
    """The notes to play, one track for each voice of each part: tied notes are one sound (across bar lines and
    pages), rests are silence."""
    tracks = []
    for number, voice, label in track_labels(parts, names, byzantine):
        notes = []
        for bar_no, bar in enumerate(parts[number]):
            if bar_no >= len(bars):
                break
            for note in bar.get('notes') or ():
                if _pitched(note) and int(note.get('voice', 1)) == voice:
                    notes.append((bars[bar_no]['t'] + _frac(note['onset']), _frac(note['length']), int(note['midi']), note))
        notes.sort(key=lambda item: (item[0], item[2]))
        events: list[list] = []
        open_ties: dict[int, int] = {}
        for start, length, midi, note in notes:
            if length <= 0:
                continue
            idx = open_ties.get(midi)
            if note.get('tie_stop') and idx is not None and events[idx][0] + events[idx][1] == start:
                events[idx][1] += length
            else:
                events.append([start, length, midi])
                idx = len(events) - 1
            if note.get('tie_start'):
                open_ties[midi] = idx
            else:
                open_ties.pop(midi, None)
        tracks.append({'label': label, 'part': number, 'voice': voice,
                       'ison': (names or {}).get(number) == 'Ison',
                       'events': [[float(s), float(d), m] for s, d, m in events]})
    return tracks


# ---------------------------------------------------------------------------------------------------------------
# Where each note is on its page

def _note_index(parts: list[list[dict]]) -> tuple[dict[int, tuple[int, int]], dict[int, int]]:
    where: dict[int, tuple[int, int]] = {}
    bar_of: dict[int, int] = {}
    for number, part in enumerate(parts):
        for bar_no, bar in enumerate(part):
            bar_of[id(bar)] = bar_no
            for note in bar.get('notes') or ():
                where[id(note)] = (number, bar_no)
    return where, bar_of


def _match_parts_notes(result: dict) -> list[dict | None]:
    """For each note of result['notes'], the same note in result['parts'] (by identity when the reader gave
    'part_notes', else by its staff, bar, onset and pitch)."""
    notes = result.get('notes') or []
    linked = result.get('part_notes')
    if linked is not None and len(linked) == len(notes):
        return list(linked)
    keyed: dict[tuple, dict] = {}
    for number, part in enumerate(result.get('parts') or []):
        for bar_no, bar in enumerate(part):
            for note in bar.get('notes') or ():
                if _pitched(note):
                    keyed.setdefault((number, bar_no, _frac(note['onset']), int(note['midi']),
                                      int(note.get('voice', 1))), note)
    names = result.get('names') or {}
    ison_part = next((int(k) for k, v in names.items() if v == 'Ison'), None)
    out: list[dict | None] = []
    for note in notes:
        part_no = ison_part if (note.get('ison') and ison_part is not None) else int(note.get('staff', 0) or 0)
        if note.get('midi') is None:
            out.append(None)
            continue
        key = (part_no, int(note.get('bar', 0) or 0), _frac(note.get('onset', 0)), int(note['midi']),
               int(note.get('voice', 1)))
        out.append(keyed.get(key))
    return out


def _scan_geometry(result: dict) -> dict | None:
    layers = result.get('layers') or {}
    staves = layers.get('staves')
    if not staves:
        return None
    space = float(layers.get('space') or 20.0)
    geo = []
    for st in staves:
        rows = [float(r) for r in st['rows']]
        geo.append({'top': rows[0], 'bottom': rows[-1], 'x0': float(st.get('x0', 0)), 'x1': float(st.get('x1', 0)),
                    'system': int(st.get('system', 0)), 'space': float(st.get('space', space))})
    return {'staves': geo, 'space': space, 'scale': 1.0,
            'bars': {int(k): sorted(float(x) for x in v) for k, v in (result.get('bars') or {}).items()}}


def _vector_geometry(result: dict, width: int | None) -> dict | None:
    vec = result.get('vec_staves') or []
    size = result.get('page_size')
    if not vec or not size or not width or float(size[0]) <= 0:
        return None
    scale = float(width) / float(size[0])
    geo, by_index = [], {}
    for st in vec:
        lines = [float(y) for y in st['lines']]
        entry = {'top': lines[0] * scale, 'bottom': lines[-1] * scale, 'x0': float(st['x0']) * scale,
                 'x1': float(st['x1']) * scale, 'system': int(st.get('system', 0)), 'space': float(st['gap']) * scale,
                 'mid': lines[2] * scale}
        by_index[int(st.get('index', len(geo)))] = len(geo)
        geo.append(entry)
    space = sorted(g['space'] for g in geo)[len(geo) // 2]
    return {'staves': geo, 'index': by_index, 'space': space, 'scale': scale,
            'bars': {int(k): sorted(float(x) * scale for x in v) for k, v in (result.get('bars') or {}).items()}}


def _note_xy(note: dict, kind: str, geo: dict | None) -> tuple[float, float, int] | None:
    """(x, y, staff) of a note on the picture of its page, or None when its place is not known."""
    if geo is None or note.get('x') is None:
        return None
    staff = int(note.get('staff', 0) or 0)
    if kind == 'scan':
        mark = note.get('mark') or {}
        if mark.get('y') is None or staff >= len(geo['staves']):
            return None
        return float(note['x']), float(mark['y']), staff
    if kind == 'vector':
        slot = geo['index'].get(staff)
        if slot is None:
            return None
        st = geo['staves'][slot]
        place = float(note.get('place', 0) or 0)
        return float(note['x']) * geo['scale'], st['mid'] - place * st['space'] / 2.0, slot
    return None


def _measure_box(points: list[tuple[float, float, int]], geo: dict) -> list[list[float]]:
    """The boxes of one bar on its page: from bar line to bar line, over the staves that hold its notes (one box for
    each system the bar is on)."""
    systems: dict[int, list] = {}
    for x, y, staff in points:
        systems.setdefault(geo['staves'][staff]['system'], []).append((x, y, staff))
    boxes = []
    for pts in systems.values():
        x0s, x1s, tops, bottoms = [], [], [], []
        for staff in sorted({p[2] for p in pts}):
            st = geo['staves'][staff]
            xs = [p[0] for p in pts if p[2] == staff]
            lo, hi = min(xs), max(xs)
            lines = geo['bars'].get(staff) or []
            left = max((bx for bx in lines if bx < lo - 0.2 * st['space']), default=None)
            right = min((bx for bx in lines if bx > hi + 0.2 * st['space']), default=None)
            x0s.append(left if left is not None else max(st['x0'], lo - 2.0 * st['space']))
            x1s.append(right if right is not None else min(st['x1'] or hi + 2 * st['space'], hi + 2.0 * st['space']))
            ys = [p[1] for p in pts if p[2] == staff]
            tops.append(min(st['top'], min(ys)) - 1.4 * st['space'])
            bottoms.append(max(st['bottom'], max(ys)) + 1.4 * st['space'])
        boxes.append([round(min(x0s), 1), round(min(tops), 1), round(max(x1s), 1), round(max(bottoms), 1)])
    return boxes


# ---------------------------------------------------------------------------------------------------------------
# The pictures of the pages

def pdf_preview(source: Path, page: int, dpi: int = PREVIEW_DPI, grey: bool = True) -> bytes | None:
    """A PNG picture of one page of a PDF (pdftoppm), or None."""
    try:
        with tempfile.TemporaryDirectory() as folder:
            stem = Path(folder) / 'preview'
            args = ['pdftoppm', '-r', str(dpi), '-f', str(page), '-l', str(page), '-singlefile', '-png']
            if grey:
                args.append('-gray')
            subprocess.run([*args, str(source), str(stem)], check=True, capture_output=True, timeout=120)
            path = Path(str(stem) + '.png')
            return path.read_bytes() if path.is_file() else None
    except (OSError, subprocess.SubprocessError):
        return None


def _image_png(path: Path, max_side: int = 2400) -> bytes | None:
    """The bytes of a page picture, made smaller when it is very large (a phone photo)."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    size = _png_size(data)
    if size is not None and max(size) <= max_side:
        return data
    try:
        import cv2  # noqa: PLC0415
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        scale = max_side / float(max(img.shape[:2]))
        if scale < 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode('.png', img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        return bytes(buf) if ok else None
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------------------------
# What deserves a second look

def _flag(flags: list, sev: str, kind: str, bar: int, t: Fraction, title: str, detail: str,
          page: int = -1, box=None, note_key: int | None = None) -> None:
    flags.append({'sev': sev, 'kind': kind, 'bar': int(bar), 't': float(t), 'title': title, 'detail': detail,
                  'page': int(page), 'box': box, 'note': note_key})


def measure_flags(parts: list[list[dict]], bars: list[dict], byzantine: bool = False) -> list[dict]:
    """Bars whose notes in some voice do not fill the time signature: [{'bar', 'part', 'voice', 'got', 'want'}].
    A short first bar is a pickup, and a short last bar that completes it is allowed. Without a time signature, the
    length that most bars have is the one that is wanted (when most bars agree)."""
    if byzantine or not bars:
        return []
    meters = [b['meter'] for b in bars]
    count = len(bars)
    ends_all = []
    for number in range(count):
        ends = [_bar_end(part[number]) for part in parts if number < len(part) and _bar_end(part[number]) > 0]
        if ends:
            ends_all.append(max(ends))
    common = None
    if ends_all and not any(meters):
        top = max(set(ends_all), key=ends_all.count)
        if len(ends_all) >= 4 and ends_all.count(top) >= 0.6 * len(ends_all):
            common = top
    out = []
    for number in range(count):
        want = _meter_len(meters[number]) or common
        if want is None:
            continue
        for part_no, part in enumerate(parts):
            if number >= len(part):
                continue
            bar = part[number]
            if not any(_pitched(n) for n in bar.get('notes') or ()):
                continue
            voices = sorted({int(it.get('voice', 1)) for it in _bar_items(bar) if int(it.get('voice', 1)) >= 1})
            lead_short = bool(voices) and Fraction(0) < _bar_end(bar, voices[0]) < want
            for voice in voices:
                got = _bar_end(bar, voice)
                if got == want or got <= 0:
                    continue
                if got < want and voice != voices[0] and not lead_short:
                    continue        # a second voice may sing only part of a bar
                if got < want and number == 0:
                    continue        # a pickup
                if got < want and number == count - 1 and count > 1:
                    first = _bar_end(part[0], voice) if part else Fraction(0)
                    if first < want and first + got == want:
                        continue    # the last bar completes the pickup
                out.append({'bar': number, 'part': part_no, 'voice': voice, 'got': got, 'want': want})
    return out


def _beats_text(value: Fraction) -> str:
    value = Fraction(value)
    if value.denominator == 1:
        whole = int(value)
        return f'{whole} beat' + ('' if whole == 1 else 's')
    return f'{float(value):g} beats'


def _syllable_sure(result: dict, syllables: list[dict] | None, page_no: int) -> dict[int, tuple[float, dict]]:
    """For the notes of a page whose syllable Tesseract read: id(note) -> (its confidence, the syllable)."""
    out: dict[int, tuple[float, dict]] = {}
    if not syllables:
        return out
    layers = result.get('layers') or {}
    space = float(layers.get('space') or 20.0)
    used: set[int] = set()
    rows = [s for s in syllables if 'sure' in s and s.get('text')]
    for note in result.get('notes') or ():
        entries = _lyric_entries(note)
        if not entries or note.get('x') is None:
            continue
        x = float(note['x'])
        best, best_d = None, 4.0 * space
        for idx, syl in enumerate(rows):
            if idx in used:
                continue
            text = str(syl.get('text', '')).strip()
            if not any(text == entry[1].strip() for entry in entries):
                continue
            mid = 0.5 * (float(syl.get('x0', x)) + float(syl.get('x1', x)))
            dist = abs(mid - x)
            if dist < best_d:
                best, best_d = idx, dist
        if best is not None:
            used.add(best)
            out[id(note)] = (float(rows[best]['sure']), rows[best])
    return out


# ---------------------------------------------------------------------------------------------------------------
# The report

def build_report(pages: list[dict], parts: list[list[dict]], names: dict | None, *, title: str,
                 play_parts: list[list[dict]] | None = None, play_names: dict | None = None,
                 byzantine: bool = False) -> dict:
    """Everything the report shows, as plain data.

    `pages`: one entry per page that was read, in order: {'result', 'kind' ('scan', 'vector', 'byzantine'),
    'png' (bytes of its picture or None), 'label', 'syllables' (what Tesseract read on it, optional),
    'first' (True for the first page)}. `parts`/`names`: the score as the pages were joined (the notes of the
    pages' results are the same objects). `play_parts`/`play_names`: the parts to play (the parts split into
    voices with --split-voices), when they differ."""
    bars = timeline(parts)
    where, bar_of = _note_index(parts)
    tracks = build_tracks(play_parts if play_parts is not None else parts,
                          play_names if play_parts is not None else names, bars, byzantine)
    flags: list[dict] = []
    out_pages: list[dict] = []
    bar_page: dict[int, int] = {}
    bar_points: dict[tuple[int, int], list] = {}
    note_flagged: set[int] = set()
    vis_by_id: dict[int, tuple[int, float, float, float]] = {}
    line_of: dict[int, tuple] = {}

    for page_no, page in enumerate(pages):
        result = page['result'] or {}
        kind = page.get('kind', 'scan')
        png = page.get('png')
        size = _png_size(png) if png else None
        if kind == 'scan':
            geo = _scan_geometry(result)
        elif kind == 'vector':
            geo = _vector_geometry(result, size[0] if size else None)
        else:
            geo = None
        if size is None:
            geo = None
        for part in result.get('parts') or ():
            for bar in part:
                global_bar = bar_of.get(id(bar))
                if global_bar is not None and any(_pitched(n) for n in bar.get('notes') or ()):
                    bar_page.setdefault(global_bar, page_no)
        linked = _match_parts_notes(result)
        sure_of = _syllable_sure(result, page.get('syllables'), page_no) if kind == 'scan' else {}
        radius = (geo['space'] * 0.72) if geo else 8.0
        vis = []
        first_bar_of_page = None
        for idx, note in enumerate(result.get('notes') or ()):
            pnote = linked[idx] if idx < len(linked) else None
            loc = where.get(id(pnote)) if pnote is not None else None
            if loc is None:
                continue
            part_no, global_bar = loc
            if first_bar_of_page is None or global_bar < first_bar_of_page:
                first_bar_of_page = global_bar
            start = bars[global_bar]['t'] + _frac(pnote['onset'])
            length = _frac(pnote['length'])
            xy = _note_xy(note, kind, geo)
            key = len(vis)
            if xy is not None:
                x, y, staff = xy
                bar_points.setdefault((page_no, global_bar), []).append((x, y, staff))
                vis_by_id[id(pnote)] = (page_no, x, y, radius)
                line_of[id(pnote)] = (page_no, geo['staves'][staff]['system'])
                vis.append({'x': round(x, 1), 'y': round(y, 1), 't': float(start), 'd': float(length),
                            'bar': global_bar, 'name': _pitch_name(pnote), 'part': part_no,
                            'voice': int(pnote.get('voice', 1))})
            else:
                line_of[id(pnote)] = (page_no, global_bar // 4)
            box = ([round(xy[0] - 1.5 * radius, 1), round(xy[1] - 1.5 * radius, 1),
                    round(xy[0] + 1.5 * radius, 1), round(xy[1] + 1.5 * radius, 1)] if xy is not None else None)
            note_ref = key if xy is not None else None
            where_txt = f'{_pitch_name(pnote)} in bar {global_bar + 1}'
            reasons = []
            conf = note.get('confidence')
            if conf is not None and kind == 'scan':
                conf = float(conf)
                mark = note.get('mark') or {}
                if conf < NOTE_INFO:
                    what = 'notehead'
                    if mark.get('sign') is not None:
                        what = 'notehead or its accidental'
                    elif note.get('agreed') or mark.get('dot'):
                        what = 'note length'
                    reasons.append(('warn' if conf < NOTE_WARN else 'info', f'Uncertain {what}',
                                    f'{where_txt}: the reader was {round(conf * 100)}% sure of this {what}.'))
            place = note.get('place', note.get('mark', {}).get('at') if note.get('mark') else None)
            if place is not None and abs(float(place)) >= FAR_LEDGER and not byzantine:
                reasons.append(('info', 'Far ledger-line note',
                                f'{where_txt} sits {abs(int(round(float(place))))} steps from the middle line; '
                                'check the pitch.'))
            if kind == 'scan' and note.get('agreed') and not any(r[1] == 'Uncertain note length' for r in reasons):
                if conf is not None and float(conf) < 0.9:
                    reasons.append(('info', 'Length adjusted to fit the bar',
                                    f'{where_txt}: the bar check changed how long this note is.'))
            if reasons:
                sev = 'warn' if any(r[0] == 'warn' for r in reasons) else 'info'
                head = reasons[0][1] if len(reasons) == 1 else reasons[0][1] + f' (+{len(reasons) - 1})'
                _flag(flags, sev, 'note', global_bar, start, head, ' '.join(r[2] for r in reasons),
                      page_no if box else -1, box, note_ref)
                note_flagged.add(id(pnote))
            sure = sure_of.get(id(note))
            if sure is not None and sure[0] < LOW_SURE:
                syl = sure[1]
                band = None
                layers = result.get('layers') or {}
                bands = layers.get('words') or []
                band_idx = syl.get('band', (None, None))[1] if isinstance(syl.get('band'), (tuple, list)) else None
                if band_idx is not None and 0 <= band_idx < len(bands):
                    band = bands[band_idx]
                lbox = None
                if band is not None and size is not None:
                    lbox = [round(float(syl.get('x0', 0)) - 4, 1), round(float(band['top']) - 4, 1),
                            round(float(syl.get('x1', 0)) + 4, 1), round(float(band['bottom']) + 4, 1)]
                elif box is not None:
                    lbox = [box[0], box[3], box[2], box[3] + 3 * radius]
                text = str(syl.get('text', ''))
                _flag(flags, 'warn' if sure[0] < VERY_LOW_SURE else 'info', 'lyric', global_bar, start,
                      f'Uncertain syllable \u201c{text}\u201d',
                      f'Tesseract was {round(sure[0])}% sure of the syllable \u201c{text}\u201d under {where_txt}.',
                      page_no if lbox else -1, lbox, note_ref)
        # A tie that goes on from the page before.
        if page_no > 0 and first_bar_of_page is not None and kind != 'byzantine':
            for part_no, part in enumerate(parts):
                if first_bar_of_page >= len(part):
                    continue
                for note in part[first_bar_of_page].get('notes') or ():
                    if _pitched(note) and note.get('tie_stop') and _frac(note.get('onset', 0)) == 0:
                        vis_n = vis_by_id.get(id(note))
                        box = None
                        if vis_n is not None:
                            _, x, y, r = vis_n
                            box = [round(x - 1.5 * r, 1), round(y - 1.5 * r, 1), round(x + 1.5 * r, 1), round(y + 1.5 * r, 1)]
                        _flag(flags, 'info', 'note', first_bar_of_page, bars[first_bar_of_page]['t'],
                              'Tie from the previous page',
                              f'{_pitch_name(note)} at the start of bar {first_bar_of_page + 1} is tied over the page '
                              'turn; check that both pages show the tie.', page_no if box else -1, box)
        out_pages.append({'label': page.get('label') or f'Page {page_no + 1}', 'kind': kind,
                          'w': size[0] if size else None, 'h': size[1] if size else None,
                          'img': _b64url(png) if png else None, 'notes': vis, 'r': round(radius, 1),
                          'overlay': geo is not None, 'boxes': []})

    # Boxes of the measures on their pages.
    bar_boxes: dict[int, tuple[int, list]] = {}
    for (page_no, global_bar), points in sorted(bar_points.items()):
        page = pages[page_no]
        result = page['result'] or {}
        kind = page.get('kind', 'scan')
        size = _png_size(page.get('png')) if page.get('png') else None
        geo = _scan_geometry(result) if kind == 'scan' else _vector_geometry(result, size[0] if size else None)
        if geo is None:
            continue
        boxes = _measure_box(points, geo)
        for box in boxes:
            out_pages[page_no]['boxes'].append({'bar': global_bar, 'box': box})
        bar_boxes.setdefault(global_bar, (page_no, boxes))

    # Measures that do not add up.
    by_bar: dict[int, list[dict]] = {}
    for item in measure_flags(parts, bars, byzantine=byzantine):
        by_bar.setdefault(item['bar'], []).append(item)
    track_name = {(t['part'], t['voice']): t['label'] for t in build_tracks(parts, names, bars, byzantine)}
    for global_bar, items in sorted(by_bar.items()):
        want = items[0]['want']
        bits = []
        for item in items:
            who = track_name.get((item['part'], item['voice']), f'Staff {item["part"] + 1}')
            how = 'short' if item['got'] < want else 'long'
            bits.append(f'{who} has {_beats_text(item["got"])} ({how})')
        over = any(item['got'] > want for item in items)
        heard = {_bar_end(part[global_bar], voice) for part in parts if global_bar < len(part)
                 for voice in _voices([part[global_bar]]) if _bar_end(part[global_bar], voice) > 0}
        hint = ''
        if len(heard) == 1 and len(items) > 1:
            hint = (' Every voice agrees, so a bar line or the time signature may have been misread.' if over else
                    ' Every voice agrees, so the time signature may have been misread.')
        page_no, boxes = bar_boxes.get(global_bar, (bar_page.get(global_bar, -1), []))
        box = boxes[0] if boxes else None
        _flag(flags, 'warn', 'measure', global_bar, bars[global_bar]['t'],
              f'Bar {global_bar + 1} ' + ('is overfull' if over and all(i['got'] > want for i in items)
                                          else 'does not add up' if over else 'is short'),
              f'The time signature wants {_beats_text(want)}: ' + '; '.join(bits) + '.' + hint,
              page_no if box else -1, box)

    # A sung note with no syllable between notes that have one (not in chant, where a syllable is often held over
    # several neumes).
    for part_no, part in enumerate(parts if not byzantine else []):
        if (names or {}).get(part_no) == 'Ison':
            continue
        seq = [(bars[b]['t'] + _frac(n['onset']), n, b) for b, bar in enumerate(part) if b < len(bars)
               for n in (bar.get('notes') or ()) if _pitched(n) and int(n.get('voice', 1)) == 1]
        seq.sort(key=lambda item: (item[0], -int(item[1]['midi'])))
        melody, last_t = [], None
        for item in seq:
            if item[0] != last_t:
                melody.append(item)
                last_t = item[0]
        sung = sum(1 for _, n, _ in melody if _lyric_entries(n))
        if sung < 4:
            continue
        in_slur = False
        for idx, (start, note, global_bar) in enumerate(melody):
            had = in_slur
            if note.get('slur_start'):
                in_slur = True
            if note.get('slur_stop'):
                in_slur = False
            if idx == 0 or idx == len(melody) - 1 or _lyric_entries(note):
                continue
            if note.get('tie_stop') or had or note.get('slur_stop'):
                continue
            before, after = melody[idx - 1][1], melody[idx + 1][1]
            prev_l, next_l = _lyric_entries(before), _lyric_entries(after)
            if not prev_l or not next_l:
                continue
            if any(syl in ('begin', 'middle') for _, _, syl in prev_l):
                continue        # a word goes on: this may be a melisma
            if before.get('slur_start') or before.get('tie_start'):
                continue
            vis_n = vis_by_id.get(id(note))
            box = None
            page_no = bar_page.get(global_bar, -1)
            if vis_n is not None:
                page_no, x, y, r = vis_n
                box = [round(x - 1.5 * r, 1), round(y - 1.5 * r, 1), round(x + 1.5 * r, 1), round(y + 4.5 * r, 1)]
            _flag(flags, 'info', 'lyric', global_bar, start, 'No syllable under a sung note',
                  f'{_pitch_name(note)} in bar {global_bar + 1} has no syllable, but the notes on both sides have '
                  'one.', page_no if box else -1, box)

    flags.sort(key=lambda f: (f['t'], {'measure': 0, 'note': 1, 'lyric': 2}[f['kind']]))
    for idx, item in enumerate(flags):
        item['id'] = idx

    # The words of every verse, line by line.
    lyric_track, best = None, 0
    for part_no, part in enumerate(parts):
        if (names or {}).get(part_no) == 'Ison':
            continue
        count = sum(1 for bar in part for n in (bar.get('notes') or ()) if _pitched(n) and _lyric_entries(n))
        if count > best:
            lyric_track, best = part_no, count
    verses: dict[int, list] = {}
    if lyric_track is not None:
        seen_t: set = set()
        for b, bar in enumerate(parts[lyric_track]):
            if b >= len(bars):
                break
            for note in sorted((n for n in (bar.get('notes') or ()) if _pitched(n)),
                               key=lambda n: (_frac(n['onset']), int(n.get('voice', 1)))):
                entries = _lyric_entries(note)
                if not entries:
                    continue
                start = bars[b]['t'] + _frac(note['onset'])
                for verse, text, syl in entries:
                    if (verse, start) in seen_t:
                        continue
                    seen_t.add((verse, start))
                    line = line_of.get(id(note), (bar_page.get(b, 0), b // 4))
                    verses.setdefault(verse, []).append((float(start), text.strip(), syl, line))
    lyrics = []
    for verse in sorted(verses):
        tokens = sorted(verses[verse], key=lambda item: item[0])
        lines, cur_key = [], None
        for start, text, syl, line in tokens:
            if not lines or line != cur_key or len(lines[-1]['tok']) >= 18:
                lines.append({'t0': start, 'tok': []})
                cur_key = line
            lines[-1]['tok'].append([start, text, 1 if syl in ('begin', 'middle') else 0])
        for idx, line in enumerate(lines):
            line['t1'] = lines[idx + 1]['t0'] if idx + 1 < len(lines) else float(bars[-1]['t'] + bars[-1]['len'])
        lyrics.append({'n': verse, 'lines': lines})

    total_notes = sum(1 for part in parts for bar in part for n in (bar.get('notes') or ()) if _pitched(n))
    unsure = len(note_flagged)
    high = 100.0 * (total_notes - unsure) / total_notes if total_notes else 100.0
    return {
        'title': title,
        'notation': 'byzantine' if byzantine else 'western',
        'summary': {'measures': len(bars), 'notes': total_notes, 'high': round(high, 1), 'flagged': len(flags),
                    'warn': sum(1 for f in flags if f['sev'] == 'warn'), 'pages': len(out_pages)},
        'tempo': DEFAULT_TEMPO,
        'bars': [{'t': float(b['t']), 'len': float(b['len']), 'unit': float(b['unit']),
                  'page': bar_page.get(i, -1),
                  'flag': next((f['sev'] for f in flags if f['bar'] == i and f['sev'] == 'warn'),
                               next((f['sev'] for f in flags if f['bar'] == i), None))}
                 for i, b in enumerate(bars)],
        'tracks': tracks,
        'pages': out_pages,
        'flags': flags,
        'lyrics': lyrics,
    }


def _js_json(value) -> str:
    """JSON that is safe inside a <script> element and holds no '//' (nor '<')."""
    text = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
    return (text.replace('/', '\\/').replace('<', '\\u003c').replace('>', '\\u003e')
            .replace('\u2028', '\\u2028').replace('\u2029', '\\u2029'))


def render_html(report: dict, musicxml_text: str | None, abc_text: str | None, name: str) -> str:
    images = []
    for page in report['pages']:
        images.append(page.pop('img', None))
    files = {
        'name': name,
        'musicxml': _b64url(musicxml_text.encode('utf-8')) if musicxml_text else None,
        'abc': _b64url(abc_text.encode('utf-8')) if abc_text else None,
    }
    summary = report['summary']
    title = html.escape(report['title'] or name).replace('/', '&#47;')
    pct = f'{summary["high"]:.1f}'
    flagged = summary['flagged']
    summary_html = (f'<span>{summary["measures"]} measures</span><span aria-hidden="true"> \u00b7 </span>'
                    f'<span>{summary["notes"]} notes</span><span aria-hidden="true"> \u00b7 </span>'
                    f'<span>{pct}% high-confidence</span><span aria-hidden="true"> \u00b7 </span>'
                    f'<strong class="{"has-flags" if flagged else "no-flags"}">'
                    f'{flagged} item{"" if flagged == 1 else "s"} flagged for quick review</strong>')
    page = _PAGE.replace('__TITLE__', title).replace('__SUMMARY__', summary_html)
    page = page.replace('__CSS__', _CSS).replace('__APP__', _APP)
    page = page.replace('__DATA__', _js_json(report)).replace('__IMAGES__', _js_json(images))
    page = page.replace('__FILES__', _js_json(files))
    return page


def write_review(out: Path, name: str, pages: list[dict], parts: list[list[dict]], names: dict | None, *,
                 title: str | None = None, musicxml_text: str | None = None, abc_text: str | None = None,
                 play_parts: list[list[dict]] | None = None, play_names: dict | None = None,
                 byzantine: bool = False) -> Path:
    """Writes <out>/<name>.review.html and returns its path. Reads `pages`/`parts`, never changes them."""
    if abc_text is None:
        try:
            from .abc_export import to_abc  # noqa: PLC0415
            import copy  # noqa: PLC0415
            src_parts = play_parts if play_parts is not None else parts
            src_names = play_names if play_parts is not None else names
            abc_text = to_abc(copy.deepcopy(src_parts), title or name, dict(src_names or {}))
        except Exception:
            abc_text = None
    report = build_report(pages, parts, names, title=title or name, play_parts=play_parts,
                          play_names=play_names, byzantine=byzantine)
    path = Path(out) / f'{name}.review.html'
    path.write_text(render_html(report, musicxml_text, abc_text, name), encoding='utf-8')
    return path


def page_entry(result: dict, out: Path, stem: str, source: Path | None, page: int, label: str,
               syllables: list[dict] | None = None) -> dict:
    """The page of a report for one read page: its kind and its picture (the clean page of a scan, a pdftoppm
    picture of a PDF page that was read from its drawing, or the image itself)."""
    if result.get('byzantine'):
        kind = 'byzantine'
    elif result.get('vector'):
        kind = 'vector'
    elif result.get('layers'):
        kind = 'scan'
    else:
        kind = 'vector'
    png = None
    clean = Path(out) / f'{stem}.clean.png'
    if kind == 'scan' and clean.is_file():
        png = _image_png(clean, max_side=100000)
    elif source is not None and source.suffix.lower() == '.pdf' and source.is_file():
        png = pdf_preview(source, page, grey=(kind != 'byzantine'))
    elif source is not None and source.suffix.lower() == '.png' and source.is_file():
        png = _image_png(source)
    return {'result': result, 'kind': kind, 'png': png, 'label': label, 'syllables': syllables}


def try_write_review(*args, **kwargs) -> Path | None:
    """write_review(), telling (not raising) what went wrong: the other outputs are written already."""
    try:
        path = write_review(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        print(f'ScoreReader: the review page could not be made ({type(exc).__name__}: {exc}).', file=sys.stderr)
        return None
    print(f'ScoreReader: review page written to {path}', file=sys.stderr)
    return path


# ---------------------------------------------------------------------------------------------------------------
# The page, its styles and its script (no '//' anywhere: no links, and only block comments in the script)

_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="generator" content="ScoreReader proofreading report">
<title>Proofread: __TITLE__</title>
<style>__CSS__</style>
</head>
<body>
<header class="top">
  <div class="masthead">
    <h1 id="title">__TITLE__</h1>
    <p class="summary" id="summary">__SUMMARY__</p>
  </div>
  <div class="transport" role="group" aria-label="Player">
    <button type="button" id="play" class="primary" aria-keyshortcuts="Space"><span class="icon" aria-hidden="true"></span><span class="lbl">Play</span></button>
    <div class="counter" aria-live="off"><span id="ctr-bar">Bar 1</span><span id="ctr-beat">Beat 1</span></div>
    <label class="tempo"><span>Tempo</span><input type="range" id="tempo" min="50" max="160" step="1" value="84"><output id="tempo-out" for="tempo">84</output><span class="unit">BPM</span></label>
  </div>
  <div class="downloads">
    <button type="button" id="dl-xml" class="quiet">Download .musicxml</button>
    <button type="button" id="dl-abc" class="quiet">Download .abc</button>
  </div>
</header>
<div class="lyrics" id="lyrics" aria-label="Words"></div>
<main class="layout">
  <section class="sheet" aria-label="Pages">
    <div class="viewbar">
      <div class="seg" role="radiogroup" aria-label="Show">
        <label><input type="radio" name="show" value="all" checked><span>Show all notes</span></label>
        <label><input type="radio" name="show" value="flagged"><span>Flagged only</span></label>
      </div>
      <label class="switch"><input type="checkbox" id="follow" checked><span>Follow playback</span></label>
      <p class="keys"><kbd>Space</kbd> play or pause <kbd>N</kbd> <kbd>P</kbd> next or previous item. Click a note or bar to play from there.</p>
    </div>
    <div id="pages"></div>
  </section>
  <aside class="side">
    <section class="panel" aria-labelledby="flags-h">
      <h2 id="flags-h">Flagged for review</h2>
      <ol id="flags" class="flags"></ol>
    </section>
    <section class="panel" aria-labelledby="mix-h">
      <h2 id="mix-h">Parts</h2>
      <ul id="mixer" class="mixer"></ul>
    </section>
  </aside>
</main>
<section class="map" aria-labelledby="map-h">
  <h2 id="map-h">Measure map</h2>
  <div id="grid" class="grid"></div>
</section>
<footer class="foot">Made by ScoreReader on this computer. This page works offline and sends nothing anywhere.</footer>
<script id="review-data">window.REVIEW_DATA = __DATA__;
</script>
<script id="review-files">window.REVIEW_PAGES = __IMAGES__;
window.REVIEW_FILES = __FILES__;
</script>
<script id="review-app">__APP__</script>
</body>
</html>
"""

_CSS = r"""
:root {
  --bg: #e6eaee;
  --surface: #ffffff;
  --surface-2: #f3f5f7;
  --line: #d3d9df;
  --ink: #15212c;
  --muted: #4f5d6b;
  --accent: #0c6e78;
  --accent-ink: #ffffff;
  --accent-soft: rgba(12, 110, 120, 0.14);
  --warn: #c77800;
  --warn-line: #f0a020;
  --warn-fill: rgba(245, 170, 40, 0.24);
  --info: #2c62c4;
  --info-line: #3f7be0;
  --info-fill: rgba(63, 123, 224, 0.16);
  --text-heading: 1.0625rem;
  --text-body: 0.9375rem;
  --text-sm: 0.8125rem;
  --radius: 10px;
  --ease: cubic-bezier(0.22, 1, 0.36, 1);
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body {
  margin: 0; background: var(--bg); color: var(--ink);
  font-family: "Inter", "Segoe UI", system-ui, -apple-system, "Helvetica Neue", Roboto, "Noto Sans", Arial, sans-serif;
  font-size: var(--text-body); line-height: 1.45; font-variant-numeric: tabular-nums;
}
button, input { font: inherit; color: inherit; }
h2 { font-size: var(--text-heading); margin: 0 0 10px; font-weight: 650; letter-spacing: -0.01em; }
.top {
  position: sticky; top: 0; z-index: 20; display: grid; gap: 10px 28px; align-items: center;
  grid-template-columns: minmax(0, 1fr) auto auto; padding: 14px 24px;
  background: rgba(255, 255, 255, 0.96); border-bottom: 1px solid var(--line);
  backdrop-filter: saturate(1.4) blur(6px);
}
.masthead { min-width: 0; }
.masthead h1 {
  margin: 0; font-size: clamp(1.4rem, 2.3vw, 1.95rem); line-height: 1.1; letter-spacing: -0.03em; font-weight: 750;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.summary { margin: 4px 0 0; color: var(--muted); font-size: var(--text-body); }
.summary strong.has-flags { color: var(--warn); }
.summary strong.no-flags { color: var(--accent); }
.transport { display: flex; align-items: center; gap: 18px; }
button {
  border: 1px solid var(--line); background: var(--surface); border-radius: 8px; padding: 7px 13px; cursor: pointer;
  transition: background-color 160ms var(--ease), border-color 160ms var(--ease), color 160ms var(--ease), transform 160ms var(--ease);
}
button:hover { border-color: #9aa7b4; }
button:active { transform: translateY(1px); }
button:focus-visible, input:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
button.primary { background: var(--accent); color: var(--accent-ink); border-color: var(--accent); font-weight: 650; min-width: 104px; }
button.primary:hover { background: #095961; }
button.quiet { background: var(--surface-2); }
button[disabled] { opacity: 0.45; cursor: not-allowed; }
#play .icon { display: inline-block; width: 0; height: 0; margin-right: 8px; vertical-align: -1px;
  border-left: 10px solid currentColor; border-top: 6px solid transparent; border-bottom: 6px solid transparent; }
#play.on .icon { width: 10px; height: 12px; border: 0; border-left: 3px solid currentColor; border-right: 3px solid currentColor; }
.counter { display: grid; line-height: 1.2; min-width: 74px; }
.counter span:first-child { font-weight: 650; }
.counter span:last-child { color: var(--muted); }
.tempo { display: flex; align-items: center; gap: 8px; color: var(--muted); }
.tempo input { width: 130px; accent-color: var(--accent); }
.tempo output { color: var(--ink); font-weight: 650; min-width: 2.2em; text-align: right; }
.downloads { display: flex; gap: 8px; }
.lyrics {
  position: sticky; top: var(--top-h, 84px); z-index: 15; padding: 10px 24px; background: var(--ink); color: #c9d3dc;
  min-height: 46px; display: grid; gap: 2px;
}
.lyrics:empty { display: none; }
.verse { display: flex; gap: 12px; align-items: baseline; font-size: var(--text-body); }
.verse .vn { color: #8fa1b2; min-width: 2.2em; }
.verse .vn:empty { display: none; }
.verse .words { unicode-bidi: plaintext; }
.tok { transition: color 140ms var(--ease); }
.tok.past { color: #ffffff; }
.tok.now { color: #ffcf5a; font-weight: 650; }
.layout { display: grid; grid-template-columns: minmax(0, 1fr) 340px; gap: 24px; padding: 20px 24px; align-items: start; }
.viewbar { display: flex; flex-wrap: wrap; align-items: center; gap: 12px 20px; margin-bottom: 14px; }
.seg { display: inline-flex; border: 1px solid var(--line); border-radius: 9px; overflow: hidden; background: var(--surface); }
.seg label { cursor: pointer; }
.seg input { position: absolute; opacity: 0; pointer-events: none; }
.seg span { display: block; padding: 6px 13px; transition: background-color 160ms var(--ease), color 160ms var(--ease); }
.seg input:checked + span { background: var(--ink); color: #fff; }
.seg input:focus-visible + span { outline: 2px solid var(--accent); outline-offset: -2px; }
.switch { display: inline-flex; align-items: center; gap: 7px; cursor: pointer; }
.switch input { accent-color: var(--accent); width: 16px; height: 16px; }
.keys { margin: 0; color: var(--muted); font-size: var(--text-sm); }
kbd { font: inherit; font-size: var(--text-sm); border: 1px solid var(--line); border-bottom-width: 2px; border-radius: 5px; padding: 0 5px; background: var(--surface); color: var(--ink); }
.page { margin: 0 0 22px; background: var(--surface); border-radius: var(--radius); box-shadow: 0 1px 2px rgba(20, 33, 44, 0.08), 0 6px 22px rgba(20, 33, 44, 0.07); overflow: hidden; }
.page figcaption { display: flex; justify-content: space-between; gap: 12px; padding: 9px 16px; border-bottom: 1px solid var(--line); color: var(--muted); }
.page figcaption b { color: var(--ink); font-weight: 650; }
.page svg { display: block; width: 100%; height: auto; background: #fff; }
.page .noimg { padding: 22px 16px; color: var(--muted); }
.note { fill: transparent; stroke: rgba(12, 110, 120, 0.55); stroke-width: 1.6; cursor: pointer; vector-effect: non-scaling-stroke;
  transition: fill 120ms var(--ease), stroke 120ms var(--ease); }
.note:hover { fill: var(--accent-soft); stroke: var(--accent); }
.note.on { fill: rgba(12, 160, 172, 0.45); stroke: #08a5b3; stroke-width: 2.6; filter: drop-shadow(0 0 4px rgba(8, 165, 179, 0.85)); }
.flagged-only .note:not(.on) { stroke: transparent; }
.flagged-only .note:hover { stroke: var(--accent); }
.mbox { fill: transparent; stroke: transparent; cursor: pointer; transition: fill 140ms var(--ease); }
.mbox:hover { fill: rgba(21, 33, 44, 0.04); }
.mbox.cur { fill: rgba(12, 110, 120, 0.06); stroke: rgba(12, 110, 120, 0.35); stroke-width: 1.4; vector-effect: non-scaling-stroke; }
.call { stroke-width: 2.4; vector-effect: non-scaling-stroke; cursor: pointer; rx: 8; }
.call.warn { fill: var(--warn-fill); stroke: var(--warn-line); }
.call.info { fill: var(--info-fill); stroke: var(--info-line); stroke-dasharray: 6 4; }
.call.done { opacity: 0.35; }
.call.sel { stroke-width: 3.6; }
.call.pulse { animation: pulse 1.4s var(--ease) 1; }
@keyframes pulse { 0% { stroke-width: 9; opacity: 1; } 50% { stroke-width: 3; } 100% { stroke-width: 3.6; } }
.side { position: sticky; top: calc(var(--top-h, 84px) + var(--lyr-h, 0px) + 16px); display: grid; gap: 18px;
  max-height: calc(100vh - var(--top-h, 84px) - var(--lyr-h, 0px) - 32px); overflow: auto; }
.panel { background: var(--surface); border-radius: var(--radius); padding: 16px; box-shadow: 0 1px 2px rgba(20, 33, 44, 0.08); }
.flags { list-style: none; margin: 0; padding: 0; display: grid; gap: 2px; }
.flags li { display: grid; grid-template-columns: 18px minmax(0, 1fr); gap: 10px; padding: 9px 8px 9px 10px; border-radius: 8px;
  border-left: 3px solid var(--warn-line); cursor: pointer; transition: background-color 140ms var(--ease); }
.flags li.info { border-left-color: var(--info-line); }
.flags li:hover { background: var(--surface-2); }
.flags li.sel { background: #fff4de; }
.flags li.info.sel { background: #e9f0fd; }
.flags li.done .ft { text-decoration: line-through; color: var(--muted); }
.flags input { margin: 3px 0 0; accent-color: var(--accent); width: 16px; height: 16px; }
.ft { font-weight: 650; }
.fd { color: var(--muted); font-size: var(--text-sm); }
.fw { color: var(--muted); font-size: var(--text-sm); }
.flags .empty { border: 0; display: block; color: var(--muted); cursor: default; padding: 4px 0; }
.mixer { list-style: none; margin: 0; padding: 0; display: grid; gap: 6px; }
.mixer li { display: grid; grid-template-columns: minmax(0, 1fr) auto auto; gap: 6px; align-items: center; }
.mixer .pl { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.mixer li.silent .pl { color: var(--muted); }
.mixer button { padding: 3px 0; width: 32px; font-weight: 650; }
.mixer button[aria-pressed="true"].solo { background: #f6c142; border-color: #d99a00; color: #2b1d00; }
.mixer button[aria-pressed="true"].mute { background: var(--ink); border-color: var(--ink); color: #fff; }
.map { padding: 0 24px 22px; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(44px, 1fr)); gap: 4px; }
.cell { height: 34px; border: 1px solid var(--line); background: var(--surface); border-radius: 6px; padding: 0; text-align: center;
  font-size: var(--text-sm); color: var(--muted); position: relative; }
.cell.warn { background: var(--warn-fill); border-color: var(--warn-line); color: var(--ink); font-weight: 650; }
.cell.info { background: var(--info-fill); border-color: var(--info-line); color: var(--ink); }
.cell.cur { outline: 2px solid var(--accent); outline-offset: 1px; color: var(--ink); }
.flagged-only .cell:not(.warn):not(.info) { opacity: 0.4; }
.foot { padding: 12px 24px 28px; color: var(--muted); font-size: var(--text-sm); }
@media (max-width: 1080px) {
  .top { grid-template-columns: minmax(0, 1fr); position: static; }
  .lyrics { top: 0; }
  .layout { grid-template-columns: minmax(0, 1fr); }
  .side { position: static; max-height: none; }
}
@media (max-width: 560px) {
  .top, .layout, .map, .lyrics, .foot { padding-left: 12px; padding-right: 12px; }
  .transport { flex-wrap: wrap; gap: 10px; }
  .tempo input { width: 110px; }
  .downloads { flex-wrap: wrap; }
}
@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; animation: none !important; scroll-behavior: auto !important; }
}
"""

_APP = r"""
(function () {
  'use strict';
  var D = window.REVIEW_DATA;
  var IMGS = window.REVIEW_PAGES || [];
  var FILES = window.REVIEW_FILES || {};
  var $ = function (id) { return document.getElementById(id); };
  var reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function fromUrl64(s) {
    var t = s.replace(/-/g, '+').replace(/_/g, '\u002f');
    while (t.length % 4) { t += '='; }
    return t;
  }
  function esc(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }
  function bytesOf(s) {
    var bin = atob(fromUrl64(s)); var out = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) { out[i] = bin.charCodeAt(i); }
    return out;
  }

  /* ---------- Layout sizes for the sticky bars ---------- */
  function measureBars() {
    var top = document.querySelector('.top'); var lyr = $('lyrics');
    var st = getComputedStyle(top).position === 'sticky';
    document.documentElement.style.setProperty('--top-h', (st ? top.offsetHeight : 0) + 'px');
    document.documentElement.style.setProperty('--lyr-h', (lyr.offsetHeight || 0) + 'px');
  }

  /* ---------- Pages ---------- */
  var noteEls = [];
  var boxEls = {};
  var callEls = {};
  var pagesEl = $('pages');
  D.pages.forEach(function (pg, pi) {
    var fig = document.createElement('figure');
    fig.className = 'page'; fig.id = 'page-' + pi;
    var flagsHere = D.flags.filter(function (f) { return f.page === pi; }).length;
    fig.innerHTML = '<figcaption><b>' + esc(pg.label) + '</b><span>' +
      (flagsHere ? flagsHere + ' flagged here' : 'Nothing flagged here') + '</span></figcaption>';
    if (pg.w && pg.h && IMGS[pi]) {
      var parts = ['<svg viewBox="0 0 ' + pg.w + ' ' + pg.h + '" role="img" aria-label="' + esc(pg.label) + '">',
        '<image id="pimg-' + pi + '" x="0" y="0" width="' + pg.w + '" height="' + pg.h + '" preserveAspectRatio="none"></image>'];
      parts.push('<g class="boxes">');
      pg.boxes.forEach(function (b, k) {
        parts.push('<rect class="mbox" data-bar="' + b.bar + '" x="' + b.box[0] + '" y="' + b.box[1] + '" width="' +
          Math.max(1, b.box[2] - b.box[0]) + '" height="' + Math.max(1, b.box[3] - b.box[1]) + '"><title>Bar ' + (b.bar + 1) +
          ': click to play from here</title></rect>');
      });
      parts.push('</g><g class="calls">');
      D.flags.forEach(function (f) {
        if (f.page !== pi || !f.box) { return; }
        parts.push('<rect class="call ' + f.sev + '" data-flag="' + f.id + '" x="' + f.box[0] + '" y="' + f.box[1] +
          '" width="' + Math.max(1, f.box[2] - f.box[0]) + '" height="' + Math.max(1, f.box[3] - f.box[1]) + '"><title>' +
          esc(f.title) + '</title></rect>');
      });
      parts.push('</g><g class="notes">');
      pg.notes.forEach(function (n, k) {
        parts.push('<circle class="note" data-p="' + pi + '" data-k="' + k + '" cx="' + n.x + '" cy="' + n.y + '" r="' + pg.r +
          '"><title>' + esc(n.name) + ', bar ' + (n.bar + 1) + ': click to play from this note</title></circle>');
      });
      parts.push('</g></svg>');
      var wrap = document.createElement('div');
      wrap.innerHTML = parts.join('');
      fig.appendChild(wrap.firstChild);
    } else {
      var p = document.createElement('p'); p.className = 'noimg';
      p.textContent = 'No picture of this page could be made. Use the measure map below to move through it.';
      fig.appendChild(p);
    }
    pagesEl.appendChild(fig);
    var img = document.getElementById('pimg-' + pi);
    if (img && IMGS[pi]) { img.setAttribute('href', 'data:image/png;base64,' + fromUrl64(IMGS[pi])); }
  });
  Array.prototype.forEach.call(document.querySelectorAll('.note'), function (el) {
    var n = D.pages[+el.getAttribute('data-p')].notes[+el.getAttribute('data-k')];
    noteEls.push({ el: el, t: n.t, d: n.d, on: false });
    el.addEventListener('click', function (ev) { ev.stopPropagation(); cue(n.t, true); });
  });
  Array.prototype.forEach.call(document.querySelectorAll('.mbox'), function (el) {
    var b = +el.getAttribute('data-bar');
    (boxEls[b] = boxEls[b] || []).push(el);
    el.addEventListener('click', function () { cue(D.bars[b].t, true); });
  });
  Array.prototype.forEach.call(document.querySelectorAll('.call'), function (el) {
    var id = +el.getAttribute('data-flag');
    callEls[id] = el;
    el.addEventListener('click', function () { select(id, false); });
  });
  noteEls.sort(function (a, b) { return a.t - b.t; });

  /* ---------- Flagged items ---------- */
  var store = 'scorereader-review:' + (FILES.name || D.title);
  var done = {};
  try { done = JSON.parse(localStorage.getItem(store) || '{}') || {}; } catch (e) { done = {}; }
  var flagsEl = $('flags');
  var current = -1;
  if (!D.flags.length) {
    flagsEl.innerHTML = '<li class="empty">Nothing needs a second look: every measure adds up and every reading was confident.</li>';
  }
  D.flags.forEach(function (f) {
    var li = document.createElement('li');
    li.className = f.sev + (done[f.id] ? ' done' : ''); li.id = 'flag-' + f.id; li.tabIndex = 0;
    li.innerHTML = '<input type="checkbox" aria-label="Mark as reviewed"' + (done[f.id] ? ' checked' : '') + '>' +
      '<div><div class="ft">' + esc(f.title) + '</div><div class="fd">' + esc(f.detail) + '</div><div class="fw">Bar ' + (f.bar + 1) +
      (f.page >= 0 ? ', ' + esc(D.pages[f.page].label) : '') + (f.sev === 'warn' ? ', check first' : '') + '</div></div>';
    var box = li.querySelector('input');
    box.addEventListener('click', function (ev) {
      ev.stopPropagation(); done[f.id] = box.checked; li.classList.toggle('done', box.checked);
      if (callEls[f.id]) { callEls[f.id].classList.toggle('done', box.checked); }
      try { localStorage.setItem(store, JSON.stringify(done)); } catch (e) { }
    });
    li.addEventListener('click', function () { select(f.id, true); });
    li.addEventListener('keydown', function (ev) { if (ev.key === 'Enter') { select(f.id, true); } });
    flagsEl.appendChild(li);
    if (done[f.id] && callEls[f.id]) { callEls[f.id].classList.add('done'); }
  });

  function select(id, scroll) {
    var f = D.flags[id]; if (!f) { return; }
    if (current >= 0) {
      var old = $('flag-' + current); if (old) { old.classList.remove('sel'); }
      if (callEls[current]) { callEls[current].classList.remove('sel'); }
    }
    current = id;
    var li = $('flag-' + id); if (li) { li.classList.add('sel'); li.scrollIntoView({ block: 'nearest', behavior: reduced ? 'auto' : 'smooth' }); }
    var el = callEls[id];
    if (el) {
      el.classList.add('sel'); el.classList.remove('pulse'); void el.getBoundingClientRect(); el.classList.add('pulse');
      if (scroll) { el.scrollIntoView({ block: 'center', behavior: reduced ? 'auto' : 'smooth' }); }
    } else if (scroll && f.page >= 0) {
      $('page-' + f.page).scrollIntoView({ block: 'start', behavior: reduced ? 'auto' : 'smooth' });
    }
    cue(D.bars[f.bar] ? D.bars[f.bar].t : f.t, false);
  }
  function step(dir) {
    if (!D.flags.length) { return; }
    var next = current < 0 ? (dir > 0 ? 0 : D.flags.length - 1) : (current + dir + D.flags.length) % D.flags.length;
    select(next, true);
  }

  /* ---------- Measure map ---------- */
  var gridEl = $('grid'); var cellEls = [];
  D.bars.forEach(function (b, i) {
    var c = document.createElement('button');
    c.type = 'button'; c.className = 'cell' + (b.flag ? ' ' + b.flag : ''); c.textContent = String(i + 1);
    c.title = 'Bar ' + (i + 1) + (b.flag ? ' (flagged)' : '') + ': click to play from here';
    c.addEventListener('click', function () {
      var f = D.flags.filter(function (x) { return x.bar === i; })[0];
      if (f) { select(f.id, true); } else {
        cue(b.t, false);
        if (boxEls[i]) { boxEls[i][0].scrollIntoView({ block: 'center', behavior: reduced ? 'auto' : 'smooth' }); }
      }
    });
    gridEl.appendChild(c); cellEls.push(c);
  });

  /* ---------- Show all notes or flagged only ---------- */
  Array.prototype.forEach.call(document.querySelectorAll('input[name="show"]'), function (r) {
    r.addEventListener('change', function () { document.body.classList.toggle('flagged-only', r.value === 'flagged' && r.checked); });
  });

  /* ---------- Words ---------- */
  var lyrEl = $('lyrics'); var lyrState = [];
  D.lyrics.forEach(function (v) {
    var row = document.createElement('div'); row.className = 'verse';
    row.innerHTML = '<span class="vn">' + (D.lyrics.length > 1 ? v.n + '.' : '') + '</span><span class="words" dir="auto"></span>';
    lyrEl.appendChild(row);
    lyrState.push({ v: v, el: row.querySelector('.words'), line: -1, toks: [] });
  });
  function lineAt(v, b) {
    var L = v.lines; if (!L.length) { return -1; }
    for (var i = 0; i < L.length; i++) { if (b < L[i].t1) { return i; } }
    return L.length - 1;
  }
  function showWords(b) {
    lyrState.forEach(function (s) {
      var li = lineAt(s.v, b); if (li < 0) { return; }
      if (li !== s.line) {
        s.line = li; var line = s.v.lines[li]; var html = [];
        line.tok.forEach(function (t, k) {
          html.push('<span class="tok" data-k="' + k + '">' + esc(t[1]) + '</span>' + (t[2] ? '-' : ' '));
        });
        s.el.innerHTML = html.join('');
        s.toks = Array.prototype.slice.call(s.el.querySelectorAll('.tok'));
      }
      var tok = s.v.lines[li].tok; var now = -1;
      for (var k = 0; k < tok.length; k++) { if (tok[k][0] <= b + 1e-6) { now = k; } }
      s.toks.forEach(function (el, k) {
        el.classList.toggle('now', k === now && playing);
        el.classList.toggle('past', k < now || (k === now && !playing && b > tok[k][0]));
      });
    });
  }

  /* ---------- Mixer ---------- */
  var mixEl = $('mixer'); var solo = {}; var mute = {};
  D.tracks.forEach(function (t, i) {
    var li = document.createElement('li');
    li.innerHTML = '<span class="pl">' + esc(t.label) + '</span>' +
      '<button type="button" class="solo" aria-pressed="false" title="Solo ' + esc(t.label) + '">S</button>' +
      '<button type="button" class="mute" aria-pressed="false" title="Mute ' + esc(t.label) + '">M</button>';
    var bs = li.querySelector('.solo'); var bm = li.querySelector('.mute');
    bs.addEventListener('click', function () { solo[i] = !solo[i]; bs.setAttribute('aria-pressed', String(!!solo[i])); applyMix(); });
    bm.addEventListener('click', function () { mute[i] = !mute[i]; bm.setAttribute('aria-pressed', String(!!mute[i])); applyMix(); });
    mixEl.appendChild(li); t.li = li;
  });
  if (!D.tracks.length) { mixEl.innerHTML = '<li><span class="pl">No notes to play</span></li>'; }
  function audible(i) {
    var anySolo = Object.keys(solo).some(function (k) { return solo[k]; });
    return anySolo ? !!solo[i] : !mute[i];
  }
  function applyMix() {
    D.tracks.forEach(function (t, i) {
      var on = audible(i); t.li.classList.toggle('silent', !on);
      if (gains[i] && ctx) { gains[i].gain.setTargetAtTime(on ? 1 : 0, ctx.currentTime, 0.03); }
    });
  }

  /* ---------- Synthesizer ---------- */
  var ctx = null, master = null, gains = [], live = [];
  var playing = false, cursor = 0, anchorTime = 0, anchorBeat = 0, timer = null, nextIdx = [];
  var tempoEl = $('tempo'); var tempoOut = $('tempo-out');
  var total = D.bars.length ? D.bars[D.bars.length - 1].t + D.bars[D.bars.length - 1].len : 0;
  tempoEl.value = String(D.tempo || 84); tempoOut.textContent = tempoEl.value;
  function bpm() { return +tempoEl.value; }
  function nowBeat() { return playing ? anchorBeat + (ctx.currentTime - anchorTime) * bpm() / 60 : cursor; }
  function ensureCtx() {
    if (ctx) { return true; }
    var AC = window.AudioContext || window.webkitAudioContext; if (!AC) { return false; }
    ctx = new AC();
    var comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -18; comp.knee.value = 12; comp.ratio.value = 3; comp.attack.value = 0.01; comp.release.value = 0.25;
    master = ctx.createGain(); master.gain.value = 0.8;
    master.connect(comp); comp.connect(ctx.destination);
    gains = D.tracks.map(function (t, i) {
      var g = ctx.createGain(); g.gain.value = audible(i) ? 1 : 0;
      var pan = ctx.createStereoPanner ? ctx.createStereoPanner() : null;
      var n = D.tracks.length;
      if (pan) { pan.pan.value = n > 1 ? (i / (n - 1) - 0.5) * 0.6 : 0; g.connect(pan); pan.connect(master); } else { g.connect(master); }
      return g;
    });
    return true;
  }
  function voice(ti, midi, when, dur, ison) {
    var f = 440 * Math.pow(2, (midi - 69) / 12);
    var att = Math.min(0.08, dur * 0.3), rel = 0.14;
    var level = (ison ? 0.10 : 0.16) / Math.sqrt(Math.max(1, D.tracks.length / 2));
    var env = ctx.createGain(); env.gain.setValueAtTime(0.0001, when);
    env.gain.linearRampToValueAtTime(level, when + att);
    env.gain.setTargetAtTime(level * 0.82, when + att, 0.25);
    var endAt = when + Math.max(att + 0.02, dur - 0.02);
    env.gain.setTargetAtTime(0.0001, endAt, rel / 3);
    var filt = ctx.createBiquadFilter(); filt.type = 'lowpass'; filt.Q.value = 0.8;
    filt.frequency.setValueAtTime(Math.min(6000, f * 2.2), when);
    filt.frequency.linearRampToValueAtTime(Math.min(7000, f * 3.6), when + att + 0.05);
    var mix = ctx.createGain(); mix.gain.value = 1;
    var oscs = [];
    [['sawtooth', 1, -5, 0.38], ['sawtooth', 1, 6, 0.38], ['triangle', 2, 0, 0.18], ['sine', 1, 0, 0.5]].forEach(function (o) {
      var osc = ctx.createOscillator(); osc.type = o[0]; osc.frequency.value = f * o[1]; osc.detune.value = o[2];
      var g = ctx.createGain(); g.gain.value = o[3]; osc.connect(g); g.connect(mix); oscs.push(osc);
    });
    var lfo = ctx.createOscillator(); lfo.frequency.value = 5.1;
    var lfoG = ctx.createGain(); lfoG.gain.setValueAtTime(0, when); lfoG.gain.linearRampToValueAtTime(7, when + Math.min(0.6, dur));
    lfo.connect(lfoG); oscs.forEach(function (o) { lfoG.connect(o.detune); });
    mix.connect(filt); filt.connect(env); env.connect(gains[ti]);
    var stopAt = endAt + rel * 2 + 0.05;
    oscs.concat([lfo]).forEach(function (o) { o.start(when); o.stop(stopAt); });
    var item = { env: env, oscs: oscs.concat([lfo]), end: stopAt };
    live.push(item);
  }
  function firstIdx(ev, b) {
    var lo = 0, hi = ev.length;
    while (lo < hi) { var mid = (lo + hi) >> 1; if (ev[mid][0] + ev[mid][1] <= b) { lo = mid + 1; } else { hi = mid; } }
    return lo;
  }
  function schedule() {
    var b = nowBeat(); var spb = 60 / bpm();
    var horizon = b + 0.3 / spb;
    D.tracks.forEach(function (t, ti) {
      var ev = t.events;
      while (nextIdx[ti] < ev.length && ev[nextIdx[ti]][0] < horizon) {
        var e = ev[nextIdx[ti]++];
        var startB = Math.max(e[0], anchorBeat);
        var dur = (e[0] + e[1] - startB) * spb;
        if (dur <= 0.01) { continue; }
        voice(ti, e[2], anchorTime + (startB - anchorBeat) * spb, dur, t.ison);
      }
    });
    var now = ctx.currentTime; live = live.filter(function (v) { return v.end > now; });
    if (b >= total) { pause(); cursor = 0; paint(0); }
  }
  function play() {
    if (!D.tracks.length || !ensureCtx()) { return; }
    if (ctx.state === 'suspended') { ctx.resume(); }
    if (cursor >= total) { cursor = 0; }
    anchorBeat = cursor; anchorTime = ctx.currentTime + 0.08;
    nextIdx = D.tracks.map(function (t) { return firstIdx(t.events, cursor); });
    playing = true; $('play').classList.add('on'); $('play').querySelector('.lbl').textContent = 'Pause';
    schedule(); timer = setInterval(schedule, 40); requestAnimationFrame(frame);
  }
  function silence() {
    if (!ctx) { return; }
    var now = ctx.currentTime;
    live.forEach(function (v) {
      try { v.env.gain.cancelScheduledValues(now); v.env.gain.setTargetAtTime(0.0001, now, 0.02); } catch (e) { }
      v.oscs.forEach(function (o) { try { o.stop(now + 0.08); } catch (e) { } });
    });
    live = [];
  }
  function pause() {
    if (!playing) { return; }
    cursor = Math.min(nowBeat(), total); playing = false; clearInterval(timer); silence();
    $('play').classList.remove('on'); $('play').querySelector('.lbl').textContent = 'Play';
    paint(cursor);
  }
  function toggle() { if (playing) { pause(); } else { play(); } }
  function cue(b, start) {
    var was = playing; if (playing) { pause(); }
    cursor = Math.max(0, Math.min(b, total)); paint(cursor);
    if (was || start) { play(); }
  }
  tempoEl.addEventListener('input', function () {
    tempoOut.textContent = tempoEl.value;
    if (playing) { var b = nowBeat(); pause(); cursor = b; play(); }
  });
  $('play').addEventListener('click', toggle);

  /* ---------- Painting the cursor ---------- */
  var lastBar = -1;
  function barAt(b) {
    var lo = 0, hi = D.bars.length - 1, ans = 0;
    while (lo <= hi) { var mid = (lo + hi) >> 1; if (D.bars[mid].t <= b + 1e-9) { ans = mid; lo = mid + 1; } else { hi = mid - 1; } }
    return ans;
  }
  function paint(b) {
    if (!D.bars.length) { return; }
    var bi = barAt(b); var bar = D.bars[bi];
    var beat = Math.floor((b - bar.t) / (bar.unit || 1) + 1e-6) + 1;
    $('ctr-bar').textContent = 'Bar ' + (bi + 1) + ' of ' + D.bars.length;
    $('ctr-beat').textContent = 'Beat ' + Math.max(1, beat);
    for (var i = 0; i < noteEls.length; i++) {
      var n = noteEls[i]; var on = playing && n.t <= b + 1e-6 && b < n.t + n.d - 1e-6;
      if (on !== n.on) { n.on = on; n.el.classList.toggle('on', on); }
    }
    if (bi !== lastBar) {
      if (lastBar >= 0) {
        (boxEls[lastBar] || []).forEach(function (el) { el.classList.remove('cur'); });
        if (cellEls[lastBar]) { cellEls[lastBar].classList.remove('cur'); }
      }
      (boxEls[bi] || []).forEach(function (el) { el.classList.add('cur'); });
      if (cellEls[bi]) { cellEls[bi].classList.add('cur'); }
      lastBar = bi;
      if (playing && $('follow').checked && boxEls[bi]) {
        var r = boxEls[bi][0].getBoundingClientRect();
        var topH = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--top-h')) || 0;
        if (r.top < topH + 60 || r.bottom > window.innerHeight - 20) {
          boxEls[bi][0].scrollIntoView({ block: 'center', behavior: reduced ? 'auto' : 'smooth' });
        }
      }
    }
    showWords(b);
  }
  function frame() { if (!playing) { return; } paint(nowBeat()); requestAnimationFrame(frame); }

  /* ---------- Downloads ---------- */
  function download(b64, ext, type) {
    var blob = new Blob([bytesOf(b64)], { type: type });
    var a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = (FILES.name || 'score') + ext;
    document.body.appendChild(a); a.click();
    setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 1500);
  }
  if (FILES.musicxml) { $('dl-xml').addEventListener('click', function () { download(FILES.musicxml, '.musicxml', 'application\u002fvnd.recordare.musicxml+xml'); }); }
  else { $('dl-xml').disabled = true; }
  if (FILES.abc) { $('dl-abc').addEventListener('click', function () { download(FILES.abc, '.abc', 'text\u002fvnd.abc;charset=utf-8'); }); }
  else { $('dl-abc').disabled = true; $('dl-abc').title = 'No ABC could be made for this score'; }

  /* ---------- Keys ---------- */
  document.addEventListener('keydown', function (ev) {
    if (ev.altKey || ev.ctrlKey || ev.metaKey) { return; }
    var tag = (ev.target && ev.target.tagName) || '';
    if (tag === 'INPUT' && ev.target.type !== 'range' && ev.target.type !== 'checkbox' && ev.target.type !== 'radio') { return; }
    if (ev.code === 'Space' || ev.key === ' ') {
      ev.preventDefault(); if (document.activeElement && document.activeElement.blur) { document.activeElement.blur(); }
      toggle();
    } else if (ev.key === 'n' || ev.key === 'N') { ev.preventDefault(); step(1); }
    else if (ev.key === 'p' || ev.key === 'P') { ev.preventDefault(); step(-1); }
  });

  window.addEventListener('resize', measureBars);
  measureBars(); paint(0); measureBars();
  var hash = /^#item-(\d+)$/.exec(window.location.hash || '');
  if (hash && D.flags[+hash[1]]) { select(+hash[1], true); }
  window.ScoreReaderReview = { play: play, pause: pause, cue: cue, select: select, nowBeat: nowBeat };
})();
"""
