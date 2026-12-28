"""Read individual scanned systems in a vector score."""

from pathlib import Path


def _contains(box, obj):
    x = (obj['x0'] + obj['x1']) / 2
    y = (obj['top'] + obj['bottom']) / 2
    # Encore places the visible staff above the font box. Use the origin of the printed glyph.
    if obj.get('fontname', '').split('+')[-1] == 'Anastasia' and obj.get('matrix') and 'y0' in obj:
        y = obj['bottom'] - (obj['matrix'][5] - obj['y0'])
    return box['x0'] <= x <= box['x1'] and box['top'] <= y <= box['bottom']


def _foreground(page, box):
    """Reject a background or a transparent image over vector music."""
    from pdfminer.layout import LTChar, LTContainer, LTImage

    def objects(items):
        for item in items:
            if isinstance(item, LTContainer):
                yield from objects(item)
            else:
                yield item

    if box['stream'].get_any(('SMask', 'Mask')):
        return False
    front = False
    for item in objects(page.layout):
        if isinstance(item, LTImage) and item.stream is box['stream']:
            front = True
        elif front and isinstance(item, LTChar):
            y = (item.y0 + item.y1) / 2
            if getattr(item, 'fontname', '').split('+')[-1] == 'Anastasia' and getattr(item, 'matrix', None):
                y = item.matrix[5]
            if box['x0'] <= (item.x0 + item.x1) / 2 <= box['x1'] and box['top'] <= page.height - y <= box['bottom']:
                return False
    return front


def read(path, number, page):
    """Keep the vector music outside each image that contains complete staves."""
    from .cli import load

    size = float(page.width), float(page.height)
    grey = None
    inserts = []
    covered = []
    for box in page.images:
        if (box['imagemask'] or box['width'] < 0.18 * page.width
                or not 30 <= box['height'] <= 0.4 * page.height):
            continue
        overlap = any(_contains(box, c) for c in page.chars)
        if overlap and not _foreground(page, box):
            continue
        if grey is None:
            grey, _ = load(Path(path), number, {number: size})
            if grey is None:
                break
        found = _read_image(grey, size, box)
        if found:
            inserts.extend(found)
            if overlap:
                covered.append(box)
    if covered:
        page = page.filter(lambda obj: not any(_contains(box, obj) for box in covered))
    return page, inserts


def _staff_lines(ink, staff):
    """Check that the same columns contain at least four staff lines across most of the image staff."""
    import numpy as np

    from .staves import _line_ys

    x = np.arange(max(0, staff['left']), min(ink.shape[1], staff['right']), dtype=int)
    if not x.size:
        return False
    y = np.array([_line_ys(line, x) for line in staff['lines']])
    band = max(1, round(0.18 * np.median(np.diff(y, axis=0))))
    rows = np.rint(y).astype(int)[:, :, None] + np.arange(-band, band + 1)
    hits = ink[np.clip(rows, 0, ink.shape[0] - 1), x[:, None]].any(axis=2)
    return np.mean(hits.sum(axis=0) >= 4) >= 0.6


def _image_systems(image, ink, found):
    """Separate two chant lines when some stems look like aligned barlines."""
    from .systems import find_systems, joined

    systems = find_systems(image, found)
    if len(found) == 2 and len(systems) == 1:
        link = joined(ink.astype(bool), *found)
        # Require separate note columns and no line through the gap.
        if (link['opening'] < 0.2 and not link['bars']
                and link['aligned'] is not None and link['aligned'] < 0.9
                and link['step'] is not None and link['step'] < 0.05):
            return [[0], [1]]
    return systems


def _read_image(grey, size, box):
    """Read each column separately. A full-page scan can join staves across columns."""
    import numpy as np

    from .page import clean_page
    from .reader import read_page
    from .staves import find_staves, ink_mask

    sx, sy = grey.shape[1] / size[0], grey.shape[0] / size[1]
    x, y = max(0, round(box['x0'] * sx)), max(0, round(box['top'] * sy))
    crop = grey[y:round(box['bottom'] * sy), x:round(box['x1'] * sx)]
    if min(crop.shape) < 40:
        return []
    margin = 40
    image = np.pad(crop, margin, constant_values=255)
    found = find_staves(image)
    if not found:
        return []
    # An illustration can contain several short strokes at regular intervals.
    ink = ink_mask(image)
    found = [s for s in found if _staff_lines(ink, s)]
    if not found:
        return []
    systems = _image_systems(image, ink, found)
    if len(systems) != len(found):
        return []
    clean, places = clean_page(image, found, systems)
    result = read_page(clean, places)
    return _project(result, found, places, x - margin, y - margin, sx, sy)


def continue_ison(scan, state, gap, previous=None, indent=0):
    """Continue a held ison from vector music until the first cue in an inserted staff."""
    from fractions import Fraction

    from .music import held

    if state.get('note') is None and not state.get('unison'):
        return
    if previous:
        # A rest or a fragment on the far side of the page can start a separate response.
        end = max((n['onset'] + n['length'] for n in previous['notes']), default=0)
        if indent > 12 * gap or any(r['onset'] >= end and r['length'] > 0 for r in previous.get('rests', ())):
            state.clear()
            return
    melody = scan['parts'][0]
    if len(scan['parts']) == 1:
        scan['parts'].append([dict(notes=[], clef=bar['clef'], key=bar['key']) for bar in melody])
    ison = scan['parts'][1]
    for number, (bar, drone) in enumerate(zip(melody, ison, strict=True)):
        written = drone['notes']
        first = min(written, key=lambda n: n['onset'], default=None)
        events = bar['notes'] + [dict(n, rest=True) for n in bar.get('rests', ())]
        if first:
            # A cue can replace the held pitch partway through a measure.
            end = first['onset']
            events = [dict(n, length=min(n['length'], end - n['onset'])) for n in events if n['onset'] < end]
        extra, = held([events], [[]], None, gap, state)
        for pn in extra:
            pn.pop('head', None)
            scan['pairs'].append((pn, dict(pn, bar=number, onset=float(pn['onset']),
                                           length=float(pn['length']), ison=True)))
        written[:0] = extra
        if first:
            if state.get('last') and state['last']['midi'] == first['midi']:
                state['last']['tie_start'] = True
                first['tie_stop'] = True
            # The scan reader already timed all notes from the first cue to the end of this staff.
            state.clear()
            if ison[-1]['notes']:
                last = ison[-1]['notes'][-1]
                release = max((n['onset'] + n['length'] for n in melody[-1]['notes']), default=Fraction(0))
                if last['onset'] + last['length'] >= release:
                    pitch = {k: last[k] for k in ('midi', 'step', 'alter', 'octave', 'place', 'x', 'voice')}
                    state.update(note=pitch, last=last)
            break


def _project(result, found, places, left, top, sx, sy):
    """Convert the clean scan coordinates to PDF points. Keep each staff's local bar numbers."""
    import numpy as np

    from .page import MARGIN_X
    from .staves import line_y

    # Each scan system contains one melody and an optional ison.
    if not 1 <= len(result['parts']) <= 2 or len(found) != len(places):
        return []
    rows = []
    offset = 0
    for i, (staff, place) in enumerate(zip(found, places)):
        pairs = [(pn, n) for pn, n in zip(result['part_notes'], result['notes']) if n['staff'] == i]
        if len(pairs) < 2:
            return []
        count = 1 + max(n['bar'] for _, n in pairs)
        parts = [p[offset:offset + count] for p in result['parts']]
        offset += count
        if any(len(part) != count for part in parts):
            return []
        center = (staff['left'] + staff['right']) / 2
        lines = [(top + line_y(line, center)) / sy for line in staff['lines']]

        def x_point(x):
            return (left + x + place['left'] - MARGIN_X) / sx

        def project(item):
            if 'x' in item and 'y' in item:
                # Reverse the local shift at the mark. The scan reader straightened each line separately.
                x = min(staff['right'], max(staff['left'], item['x'] + place['left'] - MARGIN_X))
                source = np.sort([line_y(line, x) for line in staff['lines']])
                clean = place['lines'][0]
                shift = np.interp(item['y'], clean, source - clean)
                item['y'] = float(top + item['y'] + shift) / sy
            for key in ('x', 'x2', 'target_x'):
                if key in item:
                    item[key] = x_point(item[key])
            item.pop('box', None)

        for part in parts:
            for bar in part:
                for item in (*bar['notes'], *bar.get('rests', ()), *bar.get('graces', ())):
                    project(item)
        for pn, note in pairs:
            note['x'] = pn['x']
            note.pop('mark', None)
            note['ison'] = False
        if len(parts) == 2:
            # The scan reader returns the ison in the score only. Include it in the vector note list.
            for number, bar in enumerate(parts[1]):
                for pn in bar['notes']:
                    pairs.append((pn, dict(pn, staff=i, bar=number, onset=float(pn['onset']),
                                           length=float(pn['length']), ison=True)))
        scan = dict(parts=parts, pairs=pairs, bars=[x_point(x) for x in result['bars'][i]])
        for field in ('markings', 'dynamics'):
            scan[field] = [m.copy() for m in result[field] if m['staff'] == i]
            for mark in scan[field]:
                project(mark)
        rows.append(dict(lines=lines, gap=(lines[-1] - lines[0]) / 4, scan=scan,
                         x0=(left + staff['left']) / sx, x1=(left + staff['right']) / sx))
    return rows if offset == len(result['parts'][0]) else []
